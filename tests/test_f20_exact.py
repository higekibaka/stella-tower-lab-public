"""单元测试：F20 终盘商店低币/无补货零泄漏精确 Expectimax 求解器 (`stellalab/f20_exact.py`)。

验证四重严格门控：
1. 零泄漏防火墙与边界条件（拒绝私有 Episode、校验 phase/shopOrdinal/restocks/shopReturnPhase/饮品重抽/max_states）；
2. 与独立朴素暴力树枚举（`itertools.combinations` + `stella_sim` 原始规则）逐动作精度 `<= 1e-9`（含 `no_drink_exact`、
   `freeEnhance`、`eBel` 多步后验与全 5 级不可观测暴击 `visible_b=None`、音符 99 上限门控、及单次零重抽饮品含 `new_n>0` 与 `P/Q/h`）；
3. 与 `N=2000` 真实 `FastJointEpisode` 蒙特卡洛滚演在 `DEV_SEED=2026970000` 真实 F20 低币状态上的统计等价性
   （`|E_exact - E_mc| < 3 * SE_mc`）；
4. 32 局 `DEV_SEED` 真实 F20 商店覆盖率与延迟基准（目标典型延迟 `< 20 ms`）。
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from fractions import Fraction
import itertools
import math
from pathlib import Path
from random import Random
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import ensure_trainer_on_path
from stellalab.batch_policy import BatchedNumpyPolicy
from stellalab.eval_online_search import DEV_SEED
from stellalab.f20_exact import F20ExactResult, solve_f20_exact
from stellalab.fast_env import make_fast_joint_episode
from stellalab.features_joint import encode_joint_menu
from stellalab.modifiers import NOTE_INDEX
from stellalab.objectives import (
    DEFAULT_UNIVERSAL_OBJECTIVE,
    ModifierBudget,
    TieredObjectiveConfig,
    evaluate_terminal_state,
)
from stellalab.online_search import PublicStateSnapshot
from stellalab.teams import build_light_dust_guide_spec

EXPORTS_DIR = PROJECT_ROOT / "artifacts" / "exports"
RSI_V2_NPZ = EXPORTS_DIR / "stella_light_dust_rsi_v2.npz"


@pytest.fixture(scope="module")
def world_and_guide():
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    world = JointWorld()
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(
        tower=guide.tower,
        main_disc_ids=main_d,
        auxiliary_discs=aux_d,
        lead_element=guide.lead_element,
    )
    return world, guide, setup


# ============================================================================
# 独立朴素暴力树枚举基准（完全不共用 f20_exact.py 的任何压缩/排序加速代码）
# ============================================================================

def _brute_force_f20_tree(
    snapshot: PublicStateSnapshot,
    actions,
    rules,
    budget: ModifierBudget,
    obj_cfg: TieredObjectiveConfig,
) -> list[tuple[float, float, float, float]]:
    """直接按 stella_sim.py 定义做全组合暴力 Expectimax 枚举，供 <=1e-9 精确对拍。"""
    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim

    main_discs = tuple(int(d) for d in snapshot.setup.main_disc_ids)
    goods_list = list(snapshot.goods)

    def _term(H, pools, notes) -> tuple[float, float, float, float]:
        ev = evaluate_terminal_state(H, pools, notes, main_discs, rules, budget, obj_cfg)
        return (
            float(ev.tiered_reward),
            1.0 if ev.mod_graduated else 0.0,
            1.0 if ev.mod_all_must6 else 0.0,
            1.0 if ev.mod_all_concerto_lv1 else 0.0,
        )

    def _p_crit(eBel) -> float:
        p = Fraction(0)
        for g, f, prior in eBel:
            p += prior * sim._enhance_prob(g, f)
        return float(p)

    def _eval_enhance(coins, paid_idx, free_enh, H, pools, notes, bought_set, eBel, P, Q, h):
        cost = 0 if free_enh else sim.PRICES[min(paid_idx, 6)]
        nc = coins - cost
        nf = False
        np_idx = paid_idx if free_enh else min(6, paid_idx + 1)

        expanded = [row[:4] for row in H if row[3] < 6 for _ in range(row[4])]
        m = min(3, len(expanded))
        all_combos = list(itertools.combinations(expanded, m))
        pc = _p_crit(eBel)
        bel_f = sim._enhance_posterior(eBel, False) if pc < 1.0 else None
        bel_t = sim._enhance_posterior(eBel, True) if pc > 0.0 else None
        bel_n = sim._enhance_posterior(eBel, None)

        tot = [0.0, 0.0, 0.0, 0.0]
        inv = 1.0 / len(all_combos)
        for combo in all_combos:
            all_lv5 = all(card[3] == 5 for card in combo)
            distinct_cards = set(combo)
            if all_lv5:
                best = None
                for card in distinct_cards:
                    H2 = sim._hist_change(sim._hist_change(H, card, -1), (*card[:3], 6), 1)
                    v = _solve_shop(nc, np_idx, nf, H2, pools, notes, bought_set, bel_n, P, Q, h)
                    if best is None or v > best:
                        best = v
                for j in range(4):
                    tot[j] += inv * best[j]
            else:
                for b, pb, bel_next in ((False, 1.0 - pc, bel_f), (True, pc, bel_t)):
                    if pb <= 0.0 or bel_next is None:
                        continue
                    best = None
                    for card in distinct_cards:
                        nlv = min(6, card[3] + 1 + int(b))
                        H2 = sim._hist_change(sim._hist_change(H, card, -1), (*card[:3], nlv), 1)
                        v = _solve_shop(nc, np_idx, nf, H2, pools, notes, bought_set, bel_next, P, Q, h)
                        if best is None or v > best:
                            best = v
                    for j in range(4):
                        tot[j] += inv * pb * best[j]
        return tuple(tot)

    def _eval_drink(coins_after, paid_idx, free_enh, H, pools, notes, bought_set, eBel, P, Q, h, role_type):
        assert coins_after < 40
        if role_type == 2:
            r_dist = [(1, 1.0)]
        else:
            ws = []
            for r in (1, 2, 3):
                c = sum(row[4] for row in H if row[0] == r)
                tau = 6 if r == 1 else 5
                w = max(1, min(100, 30 * min(4, max(0, tau - c)) - 10))
                ws.append((4 if r == 1 else 3) * w)
            s = float(sum(ws))
            r_dist = [(r, ws[r - 1] / s) for r in (1, 2, 3)]

        def _enum_ordered_draw(pool, k):
            if k == 0:
                return [((), 1.0)]
            if k == len(pool):
                return [(tuple(pool), 1.0)]
            out = defaultdict(float)
            perms = list(itertools.permutations(range(len(pool)), k))
            w = 1.0 / len(perms)
            for idxs in perms:
                out[tuple(pool[i] for i in idxs)] += w
            return list(out.items())

        def _enum_grades(p0, q0, h0, k):
            res = [((), p0, q0, 1.0)]
            for _ in range(k):
                nxt = []
                for gs, pf, qf, pr in res:
                    if not pf:
                        nxt.append((gs + (1,), True, qf, pr * 0.49))
                        rem = pr * 0.51
                    else:
                        rem = pr
                    if h0 >= 10:
                        nxt.append((gs + (2,), False, False, rem))
                    elif qf:
                        nxt.append((gs + (3,), False, False, rem))
                    else:
                        nxt.append((gs + (2,), False, True, rem / 3.0))
                        nxt.append((gs + (3,), False, False, rem * 2.0 / 3.0))
                res = nxt
            agg = defaultdict(float)
            for gs, _pf, _qf, pr in res:
                agg[gs] += pr
            return list(agg.items())

        tot = [0.0, 0.0, 0.0, 0.0]
        for role, p_role in r_dist:
            owned = [row for row in H if row[0] == role]
            elig = [row for row in owned if row[3] < 6]
            c = sum(r[4] for r in owned)
            u = sum(r[4] for r in elig)
            q_old = float(sim.ordinary_old_probability(c, role))
            old_n_p = defaultdict(float)
            for raw in range(4):
                p = math.comb(3, raw) * (q_old ** raw) * ((1.0 - q_old) ** (3 - raw))
                old_n_p[min(u, raw)] += p

            nr = pools[2 * role - 2]
            nc_pool = pools[2 * role - 1]
            old_r_exp = [row[:4] for row in elig if row[1] == 1 for _ in range(row[4])]
            old_c_exp = [row[:4] for row in elig if row[1] == 2 for _ in range(row[4])]

            for old_n, p_on in old_n_p.items():
                if p_on <= 0.0:
                    continue
                new_n = 3 - old_n
                kr_p = defaultdict(float)
                for raw in range(new_n + 1):
                    p = math.comb(new_n, raw) * (0.2 ** raw) * (0.8 ** (new_n - raw))
                    cl = min(min(new_n, len(nr)), max(max(0, new_n - len(nc_pool)), raw))
                    kr_p[cl] += p
                ko_p = defaultdict(float)
                for raw in range(old_n + 1):
                    p = math.comb(old_n, raw) * (0.2 ** raw) * (0.8 ** (old_n - raw))
                    cl = min(min(old_n, len(old_r_exp)), max(max(0, old_n - len(old_c_exp)), raw))
                    ko_p[cl] += p

                g_dist = _enum_grades(P, Q, h, new_n)

                for kr, p_kr in kr_p.items():
                    kc_new = new_n - kr
                    r_draws = _enum_ordered_draw(nr, kr)
                    c_draws = _enum_ordered_draw(nc_pool, kc_new)
                    for ko, p_ko in ko_p.items():
                        kc_old = old_n - ko
                        or_combos = list(itertools.combinations(old_r_exp, ko))
                        oc_combos = list(itertools.combinations(old_c_exp, kc_old))
                        p_old_draw = 1.0 / (len(or_combos) * len(oc_combos))

                        for r_seq, p_rs in r_draws:
                            for c_seq, p_cs in c_draws:
                                prefix_qt = [(1, t) for t in r_seq] + [(2, t) for t in c_seq]
                                for g_seq, p_gs in g_dist:
                                    new_opts = [
                                        ("N", qual, tgt, grd)
                                        for (qual, tgt), grd in zip(prefix_qt, g_seq)
                                    ]
                                    base_w = p_role * p_on * p_kr * p_ko * p_rs * p_cs * p_gs * p_old_draw
                                    for orc in or_combos:
                                        for occ in oc_combos:
                                            best = None
                                            for _tag, qual, tgt, grd in set(new_opts):
                                                pi = 2 * (role - 1) + (qual - 1)
                                                pl = list(pools[pi])
                                                pos = pl.index(tgt)
                                                pl[pos] = pl[-1]
                                                pl.pop()
                                                pools2 = list(pools)
                                                pools2[pi] = tuple(pl)
                                                H2 = sim._hist_change(H, (role, qual, tgt, grd), 1)
                                                v = _solve_shop(
                                                    coins_after, paid_idx, free_enh, H2, tuple(pools2),
                                                    notes, bought_set, eBel, P, Q, h
                                                )
                                                if best is None or v > best:
                                                    best = v
                                            for card in set(orc) | set(occ):
                                                H2 = sim._hist_change(
                                                    sim._hist_change(H, card, -1),
                                                    (*card[:3], card[3] + 1),
                                                    1,
                                                )
                                                v = _solve_shop(
                                                    coins_after, paid_idx, free_enh, H2, pools,
                                                    notes, bought_set, eBel, P, Q, h
                                                )
                                                if best is None or v > best:
                                                    best = v
                                            for j in range(4):
                                                tot[j] += base_w * best[j]
        return tuple(tot)

    memo = {}

    def _solve_shop(coins, paid_idx, free_enh, H, pools, notes, bought_set, eBel, P, Q, h):
        key = (coins, paid_idx, free_enh, H, pools, notes, bought_set, eBel)
        if key in memo:
            return memo[key]
        best = _term(H, pools, notes)
        for idx, g in enumerate(goods_list):
            if idx in bought_set or coins < g.price:
                continue
            nb = bought_set | frozenset((idx,))
            if g.type == "note":
                ni = NOTE_INDEX[g.note_id]
                if notes[ni] < 99:
                    nl = list(notes)
                    nl[ni] += g.quantity
                    v = _solve_shop(coins - g.price, paid_idx, free_enh, H, pools, tuple(nl), nb, eBel, P, Q, h)
                    if v > best:
                        best = v
            else:
                v = _eval_drink(coins - g.price, paid_idx, free_enh, H, pools, notes, nb, eBel, P, Q, h, g.role)
                if v > best:
                    best = v
        if any(row[3] < 6 for row in H):
            cost = 0 if free_enh else sim.PRICES[min(paid_idx, 6)]
            if free_enh or coins >= cost:
                v = _eval_enhance(coins, paid_idx, free_enh, H, pools, notes, bought_set, eBel, P, Q, h)
                if v > best:
                    best = v
        memo[key] = best
        return best

    c = snapshot.core
    out = []
    for a in actions:
        if a.kind == "LEAVE":
            out.append(_term(c.H, c.pools, snapshot.notes))
        elif a.kind == "ENHANCE":
            out.append(
                _eval_enhance(
                    c.coins, c.paidIndex, c.freeEnhance, c.H, c.pools, snapshot.notes,
                    frozenset(), c.eBel, c.P, c.Q, c.h
                )
            )
        elif a.kind == "BUY_NOTE":
            idx = next(i for i, g in enumerate(goods_list) if g.sid == a.index - 1)
            g = goods_list[idx]
            nl = list(snapshot.notes)
            nl[NOTE_INDEX[g.note_id]] += g.quantity
            out.append(
                _solve_shop(
                    c.coins - g.price, c.paidIndex, c.freeEnhance, c.H, c.pools, tuple(nl),
                    frozenset((idx,)), c.eBel, c.P, c.Q, c.h
                )
            )
        elif a.kind == "BUY":
            sid = int(a.key.rsplit("_", 1)[-1])
            idx = next(i for i, g in enumerate(goods_list) if g.sid == sid)
            g = goods_list[idx]
            out.append(
                _eval_drink(
                    c.coins - g.price, c.paidIndex, c.freeEnhance, c.H, c.pools, snapshot.notes,
                    frozenset((idx,)), c.eBel, c.P, c.Q, c.h, g.role
                )
            )
        else:
            raise AssertionError(f"Unsupported action {a}")
    return out


def _make_synthetic_f20_shop(
    world,
    guide,
    setup,
    *,
    H: tuple,
    pools: tuple,
    notes: tuple[int, ...],
    coins: int,
    free_enhance: bool,
    paid_index: int,
    eBel: tuple,
    goods: tuple,
    P: bool = False,
    Q: bool = False,
    h: int = 0,
):
    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim
    from stella.joint_current.world import JointRoot, legal_actions

    stock = [[0, 0, 0], [0, 0, 0]]
    for g in goods:
        if g.type == "drink" and not g.purchased:
            tier = sim.DRINK_PRICES.index(g.price)
            stock[g.role - 1][tier] += 1

    cap = sum(row[2] * row[4] for row in H) + sum(sum(p) for p in pools)
    core = sim.PublicState(
        phase="SHOP",
        node=len(sim.ROUTE) + 1,
        floor=20,
        H=tuple(sorted(H)),
        pools=pools,
        cap=cap,
        P=P,
        Q=Q,
        h=h,
        eBel=eBel,
        coins=coins,
        freeEnhance=free_enhance,
        paidIndex=paid_index,
        stock=tuple(map(tuple, stock)),
        restocks=0,
        firstInitial=False,
        shopReturnPhase="END",
        shopOrdinal=4,
    )
    sim.validate_state(core)
    root = JointRoot(
        core=core,
        notes=notes,
        setup=setup,
        original_pools=guide.pools,
        concerto_weight=2.0,
        full_stock=goods,
        shelf_generation=1,
        shelf_cause="INITIAL",
    )
    acts = legal_actions(root, world.config)
    snap = PublicStateSnapshot.from_joint_root(root)
    return snap, acts


def _build_small_valid_H_pools(guide, *, r1_levels, r2_levels, r3_levels):
    """按 guide.pools (3,9,3,9,3,9) 分配每角色已学等级列表，生成严格合法 (H, pools)。"""
    pools_mut = [list(p) for p in guide.pools]
    H_items = []
    for role, lv_specs in ((1, r1_levels), (2, r2_levels), (3, r3_levels)):
        for qual, tgt_val, lv in lv_specs:
            pi = 2 * (role - 1) + (qual - 1)
            idx = pools_mut[pi].index(tgt_val)
            pools_mut[pi].pop(idx)
            H_items.append((role, qual, tgt_val, lv))
    hc = Counter(H_items)
    H = tuple((*k, v) for k, v in sorted(hc.items()))
    pools = tuple(tuple(p) for p in pools_mut)
    return H, pools


def test_f20_exact_zero_leakage_and_preconditions(world_and_guide):
    """验证零泄漏防火墙（拒绝私有 Episode）与各项前置边界安全降级 (`solved=False`)。"""
    world, guide, setup = world_and_guide
    rules = world.config.rules
    budget = ModifierBudget(5, 15)

    ep = make_fast_joint_episode(guide.pools, seed=DEV_SEED + 1, setup=setup)
    with pytest.raises(TypeError):
        solve_f20_exact(ep, ep.actions, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)

    # 非 SHOP 阶段 -> solved=False
    snap_non_shop = PublicStateSnapshot.from_joint_root(ep.state)
    res_ns = solve_f20_exact(snap_non_shop, ep.actions, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
    assert res_ns.solved is False and res_ns.reason.startswith("not_shop:")

    # 构造一个含 100 币饮品的 F20 商店，验证 coins=140 (允许重抽) 返回 solved=False，restocks=1 返回 solved=False
    ensure_trainer_on_path()
    from stella.joint_current.world_aux import ShopGood

    H, pools = _build_small_valid_H_pools(
        guide,
        r1_levels=[(2, 6, 5), (2, 6, 4), (2, 0, 2)],
        r2_levels=[(1, 6, 5), (2, 6, 4)],
        r3_levels=[(1, 6, 5), (2, 0, 3)],
    )
    goods = (ShopGood(0, "drink", 0, 1, 200, 100, 1, 1, "INITIAL", False),)
    snap_rr, acts_rr = _make_synthetic_f20_shop(
        world, guide, setup,
        H=H, pools=pools, notes=(15,) * 13, coins=140,
        free_enhance=False, paid_index=1,
        eBel=((1, 1, Fraction(1)),), goods=goods,
    )
    res_rr = solve_f20_exact(snap_rr, acts_rr, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
    assert res_rr.solved is False and res_rr.reason == "drink_allows_reroll"

    # allow_single_no_reroll_drink=False 在 coins=120 含饮品时返回 solved=False
    snap_120, acts_120 = _make_synthetic_f20_shop(
        world, guide, setup,
        H=H, pools=pools, notes=(15,) * 13, coins=120,
        free_enhance=False, paid_index=1,
        eBel=((1, 1, Fraction(1)),), goods=goods,
    )
    res_nodrink = solve_f20_exact(
        snap_120, acts_120, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE,
        allow_single_no_reroll_drink=False,
    )
    assert res_nodrink.solved is False and res_nodrink.reason == "affordable_drink_disabled"

    # restocks > 0 -> solved=False
    snap_r1 = replace(snap_120, core=replace(snap_120.core, restocks=1))
    res_r1 = solve_f20_exact(snap_r1, acts_120, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
    assert res_r1.solved is False and res_r1.reason == "restocks_remaining:1"

    # shopReturnPhase != "END" -> solved=False
    snap_adv = replace(snap_120, core=replace(snap_120.core, shopReturnPhase="ADVANCE"))
    res_adv = solve_f20_exact(snap_adv, acts_120, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
    assert res_adv.solved is False and res_adv.reason == "shop_return_not_end:ADVANCE"

    # max_states 预算触顶 -> 安全降级 solved=False (reason="max_states_exceeded")
    goods_m = (
        ShopGood(0, "note", 90016, 5, 90, 45, 0, 1, "INITIAL", False),
        ShopGood(1, "note", 90022, 5, 90, 72, 0, 1, "INITIAL", False),
    )
    snap_ms, acts_ms = _make_synthetic_f20_shop(
        world, guide, setup,
        H=H, pools=pools, notes=(15,) * 13, coins=180,
        free_enhance=True, paid_index=0,
        eBel=((1, 1, Fraction(1)),), goods=goods_m,
    )
    res_ms = solve_f20_exact(snap_ms, acts_ms, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE, max_states=1)
    assert res_ms.solved is False and res_ms.reason == "max_states_exceeded"

    # MAA 乱序/去重动作与 OnlineZGatedSearcher(use_f20_exact=True) 契约验证
    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim

    ex_ref = solve_f20_exact(snap_ms, acts_ms, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
    assert ex_ref.solved is True
    leave_a = next(a for a in acts_ms if a.kind == "LEAVE")
    maa_reordered = [leave_a] + [
        sim.Action("BUY_NOTE", 99, a.price, a.type, "shop_note_slot_99") if a.kind == "BUY_NOTE" else a
        for a in acts_ms if a.kind != "LEAVE"
    ]
    ex_maa = solve_f20_exact(snap_ms, maa_reordered, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
    assert ex_maa.solved is True
    assert abs(float(ex_maa.q_reward[ex_maa.best_action_index]) - float(ex_ref.q_reward[ex_ref.best_action_index])) <= 1e-12


def test_f20_exact_matches_brute_force_no_drink_cases(world_and_guide):
    """验证 no_drink_exact 在 4 类合成 F20 商店上与独立暴力树枚举 <=1e-9 完全一致。"""
    world, guide, setup = world_and_guide
    rules = world.config.rules
    ensure_trainer_on_path()
    from stella.joint_current.world_aux import ShopGood

    # Case 1: freeEnhance=True + paid 60 + 2 个 BUY_NOTE + 多支持点 eBel + brew/melody(5,15)
    H1, pools1 = _build_small_valid_H_pools(
        guide,
        r1_levels=[(1, 6, 5), (2, 6, 4), (2, 6, 5), (2, 0, 2)],
        r2_levels=[(1, 6, 5), (2, 6, 5)],
        r3_levels=[(1, 6, 4), (2, 0, 3)],
    )
    goods1 = (
        ShopGood(0, "note", 90016, 5, 90, 45, 0, 1, "INITIAL", False),
        ShopGood(1, "note", 90022, 5, 90, 72, 0, 1, "INITIAL", False),
    )
    eBel1 = (
        (1, 0, Fraction(1, 3)),
        (2, 1, Fraction(1, 2)),
        (4, 2, Fraction(1, 6)),
    )
    snap1, acts1 = _make_synthetic_f20_shop(
        world, guide, setup,
        H=H1, pools=pools1, notes=(12, 10, 8, 8, 8, 12, 8, 0, 0, 0, 10, 12, 0),
        coins=120, free_enhance=True, paid_index=0, eBel=eBel1, goods=goods1,
    )
    for bud in (ModifierBudget(5, 15), ModifierBudget(0, 0)):
        ex = solve_f20_exact(snap1, acts1, rules, bud, DEFAULT_UNIVERSAL_OBJECTIVE)
        bf = _brute_force_f20_tree(snap1, acts1, rules, bud, DEFAULT_UNIVERSAL_OBJECTIVE)
        assert ex.solved is True and ex.exact_mode == "no_drink_exact"
        for i, (br, bg, bm6, bc1) in enumerate(bf):
            assert abs(ex.q_reward[i] - br) <= 1e-9, f"Case1 act {acts1[i]}: {ex.q_reward[i]} vs {br}"
            assert abs(ex.p_grad[i] - bg) <= 1e-9
            assert abs(ex.p_must6[i] - bm6) <= 1e-9
            assert abs(ex.p_c1[i] - bc1) <= 1e-9

    # Case 2: 含大量 Lv5 卡 + 1 张 Lv4 卡 -> 触发 visible_b=None (全 Lv5 页) 与 visible_b=b 混合双连强！
    H2, pools2 = _build_small_valid_H_pools(
        guide,
        r1_levels=[(1, 6, 5), (2, 6, 5), (2, 6, 5), (2, 0, 4)],
        r2_levels=[(1, 6, 5), (2, 6, 5)],
        r3_levels=[(2, 0, 5)],
    )
    snap2, acts2 = _make_synthetic_f20_shop(
        world, guide, setup,
        H=H2, pools=pools2, notes=(20,) * 13,
        coins=180, free_enhance=False, paid_index=0,
        eBel=((2, 1, Fraction(2, 5)), (3, 2, Fraction(3, 5))),
        goods=(),
    )
    ex2 = solve_f20_exact(snap2, acts2, rules, ModifierBudget(5, 15), DEFAULT_UNIVERSAL_OBJECTIVE)
    bf2 = _brute_force_f20_tree(snap2, acts2, rules, ModifierBudget(5, 15), DEFAULT_UNIVERSAL_OBJECTIVE)
    assert ex2.solved is True
    for i, (br, bg, bm6, bc1) in enumerate(bf2):
        assert abs(ex2.q_reward[i] - br) <= 1e-9
        assert abs(ex2.p_grad[i] - bg) <= 1e-9
        assert abs(ex2.p_must6[i] - bm6) <= 1e-9
        assert abs(ex2.p_c1[i] - bc1) <= 1e-9

    # Case 3: 音符逼近 99 门控（96 + 5 = 101 后禁用第二格同音符）+ eBel 边界 (p_crit=0 与 p_crit=1)
    goods3 = (
        ShopGood(0, "note", 90016, 5, 90, 45, 0, 1, "INITIAL", False),
        ShopGood(1, "note", 90016, 5, 90, 45, 0, 1, "INITIAL", False),
    )
    notes3 = [20] * 13
    notes3[NOTE_INDEX[90016]] = 96
    for eBel3 in (((5, 0, Fraction(1)),), ((2, 3, Fraction(1)),)):
        snap3, acts3 = _make_synthetic_f20_shop(
            world, guide, setup,
            H=H1, pools=pools1, notes=tuple(notes3),
            coins=155, free_enhance=False, paid_index=0, eBel=eBel3, goods=goods3,
        )
        ex3 = solve_f20_exact(snap3, acts3, rules, ModifierBudget(5, 15), DEFAULT_UNIVERSAL_OBJECTIVE)
        bf3 = _brute_force_f20_tree(snap3, acts3, rules, ModifierBudget(5, 15), DEFAULT_UNIVERSAL_OBJECTIVE)
        assert ex3.solved is True
        for i, (br, bg, bm6, bc1) in enumerate(bf3):
            assert abs(ex3.q_reward[i] - br) <= 1e-9
            assert abs(ex3.p_grad[i] - bg) <= 1e-9
            assert abs(ex3.p_must6[i] - bm6) <= 1e-9
            assert abs(ex3.p_c1[i] - bc1) <= 1e-9


def test_f20_exact_matches_brute_force_single_no_reroll_drink(world_and_guide):
    """验证单次零重抽饮品（含 old_n==3 与 new_n>0、P/Q/h、k==len(pool) 非洗牌、买后 freeEnhance）<=1e-9 一致！"""
    world, guide, setup = world_and_guide
    rules = world.config.rules
    budget = ModifierBudget(5, 15)
    ensure_trainer_on_path()
    from stella.joint_current.world_aux import ShopGood

    # Case A: 常规 F20 满槽态 (c >= tau, old_n=3, new_n=0)，含通用饮品 + 主控饮品 + 音符 + freeEnhance!
    H_a, pools_a = _build_small_valid_H_pools(
        guide,
        r1_levels=[(1, 6, 5), (1, 6, 4), (2, 6, 5), (2, 6, 4), (2, 0, 2), (2, 0, 3)],
        r2_levels=[(1, 6, 5), (1, 4, 4), (2, 6, 5), (2, 0, 2), (2, 0, 3)],
        r3_levels=[(1, 6, 5), (2, 1, 5), (2, 1, 4), (2, 0, 2), (2, 0, 3)],
    )
    goods_a = (
        ShopGood(0, "drink", 0, 1, 200, 100, 1, 1, "INITIAL", False),
        ShopGood(1, "drink", 0, 1, 200, 100, 2, 1, "INITIAL", False),
        ShopGood(2, "note", 90016, 5, 90, 45, 0, 1, "INITIAL", False),
    )
    snap_a, acts_a = _make_synthetic_f20_shop(
        world, guide, setup,
        H=H_a, pools=pools_a, notes=(14, 14, 10, 10, 10, 12, 10, 0, 0, 0, 10, 14, 0),
        coins=130, free_enhance=True, paid_index=0,
        eBel=((1, 1, Fraction(1)),), goods=goods_a,
    )
    ex_a = solve_f20_exact(snap_a, acts_a, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
    bf_a = _brute_force_f20_tree(snap_a, acts_a, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
    assert ex_a.solved is True and ex_a.exact_mode == "single_no_reroll_drink_exact"
    for i, (br, bg, bm6, bc1) in enumerate(bf_a):
        assert abs(ex_a.q_reward[i] - br) <= 1e-9, f"Drink Case A act {acts_a[i]}: {ex_a.q_reward[i]} vs {br}"
        assert abs(ex_a.p_grad[i] - bg) <= 1e-9
        assert abs(ex_a.p_must6[i] - bm6) <= 1e-9
        assert abs(ex_a.p_c1[i] - bc1) <= 1e-9

    # Case B: new_n > 0（主控仅 1 张未满级卡 + 稀有池仅剩 2 张触发 k==len(pool) 非洗牌）+ (P=False, Q=True, h=4) 与 h=10!
    # r1: 学了 1 张稀有 (剩 2 张稀有), 学了 5 张普通且其中 4 张已满 6 级 -> c=6 (>=tau), u=2 (1 rare + 1 common) -> old_n=2, new_n=1;
    # 更极端：r1 学 1 张稀有 Lv6 + 5 张普通 (4 张 Lv6 + 1 张 Lv4) -> c=6, u=1 -> old_n=1, new_n=2，且 len(nr)=2 -> kr=2 命中 k==len(nr)!
    r1_lv = [
        (1, 6, 6),  # rare pool 剩 2 张
        (2, 6, 6), (2, 6, 6), (2, 6, 6), (2, 0, 6),
        (2, 6, 4),  # 唯一未满级 -> u=1, old_n=1, new_n=2!
    ]
    H_b, pools_b = _build_small_valid_H_pools(
        guide,
        r1_levels=r1_lv,
        r2_levels=[(1, 6, 5), (2, 6, 4)],  # c=2 (<tau=5) -> q_old=1/2 -> 随机 old_n in {0,1,2}!
        r3_levels=[(1, 6, 4)],             # c=1 -> q_old=0 -> new_n=3!
    )
    goods_b = (
        ShopGood(0, "drink", 0, 1, 200, 100, 2, 1, "INITIAL", False),
        ShopGood(1, "drink", 0, 1, 200, 100, 1, 1, "INITIAL", False),
    )
    for P_v, Q_v, h_v in ((False, True, 4), (True, False, 10)):
        snap_b, acts_b = _make_synthetic_f20_shop(
            world, guide, setup,
            H=H_b, pools=pools_b, notes=(25,) * 13,
            coins=125, free_enhance=False, paid_index=2,
            eBel=((3, 0, Fraction(1)),), goods=goods_b,
            P=P_v, Q=Q_v, h=h_v,
        )
        ex_b = solve_f20_exact(snap_b, acts_b, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
        bf_b = _brute_force_f20_tree(snap_b, acts_b, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
        assert ex_b.solved is True and ex_b.exact_mode == "single_no_reroll_drink_exact"
        for i, (br, bg, bm6, bc1) in enumerate(bf_b):
            assert abs(ex_b.q_reward[i] - br) <= 1e-9, (
                f"Drink Case B (P={P_v},Q={Q_v},h={h_v}) act {acts_b[i]}: {ex_b.q_reward[i]} vs {br}"
            )
            assert abs(ex_b.p_grad[i] - bg) <= 1e-9
            assert abs(ex_b.p_must6[i] - bm6) <= 1e-9
            assert abs(ex_b.p_c1[i] - bc1) <= 1e-9


def _mc_rollout_exact_continuation(
    snapshot: PublicStateSnapshot,
    root_action,
    world,
    rules,
    budget: ModifierBudget,
    obj_cfg: TieredObjectiveConfig,
    n_rollouts: int,
    rng_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """用真实 `FastJointEpisode` + `sim.sample_latent` 执行 N 次公开后验 MC 滚演（后续节点走精确最优选择）。"""
    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim
    from stella.joint_current import note_kernel as nk
    from stella.joint_current.world import JointRoot
    from stellalab.env import FlexPreset
    from stellalab.fast_env import FastJointEpisode

    preset = FlexPreset("mc_check", snapshot.original_pools, "mc_check")
    root = JointRoot(
        core=snapshot.core,
        notes=snapshot.notes,
        setup=snapshot.setup,
        original_pools=snapshot.original_pools,
        concerto_weight=snapshot.concerto_weight,
        full_stock=snapshot.full_stock,
        shelf_generation=snapshot.shelf_generation,
        shelf_cause=snapshot.shelf_cause,
    )
    note_pools = nk.pools_for(snapshot.setup, world.config.note_config)
    drop_nids = tuple(nk.NOTE_IDS[i] for i in note_pools.D)

    # 缓存后续 SHOP 精确解，使 N=2000 滚演毫秒级完成
    shop_val_cache: dict[tuple, tuple[int, tuple[float, float, float, float]]] = {}

    def _optimal_shop_action_and_val(state, acts):
        c = state.core
        key = (
            c.coins, c.paidIndex, c.freeEnhance, c.H, c.pools, state.notes,
            tuple((g.sid, g.purchased) for g in state.full_stock), c.eBel,
        )
        hit = shop_val_cache.get(key)
        if hit is not None:
            return hit
        ex = solve_f20_exact(PublicStateSnapshot.from_joint_root(state), acts, rules, budget, obj_cfg)
        assert ex.solved
        bi = ex.best_action_index
        res = (bi, (float(ex.q_reward[bi]), float(ex.p_grad[bi]), float(ex.p_must6[bi]), float(ex.p_c1[bi])))
        shop_val_cache[key] = res
        return res

    r_arr = np.empty(n_rollouts, dtype=np.float64)
    g_arr = np.empty(n_rollouts, dtype=np.float64)
    m6_arr = np.empty(n_rollouts, dtype=np.float64)
    c1_arr = np.empty(n_rollouts, dtype=np.float64)

    for m in range(n_rollouts):
        rng = Random(rng_seed + m * 1009)
        ep = object.__new__(FastJointEpisode)
        ep.preset = preset
        ep.config = world.config
        ep.steps = 0
        ep.state = root
        ep._latent = sim.sample_latent(snapshot.core, rng)
        ep._note_latent = None
        ep._opening_observation_pending = None
        ep._belief_cache = None
        ep._actions_cache = None
        ep._note_pools = note_pools
        ep._drop_pool_nids = drop_nids
        ep.strict_live_events = True
        ep._rng = rng
        ep._note_rng = Random(rng_seed + m * 1009 + 7)

        ep.step(root_action)
        while not ep.done:
            acts = ep.actions
            if len(acts) == 1:
                ep.step(acts[0])
                continue
            ph = ep.state.core.phase
            if ph == "SHOP":
                bi, _ = _optimal_shop_action_and_val(ep.state, acts)
                ep.step(acts[bi])
            elif ph in ("ENHANCE_PAGE", "PAGE"):
                # 精确一步前瞻到返回后的 SHOP，选择最优卡（与 Expectimax 一致）
                best_a = acts[0]
                best_v = (-1e18, 0.0, 0.0, 0.0)
                for a in acts:
                    if a.kind != "SELECT":
                        continue
                    nxt_core = sim._select(ep.state.core, a.index)
                    nxt_state = replace(ep.state, core=nxt_core)
                    nxt_acts = world.legal_actions(nxt_state)
                    _, v = _optimal_shop_action_and_val(nxt_state, nxt_acts)
                    if v > best_v:
                        best_v = v
                        best_a = a
                ep.step(best_a)
            else:
                raise AssertionError(f"Unexpected phase {ph} in F20 shop rollout")

        ev = evaluate_terminal_state(
            ep.state.core.H,
            ep.state.core.pools,
            ep.state.notes,
            ep.state.setup.main_disc_ids,
            rules,
            budget,
            obj_cfg,
        )
        r_arr[m] = float(ev.tiered_reward)
        g_arr[m] = 1.0 if ev.mod_graduated else 0.0
        m6_arr[m] = 1.0 if ev.mod_all_must6 else 0.0
        c1_arr[m] = 1.0 if ev.mod_all_concerto_lv1 else 0.0

    return r_arr, g_arr, m6_arr, c1_arr


@pytest.mark.skipif(not RSI_V2_NPZ.is_file(), reason="Exported RSI v2 npz not present")
def test_f20_exact_statistical_parity_vs_2000_mc_on_dev_states(world_and_guide):
    """在 DEV_SEED=2026970000 真实 F20 低币状态上（含 no_drink 与 single_no_reroll_drink）与 N=2000 FastJointEpisode MC 对拍 (< 3*SE)。"""
    world, guide, setup = world_and_guide
    rules = world.config.rules
    policy = BatchedNumpyPolicy.load(RSI_V2_NPZ, pretranspose=True)
    budget = ModifierBudget(5, 15)

    # 从 DEV_SEED 真实对局中各收集 1 个非平凡的 no_drink_exact（含 ENHANCE）与 single_no_reroll_drink_exact（含 BUY）
    found: dict[str, tuple[PublicStateSnapshot, tuple, F20ExactResult]] = {}
    for g in range(64):
        if len(found) >= 2:
            break
        ep = make_fast_joint_episode(guide.pools, seed=DEV_SEED + g, setup=setup)
        while not ep.done:
            c = ep.state.core
            if (
                c.phase == "SHOP"
                and c.shopOrdinal == 4
                and c.restocks == 0
                and c.shopReturnPhase == "END"
                and len(ep.actions) >= 2
            ):
                snap = PublicStateSnapshot.from_joint_root(ep.state)
                ex = solve_f20_exact(snap, ep.actions, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
                if ex.solved:
                    kinds = {a.kind for a in ep.actions}
                    if ex.exact_mode == "no_drink_exact" and "ENHANCE" in kinds and "no_drink_exact" not in found:
                        found["no_drink_exact"] = (snap, ep.actions, ex)
                    if (
                        ex.exact_mode == "single_no_reroll_drink_exact"
                        and "BUY" in kinds
                        and "single_no_reroll_drink_exact" not in found
                    ):
                        found["single_no_reroll_drink_exact"] = (snap, ep.actions, ex)
            if len(ep.actions) == 1:
                ep.step(ep.actions[0])
            else:
                feat = encode_joint_menu(ep.state, ep.actions, rules, budget)
                pred = policy.predict_encoded(feat)
                ep.step(ep.actions[int(np.argmax(pred["q"]))])

    assert "no_drink_exact" in found, "Expected to find a real DEV F20 no_drink_exact state with ENHANCE"
    assert "single_no_reroll_drink_exact" in found, (
        "Expected to find a real DEV F20 single_no_reroll_drink_exact state with BUY"
    )

    n_mc = 2000
    for tag, (snap, acts, ex) in found.items():
        # 验证每个随机根动作（ENHANCE / BUY）以及至少一个确定性动作（LEAVE / BUY_NOTE）
        for ai, act in enumerate(acts):
            if act.kind not in ("ENHANCE", "BUY", "LEAVE", "BUY_NOTE"):
                continue
            r_mc, g_mc, m6_mc, c1_mc = _mc_rollout_exact_continuation(
                snap, act, world, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE,
                n_rollouts=n_mc, rng_seed=20261209 + ai * 97 + (0 if tag == "no_drink_exact" else 50000),
            )
            for name, exact_v, samples in (
                ("q_reward", ex.q_reward[ai], r_mc),
                ("p_grad", ex.p_grad[ai], g_mc),
                ("p_must6", ex.p_must6[ai], m6_mc),
                ("p_c1", ex.p_c1[ai], c1_mc),
            ):
                mean_mc = float(samples.mean())
                se_mc = float(samples.std(ddof=1) / math.sqrt(n_mc))
                tol = max(3.0 * se_mc, 1e-6)
                diff = abs(float(exact_v) - mean_mc)
                assert diff <= tol, (
                    f"[{tag}] act={act.kind} {name}: exact={exact_v:.6f} vs mc={mean_mc:.6f} "
                    f"(diff={diff:.6f} > 3*SE={tol:.6f})"
                )


@pytest.mark.skipif(not RSI_V2_NPZ.is_file(), reason="Exported RSI v2 npz not present")
def test_f20_exact_latency_and_32_dev_games_coverage(world_and_guide):
    """在 32 局 DEV_SEED 真实对局上统计 F20 SHOP 精确求解覆盖率与延迟基准（目标典型延迟 < 20 ms）。"""
    world, guide, setup = world_and_guide
    rules = world.config.rules
    policy = BatchedNumpyPolicy.load(RSI_V2_NPZ, pretranspose=True)
    budget = ModifierBudget(5, 15)

    total_f20_shop = 0
    restock0_f20_shop = 0
    solved_total = 0
    solved_no_drink = 0
    solved_1drink = 0
    games_with_solved = 0
    unsolved_reasons: Counter[str] = Counter()
    latencies_ms: list[float] = []
    states_list: list[int] = []

    for g in range(32):
        ep = make_fast_joint_episode(guide.pools, seed=DEV_SEED + g, setup=setup)
        game_hit = False
        while not ep.done:
            c = ep.state.core
            if c.phase == "SHOP" and c.shopOrdinal == 4 and len(ep.actions) >= 2:
                total_f20_shop += 1
                if c.restocks == 0:
                    restock0_f20_shop += 1
                snap = PublicStateSnapshot.from_joint_root(ep.state)
                ex = solve_f20_exact(snap, ep.actions, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
                if ex.solved:
                    solved_total += 1
                    game_hit = True
                    latencies_ms.append(ex.elapsed_ms)
                    states_list.append(ex.states_expanded)
                    if ex.exact_mode == "no_drink_exact":
                        solved_no_drink += 1
                    else:
                        solved_1drink += 1
                else:
                    unsolved_reasons[ex.reason.split(":", 1)[0]] += 1

            if len(ep.actions) == 1:
                ep.step(ep.actions[0])
            else:
                feat = encode_joint_menu(ep.state, ep.actions, rules, budget)
                pred = policy.predict_encoded(feat)
                ep.step(ep.actions[int(np.argmax(pred["q"]))])
        if game_hit:
            games_with_solved += 1

    assert total_f20_shop > 0
    assert solved_total > 0
    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    avg_ms = float(lat_arr.mean())
    p50_ms = float(np.percentile(lat_arr, 50))
    p95_ms = float(np.percentile(lat_arr, 95))
    max_ms = float(lat_arr.max())
    max_states_seen = max(states_list)

    print(
        f"\n[F20 Exact 32-DEV Coverage] "
        f"all_f20_shop={solved_total}/{total_f20_shop} ({solved_total/total_f20_shop*100:.1f}%) | "
        f"restock0_f20_shop={solved_total}/{max(1, restock0_f20_shop)} "
        f"({solved_total/max(1, restock0_f20_shop)*100:.1f}%) | "
        f"games_hit={games_with_solved}/32 ({games_with_solved/32*100:.1f}%) | "
        f"mode(no_drink={solved_no_drink}, 1drink_no_rr={solved_1drink}) | "
        f"unsolved={dict(unsolved_reasons)} | "
        f"lat_ms(avg={avg_ms:.2f}, p50={p50_ms:.2f}, p95={p95_ms:.2f}, max={max_ms:.2f}) | "
        f"max_states={max_states_seen}"
    )
    assert avg_ms < 20.0, f"Expected avg latency < 20 ms, got {avg_ms:.2f} ms"
    assert p95_ms < 20.0, f"Expected p95 latency < 20 ms, got {p95_ms:.2f} ms"


def test_f20_exact_allow_buy_note_false_and_enforce_score_gate_parity(world_and_guide, tmp_path: Path):
    """验证 allow_buy_note=False 贯穿 F20 精确求解递归 DP（含先 ENHANCE 后回 SHOP 的子树）以及 enforce_score_gate=True 三后端一致。"""
    ensure_trainer_on_path()
    from integrated_r3.stella.environment import Action
    from integrated_r3.stella.vendor import stella_sim as sim
    from stella.joint_current.world_aux import ShopGood
    from stellalab.native_sim import is_native_sim_available
    from stellalab.online_search import (
        NativeRolloutBackend,
        OnlineSearchConfig,
        OnlineZGatedSearcher,
        PythonPublicRolloutBackend,
        SearchTriggerConfig,
    )
    from stellalab.stage_maa_dropin import make_synthetic_v4_dual_stage_npz

    world, guide, setup = world_and_guide
    rules = world.config.rules
    budget = ModifierBudget(5, 12)

    # 构造全部 must6 已满、光之音 (90022) 恰差 15 枚（万籁 note_budget=12 单独修不动；买下货架 5 枚 90022 后缺口降为 10 <= 12 即可满 6x Lv1！）
    perfect_H = []
    rem_pools = []
    for pi, p in enumerate(guide.pools):
        role = pi // 2 + 1
        qual = pi % 2 + 1
        m6 = sum(1 for t in p if t == 6)
        if m6 > 0:
            perfect_H.append((role, qual, 6, 6, m6))
        rem_pools.append(tuple(t for t in p if t != 6))
    # 留 1 张未满 6 级的副卡让免费 ENHANCE 合法，从而测试 ENHANCE -> ENHANCE_PAGE -> SELECT -> 回 SHOP 后的 DP 子节点！
    perfect_H.append((2, 2, 0, 4, 1))
    rem_pools[3] = rem_pools[3][1:] if rem_pools[3] else ()

    base_core = sim.initial_from_pools(guide.pools)
    f20_core = replace(
        base_core,
        phase="SHOP",
        floor=20,
        node=46,
        shopOrdinal=4,
        shopReturnPhase="END",
        coins=80,
        restocks=0,
        freeEnhance=True,
        paidIndex=0,
        H=tuple(perfect_H),
        pools=tuple(rem_pools),
        stock=((0, 0, 0), (0, 0, 0)),
        source=None,
        offer=(),
    )
    from stellalab.modifiers import extract_concerto_tables

    ctables = extract_concerto_tables(rules, setup.main_disc_ids)
    floors = [0] * 13
    for grp in ctables:
        for ni, cnt in grp[0]:
            floors[ni] = max(floors[ni], cnt)
    assert floors[NOTE_INDEX[90022]] == 15
    notes_list = list(floors)
    notes_list[NOTE_INDEX[90022]] = 0  # 缺口 15 > note_budget(12)，买 5 枚后缺口 10 <= 12
    notes_list[0] = max(notes_list[0], floors[0] + 30)  # 充足可拆供给

    lux_good = ShopGood(
        sid=0, type="note", note_id=90022, quantity=5, base_price=90, price=72, role=0, generation=1, cause="INITIAL", purchased=False
    )
    snap = PublicStateSnapshot(
        core=f20_core,
        notes=tuple(notes_list),
        setup=setup,
        original_pools=guide.pools,
        full_stock=(lux_good,),
    )
    acts_no_root_note = (
        Action("ENHANCE", index=0, price=0, type=0),
        Action("LEAVE", index=0, price=0, type=0),
    )

    # allow_buy_note=True 时：先免费 ENHANCE 回到 SHOP 仍能买下货架上的 90022 达成 100% 毕业，而直接 LEAVE 为 0%！
    ex_allow = solve_f20_exact(snap, acts_no_root_note, rules, budget, guide.objective, allow_buy_note=True)
    assert ex_allow.solved is True
    assert float(ex_allow.p_grad[0]) == pytest.approx(1.0)
    assert float(ex_allow.p_grad[1]) == pytest.approx(0.0)

    # allow_buy_note=False 时：即便先免费 ENHANCE 回到 SHOP，DP 内部也严禁买音符，因此 ENHANCE 与 LEAVE 毕业率均为 0！
    ex_forbid = solve_f20_exact(snap, acts_no_root_note, rules, budget, guide.objective, allow_buy_note=False)
    assert ex_forbid.solved is True
    assert float(ex_forbid.p_grad[0]) == pytest.approx(0.0)
    assert float(ex_forbid.p_grad[1]) == pytest.approx(0.0)

    # enforce_score_gate=True 三后端一致性校验：构造 build_score < 5800 且依赖臻藏之酿修补才能满 must6 的状态
    low_score_pools = ((6, 0, 0), (0,) * 9, (0, 0, 0), (0,) * 9, (0, 0, 0), (0,) * 9)
    low_score_H = ((1, 1, 6, 4, 1), (2, 2, 0, 3, 1))
    low_score_rem = ((0, 0), (0,) * 9, (0, 0, 0), (0,) * 8, (0, 0, 0), (0,) * 9)
    low_notes = tuple(floors)  # 仅满足 Lv1 协奏但总构筑分 < 5800
    ev_check = evaluate_terminal_state(
        low_score_H, low_score_rem, low_notes, setup.main_disc_ids, rules, ModifierBudget(5, 15), guide.objective, enforce_score_gate=False
    )
    assert ev_check.build_score_estimate < 5800
    assert ev_check.mod_graduated is True

    low_score_cap = sum(sum(r) for r in low_score_pools)
    low_shop_core = replace(f20_core, cap=low_score_cap, coins=10, freeEnhance=False, H=low_score_H, pools=low_score_rem)
    low_shop_snap = PublicStateSnapshot(
        core=low_shop_core,
        notes=low_notes,
        setup=setup,
        original_pools=low_score_pools,
        full_stock=(lux_good,),
    )
    acts_low = (Action("LEAVE", index=0, price=0, type=0),)
    ex_ungated = solve_f20_exact(
        low_shop_snap, acts_low, rules, ModifierBudget(5, 15), guide.objective, enforce_score_gate=False
    )
    ex_gated = solve_f20_exact(
        low_shop_snap, acts_low, rules, ModifierBudget(5, 15), guide.objective, enforce_score_gate=True
    )
    assert float(ex_ungated.p_grad[0]) == pytest.approx(1.0)
    assert float(ex_gated.p_grad[0]) == pytest.approx(0.0)

    py_back = PythonPublicRolloutBackend(config=world.config, enforce_score_gate=True)
    synth_npz = tmp_path / "synth_f20_gate.npz"
    make_synthetic_v4_dual_stage_npz(synth_npz, seed=905)
    pol = BatchedNumpyPolicy.load(synth_npz, pretranspose=True)
    scfg = OnlineSearchConfig(
        use_f20_exact=True,
        trigger=SearchTriggerConfig(enabled_phases=("SHOP",), min_floor=19, max_floor=20, max_q_gap=None),
    )
    low_shop_two_acts = (
        Action("BUY_NOTE", index=1, price=72, type=90022),
        Action("LEAVE", index=0, price=0, type=0),
    )
    low_shop_80c = replace(low_shop_snap, core=replace(low_shop_core, coins=80))
    dec_gated = OnlineZGatedSearcher(pol, py_back, scfg).decide(
        low_shop_80c, low_shop_two_acts, rules, ModifierBudget(5, 15), guide.objective, allow_buy_note=True
    )
    assert dec_gated.actual_backend == "f20_exact"

    # PythonPublicRolloutBackend 与 NativeRolloutBackend 在 enforce_score_gate=True 下终局评估一致
    end_snap = replace(low_shop_snap, core=replace(low_shop_core, phase="END"), full_stock=())
    h_py = py_back.spawn_from_public_state(end_snap, ModifierBudget(5, 15), guide.objective, num_particles=2, crn_seed=77)
    try:
        ev_py = py_back.batch_terminal_eval(h_py)
        assert float(ev_py.graduated[0]) == 0.0
    finally:
        py_back.close(h_py)

    if is_native_sim_available():
        nat_back = NativeRolloutBackend(rules=rules, enforce_score_gate=True, num_threads=2)
        h_nat = nat_back.spawn_from_public_state(end_snap, ModifierBudget(5, 15), guide.objective, num_particles=2, crn_seed=77)
        try:
            ev_nat = nat_back.batch_terminal_eval(h_nat)
            assert float(ev_nat.graduated[0]) == 0.0
            assert float(ev_nat.tiered_reward[0]) == pytest.approx(float(ev_py.tiered_reward[0]))
        finally:
            nat_back.close(h_nat)
            nat_back.close_nn()
