"""纯 NumPy 条件化联合特征提取器（同时服务 Colab PyTorch 训练与 MaaStellaSora 纯 NumPy 部署）。

设计原则：
1. 复用 Cadenza-II 经 238 轮验证的纯潜能 958 维公开特征（经 encode_pure_actions_flex 解除 72~144 cap 限制）；
2. 补充精确的音符/协奏状态、商店货架、事件选项、以及基于臻藏之酿(0/5)与万籁之音(0/15)实时求解的
   「修补态特征（Modifier-Aware State Features）」；
3. 为菜单中的每个合法动作构造低延迟、高信息密度的「动作语义 + 一步前瞻精算增量特征」，
   使模型一眼看穿：0->1 解锁、必满 6 级推进、跨角色血包(+1 自由潜能)、买音符点亮 1 级协奏、
   事件扣音符是否击穿安全冗余等关键博弈。
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np

from . import ensure_trainer_on_path
from .env import encode_pure_actions_flex
from .modifiers import (
    MAX_POTENTIAL_LEVEL,
    NOTE_INDEX,
    extract_concerto_tables,
    optimize_notes_with_melody,
    optimize_potentials_with_brew,
)
from .objectives import ModifierBudget, items_from_state

# 固定维度常量（用于校验训练与推理严格一致；v2 尾部追加 12/8 维商店留币经济特征，RSI 尾部追加 [76:80] 4 维 8/7/7 卡槽预警，v4 尾部追加 [160:172] & [80:88] 12/8 维显式机制特征，前 148/68/76/160/80 维逐字节兼容）
COND_STATE_DIM = 172
COND_ACTION_DIM = 88

# 可选 C++17 加速核开关（不可用时自动透明回退纯 Python，确保 MaaStellaSora 零外部依赖）
_USE_FAST_CPP: bool = True


def set_fast_cpp_enabled(enabled: bool) -> None:
    """开启或关闭 encode_joint_menu 的可选 C++17 快速后端。"""
    global _USE_FAST_CPP
    _USE_FAST_CPP = bool(enabled)


def _get_fast_bridge():
    """惰性探测可选 C++17 fast_bridge；未安装或未编译时静默返回 None。"""
    try:
        from . import fast_bridge
    except Exception:
        return None
    try:
        if fast_bridge.is_native_available():
            return fast_bridge
    except Exception:
        return None
    return None


def is_fast_cpp_active() -> bool:
    """当前进程是否实际启用了可用的 C++17 快速后端。"""
    return bool(_USE_FAST_CPP and _get_fast_bridge() is not None)


@lru_cache(maxsize=1)
def _load_sim_constants() -> tuple[tuple, tuple[int, ...], tuple[int, ...]]:
    """加载公开规则表常量 (ROUTE, PRICES, DRINK_PRICES)，零未来信息泄漏且兼容独立部署。"""
    try:
        ensure_trainer_on_path()
        from integrated_r3.stella.vendor import stella_sim as sim

        return sim.ROUTE, sim.PRICES, sim.DRINK_PRICES
    except Exception:
        from climb_tower_neural import stella_sim as sim

        return sim.ROUTE, sim.PRICES, sim.DRINK_PRICES


def _compute_shop_economy(core, note_meta: dict) -> dict[str, float]:
    """仅基于公开状态与公开规则表 (ROUTE / PRICES / DRINK_PRICES) 计算商店留币经济特征。"""
    route, prices, drink_prices = _load_sim_constants()
    phase = core.phase
    src = core.source
    in_shop_or_shop_page = bool(
        phase == "SHOP"
        or (
            phase in ("PAGE", "ENHANCE_PAGE")
            and src is not None
            and src.returnPhase == "SHOP"
        )
    )
    start_idx = max(0, int(core.node) - 1)
    future_route = route[start_idx:]
    future_shops = sum(1 for kind, _fl, _arg in future_route if kind == "SHOP")

    if in_shop_or_shop_page:
        shops_remaining = min(4, 1 + future_shops)
        battle_coins_before_next_shop = 0.0
    else:
        shops_remaining = min(4, future_shops)
        if future_shops > 0:
            bc = 0.0
            for kind, _fl, arg in future_route:
                if kind == "SHOP":
                    break
                if kind == "BATTLE":
                    bc += float(arg)
            battle_coins_before_next_shop = bc
        else:
            battle_coins_before_next_shop = 0.0

    if in_shop_or_shop_page:
        paid_idx = min(max(int(core.paidIndex), 0), 3)
        shop_enhance_reserve = float(sum(prices[k] for k in range(paid_idx, 3)))
        stock = core.stock
        drink_res = sum(float(drink_prices[j]) * int(stock[1][j]) for j in range(3))
        if int(stock[0][0]) > 0:
            drink_res += 100.0
        shop_drink_reserve = float(min(500.0, drink_res))
    elif shops_remaining > 0:
        shop_enhance_reserve = 360.0
        shop_drink_reserve = 300.0
    else:
        shop_enhance_reserve = 0.0
        shop_drink_reserve = 0.0

    note_reserve = (
        144.0
        if (not note_meta["mel_res"].all_lv1_after and shops_remaining > 0)
        else 0.0
    )
    safe_reserve = shop_enhance_reserve + shop_drink_reserve + note_reserve
    projected_shop_coins = float(core.coins) + battle_coins_before_next_shop

    return {
        "in_shop_or_shop_page": float(in_shop_or_shop_page),
        "battle_coins_before_next_shop": float(battle_coins_before_next_shop),
        "shops_remaining": float(shops_remaining),
        "shop_enhance_reserve": float(shop_enhance_reserve),
        "shop_drink_reserve": float(shop_drink_reserve),
        "note_reserve": float(note_reserve),
        "safe_reserve": float(safe_reserve),
        "projected_shop_coins": float(projected_shop_coins),
    }

ACTION_KIND_LIST = (
    "SELECT",
    "REROLL",
    "BUY",
    "BUY_NOTE",
    "ENHANCE",
    "RESTOCK",
    "LEAVE",
    "EVENT_OPTION",
    "SKIP_EVENT",
)
ACTION_KIND_INDEX = {k: i for i, k in enumerate(ACTION_KIND_LIST)}


def _compute_potential_brew_summary(H, pools, pot_budget: int) -> tuple[np.ndarray, dict]:
    """提取潜能侧「必满 6 级 & 跨角色血包」精确状态摘要（20 维）。"""
    items = items_from_state(H, pools)
    must6 = [it for it in items if it.must_max6]
    sec = [it for it in items if (0 < it.target < MAX_POTENTIAL_LEVEL)]
    waste = [it for it in items if it.target == 0]

    m6_total = len(must6)
    m6_unacq = sum(1 for it in must6 if it.actual == 0)
    m6_unlocked = m6_total - m6_unacq
    m6_maxed_raw = sum(1 for it in must6 if it.actual >= MAX_POTENTIAL_LEVEL)
    m6_unlocked_def = sum(MAX_POTENTIAL_LEVEL - it.actual for it in must6 if 1 <= it.actual < MAX_POTENTIAL_LEVEL)
    m6_total_def = sum(MAX_POTENTIAL_LEVEL - it.actual for it in must6)

    # 跨角色可拆血包（按优先级：非目标废牌 >=2 级 + 超出目标溢余 + 次要目标 >=2 级）
    waste_bloodbag = sum(max(0, it.actual - 1) for it in waste)
    overflow_bloodbag = sum(max(0, it.actual - it.target) for it in sec)
    sec_bloodbag = sum(max(0, min(it.actual, it.target) - 1) for it in sec)
    total_non_m6_bloodbag = waste_bloodbag + overflow_bloodbag + sec_bloodbag

    # 精确调用臻藏修补求解器（当前瞬时局面如果立刻结算能修到什么程度）
    brew_res = optimize_potentials_with_brew(items, budget=pot_budget)
    m6_maxed_after = brew_res.must6_maxed_after
    m6_def_after = sum(
        MAX_POTENTIAL_LEVEL - lv
        for it, lv in zip(items, brew_res.modified_levels)
        if it.must_max6
    )
    m6_unlocked_def_after = sum(
        MAX_POTENTIAL_LEVEL - lv
        for it, lv in zip(items, brew_res.modified_levels)
        if it.must_max6 and it.actual >= 1
    )

    # 按角色统计已学槽位数（用于识别 8/7/7 与 867 控池临界态！）
    role_learned = [0, 0, 0]
    role_maxed = [0, 0, 0]
    role_m6_unacq = [0, 0, 0]
    lead_unmaxed_u = 0
    for it in items:
        r = it.role - 1
        if it.actual >= 1:
            role_learned[r] += 1
            if r == 0 and it.actual < MAX_POTENTIAL_LEVEL:
                lead_unmaxed_u += 1
        if it.actual >= MAX_POTENTIAL_LEVEL:
            role_maxed[r] += 1
        if it.must_max6 and it.actual == 0:
            role_m6_unacq[r] += 1

    vec = np.array(
        [
            m6_total / 16.0,
            m6_unacq / 16.0,
            float(m6_unacq == 0),
            m6_maxed_raw / max(1, m6_total),
            m6_maxed_after / max(1, m6_total),
            float(brew_res.all_must6_maxed_before),
            float(brew_res.all_must6_maxed_after),
            m6_unlocked_def / 40.0,
            m6_unlocked_def_after / 40.0,
            m6_total_def / 60.0,
            m6_def_after / 60.0,
            min(waste_bloodbag, 10) / 10.0,
            min(total_non_m6_bloodbag, 10) / 10.0,
            min(waste_bloodbag + overflow_bloodbag, pot_budget) / 5.0 if pot_budget > 0 else 0.0,
            role_learned[0] / 8.0,
            role_learned[1] / 7.0,
            role_learned[2] / 7.0,
            role_m6_unacq[0] / 8.0,
            role_m6_unacq[1] / 7.0,
            role_m6_unacq[2] / 7.0,
        ],
        dtype=np.float32,
    )
    meta = {
        "m6_unacq": m6_unacq,
        "m6_unlocked_def": m6_unlocked_def,
        "waste_bloodbag": waste_bloodbag + overflow_bloodbag,
        "brew_res": brew_res,
        "role_learned": tuple(role_learned),
        "role_maxed": tuple(role_maxed),
        "role_m6_unacq": tuple(role_m6_unacq),
        "lead_unmaxed_u": lead_unmaxed_u,
    }
    return vec, meta


def _compute_role_counts_fast(H, pools) -> tuple[tuple[int, int, int], tuple[int, int, int], int]:
    """零依赖 O(|H|+|pools|) 统计 (role_learned, role_m6_unacq, lead_unmaxed_u)，供 fast_bridge 尾部拼装复用。"""
    rl0 = rl1 = rl2 = 0
    m6u0 = m6u1 = m6u2 = 0
    lead_u = 0
    for row in H:
        role = int(row[0])
        target = int(row[2])
        actual = int(row[3])
        count = int(row[4])
        if actual >= 1:
            if role == 1:
                rl0 += count
                if actual < MAX_POTENTIAL_LEVEL:
                    lead_u += count
            elif role == 2:
                rl1 += count
            elif role == 3:
                rl2 += count
        elif target == MAX_POTENTIAL_LEVEL:
            if role == 1:
                m6u0 += count
            elif role == 2:
                m6u1 += count
            elif role == 3:
                m6u2 += count
    for pool_idx, pool in enumerate(pools):
        r = pool_idx // 2
        cnt_m6 = 0
        for t in pool:
            if int(t) == MAX_POTENTIAL_LEVEL:
                cnt_m6 += 1
        if cnt_m6:
            if r == 0:
                m6u0 += cnt_m6
            elif r == 1:
                m6u1 += cnt_m6
            else:
                m6u2 += cnt_m6
    return (rl0, rl1, rl2), (m6u0, m6u1, m6u2), lead_u


def _compute_v4_mechanism_tail(
    state,
    actions: Sequence,
    role_learned: tuple[int, int, int],
    role_m6_unacq: tuple[int, int, int],
    lead_unmaxed_u: int,
) -> tuple[np.ndarray, np.ndarray]:
    """计算 v4 尾部显式机制特征：cond_state[160:172] (12 维) 与 cond_actions[:, 80:88] (8 维)，严格零未来信息泄漏。"""
    core = state.core
    phase = core.phase
    shop_ord = int(core.shopOrdinal)
    restocks = int(core.restocks)
    coins = int(core.coins)

    rl0, rl1, rl2 = role_learned
    m6u0 = role_m6_unacq[0]
    c1_collapse = (rl0 >= 6) and (m6u0 > 0) and (min(rl1, rl2) <= 4)

    spec_drinks_on_shelf = 0
    ord_drinks_on_shelf = 0
    if phase == "SHOP":
        for g in state.goods:
            if getattr(g, "purchased", getattr(g, "bought", False)):
                continue
            g_type = getattr(g, "type", "")
            if g_type == "note":
                continue
            g_role = getattr(g, "role", None)
            if g_role is None or int(g_role) == 0:
                g_role = 2 if g_type == "specified_drink" else 1
            else:
                g_role = int(g_role)
            if g_role == 2:
                spec_drinks_on_shelf += 1
            elif g_role == 1:
                ord_drinks_on_shelf += 1

    offer = core.offer
    page_has_lv0_must6 = False
    page_has_rare_lv0_must6 = False
    if phase == "PAGE" and offer:
        for is_new, _role, quality, target, old_lv, _new_lv, _pool_idx in offer:
            if is_new == 1 and old_lv == 0 and target == MAX_POTENTIAL_LEVEL:
                page_has_lv0_must6 = True
                if quality == 1:
                    page_has_rare_lv0_must6 = True

    if shop_ord < 4 and m6u0 > 0:
        if restocks == 0:
            restock_risk = 1.0
        elif restocks == 1:
            restock_risk = 0.5
        else:
            restock_risk = 0.0
    else:
        restock_risk = 0.0

    cs_tail = np.array(
        [
            1.0 if c1_collapse else 0.0,
            (m6u0 / 4.0) if rl0 >= 6 else 0.0,
            min(rl0 / 6.0, 1.5),
            restocks / 2.0,
            restock_risk,
            1.0 if (shop_ord == 4 and phase == "SHOP" and spec_drinks_on_shelf == 0 and m6u0 > 0) else 0.0,
            min(spec_drinks_on_shelf, 3) / 3.0,
            min(ord_drinks_on_shelf, 4) / 4.0,
            1.0 if page_has_lv0_must6 else 0.0,
            1.0 if page_has_rare_lv0_must6 else 0.0,
            1.0 if (shop_ord == 4 and restocks == 0 and coins <= 500) else 0.0,
            lead_unmaxed_u / 6.0,
        ],
        dtype=np.float32,
    )

    n_a = len(actions)
    ca_tail = np.zeros((n_a, 8), dtype=np.float32)
    src = core.source
    src_targets_lead = (src is not None) and (src.roleMode == "main" or src.boundRole == 1)
    n_offer = len(offer)

    for i, a in enumerate(actions):
        kind = a.kind
        is_lv0_m6 = False
        is_rare_lv0_m6 = False
        if phase == "PAGE" and kind == "SELECT" and 1 <= a.index <= n_offer:
            is_new, role, quality, target, old_lv, _new_lv, _pool_idx = offer[a.index - 1]
            if is_new == 1 and old_lv == 0 and target == MAX_POTENTIAL_LEVEL:
                is_lv0_m6 = True
                if quality == 1:
                    is_rare_lv0_m6 = True
            if is_new == 1 and role == 1 and target < MAX_POTENTIAL_LEVEL and rl0 >= 5 and m6u0 > 0:
                ca_tail[i, 6] = 1.0
        if is_lv0_m6:
            ca_tail[i, 0] = 1.0
            if is_rare_lv0_m6:
                ca_tail[i, 1] = 1.0
        elif page_has_lv0_must6:
            ca_tail[i, 2] = 1.0

        if kind == "RESTOCK" and shop_ord < 4 and restocks == 1 and m6u0 > 0:
            ca_tail[i, 3] = 1.0
        elif kind == "BUY":
            if a.type == 2 and rl0 >= 6 and m6u0 > 0:
                ca_tail[i, 4] = 1.0
            elif a.type == 1 and c1_collapse and spec_drinks_on_shelf > 0:
                ca_tail[i, 5] = 1.0
        elif kind == "REROLL" and phase == "PAGE" and src_targets_lead and m6u0 > 0 and not page_has_lv0_must6:
            ca_tail[i, 7] = 1.0

    return cs_tail, ca_tail


@lru_cache(maxsize=4096)
def _cached_note_summary(
    notes_tuple: tuple[int, ...],
    main_disc_ids: tuple[int, ...],
    drop_pool_tuple: tuple[int, ...],
    note_budget: int,
    rules_id: int,
    rules,
) -> tuple[np.ndarray, dict]:
    notes_arr = np.asarray(notes_tuple, dtype=np.float32)
    groups = extract_concerto_tables(rules, main_disc_ids)
    mel_res = optimize_notes_with_melody(notes_tuple, groups, budget=note_budget)

    lv1_req = np.zeros(13, dtype=np.float32)
    lv_next_req = np.zeros(13, dtype=np.float32)
    demand_freq = np.zeros(13, dtype=np.float32)
    for g_idx, lvl_reqs in enumerate(groups):
        if not lvl_reqs:
            continue
        for ni, cnt in lvl_reqs[0]:
            if cnt > lv1_req[ni]:
                lv1_req[ni] = cnt
            demand_freq[ni] += 1.0
        cur_lv = mel_res.concerto_levels_after[g_idx]
        if cur_lv < len(lvl_reqs):
            for ni, cnt in lvl_reqs[cur_lv]:
                if cnt > lv_next_req[ni]:
                    lv_next_req[ni] = cnt

    lv1_deficit = np.maximum(0.0, lv1_req - notes_arr)
    lv1_surplus = np.maximum(0.0, notes_arr - lv1_req)
    drop_pool = set(drop_pool_tuple)
    drop_mask = np.array([1.0 if (90011 + j) in drop_pool else 0.0 for j in range(13)], dtype=np.float32)

    per_note_feats = np.concatenate(
        [
            np.minimum(notes_arr, 99.0) / 60.0,
            lv1_deficit / 20.0,
            np.minimum(lv1_surplus, 40.0) / 40.0,
            demand_freq / 6.0,
            drop_mask,
        ]
    )

    conc_feats = np.zeros((6, 3), dtype=np.float32)
    for g_idx in range(min(6, len(groups))):
        lv_raw = mel_res.concerto_levels_before[g_idx]
        lv_mod = mel_res.concerto_levels_after[g_idx]
        lvl_reqs = groups[g_idx]
        if lv_mod < len(lvl_reqs):
            next_gap = sum(max(0, cnt - mel_res.modified_notes[ni]) for ni, cnt in lvl_reqs[lv_mod])
        else:
            next_gap = 0
        conc_feats[g_idx] = (lv_raw / 5.0, lv_mod / 5.0, min(next_gap, 45) / 45.0)

    total_lv1_deficit = float(lv1_deficit.sum())
    total_lv1_surplus = float(lv1_surplus.sum())
    total_notes = float(notes_arr.sum())
    global_note_feats = np.array(
        [
            mel_res.lv1_count_before / max(1, mel_res.total_groups),
            mel_res.lv1_count_after / max(1, mel_res.total_groups),
            float(mel_res.all_lv1_before),
            float(mel_res.all_lv1_after),
            sum(mel_res.concerto_levels_before) / 30.0,
            sum(mel_res.concerto_levels_after) / 30.0,
            min(total_lv1_deficit, 60.0) / 60.0,
            min(total_lv1_surplus, 80.0) / 80.0,
            min(total_notes, 180.0) / 180.0,
        ],
        dtype=np.float32,
    )

    vec = np.concatenate([per_note_feats, conc_feats.reshape(-1), global_note_feats])
    vec.setflags(write=False)
    meta = {
        "groups": groups,
        "mel_res": mel_res,
        "lv1_req": lv1_req,
        "lv1_deficit": lv1_deficit,
        "lv1_surplus": lv1_surplus,
        "total_lv1_surplus": total_lv1_surplus,
        "demand_freq": demand_freq,
    }
    return vec, meta


def _compute_note_concerto_summary(
    notes: Sequence[int],
    setup,
    rules,
    note_budget: int,
) -> tuple[np.ndarray, dict]:
    """提取 13 维音符 + 6 条协奏 + 万籁之音精确修补态特征（92 维，带高频 LRU 缓存）。"""
    return _cached_note_summary(
        tuple(int(x) for x in notes),
        tuple(int(x) for x in setup.main_disc_ids),
        tuple(int(x) for x in rules.drop_pool(setup)),
        int(note_budget),
        id(rules),
        rules,
    )


def encode_joint_menu(
    state,
    actions: Sequence,
    rules,
    budget: ModifierBudget,
    *,
    pure_legal_actions_fn=None,
    use_fast_cpp: bool | None = None,
) -> dict[str, np.ndarray]:
    """将一个 JointRoot 及其合法动作列表编码为训练/推理统一张量包。

    返回字典：
    - `pure_rows`: [P, 958] float32（送入 Cadenza-II MediumPure 主干）
    - `joint_to_pure`: [A] int64（每个联合动作对应的 pure_rows 下标，无对应如 BUY_NOTE 则为 -1）
    - `cond_state`: [COND_STATE_DIM=172] float32（条件开关 + 潜能修补态 + 音符协奏修补态 + 商店/楼层/留币经济 + v4 机制特征）
    - `cond_actions`: [A, COND_ACTION_DIM=88] float32（每动作类型、价格、潜能/音符前瞻、留币安全线、8/7/7 预警与 v4 机制特征）
    """
    want_fast = _USE_FAST_CPP if use_fast_cpp is None else bool(use_fast_cpp)
    if want_fast:
        fb = _get_fast_bridge()
        if fb is not None and hasattr(fb, "encode_joint_menu_fast"):
            actions_t = tuple(actions)
            res160 = fb.encode_joint_menu_fast(
                state,
                actions_t,
                rules,
                budget,
                pure_legal_actions_fn=pure_legal_actions_fn,
            )
            cs160 = res160["cond_state"]
            ca80 = res160["cond_actions"]
            if cs160.shape[0] == COND_STATE_DIM and ca80.shape[1] == COND_ACTION_DIM:
                return res160
            rl, m6u, lead_u = _compute_role_counts_fast(state.core.H, state.core.pools)
            cs_tail, ca_tail = _compute_v4_mechanism_tail(state, actions_t, rl, m6u, lead_u)
            cond_state = np.empty(COND_STATE_DIM, dtype=np.float32)
            cond_state[:160] = cs160
            cond_state[160:] = cs_tail
            cond_actions = np.empty((len(actions_t), COND_ACTION_DIM), dtype=np.float32)
            if len(actions_t) > 0:
                cond_actions[:, :80] = ca80
                cond_actions[:, 80:] = ca_tail
            return {
                "pure_rows": res160["pure_rows"],
                "joint_to_pure": res160["joint_to_pure"],
                "cond_state": cond_state,
                "cond_actions": cond_actions,
            }

    core = state.core
    actions = tuple(actions)
    if pure_legal_actions_fn is None:
        ensure_trainer_on_path()
        from integrated_r3.stella.environment import legal_actions as pure_legal_actions_fn

    pure_acts = tuple(pure_legal_actions_fn(core))
    if pure_acts:
        pure_rows = encode_pure_actions_flex(core, pure_acts)
    else:
        # 兜底：极端纯音符菜单仍保留 1 行根部纯状态占位
        ensure_trainer_on_path()
        from integrated_r3.stella.features import FEATURE_DIM

        pure_rows = np.zeros((1, FEATURE_DIM), dtype=np.float32)

    pure_idx_by_sig = {(a.kind, a.index, a.price, a.type): i for i, a in enumerate(pure_acts)}
    joint_to_pure = np.full(len(actions), -1, dtype=np.int64)
    for i, a in enumerate(actions):
        idx = pure_idx_by_sig.get((a.kind, a.index, a.price, a.type), -1)
        joint_to_pure[i] = idx

    # 1. 条件化全局状态特征 (COND_STATE_DIM = 160)
    #   [0:4]     条件开关向量 (4)
    #   [4:24]    潜能修补态摘要 (20)
    #   [24:116]  音符+协奏修补态摘要 (92)
    #   [116:148] 楼层/金币/货架音符供给/阶段摘要 (32，与 v1 逐维 100% 一致)
    #   [148:160] 商店留币经济 & 池类型摘要 (12，v2 尾部追加)
    p_norm, n_norm = budget.as_condition_vector()
    cond_flags = np.array(
        [p_norm, n_norm, float(budget.pot_budget > 0), float(budget.note_budget > 0)],
        dtype=np.float32,
    )
    pot_vec, pot_meta = _compute_potential_brew_summary(core.H, core.pools, budget.pot_budget)
    note_vec, note_meta = _compute_note_concerto_summary(state.notes, state.setup, rules, budget.note_budget)

    # 货架音符供给 & 阶段进度 (32 维)
    misc = np.zeros(32, dtype=np.float32)
    misc[0] = core.floor / 20.0
    misc[1] = core.node / 46.0
    misc[2] = (20 - core.floor) / 20.0
    misc[3] = core.shopOrdinal / 4.0
    misc[4] = np.clip(core.coins / 2000.0, -1.0, 4.0)
    misc[5] = float(core.freeEnhance)
    misc[6] = core.restocks / 2.0
    misc[7] = float(core.phase == "PAGE")
    misc[8] = float(core.phase == "ENHANCE_PAGE")
    misc[9] = float(core.phase == "SHOP")
    misc[10] = float(core.phase == "EVENT")
    misc[11] = float(core.floor >= 19)  # 终盘两店标志
    # 统计当前商店中打折/急需音符商品特征
    note_goods = [g for g in state.goods if g.type == "note"]
    drink_goods = [g for g in state.goods if g.type != "note"]
    misc[12] = len(note_goods) / 8.0
    misc[13] = len(drink_goods) / 6.0
    if note_goods:
        helpful_cnt = 0
        min_helpful_price = 9999
        for g in note_goods:
            ni = NOTE_INDEX[g.note_id]
            if note_meta["lv1_deficit"][ni] > 0:
                helpful_cnt += 1
                min_helpful_price = min(min_helpful_price, g.price)
        misc[14] = helpful_cnt / 6.0
        misc[15] = (min_helpful_price / 500.0) if min_helpful_price < 9999 else 1.0
    # 主控/援护 8/7/7 卡池接近度
    misc[16] = float(pot_meta["role_learned"][0] >= 8)
    misc[17] = float(pot_meta["role_learned"][1] >= 7)
    misc[18] = float(pot_meta["role_learned"][2] >= 7)
    misc[19] = float(pot_meta["brew_res"].all_must6_maxed_after and note_meta["mel_res"].all_lv1_after)
    # 剩余 12 维留给当前商店按 13 音符聚合的缺口可买量摘要
    lv1_def = note_meta["lv1_deficit"]
    for g in note_goods:
        ni = NOTE_INDEX[g.note_id]
        if lv1_def[ni] > 0 and core.coins >= g.price:
            misc[20] += min(g.quantity, lv1_def[ni]) / 20.0
            misc[21] += float(g.quantity >= 15) / 2.0
    misc[22] = sum(pot_meta["role_maxed"]) / 20.0
    misc[23] = (core.cap - sum(min(r[2], r[3]) * r[4] for r in core.H)) / max(1.0, float(core.cap))
    # 24..31: 当前已拥有音符与需求音符匹配率等
    req_mask = note_meta["demand_freq"] > 0
    notes_np = np.asarray(state.notes, dtype=np.float32)
    req_sum = float(notes_np[req_mask].sum())
    nonreq_sum = float(notes_np[~req_mask].sum())
    misc[24] = req_sum / 150.0
    misc[25] = nonreq_sum / 100.0
    misc[26] = nonreq_sum / max(1.0, req_sum + nonreq_sum)
    misc[27] = float(core.coins >= 400)
    misc[28] = float(core.coins >= 200)
    misc[29] = float(core.coins >= 100)
    misc[30] = float(pot_meta["m6_unacq"] == 0 and pot_meta["m6_unlocked_def"] <= budget.pot_budget)
    misc[31] = float(note_meta["mel_res"].all_lv1_after)

    # [148:160] v2 商店留币经济与卡池类型特征 (12 维，尾部追加保证 [0:148] 与 v1 逐维一致)
    econ = _compute_shop_economy(core, note_meta)
    shops_remaining = econ["shops_remaining"]
    safe_reserve = econ["safe_reserve"]
    projected_shop_coins = econ["projected_shop_coins"]
    page_is_ordinary_pool = float(
        core.phase == "PAGE" and (core.source is None or core.source.roleMode == "any")
    )
    # 定向池覆盖主控特饮/事件 ("main") 与指定援护事件 ("bound")
    page_is_targeted_pool = float(
        core.phase == "PAGE"
        and core.source is not None
        and core.source.roleMode in ("main", "bound")
    )
    page_is_rare_pool = float(
        core.phase == "PAGE" and core.source is not None and core.source.rarity == "rare"
    )
    econ_vec = np.array(
        [
            econ["in_shop_or_shop_page"],
            shops_remaining / 4.0,
            float(core.floor >= 13 and shops_remaining > 0),
            econ["battle_coins_before_next_shop"] / 1000.0,
            float(np.clip(projected_shop_coins / 2000.0, -1.0, 4.0)),
            econ["shop_enhance_reserve"] / 500.0,
            econ["shop_drink_reserve"] / 500.0,
            safe_reserve / 1000.0,
            float(np.clip((projected_shop_coins - safe_reserve) / 1000.0, -1.0, 2.0)),
            page_is_ordinary_pool,
            page_is_targeted_pool,
            page_is_rare_pool,
        ],
        dtype=np.float32,
    )

    cs_tail, ca_tail = _compute_v4_mechanism_tail(
        state,
        actions,
        pot_meta["role_learned"],
        pot_meta["role_m6_unacq"],
        pot_meta["lead_unmaxed_u"],
    )
    cond_state = np.concatenate([cond_flags, pot_vec, note_vec, misc, econ_vec, cs_tail])
    assert cond_state.shape == (COND_STATE_DIM,), cond_state.shape

    # 2. 每个合法动作的精算增量特征 [A, COND_ACTION_DIM = 88]（[:, :68] 与 v1 一致，[:, :76] 与 v2 一致，[:, :80] 与 RSI 一致）
    cond_actions = np.zeros((len(actions), COND_ACTION_DIM), dtype=np.float32)
    if len(actions) > 0:
        cond_actions[:, 80:88] = ca_tail
    goods_by_sid = {g.sid: g for g in state.goods}
    groups = note_meta["groups"]
    cur_mel = note_meta["mel_res"]
    cur_brew = pot_meta["brew_res"]

    # 预判当前页 core.offer 是否已有必满 6 级推进 / 高价值次要目标 / 有效血包，供 REROLL 防刷掉好牌特征 [75] 使用
    offer_has_useful = False
    if core.offer:
        need_bb = budget.pot_budget > 0 and pot_meta["m6_unlocked_def"] > pot_meta["waste_bloodbag"]
        for _is_new, _role, _quality, target, old_lv, new_lv, _pool_idx in core.offer:
            if target == MAX_POTENTIAL_LEVEL and old_lv < MAX_POTENTIAL_LEVEL:
                offer_has_useful = True
                break
            eff_gain = min(target, new_lv) - min(target, old_lv)
            if 0 < target < MAX_POTENTIAL_LEVEL and eff_gain > 0 and (target >= 4 or eff_gain >= 2):
                offer_has_useful = True
                break
            if need_bb:
                is_waste = target == 0
                old_bb = max(0, old_lv - 1) if is_waste else max(0, old_lv - target)
                new_bb = max(0, new_lv - 1) if is_waste else max(0, new_lv - target)
                if new_bb > old_bb:
                    offer_has_useful = True
                    break

    for i, a in enumerate(actions):
        row = cond_actions[i]
        # [0:9] 动作种类 one-hot
        k_idx = ACTION_KIND_INDEX.get(a.kind, 0)
        row[k_idx] = 1.0
        # [9:15] 通用费用与映射标志
        row[9] = float(joint_to_pure[i] >= 0)
        row[10] = a.price / 500.0
        row[11] = (core.coins - a.price) / 2000.0
        row[12] = float(a.price == 0)
        row[13] = p_norm
        row[14] = n_norm

        # [15:35] 潜能选择动作 (SELECT) 的精确一步前瞻特征（核心 0->1 解锁 / 必满 6 推进 / 血包增量！）
        if a.kind == "SELECT" and 1 <= a.index <= len(core.offer):
            is_new, role, quality, target, old_lv, new_lv, _pool_idx = core.offer[a.index - 1]
            gain_lv = new_lv - old_lv
            is_must6 = (target == MAX_POTENTIAL_LEVEL)
            is_sec = (0 < target < MAX_POTENTIAL_LEVEL)
            is_waste = (target == 0)
            row[15] = float(is_new)
            row[16] = float(is_must6)
            row[17] = float(is_sec)
            row[18] = float(is_waste)
            row[19] = float(is_must6 and old_lv == 0)                     # 黄金事件：必满 6 级 0->1 解锁！
            row[20] = float(is_must6 and new_lv >= MAX_POTENTIAL_LEVEL)   # 必满 6 级直接满级！
            row[21] = (min(target, new_lv) - min(target, old_lv)) / 6.0   # 有效目标推进
            row[22] = gain_lv / 6.0
            row[23] = old_lv / 6.0
            row[24] = new_lv / 6.0
            # 跨角色臻藏血包净增量（仅当 pot_budget > 0 时极有意义！）
            old_bb = max(0, old_lv - 1) if is_waste else max(0, old_lv - target)
            new_bb = max(0, new_lv - 1) if is_waste else max(0, new_lv - target)
            bb_gain = max(0, new_bb - old_bb)
            row[25] = bb_gain / 5.0
            row[26] = (bb_gain / 5.0) * p_norm * float(pot_meta["m6_unlocked_def"] > pot_meta["waste_bloodbag"])
            row[27] = float(role == 1)
            row[28] = float(role == 2)
            row[29] = float(role == 3)
            row[30] = float(quality == 1)  # 稀有品质
            # 卡槽占比：该角色是否即将触达 8/7 上限
            cap_slots = 8 if role == 1 else 7
            cur_slots = pot_meta["role_learned"][role - 1]
            row[31] = float(is_new and (cur_slots + 1 == cap_slots))
            row[32] = float(is_new and (cur_slots >= cap_slots))  # 补偿突破上限！
            row[33] = float(not is_must6 and cur_brew.all_must6_maxed_after)
            row[34] = float(is_must6 and not cur_brew.all_must6_maxed_after)
            # [76:80] RSI 8/7/7 致命卡槽预警（尾部追加，保持 [:, :76] 逐字节不变）
            m6_unacq_r = pot_meta["role_m6_unacq"][role - 1]
            rem_pool_r = len(core.pools[2 * (role - 1)]) + len(core.pools[2 * (role - 1) + 1])
            row[76] = (
                (cap_slots - (cur_slots + int(is_new)))
                - (m6_unacq_r - int(is_must6 and old_lv == 0))
            ) / 8.0
            row[77] = float(
                bool(is_new) and (not is_must6) and (cap_slots - (cur_slots + 1)) < m6_unacq_r
            )
            row[78] = float(
                bool(is_new)
                and (not is_must6)
                and m6_unacq_r > 0
                and (cap_slots - (cur_slots + 1)) == m6_unacq_r
            )
            row[79] = m6_unacq_r / max(1.0, float(rem_pool_r))

        # [35:55] 音符购买动作 (BUY_NOTE) 的精确万籁联动前瞻特征！
        elif a.kind == "BUY_NOTE":
            good = goods_by_sid.get(a.index - 1)
            if good is not None:
                ni = NOTE_INDEX[good.note_id]
                qty = good.quantity
                n_after = list(state.notes)
                n_after[ni] += qty
                mel_after = optimize_notes_with_melody(n_after, groups, budget=budget.note_budget)
                d_lv1_raw = mel_after.lv1_count_before - cur_mel.lv1_count_before
                d_lv1_mod = mel_after.lv1_count_after - cur_mel.lv1_count_after
                d_sum_raw = sum(mel_after.concerto_levels_before) - sum(cur_mel.concerto_levels_before)
                d_sum_mod = sum(mel_after.concerto_levels_after) - sum(cur_mel.concerto_levels_after)
                d_moved = cur_mel.notes_moved - mel_after.notes_moved  # 节省的万籁调换额度
                def_before = float(note_meta["lv1_deficit"][ni])
                def_reduced = min(def_before, float(qty))
                row[35] = qty / 15.0
                row[36] = float(good.price < good.base_price)  # 是否打折
                row[37] = (good.base_price - good.price) / max(1.0, float(good.base_price))
                row[38] = note_meta["demand_freq"][ni] / 6.0
                row[39] = def_before / 20.0
                row[40] = def_reduced / 15.0
                row[41] = d_lv1_raw / 3.0
                row[42] = d_lv1_mod / 3.0   # 最关键特征：考虑万籁后，买它能不能净增 1 级协奏条数！
                row[43] = float(mel_after.all_lv1_after and not cur_mel.all_lv1_after)  # 一锤定音全开 1 级！
                row[44] = d_sum_raw / 4.0
                row[45] = d_sum_mod / 4.0
                row[46] = d_moved / 15.0
                row[47] = float(cur_mel.all_lv1_after)  # 已经靠万籁全开 1 级了（警示别乱花钱！）
                row[48] = float(good.note_id in (90016, 90022, 90012))  # 常用高价值增伤音符标记
                row[49] = state.notes[ni] / 60.0
                row[50] = (d_lv1_mod * 100.0) / max(50.0, float(good.price))  # 性价比
                row[51] = (d_sum_mod * 100.0) / max(50.0, float(good.price))
                row[52] = (def_reduced * 10.0) / max(50.0, float(good.price))
                # [53:55] 留空/预留

        # [55:68] 事件 / 商店饮料 / 强化 / 重抽 / 补货特征
        elif a.kind == "EVENT_OPTION":
            opt = a.index
            row[55] = float(opt == 10502)  # 650 币赌博
            row[56] = float(opt == 10301)  # 扣 5 音符换 150 币
            row[57] = float(opt == 10401)  # 扣 10 音符换随机稀有潜能
            row[58] = float(10701 <= opt <= 10707 or 10801 <= opt <= 10807)  # 指定音符
            row[59] = float(opt in (10708, 10808, 11403, 12001, 12002, 12702))  # 随机音符
            # 如果是指定音符事件，精确算一步前瞻！
            if 10701 <= opt <= 10707 or 10801 <= opt <= 10807:
                nid = 90010 + (opt % 100)
                ni = NOTE_INDEX[nid]
                qty = 5 if opt < 10800 else 10
                n_after = list(state.notes)
                n_after[ni] += qty
                mel_after = optimize_notes_with_melody(n_after, groups, budget=budget.note_budget)
                row[60] = (mel_after.lv1_count_after - cur_mel.lv1_count_after) / 3.0
                row[61] = (sum(mel_after.concerto_levels_after) - sum(cur_mel.concerto_levels_after)) / 4.0
                row[62] = min(float(note_meta["lv1_deficit"][ni]), float(qty)) / 10.0
            # 如果是扣音符事件 (10301 扣 5 / 10401 扣 10)，评估当前音符安全盈余是否充足
            if opt in (10301, 10401):
                pay_n = 5.0 if opt == 10301 else 10.0
                row[63] = float(note_meta["total_lv1_surplus"] >= pay_n + 5.0)
                row[64] = np.clip((note_meta["total_lv1_surplus"] - pay_n) / 30.0, -1.0, 2.0)
        elif a.kind == "BUY":
            row[65] = float(a.type == 2)  # 主控定向特饮（对尘沙开 9~10 潜极其关键！）
            row[66] = float(a.type == 1)  # 通用特饮
            row[67] = float(pot_meta["m6_unacq"] > 0)  # 还有必满 6 级未解锁时饮料价值翻倍！
        elif a.kind == "ENHANCE":
            row[65] = float(pot_meta["m6_unlocked_def"] > budget.pot_budget)
            row[66] = float(core.freeEnhance)
        elif a.kind == "RESTOCK":
            row[65] = float(not cur_mel.all_lv1_after)
            row[66] = float(not cur_brew.all_must6_maxed_after)
            row[67] = float(core.floor >= 19)

        # [68:76] v2 商店留币安全线与中后期防烧币刷新特征 (8 维，尾部追加保证 [:, :68] 与 v1 一致)
        coins_after_proj = projected_shop_coins - float(a.price)
        breaches_safe = bool(a.price > 0 and shops_remaining > 0 and coins_after_proj < safe_reserve)
        row[68] = float(np.clip((coins_after_proj - safe_reserve) / 1000.0, -1.0, 2.0))
        row[69] = float(breaches_safe)
        row[70] = float(breaches_safe and core.floor >= 13)
        if a.kind == "REROLL":
            row[71] = float(page_is_ordinary_pool > 0.5)
            row[72] = float(page_is_targeted_pool > 0.5)
            row[73] = ((core.floor - 11) / 9.0) if core.floor >= 12 else 0.0
            row[74] = (
                float(np.clip((safe_reserve - coins_after_proj) / max(100.0, safe_reserve), 0.0, 1.5))
                if shops_remaining > 0
                else 0.0
            )
            row[75] = float(offer_has_useful)

    return {
        "pure_rows": pure_rows,
        "joint_to_pure": joint_to_pure,
        "cond_state": cond_state,
        "cond_actions": cond_actions,
    }
