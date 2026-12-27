"""F20 终盘商店低币/无补货零泄漏精确 Expectimax 求解器（inspired by Cadenza-II exact endgame DP）。

核心契约与数学保证：
1. **严格零泄漏（Zero-Leakage Public-State Contract）**：
   - 仅读取不可变公开快照 `PublicStateSnapshot`，物理上拒绝含 `_latent` / `_rng` 的私有 Episode；
   - 不引入 `torch`，纯 Python + NumPy 毫秒级运行。
2. **精确适用范围**：
   - `core.phase == "SHOP"`、`core.shopOrdinal == 4`、`core.restocks == 0`、`core.shopReturnPhase == "END"`；
   - 无可购饮品（`no_drink_exact`）：对可见货架 `LEAVE` / `BUY_NOTE` / `ENHANCE`（含 `freeEnhance`、
     `paidIndex`、`PRICES` 与 `eBel` 暴击后验传递、全 5 级不可观测暴击 `visible_b=None`、精确多元超几何抽取）
     求全局精确 Bellman Expectimax；
   - 单次零重抽饮品（`single_no_reroll_drink_exact`）：当存在可购饮品且满足 `coins - drink.price < 40`
     （买后零重抽且无后续付费购买，仅余可选 `freeEnhance` 与 `LEAVE`）时，严格按 `stella_sim._regular_page`
     的角色权重、新旧分布、稀有度夹紧、`P/Q/h` 初始品级状态机与 `_new_draw` 规则求 100% 精确单页期望；
   - 超出精确可解包络（存在 `coins - drink.price >= 40` 的可购饮品、或展开状态数超 `max_states`）时
     安全返回 `solved=False`，供上层无缝回退至 2-ply 蒙特卡洛搜索。
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math
import time
from typing import Any, Sequence

import numpy as np

from .modifiers import (
    MAX_POTENTIAL_LEVEL,
    NOTE_INDEX,
    PotentialItem,
    extract_concerto_tables,
    optimize_notes_with_melody,
    optimize_potentials_with_brew,
)
from .objectives import (
    DEFAULT_UNIVERSAL_OBJECTIVE,
    ModifierBudget,
    TieredObjectiveConfig,
    evaluate_terminal_state,
)

# 与 stella_sim.py 完全一致的公开常量
PRICES: tuple[int, ...] = (60, 120, 180, 260, 340, 540, 740)
DRINK_PRICES: tuple[int, ...] = (100, 160, 200)
REROLL_COST: int = 40

_ZERO = Fraction(0)
_ONE = Fraction(1)
_FIFTH = Fraction(1, 5)
_FOUR_FIFTHS = Fraction(4, 5)
_P_GRADE1 = Fraction(49, 100)
_P_NOT_GRADE1 = Fraction(51, 100)
_THIRD = Fraction(1, 3)
_TWO_THIRDS = Fraction(2, 3)

# Bellman 4 元组: (q_reward, p_grad, p_must6, p_c1)
ValTuple = tuple[float, float, float, float]


@dataclass(frozen=True)
class F20ExactResult:
    """F20 终盘商店精确 Expectimax 求解结果。"""

    solved: bool
    exact_mode: str                   # "no_drink_exact" | "single_no_reroll_drink_exact" | "unsolved"
    reason: str
    best_action_index: int
    q_reward: np.ndarray              # float64 [A] (未求解时为空数组)
    p_grad: np.ndarray                # float64 [A]
    p_must6: np.ndarray               # float64 [A]
    p_c1: np.ndarray                  # float64 [A]
    states_expanded: int
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class _ShelfItem:
    bit: int
    sid: int
    kind: str         # "note" | "drink"
    note_idx: int     # 0..12 for note, -1 for drink
    quantity: int
    price: int
    role: int         # 0 for note, 1=any / 2=main for drink


class _AbortExact(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# ============================================================================
# 1. 精确概率核（100% 对齐 stella_sim.py 公开规则，使用 Fraction 消除累积舍入）
# ============================================================================

def _enhance_prob(g: int, f: int) -> Fraction:
    return _ZERO if g >= 5 else Fraction(min(3 * (f + 1), 10), 10)


def _enhance_latent(g: int, f: int, bonus: bool) -> tuple[int, int]:
    ng, nf = (g + 1, 0) if bonus else (g, min(f + 1, 3))
    return (5, 0) if ng >= 5 else (ng, nf)


@lru_cache(maxsize=16384)
def _enhance_posterior(belief: tuple, observed_bonus: bool | None) -> tuple:
    mass: dict[tuple[int, int], Fraction] = defaultdict(Fraction)
    for g, f, prior in belief:
        p = _enhance_prob(g, f)
        if observed_bonus is None or observed_bonus is False:
            q0 = _ONE - p
            if q0:
                mass[_enhance_latent(g, f, False)] += prior * q0
        if observed_bonus is None or observed_bonus is True:
            if p:
                mass[_enhance_latent(g, f, True)] += prior * p
    total = sum(mass.values(), _ZERO)
    if total <= 0:
        raise ValueError("Impossible enhancement observation for eBel")
    return tuple((g, f, p / total) for (g, f), p in sorted(mass.items()))


@lru_cache(maxsize=16384)
def _ebel_transition_info(
    eBel: tuple,
) -> tuple[float, tuple | None, tuple | None, tuple]:
    """返回 `(P(+2 | eBel), eBel_if_false, eBel_if_true, eBel_if_hidden)`。"""
    p_crit = _ZERO
    for g, f, prior in eBel:
        p_crit += prior * _enhance_prob(g, f)
    bel_false = _enhance_posterior(eBel, False) if p_crit < _ONE else None
    bel_true = _enhance_posterior(eBel, True) if p_crit > _ZERO else None
    bel_hidden = _enhance_posterior(eBel, None)
    return float(p_crit), bel_false, bel_true, bel_hidden


def _ordinary_old_prob(count: int, role: int) -> Fraction:
    tau = 6 if role == 1 else 5
    if count <= 1:
        return _ZERO
    if count <= 3:
        return Fraction(1, 2)
    if count < tau:
        return Fraction(3, 4)
    return _ONE


@lru_cache(maxsize=1024)
def _clamped_binomial_1_5(k: int, n_rare: int, n_common: int) -> tuple[tuple[int, float], ...]:
    """精确计算 `_quality_count(k, n_rare, n_common, 'regular')` 的分布。"""
    if k == 0:
        return ((0, 1.0),)
    lo = max(0, k - n_common)
    hi = min(k, n_rare)
    probs: dict[int, Fraction] = defaultdict(Fraction)
    for raw in range(k + 1):
        p = Fraction(math.comb(k, raw)) * (_FIFTH ** raw) * (_FOUR_FIFTHS ** (k - raw))
        clamped = min(hi, max(lo, raw))
        probs[clamped] += p
    return tuple((val, float(p)) for val, p in sorted(probs.items()) if p > 0)


@lru_cache(maxsize=512)
def _old_n_distribution(u: int, q: Fraction) -> tuple[tuple[int, float], ...]:
    """精确计算 `old_n = min(u, Binomial(3, q))` 的分布。"""
    if q == _ONE:
        return ((min(u, 3), 1.0),)
    if q == _ZERO:
        return ((0, 1.0),)
    probs: dict[int, Fraction] = defaultdict(Fraction)
    one_m_q = _ONE - q
    for raw in range(4):
        p = Fraction(math.comb(3, raw)) * (q ** raw) * (one_m_q ** (3 - raw))
        probs[min(u, raw)] += p
    return tuple((val, float(p)) for val, p in sorted(probs.items()) if p > 0)


@lru_cache(maxsize=256)
def _new_grade_sequence_dist(
    P: bool, Q: bool, h_ge_10: bool, length: int
) -> tuple[tuple[tuple[int, ...], float], ...]:
    """精确枚举 `stella_sim._regular_page` 中 `prefix` (长度 1..3) 的初始品级序列分布。"""
    if length <= 0:
        return (((), 1.0),)
    # 状态: (grades_tuple, cur_P, cur_Q) -> Fraction 概率
    cur: dict[tuple[tuple[int, ...], bool, bool], Fraction] = {((), P, Q): _ONE}
    for _ in range(length):
        nxt: dict[tuple[tuple[int, ...], bool, bool], Fraction] = defaultdict(Fraction)
        for (gs, p_flag, q_flag), mass in cur.items():
            if not p_flag:
                # 49/100 触发 grade=1, P=True（保留 Q 不变）
                nxt[(gs + (1,), True, q_flag)] += mass * _P_GRADE1
                rem = mass * _P_NOT_GRADE1
            else:
                rem = mass
            if h_ge_10:
                nxt[(gs + (2,), False, False)] += rem
            elif q_flag:
                nxt[(gs + (3,), False, False)] += rem
            else:
                nxt[(gs + (2,), False, True)] += rem * _THIRD
                nxt[(gs + (3,), False, False)] += rem * _TWO_THIRDS
        cur = nxt

    agg: dict[tuple[int, ...], Fraction] = defaultdict(Fraction)
    for (gs, _p, _q), mass in cur.items():
        agg[gs] += mass
    return tuple((gs, float(p)) for gs, p in sorted(agg.items()) if p > 0)


def _ordered_pool_draws(pool: tuple[int, ...], k: int) -> tuple[tuple[tuple[int, ...], float], ...]:
    """精确匹配 `stella_sim._new_draw(pool, k)` 返回前 `k` 个目标值的有序分布。

    关键规则（对齐 `stella_sim.py` L514 `if 0 < k < len(a):`）：
    - `k == 0`: 返回 `((), 1.0)`；
    - `k == len(pool)`: 不洗牌，严格保持 `pool` 原序以概率 `1.0` 返回；
    - `0 < k < len(pool)`: 均匀无放回有序抽样。
    """
    n = len(pool)
    if k == 0:
        return (((), 1.0),)
    if k == n:
        return ((pool, 1.0),)

    counts = Counter(pool)
    out: list[tuple[tuple[int, ...], float]] = []

    def _dfs(rem_k: int, rem_n: int, prefix: list[int], prob: Fraction) -> None:
        if rem_k == 0:
            out.append((tuple(prefix), float(prob)))
            return
        for tgt, cnt in counts.items():
            if cnt <= 0:
                continue
            counts[tgt] = cnt - 1
            prefix.append(tgt)
            _dfs(rem_k - 1, rem_n - 1, prefix, prob * Fraction(cnt, rem_n))
            prefix.pop()
            counts[tgt] = cnt

    _dfs(k, n, [], _ONE)
    return tuple(out)


def _hypergeom_max_dist(
    items: Sequence[tuple[int, ValTuple]], m: int
) -> tuple[tuple[ValTuple, float], ...]:
    """对无放回抽取 `m` 张卡的最大值 `ValTuple` 计算 O(C log C) 精确离散分布。"""
    if m <= 0 or not items:
        return ()
    ordered = sorted(items, key=lambda x: x[1])
    total_u = sum(cnt for cnt, _ in ordered)
    denom = math.comb(total_u, m)
    if denom <= 0:
        return ()
    agg: dict[ValTuple, int] = defaultdict(int)
    s_prev = 0
    c_prev = 0
    for cnt, val in ordered:
        s_cur = s_prev + cnt
        c_cur = math.comb(s_cur, m)
        w = c_cur - c_prev
        if w > 0:
            agg[val] += w
        s_prev = s_cur
        c_prev = c_cur
    inv = 1.0 / float(denom)
    return tuple((val, w * inv) for val, w in agg.items())


def _hypergeom_max_expectation(items: Sequence[tuple[int, ValTuple]], m: int) -> ValTuple:
    """无放回抽 `m` 张卡并取最优 `ValTuple` 的 O(C log C) 精确期望。"""
    ordered = sorted(items, key=lambda x: x[1])
    total_u = sum(cnt for cnt, _ in ordered)
    denom = math.comb(total_u, m)
    sr = sg = sm6 = sc1 = 0.0
    s_prev = 0
    c_prev = 0
    for cnt, (r, g, m6, c1) in ordered:
        s_cur = s_prev + cnt
        c_cur = math.comb(s_cur, m)
        w = c_cur - c_prev
        if w > 0:
            wf = float(w)
            sr += wf * r
            sg += wf * g
            sm6 += wf * m6
            sc1 += wf * c1
        s_prev = s_cur
        c_prev = c_cur
    inv = 1.0 / float(denom)
    return (sr * inv, sg * inv, sm6 * inv, sc1 * inv)


def _hypergeom_not_all_lv5_max_expectation(
    items: Sequence[tuple[int, bool, ValTuple]], m: int
) -> ValTuple:
    """在「并非全为 5 级卡」条件事件下，无放回抽 `m` 张卡取最优 `ValTuple` 的 O(C log C) 精确条件期望。"""
    ordered = sorted(items, key=lambda x: x[2])
    total_u = sum(cnt for cnt, _is5, _val in ordered)
    total_u5 = sum(cnt for cnt, is5, _val in ordered if is5)
    denom = math.comb(total_u, m) - math.comb(total_u5, m)
    sr = sg = sm6 = sc1 = 0.0
    s_prev = 0
    s5_prev = 0
    n_prev = 0
    for cnt, is5, (r, g, m6, c1) in ordered:
        s_cur = s_prev + cnt
        s5_cur = s5_prev + (cnt if is5 else 0)
        n_cur = math.comb(s_cur, m) - math.comb(s5_cur, m)
        w = n_cur - n_prev
        if w > 0:
            wf = float(w)
            sr += wf * r
            sg += wf * g
            sm6 += wf * m6
            sc1 += wf * c1
        s_prev = s_cur
        s5_prev = s5_cur
        n_prev = n_cur
    inv = 1.0 / float(denom)
    return (sr * inv, sg * inv, sm6 * inv, sc1 * inv)


# ============================================================================
# 2. 紧凑态辅助工具
# ============================================================================

def _compact_H(H_full: tuple) -> tuple[tuple[int, int, int], ...]:
    """将完整 H `(role, quality, target, level, count)` 折叠为 `(target, level, count)` 规范序。"""
    counts: dict[tuple[int, int], int] = defaultdict(int)
    for _r, _q, t, lv, n in H_full:
        counts[(int(t), int(lv))] += int(n)
    return tuple((t, lv, n) for (t, lv), n in sorted(counts.items()) if n > 0)


def _compact_pools(pools_full: tuple) -> tuple[tuple[int, int], ...]:
    """将 6 个未学池折叠为 `(target, count)` 规范序。"""
    counts: dict[int, int] = defaultdict(int)
    for pool in pools_full:
        for t in pool:
            counts[int(t)] += 1
    return tuple(sorted(counts.items()))


def _inc_compact_H(
    H_c: tuple[tuple[int, int, int], ...],
    target: int,
    old_lv: int,
    new_lv: int,
) -> tuple[tuple[int, int, int], ...]:
    d = {(t, lv): n for t, lv, n in H_c}
    k_old = (target, old_lv)
    n_old = d[k_old] - 1
    if n_old > 0:
        d[k_old] = n_old
    else:
        del d[k_old]
    k_new = (target, new_lv)
    d[k_new] = d.get(k_new, 0) + 1
    return tuple((t, lv, n) for (t, lv), n in sorted(d.items()))


def _inc_full_H(
    H_full: tuple,
    role: int,
    quality: int,
    target: int,
    old_lv: int,
    new_lv: int,
) -> tuple:
    d = {(r, q, t, lv): n for r, q, t, lv, n in H_full}
    if old_lv > 0:
        k_old = (role, quality, target, old_lv)
        n_old = d[k_old] - 1
        if n_old > 0:
            d[k_old] = n_old
        else:
            del d[k_old]
    k_new = (role, quality, target, new_lv)
    d[k_new] = d.get(k_new, 0) + 1
    return tuple((r, q, t, lv, n) for (r, q, t, lv), n in sorted(d.items()))


def _remove_one_target_from_pool(
    pools_full: tuple, pool_idx: int, target: int
) -> tuple:
    p = list(pools_full[pool_idx])
    pos = p.index(target)
    p[pos] = p[-1]
    p.pop()
    out = list(pools_full)
    out[pool_idx] = tuple(p)
    return tuple(out)


def _extract_shelf_items(snapshot: Any) -> list[_ShelfItem]:
    """从公开快照提取未购商品列表（优先 `snapshot.goods`，纯核心快照兜底 `core.stock`）。"""
    items: list[_ShelfItem] = []
    if snapshot.full_stock:
        for g in snapshot.goods:
            if str(g.type) == "note":
                nid = int(g.note_id)
                ni = NOTE_INDEX[nid] if nid in NOTE_INDEX else nid
                items.append(
                    _ShelfItem(
                        bit=len(items),
                        sid=int(g.sid),
                        kind="note",
                        note_idx=ni,
                        quantity=int(g.quantity),
                        price=int(g.price),
                        role=0,
                    )
                )
            else:
                items.append(
                    _ShelfItem(
                        bit=len(items),
                        sid=int(g.sid),
                        kind="drink",
                        note_idx=-1,
                        quantity=1,
                        price=int(g.price),
                        role=int(getattr(g, "role", 1) or 1),
                    )
                )
        return items

    # 兜底：纯核心测试快照没有 full_stock 时从 core.stock 还原未购饮品
    sid = 0
    for role_idx, row in enumerate(snapshot.core.stock):
        for tier_idx, cnt in enumerate(row):
            for _ in range(int(cnt)):
                items.append(
                    _ShelfItem(
                        bit=len(items),
                        sid=sid,
                        kind="drink",
                        note_idx=-1,
                        quantity=1,
                        price=DRINK_PRICES[tier_idx],
                        role=role_idx + 1,
                    )
                )
                sid += 1
    return items


def _map_caller_actions(
    actions: Sequence[Any],
    shelf: Sequence[_ShelfItem],
) -> list[tuple[str, int]] | None:
    """将调用方动作列表（兼容 JointRoot 与 MAA 动作格式）映射为内部动作描述符。"""
    mapped: list[tuple[str, int]] = []
    for a in actions:
        kind = str(a.kind)
        if kind == "LEAVE":
            mapped.append(("LEAVE", -1))
            continue
        if kind == "ENHANCE":
            mapped.append(("ENHANCE", -1))
            continue
        if kind == "BUY_NOTE":
            target_sid = int(getattr(a, "index", 0)) - 1
            nid = int(getattr(a, "type", 0))
            ni = NOTE_INDEX[nid] if nid in NOTE_INDEX else nid
            price = int(getattr(a, "price", 0))
            found = -1
            for it in shelf:
                if it.kind == "note" and it.sid == target_sid and it.note_idx == ni and it.price == price:
                    found = it.bit
                    break
            if found < 0:
                for it in shelf:
                    if it.kind == "note" and it.note_idx == ni and it.price == price:
                        found = it.bit
                        break
            if found < 0:
                return None
            mapped.append(("BUY_NOTE", found))
            continue
        if kind == "BUY":
            akey = str(getattr(a, "key", "") or "")
            role = int(getattr(a, "type", 0))
            price = int(getattr(a, "price", 0))
            found = -1
            if akey.startswith("04_DRINK_SID_"):
                target_sid = int(akey.rsplit("_", 1)[-1])
                for it in shelf:
                    if it.kind == "drink" and it.sid == target_sid and it.role == role and it.price == price:
                        found = it.bit
                        break
            if found < 0:
                for it in shelf:
                    if it.kind == "drink" and it.role == role and it.price == price:
                        found = it.bit
                        break
            if found < 0:
                return None
            mapped.append(("BUY", found))
            continue
        return None
    return mapped


# ============================================================================
# 3. 精确 F20 Expectimax 核心求解器
# ============================================================================

class _F20ExactSolver:
    def __init__(
        self,
        snapshot: Any,
        shelf: list[_ShelfItem],
        rules: Any,
        budget: ModifierBudget,
        obj_cfg: TieredObjectiveConfig,
        *,
        max_states: int,
        allow_single_no_reroll_drink: bool,
        allow_buy_note: bool = True,
        enforce_score_gate: bool,
    ) -> None:
        self.snapshot = snapshot
        self.shelf = shelf
        self.rules = rules
        self.budget = budget
        self.obj_cfg = obj_cfg
        self.max_states = int(max_states)
        self.allow_single_no_reroll_drink = bool(allow_single_no_reroll_drink)
        self.allow_buy_note = bool(allow_buy_note)
        self.enforce_score_gate = bool(enforce_score_gate)

        self.main_disc_ids = tuple(int(d) for d in snapshot.setup.main_disc_ids)
        self.groups = extract_concerto_tables(rules, self.main_disc_ids)
        self.g_weights = (
            obj_cfg.concerto_extra_weights
            if obj_cfg.concerto_extra_weights is not None
            else (1.0,) * len(self.groups)
        )

        self.P0 = bool(snapshot.core.P)
        self.Q0 = bool(snapshot.core.Q)
        self.h0_ge_10 = int(snapshot.core.h) >= 10

        self.states_expanded = 0
        self._pot_cache: dict[tuple, tuple[float, bool]] = {}
        self._note_cache: dict[tuple[int, ...], tuple[float, bool]] = {}
        self._term_gate_cache: dict[tuple, ValTuple] = {}
        self._memo_compact: dict[tuple, ValTuple] = {}
        self._memo_full: dict[tuple, ValTuple] = {}

    def _eval_pot_part(
        self,
        H_c: tuple[tuple[int, int, int], ...],
        pools_c: tuple[tuple[int, int], ...],
    ) -> tuple[float, bool]:
        key = (H_c, pools_c)
        cached = self._pot_cache.get(key)
        if cached is not None:
            return cached

        cfg = self.obj_cfg
        items: list[PotentialItem] = []
        sid = 0
        for t, lv, cnt in H_c:
            m6 = t == MAX_POTENTIAL_LEVEL
            for _ in range(cnt):
                items.append(PotentialItem(sid, 1, 1, t, lv, must_max6=m6))
                sid += 1
        for t, cnt in pools_c:
            m6 = t == MAX_POTENTIAL_LEVEL
            for _ in range(cnt):
                items.append(PotentialItem(sid, 1, 1, t, 0, must_max6=m6))
                sid += 1

        pot_res = optimize_potentials_with_brew(
            items,
            budget=self.budget.pot_budget,
            w_must6=cfg.w_must6_level,
            w_secondary=cfg.w_secondary_level,
            w_extra=cfg.w_extra_potential,
            all_must6_bonus=cfg.bonus_all_must6,
        )
        reward = 0.0
        for it, lv in zip(items, pot_res.modified_levels):
            if it.must_max6:
                reward += cfg.w_must6_level * min(lv, MAX_POTENTIAL_LEVEL)
                if lv == 0:
                    reward -= cfg.penalty_must6_unacquired
            elif it.target > 0:
                reward += cfg.w_secondary_level * min(lv, it.target)
                if lv > it.target:
                    reward += cfg.w_extra_potential * (lv - it.target)
            else:
                reward += cfg.w_extra_potential * lv

        if pot_res.all_must6_maxed_after:
            reward += cfg.bonus_all_must6

        if cfg.w_smooth_must6_progress > 0.0:
            m6_total = pot_res.must6_total
            def_after = sum(
                MAX_POTENTIAL_LEVEL - min(lv, MAX_POTENTIAL_LEVEL)
                for it, lv in zip(items, pot_res.modified_levels)
                if it.must_max6
            )
            prog = 1.0 - def_after / float(max(1, MAX_POTENTIAL_LEVEL * m6_total))
            reward += cfg.w_smooth_must6_progress * (prog * prog)
        if cfg.w_smooth_unlock_ratio > 0.0:
            unlock_ratio = pot_res.must6_unlocked / float(max(1, pot_res.must6_total))
            reward += cfg.w_smooth_unlock_ratio * unlock_ratio
        if (
            cfg.bonus_all_must6_unlocked > 0.0
            and pot_res.must6_total > 0
            and pot_res.must6_unlocked == pot_res.must6_total
        ):
            reward += cfg.bonus_all_must6_unlocked

        res = (float(reward), bool(pot_res.all_must6_maxed_after))
        self._pot_cache[key] = res
        return res

    def _eval_note_part(self, notes: tuple[int, ...]) -> tuple[float, bool]:
        cached = self._note_cache.get(notes)
        if cached is not None:
            return cached

        cfg = self.obj_cfg
        note_res = optimize_notes_with_melody(
            notes,
            self.groups,
            budget=self.budget.note_budget,
            group_extra_weights=cfg.concerto_extra_weights,
            w_lv1=cfg.w_concerto_lv1 * 10.0,
            w_extra_lv=cfg.w_concerto_extra_level * 10.0,
        )
        all_lv1 = bool(len(self.groups) > 0 and note_res.all_lv1_after)
        reward = cfg.w_concerto_lv1 * note_res.lv1_count_after
        if all_lv1:
            reward += cfg.bonus_all_concerto_lv1
        for i, lv in enumerate(note_res.concerto_levels_after):
            if lv > 1:
                reward += cfg.w_concerto_extra_level * self.g_weights[i] * (lv - 1)
        capped = [min(x, 99) for x in note_res.modified_notes]
        reward += cfg.w_note_total * sum(capped)
        for ni in cfg.preferred_note_indices:
            reward += cfg.w_preferred_note * capped[ni]

        res = (float(reward), all_lv1)
        self._note_cache[notes] = res
        return res

    def eval_terminal(
        self,
        H_c: tuple[tuple[int, int, int], ...],
        pools_c: tuple[tuple[int, int], ...],
        notes: tuple[int, ...],
        *,
        H_full: tuple | None = None,
        pools_full: tuple | None = None,
    ) -> ValTuple:
        if self.enforce_score_gate:
            key = (H_c, pools_c, notes)
            cached = self._term_gate_cache.get(key)
            if cached is not None:
                return cached
            if H_full is not None and pools_full is not None:
                ev = evaluate_terminal_state(
                    H_full,
                    pools_full,
                    notes,
                    self.main_disc_ids,
                    self.rules,
                    self.budget,
                    self.obj_cfg,
                    enforce_score_gate=True,
                )
            else:
                items = []
                sid = 0
                for t, lv, cnt in H_c:
                    for _ in range(cnt):
                        items.append(PotentialItem(sid, 1, 1, t, lv, must_max6=(t == 6)))
                        sid += 1
                for t, cnt in pools_c:
                    for _ in range(cnt):
                        items.append(PotentialItem(sid, 1, 1, t, 0, must_max6=(t == 6)))
                        sid += 1
                ev = evaluate_terminal_state(
                    (),
                    (),
                    notes,
                    self.main_disc_ids,
                    self.rules,
                    self.budget,
                    self.obj_cfg,
                    items_override=items,
                    enforce_score_gate=True,
                )
            val = (
                float(ev.tiered_reward),
                1.0 if ev.mod_graduated else 0.0,
                1.0 if ev.mod_all_must6 else 0.0,
                1.0 if ev.mod_all_concerto_lv1 else 0.0,
            )
            self._term_gate_cache[key] = val
            return val

        pot_r, all_m6 = self._eval_pot_part(H_c, pools_c)
        note_r, all_c1 = self._eval_note_part(notes)
        grad = all_m6 and all_c1
        r = pot_r + note_r + (self.obj_cfg.bonus_graduated if grad else 0.0)
        return (
            float(r),
            1.0 if grad else 0.0,
            1.0 if all_m6 else 0.0,
            1.0 if all_c1 else 0.0,
        )

    def _prune_mask(self, mask: int, coins: int, notes: tuple[int, ...]) -> tuple[int, bool]:
        """剔除永不可购的商品位，并返回 `(pruned_mask, has_affordable_drink)`。"""
        out = 0
        has_drink = False
        m = mask
        while m:
            lsb = m & -m
            bit = lsb.bit_length() - 1
            m ^= lsb
            it = self.shelf[bit]
            if coins < it.price:
                continue
            if it.kind == "note":
                if self.allow_buy_note and notes[it.note_idx] < 99:
                    out |= lsb
            else:
                out |= lsb
                has_drink = True
        return out, has_drink

    def _bump_states(self) -> None:
        self.states_expanded += 1
        if self.states_expanded > self.max_states:
            raise _AbortExact("max_states_exceeded")

    # ------------------------------------------------------------------
    # 无可购饮品分支：采用折叠态 H_c = ((t, lv, cnt), ...)，pools 恒定
    # ------------------------------------------------------------------
    def eval_enhance_compact(
        self,
        coins: int,
        paid_idx: int,
        free_enh: bool,
        H_c: tuple[tuple[int, int, int], ...],
        pools_c: tuple[tuple[int, int], ...],
        notes: tuple[int, ...],
        mask: int,
        eBel: tuple,
    ) -> ValTuple:
        cost = 0 if free_enh else PRICES[min(paid_idx, 6)]
        nxt_coins = coins - cost
        nxt_free = False
        nxt_paid = paid_idx if free_enh else min(6, paid_idx + 1)

        elig = [(t, lv, cnt) for t, lv, cnt in H_c if lv < 6]
        total_u = sum(cnt for _t, _lv, cnt in elig)
        m = min(3, total_u)
        total_u5 = sum(cnt for _t, lv, cnt in elig if lv == 5)

        total_draws = math.comb(total_u, m)
        w_all5 = math.comb(total_u5, m)
        w_not5 = total_draws - w_all5
        p_crit, bel_false, bel_true, bel_hidden = _ebel_transition_info(eBel)

        acc_r = acc_g = acc_m6 = acc_c1 = 0.0

        # 事件 A: 全为 5 级卡（暴击不可观测 -> visible_b = None，全部 5->6）
        if w_all5 > 0:
            items_5: list[tuple[int, ValTuple]] = []
            for t, lv, cnt in elig:
                if lv == 5:
                    h_next = _inc_compact_H(H_c, t, 5, 6)
                    v = self.solve_compact(
                        nxt_coins, nxt_paid, nxt_free, h_next, pools_c, notes, mask, bel_hidden
                    )
                    items_5.append((cnt, v))
            e_all5 = _hypergeom_max_expectation(items_5, m)
            p_a = w_all5 / float(total_draws)
            acc_r += p_a * e_all5[0]
            acc_g += p_a * e_all5[1]
            acc_m6 += p_a * e_all5[2]
            acc_c1 += p_a * e_all5[3]

        # 事件 B: 至少 1 张 <5 级卡（暴击严格可观测 -> visible_b = b）
        if w_not5 > 0:
            p_b_event = w_not5 / float(total_draws)
            if bel_false is not None and p_crit < 1.0:
                items_f: list[tuple[int, bool, ValTuple]] = []
                for t, lv, cnt in elig:
                    h_next = _inc_compact_H(H_c, t, lv, lv + 1)
                    v = self.solve_compact(
                        nxt_coins, nxt_paid, nxt_free, h_next, pools_c, notes, mask, bel_false
                    )
                    items_f.append((cnt, lv == 5, v))
                ef = _hypergeom_not_all_lv5_max_expectation(items_f, m)
                wf = p_b_event * (1.0 - p_crit)
                acc_r += wf * ef[0]
                acc_g += wf * ef[1]
                acc_m6 += wf * ef[2]
                acc_c1 += wf * ef[3]

            if bel_true is not None and p_crit > 0.0:
                items_t: list[tuple[int, bool, ValTuple]] = []
                for t, lv, cnt in elig:
                    h_next = _inc_compact_H(H_c, t, lv, min(6, lv + 2))
                    v = self.solve_compact(
                        nxt_coins, nxt_paid, nxt_free, h_next, pools_c, notes, mask, bel_true
                    )
                    items_t.append((cnt, lv == 5, v))
                et = _hypergeom_not_all_lv5_max_expectation(items_t, m)
                wt = p_b_event * p_crit
                acc_r += wt * et[0]
                acc_g += wt * et[1]
                acc_m6 += wt * et[2]
                acc_c1 += wt * et[3]

        return (acc_r, acc_g, acc_m6, acc_c1)

    def solve_compact(
        self,
        coins: int,
        paid_idx: int,
        free_enh: bool,
        H_c: tuple[tuple[int, int, int], ...],
        pools_c: tuple[tuple[int, int], ...],
        notes: tuple[int, ...],
        mask: int,
        eBel: tuple,
    ) -> ValTuple:
        pruned_mask, _ = self._prune_mask(mask, coins, notes)
        has_elig = any(lv < 6 for _t, lv, _cnt in H_c)
        enh_cost = 0 if free_enh else PRICES[min(paid_idx, 6)]
        can_enh = has_elig and (free_enh or coins >= enh_cost)

        # 无任何后续操作：直接返回终局值（不占状态表）
        if pruned_mask == 0 and not can_enh:
            return self.eval_terminal(H_c, pools_c, notes)

        key_paid = paid_idx if can_enh else -1
        key_ebel = eBel if can_enh else ()
        key = (coins, key_paid, free_enh and can_enh, H_c, pools_c, notes, pruned_mask, key_ebel)
        cached = self._memo_compact.get(key)
        if cached is not None:
            return cached

        self._bump_states()
        best = self.eval_terminal(H_c, pools_c, notes)

        # 1. BUY_NOTE（内部节点对同规格音符去重）
        if self.allow_buy_note and pruned_mask:
            seen_note_spec: set[tuple[int, int, int]] = set()
            m = pruned_mask
            while m:
                lsb = m & -m
                bit = lsb.bit_length() - 1
                m ^= lsb
                it = self.shelf[bit]
                if it.kind != "note":
                    continue
                spec = (it.note_idx, it.quantity, it.price)
                if spec in seen_note_spec:
                    continue
                seen_note_spec.add(spec)
                n_list = list(notes)
                n_list[it.note_idx] += it.quantity
                v = self.solve_compact(
                    coins - it.price,
                    paid_idx,
                    free_enh,
                    H_c,
                    pools_c,
                    tuple(n_list),
                    pruned_mask ^ lsb,
                    eBel,
                )
                if v > best:
                    best = v

        # 2. ENHANCE
        if can_enh:
            v = self.eval_enhance_compact(
                coins, paid_idx, free_enh, H_c, pools_c, notes, pruned_mask, eBel
            )
            if v > best:
                best = v

        self._memo_compact[key] = best
        return best

    # ------------------------------------------------------------------
    # 含单次零重抽饮品分支：保留完整 (H_full, pools_full) 直至不再有可购饮品
    # ------------------------------------------------------------------
    def eval_drink_page(
        self,
        coins_after: int,
        paid_idx: int,
        free_enh: bool,
        H_full: tuple,
        pools_full: tuple,
        notes: tuple[int, ...],
        mask_after: int,
        eBel: tuple,
        drink_role: int,
    ) -> ValTuple:
        """精确求单次无重抽饮品页期望（`coins_after < 40`，返回商店后至多剩 `freeEnhance` 与 `LEAVE`）。"""
        if coins_after >= REROLL_COST:
            raise _AbortExact("drink_allows_reroll")

        # 1. 角色抽取分布
        if drink_role == 2:
            role_probs: list[tuple[int, float]] = [(1, 1.0)]
        else:
            raw_w = []
            for r in (1, 2, 3):
                c_r = sum(row[4] for row in H_full if row[0] == r)
                tau = 6 if r == 1 else 5
                w = max(1, min(100, 30 * min(4, max(0, tau - c_r)) - 10))
                raw_w.append((4 if r == 1 else 3) * w)
            w_sum = float(sum(raw_w))
            role_probs = [(r, raw_w[r - 1] / w_sum) for r in (1, 2, 3)]

        # 买完饮品后 coins_after < 40 -> 对真实货架 mask 自动剪清为 0，立即切回极速 compact 递归！
        post_mask, _ = self._prune_mask(mask_after, coins_after, notes)
        base_pools_c = _compact_pools(pools_full)
        base_H_c = _compact_H(H_full)

        def _post_drink_value(H_c_next: tuple, pools_c_next: tuple) -> ValTuple:
            return self.solve_compact(
                coins_after, paid_idx, free_enh, H_c_next, pools_c_next, notes, post_mask, eBel
            )

        tot_r = tot_g = tot_m6 = tot_c1 = 0.0

        for role, p_role in role_probs:
            owned = [row for row in H_full if row[0] == role]
            eligible = [row for row in owned if row[3] < 6]
            c = sum(row[4] for row in owned)
            u = sum(row[4] for row in eligible)
            if c - u >= 10:
                raise _AbortExact("role_pool_exhausted")

            nr = pools_full[2 * role - 2]
            nc = pools_full[2 * role - 1]
            old_r = [row for row in eligible if row[1] == 1]
            old_c = [row for row in eligible if row[1] == 2]
            u_r = sum(row[4] for row in old_r)
            u_c = sum(row[4] for row in old_c)

            # 预计算该角色各老牌升级 +1 后的价值（只依赖 (target, lv)）
            old_val_cache: dict[tuple[int, int], ValTuple] = {}

            def _get_old_val(t: int, lv: int) -> ValTuple:
                k = (t, lv)
                v = old_val_cache.get(k)
                if v is None:
                    h_next = _inc_compact_H(base_H_c, t, lv, lv + 1)
                    v = _post_drink_value(h_next, base_pools_c)
                    old_val_cache[k] = v
                return v

            old_r_items = [(row[4], _get_old_val(row[2], row[3])) for row in old_r]
            old_c_items = [(row[4], _get_old_val(row[2], row[3])) for row in old_c]

            q_old = _ordinary_old_prob(c, role)
            old_n_dist = _old_n_distribution(u, q_old)

            # 仅当存在 new_n > 0 支路时才预计算新牌 (target, grade) 价值
            new_val_cache: dict[tuple[int, int], ValTuple] = {}

            def _get_new_val(t: int, grade: int) -> ValTuple:
                k = (t, grade)
                v = new_val_cache.get(k)
                if v is None:
                    # 从 pools_c 减 1 个 t，向 H_c 加 1 个 (t, grade)
                    pd = dict(base_pools_c)
                    if pd[t] == 1:
                        del pd[t]
                    else:
                        pd[t] -= 1
                    pools_c_next = tuple(sorted(pd.items()))
                    hd = {(tt, lv): cnt for tt, lv, cnt in base_H_c}
                    hd[(t, grade)] = hd.get((t, grade), 0) + 1
                    H_c_next = tuple((tt, lv, cnt) for (tt, lv), cnt in sorted(hd.items()))
                    v = _post_drink_value(H_c_next, pools_c_next)
                    new_val_cache[k] = v
                return v

            r_acc_r = r_acc_g = r_acc_m6 = r_acc_c1 = 0.0

            for old_n, p_old_n in old_n_dist:
                new_n = 3 - old_n
                if new_n > len(nr) + len(nc) or old_n > u_r + u_c:
                    raise _AbortExact("pool_exhausted")

                # 1) 汇总 old_n 张老牌的最大值精确分布
                old_max_agg: dict[ValTuple, float] = defaultdict(float)
                if old_n > 0:
                    ko_dist = _clamped_binomial_1_5(old_n, u_r, u_c)
                    for ko, p_ko in ko_dist:
                        kc_old = old_n - ko
                        if ko > 0 and kc_old > 0:
                            dr = _hypergeom_max_dist(old_r_items, ko)
                            dc = _hypergeom_max_dist(old_c_items, kc_old)
                            for vr, pr in dr:
                                for vc, pc in dc:
                                    old_max_agg[vr if vr >= vc else vc] += p_ko * pr * pc
                        elif ko > 0:
                            for vr, pr in _hypergeom_max_dist(old_r_items, ko):
                                old_max_agg[vr] += p_ko * pr
                        else:
                            for vc, pc in _hypergeom_max_dist(old_c_items, kc_old):
                                old_max_agg[vc] += p_ko * pc

                if new_n == 0:
                    for val, pv in old_max_agg.items():
                        w = p_old_n * pv
                        r_acc_r += w * val[0]
                        r_acc_g += w * val[1]
                        r_acc_m6 += w * val[2]
                        r_acc_c1 += w * val[3]
                    continue

                # 2) 汇总 new_n 张新牌的最大值精确分布（严格含 P/Q/h 与 _new_draw 序规则）
                grade_dist = _new_grade_sequence_dist(self.P0, self.Q0, self.h0_ge_10, new_n)
                kr_dist = _clamped_binomial_1_5(new_n, len(nr), len(nc))
                new_max_agg: dict[ValTuple, float] = defaultdict(float)

                for kr, p_kr in kr_dist:
                    kc = new_n - kr
                    rare_seqs = _ordered_pool_draws(nr, kr)
                    comm_seqs = _ordered_pool_draws(nc, kc)
                    for r_seq, p_r in rare_seqs:
                        for c_seq, p_c in comm_seqs:
                            p_seq = p_kr * p_r * p_c
                            targets_seq = r_seq + c_seq
                            for g_seq, p_g in grade_dist:
                                best_new = _get_new_val(targets_seq[0], g_seq[0])
                                for j in range(1, new_n):
                                    cand = _get_new_val(targets_seq[j], g_seq[j])
                                    if cand > best_new:
                                        best_new = cand
                                new_max_agg[best_new] += p_seq * p_g

                if old_n == 0:
                    for val, pv in new_max_agg.items():
                        w = p_old_n * pv
                        r_acc_r += w * val[0]
                        r_acc_g += w * val[1]
                        r_acc_m6 += w * val[2]
                        r_acc_c1 += w * val[3]
                else:
                    for vn, pn in new_max_agg.items():
                        for vo, po in old_max_agg.items():
                            vm = vn if vn >= vo else vo
                            w = p_old_n * pn * po
                            r_acc_r += w * vm[0]
                            r_acc_g += w * vm[1]
                            r_acc_m6 += w * vm[2]
                            r_acc_c1 += w * vm[3]

            tot_r += p_role * r_acc_r
            tot_g += p_role * r_acc_g
            tot_m6 += p_role * r_acc_m6
            tot_c1 += p_role * r_acc_c1

        return (tot_r, tot_g, tot_m6, tot_c1)

    def eval_enhance_full(
        self,
        coins: int,
        paid_idx: int,
        free_enh: bool,
        H_full: tuple,
        pools_full: tuple,
        notes: tuple[int, ...],
        mask: int,
        eBel: tuple,
    ) -> ValTuple:
        cost = 0 if free_enh else PRICES[min(paid_idx, 6)]
        nxt_coins = coins - cost
        nxt_free = False
        nxt_paid = paid_idx if free_enh else min(6, paid_idx + 1)

        # 若强化后不再有可购饮品，直接降维至 compact 加速！
        nxt_mask, has_drink = self._prune_mask(mask, nxt_coins, notes)
        if not has_drink:
            return self.eval_enhance_compact(
                coins,
                paid_idx,
                free_enh,
                _compact_H(H_full),
                _compact_pools(pools_full),
                notes,
                nxt_mask,
                eBel,
            )

        elig = [row for row in H_full if row[3] < 6]
        total_u = sum(row[4] for row in elig)
        m = min(3, total_u)
        total_u5 = sum(row[4] for row in elig if row[3] == 5)

        total_draws = math.comb(total_u, m)
        w_all5 = math.comb(total_u5, m)
        w_not5 = total_draws - w_all5
        p_crit, bel_false, bel_true, bel_hidden = _ebel_transition_info(eBel)

        acc_r = acc_g = acc_m6 = acc_c1 = 0.0

        if w_all5 > 0:
            items_5: list[tuple[int, ValTuple]] = []
            for r, q, t, lv, cnt in elig:
                if lv == 5:
                    h_next = _inc_full_H(H_full, r, q, t, 5, 6)
                    v = self.solve_full(
                        nxt_coins, nxt_paid, nxt_free, h_next, pools_full, notes, nxt_mask, bel_hidden
                    )
                    items_5.append((cnt, v))
            e_all5 = _hypergeom_max_expectation(items_5, m)
            p_a = w_all5 / float(total_draws)
            acc_r += p_a * e_all5[0]
            acc_g += p_a * e_all5[1]
            acc_m6 += p_a * e_all5[2]
            acc_c1 += p_a * e_all5[3]

        if w_not5 > 0:
            p_b_event = w_not5 / float(total_draws)
            if bel_false is not None and p_crit < 1.0:
                items_f: list[tuple[int, bool, ValTuple]] = []
                for r, q, t, lv, cnt in elig:
                    h_next = _inc_full_H(H_full, r, q, t, lv, lv + 1)
                    v = self.solve_full(
                        nxt_coins, nxt_paid, nxt_free, h_next, pools_full, notes, nxt_mask, bel_false
                    )
                    items_f.append((cnt, lv == 5, v))
                ef = _hypergeom_not_all_lv5_max_expectation(items_f, m)
                wf = p_b_event * (1.0 - p_crit)
                acc_r += wf * ef[0]
                acc_g += wf * ef[1]
                acc_m6 += wf * ef[2]
                acc_c1 += wf * ef[3]

            if bel_true is not None and p_crit > 0.0:
                items_t: list[tuple[int, bool, ValTuple]] = []
                for r, q, t, lv, cnt in elig:
                    h_next = _inc_full_H(H_full, r, q, t, lv, min(6, lv + 2))
                    v = self.solve_full(
                        nxt_coins, nxt_paid, nxt_free, h_next, pools_full, notes, nxt_mask, bel_true
                    )
                    items_t.append((cnt, lv == 5, v))
                et = _hypergeom_not_all_lv5_max_expectation(items_t, m)
                wt = p_b_event * p_crit
                acc_r += wt * et[0]
                acc_g += wt * et[1]
                acc_m6 += wt * et[2]
                acc_c1 += wt * et[3]

        return (acc_r, acc_g, acc_m6, acc_c1)

    def solve_full(
        self,
        coins: int,
        paid_idx: int,
        free_enh: bool,
        H_full: tuple,
        pools_full: tuple,
        notes: tuple[int, ...],
        mask: int,
        eBel: tuple,
    ) -> ValTuple:
        pruned_mask, has_drink = self._prune_mask(mask, coins, notes)
        if not has_drink:
            return self.solve_compact(
                coins,
                paid_idx,
                free_enh,
                _compact_H(H_full),
                _compact_pools(pools_full),
                notes,
                pruned_mask,
                eBel,
            )

        has_elig = any(row[3] < 6 for row in H_full)
        enh_cost = 0 if free_enh else PRICES[min(paid_idx, 6)]
        can_enh = has_elig and (free_enh or coins >= enh_cost)

        key_paid = paid_idx if can_enh else -1
        key_ebel = eBel if can_enh else ()
        key = (coins, key_paid, free_enh and can_enh, H_full, notes, pruned_mask, key_ebel)
        cached = self._memo_full.get(key)
        if cached is not None:
            return cached

        self._bump_states()
        H_c = _compact_H(H_full)
        pools_c = _compact_pools(pools_full)
        best = self.eval_terminal(H_c, pools_c, notes, H_full=H_full, pools_full=pools_full)

        seen_note_spec: set[tuple[int, int, int]] = set()
        seen_drink_spec: set[tuple[int, int]] = set()
        m = pruned_mask
        while m:
            lsb = m & -m
            bit = lsb.bit_length() - 1
            m ^= lsb
            it = self.shelf[bit]
            if it.kind == "note":
                if not self.allow_buy_note:
                    continue
                spec_n = (it.note_idx, it.quantity, it.price)
                if spec_n in seen_note_spec:
                    continue
                seen_note_spec.add(spec_n)
                n_list = list(notes)
                n_list[it.note_idx] += it.quantity
                v = self.solve_full(
                    coins - it.price,
                    paid_idx,
                    free_enh,
                    H_full,
                    pools_full,
                    tuple(n_list),
                    pruned_mask ^ lsb,
                    eBel,
                )
                if v > best:
                    best = v
            else:
                spec_d = (it.role, it.price)
                if spec_d in seen_drink_spec:
                    continue
                seen_drink_spec.add(spec_d)
                v = self.eval_drink_page(
                    coins - it.price,
                    paid_idx,
                    free_enh,
                    H_full,
                    pools_full,
                    notes,
                    pruned_mask ^ lsb,
                    eBel,
                    it.role,
                )
                if v > best:
                    best = v

        if can_enh:
            v = self.eval_enhance_full(
                coins, paid_idx, free_enh, H_full, pools_full, notes, pruned_mask, eBel
            )
            if v > best:
                best = v

        self._memo_full[key] = best
        return best


def _unsolved(reason: str, states: int, t0: float) -> F20ExactResult:
    empty = np.empty(0, dtype=np.float64)
    return F20ExactResult(
        solved=False,
        exact_mode="unsolved",
        reason=reason,
        best_action_index=-1,
        q_reward=empty,
        p_grad=empty,
        p_must6=empty,
        p_c1=empty,
        states_expanded=int(states),
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def solve_f20_exact(
    snapshot: Any,
    actions: Sequence[Any],
    rules: Any,
    budget: ModifierBudget,
    obj_cfg: TieredObjectiveConfig = DEFAULT_UNIVERSAL_OBJECTIVE,
    *,
    max_states: int = 20000,
    allow_single_no_reroll_drink: bool = True,
    allow_buy_note: bool = True,
    enforce_score_gate: bool = False,
) -> F20ExactResult:
    """在 F20 无补货低币商店执行严格零泄漏的精确 Expectimax 求解。

    参数:
    - `snapshot`: 仅含公开状态的 `PublicStateSnapshot`（拒绝任何带私有 `_latent`/`_rng` 的对象）；
    - `actions`: 当前菜单合法动作序列（兼容 `JointRoot` 与 MAA 动作格式）；
    - `rules`: 静态规则对象（`NoteRules` / `_MaaLiteRules`）；
    - `budget`: 纪录修改道具预算 `ModifierBudget(pot_budget, note_budget)`；
    - `obj_cfg`: 真实分层终局评估目标 `TieredObjectiveConfig`；
    - `max_states`: 最大展开状态预算，超出后安全返回 `solved=False`；
    - `allow_single_no_reroll_drink`: 是否允许求解 `coins - drink.price < 40` 的单次零重抽饮品状态。
    """
    t0 = time.perf_counter()

    # 零泄漏防火墙：物理拒绝私有 Episode
    if hasattr(snapshot, "_latent") or hasattr(snapshot, "_note_latent") or hasattr(snapshot, "_rng"):
        raise TypeError("solve_f20_exact requires PublicStateSnapshot, NEVER a private Episode object!")

    actions = tuple(actions)
    if not actions:
        return _unsolved("empty_actions", 0, t0)

    core = snapshot.core
    if str(core.phase) != "SHOP":
        return _unsolved(f"not_shop:{core.phase}", 0, t0)
    if int(core.shopOrdinal) != 4:
        return _unsolved(f"not_f20_shop:{core.shopOrdinal}", 0, t0)
    if int(core.restocks) != 0:
        return _unsolved(f"restocks_remaining:{core.restocks}", 0, t0)
    if str(core.shopReturnPhase) != "END":
        return _unsolved(f"shop_return_not_end:{core.shopReturnPhase}", 0, t0)

    coins = int(core.coins)
    paid_idx = int(core.paidIndex)
    free_enh = bool(core.freeEnhance)
    H_full = tuple(tuple(int(v) for v in row) for row in core.H)
    pools_full = tuple(tuple(int(v) for v in p) for p in core.pools)
    notes = tuple(int(x) for x in snapshot.notes)
    eBel = tuple(core.eBel)

    shelf = _extract_shelf_items(snapshot)
    mapped_actions = _map_caller_actions(actions, shelf)
    if mapped_actions is None:
        return _unsolved("unmapped_action", 0, t0)

    # 顶层可购饮品包络预检（F20 无补货商店金币单调非增，根部满足即全树满足）
    full_mask = (1 << len(shelf)) - 1
    affordable_drinks = [it for it in shelf if it.kind == "drink" and it.price <= coins]
    if affordable_drinks:
        if not allow_single_no_reroll_drink:
            return _unsolved("affordable_drink_disabled", 0, t0)
        if any(coins - it.price >= REROLL_COST for it in affordable_drinks):
            return _unsolved("drink_allows_reroll", 0, t0)
        exact_mode = "single_no_reroll_drink_exact"
    else:
        exact_mode = "no_drink_exact"

    solver = _F20ExactSolver(
        snapshot,
        shelf,
        rules,
        budget,
        obj_cfg,
        max_states=max_states,
        allow_single_no_reroll_drink=allow_single_no_reroll_drink,
        allow_buy_note=allow_buy_note,
        enforce_score_gate=enforce_score_gate,
    )

    H_c = _compact_H(H_full)
    pools_c = _compact_pools(pools_full)
    has_elig = any(row[3] < 6 for row in H_full)

    n_acts = len(actions)
    q_reward = np.empty(n_acts, dtype=np.float64)
    p_grad = np.empty(n_acts, dtype=np.float64)
    p_must6 = np.empty(n_acts, dtype=np.float64)
    p_c1 = np.empty(n_acts, dtype=np.float64)

    root_action_cache: dict[tuple, ValTuple] = {}

    try:
        for i, (akind, bit) in enumerate(mapped_actions):
            if akind == "LEAVE":
                ckey = ("LEAVE",)
                val = root_action_cache.get(ckey)
                if val is None:
                    val = solver.eval_terminal(
                        H_c, pools_c, notes, H_full=H_full, pools_full=pools_full
                    )
                    root_action_cache[ckey] = val
            elif akind == "ENHANCE":
                cost = 0 if free_enh else PRICES[min(paid_idx, 6)]
                if not has_elig or (not free_enh and coins < cost):
                    return _unsolved("illegal_enhance", solver.states_expanded, t0)
                ckey = ("ENHANCE",)
                val = root_action_cache.get(ckey)
                if val is None:
                    if exact_mode == "no_drink_exact":
                        val = solver.eval_enhance_compact(
                            coins, paid_idx, free_enh, H_c, pools_c, notes, full_mask, eBel
                        )
                    else:
                        val = solver.eval_enhance_full(
                            coins, paid_idx, free_enh, H_full, pools_full, notes, full_mask, eBel
                        )
                    root_action_cache[ckey] = val
            elif akind == "BUY_NOTE":
                if not allow_buy_note:
                    return _unsolved("buy_note_disabled", solver.states_expanded, t0)
                it = shelf[bit]
                if coins < it.price or notes[it.note_idx] >= 99:
                    return _unsolved("illegal_buy_note", solver.states_expanded, t0)
                ckey = ("BUY_NOTE", it.note_idx, it.quantity, it.price)
                val = root_action_cache.get(ckey)
                if val is None:
                    n_list = list(notes)
                    n_list[it.note_idx] += it.quantity
                    nxt_notes = tuple(n_list)
                    nxt_mask = full_mask ^ (1 << bit)
                    if exact_mode == "no_drink_exact":
                        val = solver.solve_compact(
                            coins - it.price, paid_idx, free_enh, H_c, pools_c, nxt_notes, nxt_mask, eBel
                        )
                    else:
                        val = solver.solve_full(
                            coins - it.price,
                            paid_idx,
                            free_enh,
                            H_full,
                            pools_full,
                            nxt_notes,
                            nxt_mask,
                            eBel,
                        )
                    root_action_cache[ckey] = val
            elif akind == "BUY":
                it = shelf[bit]
                if coins < it.price:
                    return _unsolved("illegal_buy_drink", solver.states_expanded, t0)
                ckey = ("BUY", it.role, it.price)
                val = root_action_cache.get(ckey)
                if val is None:
                    val = solver.eval_drink_page(
                        coins - it.price,
                        paid_idx,
                        free_enh,
                        H_full,
                        pools_full,
                        notes,
                        full_mask ^ (1 << bit),
                        eBel,
                        it.role,
                    )
                    root_action_cache[ckey] = val
            else:
                return _unsolved(f"unsupported_action:{akind}", solver.states_expanded, t0)

            q_reward[i] = val[0]
            p_grad[i] = val[1]
            p_must6[i] = val[2]
            p_c1[i] = val[3]
    except _AbortExact as exc:
        return _unsolved(exc.reason, solver.states_expanded, t0)

    best_idx = 0
    best_key = (float(q_reward[0]), float(p_grad[0]), float(p_must6[0]), float(p_c1[0]))
    for i in range(1, n_acts):
        cand_key = (float(q_reward[i]), float(p_grad[i]), float(p_must6[i]), float(p_c1[i]))
        if cand_key[0] > best_key[0] + 1e-12 or (
            abs(cand_key[0] - best_key[0]) <= 1e-12 and cand_key[1:] > best_key[1:]
        ):
            best_key = cand_key
            best_idx = i

    return F20ExactResult(
        solved=True,
        exact_mode=exact_mode,
        reason="ok",
        best_action_index=best_idx,
        q_reward=q_reward,
        p_grad=p_grad,
        p_must6=p_must6,
        p_c1=p_c1,
        states_expanded=solver.states_expanded,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


__all__ = [
    "F20ExactResult",
    "solve_f20_exact",
]
