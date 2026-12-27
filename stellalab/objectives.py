"""实战分层毕业奖励函数与 4 档修改道具条件化评估器。

设计核心（严格对齐 SPEC.md §3）：
- T0 硬门槛（决定是不是废纪录）：
  1) 预设中所有标 6 级的核心潜能（must6）全部满 6 级（all_must6_maxed）；
  2) 主秘纹绑定的全部协奏至少各开 1 级（all_concerto_lv1）；
  3) graduated = all_must6_maxed AND all_concerto_lv1。
- T1 次要目标：预设中 1~5 级潜能的有效推进。
- T2 锦上添花：全开 1 级后的额外协奏等级（2~5 级）、额外潜能等级、总有效音符分。
- 4 档可切换修改道具条件：(pot_budget in {0, 5}) x (note_budget in {0, 15})。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Sequence

from .modifiers import (
    DEFAULT_NOTE_BUDGET,
    DEFAULT_POTENTIAL_BUDGET,
    MAX_POTENTIAL_LEVEL,
    NoteModifyResult,
    PotentialItem,
    PotentialModifyResult,
    extract_concerto_tables,
    optimize_notes_with_melody,
    optimize_potentials_with_brew,
)

# 4 档标准修改道具模式
BUDGET_MODES = (
    (0, 0),    # 纯裸凹（不消耗任何修改道具）
    (5, 0),    # 仅用臻藏之酿（5 点潜能调整）
    (0, 15),   # 仅用万籁之音（15 枚音符调整）
    (5, 15),   # 全道具保毕业（臻藏 5 点 + 万籁 15 枚）
)


@dataclass(frozen=True)
class ModifierBudget:
    pot_budget: int = DEFAULT_POTENTIAL_BUDGET
    note_budget: int = DEFAULT_NOTE_BUDGET

    def __post_init__(self) -> None:
        if (
            isinstance(self.pot_budget, bool)
            or isinstance(self.note_budget, bool)
            or not (isinstance(self.pot_budget, int) or hasattr(self.pot_budget, "__index__"))
            or not (isinstance(self.note_budget, int) or hasattr(self.note_budget, "__index__"))
        ):
            raise TypeError("pot_budget and note_budget must be ints, not bool/float/str")
        pb = int(self.pot_budget.__index__())
        nb = int(self.note_budget.__index__())
        if pb < 0 or pb > DEFAULT_POTENTIAL_BUDGET:
            raise ValueError(
                f"pot_budget must be in [0, {DEFAULT_POTENTIAL_BUDGET}], got {self.pot_budget!r}"
            )
        if nb < 0 or nb > DEFAULT_NOTE_BUDGET:
            raise ValueError(
                f"note_budget must be in [0, {DEFAULT_NOTE_BUDGET}], got {self.note_budget!r}"
            )
        object.__setattr__(self, "pot_budget", pb)
        object.__setattr__(self, "note_budget", nb)

    def as_condition_vector(self) -> tuple[float, float]:
        """归一化条件开关向量，供神经网络输入（[0,1]^2）。"""
        return (
            self.pot_budget / float(DEFAULT_POTENTIAL_BUDGET),
            self.note_budget / float(DEFAULT_NOTE_BUDGET),
        )


@dataclass(frozen=True)
class TieredObjectiveConfig:
    """分层毕业奖励权重配置（标量单位近似等价于“等效潜能等级”量纲，便于训练稳定）。"""

    # T0: 必满 6 级核心潜能
    w_must6_level: float = 2.0            # 每级必满 6 级潜能权重
    penalty_must6_unacquired: float = 4.0 # 必满 6 级处于 0 级未解锁（道具无法补救）额外惩罚
    bonus_all_must6: float = 16.0         # 全部必满 6 级达成奖励

    # T0: 协奏各开 1 级
    w_concerto_lv1: float = 4.5           # 每条协奏从 0->1 级激活权重
    bonus_all_concerto_lv1: float = 12.0  # 全部协奏开出 1 级达成奖励

    # T0 联合毕业终极大奖
    bonus_graduated: float = 20.0         # all_must6 AND all_concerto_lv1 同时达成

    # T1: 非必满预设目标（1 <= target <= 5）
    w_secondary_level: float = 0.8

    # T2: 锦上添花（越多越好，但不喧宾夺主）
    w_concerto_extra_level: float = 0.7   # 协奏 2~5 级每额外 1 级权重
    w_extra_potential: float = 0.04       # 溢出/非目标额外潜能等级
    w_note_total: float = 0.01            # 总有效音符枚数（每枚，上限 99/类）

    # 可选特化：对各条协奏的额外加权（默认等权 1.0）
    concerto_extra_weights: tuple[float, ...] | None = None
    # 可选特化：对关键音符（如光尘沙的技伤 90016 / 光 90022 / 暴击 90012）的轻微额外加权
    preferred_note_indices: tuple[int, ...] = ()
    w_preferred_note: float = 0.015

    # 可选 v2/RSI 训练期引导（默认均为 0.0，确保评估口径与 v1 100% 逐比特一致）
    w_smooth_must6_progress: float = 0.0
    w_smooth_unlock_ratio: float = 0.0
    bonus_all_must6_unlocked: float = 0.0


DEFAULT_UNIVERSAL_OBJECTIVE = TieredObjectiveConfig()


def make_v2_training_objective(
    base_cfg: TieredObjectiveConfig = DEFAULT_UNIVERSAL_OBJECTIVE,
    *,
    concerto_extra_level: float = 0.35,
    smooth_must6: float = 8.0,
    smooth_unlock: float = 6.0,
) -> TieredObjectiveConfig:
    """构造 v2 训练期平滑塑形目标（仅用于训练期 CRN/MC 回归；验证与终评严禁使用）。"""
    return replace(
        base_cfg,
        w_concerto_extra_level=float(concerto_extra_level),
        w_smooth_must6_progress=float(smooth_must6),
        w_smooth_unlock_ratio=float(smooth_unlock),
    )


def make_rsi_training_objective(
    base_cfg: TieredObjectiveConfig = DEFAULT_UNIVERSAL_OBJECTIVE,
    *,
    grad_bonus: float = 45.0,
    unlock_bonus: float = 15.0,
    concerto_extra_level: float = 0.20,
    smooth_must6: float = 10.0,
    smooth_unlock: float = 8.0,
) -> TieredObjectiveConfig:
    """构造 RSI 毕业率优先塑形目标（仅用于训练期 CRN/MC 回归；验证与终评严禁使用）。"""
    return replace(
        base_cfg,
        bonus_graduated=float(grad_bonus),
        bonus_all_must6_unlocked=float(unlock_bonus),
        w_concerto_extra_level=float(concerto_extra_level),
        w_smooth_must6_progress=float(smooth_must6),
        w_smooth_unlock_ratio=float(smooth_unlock),
    )


@dataclass(frozen=True)
class TerminalEvaluation:
    budget: ModifierBudget
    # 原始（未使用道具）指标
    raw_potential_effective: int
    raw_must6_maxed: int
    raw_must6_total: int
    raw_all_must6: bool
    raw_concerto_lv1_count: int
    raw_concerto_total_groups: int
    raw_all_concerto_lv1: bool
    raw_concerto_level_sum: int
    raw_graduated: bool
    # 修改后（使用 budget 对应道具最优修补后）指标
    mod_potential_effective: int
    mod_must6_maxed: int
    mod_must6_unlocked: int
    mod_all_must6: bool
    mod_concerto_lv1_count: int
    mod_all_concerto_lv1: bool
    mod_concerto_level_sum: int
    mod_graduated: bool
    # 标量奖励与明细
    tiered_reward: float
    pot_modify: PotentialModifyResult
    note_modify: NoteModifyResult
    build_score_estimate: int


def items_from_state(H: Sequence[Sequence[int]], pools: Sequence[Sequence[int]]) -> tuple[PotentialItem, ...]:
    """从 stella_sim / JointRoot 的公开状态 (H, pools) 展开全部 36 项普通潜能。

    - H 的每行: (role, quality, target, actual, count)
    - pools: 6 个未学列表，依次为 (role 1..3) x (quality 1=稀有, 2=普通)
    """
    items: list[PotentialItem] = []
    slot_id = 0
    for row in H:
        role, quality, target, actual, count = (int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(row[4]))
        for _ in range(count):
            items.append(
                PotentialItem(
                    slot_id=slot_id,
                    role=role,
                    quality=quality,
                    target=target,
                    actual=actual,
                    must_max6=(target == MAX_POTENTIAL_LEVEL),
                )
            )
            slot_id += 1
    for pool_idx, pool in enumerate(pools):
        role = pool_idx // 2 + 1
        quality = (pool_idx % 2) + 1
        for target in pool:
            t = int(target)
            items.append(
                PotentialItem(
                    slot_id=slot_id,
                    role=role,
                    quality=quality,
                    target=t,
                    actual=0,
                    must_max6=(t == MAX_POTENTIAL_LEVEL),
                )
            )
            slot_id += 1
    return tuple(items)


def estimate_build_score(items: Sequence[PotentialItem], notes: Sequence[int], concerto_score: int) -> int:
    """估算纪录总构筑分（用于核对 >=5800 修改门槛）。"""
    # 6 核心 * 180 + 普通潜能总等级 * 60 + 音符分 + 协奏分
    core_score = 6 * 180
    pot_score = 60 * sum(it.actual for it in items)
    note_score = 15 * sum(min(int(x), 99) for x in notes)
    return core_score + pot_score + note_score + int(concerto_score)


def evaluate_terminal_state(
    H: Sequence[Sequence[int]],
    pools: Sequence[Sequence[int]],
    notes: Sequence[int],
    main_disc_ids: Sequence[int],
    rules: Any,
    budget: ModifierBudget = ModifierBudget(),
    cfg: TieredObjectiveConfig = DEFAULT_UNIVERSAL_OBJECTIVE,
    *,
    items_override: Sequence[PotentialItem] | None = None,
    enforce_score_gate: bool = False,
) -> TerminalEvaluation:
    """评估整塔终局状态：同时给出裸成绩、修改道具精确最优解成绩与分层标量奖励。"""
    items = tuple(items_override) if items_override is not None else items_from_state(H, pools)
    groups = extract_concerto_tables(rules, main_disc_ids)
    notes_tuple = tuple(int(x) for x in notes)

    raw_conc_rows = rules.concerto_levels(notes_tuple, tuple(int(d) for d in main_disc_ids[:3])) if groups else ()
    raw_conc_score = sum(int(r["score"]) for r in raw_conc_rows)
    build_score = estimate_build_score(items, notes_tuple, raw_conc_score)

    # 若启用构筑分门槛（>=5800，纪录等级 >=21）且不达标，则实际不可使用修改道具
    eff_pot_budget = budget.pot_budget if (not enforce_score_gate or build_score >= 5800) else 0
    eff_note_budget = budget.note_budget if (not enforce_score_gate or build_score >= 5800) else 0

    pot_res = optimize_potentials_with_brew(
        items,
        budget=eff_pot_budget,
        w_must6=cfg.w_must6_level,
        w_secondary=cfg.w_secondary_level,
        w_extra=cfg.w_extra_potential,
        all_must6_bonus=cfg.bonus_all_must6,
    )
    note_res = optimize_notes_with_melody(
        notes_tuple,
        groups,
        budget=eff_note_budget,
        group_extra_weights=cfg.concerto_extra_weights,
        w_lv1=cfg.w_concerto_lv1 * 10.0,  # 确保先最大化 1 级条数，再升额外级
        w_extra_lv=cfg.w_concerto_extra_level * 10.0,
    )

    raw_pot_eff = sum(min(it.target, lv) for it, lv in zip(items, pot_res.original_levels))
    mod_pot_eff = sum(min(it.target, lv) for it, lv in zip(items, pot_res.modified_levels))

    raw_conc_sum = sum(note_res.concerto_levels_before)
    mod_conc_sum = sum(note_res.concerto_levels_after)

    raw_grad = pot_res.all_must6_maxed_before and note_res.all_lv1_before and note_res.total_groups > 0
    mod_grad = pot_res.all_must6_maxed_after and note_res.all_lv1_after and note_res.total_groups > 0

    # 计算分层总奖励 R_tiered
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

    # 协奏 T0 (全开 1 级) + T2 (2~5 级锦上添花)
    g_weights = (
        cfg.concerto_extra_weights
        if cfg.concerto_extra_weights is not None
        else (1.0,) * note_res.total_groups
    )
    reward += cfg.w_concerto_lv1 * note_res.lv1_count_after
    if note_res.all_lv1_after:
        reward += cfg.bonus_all_concerto_lv1
    for i, lv in enumerate(note_res.concerto_levels_after):
        if lv > 1:
            reward += cfg.w_concerto_extra_level * g_weights[i] * (lv - 1)

    if mod_grad:
        reward += cfg.bonus_graduated

    # 音符总数与偏好音符锦上添花
    capped_notes = [min(x, 99) for x in note_res.modified_notes]
    reward += cfg.w_note_total * sum(capped_notes)
    for ni in cfg.preferred_note_indices:
        reward += cfg.w_preferred_note * capped_notes[ni]

    # 可选 v2 训练期平滑引导（默认均为 0.0，不触发时对评估口径零改动）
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

    return TerminalEvaluation(
        budget=ModifierBudget(eff_pot_budget, eff_note_budget),
        raw_potential_effective=raw_pot_eff,
        raw_must6_maxed=pot_res.must6_maxed_before,
        raw_must6_total=pot_res.must6_total,
        raw_all_must6=pot_res.all_must6_maxed_before,
        raw_concerto_lv1_count=note_res.lv1_count_before,
        raw_concerto_total_groups=note_res.total_groups,
        raw_all_concerto_lv1=note_res.all_lv1_before,
        raw_concerto_level_sum=raw_conc_sum,
        raw_graduated=raw_grad,
        mod_potential_effective=mod_pot_eff,
        mod_must6_maxed=pot_res.must6_maxed_after,
        mod_must6_unlocked=pot_res.must6_unlocked,
        mod_all_must6=pot_res.all_must6_maxed_after,
        mod_concerto_lv1_count=note_res.lv1_count_after,
        mod_all_concerto_lv1=note_res.all_lv1_after,
        mod_concerto_level_sum=mod_conc_sum,
        mod_graduated=mod_grad,
        tiered_reward=float(reward),
        pot_modify=pot_res,
        note_modify=note_res,
        build_score_estimate=build_score,
    )
