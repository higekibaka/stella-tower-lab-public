"""官方 2.0.0 纪录修改道具（臻藏之酿 / 万籁之音）精确终局最优求解器。

严格遵循国服官网 2026-10-20 更新公告 (news/4912) 与 NoteStateSpace.md §8.2：
1. 臻藏之酿（潜能调整，pot_budget <= 5）：
   - 全队 3 名角色互通，仅可调整已获取普通潜能（actual >= 1），未获取（0 级）与核心潜能不可调；
   - 任意已获取项调整后等级必须在 [1, 6] 内（最低只能降到 1 级）；
   - 下调总点数 == 上调总点数 <= pot_budget。
2. 万籁之音（音符调整，note_budget <= 15）：
   - 13 种音符（90011~90023）均可调整，包含原本为 0 枚的未获取音符；
   - 任意发生变动的音符调整后必须在 [0, 99] 内（未动维度保持原值，允许奖励溢出 >99 留在原位或先向下挪出）；
   - 下调总枚数 == 上调总枚数 <= note_budget。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

MAX_POTENTIAL_LEVEL = 6
MIN_ACQUIRED_POTENTIAL_LEVEL = 1
MAX_MODIFIED_NOTE_COUNT = 99
DEFAULT_POTENTIAL_BUDGET = 5
DEFAULT_NOTE_BUDGET = 15

NOTE_IDS = tuple(range(90011, 90024))
NOTE_INDEX = {note_id: idx for idx, note_id in enumerate(NOTE_IDS)}
MELODY_TO_NOTE_ID: dict[str, int] = {
    "melody_of_pummel": 90011,
    "melody_of_luck": 90012,
    "melody_of_burst": 90013,
    "melody_of_stamina": 90014,
    "melody_of_focus": 90015,
    "melody_of_skill": 90016,
    "melody_of_ultimate": 90017,
    "melody_of_aqua": 90018,
    "melody_of_ignis": 90019,
    "melody_of_ventus": 90020,
    "melody_of_terra": 90021,
    "melody_of_lux": 90022,
    "melody_of_umbra": 90023,
}


_NOTE_CONTEXT_META_KEYS: frozenset[str] = frozenset({
    "counts",
    "inventory",
    "main_discs",
    "valid_disc_ids",
    "main_discs_complete",
    "concerto_status",
    "tower",
    "lead_element",
    "auxiliary_discs",
    "complete",
    "revision",
    "note_history",
    "source",
    "status",
    "visible_items",
})


def _coerce_nonneg_note_int(v: Any) -> int:
    if isinstance(v, bool):
        raise TypeError("Note count must be an integer, not bool")
    if isinstance(v, int):
        iv = v
    elif hasattr(v, "__index__"):
        iv = int(v.__index__())
    else:
        raise TypeError(f"Note count must be an integer, got {type(v).__name__}")
    if iv < 0:
        raise ValueError(f"Note count must be >= 0, got {iv}")
    return iv


def parse_maa_note_counts(
    note_inventory: Mapping[Any, Any] | Sequence[int] | None,
) -> tuple[int, ...]:
    """将 Maa NoteRuntime 音符背包（dict/counts/inventory/13 维序列）统一为 13 维非负整数元组。

    对非法类型、长度不等于 13 的序列、未知音符键、布尔值或负数显式抛出 TypeError / ValueError，
    拒绝静默归零掩盖实机识别/协议格式异常。
    """
    if note_inventory is None:
        return (0,) * 13

    target: Any = note_inventory
    is_outer_context = False
    if isinstance(note_inventory, Mapping):
        if "counts" in note_inventory:
            target = note_inventory["counts"]
            if target is None:
                return (0,) * 13
        elif "inventory" in note_inventory:
            target = note_inventory["inventory"]
            if target is None:
                return (0,) * 13
        else:
            is_outer_context = True

    if isinstance(target, Mapping):
        arr = [0] * 13
        for k, v in target.items():
            if is_outer_context and isinstance(k, str) and k in _NOTE_CONTEXT_META_KEYS:
                continue
            if v is None:
                continue
            if isinstance(k, bool):
                raise TypeError("Note key cannot be bool")
            if isinstance(k, int) and k in NOTE_INDEX:
                arr[NOTE_INDEX[k]] = _coerce_nonneg_note_int(v)
            elif hasattr(k, "__index__") and not isinstance(k, (str, bytes)):
                ki = int(k.__index__())
                if ki not in NOTE_INDEX:
                    raise ValueError(f"Unknown note ID key in note inventory: {k!r}")
                arr[NOTE_INDEX[ki]] = _coerce_nonneg_note_int(v)
            elif isinstance(k, str):
                ks = k.strip()
                if ks in MELODY_TO_NOTE_ID:
                    arr[NOTE_INDEX[MELODY_TO_NOTE_ID[ks]]] = _coerce_nonneg_note_int(v)
                elif ks.isdigit() and int(ks) in NOTE_INDEX:
                    arr[NOTE_INDEX[int(ks)]] = _coerce_nonneg_note_int(v)
                else:
                    raise ValueError(f"Unknown note key in note inventory: {k!r}")
            else:
                raise TypeError(f"Unsupported note key type in note inventory: {type(k).__name__}")
        return tuple(arr)

    if (
        not isinstance(target, (str, bytes, set, frozenset))
        and hasattr(target, "__len__")
        and hasattr(target, "__iter__")
    ):
        seq = list(target)
        if len(seq) != 13:
            raise ValueError(f"Expected 13 note counts, got sequence of length {len(seq)}")
        return tuple(_coerce_nonneg_note_int(v) for v in seq)

    raise TypeError(f"Unsupported note_inventory type: {type(target).__name__}")


@dataclass(frozen=True)
class PotentialItem:
    """单项普通潜能（已获取或未获取）。"""

    slot_id: int
    role: int        # 1=主控, 2=援护1, 3=援护2
    quality: int     # 1=稀有, 2=普通
    target: int      # 0..6
    actual: int      # 0..6 (0 表示未获取，不可调整)
    priority_weight: float = 0.0  # 达标段(l <= target)每级权重；未指定时自动按 target 推断
    must_max6: bool = False       # 是否属于 T0 必满 6 级核心潜能


@dataclass(frozen=True)
class PotentialModifyResult:
    original_levels: tuple[int, ...]
    modified_levels: tuple[int, ...]
    deltas: tuple[int, ...]
    points_moved: int
    budget: int
    must6_total: int
    must6_unlocked: int
    must6_maxed_before: int
    must6_maxed_after: int
    all_must6_maxed_before: bool
    all_must6_maxed_after: bool


@dataclass(frozen=True)
class NoteModifyResult:
    original_notes: tuple[int, ...]
    modified_notes: tuple[int, ...]
    deltas: tuple[int, ...]
    notes_moved: int
    budget: int
    concerto_levels_before: tuple[int, ...]
    concerto_levels_after: tuple[int, ...]
    lv1_count_before: int
    lv1_count_after: int
    total_groups: int
    all_lv1_before: bool
    all_lv1_after: bool
    extra_levels_after: int

    @property
    def concerto_status(self) -> str:
        """主秘纹协奏配置完整性（missing/0组时返回 'unknown'，防止 0==0 误判毕业）。"""
        return "known" if self.total_groups > 0 else "unknown"


def _step_marginal_value(
    item: PotentialItem,
    level_after_inc: int,
    *,
    w_must6: float,
    w_secondary: float,
    w_extra: float,
) -> float:
    """计算将某项潜能从 (level_after_inc - 1) 升至 level_after_inc 的单级价值。"""
    if item.must_max6 and level_after_inc <= MAX_POTENTIAL_LEVEL:
        base = item.priority_weight if item.priority_weight > 0 else w_must6
        return base
    if item.target > 0 and level_after_inc <= item.target:
        base = item.priority_weight if item.priority_weight > 0 else w_secondary
        return base
    return w_extra


def optimize_potentials_with_brew(
    items: Sequence[PotentialItem],
    budget: int = DEFAULT_POTENTIAL_BUDGET,
    *,
    w_must6: float = 10.0,
    w_secondary: float = 1.5,
    w_extra: float = 0.05,
    all_must6_bonus: float = 40.0,
) -> PotentialModifyResult:
    """精确求解臻藏之酿（最多 budget 点跨角色潜能置换）最优分配。

    算法说明：
    - 由于单级价值对每项潜能随等级分段单调非增，加上“全部已解锁 must6 填满 6 级”
      的全局阶跃奖励，最多只需比较两种严格最优策略：
      1) 若全部 must6 均已解锁（无 0 级断档）且总缺口 <= budget 且可拆供给充足，
         强制优先填满全部 must6（吃满 all_must6_bonus），再用剩余预算贪心最大化其余收益；
      2) 纯按边际单级增益 > 边际单级损失逐步置换最多 budget 步。
    - 取候选可行方案（含原始不调基准、纯边际贪心与全锁必满 6 方案）中真实总分最高者，在分段边际非增与全局必满阶跃目标下微秒级求解。
    """
    n = len(items)
    orig = tuple(int(it.actual) for it in items)
    budget = max(0, int(budget))

    must6_indices = [i for i, it in enumerate(items) if it.must_max6]
    must6_total = len(must6_indices)
    must6_unlocked = sum(1 for i in must6_indices if orig[i] >= 1)
    must6_maxed_before = sum(1 for i in must6_indices if orig[i] >= MAX_POTENTIAL_LEVEL)
    all_must6_before = must6_maxed_before == must6_total

    def score_levels(lvls: Sequence[int]) -> float:
        total = 0.0
        maxed_m6 = 0
        for it, lv in zip(items, lvls):
            for k in range(1, lv + 1):
                total += _step_marginal_value(
                    it, k, w_must6=w_must6, w_secondary=w_secondary, w_extra=w_extra
                )
            if it.must_max6 and lv >= MAX_POTENTIAL_LEVEL:
                maxed_m6 += 1
        if must6_total > 0 and maxed_m6 == must6_total:
            total += all_must6_bonus
        return total

    def greedy_transfer(start_lvls: list[int], remaining_budget: int, locked_receivers: set[int]) -> list[int]:
        lvls = list(start_lvls)
        moved = 0
        while moved < remaining_budget:
            best_gain = 1e-12
            best_pair: tuple[int, int] | None = None
            # 枚举所有可降 1 级 (l >= 2 且非 locked_receivers) 与可升 1 级 (1 <= l < 6) 的配对
            for r_idx in range(n):
                if lvls[r_idx] < MIN_ACQUIRED_POTENTIAL_LEVEL or lvls[r_idx] >= MAX_POTENTIAL_LEVEL:
                    continue
                gain_r = _step_marginal_value(
                    items[r_idx], lvls[r_idx] + 1,
                    w_must6=w_must6, w_secondary=w_secondary, w_extra=w_extra,
                )
                for d_idx in range(n):
                    if d_idx == r_idx or d_idx in locked_receivers:
                        continue
                    if lvls[d_idx] <= MIN_ACQUIRED_POTENTIAL_LEVEL:
                        continue
                    loss_d = _step_marginal_value(
                        items[d_idx], lvls[d_idx],
                        w_must6=w_must6, w_secondary=w_secondary, w_extra=w_extra,
                    )
                    net = gain_r - loss_d
                    if net > best_gain:
                        best_gain = net
                        best_pair = (d_idx, r_idx)
            if best_pair is None:
                break
            d_idx, r_idx = best_pair
            lvls[d_idx] -= 1
            lvls[r_idx] += 1
            moved += 1
        return lvls

    if budget == 0 or n == 0:
        final_lvls = list(orig)
    else:
        # 始终将“不调整任何潜能”的原始方案纳入基准比较
        best_lvls = list(orig)
        best_score = score_levels(best_lvls)

        # 候选方案 1：纯边际最优贪心
        cand1 = greedy_transfer(list(orig), budget, locked_receivers=set())
        s1 = score_levels(cand1)
        if s1 > best_score:
            best_lvls = cand1
            best_score = s1

        # 候选方案 2：若全部 must6 均已解锁（没有 0 级断档）且总缺口 <= budget，优先锁死并填满全部 must6
        if must6_total > 0 and must6_unlocked == must6_total:
            deficits = [(i, MAX_POTENTIAL_LEVEL - orig[i]) for i in must6_indices if orig[i] < MAX_POTENTIAL_LEVEL]
            total_deficit = sum(d for _, d in deficits)
            must6_set = set(must6_indices)
            if 0 <= total_deficit <= budget:
                # 从非 must6 项中按降级代价最小抽取 total_deficit 点
                donor_steps: list[tuple[float, int]] = []
                for d_idx in range(n):
                    if d_idx in must6_set or orig[d_idx] <= MIN_ACQUIRED_POTENTIAL_LEVEL:
                        continue
                    for lv in range(orig[d_idx], MIN_ACQUIRED_POTENTIAL_LEVEL, -1):
                        loss = _step_marginal_value(
                            items[d_idx], lv,
                            w_must6=w_must6, w_secondary=w_secondary, w_extra=w_extra,
                        )
                        donor_steps.append((loss, d_idx))
                if len(donor_steps) >= total_deficit:
                    donor_steps.sort(key=lambda x: x[0])
                    cand2 = list(orig)
                    for _, d_idx in donor_steps[:total_deficit]:
                        cand2[d_idx] -= 1
                    for r_idx, d_need in deficits:
                        cand2[r_idx] += d_need
                    cand2 = greedy_transfer(cand2, budget - total_deficit, locked_receivers=must6_set)
                    s2 = score_levels(cand2)
                    if s2 > best_score:
                        best_lvls = cand2
                        best_score = s2
        final_lvls = best_lvls

    deltas = tuple(f - o for f, o in zip(final_lvls, orig))
    pos_moved = sum(d for d in deltas if d > 0)
    neg_moved = sum(-d for d in deltas if d < 0)
    assert pos_moved == neg_moved <= budget, f"Potential budget invariant violated: +{pos_moved}/-{neg_moved} vs {budget}"
    for o, f in zip(orig, final_lvls):
        if o == 0:
            assert f == 0, "Unacquired potential cannot be modified"
        else:
            assert MIN_ACQUIRED_POTENTIAL_LEVEL <= f <= MAX_POTENTIAL_LEVEL

    must6_maxed_after = sum(1 for i in must6_indices if final_lvls[i] >= MAX_POTENTIAL_LEVEL)
    return PotentialModifyResult(
        original_levels=orig,
        modified_levels=tuple(final_lvls),
        deltas=deltas,
        points_moved=pos_moved,
        budget=budget,
        must6_total=must6_total,
        must6_unlocked=must6_unlocked,
        must6_maxed_before=must6_maxed_before,
        must6_maxed_after=must6_maxed_after,
        all_must6_maxed_before=all_must6_before,
        all_must6_maxed_after=(must6_maxed_after == must6_total),
    )


def extract_concerto_tables(
    rules: Any, main_disc_ids: Sequence[int]
) -> tuple[tuple[tuple[tuple[int, int], ...], ...], ...]:
    """将 3 张主秘纹绑定的各协奏组需求转为紧凑整数表。

    主秘纹不足 3 张或含未知秘纹 ID 时返回空元组 ()，由上层将协奏状态标为 unknown，
    严防缺张识别下按部分组或 0==0 误判协奏满 1 级毕业。

    返回结构: groups[g][lv_idx] = tuple of (note_idx_0_to_12, required_count)
    其中 lv_idx=0 对应等级 1，lv_idx=4 对应等级 5。
    """
    if main_disc_ids is None or len(main_disc_ids) < 3:
        return ()
    discs_map = getattr(rules, "discs", None)
    if not isinstance(discs_map, Mapping):
        return ()
    norm_ids: list[int] = []
    for disc_id in main_disc_ids[:3]:
        if isinstance(disc_id, bool):
            return ()
        try:
            did = int(disc_id)
        except (TypeError, ValueError):
            return ()
        if did not in discs_map:
            return ()
        norm_ids.append(did)
    if len(norm_ids) < 3:
        return ()

    groups = []
    for did in norm_ids:
        for group_id in discs_map[did]["secondary_group_ids"]:
            rows = sorted(rules.secondary_by_group[int(group_id)], key=lambda r: int(r["level"]))
            lvl_reqs = []
            for row in rows:
                if int(row["level"]) <= 0:
                    continue
                req = tuple(
                    (NOTE_INDEX[int(nid)], int(cnt))
                    for nid, cnt in row["need"].items()
                    if int(cnt) > 0
                )
                lvl_reqs.append(req)
            groups.append(tuple(lvl_reqs))
    return tuple(groups)


def _eval_concerto_levels(
    notes: Sequence[int],
    groups: Sequence[Sequence[Sequence[tuple[int, int]]]],
) -> tuple[int, ...]:
    out = []
    for lvl_reqs in groups:
        lv = 0
        for idx, req in enumerate(lvl_reqs, start=1):
            if all(notes[ni] >= cnt for ni, cnt in req):
                lv = idx
            else:
                break
        out.append(lv)
    return tuple(out)


def _min_transfer_for_floors(
    orig: Sequence[int],
    floors: Sequence[int],
    budget: int,
) -> tuple[int, tuple[int, ...]] | None:
    """给定每个音符维度的下界 floors[j]，判断能否在 budget 枚调换内达成并给出合法修改后向量。

    约束：
    - 变动维度 j (delta != 0) 必须满足 0 <= orig[j] + delta <= 99；
    - 未变动维度保持原值（支持原始库存 > 99 时不动它，或向下拆出后 <= 99）。
    返回 (need_moved, modified_notes) 或不可行返回 None。
    """
    need_per_dim = [0] * 13
    total_need = 0
    for j in range(13):
        if floors[j] > orig[j]:
            if floors[j] > MAX_MODIFIED_NOTE_COUNT:
                return None
            diff = floors[j] - orig[j]
            need_per_dim[j] = diff
            total_need += diff
    if total_need > budget:
        return None
    if total_need == 0:
        return 0, tuple(orig)

    # 计算每个未加维度的安全可拆供给：
    # 若 orig[j] <= 99，可拆最多 orig[j] - floors[j]；
    # 若 orig[j] > 99，根据 §8.2 变动维度修改后须 <= 99，因此若要拆它必须满足 floors[j] <= 99，
    # 且至少拆 min_take = orig[j] - 99，最多拆 max_take = orig[j] - floors[j]。
    surplus_normal: list[tuple[int, int]] = []  # (surplus, dim)
    for j in range(13):
        if need_per_dim[j] == 0 and orig[j] <= MAX_MODIFIED_NOTE_COUNT:
            avail = orig[j] - floors[j]
            if avail > 0:
                surplus_normal.append((avail, j))
    total_normal_avail = sum(a for a, _ in surplus_normal)

    # 优先零溢出触碰：若普通 <=99 维度供给已足够，则 total_need 必为理论最小移动量
    if total_normal_avail >= total_need:
        mod = list(orig)
        for j in range(13):
            mod[j] += need_per_dim[j]
        rem = total_need
        # 尽量从非需求（floors[j]==0）且盈余最多的维度拆
        surplus_normal.sort(key=lambda x: (floors[x[1]] > 0, -x[0]))
        for avail, j in surplus_normal:
            take = min(avail, rem)
            mod[j] -= take
            rem -= take
            if rem == 0:
                break
        return total_need, tuple(mod)

    # 普通维度盈余不足，必须从溢出维度 (orig[j] > 99 且 floors[j] <= 99) 中挑选子集 S 参与拆出
    overflow_dims: list[tuple[int, int, int]] = []  # (min_take, max_take, dim)
    for j in range(13):
        if need_per_dim[j] == 0 and orig[j] > MAX_MODIFIED_NOTE_COUNT and floors[j] <= MAX_MODIFIED_NOTE_COUNT:
            min_take = orig[j] - MAX_MODIFIED_NOTE_COUNT
            max_take = orig[j] - floors[j]
            if max_take >= min_take and min_take <= budget:
                overflow_dims.append((min_take, max_take, j))
    if not overflow_dims:
        return None

    # 当 M_S > total_need 时，可将多余拆出量 (M_S - total_need) 合法补给任意 orig[k] <= 99 且未满 99 的维度
    excess_receivers: list[tuple[int, int]] = []  # (headroom, dim)
    total_excess_cap = 0
    for k in range(13):
        if orig[k] <= MAX_MODIFIED_NOTE_COUNT:
            base_k = max(orig[k], floors[k])
            headroom = MAX_MODIFIED_NOTE_COUNT - base_k
            if headroom > 0:
                excess_receivers.append((headroom, k))
                total_excess_cap += headroom

    # 精确枚举溢出维度子集 S（按 min_take 升序便于剪枝；最多 13 维且 M_S <= budget）
    overflow_dims.sort(key=lambda x: (x[0], -x[1]))
    n_ov = len(overflow_dims)
    best_t = budget + 1
    best_subset: list[tuple[int, int, int]] | None = None
    cur_subset: list[tuple[int, int, int]] = []

    def search_subset(idx: int, min_sum: int, max_sum: int) -> None:
        nonlocal best_t, best_subset
        if min_sum > budget or min_sum >= best_t:
            return
        if cur_subset:
            t_cand = max(total_need, min_sum)
            if t_cand <= budget and t_cand <= max_sum + total_normal_avail:
                excess = t_cand - total_need
                if excess <= total_excess_cap:
                    if t_cand < best_t or (
                        t_cand == best_t and (best_subset is None or len(cur_subset) < len(best_subset))
                    ):
                        best_t = t_cand
                        best_subset = list(cur_subset)
        if idx == n_ov:
            return
        for nxt in range(idx, n_ov):
            mt, xt, dim = overflow_dims[nxt]
            if min_sum + mt > budget or min_sum + mt >= best_t:
                break
            cur_subset.append((mt, xt, dim))
            search_subset(nxt + 1, min_sum + mt, max_sum + xt)
            cur_subset.pop()

    search_subset(0, 0, 0)
    if best_subset is None:
        return None

    # 构造严格满足全部官规约束的 modified_notes
    mod = list(orig)
    for j in range(13):
        mod[j] += need_per_dim[j]

    min_sum = 0
    for mt, _xt, j in best_subset:
        mod[j] -= mt
        min_sum += mt

    if min_sum <= total_need:
        # 还需再拆出 rem = total_need - min_sum：优先从已触碰的溢出维度继续拆（不额外增污染维），不足再拆普通盈余
        rem = total_need - min_sum
        for mt, xt, j in sorted(best_subset, key=lambda x: -(x[1] - x[0])):
            if rem == 0:
                break
            extra = xt - mt
            if extra > 0:
                take = min(extra, rem)
                mod[j] -= take
                rem -= take
        if rem > 0:
            surplus_normal.sort(key=lambda x: (floors[x[1]] > 0, -x[0]))
            for avail, j in surplus_normal:
                if rem == 0:
                    break
                take = min(avail, rem)
                mod[j] -= take
                rem -= take
        assert rem == 0
    else:
        # min_sum > total_need：不拆普通维度，将多余拆出量 (min_sum - total_need) 合法补给 <99 维度使收支平衡
        excess = min_sum - total_need
        # 优先补给本就有需求的维度（或任意 <99 维度），严格不超 99
        excess_receivers.sort(key=lambda x: (floors[x[1]] == 0, -x[0]))
        for headroom, k in excess_receivers:
            if excess == 0:
                break
            give = min(headroom, excess)
            mod[k] += give
            excess -= give
        assert excess == 0

    return best_t, tuple(mod)


def optimize_notes_with_melody(
    notes: Sequence[int],
    concerto_groups: Sequence[Sequence[Sequence[tuple[int, int]]]],
    budget: int = DEFAULT_NOTE_BUDGET,
    *,
    group_extra_weights: Sequence[float] | None = None,
    w_lv1: float = 100.0,
    w_extra_lv: float = 10.0,
) -> NoteModifyResult:
    """精确求解万籁之音（最多 budget 枚 13 维音符置换）最优分配。

    两阶段全局精确搜索：
    1. 精确搜索全部 2^G (G<=6 => 64) 个 1 级协奏激活子集，严格保证最大化 1 级激活条数；
    2. 在所有可行高优先级方案基础上，用分支定界（DFS + 缓存）探索各级升级组合（每级跨度
       通常为 10~15 枚，budget <= 15 时全空间分支极小），找到精确最优目标向量。
    """
    orig = tuple(int(x) for x in notes)
    if len(orig) != 13:
        raise ValueError(f"Expected 13 note counts, got {len(orig)}")
    budget = max(0, int(budget))
    g_count = len(concerto_groups)
    g_weights = (
        tuple(float(w) for w in group_extra_weights)
        if group_extra_weights is not None
        else (1.0,) * g_count
    )

    lv_before = _eval_concerto_levels(orig, concerto_groups)
    lv1_before = sum(1 for lv in lv_before if lv >= 1)

    if budget == 0 or g_count == 0:
        return NoteModifyResult(
            original_notes=orig,
            modified_notes=orig,
            deltas=(0,) * 13,
            notes_moved=0,
            budget=budget,
            concerto_levels_before=lv_before,
            concerto_levels_after=lv_before,
            lv1_count_before=lv1_before,
            lv1_count_after=lv1_before,
            total_groups=g_count,
            all_lv1_before=(g_count > 0 and lv1_before == g_count),
            all_lv1_after=(g_count > 0 and lv1_before == g_count),
            extra_levels_after=sum(max(lv - 1, 0) for lv in lv_before),
        )

    # 先算出每个协奏组在当前库存+budget 下理论上可能达到的最高等级，极大剪枝
    max_reachable = []
    for g_idx, lvl_reqs in enumerate(concerto_groups):
        reach = 0
        for lv_idx, req in enumerate(lvl_reqs, start=1):
            need = sum(max(0, cnt - orig[ni]) for ni, cnt in req)
            if need <= budget and all(cnt <= MAX_MODIFIED_NOTE_COUNT or orig[ni] >= cnt for ni, cnt in req):
                reach = lv_idx
            else:
                break
        max_reachable.append(reach)

    best_moved = 0
    best_notes = orig

    # 分支定界：按组枚举目标等级 target_lv[g] in [0 .. max_reachable[g]]
    # 预先维护当前 13 维下界 floors[0..12] 与已需增量 need_sum，超过 budget 立刻剪枝！
    cur_floors = [0] * 13

    def key_of(lvs: tuple[int, ...]) -> tuple[int, float]:
        lv1_cnt = sum(1 for lv in lvs if lv >= 1)
        extra_val = sum(max(lv - 1, 0) * g_weights[i] for i, lv in enumerate(lvs))
        return lv1_cnt, float(extra_val)

    def is_strict_better(cand_lv1: int, cand_extra: float, cand_moved: int) -> bool:
        if cand_lv1 != best_lv1:
            return cand_lv1 > best_lv1
        if abs(cand_extra - best_extra) > 1e-9:
            return cand_extra > best_extra
        return cand_moved < best_moved

    # 预先评估不移动基线：严格采用 (lv1_count, weighted_extra, -moved) 字典序
    best_lv1, best_extra = key_of(lv_before)

    # 按组剩余最大 (lv1, weighted_extra) 上界剪枝
    suffix_max_lv1 = [0] * (g_count + 1)
    suffix_max_extra = [0.0] * (g_count + 1)
    for i in range(g_count - 1, -1, -1):
        r = max_reachable[i]
        suffix_max_lv1[i] = suffix_max_lv1[i + 1] + (1 if r >= 1 else 0)
        suffix_max_extra[i] = suffix_max_extra[i + 1] + max(r - 1, 0) * g_weights[i]

    def dfs(g_idx: int, cur_need: int, acc_lv1: int, acc_extra: float) -> None:
        nonlocal best_lv1, best_extra, best_moved, best_notes
        ub_lv1 = acc_lv1 + suffix_max_lv1[g_idx]
        ub_extra = acc_extra + suffix_max_extra[g_idx]
        if ub_lv1 < best_lv1:
            return
        if ub_lv1 == best_lv1 and ub_extra < best_extra - 1e-9:
            return
        if g_idx == g_count:
            res = _min_transfer_for_floors(orig, cur_floors, budget)
            if res is None:
                return
            moved, mod_notes = res
            actual_lvs = _eval_concerto_levels(mod_notes, concerto_groups)
            cand_lv1, cand_extra = key_of(actual_lvs)
            if is_strict_better(cand_lv1, cand_extra, moved):
                best_lv1 = cand_lv1
                best_extra = cand_extra
                best_moved = moved
                best_notes = mod_notes
            return

        lvl_reqs = concerto_groups[g_idx]
        # 从高等级往低等级试探，尽早拉高最优字典序强化剪枝
        for cand_lv in range(max_reachable[g_idx], -1, -1):
            if cand_lv == 0:
                dfs(g_idx + 1, cur_need, acc_lv1, acc_extra)
                continue
            req = lvl_reqs[cand_lv - 1]
            # 增量更新 cur_floors 与 cur_need
            changed: list[tuple[int, int]] = []
            delta_need = 0
            feasible = True
            for ni, cnt in req:
                old_f = cur_floors[ni]
                if cnt > old_f:
                    if cnt > orig[ni] and cnt > MAX_MODIFIED_NOTE_COUNT:
                        feasible = False
                        break
                    old_d = max(0, old_f - orig[ni])
                    new_d = max(0, cnt - orig[ni])
                    delta_need += new_d - old_d
                    changed.append((ni, old_f))
                    cur_floors[ni] = cnt
            if feasible and cur_need + delta_need <= budget:
                add_extra = max(cand_lv - 1, 0) * g_weights[g_idx]
                dfs(g_idx + 1, cur_need + delta_need, acc_lv1 + 1, acc_extra + add_extra)
            for ni, old_f in changed:
                cur_floors[ni] = old_f

    dfs(0, 0, 0, 0.0)

    deltas = tuple(m - o for m, o in zip(best_notes, orig))
    pos_moved = sum(d for d in deltas if d > 0)
    neg_moved = sum(-d for d in deltas if d < 0)
    assert pos_moved == neg_moved <= budget, f"Note budget invariant violated: +{pos_moved}/-{neg_moved} vs {budget}"
    for j, (o, m, d) in enumerate(zip(orig, best_notes, deltas)):
        if d != 0:
            assert 0 <= m <= MAX_MODIFIED_NOTE_COUNT, f"Modified note[{j}]={m} out of [0, 99]"

    lv_after = _eval_concerto_levels(best_notes, concerto_groups)
    lv1_after = sum(1 for lv in lv_after if lv >= 1)
    return NoteModifyResult(
        original_notes=orig,
        modified_notes=best_notes,
        deltas=deltas,
        notes_moved=pos_moved,
        budget=budget,
        concerto_levels_before=lv_before,
        concerto_levels_after=lv_after,
        lv1_count_before=lv1_before,
        lv1_count_after=lv1_after,
        total_groups=g_count,
        all_lv1_before=(g_count > 0 and lv1_before == g_count),
        all_lv1_after=(g_count > 0 and lv1_after == g_count),
        extra_levels_after=sum(max(lv - 1, 0) for lv in lv_after),
    )
