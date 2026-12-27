"""CN 2.0.0 实机事件菜单对齐层（`SKIP_EVENT` 合法动作过滤与 `Cadenza-II` 特征分布保持）。

依据只读核验的实机源码（`<MaaStellaSora>/agent/custom/climb_tower_neural/event_policy.py`、
`events.py`、`event_mapping.py` 与 `data/event_rules.json`）以及上游仿真规则（`world_aux.py`、
`stella_sim.py`）：

1. **全量 28 个事件（`101..128`）实机菜单盘点**：
   - 23 个标准对话事件（`event_rules.json["menus"]`：`101..106, 109..113, 117..128`）：仅暴露 2~4 个可见选项按钮，**均不含** `model_option_id == 0`。
   - 2 个音符菜单事件（`event_rules.json["note_menus"]`：`107, 108`）：仅暴露 3/4 个可见选项按钮，**均不含** `model_option_id == 0`。
   - 3 个答题事件（`event_rules.json["quiz_rules"]`：`114, 115, 116`）：实机 `events.py:_select_quiz_answer()` 直接按官方题库点击正确答案（`11403/11503/11603`），**均不含** `SKIP_EVENT`。
   - 全部 28 个事件均包含至少 1 个 0 金币/0 音符消耗的免费选项，且实机界面中 `EVENTS_ALLOWING_SKIP == frozenset()`（0 个事件暴露跳过按钮）。

2. **关键特征对齐规则（`Cadenza-II pure_core` 分布零偏移）**：
   - 与实机 `event_policy.py:L80`（`eventOptions=tuple(sorted({0, *menu.option_indices.values()}))`）严格一致：
     **必须保留 `0` 在 `core.eventOptions` 中**，且 `pure_actions` 保持 `stella_sim.legal_actions(core)` 不变，
     确保 `pure_rows`（特别是事件 `107` 唯一根行及 `109/110/115/116/121/122/123` 的 `menu_prior`）
     与实机 `maa_dropin`、`features_joint.py` 及 `Cadenza-II` 预训练分布 100% 一致；
   - **仅过滤联合合法动作菜单 `actions`**：在 `phase == "EVENT"` 且 `eventId not in EVENTS_ALLOWING_SKIP` 时，
     只要存在至少 1 个可执行/付得起的非跳过 `EVENT_OPTION`，即移除 `SKIP_EVENT`；
     若极端合成状态没有任何可执行的非跳过动作，则保留 `SKIP_EVENT` 作为防死锁兜底。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True, slots=True)
class LiveEventSpec:
    """CN 2.0.0 实机单个事件（101..128）的权威菜单元数据。"""

    event_id: int
    source: str  # "menu" | "note_menu" | "quiz"
    visible_count: int
    option_ids: tuple[int, ...]
    allows_skip: bool
    has_free_option: bool
    pure_dominance_drops_skip: bool


# 全量 28 个事件（101..128）逐项映射，直接核对自 MaaStellaSora data/event_rules.json + stella_sim.EVENT_DATA
LIVE_EVENT_SPECS: dict[int, LiveEventSpec] = {
    101: LiveEventSpec(101, "menu", 3, (10101, 10102, 10103), False, True, True),
    102: LiveEventSpec(102, "menu", 4, (10201, 10202, 10203, 10204), False, True, True),
    103: LiveEventSpec(103, "menu", 2, (10301, 10302), False, True, True),
    104: LiveEventSpec(104, "menu", 3, (10401, 10402, 10403), False, True, True),
    105: LiveEventSpec(105, "menu", 3, (10501, 10502, 10503), False, True, True),
    106: LiveEventSpec(106, "menu", 3, (10601, 10602, 10603), False, True, True),
    107: LiveEventSpec(107, "note_menu", 3, (10701, 10702, 10703, 10704, 10705, 10706, 10707, 10708), False, True, False),
    108: LiveEventSpec(108, "note_menu", 4, (10801, 10802, 10803, 10804, 10805, 10806, 10807, 10808, 10809), False, True, True),
    109: LiveEventSpec(109, "menu", 2, (10901, 10902), False, True, False),
    110: LiveEventSpec(110, "menu", 2, (11001, 11002), False, True, False),
    111: LiveEventSpec(111, "menu", 2, (11101, 11102), False, True, True),
    112: LiveEventSpec(112, "menu", 2, (11201, 11202), False, True, True),
    113: LiveEventSpec(113, "menu", 3, (11301, 11302, 11303), False, True, True),
    114: LiveEventSpec(114, "quiz", 3, (11403,), False, True, True),
    115: LiveEventSpec(115, "quiz", 3, (11503,), False, True, False),
    116: LiveEventSpec(116, "quiz", 3, (11603,), False, True, False),
    117: LiveEventSpec(117, "menu", 2, (11701, 11702), False, True, True),
    118: LiveEventSpec(118, "menu", 2, (11801, 11802), False, True, True),
    119: LiveEventSpec(119, "menu", 2, (11901, 11902), False, True, True),
    120: LiveEventSpec(120, "menu", 2, (12001, 12002), False, True, True),
    121: LiveEventSpec(121, "menu", 2, (12101, 12102), False, True, False),
    122: LiveEventSpec(122, "menu", 2, (12201, 12202), False, True, False),
    123: LiveEventSpec(123, "menu", 2, (12301, 12302), False, True, False),
    124: LiveEventSpec(124, "menu", 2, (12401, 12402), False, True, True),
    125: LiveEventSpec(125, "menu", 3, (12501, 12502, 12503), False, True, True),
    126: LiveEventSpec(126, "menu", 2, (12601, 12602), False, True, True),
    127: LiveEventSpec(127, "menu", 2, (12701, 12702), False, True, True),
    128: LiveEventSpec(128, "menu", 2, (12801, 12802), False, True, True),
}

ALL_EVENT_IDS: frozenset[int] = frozenset(LIVE_EVENT_SPECS)
QUIZ_EVENT_IDS: frozenset[int] = frozenset(eid for eid, spec in LIVE_EVENT_SPECS.items() if spec.source == "quiz")
NOTE_MENU_EVENT_IDS: frozenset[int] = frozenset(
    eid for eid, spec in LIVE_EVENT_SPECS.items() if spec.source == "note_menu"
)
STANDARD_MENU_EVENT_IDS: frozenset[int] = frozenset(
    eid for eid, spec in LIVE_EVENT_SPECS.items() if spec.source == "menu"
)

# 权威集合：在 CN 2.0.0 实机 MaaStellaSora 菜单中实际暴露可见跳过按钮（model_option_id == 0）的事件 ID。
# 经 event_rules.json + event_policy.py + events.py 全量 28 事件逐项核对，无任何事件暴露 option 0。
EVENTS_ALLOWING_SKIP: frozenset[int] = frozenset(
    eid for eid, spec in LIVE_EVENT_SPECS.items() if spec.allows_skip
)
EVENTS_MANDATORY_CHOICE: frozenset[int] = ALL_EVENT_IDS - EVENTS_ALLOWING_SKIP

# 与 C++17 `stella_sim_native.hpp` 中的 `EVENTS_ALLOWING_SKIP_MASK` 逐位一致（bit i 对应 eventId = 101 + i）
EVENTS_ALLOWING_SKIP_BITMASK: int = sum(
    1 << (eid - 101) for eid in EVENTS_ALLOWING_SKIP if 101 <= eid <= 128
)


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def event_allows_skip(event_id: int) -> bool:
    """查询指定事件 ID 在实机客户端中是否暴露可见的 `SKIP_EVENT`（option 0）按钮。"""
    return int(event_id) in EVENTS_ALLOWING_SKIP


def filter_live_event_actions(
    state_core: Any,
    actions: Sequence[Any],
    *,
    strict_live_events: bool = True,
) -> tuple[Any, ...]:
    """按 CN 2.0.0 实机事件菜单规则过滤合法动作列表（绝不修改 `state_core.eventOptions`）。

    规则：
    1. 非 `EVENT` 阶段、`strict_live_events=False` 或空列表原样返回 `tuple(actions)`；
    2. 若 `eventId in EVENTS_ALLOWING_SKIP`，保留 `SKIP_EVENT`；
    3. 否则若菜单中存在至少 1 个非 `SKIP_EVENT` 动作（如可支付的 `EVENT_OPTION`），移除 `SKIP_EVENT`；
    4. 防死锁安全兜底：若没有任何可执行的非跳过动作，保留 `SKIP_EVENT`（避免对局卡死）。
    """
    acts = tuple(actions)
    if not strict_live_events or not acts:
        return acts

    phase = _field(state_core, "phase", None)
    if phase != "EVENT":
        return acts

    event_id = int(_field(state_core, "eventId", 0) or 0)
    if event_id in EVENTS_ALLOWING_SKIP:
        return acts

    non_skip = tuple(a for a in acts if _field(a, "kind", None) != "SKIP_EVENT")
    if non_skip:
        return non_skip
    return acts


def align_joint_to_pure_indices(
    joint_actions: Sequence[Any],
    pure_actions: Sequence[Any],
) -> tuple[int, ...]:
    """按 `(kind, index, price, type)` 语义签名将过滤后的联合动作对齐至 `pure_actions` 下标（无对应为 -1）。

    注意：`pure_actions` 必须保留上游 `stella_sim.legal_actions(core)` 的完整输出（含事件 `107` 的根占位行
    与 `109/110/115/116/121/122/123` 的 `Cadenza-II` 原始菜单），以保证 `pure_rows` 与实机 `maa_dropin`
    和 `features_joint.encode_joint_menu` 100% 逐字节一致。
    """
    pure_idx_by_sig = {
        (
            str(_field(a, "kind", "")),
            int(_field(a, "index", 0)),
            int(_field(a, "price", 0)),
            int(_field(a, "type", 0)),
        ): i
        for i, a in enumerate(pure_actions)
    }
    return tuple(
        pure_idx_by_sig.get(
            (
                str(_field(a, "kind", "")),
                int(_field(a, "index", 0)),
                int(_field(a, "price", 0)),
                int(_field(a, "type", 0)),
            ),
            -1,
        )
        for a in joint_actions
    )
