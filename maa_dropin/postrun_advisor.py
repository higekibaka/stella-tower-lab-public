"""终局「臻藏之酿 (0/5)」+「万籁之音 (0/15)」精确修补方案生成器（零 PyTorch 依赖）。

根据本局结算时的已学普通潜能、目标预设、13 维音符库存与 3 张主位秘纹 ID，
调用精确微秒级求解器生成可直接照抄操作的中文修补清单：
  1. 跨角色「臻藏之酿」（总调动 <= pot_budget，仅改已学 >=1 级普通潜能，最低降至 1 级，最高 6 级）
  2. 全域「万籁之音」（总调动 <= note_budget，13 种音符均可从 0 调起，边界 [0, 99]）
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import sys

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from stellalab import maa_data_file
from stellalab.modifiers import (
    MAX_POTENTIAL_LEVEL,
    MELODY_TO_NOTE_ID,
    NOTE_IDS,
    NOTE_INDEX,
    NoteModifyResult,
    PotentialItem,
    PotentialModifyResult,
    optimize_notes_with_melody,
    optimize_potentials_with_brew,
)

ROLE_NAMES_CN = {1: "主控", 2: "援护1", 3: "援护2"}
QUALITY_NAMES_CN = {1: "稀有", 2: "普通"}
NOTE_NAMES_CN = {
    90011: "强攻之音",
    90012: "幸运之音(暴击)",
    90013: "暴发之音(暴伤)",
    90014: "体力之音",
    90015: "专注之音(普攻)",
    90016: "技巧之音(技伤)",
    90017: "绝招之音(必杀)",
    90018: "水之音",
    90019: "火之音",
    90020: "风之音",
    90021: "地之音",
    90022: "光之音",
    90023: "暗之音",
}


@lru_cache(maxsize=4)
def load_maa_note_rules(rules_path: str | None = None) -> dict[str, Any]:
    """加载 MaaStellaSora 自带的 data/note_rules.json（含秘纹与协奏中文名）。"""
    path = Path(rules_path) if rules_path else maa_data_file("note_rules.json")
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    discs_by_id = {int(d["id"]): d for d in raw.get("discs", [])}
    return {
        "raw": raw,
        "discs": discs_by_id,
        "concerto_groups": raw.get("concerto_groups", {}),
        "concerto_names": raw.get("concerto_names", {}),
    }


def concerto_tables_from_maa_discs(
    disc_ids: Sequence[int],
    *,
    rules_path: str | None = None,
) -> tuple[tuple[tuple[tuple[int, int], ...], ...], list[str]]:
    """直接从 MaaStellaSora data/note_rules.json 为 3 张主位秘纹提取 6 条协奏需求表与中文名。"""
    db = load_maa_note_rules(rules_path)
    groups: list[tuple[tuple[tuple[int, int], ...], ...]] = []
    names: list[str] = []
    for did in disc_ids:
        disc = db["discs"].get(int(did))
        if disc is None:
            continue
        disc_zh = disc.get("name_zh", str(did))
        for gid in disc.get("secondary_group_ids", []):
            tiers = db["concerto_groups"].get(str(gid), [])
            cname = db["concerto_names"].get(str(gid), {}).get("name_zh", f"协奏{gid}")
            names.append(f"{disc_zh}·{cname}")
            # tiers 按 level 1..5 排序
            tiers_sorted = sorted(tiers, key=lambda t: int(t["level"]))
            level_reqs = []
            for t in tiers_sorted:
                if int(t.get("level", 0)) <= 0:
                    continue
                need = t.get("need", {})
                reqs = tuple(
                    (NOTE_INDEX[MELODY_TO_NOTE_ID[m]], int(cnt))
                    for m, cnt in need.items()
                    if m in MELODY_TO_NOTE_ID and int(cnt) > 0
                )
                level_reqs.append(reqs)
            groups.append(tuple(level_reqs))
    return tuple(groups), names


@dataclass(frozen=True)
class PostRunPlan:
    graduated_before: bool
    graduated_after: bool
    pot_budget: int
    note_budget: int
    brew: PotentialModifyResult
    melody: NoteModifyResult
    pot_donors: tuple[dict[str, Any], ...]
    pot_receivers: tuple[dict[str, Any], ...]
    note_donors: tuple[dict[str, Any], ...]
    note_receivers: tuple[dict[str, Any], ...]
    concerto_names: tuple[str, ...]
    unacquired_must6: tuple[dict[str, Any], ...]
    concerto_status: str = "known"


def build_postrun_plan(
    items: Sequence[PotentialItem],
    note_counts: Sequence[int],
    disc_ids: Sequence[int],
    *,
    pot_budget: int = 5,
    note_budget: int = 15,
    concerto_groups: tuple | None = None,
    concerto_names: Sequence[str] | None = None,
    slot_labels: Mapping[int, str] | None = None,
    rules_path: str | None = None,
) -> PostRunPlan:
    """计算终局最优「臻藏之酿 + 万籁之音」操作方案；主秘纹缺失 (<3 或无协奏表) 时退回纯潜能并标 `unknown`。"""
    brew = optimize_potentials_with_brew(items, budget=pot_budget)
    valid_disc_ids = tuple(int(d) for d in disc_ids if int(d) > 0)
    if concerto_groups is None:
        concerto_groups, auto_names = concerto_tables_from_maa_discs(valid_disc_ids, rules_path=rules_path)
        discs_complete = (len(valid_disc_ids) == 3 and len(concerto_groups) == 6)
        c_names = tuple(concerto_names) if concerto_names is not None else tuple(auto_names)
    else:
        discs_complete = len(concerto_groups) > 0
        c_names = (
            tuple(concerto_names)
            if concerto_names is not None
            else tuple(f"协奏#{i + 1}" for i in range(len(concerto_groups)))
        )

    if discs_complete:
        concerto_status = "known"
        melody = optimize_notes_with_melody(note_counts, concerto_groups, budget=note_budget)
    else:
        concerto_status = "unknown"
        melody = optimize_notes_with_melody(note_counts, (), budget=0)
        c_names = ()

    labels = slot_labels or {}
    pot_donors: list[dict[str, Any]] = []
    pot_receivers: list[dict[str, Any]] = []
    unacq_m6: list[dict[str, Any]] = []
    for it, new_lv in zip(items, brew.modified_levels):
        lbl = labels.get(it.slot_id, f"槽位{it.slot_id}")
        if it.must_max6 and it.actual == 0:
            unacq_m6.append({
                "role": ROLE_NAMES_CN.get(it.role, f"角色{it.role}"),
                "quality": QUALITY_NAMES_CN.get(it.quality, str(it.quality)),
                "target": it.target,
                "label": lbl,
            })
        delta = new_lv - it.actual
        if delta < 0:
            pot_donors.append({
                "role": ROLE_NAMES_CN.get(it.role, f"角色{it.role}"),
                "quality": QUALITY_NAMES_CN.get(it.quality, str(it.quality)),
                "label": lbl,
                "target": it.target,
                "from_lv": it.actual,
                "to_lv": new_lv,
                "delta": delta,
            })
        elif delta > 0:
            pot_receivers.append({
                "role": ROLE_NAMES_CN.get(it.role, f"角色{it.role}"),
                "quality": QUALITY_NAMES_CN.get(it.quality, str(it.quality)),
                "label": lbl,
                "target": it.target,
                "from_lv": it.actual,
                "to_lv": new_lv,
                "delta": delta,
            })

    note_donors: list[dict[str, Any]] = []
    note_receivers: list[dict[str, Any]] = []
    for idx, nid in enumerate(NOTE_IDS):
        before = int(note_counts[idx])
        after = int(melody.modified_notes[idx])
        delta = after - before
        if delta < 0:
            note_donors.append({
                "note_id": nid,
                "name": NOTE_NAMES_CN.get(nid, str(nid)),
                "from_cnt": before,
                "to_cnt": after,
                "delta": delta,
            })
        elif delta > 0:
            note_receivers.append({
                "note_id": nid,
                "name": NOTE_NAMES_CN.get(nid, str(nid)),
                "from_cnt": before,
                "to_cnt": after,
                "delta": delta,
            })

    grad_before = bool(concerto_status == "known" and brew.all_must6_maxed_before and melody.all_lv1_before)
    grad_after = bool(concerto_status == "known" and brew.all_must6_maxed_after and melody.all_lv1_after)
    return PostRunPlan(
        graduated_before=grad_before,
        graduated_after=grad_after,
        pot_budget=pot_budget,
        note_budget=note_budget,
        brew=brew,
        melody=melody,
        pot_donors=tuple(pot_donors),
        pot_receivers=tuple(pot_receivers),
        note_donors=tuple(note_donors),
        note_receivers=tuple(note_receivers),
        concerto_names=c_names,
        unacquired_must6=tuple(unacq_m6),
        concerto_status=concerto_status,
    )


def format_postrun_plan(plan: PostRunPlan) -> str:
    """将修补方案格式化为清晰可读的中文操作清单。"""
    lines = []
    c_unknown = getattr(plan, "concerto_status", "known") == "unknown"
    if c_unknown:
        status = "【协奏信息缺失：仅纯潜能评估】"
    elif plan.graduated_after:
        status = "【T0 达标毕业】"
    else:
        status = "【未达 T0 毕业】"
    lines.append(f"=== 星塔终局修补建议 {status} ===")
    if c_unknown:
        lines.append(
            f"修补前: 必满6级={plan.brew.must6_maxed_before}/{plan.brew.must6_total} | 协奏=unknown"
        )
        lines.append(
            f"修补后: 必满6级={plan.brew.must6_maxed_after}/{plan.brew.must6_total} | 协奏=unknown"
        )
        lines.append("⚠ 主秘纹识别不全（不足 3 张或协奏表缺失），状态标为 unknown，已禁用联合毕业判定与万籁之音修补。")
    else:
        lines.append(
            f"修补前: 必满6级={plan.brew.must6_maxed_before}/{plan.brew.must6_total} "
            f"| 1级协奏={plan.melody.lv1_count_before}/{len(plan.melody.concerto_levels_before)} "
            f"(协奏总级={sum(plan.melody.concerto_levels_before)})"
        )
        lines.append(
            f"修补后: 必满6级={plan.brew.must6_maxed_after}/{plan.brew.must6_total} "
            f"| 1级协奏={plan.melody.lv1_count_after}/{len(plan.melody.concerto_levels_after)} "
            f"(协奏总级={sum(plan.melody.concerto_levels_after)})"
        )
    if plan.unacquired_must6:
        miss_txt = "、".join(f"{x['role']}-{x['quality']}-{x['label']}" for x in plan.unacquired_must6)
        lines.append(f"  [注意] 仍有 {len(plan.unacquired_must6)} 张必满6级潜能未解锁(0级)，臻藏之酿无法修补: {miss_txt}")

    lines.append(f"\n[1] 臻藏之酿（跨角色潜能调级，已用 {plan.brew.points_moved}/{plan.pot_budget} 点）:")
    if plan.brew.points_moved == 0:
        lines.append("  无需调整潜能。")
    else:
        for d in plan.pot_donors:
            lines.append(
                f"  - 降级: {d['role']} [{d['quality']}] {d['label']} (目标{d['target']}): "
                f"Lv.{d['from_lv']} -> Lv.{d['to_lv']} ({d['delta']})"
            )
        for r in plan.pot_receivers:
            lines.append(
                f"  + 升级: {r['role']} [{r['quality']}] {r['label']} (目标{r['target']}): "
                f"Lv.{r['from_lv']} -> Lv.{r['to_lv']} (+{r['delta']})"
            )

    lines.append(f"\n[2] 万籁之音（音符调配，已用 {plan.melody.notes_moved}/{plan.note_budget} 点）:")
    if c_unknown:
        lines.append("  主秘纹识别不全 (unknown)，已禁用万籁之音精确修补。")
    elif plan.melody.notes_moved == 0:
        lines.append("  无需调整音符。")
    else:
        for d in plan.note_donors:
            lines.append(f"  - 减少: {d['name']}: {d['from_cnt']} -> {d['to_cnt']} ({d['delta']})")
        for r in plan.note_receivers:
            lines.append(f"  + 增加: {r['name']}: {r['from_cnt']} -> {r['to_cnt']} (+{r['delta']})")

    if plan.melody.concerto_levels_after:
        lines.append("\n[3] 协奏等级变化:")
        for cname, b_lv, a_lv in zip(
            plan.concerto_names,
            plan.melody.concerto_levels_before,
            plan.melody.concerto_levels_after,
        ):
            mark = "↑" if a_lv > b_lv else ("↓" if a_lv < b_lv else "=")
            lines.append(f"  · {cname}: Lv.{b_lv} -> Lv.{a_lv} ({mark})")
    return "\n".join(lines)
