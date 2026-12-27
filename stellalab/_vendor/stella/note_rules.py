"""Local, table-backed note supply and build-score rules.

The dictionaries live in ReverseEngineering/data/NoteRules.json.  This module
indexes that file; it does not carry a second copy of the client tables.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
_BUNDLED_RULES_PATH = WORKSPACE_ROOT / "data" / "NoteRules.json"
DEFAULT_RULES_PATH = Path(
    os.environ.get("STELLA_NOTE_RULES_PATH", str(_BUNDLED_RULES_PATH))
)
NOTE_IDS = tuple(range(90011, 90024))
NOTE_INDEX = {note_id: index for index, note_id in enumerate(NOTE_IDS)}
TOWER_ELEMENTS = {
    "light_earth": (90021, 90022),
    "water_wind": (90018, 90020),
    "fire_dark": (90019, 90023),
}


@dataclass(frozen=True)
class NoteSetup:
    tower: str = "light_earth"
    main_disc_ids: tuple[int, ...] = (214066, 214039, 214003)
    auxiliary_discs: tuple[tuple[int, int], ...] = ((214009, 8), (214024, 8))
    lead_element: int | None = None
    initial_notes: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "main_disc_ids", tuple(map(int, self.main_disc_ids)))
        if len(self.main_disc_ids) != 3:
            raise ValueError("main_disc_ids must contain the three main discs")
        object.__setattr__(
            self, "auxiliary_discs",
            tuple((int(disc), int(phase)) for disc, phase in self.auxiliary_discs),
        )
        if self.initial_notes is not None:
            notes = tuple(map(int, self.initial_notes))
            if len(notes) != len(NOTE_IDS) or any(value < 0 for value in notes):
                raise ValueError("initial_notes must contain 13 nonnegative note counts")
            object.__setattr__(self, "initial_notes", notes)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NoteSetup":
        return cls(**dict(data))


DEFAULT_SETUP = NoteSetup()


@dataclass(frozen=True)
class NoteRules:
    source_path: str
    note_ids: tuple[int, ...]
    discs: Mapping[int, Mapping[str, Any]]
    secondary_by_group: Mapping[int, tuple[Mapping[str, Any], ...]]
    supply_by_group: Mapping[int, tuple[Mapping[str, Any], ...]]

    def drop_pool(self, setup: NoteSetup) -> tuple[int, ...]:
        elements = TOWER_ELEMENTS[setup.tower]
        # Full research 40101 filters the *elemental* pair only when the lead
        # matches this tower.  The seven general note types remain available.
        if setup.lead_element in elements:
            elements = (int(setup.lead_element),)
        return tuple(range(90011, 90018)) + elements

    def preferred_pool(self, setup: NoteSetup) -> tuple[int, ...]:
        needed = {
            int(note_id)
            for disc_id in setup.main_disc_ids
            for group_id in self.discs[disc_id]["secondary_group_ids"]
            for row in self.secondary_by_group[group_id]
            for note_id in row["need"]
        }
        return tuple(note_id for note_id in self.drop_pool(setup) if note_id in needed)

    def auxiliary_supply(
        self, auxiliary_discs: Sequence[tuple[int, int]] | NoteSetup,
    ) -> tuple[int, ...]:
        if isinstance(auxiliary_discs, NoteSetup):
            auxiliary_discs = auxiliary_discs.auxiliary_discs
        notes = [0] * len(self.note_ids)
        for disc_id, phase in auxiliary_discs:
            group_id = self.discs[disc_id]["subnote_skill_group_id"]
            row = max(
                (row for row in self.supply_by_group[group_id] if row["phase"] <= phase),
                key=lambda row: row["phase"],
            )
            for note_id, count in row["supply"].items():
                notes[NOTE_INDEX[int(note_id)]] += int(count)
        return tuple(notes)

    def concerto_levels(
        self, notes: Sequence[int], main_disc_ids: Sequence[int] | NoteSetup,
    ) -> tuple[dict[str, Any], ...]:
        if isinstance(main_disc_ids, NoteSetup):
            main_disc_ids = main_disc_ids.main_disc_ids
        levels = []
        for disc_id in main_disc_ids:
            for group_id in self.discs[disc_id]["secondary_group_ids"]:
                eligible = [
                    row for row in self.secondary_by_group[group_id]
                    if all(notes[NOTE_INDEX[int(n)]] >= count for n, count in row["need"].items())
                ]
                row = max(eligible, key=lambda item: item["level"], default=None)
                levels.append({
                    "disc_id": disc_id,
                    "group_id": group_id,
                    "secondary_id": None if row is None else row["id"],
                    "level": 0 if row is None else row["level"],
                    "score": 0 if row is None else row["score"],
                })
        return tuple(levels)

    @staticmethod
    def note_score(notes: Sequence[int]) -> int:
        return 15 * sum(min(int(count), 99) for count in notes)

    def concerto_score(self, notes: Sequence[int], setup: NoteSetup) -> int:
        return sum(row["score"] for row in self.concerto_levels(notes, setup))


@lru_cache(maxsize=8)
def load_rules(path: str | Path | None = None) -> NoteRules:
    source = DEFAULT_RULES_PATH if path is None else Path(path)
    if not source.is_absolute():
        candidate = WORKSPACE_ROOT / source
        if candidate.is_file():
            source = candidate
        elif _BUNDLED_RULES_PATH.is_file():
            source = _BUNDLED_RULES_PATH
        else:
            source = candidate
    data = json.loads(source.read_text(encoding="utf-8"))
    secondary: dict[int, list[dict[str, Any]]] = {}
    supply: dict[int, list[dict[str, Any]]] = {}
    for row in data["secondary_skills"]:
        secondary.setdefault(int(row["group_id"]), []).append(row)
    for row in data["supply_by_phase"]:
        supply.setdefault(int(row["group_id"]), []).append(row)
    return NoteRules(
        source_path=str(source.resolve()),
        note_ids=tuple(row["id"] for row in data["notes"]),
        discs={row["id"]: row for row in data["discs"]},
        secondary_by_group={key: tuple(sorted(rows, key=lambda r: r["level"])) for key, rows in secondary.items()},
        supply_by_group={key: tuple(sorted(rows, key=lambda r: r["phase"])) for key, rows in supply.items()},
    )
