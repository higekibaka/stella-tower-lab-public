"""Current NoteStateSpace §§1–7/9 truth kernel, independent of Joint V3.

Coordinates0..12 correspond to protocol90011..90023 in ascending order.
Only the static NoteRules catalogue is reused; no old generation profile or
historical research estimate is imported. Randomness is always an explicit
random.Random. Deterministic Bernoulli endpoints consume no random draw.

Shared world/posterior API:
  NoteConfig / NotePools / NoteLatent / RewardContext are immutable.
  initial(setup,config,rng,*,notes=None,latent=None) -> notes,latent
  battle(notes,latent,floor,setup,config,rng) -> notes,latent,history
  random_gain(notes,count,setup,config,rng,*,latent) -> notes,latent,history
  apply_gain(notes,note,count), spend(notes,count,rng) -> notes,history
  pools_for, type_probabilities, add_type_count, surprise_probability,
  boss_success_probability and allocation_prior are pure posterior helpers.
  begin_battle / begin_opening / reward_step / finish_reward allow snapshots
  between class selection, surprise resolution and actual inventory credit.
  shop_note_goods and assign_large_package never spend coins/restock budget.

B/E each retain a13-vector. Since C and N are fixed disjoint subsets, their
coordinates are also their separate subpool histories; denominators only sum
the selected subpool. A degenerate C uses the source's full-D history.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from random import Random
from typing import Mapping, Sequence

from ..note_rules import DEFAULT_SETUP, NoteRules, NoteSetup, load_rules


MODEL_VERSION = RULES_VERSION = "note_state_v5_20261115_r3"
KERNEL_VERSION = "joint_current_note_truth_v1"
SPECIFICATION = "Background/NoteStateSpace.md"
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
NOTE_IDS = tuple(range(90011, 90024))
NOTE_COORDINATES = tuple(range(13))
ZERO_NOTES = (0,) * 13
EARLY_FLOORS, EARLY_WEIGHTS = (1, 3, 4), (2, 2, 1)
MIDDLE_FLOORS, MIDDLE_WEIGHTS = (7, 8, 10, 11), (2, 3, 3, 2)
LATE_FLOORS, LATE_WEIGHTS = (14, 15, 17, 18), (4, 4, 3, 3)
BOSS_FLOORS = (6, 13, 20)
BATTLE_FLOORS = (1, 3, 4, 6, 7, 8, 10, 11, 13, 14, 15, 17, 18, 20)
BONUS_BUDGET_SUPPORT = (2, 3, 4)
DIRICHLET_ALPHA = 7
PREFERRED_PROBABILITY = Fraction(4, 5)
DROP_GROUPS = {1: tuple(range(7)), 2: (*range(7), 10, 11),
               3: (*range(7), 7, 9), 4: (*range(7), 8, 12)}
TOWER_DROP_GROUPS = {"light_earth": 2, "water_wind": 3, "fire_dark": 4,
                     109: 2, 209: 3, 309: 4}
ELEMENT_TO_NOTE = {1: 7, 2: 8, 3: 10, 4: 9, 5: 11, 6: 12}
NOTE_BASE_PRICES = {5: 90, 15: 400}


def note_coordinate(note: int) -> int:
    """Normalize a canonical coordinate or an explicit protocol note ID."""
    coordinate = note - 90011 if 90011 <= note <= 90023 else note
    if type(coordinate) is not int or coordinate not in NOTE_COORDINATES:
        raise ValueError(f"Unknown note identity: {note}")
    return coordinate


def _vector(notes: Sequence[int]) -> tuple[int, ...]:
    values = tuple(notes)
    if len(values) != 13 or any(type(n) is not int or n < 0 for n in values):
        raise ValueError("A complete13-coordinate nonnegative integer inventory is required")
    return values


def _weighted(items, weights, rng: Random):
    draw = rng.randrange(sum(weights))
    for item, weight in zip(items, weights):
        if draw < weight:
            return item
        draw -= weight
    raise ArithmeticError("Integer weight partition is incomplete")


def _bernoulli(probability: Fraction, rng: Random) -> bool:
    if probability == 0 or probability == 1:
        return bool(probability)
    return rng.randrange(probability.denominator) < probability.numerator


@dataclass(frozen=True)
class NoteConfig:
    """Current fixed program; the catalogue and public tower conditions vary."""
    rules_path: str = "ReverseEngineering/data/NoteRules.json"
    default_setup: NoteSetup = DEFAULT_SETUP
    difficulty: int = 8
    research_40101: bool = True
    drop_group_id: int | None = None
    model_version: str = MODEL_VERSION

    @property
    def rules(self) -> NoteRules:
        return load_rules(self.rules_path)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping):
        values = dict(data)
        if values.get("model_version", MODEL_VERSION) != MODEL_VERSION:
            raise ValueError("Different note-state version cannot resume the current kernel")
        if isinstance(values.get("default_setup"), Mapping):
            values["default_setup"] = NoteSetup.from_dict(values["default_setup"])
        return cls(**values)


@dataclass(frozen=True)
class NotePools:
    D: tuple[int, ...]
    C: tuple[int, ...]
    N: tuple[int, ...]


def _setup_value(setup, name, default=None):
    return setup.get(name, default) if isinstance(setup, Mapping) else getattr(setup, name, default)


def pools_for(setup: NoteSetup, config: NoteConfig) -> NotePools:
    """Static catalogue demand union; research only filters new random drops."""
    group = config.drop_group_id
    if group is None:
        group = TOWER_DROP_GROUPS[_setup_value(setup, "tower", "light_earth")]
    drop = DROP_GROUPS[group]
    lead = _setup_value(setup, "lead_element")
    # Main-character EET1..6 is authoritative. Explicit protocol IDs remain a
    # useful catalogue boundary representation, never a hidden inferred type.
    lead_note = ELEMENT_TO_NOTE.get(lead)
    if lead in NOTE_IDS:
        lead_note = note_coordinate(lead)
    if config.research_40101 and config.difficulty >= 8 and lead_note in drop[7:]:
        drop = (*range(7), lead_note)
    rules = config.rules
    needed = {note_coordinate(int(note))
        for disc in _setup_value(setup, "main_disc_ids")
        for group_id in rules.discs[int(disc)]["secondary_group_ids"]
        for row in rules.secondary_by_group[int(group_id)] for note in row["need"]}
    preferred = tuple(note for note in drop if note in needed)
    return NotePools(tuple(drop), preferred, tuple(note for note in drop if note not in needed))


@dataclass(frozen=True)
class RewardContext:
    source: str                    # opening or battle; both draw class sourceB
    floor: int
    packages: int
    package_index: int = 0
    current_note: int | None = None
    surprise_bonus: int | None = None
    boss_success: bool | None = None


@dataclass(frozen=True)
class NoteLatent:
    bonus_budget: int | None = None
    early_extra_floor: int | None = None
    middle_extra_floor: int | None = None
    late_extra_floors: tuple[int, ...] = ()
    positions_sampled: bool = False
    processed_floors: tuple[int, ...] = ()
    boss_need_recovery: bool = False
    surprise_used: int = 0
    surprise_failures: int = 0
    type_counts_B: tuple[int, ...] = ZERO_NOTES
    type_counts_E: tuple[int, ...] = ZERO_NOTES
    supply_issued: bool = False
    opening_issued: bool = False
    reward_context: RewardContext | None = None
    model_version: str = MODEL_VERSION

    def __post_init__(self):
        for name in ("late_extra_floors", "processed_floors", "type_counts_B", "type_counts_E"):
            object.__setattr__(self, name, tuple(getattr(self, name)))

    @property
    def type_draw_counts(self):
        return {"B": self.type_counts_B, "E": self.type_counts_E}

    @property
    def boss_recovery(self):
        return self.boss_need_recovery

    @property
    def T(self):
        return self.bonus_budget

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping):
        values = dict(data)
        if values.get("model_version") != MODEL_VERSION:
            raise ValueError("Only the same note-state version can resume this latent")
        for key in ("late_extra_floors", "processed_floors", "type_counts_B", "type_counts_E"):
            values[key] = tuple(values[key])
        if values.get("reward_context") is not None:
            values["reward_context"] = RewardContext(**values["reward_context"])
        return cls(**values)


def new_latent(rng: Random) -> NoteLatent:
    """Exactly one sharedT, then early/middle/late draws in §9 order."""
    total = rng.choice(BONUS_BUDGET_SUPPORT)
    early = _weighted(EARLY_FLOORS, EARLY_WEIGHTS, rng) if total == 4 else None
    middle = _weighted(MIDDLE_FLOORS, MIDDLE_WEIGHTS, rng) if total >= 3 else None
    available, weights, late = list(LATE_FLOORS), list(LATE_WEIGHTS), []
    for _ in range(2):
        chosen = _weighted(available, weights, rng)
        late.append(chosen)
        index = available.index(chosen)
        available.pop(index)
        weights.pop(index)
    return NoteLatent(total, early, middle, tuple(sorted(late)), positions_sampled=True)


@lru_cache(maxsize=1)
def allocation_prior():
    """Exact102-position prior for the public posterior, with sharedT intact."""
    late = defaultdict(Fraction)
    for i, first in enumerate(LATE_FLOORS):
        for j, second in enumerate(LATE_FLOORS):
            if i != j:
                late[tuple(sorted((first, second)))] += Fraction(LATE_WEIGHTS[i], 14) * Fraction(LATE_WEIGHTS[j], 14-LATE_WEIGHTS[i])
    rows = []
    for total in BONUS_BUDGET_SUPPORT:
        early = tuple(zip(EARLY_FLOORS, map(lambda w: Fraction(w, 5), EARLY_WEIGHTS))) if total == 4 else ((None, Fraction(1)),)
        middle = tuple(zip(MIDDLE_FLOORS, map(lambda w: Fraction(w, 10), MIDDLE_WEIGHTS))) if total >= 3 else ((None, Fraction(1)),)
        for e, pe in early:
            for m, pm in middle:
                for positions, pl in sorted(late.items()):
                    rows.append((NoteLatent(total, e, m, positions, positions_sampled=True), pe*pm*pl/3))
    return tuple(rows)


def _source_counts(latent, source):
    if source == "B":
        return latent.type_counts_B
    if source == "E":
        return latent.type_counts_E
    raise ValueError("Class source must be B or E")


def add_type_count(latent: NoteLatent, source: str, coordinate: int) -> NoteLatent:
    counts = list(_source_counts(latent, source))
    counts[note_coordinate(coordinate)] += 1
    return replace(latent, **{f"type_counts_{source}": tuple(counts)})


def type_probabilities(latent: NoteLatent, pools: NotePools, source: str):
    """Full exact13-vector; no fitted weights or inventory-derived counts."""
    counts = _source_counts(latent, source)
    result = [Fraction(0)] * 13
    branches = ((pools.C, Fraction(4, 5)), (pools.N, Fraction(1, 5))) if pools.C and pools.N else ((pools.D, Fraction(1)),)
    for pool, branch in branches:
        denominator = 7*len(pool) + sum(counts[i] for i in pool)
        for i in pool:
            result[i] = branch * Fraction(7 + counts[i], denominator)
    return tuple(result)


def draw_type(latent: NoteLatent, pools: NotePools, source: str, rng: Random):
    counts = _source_counts(latent, source)
    pool = (pools.C if rng.randrange(5) < 4 else pools.N) if pools.C and pools.N else pools.D
    coordinate = _weighted(pool, [7 + counts[i] for i in pool], rng)
    return coordinate, add_type_count(latent, source, coordinate)


def _draw_type(latent: NoteLatent, pools: NotePools, source: str, rng: Random):
    return draw_type(latent, pools, source, rng)


def surprise_probability(latent: NoteLatent) -> Fraction:
    return Fraction(0) if latent.surprise_used == 4 else min(Fraction(1), Fraction(1+latent.surprise_failures, 5))


def advance_surprise(latent: NoteLatent, success: bool) -> NoteLatent:
    if latent.surprise_used == 4:
        return replace(latent, surprise_failures=0)
    return replace(latent, surprise_used=latent.surprise_used+int(success),
        surprise_failures=0 if success else latent.surprise_failures+1)


def boss_success_probability(latent: NoteLatent) -> Fraction:
    return Fraction(1) if latent.boss_need_recovery else Fraction(3, 5)


def advance_boss(latent: NoteLatent, success: bool) -> NoteLatent:
    return replace(latent, boss_need_recovery=not success)


def ordinary_package_count(latent: NoteLatent, floor: int) -> int:
    if floor in EARLY_FLOORS:
        return 1 + int(floor == latent.early_extra_floor)
    if floor in MIDDLE_FLOORS:
        return 1 + int(floor == latent.middle_extra_floor)
    if floor in LATE_FLOORS:
        return 1 + int(floor in latent.late_extra_floors)
    raise ValueError(f"Not a nonboss battle floor: {floor}")


def begin_opening(latent: NoteLatent) -> NoteLatent:
    if latent.opening_issued:
        return latent
    if latent.reward_context is not None:
        raise ValueError("Finish the active note reward before beginning another")
    return replace(latent, reward_context=RewardContext("opening", 0, 1))


def begin_battle(latent: NoteLatent, floor: int, rng: Random) -> NoteLatent:
    if latent.reward_context is not None:
        raise ValueError("Finish the active note reward before beginning another")
    if not latent.positions_sampled or floor in latent.processed_floors:
        raise ValueError("A battle requires initialized positions and an unprocessed floor")
    success = None
    if floor in BOSS_FLOORS:
        success = _bernoulli(boss_success_probability(latent), rng)
        latent = advance_boss(latent, success)
        count = 2 + 3*int(success)
    else:
        count = ordinary_package_count(latent, floor)
    return replace(latent, reward_context=RewardContext("battle", floor, count, boss_success=success))


def reward_step(notes: Sequence[int], latent: NoteLatent, pools: NotePools, rng: Random):
    """One resumable microstep: class -> surprise -> inventory credit."""
    values, context = _vector(notes), latent.reward_context
    if context is None:
        raise ValueError("No note reward is active")
    if context.current_note is None:
        note, latent = _draw_type(latent, pools, "B", rng)
        latent = replace(latent, reward_context=replace(context, current_note=note))
        return values, latent, {"stage": "class", "note": note}
    if context.surprise_bonus is None:
        success = _bernoulli(surprise_probability(latent), rng)
        latent = advance_surprise(latent, success)
        latent = replace(latent, reward_context=replace(context, surprise_bonus=6*int(success)))
        return values, latent, {"stage": "surprise", "success": success}
    after = list(values)
    after[context.current_note] += 3 + context.surprise_bonus
    next_index = context.package_index + 1
    if next_index < context.packages:
        latent = replace(latent, reward_context=replace(context, package_index=next_index,
            current_note=None, surprise_bonus=None))
    elif context.source == "opening":
        latent = replace(latent, opening_issued=True, reward_context=None)
    else:
        prefix = (*latent.processed_floors, context.floor)
        latent = replace(latent, processed_floors=prefix, reward_context=None)
        # Floor alone cannot trigger normalization on a custom/resumed path.
        if context.floor == 18 and latent.opening_issued and prefix == BATTLE_FLOORS[:-1]:
            latent = replace(latent, surprise_used=4, surprise_failures=0)
    return tuple(after), latent, {"stage": "package", "note": context.current_note,
        "quantity": 3+context.surprise_bonus, "surprise": bool(context.surprise_bonus)}


def finish_reward(notes, latent, pools, rng):
    packages = []
    while latent.reward_context is not None:
        notes, latent, event = reward_step(notes, latent, pools, rng)
        if event["stage"] == "package":
            packages.append(event)
    return notes, latent, tuple(packages)


def initial(setup: NoteSetup, config: NoteConfig, rng: Random, *, notes=None, latent=None):
    latent = new_latent(rng) if latent is None else latent
    if not latent.positions_sampled:
        if latent.type_counts_B != ZERO_NOTES or latent.type_counts_E != ZERO_NOTES:
            raise ValueError("Cannot initialize positions after class history has begun")
        latent = replace(new_latent(rng), supply_issued=latent.supply_issued,
            opening_issued=latent.opening_issued)
    if notes is None and latent.supply_issued:
        raise ValueError("A restored issued supply requires its actual inventory")
    values = ZERO_NOTES if notes is None else _vector(notes)
    if not latent.supply_issued:
        override = _setup_value(setup, "initial_notes")
        supply = config.rules.auxiliary_supply(_setup_value(setup, "auxiliary_discs")) if override is None else override
        values = tuple(a+b for a, b in zip(values, _vector(supply)))
        latent = replace(latent, supply_issued=True)
    if latent.reward_context is not None:
        values, latent, _ = finish_reward(values, latent, pools_for(setup, config), rng)
    elif not latent.opening_issued:
        values, latent, _ = finish_reward(values, begin_opening(latent), pools_for(setup, config), rng)
    return values, latent


def _history(source, before, after, **fields):
    return {"source": source, **fields, "delta": tuple(b-a for a, b in zip(before, after))}


def battle(notes, latent, floor, setup, config, rng):
    started = begin_battle(latent, floor, rng)
    context = started.reward_context
    after, latent, packets = finish_reward(notes, started, pools_for(setup, config), rng)
    return after, latent, _history("battle", notes, after, floor=floor,
        packages=context.packages, boss_success=context.boss_success,
        surprise_successes=sum(packet["surprise"] for packet in packets), packets=packets)


def random_gain(notes, count, setup, config, rng, *, latent: NoteLatent):
    if type(count) is not int or count < 0:
        raise ValueError("Event note count must be a nonnegative integer")
    values, pools, types = list(_vector(notes)), pools_for(setup, config), []
    for _ in range(count):
        note, latent = _draw_type(latent, pools, "E", rng)
        values[note] += 1
        types.append(note)
    after = tuple(values)
    return after, latent, _history("event_random", notes, after, types=tuple(types))


def apply_gain(notes, note, count):
    if type(count) is not int or count < 0:
        raise ValueError("Specified note count must be a nonnegative integer")
    values, coordinate = list(_vector(notes)), note_coordinate(note)
    values[coordinate] += count
    after = tuple(values)
    return after, _history("specified_gain", notes, after, note=coordinate, count=count)


def spend(notes, count, rng: Random):
    values = list(_vector(notes))
    total = sum(values)
    if type(count) is not int or count < 0 or count > total:
        raise ValueError("Note payment must fit the complete actual inventory")
    for _ in range(count):
        coordinate = _weighted(NOTE_COORDINATES, values, rng)
        values[coordinate] -= 1
    after = tuple(values)
    return after, _history("event_payment", notes, after, count=count)


def shop_note_type(setup, config, rng: Random):
    """Uniform iid effectiveD, independent of demand and B/E history."""
    return rng.choice(pools_for(setup, config).D)


def assign_large_package(note_types, large, rng: Random, *, cause, restocks_before):
    """Tag one physical good after all identities; never update world budget."""
    identities = tuple(map(note_coordinate, note_types))
    quantities = [5] * len(identities)
    if large:
        first = cause == "RESTOCK" and restocks_before == 2
        weights = [3 if first and note == 2 else 2 for note in identities]
        quantities[_weighted(tuple(range(len(identities))), weights, rng)] = 15
    return tuple(quantities)


def shop_note_goods(count, large, setup, config, rng: Random, *, cause, restocks_before):
    drop = pools_for(setup, config).D
    identities = tuple(rng.choice(drop) for _ in range(count))
    quantities = assign_large_package(identities, large, rng, cause=cause,
        restocks_before=restocks_before)
    return tuple(zip(identities, quantities))


def note_menu(event_id: int, rng: Random):
    """107/108 identities are uniform without replacement; no class draws."""
    if event_id not in (107, 108):
        raise ValueError("Only107/108 use the two-type note menu")
    options = tuple(event_id*100+i+1 for i in sorted(rng.sample(range(7), 2)))
    return options + (event_id*100+8,) + ((10809,) if event_id == 108 else ())


def can_buy_note(notes, note, *, coins, actual_price):
    """Client gate is current stock<99; credited stock can exceed99."""
    return coins >= actual_price and notes[note_coordinate(note)] < 99


def score_notes(notes, rules: NoteRules, setup: NoteSetup):
    values = _vector(notes)
    levels = rules.concerto_levels(values, _setup_value(setup, "main_disc_ids"))
    note_score = rules.note_score(values)
    concerto_score = sum(row["score"] for row in levels)
    return dict(note_score=note_score, concerto_score=concerto_score,
        note_build=note_score, concerto_build=concerto_score,
        concerto_level_sum=sum(row["level"] for row in levels),
        total_score=note_score+concerto_score, concerto_levels=levels,
        active_concertos=tuple(row for row in levels if row["secondary_id"] is not None))
