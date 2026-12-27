"""Cached five-star main and auxiliary loadouts for current joint games."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from random import Random

from ..note_rules import DEFAULT_RULES_PATH, NoteSetup, TOWER_ELEMENTS, load_rules


LOADOUT_PROTOCOL = "joint_five_star_concentrated_or_uniform_top2_or3_phase8_v1"
NOTE_ELEMENT_EET = {90018: 1, 90019: 2, 90020: 4,
                    90021: 3, 90022: 5, 90023: 6}


@dataclass(frozen=True)
class MainCombination:
    discs: tuple[int, ...]
    coverage: int
    auxiliary_candidates: tuple[int, ...]
    auxiliary_tiers: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class MainPool:
    all_combinations: tuple[MainCombination, ...]
    concentrated: tuple[MainCombination, ...]


def _coverage(requirements):
    # A set of concertos fits in three notes iff its combined requirements do.
    for count in range(len(requirements), 0, -1):
        if any(len(frozenset().union(*groups)) <= 3
               for groups in combinations(requirements, count)):
            return count
    return 0


@lru_cache(maxsize=8)
def _loadout_index(rules_path: str) -> dict[int, MainPool]:
    rules = load_rules(rules_path)
    # NoteRules contains Disc rows, with no Item.Rarity. In this catalogue the
    # 214xxx family is five-star (SSR in the client item table).
    five_star = tuple(disc for disc in sorted(rules.discs) if disc // 1000 == 214)
    by_element = defaultdict(list)
    needs = {}
    supplies = {}
    for disc in five_star:
        row = rules.discs[disc]
        by_element[row["element_eet"]].append(disc)
        needs[disc] = tuple(frozenset(int(note)
            for level in rules.secondary_by_group[group]
            for note, quantity in level["need"].items() if quantity > 0)
            for group in row["secondary_group_ids"])
        supplies[disc] = tuple((note, count) for note, count in
            zip(rules.note_ids, rules.auxiliary_supply(((disc, 8),))) if count)

    index = {}
    for element in NOTE_ELEMENT_EET.values():
        records = []
        for main in combinations(by_element[element], 3):
            requirements = tuple(group for disc in main for group in needs[disc])
            demand = Counter(note for group in requirements for note in group)
            candidates = tuple(disc for disc in five_star if disc not in main)
            by_score = defaultdict(list)
            for disc in candidates:
                score = sum(supply * demand[note] for note, supply in supplies[disc])
                by_score[score].append(disc)
            tiers = tuple(tuple(by_score[score]) for score in sorted(by_score, reverse=True))
            records.append(MainCombination(main, _coverage(requirements), candidates, tiers))
        index[element] = MainPool(tuple(records), tuple(row for row in records if row.coverage >= 4))
    return index


def draw_setup(seed: int, *, rules=None, tower: str | None = None) -> NoteSetup:
    """Draw one unordered main combination uniformly from the selected pool."""
    rules_path = str(DEFAULT_RULES_PATH) if rules is None else rules.source_path
    index = _loadout_index(rules_path)
    rng = Random(seed)
    if tower is None:
        tower = rng.choice(tuple(TOWER_ELEMENTS))
    element_note = rng.choice(TOWER_ELEMENTS[tower])
    concentrated = rng.getrandbits(1)
    best_count = 2 + rng.getrandbits(1)
    pool = index[NOTE_ELEMENT_EET[element_note]]
    record = rng.choice(pool.concentrated if concentrated else pool.all_combinations)
    main = tuple(rng.sample(record.discs, 3))

    auxiliary = []
    for tier in record.auxiliary_tiers:
        take = min(best_count - len(auxiliary), len(tier))
        auxiliary.extend(rng.sample(tier, take))
        if len(auxiliary) == best_count:
            break
    if best_count == 2:
        auxiliary.append(rng.choice(tuple(disc for disc in record.auxiliary_candidates
                                          if disc not in auxiliary)))
    return NoteSetup(tower=tower, main_disc_ids=main,
                     auxiliary_discs=tuple((disc, 8) for disc in auxiliary),
                     lead_element=element_note)
