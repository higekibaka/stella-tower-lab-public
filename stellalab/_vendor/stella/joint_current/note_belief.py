"""Joint public note posterior for NoteStateSpace v5/r3, sections 3.3 and 5.

World/kernel interface (pools accept coordinates0..12 or IDs90011..90023):

    belief = PublicNoteBelief.from_history(drop_ids, preferred_ids, history)
    belief = belief.observe(source="battle", floor=6, delta=observed_delta13)
    latent = belief.sample_hidden(rng)  # ONE JOINT posterior candidate

Public history records have source, floor, delta[13], and optional
opening_included. Sources are supply, opening, battle, opening_battle,
event_random, specified, buy, payment. The latter four nonrandom inventory
transactions NEVER alter historical B/E counts or surprise memory. The
opening_battle source (or battle with opening_included=True) handles one
aggregate containing the opening package and that first battle.

Posterior samples contain the SHARED bonus_budget, early_extra_floor,
middle_extra_floor, late_extra_floors, surprise_used, surprise_failures,
boss_need_recovery, type_counts_B[13], type_counts_E[13], opening_issued and
supply_issued. sample_hidden returns the CURRENT kernel.NoteLatent directly,
with positions_sampled=True and the observed processed_floors. Old positions
are retained; future floor membership is exact. from_public(state, config)
is the ready-to-use world adapter over public setup and note_history only.

No latent diagnostic, package order, sampled package count, sampled luck or
surprise result is read. Complete aggregate delta13 constrains all compatible
3/9-package decompositions. Package orders are summed by a finite surprise
DP and exchangeability; identical latent/count outcomes are merged. We keep
the full support with float64 probability arithmetic, without particles,
independent marginal sampling, truncation or a posterior-size cutoff.

For networks, public_statistics()/to_record() give a losslessly replayable
public token sequence. candidate_table() additionally exposes EVERY joint
candidate and its posterior weight. Neither interface supplies a chosen
sample as ground truth. Network observations must not use sample_hidden().
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import math

from .contract import NOTE_RULES
from . import note_kernel as kernel


NOTE_IDS = tuple(range(90011, 90024))
ZERO_COUNTS = (0,) * 13
EARLY_FLOORS, MIDDLE_FLOORS = kernel.EARLY_FLOORS, kernel.MIDDLE_FLOORS
LATE_FLOORS, BOSS_FLOORS = kernel.LATE_FLOORS, kernel.BOSS_FLOORS
BATTLE_FLOORS = kernel.BATTLE_FLOORS
SOURCE_IDS = {name: i for i, name in enumerate((
    "supply", "opening", "battle", "opening_battle", "event_random",
    "specified", "buy", "payment"))}
_SOURCE_ALIASES = {
    "auxiliary": "supply", "auxiliary_supply": "supply",
    "random_event": "event_random", "event_specified": "specified", "specified_gain": "specified",
    "shop": "buy", "purchase": "buy", "event_payment": "payment",
    "opening_and_battle": "opening_battle",
}


class IncompatibleNoteObservation(ValueError):
    """The complete public observation has zero probability under this model."""


@dataclass(frozen=True, slots=True)
class NoteObservation:
    source: str
    floor: int
    delta: tuple[int, ...]
    opening_included: bool = False

    @classmethod
    def from_value(cls, value):
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            source, floor, delta = value["source"], value.get("floor", 0), value["delta"]
            opening = value.get("opening_included", False)
        else:
            source, floor, delta = value.source, value.floor, value.delta
            opening = getattr(value, "opening_included", False)
        source = _SOURCE_ALIASES.get(source, source)
        if source not in SOURCE_IDS:
            raise ValueError(f"Unknown current-rule public note source: {source!r}")
        delta = tuple(int(v) for v in delta)
        if len(delta) != 13:
            raise ValueError("A complete public note observation needs delta[13]")
        return cls(source, int(floor), delta, bool(opening))


NotePosteriorLatent = kernel.NoteLatent


@dataclass(frozen=True, slots=True)
class PosteriorBranch:
    latent: NotePosteriorLatent
    weight: float


def _normalise(masses, observation):
    total = math.fsum(masses.values())
    if total <= 0:
        raise IncompatibleNoteObservation(f"No compatible current-note path for {observation}")
    return tuple(PosteriorBranch(state, mass / total) for state, mass in masses.items() if mass > 0)


def _schedule_prior():
    for state, probability in kernel.allocation_prior():
        yield PosteriorBranch(state, float(probability))


@lru_cache(maxsize=1024)
def _surprise_endpoints(used, failures, packages, successes):
    """Sum all package-order paths, retaining the final failure memory."""
    states = {(used, failures): 1.0}
    for _ in range(packages):
        following = defaultdict(float)
        for (r, f), mass in states.items():
            if r == 4:
                following[4, 0] += mass
                continue
            probability = min(f + 1, 5) / 5
            if r < used + successes:
                following[r + 1, 0] += mass * probability
            if probability < 1:
                following[r, f + 1] += mass * (1 - probability)
        states = following
    return tuple((r, f, mass) for (r, f), mass in states.items() if r == used + successes and mass > 0)


@lru_cache(maxsize=4096)
def _package_decompositions(units, packages, successes):
    """delta/3 = ordinary_count + 3*upgraded_count, summed without orders."""
    active = tuple(i for i, value in enumerate(units) if value)
    choices = [0] * 13
    results = []

    def visit(position, remaining):
        if position == len(active):
            if remaining:
                return
            upgraded = tuple(choices)
            ordinary = tuple(value - 3 * count for value, count in zip(units, upgraded))
            increment = tuple(a + s for a, s in zip(ordinary, upgraded))
            if sum(increment) != packages:
                return
            multiplicity = math.factorial(successes) * math.factorial(packages - successes)
            for value in (*ordinary, *upgraded):
                multiplicity //= math.factorial(value)
            results.append((increment, multiplicity))
            return
        index = active[position]
        for count in range(min(units[index] // 3, remaining) + 1):
            choices[index] = count
            visit(position + 1, remaining - count)
        choices[index] = 0

    visit(0, successes)
    return tuple(results)


@lru_cache(maxsize=16384)
def _ordered_type_probability(previous, increment, drop, preferred):
    """Probability of ONE ordered type sequence; its counts are sufficient."""
    if any(value and index not in drop for index, value in enumerate(increment)):
        return 0.0
    complement = tuple(index for index in drop if index not in preferred)
    groups = ((preferred, 4 / 5), (complement, 1 / 5)) if preferred and complement else ((drop, 1.0),)
    probability = 1.0
    for pool, gate in groups:
        count = sum(increment[i] for i in pool)
        probability *= gate ** count
        denominator = 7 * len(pool) + sum(previous[i] for i in pool)
        for offset in range(count):
            probability /= denominator + offset
        for index in pool:
            for offset in range(increment[index]):
                probability *= 7 + previous[index] + offset
    return probability


@lru_cache(maxsize=16384)
def _b_transitions(previous, used, failures, packages, delta, drop, preferred):
    if any(value < 0 or value % 3 for value in delta):
        return ()
    units = tuple(value // 3 for value in delta)
    difference = sum(units) - packages
    if difference < 0 or difference % 2:
        return ()
    successes = difference // 2
    if successes > min(packages, 4 - used):
        return ()
    endpoints = _surprise_endpoints(used, failures, packages, successes)
    results = []
    for increment, multiplicity in _package_decompositions(units, packages, successes):
        probability = _ordered_type_probability(previous, increment, drop, preferred) * multiplicity
        if probability:
            counts = tuple(a + b for a, b in zip(previous, increment))
            results.extend((counts, r, f, probability * mass) for r, f, mass in endpoints)
    return tuple(results)


def _battle_cases(state, floor):
    if floor in BOSS_FLOORS:
        success = float(kernel.boss_success_probability(state))
        if success < 1:
            yield 2, True, 1 - success
        yield 5, False, success
    else:
        yield kernel.ordinary_package_count(state, floor), state.boss_need_recovery, 1.0


@dataclass(frozen=True)
class PublicNoteBelief:
    drop_ids: tuple[int, ...]
    preferred_ids: tuple[int, ...]
    branches: tuple[PosteriorBranch, ...]
    observations: tuple[NoteObservation, ...] = ()
    completed_battles: tuple[int, ...] = ()

    @classmethod
    def initial(cls, drop_ids, preferred_ids=()):
        drop = tuple(sorted({90011 + kernel.note_coordinate(note) for note in drop_ids}))
        requested = {90011 + kernel.note_coordinate(note) for note in preferred_ids}
        preferred = tuple(note for note in drop if note in requested)
        if not drop:
            raise ValueError("Current note belief requires an explicit nonempty D of protocol note IDs")
        return cls(drop, preferred, tuple(_schedule_prior()))

    @classmethod
    def from_history(cls, drop_ids, preferred_ids, observations):
        belief = cls.initial(drop_ids, preferred_ids)
        for observation in observations:
            belief = belief.observe(observation)
        return belief

    @classmethod
    def from_public(cls, state, config):
        """Read only immutable public setup/history, never an Episode latent."""
        pools = kernel.pools_for(state.setup, config)
        return cls.from_history(pools.D, pools.C, state.note_history)

    def observe(self, observation=None, *, source=None, floor=0, delta=None, opening_included=False):
        if observation is None:
            observation = {"source": source, "floor": floor, "delta": delta,
                           "opening_included": opening_included}
        observation = NoteObservation.from_value(observation)
        source, values = observation.source, observation.delta
        drop = tuple(note - 90011 for note in self.drop_ids)
        preferred = tuple(note - 90011 for note in self.preferred_ids)
        masses = defaultdict(float)
        opening = source in ("opening", "opening_battle") or observation.opening_included
        battle = source in ("battle", "opening_battle")
        if battle and observation.floor not in BATTLE_FLOORS:
            raise ValueError(f"Not a current-route battle floor: {observation.floor}")
        for branch in self.branches:
            state, weight = branch.latent, branch.weight
            if opening and state.opening_issued:
                raise IncompatibleNoteObservation("The opening package was already observed")
            if source in ("opening", "battle", "opening_battle"):
                cases = _battle_cases(state, observation.floor) if battle else ((0, state.boss_need_recovery, 1.0),)
                for packages, recovery, probability in cases:
                    for counts, r, f, likelihood in _b_transitions(state.type_counts_B,
                            state.surprise_used, state.surprise_failures,
                            packages + int(opening), values, drop, preferred):
                        following = replace(state, surprise_used=r, surprise_failures=f,
                            boss_need_recovery=recovery, type_counts_B=counts,
                            opening_issued=state.opening_issued or opening,
                            processed_floors=(*state.processed_floors, observation.floor) if battle else state.processed_floors)
                        masses[following] += weight * probability * likelihood
            elif source == "event_random":
                if any(value < 0 for value in values):
                    raise IncompatibleNoteObservation("A random E reward cannot remove notes")
                multiplicity = math.factorial(sum(values))
                denominator = math.prod(math.factorial(value) for value in values)
                probability = _ordered_type_probability(state.type_counts_E, values, drop, preferred)
                probability *= multiplicity // denominator
                if probability:
                    counts = tuple(a + b for a, b in zip(state.type_counts_E, values))
                    masses[replace(state, type_counts_E=counts)] += weight * probability
            else:
                # Conditional on the observed inventory, payment probabilities
                # do not depend on historical type counts or surprise memory.
                following = replace(state, supply_issued=True) if source == "supply" else state
                masses[following] += weight
        battles = self.completed_battles + ((observation.floor,) if battle else ())
        return replace(self, branches=_normalise(masses, observation),
            observations=self.observations + (observation,), completed_battles=battles)

    def probability(self, predicate):
        return math.fsum(branch.weight for branch in self.branches if predicate(branch.latent))

    def budget_distribution(self):
        return {total: self.probability(lambda state, total=total: state.bonus_budget == total)
                for total in (2, 3, 4)}

    def stage_hit_probability(self, floor):
        return self.probability(lambda state: floor == state.early_extra_floor or
            floor == state.middle_extra_floor or floor in state.late_extra_floors)

    def middle_quota_probability(self):
        return self.probability(lambda state: state.bonus_budget >= 3)

    @property
    def normal_route_absorbed(self):
        prefix = BATTLE_FLOORS[:BATTLE_FLOORS.index(18) + 1]
        complete = self.completed_battles[:len(prefix)] == prefix
        return complete and all(branch.latent.opening_issued and
            (branch.latent.surprise_used, branch.latent.surprise_failures) == (4, 0)
            for branch in self.branches)

    def sample_hidden(self, rng, *, factory=None):
        """Sample one WHOLE compatible latent for a public counterfactual."""
        ticket = rng.random()
        cumulative = 0.0
        selected = self.branches[-1].latent
        for branch in self.branches:
            cumulative += branch.weight
            if ticket < cumulative:
                selected = branch.latent
                break
        return selected if factory is None else factory(**selected.to_dict())

    def public_statistics(self):
        """Lossless public sufficient input: fixed pools and observed tokens."""
        return {"note_rules": NOTE_RULES, "drop_ids": self.drop_ids,
                "preferred_ids": self.preferred_ids,
                "observations": tuple(asdict(value) for value in self.observations)}

    to_record = public_statistics
    to_public_dict = public_statistics
    to_dict = public_statistics

    @classmethod
    def from_record(cls, value):
        if value["note_rules"] != NOTE_RULES:
            raise ValueError("Current note posterior cannot import a historical-rule observation stream")
        return cls.from_history(value["drop_ids"], value["preferred_ids"], value["observations"])

    def candidate_table(self):
        """All correlated candidates + weights, suitable for weighted memory."""
        columns = ("bonus_budget", "early_extra_floor", "middle_extra_floor",
            "late_extra_floor_0", "late_extra_floor_1", "surprise_used", "surprise_failures",
            "boss_need_recovery", "opening_issued", "supply_issued",
            *(f"type_B_{note}" for note in NOTE_IDS), *(f"type_E_{note}" for note in NOTE_IDS))
        values = []
        for branch in self.branches:
            state = branch.latent
            values.append((state.bonus_budget, state.early_extra_floor or 0,
                state.middle_extra_floor or 0, *state.late_extra_floors,
                state.surprise_used, state.surprise_failures, int(state.boss_need_recovery),
                int(state.opening_issued), int(state.supply_issued),
                *state.type_counts_B, *state.type_counts_E))
        return {"columns": columns, "values": tuple(values),
                "weights": tuple(branch.weight for branch in self.branches),
                "processed_floors": self.completed_battles, "positions_sampled": True}

    def to_tensors(self, *, device="cpu", include_candidates=False):
        """Public observation tokens, optionally all weighted joint candidates.

        token columns = source_id, floor, opening_included, delta13. Pool
        masks distinguish D from the STATIC C; C never shrinks with levels.
        """
        import torch
        tokens = [(SOURCE_IDS[value.source], value.floor, int(value.opening_included),
                   *value.delta) for value in self.observations]
        result = {
            "tokens": torch.tensor(tokens, dtype=torch.long, device=device).reshape(-1, 16),
            "pool_masks": torch.tensor([[note in pool for note in NOTE_IDS]
                for pool in (self.drop_ids, self.preferred_ids)], dtype=torch.bool, device=device),
        }
        if include_candidates:
            table = self.candidate_table()
            result["candidate_state"] = torch.tensor(table["values"], dtype=torch.long, device=device)
            result["candidate_weight"] = torch.tensor(table["weights"], dtype=torch.float64, device=device)
        return result
