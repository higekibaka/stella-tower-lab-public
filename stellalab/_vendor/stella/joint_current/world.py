"""Current-rule joint world over the real R4 potential/public-belief kernel.

Policy surface: JointWorld.new_episode -> JointEpisode.state (JointRoot),
episode.actions / legal_actions(), step(action), score_components, fork_public.
JointRoot.core is the complete immutable R4 PublicState; forwarding properties
also expose its fields to the current public-input encoder. Truth counters and
RNGs live only on the private episode. Note history contains aggregate visible
inventory changes, never the kernel's hidden packet order or sampled budget.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, replace
from fractions import Fraction
from random import Random
from typing import Any, Mapping

from integrated_r3.stella.vendor import stella_sim as sim

from ..note_rules import NoteSetup, TOWER_ELEMENTS
from ..preset_catalogue import validate_catalogue_pools
from ..presets import Preset, canonical_seed
from . import note_kernel as nk
from .contract import NOTE_RULES, POTENTIAL_RULES, require_current, rule_binding
from .loadouts import LOADOUT_PROTOCOL, draw_setup
from .world_aux import ShopGood, actual_event_menu, generate_shelf


Action, ModelGap = sim.Action, sim.ModelGap
ZERO_NOTES = (0,) * 13
TOWERS = tuple(TOWER_ELEMENTS)
CORE_FIELDS = frozenset(item.name for item in fields(sim.PublicState))
PUBLIC_SCHEMA = "joint_current_public_root_v1"


@dataclass(frozen=True)
class CurrentNoteRules:
    """Static catalogue with the current EET/research-conditioned pool API."""
    config: nk.NoteConfig

    def __getattr__(self, name):
        return getattr(self.config.rules, name)

    def drop_pool(self, setup):
        return tuple(nk.NOTE_IDS[index] for index in nk.pools_for(setup, self.config).D)

    def preferred_pool(self, setup):
        return tuple(nk.NOTE_IDS[index] for index in nk.pools_for(setup, self.config).C)


@dataclass(frozen=True)
class JointConfig:
    note_config: nk.NoteConfig = field(default_factory=nk.NoteConfig)

    @property
    def rules(self):
        return CurrentNoteRules(self.note_config)

    @property
    def rules_path(self):
        return self.note_config.rules_path

    def for_tower(self, tower):
        return self

    def event_branches(self, event_id: int, option_id: int, *, coins=None,
                       event_option_cnt: int | None = None):
        """Public exact R4 outcomes plus current note effects, before sampling.

        R4 uses the documented single-game 200/389 marginal for 10502. An
        imported visible EventOptionCnt conditions it to 30/65/100 percent;
        generated roots do not invent an unprovided cross-game counter.
        """
        cost, outcomes = sim.EVENT_DATA[event_id][2][option_id]
        if option_id == 10502 and event_option_cnt is not None:
            success = (Fraction(3, 10), Fraction(13, 20), Fraction(1))[event_option_cnt]
            outcomes = ((success.numerator, success.denominator, 650, "none", "none"),
                        ((1-success).numerator, (1-success).denominator, -200, "none", "none"))
        result = []
        for n, d, delta, rarity, scope in outcomes:
            if not n:
                continue
            branch = {"p": Fraction(n, d), "cost": cost,
                "raw_coin_delta": delta, "coin_delta": delta,
                "rarity": rarity, "scope": scope,
                "note_payment": 5 if option_id == 10301 else 10 if option_id == 10401 else 0,
                "specified_note": 90010 + option_id % 100 if
                    10701 <= option_id <= 10707 or 10801 <= option_id <= 10807 else None,
                "specified_count": (5 if event_id == 107 else 10) if
                    10701 <= option_id <= 10707 or 10801 <= option_id <= 10807 else 0,
                "random_note_count": 10 if option_id in (10808, 11403) else
                    5 if option_id in (10708, 12001, 12702) else 0}
            if option_id == 12002:
                result.extend(({**branch, "p": branch["p"] / 2, "random_note_count": 0},
                               {**branch, "p": branch["p"] / 2, "random_note_count": 5}))
            else:
                result.append(branch)
        return tuple(result)


def resolve_config(value=None) -> JointConfig:
    if value is None:
        return JointConfig()
    if isinstance(value, JointConfig):
        return value
    if isinstance(value, nk.NoteConfig):
        return JointConfig(value)
    return JointConfig(nk.NoteConfig.from_dict(value))


@dataclass(frozen=True, slots=True)
class NoteHistory:
    source: str
    floor: int
    delta: tuple[int, ...]
    reference: int = 0
    observation: Mapping | None = None


@dataclass(frozen=True, slots=True)
class JointRoot:
    core: sim.PublicState
    notes: tuple[int, ...]
    setup: NoteSetup
    original_pools: tuple
    concerto_weight: float
    full_stock: tuple[ShopGood, ...] = ()
    shelf_generation: int = 0
    shelf_cause: str = ""
    event_disabled: tuple[int, ...] = ()
    event_display_order: tuple[int, ...] | None = None
    event_menu_complete: bool = True
    event_option_cnt: int | None = None
    note_history: tuple[NoteHistory, ...] = ()
    binding: Mapping = field(default_factory=rule_binding)
    schema: str = PUBLIC_SCHEMA

    def __getattr__(self, name):
        if name in CORE_FIELDS:
            return getattr(object.__getattribute__(self, "core"), name)
        raise AttributeError(name)

    @property
    def goods(self):
        return tuple(good for good in self.full_stock if not good.purchased)

    @property
    def helpers(self):
        return self.setup.auxiliary_discs

    def to_dict(self):
        return sim.to_jsonable(self)


NotePublicState = PublicState = JointRoot


def state_from_dict(value: Mapping) -> JointRoot:
    require_current(value["binding"])
    core = sim.state_from_dict(dict(value["core"]))
    return JointRoot(core, tuple(value["notes"]), NoteSetup.from_dict(value["setup"]),
        tuple(tuple(row) for row in value["original_pools"]), float(value["concerto_weight"]),
        full_stock=tuple(ShopGood(**good) for good in value["full_stock"]),
        shelf_generation=value["shelf_generation"], shelf_cause=value["shelf_cause"],
        event_disabled=tuple(value["event_disabled"]),
        event_display_order=None if value["event_display_order"] is None else tuple(value["event_display_order"]),
        event_menu_complete=value["event_menu_complete"], event_option_cnt=value["event_option_cnt"],
        note_history=tuple(NoteHistory(row["source"], row["floor"], tuple(row["delta"]),
            row.get("reference", 0), row.get("observation")) for row in value["note_history"]),
        binding=dict(value["binding"]))


def action_key(action: Action) -> str:
    return action.key or sim.action_key(action)


def legal_actions(state: JointRoot, config: JointConfig | None = None) -> tuple[Action, ...]:
    config = resolve_config(config)
    core = state.core
    if core.phase == "SHOP":
        result = []
        for good in state.goods:
            if core.coins < good.price:
                continue
            if good.type == "note":
                if nk.can_buy_note(state.notes, good.note_id, coins=core.coins, actual_price=good.price):
                    result.append(Action("BUY_NOTE", good.sid + 1, good.price, good.note_id,
                                         f"05_NOTE_SID_{good.sid:02d}"))
            else:
                # Keep the R4 potential semantics in index/type; Sid is retained
                # in key and click_semantics, not mistaken for a price tier.
                tier = sim.DRINK_PRICES.index(good.price) + 1
                result.append(Action("BUY", tier, good.price, good.role, f"04_DRINK_SID_{good.sid:02d}"))
        if any(row[3] < 6 for row in core.H):
            price = 0 if core.freeEnhance else sim.PRICES[core.paidIndex]
            if price == 0 or core.coins >= price:
                result.append(Action("ENHANCE", price=price))
        if core.restocks > 0 and core.coins >= 100:
            result.append(Action("RESTOCK", price=100))
        result.append(Action("LEAVE"))
        return tuple(sorted(result, key=action_key))
    if core.phase == "EVENT":
        result = []
        for option in core.eventOptions:
            if option in state.event_disabled:
                continue
            if not option:
                result.append(Action("SKIP_EVENT", type=core.eventId))
                continue
            cost = sim.EVENT_DATA[core.eventId][2][option][0]
            payment = 5 if option == 10301 else 10 if option == 10401 else 0
            if (cost == 0 or core.coins >= cost) and sum(state.notes) >= payment:
                result.append(Action("EVENT_OPTION", option, cost, core.eventId))
        return tuple(sorted(result, key=action_key))
    return sim.legal_actions(core)


def click_semantics(state: JointRoot, action: Action) -> dict:
    """Server identities/current displayed indices, never fixed screen coords."""
    if action.kind == "BUY_NOTE":
        return {"kind": "BUY", "sid": action.index - 1}
    if action.kind == "BUY":
        return {"kind": "BUY", "sid": int(action.key.rsplit("_", 1)[-1])}
    if action.kind == "EVENT_OPTION":
        return {"kind": "SELECT_EVENT", "option_id": action.index,
                "display_index": None if state.event_display_order is None
                    else state.event_display_order.index(action.index)}
    if action.kind == "SELECT":
        return {"kind": "SELECT", "index": action.index - 1}
    return {"kind": "CLOSE_EVENT" if action.kind == "SKIP_EVENT" else action.kind}


def score_components(state: JointRoot, config: JointConfig | None = None) -> dict:
    config = resolve_config(config)
    note = nk.score_notes(state.notes, config.rules, state.setup)
    potential = sim.score(state.core)
    levels = note["concerto_level_sum"]
    return {"potential_effective": potential, "note_build": note["note_build"],
            "concerto_build": note["concerto_build"], "concerto_level_sum": levels,
            "concerto_weight": state.concerto_weight,
            "joint_reward": potential + state.concerto_weight * levels}


def score(state: JointRoot, config: JointConfig | None = None) -> float:
    return float(score_components(state, config)["joint_reward"])


class JointEpisode:
    def __init__(self, preset: Preset, seed: int, setup: NoteSetup,
                 config: JointConfig | None = None, *, concerto_weight: float = 2.0):
        validate_catalogue_pools(preset.pools)
        if not 0 <= concerto_weight <= 5:
            raise ValueError("Current joint lambda is in [0,5]")
        self.preset, self.config, self.steps = preset, resolve_config(config), 0
        self._rng = Random(int(seed))
        self._note_rng = Random(canonical_seed("joint_current_notes", int(seed)))
        notes, self._note_latent = nk.initial(setup, self.config.note_config, self._note_rng)
        supply = self.config.rules.auxiliary_supply(setup) if setup.initial_notes is None else setup.initial_notes
        opening = tuple(value - initial for value, initial in zip(notes, supply))
        self.state = JointRoot(sim.initial_from_pools(preset.pools), notes, setup,
            preset.pools, float(concerto_weight), note_history=(
                NoteHistory("supply", 0, tuple(supply)),))
        # The first public inventory difference includes opening + floor1.
        # Do not expose the private decomposition as two observed rewards.
        self._opening_observation_pending = opening
        self._latent = sim.sample_latent(self.state.core, self._rng)
        self._belief_cache = None
        self._drain_forced()

    @property
    def actions(self):
        return legal_actions(self.state, self.config)

    def legal_actions(self):
        return self.actions

    @property
    def done(self):
        return self.state.phase == "END"

    @property
    def score(self):
        return score(self.state, self.config)

    @property
    def terminal_score(self):
        return self.score

    @property
    def score_components(self):
        return score_components(self.state, self.config)

    @property
    def public_history(self):
        return self.state.note_history

    @property
    def public_belief(self):
        from .note_belief import PublicNoteBelief
        if self._belief_cache is None:
            self._belief_cache = PublicNoteBelief.from_public(self.state, self.config.note_config)
        return self._belief_cache

    def _record(self, source, notes, *, floor=None, reference=0, observation=None, extra_delta=None):
        delta = tuple(new - old for new, old in zip(notes, self.state.notes))
        if extra_delta is not None:
            delta = tuple(value + extra for value, extra in zip(delta, extra_delta))
        item = NoteHistory(source, self.state.floor if floor is None else floor,
                           delta, reference, observation)
        self.state = replace(self.state, notes=tuple(notes),
                             note_history=(*self.state.note_history, item))
        if self._belief_cache is not None:
            self._belief_cache = self._belief_cache.observe(item)

    def _core_step(self, action):
        before = self.state.core
        transition = sim.step(before, action, self._rng, self._latent,
                              collapse_forced=False, validate_action=False)
        self._latent = transition.latent
        self.state = replace(self.state, core=transition.state)
        if action.kind == "ADVANCE":
            for kind, floor, _arg in sim.ROUTE[before.node - 1:transition.state.node - 1]:
                if kind == "BATTLE":
                    notes, self._note_latent, _private = nk.battle(
                        self.state.notes, self._note_latent, floor, self.state.setup,
                        self.config.note_config, self._note_rng)
                    # Package order, hidden surprise flags and boss draw stay
                    # private. The public posterior sees this whole vector.
                    pending = self._opening_observation_pending if floor == 1 else None
                    self._record("opening_battle" if pending is not None else "battle",
                                 notes, floor=floor, observation={"complete": True}, extra_delta=pending)
                    if pending is not None:
                        self._opening_observation_pending = None
        elif action.kind == "GENERATE_EVENT":
            options, ordered = actual_event_menu(self.state.eventId, self._note_rng)
            self.state = replace(self.state, core=replace(self.state.core, eventOptions=options),
                event_disabled=(), event_display_order=ordered,
                event_menu_complete=self.state.eventId not in (114, 115, 116), event_option_cnt=None)

    def _shelf(self, *, cause, restocks_before):
        pool = tuple(nk.NOTE_IDS[index] for index in nk.pools_for(self.state.setup, self.config.note_config).D)
        generation = self.state.shelf_generation + 1
        core, goods = generate_shelf(self.state.core, pool, self._note_rng,
            generation=generation, cause=cause, restocks_before=restocks_before)
        if core.shopOrdinal == 4:
            core = replace(core, shopReturnPhase="END")
        self.state = replace(self.state, core=core, full_stock=goods,
                             shelf_generation=generation, shelf_cause=cause)

    def _drain_forced(self):
        while self.state.phase in sim.FORCED_PHASES:
            if self.state.phase == "SHOP_UNSEEN":
                self._shelf(cause="INITIAL", restocks_before=self.state.restocks)
            else:
                self._core_step(sim.FORCED_ACTIONS[self.state.phase])

    def _buy(self, action):
        sid = (action.index - 1 if action.kind == "BUY_NOTE"
               else int(action.key.rsplit("_", 1)[-1]))
        good = next(item for item in self.state.goods if item.sid == sid)
        if good.type == "note":
            self.state = replace(self.state, core=replace(self.state.core, coins=self.state.coins-good.price))
            notes, _private = nk.apply_gain(self.state.notes, good.note_id, good.quantity)
            self._record("buy", notes, reference=good.sid,
                         observation={"note_id": good.note_id, "quantity": good.quantity,
                                      "generation": good.generation, "complete": True})
        else:
            self._core_step(Action("BUY", action.index, action.price, action.type))
        self.state = replace(self.state, full_stock=tuple(
            replace(item, purchased=True) if item.sid == sid else item for item in self.state.full_stock))

    def _event(self, action):
        event, option = self.state.eventId, action.index
        if action.kind == "EVENT_OPTION" and event in (114, 115, 116) and option != event*100+3:
            self.state = replace(self.state, event_disabled=tuple(sorted((*self.state.event_disabled, option))))
            return
        before = self.state
        if action.kind == "SKIP_EVENT":
            self._core_step(action)
        else:
            # Reuse the complete R4 event outcome table, extended only with
            # actual current note effects and the visible counter when given.
            branches = self.config.event_branches(event, option, coins=before.coins,
                                                  event_option_cnt=before.event_option_cnt)
            branch = branches[sim._weighted_fraction(self._rng, tuple(row["p"] for row in branches))]
            core = replace(before.core, phase="ADVANCE", eventId=0, eventOptions=(),
                           coins=before.coins + branch["coin_delta"])
            if branch["rarity"] != "none":
                scope = branch["scope"]
                source = (sim.Source(branch["rarity"], "bound", 2+self._rng.randrange(2))
                          if scope == "support_random" else
                          sim.Source(branch["rarity"], "main" if scope == "main" else "any"))
                core = replace(core, phase="DRAW", source=source)
            self.state = replace(self.state, core=core)
            if branch["note_payment"]:
                notes, _private = nk.spend(self.state.notes, branch["note_payment"], self._note_rng)
                self._record("event_payment", notes, reference=option,
                             observation={"count": branch["note_payment"], "complete": True})
            if branch["specified_count"]:
                notes, _private = nk.apply_gain(self.state.notes, branch["specified_note"], branch["specified_count"])
                self._record("event_specified", notes, reference=option,
                    observation={"note_id": branch["specified_note"], "count": branch["specified_count"], "complete": True})
            if branch["random_note_count"]:
                count = branch["random_note_count"]
                notes, self._note_latent, _private = nk.random_gain(self.state.notes, count,
                    self.state.setup, self.config.note_config, self._note_rng, latent=self._note_latent)
                self._record("event_random", notes, reference=option,
                             observation={"count": count, "complete": True})
        self.state = replace(self.state, event_disabled=(), event_display_order=None,
                             event_menu_complete=True, event_option_cnt=None)

    def observe_event_menu(self, ordered_option_ids, *, failed_indexes=(), event_option_cnt=None):
        """Import a real shown menu; wrong answers never become enabled again."""
        ordered = tuple(ordered_option_ids)
        disabled = tuple(ordered[index] for index in failed_indexes)
        core = sim.visible_event(self.state.core, self.state.eventId, ordered)
        self.state = replace(self.state, core=core, event_disabled=disabled,
            event_display_order=ordered, event_menu_complete=True, event_option_cnt=event_option_cnt)

    def step(self, action: Action) -> float:
        if action not in self.actions:
            raise ValueError("Action is not legal in the current joint public state")
        before = self.score
        if action.kind in ("EVENT_OPTION", "SKIP_EVENT"):
            self._event(action)
        elif action.kind in ("BUY", "BUY_NOTE"):
            self._buy(action)
        elif action.kind == "RESTOCK":
            remaining = self.state.restocks
            self.state = replace(self.state, core=replace(self.state.core,
                coins=self.state.coins-100, restocks=remaining-1))
            self._shelf(cause="RESTOCK", restocks_before=remaining)
        else:
            self._core_step(action)
        self._drain_forced()
        self.steps += 1
        return self.score - before

    def clone(self):
        return deepcopy(self)

    def public_record(self):
        return {"binding": dict(self.state.binding), "state": self.state.to_dict(),
                "preset": self.preset.to_dict(), "actions": [asdict(a) for a in self.actions],
                "score_components": self.score_components, "steps": self.steps}

    def fork_public(self, seed, belief=None):
        """Resample hidden state from the *public* history, never private truth."""
        posterior = self.public_belief if belief is None else belief
        return self.from_public(self.state, self.preset, seed, config=self.config,
                                steps=self.steps, belief=posterior)

    @classmethod
    def from_public(cls, state, preset, seed, *, config=None, steps=0, belief=None):
        from .note_belief import PublicNoteBelief
        config = resolve_config(config)
        require_current(state.binding)
        validate_catalogue_pools(preset.pools)
        if preset.pools != state.original_pools:
            raise ValueError("Public root and complete original preset differ")
        posterior = PublicNoteBelief.from_public(state, config.note_config) if belief is None else belief
        rng = Random(canonical_seed("joint_current_posterior", seed))
        note_latent = posterior.sample_hidden(rng)
        result = cls.__new__(cls)
        result.preset, result.config, result.steps = preset, config, steps
        result.state = state
        result._latent = sim.sample_latent(state.core, rng)
        result._note_latent = note_latent
        result._opening_observation_pending = None
        result._rng = Random(canonical_seed("joint_current_continuation_core", seed))
        result._note_rng = Random(canonical_seed("joint_current_continuation_notes", seed))
        result._belief_cache = posterior
        return result


class JointWorld:
    def __init__(self, config=None):
        self.config = resolve_config(config)
        self.bindings = rule_binding()
        self.enhancement_prices = sim.PRICES
        self._public_belief_cache = None

    def new_episode(self, preset, seed, tower=None, setup=None, concerto_weight=2.0):
        if isinstance(setup, Mapping):
            setup = NoteSetup.from_dict(setup)
        if tower is None:
            tower = setup.tower if setup is not None else Random(canonical_seed("joint_current_tower", seed)).choice(TOWERS)
        if setup is None:
            setup = draw_setup(canonical_seed("joint_current_loadout", seed),
                               tower=tower, rules=self.config.rules)
            # This entry point has no controlled character unless supplied in the setup.
            setup = replace(setup, lead_element=None)
        elif setup.tower != tower:
            setup = replace(setup, tower=tower)
        return JointEpisode(preset, seed, setup, self.config, concerto_weight=concerto_weight)

    def legal_actions(self, state):
        return legal_actions(state, self.config)

    def public_belief(self, state):
        from .note_belief import PublicNoteBelief
        if self._public_belief_cache is None or self._public_belief_cache[0] is not state:
            self._public_belief_cache = (state, PublicNoteBelief.from_public(state, self.config.note_config))
        return self._public_belief_cache[1]

    def from_public(self, state, seed, *, preset, steps=0, posterior=None):
        belief = self.public_belief(state) if posterior is None else posterior
        return JointEpisode.from_public(state, preset, seed, config=self.config, steps=steps, belief=belief)

    def branch(self, state, history, preset, action, seed, posterior=None, *, steps=0):
        if history is not None:
            state = replace(state, note_history=tuple(history))
        episode = self.from_public(state, seed, preset=preset, steps=steps, posterior=posterior)
        episode.step(action)
        return episode

    def score(self, state):
        return score(state, self.config)

    def score_components(self, state):
        return score_components(state, self.config)

    def concerto_level_sum(self, state):
        return self.score_components(state)["concerto_level_sum"]

    def resolved_configuration(self):
        return {**rule_binding(), "note_config": self.config.note_config.to_dict(),
                "loadout": LOADOUT_PROTOCOL,
                "random_loss_rule": "actual_signed_delta_R4"}


def new_episode(preset, seed, **kwargs):
    return JointWorld().new_episode(preset, seed, **kwargs)


initial = new_episode
