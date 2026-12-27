"""Current public roots and full R4 menus for the modular joint critic.

This schema has its own complete joint-posterior path. It never manufactures
the historical V3 vector61. Public history remains on the root for replay;
neural inputs retain every compatible 36-field candidate and its probability.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from functools import cached_property
from typing import Any
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor

from integrated_r3.stella import features as pure_features_module
from integrated_r3.stella.value_architecture_features import prepare_features
from integrated_r3.stella.vendor import stella_sim as pure_sim

from ..note_rules import NOTE_INDEX, TOWER_ELEMENTS
from .contract import NOTE_RULES, POTENTIAL_RULES, input_binding, require_current


INPUT_SCHEMA = "joint_current_typed_public_inputs_v1"
POSTERIOR_SCHEMA = "joint_current_full_correlated_candidates_v1"
ACTION_KINDS = (*pure_features_module.KINDS, "BUY_NOTE")
PHASES = pure_features_module.PHASES
RETURNS = pure_features_module.RETURNS
TOWER_PAIRS = tuple(TOWER_ELEMENTS.values())
OPTION_IDS = (0, *sorted({oid for data in pure_sim.EVENT_DATA.values() for oid in data[2] if oid}))
CONTROL_DIM = len(PHASES) + len(RETURNS) + 22 + 14
_ACTION_PAD = (0, -1, -1, -1, 0, -1, 0, 0)
PURE_MENU_ACTION_FIELDS = frozenset(("action", "action_role", "reward", "terminal", "mask", "raw_public"))
_JOINT_MENU_FILLS = {"joint_to_pure": -1, "joint_immediate": 0, "joint_terminal": 0}


def canonical_note_ids(tower: str) -> tuple[int, ...]:
    offset = TOWER_PAIRS.index(TOWER_ELEMENTS[tower])
    pairs = TOWER_PAIRS[offset:] + TOWER_PAIRS[:offset]
    return tuple(range(90011, 90018)) + tuple(note for pair in pairs for note in pair)


def project_pure_state(state):
    """Reuse the current world's immutable R4 core; adapt other public records."""
    from .world import JointRoot as WorldRoot
    if type(state) is WorldRoot:
        if state.core.model != POTENTIAL_RULES:
            raise ValueError("Current joint inputs require an R4 public state, not a V3 replay")
        return state.core
    data = {field.name: getattr(state, field.name) for field in fields(pure_sim.PublicState)}
    if data["model"] != POTENTIAL_RULES:
        raise ValueError("Current joint inputs require an R4 public state, not a V3 replay")
    if state.source is not None:
        data["source"] = pure_sim.Source(**{
            field.name: getattr(state.source, field.name) for field in fields(pure_sim.Source)})
    return pure_sim.PublicState(**data)


def potential_action_key(state, action):
    """Effect identity including price and the complete ordered swap-removal."""
    kind = action.kind
    if kind not in pure_features_module.KINDS:
        return None
    if kind == "SELECT":
        new, role, quality, target, old, shown, pool_index = state.offer[action.index - 1]
        remainder = ()
        if new:
            pool = list(state.pools[2 * (role - 1) + quality - 1])
            pool[pool_index - 1] = pool[-1]
            pool.pop()
            remainder = tuple(pool)
        return kind, action.price, bool(new), role, quality, target, old, shown, remainder
    if kind == "BUY":
        return kind, action.type, action.price
    if kind in ("EVENT_OPTION", "SKIP_EVENT"):
        return kind, state.eventId, action.index if kind == "EVENT_OPTION" else 0, action.price
    return kind, action.price


@dataclass(frozen=True)
class StateBatch:
    notes: Tensor                 # [B,13], untruncated stock; missing entries store 0
    note_known: Tensor            # [B,13], known 0 and unknown are different
    drop_mask: Tensor             # [B,13], static current D
    concertos: Tensor             # [B,6,5,13], complete per-level per-type needs
    concerto_present: Tensor      # [B,6], fixed held bindings, duplicates retained
    goods: Tensor                 # [B,8,6]: kind,note,qty,base quote,actual quote,role
    good_mask: Tensor             # [B,8], currently available goods
    menu: Tensor                  # [B,5,3]: present,option ID,enabled
    control: Tensor               # [B,CONTROL_DIM], public resources/route one-hots
    posterior_candidates: Tensor  # [B,K,36], EVERY jointly compatible candidate
    posterior_weights: Tensor     # [B,K], posterior mass, not an independent sample
    posterior_candidate_mask: Tensor  # [B,K], candidate padding
    observation: Tensor | None    # [B,D], omitted when every joint field is disabled

    def to(self, device):
        device = torch.device(device)
        if self.notes.device == device:
            return self
        return replace(self, **{field.name: value.to(device, non_blocking=device.type == "cuda")
                               if value is not None else None
                               for field in fields(self) for value in (getattr(self, field.name),)})


@dataclass(frozen=True)
class ActionBatch:
    raw: Tensor                   # [B,J,8], kind/card/good/option/quote/note/gain/spend
    runtime_aux: Tensor           # [B,J,4], random gain, spend, E[coin delta], random notes
    legal_mask: Tensor            # [B,J], complete semantic legal set

    def to(self, device):
        device = torch.device(device)
        if self.raw.device == device:
            return self
        return replace(self, **{field.name: getattr(self, field.name).to(device, non_blocking=device.type == "cuda")
                               for field in fields(self)})


@dataclass(frozen=True)
class JointRoot:
    state: StateBatch
    actions: ActionBatch
    sim_actions: tuple
    aliases: tuple
    semantic_keys: tuple
    public_state: Any
    config: Any
    belief: Any
    public_history: tuple
    observation_features: dict
    binding: dict

    @property
    def action_count(self):
        return len(self.sim_actions)

    def action_for(self, index):
        return self.sim_actions[index]

    def action_index(self, action):
        return next(index for index, aliases in enumerate(self.aliases) if action in aliases)

    @cached_property
    def public_inputs(self):
        """Parameter-free CPU packet: reused across optimizer steps safely."""
        return _prepare_cpu_rows((self.to("cpu"),))

    @cached_property
    def _public_inputs_with_raw(self):
        return _prepare_cpu_rows((self.to("cpu"),), include_raw_public=True)

    def _input_packet(self, include_raw_public):
        return self._public_inputs_with_raw if include_raw_public else self.public_inputs

    def to(self, device):
        if self.state.notes.device == torch.device(device):
            return self
        return replace(self, state=self.state.to(device), actions=self.actions.to(device),
                       observation_features={key: value.to(device) for key, value in self.observation_features.items()})


@dataclass(frozen=True)
class JointBatch:
    state: StateBatch
    actions: ActionBatch
    roots: tuple[JointRoot, ...]

    @property
    def action_counts(self):
        return tuple(root.action_count for root in self.roots)


def _rules(config):
    return config.rules


def _catalogue(state, config, coordinates):
    slots = []
    rules = _rules(config)
    for disc in state.setup.main_disc_ids:
        groups = tuple(rules.discs[disc]["secondary_group_ids"])
        for group in (*groups, *(0 for _ in range(2 - len(groups)))):
            needs = np.zeros((5, 13), dtype=np.int64)
            if group:
                for row in rules.secondary_by_group[group]:
                    for note, count in row["need"].items():
                        needs[int(row["level"]) - 1, coordinates[int(note)]] = int(count)
            slots.append((bool(group), needs))
    return np.stack([slot[1] for slot in slots]), tuple(slot[0] for slot in slots)


def _control(state, belief):
    out = [float(state.phase == phase) for phase in PHASES]
    out += [float(state.shopReturnPhase == phase) for phase in RETURNS]
    out += [state.node / 46, state.floor / 20, state.shopOrdinal / 4,
            state.coins / 2000, np.sign(state.coins) * np.log1p(abs(state.coins)) / 10,
            float(state.freeEnhance), state.paidIndex / 6, state.restocks / 2,
            float(state.firstInitial), float(state.P), float(state.Q), state.h / 10,
            state.k / 4, state.eventId != 0,
            float(state.source is not None and state.source.returnPhase == "SHOP"),
            float(state.source is not None and state.source.returnPhase == "END"),
            float(state.source is not None and state.source.rerollAllowed),
            float(state.shelf_cause == "RESTOCK"), state.shelf_generation / 6,
            float(state.event_menu_complete),
            0. if state.event_option_cnt is None else state.event_option_cnt / 2,
            float(state.event_option_cnt is not None)]
    from .note_kernel import BATTLE_FLOORS
    out += [float(floor in belief.completed_battles) for floor in BATTLE_FLOORS]
    return out


def _good_slot(state, action):
    from .world import click_semantics
    sid = click_semantics(state, action)["sid"]
    return next(index for index, good in enumerate(state.full_stock) if good.sid == sid)


def semantic_action_key(state, action, coordinate=None):
    if action.kind == "BUY_NOTE":
        good = state.full_stock[_good_slot(state, action)]
        return action.kind, good.note_id, good.quantity, good.price
    return potential_action_key(state, action)


def _event_branches(state, action, config):
    if action.kind != "EVENT_OPTION":
        return ()
    if state.eventId in (114, 115, 116) and action.index != state.eventId * 100 + 3:
        return ()
    # This is the current world's public branch table, never a sampled outcome.
    return tuple(config.event_branches(state.eventId, action.index, coins=state.coins,
                                      event_option_cnt=state.event_option_cnt))


def _event_numbers(branches):
    """Exact deterministic component plus explicitly random public effects."""
    if not branches:
        return 0, 0, 0, (0., 0., 0., 0.)
    branches = tuple(row for row in branches if row["p"] > 0)
    transfers = {(row.get("specified_note", 0), row.get("specified_count", 0)) for row in branches}
    note, count = next(iter(transfers)) if len(transfers) == 1 else (0, 0)
    random_gain = sum(float(row["p"]) * row.get("random_note_count", 0) for row in branches)
    spend = max(row.get("note_payment", 0) for row in branches)
    coin = sum(float(row["p"]) * row.get("coin_delta", row.get("coins", 0)) for row in branches)
    random = bool(random_gain or spend or len(transfers) != 1)
    return note, count, spend, (random_gain, float(spend), coin, float(random))


def _observation_features(state, observation=None, device="cpu"):
    # The registry owns dimensions and disabled/unknown semantics.  This hook
    # is shared by the imported pure module and the current joint encoder.
    if observation is None or not observation.get("enabled_fields"):
        return {}
    from .observation_inputs import observation_registry, prepare_observation_inputs
    enabled = set(observation["enabled_fields"])
    active = {field["storage"] for field in observation_registry()["fields"] if field["id"] in enabled}
    packet = prepare_observation_inputs(state, observation, device=device)
    names = {"observation_global": "pure_global", "observation_role": "pure_roles",
             "observation_joint": "joint_notes"}
    return {key: value for key, value in packet.items() if names[key] in active}


def encode_root(source, belief=None, *, config=None, actions=None, observation=None, device="cpu"):
    """Encode an actual current episode/public state without reading latents."""
    from . import world as current_world
    if isinstance(source, JointRoot):
        return source.to(device)
    if hasattr(source, "state"):
        config = source.config if config is None else config
        actions = source.actions if actions is None else actions
        state = source.state
    else:
        state = source
    project_pure_state(state)
    if config is None:
        config = current_world.resolve_config()
    if hasattr(config, "for_tower"):
        config = config.for_tower(state.setup.tower)
    actions = tuple(current_world.legal_actions(state, config) if actions is None else actions)
    coordinates = {note: index for index, note in enumerate(canonical_note_ids(state.setup.tower))}
    from .note_kernel import pools_for
    pools = pools_for(state.setup, config.note_config)
    if belief is None:
        from .note_belief import PublicNoteBelief
        observations = tuple(replace(item, source="supply")
                             if item.source == "initial_supply" else item for item in state.note_history)
        belief = PublicNoteBelief.from_history(tuple(90011 + note for note in pools.D),
            tuple(90011 + note for note in pools.C), observations)
    # Current executor identities are retained, including identical goods at
    # different Sids. The pure prior is still matched by transition semantics.
    semantic = actions
    keys = tuple(semantic_action_key(state, action) for action in semantic)
    aliases = tuple((action,) for action in semantic)
    ids = canonical_note_ids(state.setup.tower)
    public_notes = tuple(state.notes[NOTE_INDEX[note]] for note in ids)
    notes = tuple(0 if value is None else value for value in public_notes)
    concertos, present = _catalogue(state, config, coordinates)
    goods = [[0, -1, 0, 0, 0, 0] for _ in range(8)]
    good_mask = [False] * 8
    for index, good in enumerate(state.full_stock):
        goods[index] = [3 if good.type == "note" else good.role,
                        coordinates[good.note_id] if good.type == "note" else -1,
                        good.quantity, good.base_price, good.price, good.role]
        good_mask[index] = not getattr(good, "purchased", False)
    menu = [[0, 0, 0] for _ in range(5)]
    enabled = {action.index if action.kind == "EVENT_OPTION" else 0 for action in semantic
               if action.kind in ("EVENT_OPTION", "SKIP_EVENT")}
    for index, option in enumerate(state.eventOptions):
        menu[index] = [1, option, option in enabled]
    obs = _observation_features(state, observation, device)
    table = belief.candidate_table()
    candidates = torch.tensor(table["values"], dtype=torch.long, device=device).reshape(1, -1, 36)
    order = torch.tensor([note - 90011 for note in ids], device=device)
    candidates = torch.cat((candidates[..., :10], candidates[..., 10:23].index_select(-1, order),
                            candidates[..., 23:36].index_select(-1, order)), -1)
    candidate_weights = torch.tensor([table["weights"]], dtype=torch.float64, device=device)
    typed = StateBatch(
        notes=torch.tensor([notes], dtype=torch.long, device=device),
        note_known=torch.tensor([[value is not None for value in public_notes]], device=device),
        drop_mask=torch.tensor([[note - 90011 in pools.D for note in ids]], device=device),
        concertos=torch.as_tensor(concertos, dtype=torch.long, device=device)[None],
        concerto_present=torch.tensor([present], device=device),
        goods=torch.tensor([goods], dtype=torch.long, device=device),
        good_mask=torch.tensor([good_mask], device=device),
        menu=torch.tensor([menu], dtype=torch.long, device=device),
        control=torch.tensor([_control(state, belief)], dtype=torch.float32, device=device),
        posterior_candidates=candidates, posterior_weights=candidate_weights,
        posterior_candidate_mask=torch.ones_like(candidate_weights, dtype=torch.bool),
        observation=obs.get("observation_joint"))
    rows, auxiliaries = [], []
    for action in semantic:
        card = action.index - 1 if action.kind == "SELECT" else -1
        good = _good_slot(state, action) if action.kind in ("BUY", "BUY_NOTE") else -1
        option = action.index if action.kind == "EVENT_OPTION" else 0 if action.kind == "SKIP_EVENT" else -1
        note, gain, spend, aux = _event_numbers(_event_branches(state, action, config))
        if action.kind == "BUY_NOTE":
            item = state.full_stock[good]
            note, gain = item.note_id, item.quantity
        rows.append((ACTION_KINDS.index(action.kind), card, good, option, action.price,
                     coordinates[note] if note else -1, gain, spend))
        auxiliaries.append(aux)
    action_batch = ActionBatch(torch.tensor(rows, dtype=torch.long, device=device).reshape(1, len(rows), 8),
        torch.tensor(auxiliaries, dtype=torch.float32, device=device).reshape(1, len(rows), 4),
        torch.ones((1, len(rows)), dtype=torch.bool, device=device))
    return JointRoot(typed, action_batch, semantic, aliases, keys, state, config, belief,
                     state.note_history, obs, {**input_binding(), "input_schema": INPUT_SCHEMA,
                                    "posterior_schema": POSTERIOR_SCHEMA})


_POSTERIOR_FIELDS = ("posterior_candidates", "posterior_weights", "posterior_candidate_mask")
_LEDGER_FIELDS = ("notes", "note_known", "concertos", "concerto_present")
_CONCERTO_LEVELS = np.arange(1, 6, dtype=np.int64)


def _batch_padded_rows(rows, width, *, fill=0):
    if all(value.shape[1] == width for value in rows):
        return rows[0] if len(rows) == 1 else torch.cat(rows)
    # A single output allocation avoids a pad operation and temporary tensor
    # for every short menu or posterior, followed by another full copy.
    first = rows[0].detach().numpy()
    padded = np.empty((len(rows), width, *first.shape[2:]), dtype=first.dtype)
    padded[...] = fill
    for target, value in zip(padded, rows):
        source = value.detach().numpy()[0]
        target[:len(source)] = source
    return torch.from_numpy(padded)


def _batch_optional(rows):
    example = next((value for value in rows if value is not None), None)
    if example is None:
        return None
    if len(rows) == 1:
        return example
    zero = torch.zeros_like(example)
    return torch.cat([value if value is not None else zero for value in rows])


def batch_roots(roots: Sequence[JointRoot], *, device="cpu"):
    # PublicRootCache and PreparedInputBank retain these original CPU rows.
    roots = tuple(root if root.state.notes.device.type == "cpu" else root.to("cpu") for root in roots)
    if len(roots) == 1 and roots[0].action_count:
        return JointBatch(roots[0].state.to(device), roots[0].actions.to(device), roots)
    width = max(1, max(root.action_count for root in roots))
    candidates = max(root.state.posterior_candidates.shape[1] for root in roots)
    values = {}
    for field in fields(StateBatch):
        rows = [getattr(root.state, field.name) for root in roots]
        if field.name == "observation":
            values[field.name] = _batch_optional(rows)
        elif field.name in _POSTERIOR_FIELDS:
            values[field.name] = _batch_padded_rows(rows, candidates)
        else:
            values[field.name] = torch.cat(rows)
    return JointBatch(StateBatch(**values).to(device), _batch_actions(roots, width, device), roots)


def _batch_actions(roots, width, device):
    actions = [root.actions for root in roots]
    raw = _batch_padded_rows([action.raw for action in actions], width, fill=_ACTION_PAD)
    aux = _batch_padded_rows([action.runtime_aux for action in actions], width)
    mask = _batch_padded_rows([action.legal_mask for action in actions], width)
    return ActionBatch(raw, aux, mask).to(device)


def _advance_can_drop_notes(state):
    for kind, _floor, _value in pure_sim.ROUTE[state.node - 1:]:
        if kind == "BATTLE":
            return True
        if kind in ("DRAW", "EVENT", "SHOP"):
            return False
    return False


def concerto_levels(notes, requirements, present, known=None):
    """Full catalogue conjunction; supports arbitrary per-type thresholds."""
    required = requirements > 0
    passed = ((notes[..., None, None, :] >= requirements) | ~required).all(-1)
    levels = torch.arange(1, 6, device=notes.device)
    return (passed * levels).amax(-1) * present


def _cpu_joint_immediate(state, actions, potential, unknown_drop, terminal):
    mask = actions.legal_mask.numpy()
    unknown = (unknown_drop | actions.runtime_aux.numpy()[..., 3].astype(bool)
               | ~state.note_known.numpy().all(-1, keepdims=True))
    raw = actions.raw.numpy()
    note, gain = raw[..., 5], raw[..., 6]
    delta = np.zeros(mask.shape, dtype=np.float32)
    delta[mask & unknown] = np.nan
    rows, columns = np.nonzero(mask & ~unknown & (note >= 0) & (gain != 0))
    if rows.size:
        # Actions without a deterministic inventory change already have zero
        # immediate delta. Recompute the ledger only for the affected actions.
        stock = state.notes.numpy()[rows]
        requirements = state.concertos.numpy()[rows]
        absent = requirements <= 0
        present = state.concerto_present.numpy()[rows]

        def total():
            passed = ((stock[:, None, None, :] >= requirements) | absent).all(-1)
            return ((passed * _CONCERTO_LEVELS).max(-1) * present).sum(-1)

        before = total()
        stock[np.arange(rows.size), note[rows, columns]] += gain[rows, columns]
        delta[rows, columns] = total() - before
    return torch.from_numpy(np.stack((potential, delta), -1)), torch.from_numpy(terminal & mask)


@torch.no_grad()
def joint_immediate_components(roots, state, actions, *, pure_states=None):
    mask = actions.legal_mask
    potential = np.zeros(tuple(mask.shape), dtype=np.float32)
    unknown_drop = np.zeros(tuple(mask.shape), dtype=bool)
    terminal = np.zeros(tuple(mask.shape), dtype=bool)
    if pure_states is None:
        pure_states = (root.public_state for root in roots)
    for row, (root, public) in enumerate(zip(roots, pure_states)):
        can_drop = None
        for column, action in enumerate(root.sim_actions):
            return_phase, advances = None, False
            if action.kind == "SELECT":
                offer = public.offer[action.index - 1]
                potential[row, column] = min(offer[3], offer[5]) - min(offer[3], offer[4])
                return_phase = public.source.returnPhase
                advances = return_phase == "ADVANCE"
            elif action.kind == "LEAVE":
                return_phase = public.shopReturnPhase
                advances = return_phase == "ADVANCE"
            elif action.kind in ("ADVANCE", "CONFIRM_CORE", "SKIP_EVENT"):
                return_phase, advances = "ADVANCE", True
            elif action.kind == "EVENT_OPTION":
                branches = _event_branches(root.public_state, action, root.config)
                advances = any(branch["rarity"] == "none" for branch in branches if branch["p"] > 0)
            if advances:
                if can_drop is None:
                    can_drop = _advance_can_drop_notes(public)
                unknown_drop[row, column] = can_drop
            terminal[row, column] = return_phase == "END" or (
                return_phase == "ADVANCE" and public.node > len(pure_sim.ROUTE))
    device = mask.device
    if device.type == "cpu":
        return _cpu_joint_immediate(state, actions, potential, unknown_drop, terminal)
    before = concerto_levels(state.notes, state.concertos, state.concerto_present).sum(-1)
    post = state.notes[:, None, :].expand(-1, mask.shape[1], -1).clone()
    note, gain = actions.raw[..., 5], actions.raw[..., 6]
    post.scatter_add_(-1, note.clamp_min(0).unsqueeze(-1), (gain * (note >= 0)).unsqueeze(-1))
    after = concerto_levels(post, state.concertos[:, None], state.concerto_present[:, None]).sum(-1)
    unknown = (torch.as_tensor(unknown_drop, device=device) | actions.runtime_aux[..., 3].bool()
               | ~state.note_known.all(-1, keepdim=True))
    delta = (after - before[:, None]).float().masked_fill(unknown, torch.nan).masked_fill(~mask, 0.)
    return (torch.stack((torch.as_tensor(potential, device=device), delta), -1),
            torch.as_tensor(terminal, device=device) & mask)


def _public_root(source, world, device):
    if isinstance(source, JointRoot):
        return source.to(device)
    if isinstance(source, Mapping):
        # Current frozen records carry their binding.  Old labels cannot be
        # promoted to the current world by simply deserializing their state.
        require_current(source.get("binding", {}))
        if source["binding"].get("observation_schema_sha256") != input_binding()["observation_schema_sha256"]:
            raise ValueError("Current public record observation schema differs")
        from .world import state_from_dict
        state = state_from_dict(source["state"])
        actions = tuple(pure_sim.Action(**value) for value in source["actions"])
        return encode_root(state, config=world.config, actions=actions,
                           observation=source.get("observation"), device=device)
    return encode_root(source, config=world.config, device=device)


@torch.no_grad()
def _prepare_cpu_rows(roots, *, include_raw_public=False):
    return collate_uncached_joint_roots(roots, device="cpu", include_raw_public=include_raw_public)


def _copy_compact_fields(values, device):
    # The fields are 8-, 4- or 1-byte scalars. Descending element size
    # keeps each slice aligned for its own dtype without any padding.
    keys = sorted(values, key=lambda key: values[key].element_size(), reverse=True)
    blocks = [values[key].reshape(-1).view(torch.uint8) for key in keys]
    packed = torch.cat(blocks).to(device, non_blocking=True)
    result, offset = {}, 0
    for key, block in zip(keys, blocks):
        value = values[key]
        result[key] = packed.narrow(0, offset, block.numel()).view(value.dtype).reshape(value.shape)
        offset += block.numel()
    return result


def _transfer_live_batch(joint, extra, device):
    if device.type == "cpu":
        return joint.state, joint.actions, extra
    state, actions = vars(joint.state), vars(joint.actions)
    values = {**state, **actions, **extra}
    if device.type == "cuda":
        # The large tables already have contiguous host storage. Copy them
        # directly and send the numerous small fields in one asynchronous slab.
        compact = {key: value for key, value in values.items()
                   if value is not None and key not in ("concertos", "posterior_candidates")}
        moved = _copy_compact_fields(compact, device)
        for key in values.keys() - compact.keys():
            value = values[key]
            moved[key] = None if value is None else value.to(device, non_blocking=True)
    else:
        moved = {key: None if value is None else value.to(device) for key, value in values.items()}
    return (type(joint.state)(**{key: moved[key] for key in state}),
            ActionBatch(**{key: moved[key] for key in actions}), {key: moved[key] for key in extra})


@torch.no_grad()
def collate_uncached_joint_roots(roots, *, device="cpu", include_raw_public=False, scoring_only=False, raw_only=False):
    """Collate live public rows on CPU and project the pure batch on the actor device."""
    device = torch.device(device)
    if scoring_only:
        # The ledger is needed to derive immediate changes, even when the
        # frozen residual heads do not need the complete posterior packet.
        host = tuple(root if root.state.notes.device.type == "cpu" else root.to("cpu") for root in roots)
        state = SimpleNamespace(**{
            key: torch.cat([getattr(root.state, key) for root in host]) for key in _LEDGER_FIELDS})
        joint = JointBatch(state, _batch_actions(host, max(root.action_count for root in host), "cpu"), host)
    else:
        joint = batch_roots(roots)
    states = tuple(project_pure_state(root.public_state) for root in roots)
    pure_actions = tuple(tuple(pure_sim.legal_actions(state)) for state in states)
    raw, valid = pure_features_module.encode_actions_batch(states, pure_actions)
    non_blocking = device.type == "cuda"
    pure_mask = torch.from_numpy(valid).to(device, non_blocking=non_blocking)
    raw = torch.from_numpy(raw).to(device, non_blocking=non_blocking)
    observation = {}
    if raw_only:
        pure_features = {"raw_public": raw, "mask": pure_mask}
    else:
        pure_features = prepare_features(raw, pure_mask, include_raw_public=include_raw_public)
        observed = [root.observation_features for root in joint.roots]
        for key in ("observation_global", "observation_role"):
            value = _batch_optional([row.get(key) for row in observed])
            if value is not None:
                observation[key] = value
    indices = np.full(tuple(joint.actions.legal_mask.shape), -1, dtype=np.int64)
    reasons = []
    for row, (root, state, actions) in enumerate(zip(roots, states, pure_actions)):
        effects = {action: potential_action_key(state, action) for action in actions}
        lookup = {effects[action]: index for index, action in enumerate(actions)}
        local = []
        for column, action in enumerate(root.sim_actions):
            effect = effects[action] if action in effects else potential_action_key(state, action)
            index = lookup.get(effect, -1)
            indices[row, column] = index
            local.append("matched" if index >= 0 else "no_pure_menu" if not actions else
                         "joint_only_kind" if action.kind not in pure_features_module.KINDS else
                         "different_quote" if action.kind == "BUY" and any(
                             value.kind == "BUY" and value.type == action.type and value.price != action.price
                             for value in actions) else "not_in_pure_menu")
        reasons.append(tuple(local))
    immediate, terminal = joint_immediate_components(roots, joint.state, joint.actions, pure_states=states)
    weight = np.fromiter((float(root.public_state.concerto_weight) for root in roots),
                         dtype=np.float32, count=len(roots))
    state, actions, uploaded = _transfer_live_batch(joint, {
        **observation, "joint_to_pure": torch.from_numpy(indices), "pure_available": torch.from_numpy(valid.any(-1)),
        "concerto_weight": torch.from_numpy(weight), "joint_immediate": immediate, "joint_terminal": terminal,
    }, device)
    for key in observation:
        pure_features[key] = uploaded.pop(key)
    return {"pure_features": pure_features, **uploaded, "joint_state": state,
            "joint_actions": actions, "mask": actions.legal_mask, "lambda_raw": uploaded["concerto_weight"],
            "roots": roots, "pure_actions": pure_actions, "mapping_reason": tuple(reasons),
            "binding": {**input_binding(), "input_schema": INPUT_SCHEMA,
                        "posterior_schema": POSTERIOR_SCHEMA}}


def move_joint_inputs(inputs, device):
    """One transfer per packed tensor; root/executor metadata stays on CPU."""
    device = torch.device(device)
    non_blocking = device.type == "cuda"
    result = dict(inputs)
    actions = inputs.get("joint_actions")
    shared_mask = actions is not None and inputs.get("mask") is actions.legal_mask
    shared_lambda = "lambda_raw" in inputs and inputs["lambda_raw"] is inputs.get("concerto_weight")
    result["pure_features"] = {key: value.to(device, non_blocking=non_blocking)
                               for key, value in inputs["pure_features"].items()}
    for key, value in inputs.items():
        if (key == "mask" and shared_mask) or (key == "lambda_raw" and shared_lambda):
            continue
        if isinstance(value, Tensor):
            result[key] = value.to(device, non_blocking=non_blocking)
        elif isinstance(value, (StateBatch, ActionBatch)):
            result[key] = value.to(device)
    if shared_mask:
        result["mask"] = result["joint_actions"].legal_mask
    if shared_lambda:
        result["lambda_raw"] = result["concerto_weight"]
    return result


def _remember_cpu_packets(roots, inputs, cache_key):
    """Keep original posterior rows and compact menu projections after one batched projection."""
    for row, root in enumerate(roots):
        pure_actions = inputs["pure_actions"][row]
        pure_width = max(1, len(pure_actions))
        pure = {}
        for key, value in inputs["pure_features"].items():
            if key in ("observation_global", "observation_role"):
                if key in root.observation_features:
                    pure[key] = root.observation_features[key]
            elif key in PURE_MENU_ACTION_FIELDS:
                pure[key] = value[row:row + 1, :pure_width].clone()
            else:
                pure[key] = value[row:row + 1].clone()
        width = max(1, root.action_count)
        actions = root.actions if root.action_count else _batch_actions((root,), width, "cpu")
        weight = inputs["concerto_weight"][row:row + 1].clone()
        vars(root)[cache_key] = {
            "pure_features": pure, "joint_state": root.state, "joint_actions": actions,
            "mask": actions.legal_mask, "roots": (root,), "pure_actions": (pure_actions,),
            "mapping_reason": (inputs["mapping_reason"][row],), "binding": inputs["binding"],
            "pure_available": inputs["pure_available"][row:row + 1].clone(),
            "concerto_weight": weight, "lambda_raw": weight,
            **{key: inputs[key][row:row + 1, :width].clone() for key in _JOINT_MENU_FILLS},
        }


@torch.no_grad()
def collate_joint_roots(roots, *, device="cpu", include_raw_public=False):
    """Reuse per-root pure features/mapping/immediates, with bounded caller batching."""
    roots = tuple(root.to("cpu") for root in roots)
    packets = tuple(root._input_packet(include_raw_public) for root in roots)
    if len(roots) == 1:
        return move_joint_inputs(packets[0], device)
    joint = batch_roots(roots)
    pure_width = max(packet["pure_features"]["mask"].shape[1] for packet in packets)
    pure = {}
    for key in dict.fromkeys(key for packet in packets for key in packet["pure_features"]):
        rows = [packet["pure_features"].get(key) for packet in packets]
        if key in PURE_MENU_ACTION_FIELDS:
            pure[key] = _batch_padded_rows(rows, pure_width, fill=-1 if key == "action_role" else 0)
        else:
            pure[key] = _batch_optional(rows)
    width = joint.actions.legal_mask.shape[1]
    result = dict(packets[0])
    result.update(pure_features=pure, joint_state=joint.state, joint_actions=joint.actions,
                  mask=joint.actions.legal_mask, roots=roots,
                  pure_actions=tuple(packet["pure_actions"][0] for packet in packets),
                  mapping_reason=tuple(packet["mapping_reason"][0] for packet in packets))
    for key, fill in _JOINT_MENU_FILLS.items():
        result[key] = _batch_padded_rows([packet[key] for packet in packets], width, fill=fill)
    for key in ("pure_available", "concerto_weight"):
        result[key] = torch.cat([packet[key] for packet in packets])
    result["lambda_raw"] = result["concerto_weight"]
    return move_joint_inputs(result, device)


@torch.no_grad()
def prepare_joint_inputs(sources, world, *, device="cpu", include_raw_public=None):
    """Full-menu inputs, using the world's raw transport setting by default."""
    if isinstance(sources, (JointRoot, Mapping)) or not isinstance(sources, Sequence):
        sources = (sources,)
    seen, roots = {}, []
    for source in sources:
        key = id(source)
        if key not in seen:
            seen[key] = _public_root(source, world, "cpu")
        roots.append(seen[key])
    if include_raw_public is None:
        include_raw_public = getattr(world, "include_raw_public", False)
    return collate_joint_roots(roots, device=device, include_raw_public=include_raw_public)


@dataclass(frozen=True)
class PreparedJointBatch:
    """A K bucket; output rows expand/scatter to the requested logical positions."""
    positions: tuple[int, ...]
    root_index: tuple[int, ...]
    source_indices: tuple[int, ...]
    inputs: dict

    def expand(self, prediction):
        index = torch.tensor(self.root_index, dtype=torch.long, device=prediction["q"].device)
        return {key: value.index_select(0, index) if isinstance(value, Tensor) else value
                for key, value in prediction.items()}


def posterior_groups(indices, candidate_count, *, batch_roots, max_padding_ratio=2.,
                     max_posterior_tokens, deduplicate):
    """Plan the same K buckets for CPU packing and device-resident rows."""
    grouped = {}
    for position, source_index in enumerate(indices):
        key = source_index if deduplicate else position
        grouped.setdefault(key, []).append((position, source_index))
    groups = sorted(grouped.values(), key=lambda group: candidate_count(group[0][1]))
    current = []
    for group in groups:
        k = candidate_count(group[0][1])
        if current and (len(current) >= batch_roots or k > minimum * max_padding_ratio
                        or k * (len(current) + 1) > max_posterior_tokens):
            yield current
            current = []
        if not current:
            minimum = k
        current.append(group)
    if current:
        yield current


class PreparedInputBank:
    """Explicit reusable CPU public bank; no learned activations or label changes.

    K buckets bound padding to ``max_padding_ratio`` and cap total padded
    candidate slots, except an individual root larger than the requested cap.
    The first use of each bucket batches its uncached public projections.
    ``deduplicate=True`` reuses only the EXACT same bank row, never a similar
    posterior or a guessed equivalence of previously visited positions.
    """
    def __init__(self, sources, world, *, include_raw_public=None):
        self.include_raw_public = (getattr(world, "include_raw_public", False)
                                   if include_raw_public is None else include_raw_public)
        seen, rows = {}, []
        for source in sources:
            key = id(source)
            if key not in seen:
                seen[key] = _public_root(source, world, "cpu")
            rows.append(seen[key])
        self.roots = tuple(rows)
        self.candidate_counts = tuple(root.state.posterior_candidates.shape[1] for root in self.roots)

    def batch(self, indices, *, device="cpu"):
        roots = tuple(self.roots[index] for index in indices)
        cache_key = "_public_inputs_with_raw" if self.include_raw_public else "public_inputs"
        missing = tuple({id(root): root for root in roots if cache_key not in vars(root)}.values())
        if len(missing) > 1:
            projected = _prepare_cpu_rows(missing, include_raw_public=self.include_raw_public)
            _remember_cpu_packets(missing, projected, cache_key)
            if len(missing) == len(roots):
                return move_joint_inputs(projected, device)
        return collate_joint_roots(roots, device=device, include_raw_public=self.include_raw_public)

    def plan(self, indices, **options):
        return tuple(self.iter_plan(indices, **options))

    def iter_plan(self, indices, *, batch_roots=32, max_padding_ratio=2.,
                  max_posterior_tokens=32768, deduplicate=True, device="cpu"):
        for chunk in posterior_groups(indices, self.candidate_counts.__getitem__, batch_roots=batch_roots,
                max_padding_ratio=max_padding_ratio, max_posterior_tokens=max_posterior_tokens,
                deduplicate=deduplicate):
            source_indices = tuple(group[0][1] for group in chunk)
            positions, inverse = zip(*((position, row) for row, group in enumerate(chunk)
                                       for position, _source in group))
            yield PreparedJointBatch(tuple(positions), tuple(inverse), source_indices,
                                     self.batch(source_indices, device=device))
