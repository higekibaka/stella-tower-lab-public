"""Shared public features for value-architecture comparisons.

``prepare_features(x, mask)`` accepts the existing [B,A,958] transport and
returns root tensors ``entity`` [B,3,12,F], ``role`` [B,3,R], ``global``
[B,G], and action tensors ``action`` [B,A,D], ``action_role`` [B,A],
``reward`` [B,A], ``terminal`` [B,A], ``mask`` [B,A]. Feature widths are
obtained from these tensors, rather than fixed by a model architecture.

The role axis is main/support/support. Exchanging the two supports exchanges
only that axis and action_role's 1/2 pointers. No support number is embedded
in a global or action float. The pointers are for gathering a role token;
they must not be passed to an embedding or interpreted as magnitudes.

Entity slots contain rare3 then common9. Within each quality, acquired items
are expanded in (target, actual-level) order, followed by the remaining pool
in its original order. The transport does not know an acquired item's old
pool position, so no original-position identity is invented. Zero targets
are present items, including already acquired zero-target items.

Only deterministic public mechanics are precomputed. Enhancement candidates,
new offers, and restocked shelves are never replaced by expected inventories.
The transformed tensors exclude the historical heuristic prior. Callers can
also request the original public transport as ``raw_public``.
"""
from __future__ import annotations

from functools import lru_cache

import torch
from torch.nn import functional as F

from .features import FEATURE_DIM, KINDS, PHASES, _slices as S
from .structured_network import PublicProjector
from .vendor import stella_sim as sim


# Entity coordinates: present, owned, in_pool, quality2, target7, actual7
# (actual=0 means unlearned), pool_position9, then six public numeric fields.
ENTITY_WIDTH = 34
_QUOTE_PRICES = tuple(sorted({0, 40, 100, *sim.PRICES, *sim.DRINK_PRICES,
    *(option[0] for event in sim.EVENT_DATA.values() for option in event[2].values())}))


# Captured graphs retain these device addresses across warmed menu shapes.
@lru_cache(maxsize=None)
def _projector(device, dtype):
    projector = PublicProjector()
    projector.register_buffer("quote_prices", torch.tensor(_QUOTE_PRICES), persistent=False)
    return projector.to(device=device, dtype=dtype)


@lru_cache(maxsize=None)
def _menu_indices(device, batch, width):
    roots = torch.arange(batch, device=device)
    return roots, roots.repeat_interleave(width)


@lru_cache(maxsize=None)
def _entity_slots(device, capacity):
    return torch.arange(capacity, device=device)


def _part(x, name):
    return x[..., S[name]]


def _without_role(card):
    """Retain the card and its main/support class, without a support ID."""
    return torch.cat((card[..., :2], card[..., 5:], card[..., 2:3]), -1)


def _entities(inventory, pools):
    batch = inventory.shape[0]
    result = []
    for quality, capacity, start in ((0, 3, 0), (1, 9, 3)):
        counts = (inventory[:, :, quality] * 9).round().long().flatten(-2)
        cumulative = counts.cumsum(-1).contiguous()
        slot = _entity_slots(inventory.device, capacity).expand(batch, 3, -1)
        owned_count = counts.sum(-1, keepdim=True)
        owned = slot < owned_count
        index = torch.searchsorted(cumulative, (slot + 1).contiguous()).clamp_max(41)
        pool_position = slot - owned_count
        pool = pools[:, :, start:start + capacity]
        pool_target = pool[..., 0].gather(-1, pool_position.clamp(0, capacity - 1))
        pool_present = pool[..., 1].gather(-1, pool_position.clamp(0, capacity - 1)) > 0
        present = owned | ((pool_position >= 0) & pool_present)
        target = torch.where(owned, index // 6, (pool_target * 6).round().long())
        actual = torch.where(owned, index % 6 + 1, 0)
        dtype = inventory.dtype
        quality_hot = F.one_hot(torch.full_like(target, quality), 2).to(dtype)
        pool_hot = F.one_hot(pool_position.clamp(0, 8), 9).to(dtype) * (~owned)[..., None]
        values = torch.stack((target / 6, actual / 6,
            torch.minimum(target, actual) / 6, (target - actual).clamp_min(0) / 6,
            (actual == 6).to(dtype), (owned & (actual < target)).to(dtype)), -1).to(dtype)
        entity = torch.cat((present[..., None].to(dtype), owned[..., None].to(dtype),
            ((~owned) & present)[..., None].to(dtype), quality_hot,
            F.one_hot(target, 7).to(dtype), F.one_hot(actual, 7).to(dtype),
            pool_hot, values), -1)
        result.append(entity * present[..., None])
    return torch.cat(result, 2)


def _legal_features(x, mask):
    """Exact legal quote histogram, option support and displayed-card support."""
    dtype = x.dtype
    kind = _part(x, "action_kind") * mask[..., None]
    price = (_part(x, "action_numbers")[..., 0] * 740).round()
    prices = _projector(x.device, dtype).quote_prices
    quote = (price[..., None] == prices).to(dtype) * mask[..., None]
    quotes = torch.einsum("bak,bap->bkp", kind, quote) / 12
    numbers = _part(x, "action_numbers")
    drink = (numbers[..., 3] * 2).round().long()
    drink_type = F.one_hot((drink - 1).clamp(0, 1), 2).to(dtype)
    drink_type = drink_type * kind[..., KINDS.index("BUY"), None]
    drinks = torch.einsum("bat,bap->btp", drink_type, quote) / 12
    options = (_part(x, "action_option") * mask[..., None]).sum(1)
    select = kind[..., KINDS.index("SELECT")]
    slot = (numbers[..., 2] * 9).round().long() - 1
    offer_support = (F.one_hot(slot.clamp(0, 2), 3).to(dtype) * select[..., None]).sum(1)
    return torch.cat((quotes.flatten(1), drinks.flatten(1), options, offer_support), -1), offer_support


def _action_wallet(flat, projector):
    """Direct-action ledger; unknown event wallets/shelves carry known bits."""
    kind, numbers = _part(flat, "action_kind"), _part(flat, "action_numbers")
    wallet = _part(flat, "wallet")
    enhance = kind[:, KINDS.index("ENHANCE")] > 0
    buy = kind[:, KINDS.index("BUY")] > 0
    restock = kind[:, KINDS.index("RESTOCK")] > 0
    leave = kind[:, KINDS.index("LEAVE")] > 0
    open_shop = kind[:, KINDS.index("OPEN_SHOP")] > 0
    event = (kind[:, KINDS.index("EVENT_OPTION")] + kind[:, KINDS.index("SKIP_EVENT")]) > 0
    free = wallet[:, 2] > 0
    paid = (wallet[:, 3] * 6).round()
    paid = torch.where(leave, 0, (paid + (enhance & ~free)).clamp_max(6))
    stock = (wallet[:, 4:10] * 8).round()
    slot = ((numbers[:, 3] * 2).round().long() - 1) * 3 + (numbers[:, 2] * 9).round().long() - 1
    stock = stock - F.one_hot(slot.clamp(0, 5), 6) * buy[:, None]
    stock = stock * (~(restock | open_shop | leave))[:, None]
    option = _part(flat, "action_option").argmax(-1)
    probability, delta = projector.event_probability[option], projector.event_delta[option]
    minimum = delta.masked_fill(probability == 0, torch.inf).amin(-1)
    maximum = delta.masked_fill(probability == 0, -torch.inf).amax(-1)
    deterministic_event = minimum == maximum
    event_coins = wallet[:, 0] * 2000 + (probability * delta).sum(-1)
    coins = torch.where(event, torch.where(deterministic_event, event_coins, 0), numbers[:, 1] * 2000)
    # Random event distributions remain in event_expectation and the
    # projector's probability-weighted ledger, never a made-up exact wallet.
    wallet_known = ~event | deterministic_event
    ledger = torch.cat((coins[:, None] / 2000,
        (torch.sign(coins) * torch.log1p(coins.abs()) / 10)[:, None],
        (free & ~enhance)[:, None].to(flat.dtype), paid[:, None] / 6,
        stock / 8, (wallet[:, 10] - restock.to(flat.dtype) / 2)[:, None],
        (wallet[:, 11] * ~(restock | open_shop | leave))[:, None],
        wallet_known[:, None].to(flat.dtype), (~(restock | open_shop))[:, None].to(flat.dtype)), -1)
    return ledger


@torch.no_grad()
def prepare_features(x, mask, *, include_raw_public=False, tail_only=False, projection=None):
    """Precompute one immutable feature packet per root/action set.

    ``reward`` is in original score units (not divided by 20). ``terminal``
    denotes an action known to end the pure-potential episode. Padded action
    packets/rewards are zero, their role pointer is -1, and terminal is false.
    All float outputs use x's dtype/device; mask and terminal are bool and
    action_role is long. Call once before architecture fitting, then gather
    minibatches from the returned tensors. When requested, ``raw_public``
    aliases the original ``x`` in legal-menu order, including coordinate 957.
    Its action validity is given by ``mask``. With ``tail_only=True``, return
    only the shared ``global``, ``action``, ``terminal`` and ``mask`` tensors.
    ``projection`` can reuse roles, inventory and action features from the
    native scorer for this exact raw menu and mask.
    """
    if x.ndim != 3 or x.shape[-1] != FEATURE_DIM or mask.shape != x.shape[:2]:
        raise ValueError("Expected x [B,A,958] and mask [B,A]")
    batch, width, _ = x.shape
    root_indices, groups = _menu_indices(x.device, batch, width)
    first = mask.long().argmax(-1)
    roots = x[root_indices, first]
    safe = torch.where(mask[..., None], x, torch.zeros_like(x))
    flat = safe.flatten(0, 1)
    projector = _projector(x.device, x.dtype)
    if projection is None:
        roles, _, inventory = projector.roots(roots)
    else:
        roles, inventory, projected = projection
    offers = _part(roots, "offers").reshape(batch, 3, 31)
    generic_offers = _without_role(offers)
    legal, offer_support = _legal_features(safe, mask)
    source = _part(roots, "source")
    node = (_part(roots, "position")[:, 0] * 46).round().long()
    global_ = torch.cat(tuple(_part(roots, name) for name in (
        "event_posterior", "coin_posterior", "phase", "position", "return_phase",
        "wallet", "new_history", "seen_events", "event_id", "event_options",
        "event_history", "objective", "affordability")) + (
        source[:, :8], source[:, 11:], generic_offers.flatten(1),
        projector.route_table[node], projector.enhance(inventory, _part(roots, "event_posterior")), legal), -1).to(x.dtype)
    if projection is None:
        projected = projector.actions(flat, roles, inventory, groups)
    _, after, derived, selected, select, reward, terminal = projected
    kind, numbers, card = _part(flat, "action_kind"), _part(flat, "action_numbers"), _part(flat, "selected_offer")
    # A selected-role afterstate contains local inventory/pools/histograms,
    # not a flattened physical-role list. PublicProjector.resources contains
    # invariant team sums and the chosen role's local mechanics.
    local_before = roles[groups, selected] * select[:, None]
    action_features = torch.cat((kind, numbers, _without_role(card),
        _part(flat, "action_option"), _part(flat, "event_expectation"),
        local_before, after, derived, _action_wallet(flat, projector)), -1)
    action = action_features.to(x.dtype).reshape(batch, width, -1) * mask[..., None]
    terminal = terminal.reshape(batch, width) & mask
    if tail_only:
        return {"global": global_, "action": action, "terminal": terminal, "mask": mask}

    pools = _part(roots, "ordered_pools").reshape(batch, 3, 12, 2)
    entity = _entities(_part(roots, "inventory").reshape(batch, 3, 2, 7, 6), pools)
    offer_roles = offers[..., 2:5].transpose(1, 2)
    local_offers = generic_offers[:, None] * offer_roles[..., None]
    main = projector.main_flag[:, 0].expand(batch, -1)
    role = torch.cat((roles, (1 - main)[..., None],
        local_offers.flatten(2), offer_roles, offer_roles * offer_support[:, None]), -1)
    action_role = torch.where(select, selected, -1)
    main_drink = (kind[:, KINDS.index("BUY")] > 0) & ((numbers[:, 3] * 2).round() == 2)
    source_bound = _part(flat, "source")[:, 8:11]
    source_main = _part(flat, "source")[:, 5] > 0
    source_action = (kind[:, KINDS.index("REROLL")] + kind[:, KINDS.index("GENERATE_PAGE")]) > 0
    bound_role = torch.where(source_main, 0, source_bound.argmax(-1))
    known_source_role = source_main | (source_bound.sum(-1) > 0)
    action_role = torch.where(main_drink, 0, action_role)
    action_role = torch.where(source_action & known_source_role, bound_role, action_role)
    packet = {"entity": entity, "role": role, "global": global_, "action": action,
        "action_role": torch.where(mask, action_role.reshape(batch, width), -1),
        "reward": reward.reshape(batch, width) * mask,
        "terminal": terminal, "mask": mask}
    if include_raw_public:
        packet["raw_public"] = x
    return packet
