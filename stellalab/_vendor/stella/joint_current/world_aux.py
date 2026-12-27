"""Current joint visible shelves and event menus; no legacy transition kernel."""
from __future__ import annotations

from dataclasses import dataclass, replace
from random import Random

from integrated_r3.stella.vendor import stella_sim as sim
from . import note_kernel


@dataclass(frozen=True, slots=True)
class ShopGood:
    sid: int
    type: str
    note_id: int
    quantity: int
    base_price: int
    price: int
    role: int = 0  # drink scope 1=any, 2=main; not a support identity.
    generation: int = 0
    cause: str = "INITIAL"
    purchased: bool = False


def generate_shelf(core, drop_pool, rng: Random, *, generation: int,
                   cause: str, restocks_before: int):
    """Note specification 6.3, including first *global actual* restock bias."""
    u, v = rng.sample(range(10), 2)
    y, big = int(u < 6), int(v < 8)
    x = min(2, sum(sim._bern(rng, 65 - 5 * y, 100) for _ in range(4)))
    first = int(core.shopOrdinal == 1)
    general, main = 2 - first + x, first + y
    note_count = 8 - general - main
    # Identity precedes the large-package label and uses uniform D, not B/E.
    identities = [rng.choice(drop_pool) for _ in range(note_count)]
    quantities = note_kernel.assign_large_package(
        identities, big, rng, cause=cause, restocks_before=restocks_before)
    middle_initial = cause == "INITIAL" and core.shopOrdinal in (2, 3)
    half_count = min(2, sum(sim._bern(rng, 3 if middle_initial else 7,
                                     4 if middle_initial else 10) for _ in range(3)))
    discounted = rng.sample(range(8), 4)
    halves = frozenset(rng.sample(discounted, half_count))
    discounted = frozenset(discounted)
    goods, stock = [], [[0, 0, 0], [0, 0, 0]]
    for sid in range(8):
        tier = 0 if sid in halves else 1 if sid in discounted else 2
        if sid < general + main:
            role = 1 if sid < general else 2
            stock[role - 1][tier] += 1
            goods.append(ShopGood(sid, "drink", 0, 1, 200, sim.DRINK_PRICES[tier],
                                  role, generation, cause))
        else:
            j = sid - general - main
            quantity = quantities[j]
            base = 400 if quantity == 15 else 90
            price = base * (50 if tier == 0 else 80 if tier == 1 else 100) // 100
            goods.append(ShopGood(sid, "note", identities[j], quantity, base, price,
                                  0, generation, cause))
    core = replace(core, stock=tuple(map(tuple, stock)), phase="SHOP", firstInitial=False,
                   offer=(), source=None)
    return core, tuple(goods)


def actual_event_menu(event_id: int, rng: Random):
    """Return semantic option IDs and an order only where the rules define it.

    Quiz wrong IDs are value-irrelevant visible alternatives. Their display
    order is intentionally unknown; importing an actual menu supplies it via
    JointEpisode.observe_event_menu instead of inventing a correct button index.
    """
    if event_id in (107, 108):
        ordered = note_kernel.note_menu(event_id, rng)
        return tuple((*ordered, 0)), tuple(ordered)
    if event_id in (114, 115, 116):
        # The specification fixes two wrong alternatives but not their order.
        # Keep their identities unspecified in generated semantic roots. The
        # correct answer and free close are the complete value-relevant menu.
        return (event_id * 100 + 3, 0), None
    options = tuple(sorted(option for option in sim.EVENT_DATA[event_id][2] if option))
    return (*options, 0), None
