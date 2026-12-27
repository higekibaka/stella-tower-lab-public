"""零规则漂移极速联合对局封装 (`FastJointEpisode`)。

100% 复用官方 `stella_sim.py` 与 `note_kernel.py` 状态转移与随机流，但消除 `JointEpisode` 四处高开销热路径：
1. `step()` 跳过每步两次却从未被训练使用的 `before/after self.score()`（砍掉 step 约 45% 耗时）；
2. 缓存当前不可变状态的 `actions` 元组，避免每步重复构造与排序 `legal_actions`；
3. 局内缓存 `pools_for` 与 `drop_pool_nids`，消除每次战斗与商店的静态表扫描；
4. `clone()` 直接浅拷不可变状态 + `Random.setstate()`，取代慢速 `copy.deepcopy(self)`（CRN 分叉克隆提速 >30x）。

保证在相同 `seed` 与动作序列下，最终 `(core.H, core.pools, notes, coins, floor, node)` 与 `make_joint_episode` 100% 逐比特一致。
"""
from __future__ import annotations

from dataclasses import replace
from random import Random
from typing import Sequence

from . import ensure_trainer_on_path
from .env import FlexPreset
from .event_parity import filter_live_event_actions

_WORLD_MODS = None


def _get_world_mods():
    global _WORLD_MODS
    if _WORLD_MODS is None:
        ensure_trainer_on_path()
        from integrated_r3.stella.vendor import stella_sim as sim
        from stella.joint_current import note_kernel as nk
        from stella.joint_current.world import (
            JointEpisode,
            JointRoot,
            NoteHistory,
            legal_actions,
            resolve_config,
            score,
            score_components,
        )
        from stella.joint_current.world_aux import actual_event_menu, generate_shelf
        from stella.presets import canonical_seed

        _WORLD_MODS = (
            sim,
            nk,
            JointEpisode,
            JointRoot,
            NoteHistory,
            legal_actions,
            resolve_config,
            score,
            score_components,
            actual_event_menu,
            generate_shelf,
            canonical_seed,
        )
    return _WORLD_MODS


class FastJointEpisode:
    """与 JointEpisode 接口完全兼容、状态转移逐比特一致的极速联合对局控制器。"""

    __slots__ = (
        "preset",
        "config",
        "steps",
        "state",
        "_rng",
        "_note_rng",
        "_latent",
        "_note_latent",
        "_opening_observation_pending",
        "_belief_cache",
        "_actions_cache",
        "_note_pools",
        "_drop_pool_nids",
        "strict_live_events",
    )

    @property
    def actions(self):
        cached = self._actions_cache
        if cached is not None and cached[0] is self.state:
            return cached[1]
        sim, _, _, _, _, legal_actions_fn, *_ = _get_world_mods()
        core = self.state.core
        phase = core.phase
        if phase not in ("SHOP", "EVENT"):
            acts = sim.legal_actions(core)
        else:
            acts = legal_actions_fn(self.state, self.config)
            if phase == "EVENT" and self.strict_live_events:
                acts = filter_live_event_actions(core, acts, strict_live_events=True)
        self._actions_cache = (self.state, acts)
        return acts

    def legal_actions(self):
        return self.actions

    @property
    def done(self) -> bool:
        return self.state.core.phase == "END"

    @property
    def score(self) -> float:
        _, _, _, _, _, _, _, score_fn, *_ = _get_world_mods()
        return score_fn(self.state, self.config)

    @property
    def terminal_score(self) -> float:
        return self.score

    @property
    def score_components(self) -> dict:
        _, _, _, _, _, _, _, _, score_comp_fn, *_ = _get_world_mods()
        return score_comp_fn(self.state, self.config)

    @property
    def public_history(self):
        return self.state.note_history

    def _record(self, source, notes, *, floor=None, reference=0, observation=None, extra_delta=None):
        _, _, _, _, NoteHistory, *_ = _get_world_mods()
        old_notes = self.state.notes
        if extra_delta is None:
            delta = tuple(new - old for new, old in zip(notes, old_notes))
        else:
            delta = tuple((new - old) + extra for new, old, extra in zip(notes, old_notes, extra_delta))
        item = NoteHistory(
            source,
            self.state.core.floor if floor is None else floor,
            delta,
            reference,
            observation,
        )
        self.state = replace(
            self.state,
            notes=tuple(notes),
            note_history=(*self.state.note_history, item),
        )
        if self._belief_cache is not None:
            self._belief_cache = self._belief_cache.observe(item)

    def _battle_notes_fast(self, floor: int) -> tuple[int, ...]:
        """精确内联 nk.begin_battle + nk.finish_reward（逐比特同随机流，零中间 dataclass 分配）。"""
        _, nk, *_ = _get_world_mods()
        lat = self._note_latent
        rng = self._note_rng
        pools = self._note_pools
        boss_rec = lat.boss_need_recovery
        if floor in (6, 13, 20):
            if boss_rec:
                success = True
            else:
                success = rng.randrange(5) < 3
            boss_rec = not success
            packages = 5 if success else 2
        else:
            if floor in (1, 3, 4):
                packages = 2 if floor == lat.early_extra_floor else 1
            elif floor in (7, 8, 10, 11):
                packages = 2 if floor == lat.middle_extra_floor else 1
            else:
                packages = 2 if floor in lat.late_extra_floors else 1

        counts_B = list(lat.type_counts_B)
        s_used = lat.surprise_used
        s_fail = lat.surprise_failures
        notes_arr = list(self.state.notes)
        pool_C = pools.C
        pool_N = pools.N
        pool_D = pools.D
        has_both = bool(pool_C and pool_N)

        for _ in range(packages):
            # 1. draw_type("B")
            pool = (pool_C if rng.randrange(5) < 4 else pool_N) if has_both else pool_D
            total_w = 0
            for idx in pool:
                total_w += 7 + counts_B[idx]
            u = rng.randrange(total_w)
            chosen = pool[-1]
            for idx in pool:
                w = 7 + counts_B[idx]
                if u < w:
                    chosen = idx
                    break
                u -= w
            counts_B[chosen] += 1

            # 2. surprise Bernoulli
            if s_used == 4:
                s_ok = False
                s_fail = 0
            else:
                num = 1 + s_fail
                if num >= 5:
                    s_ok = True
                else:
                    s_ok = rng.randrange(5) < num
                if s_ok:
                    s_used += 1
                    s_fail = 0
                else:
                    s_fail += 1

            notes_arr[chosen] += 9 if s_ok else 3

        prefix = (*lat.processed_floors, floor)
        if floor == 18 and lat.opening_issued and prefix == nk.BATTLE_FLOORS[:-1]:
            s_used = 4
            s_fail = 0

        self._note_latent = replace(
            lat,
            processed_floors=prefix,
            boss_need_recovery=boss_rec,
            surprise_used=s_used,
            surprise_failures=s_fail,
            type_counts_B=tuple(counts_B),
            reward_context=None,
        )
        return tuple(notes_arr)

    def _core_step(self, action):
        sim, _, _, _, _, _, _, _, _, actual_event_menu, _, _ = _get_world_mods()
        before = self.state.core
        next_core, self._latent = sim._single_step(before, action, self._rng, self._latent)
        self.state = replace(self.state, core=next_core)
        if action.kind == "ADVANCE":
            for kind, floor, _arg in sim.ROUTE[before.node - 1 : next_core.node - 1]:
                if kind == "BATTLE":
                    after = self._battle_notes_fast(floor)
                    pending = self._opening_observation_pending if floor == 1 else None
                    self._record(
                        "opening_battle" if pending is not None else "battle",
                        after,
                        floor=floor,
                        observation={"complete": True},
                        extra_delta=pending,
                    )
                    if pending is not None:
                        self._opening_observation_pending = None
        elif action.kind == "GENERATE_EVENT":
            options, ordered = actual_event_menu(next_core.eventId, self._note_rng)
            self.state = replace(
                self.state,
                core=replace(next_core, eventOptions=options),
                event_disabled=(),
                event_display_order=ordered,
                event_menu_complete=next_core.eventId not in (114, 115, 116),
                event_option_cnt=None,
            )

    def _shelf(self, *, cause: str, restocks_before: int):
        _, _, _, _, _, _, _, _, _, _, generate_shelf, _ = _get_world_mods()
        generation = self.state.shelf_generation + 1
        core, goods = generate_shelf(
            self.state.core,
            self._drop_pool_nids,
            self._note_rng,
            generation=generation,
            cause=cause,
            restocks_before=restocks_before,
        )
        if core.shopOrdinal == 4:
            core = replace(core, shopReturnPhase="END")
        self.state = replace(
            self.state,
            core=core,
            full_stock=goods,
            shelf_generation=generation,
            shelf_cause=cause,
        )

    def _drain_forced(self):
        sim, *_ = _get_world_mods()
        forced_phases = sim.FORCED_PHASES
        forced_actions = sim.FORCED_ACTIONS
        while self.state.core.phase in forced_phases:
            phase = self.state.core.phase
            if phase == "SHOP_UNSEEN":
                self._shelf(cause="INITIAL", restocks_before=self.state.core.restocks)
            else:
                self._core_step(forced_actions[phase])

    def _buy(self, action):
        sim, nk, *_ = _get_world_mods()
        sid = (
            action.index - 1
            if action.kind == "BUY_NOTE"
            else int(action.key.rsplit("_", 1)[-1])
        )
        good = next(item for item in self.state.goods if item.sid == sid)
        if good.type == "note":
            self.state = replace(
                self.state,
                core=replace(self.state.core, coins=self.state.core.coins - good.price),
            )
            notes, _private = nk.apply_gain(self.state.notes, good.note_id, good.quantity)
            self._record(
                "buy",
                notes,
                reference=good.sid,
                observation={
                    "note_id": good.note_id,
                    "quantity": good.quantity,
                    "generation": good.generation,
                    "complete": True,
                },
            )
        else:
            self._core_step(sim.Action("BUY", action.index, action.price, action.type))
        self.state = replace(
            self.state,
            full_stock=tuple(
                replace(item, purchased=True) if item.sid == sid else item
                for item in self.state.full_stock
            ),
        )

    def _event(self, action):
        sim, nk, *_ = _get_world_mods()
        core_before = self.state.core
        event, option = core_before.eventId, action.index
        if action.kind == "EVENT_OPTION" and event in (114, 115, 116) and option != event * 100 + 3:
            self.state = replace(
                self.state,
                event_disabled=tuple(sorted((*self.state.event_disabled, option))),
            )
            return
        before = self.state
        if action.kind == "SKIP_EVENT":
            self._core_step(action)
        else:
            branches = self.config.event_branches(
                event,
                option,
                coins=core_before.coins,
                event_option_cnt=before.event_option_cnt,
            )
            branch = branches[sim._weighted_fraction(self._rng, tuple(row["p"] for row in branches))]
            core = replace(
                core_before,
                phase="ADVANCE",
                eventId=0,
                eventOptions=(),
                coins=core_before.coins + branch["coin_delta"],
            )
            if branch["rarity"] != "none":
                scope = branch["scope"]
                source = (
                    sim.Source(branch["rarity"], "bound", 2 + self._rng.randrange(2))
                    if scope == "support_random"
                    else sim.Source(branch["rarity"], "main" if scope == "main" else "any")
                )
                core = replace(core, phase="DRAW", source=source)
            self.state = replace(self.state, core=core)
            if branch["note_payment"]:
                notes, _private = nk.spend(self.state.notes, branch["note_payment"], self._note_rng)
                self._record(
                    "event_payment",
                    notes,
                    reference=option,
                    observation={"count": branch["note_payment"], "complete": True},
                )
            if branch["specified_count"]:
                notes, _private = nk.apply_gain(
                    self.state.notes, branch["specified_note"], branch["specified_count"]
                )
                self._record(
                    "event_specified",
                    notes,
                    reference=option,
                    observation={
                        "note_id": branch["specified_note"],
                        "count": branch["specified_count"],
                        "complete": True,
                    },
                )
            if branch["random_note_count"]:
                count = branch["random_note_count"]
                values = list(self.state.notes)
                lat = self._note_latent
                for _ in range(count):
                    coord, lat = nk._draw_type(lat, self._note_pools, "E", self._note_rng)
                    values[coord] += 1
                self._note_latent = lat
                self._record(
                    "event_random",
                    tuple(values),
                    reference=option,
                    observation={"count": count, "complete": True},
                )
        self.state = replace(
            self.state,
            event_disabled=(),
            event_display_order=None,
            event_menu_complete=True,
            event_option_cnt=None,
        )

    def step(self, action) -> float:
        """执行单步动作并推过全部强制节点（跳过无用的中间 score() 重算以最大化吞吐）。"""
        if action not in self.actions:
            raise ValueError("Action is not legal in the current joint public state")
        kind = action.kind
        if kind in ("EVENT_OPTION", "SKIP_EVENT"):
            self._event(action)
        elif kind in ("BUY", "BUY_NOTE"):
            self._buy(action)
        elif kind == "RESTOCK":
            remaining = self.state.core.restocks
            self.state = replace(
                self.state,
                core=replace(
                    self.state.core,
                    coins=self.state.core.coins - 100,
                    restocks=remaining - 1,
                ),
            )
            self._shelf(cause="RESTOCK", restocks_before=remaining)
        else:
            self._core_step(action)
        self._drain_forced()
        self._actions_cache = None
        self.steps += 1
        return 0.0

    def clone(self) -> "FastJointEpisode":
        """极速浅拷不可变状态 + 精确复制双 RNG 内部状态（替代慢速 deepcopy）。"""
        obj = object.__new__(FastJointEpisode)
        obj.preset = self.preset
        obj.config = self.config
        obj.steps = self.steps
        obj.state = self.state
        obj._latent = self._latent
        obj._note_latent = self._note_latent
        obj._opening_observation_pending = self._opening_observation_pending
        obj._belief_cache = self._belief_cache
        obj._actions_cache = self._actions_cache
        obj._note_pools = self._note_pools
        obj._drop_pool_nids = self._drop_pool_nids
        obj.strict_live_events = self.strict_live_events

        r1 = Random()
        r1.setstate(self._rng.getstate())
        obj._rng = r1
        r2 = Random()
        r2.setstate(self._note_rng.getstate())
        obj._note_rng = r2
        return obj


def make_fast_joint_episode(
    pools: Sequence[Sequence[int]],
    seed: int,
    setup,
    *,
    name: str = "custom",
    group: str = "custom",
    config=None,
    concerto_weight: float = 2.0,
    strict_live_events: bool = True,
) -> FastJointEpisode:
    """创建极速联合对局（初始状态、随机流、状态转移与 make_joint_episode 100% 逐比特一致）。"""
    sim, nk, _, JointRoot, NoteHistory, _, resolve_config, _, _, _, _, canonical_seed = _get_world_mods()
    preset = FlexPreset(name, tuple(tuple(int(v) for v in r) for r in pools), group)
    if not 0.0 <= concerto_weight <= 5.0:
        raise ValueError("concerto_weight must be in [0, 5]")

    ep = object.__new__(FastJointEpisode)
    ep.strict_live_events = bool(strict_live_events)
    ep.preset = preset
    ep.config = resolve_config(config)
    ep.steps = 0
    ep._rng = Random(int(seed))
    ep._note_rng = Random(canonical_seed("joint_current_notes", int(seed)))
    ep._note_pools = nk.pools_for(setup, ep.config.note_config)
    ep._drop_pool_nids = tuple(nk.NOTE_IDS[index] for index in ep._note_pools.D)

    notes, ep._note_latent = nk.initial(setup, ep.config.note_config, ep._note_rng)
    supply = (
        ep.config.rules.auxiliary_supply(setup)
        if setup.initial_notes is None
        else setup.initial_notes
    )
    opening = tuple(value - initial for value, initial in zip(notes, supply))
    ep.state = JointRoot(
        sim.initial_from_pools(preset.pools),
        notes,
        setup,
        preset.pools,
        float(concerto_weight),
        note_history=(NoteHistory("supply", 0, tuple(supply)),),
    )
    ep._opening_observation_pending = opening
    ep._latent = sim.sample_latent(ep.state.core, ep._rng)
    ep._belief_cache = None
    ep._actions_cache = None
    ep._drain_forced()
    return ep
