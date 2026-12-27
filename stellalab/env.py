"""柔性星塔联合环境封装（100% 复用上游 JointEpisode 物理核，同时支持任意合法 36 槽配队预设）。"""
from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Sequence

from . import ensure_trainer_on_path
from .event_parity import filter_live_event_actions

POOL_LENGTHS = (3, 9, 3, 9, 3, 9)
_FLEX_JOINT_EPISODE_CLS = None


def _get_flex_joint_episode_cls():
    """惰性构造并注册 `JointEpisode` 轻量子类，在不修改 `upstream/*` 的前提下支持 `strict_live_events`。"""
    global _FLEX_JOINT_EPISODE_CLS
    if _FLEX_JOINT_EPISODE_CLS is None:
        ensure_trainer_on_path()
        from stella.joint_current.world import JointEpisode

        class FlexJointEpisode(JointEpisode):
            strict_live_events: bool = True

            @property
            def actions(self):
                acts = super().actions
                if self.strict_live_events:
                    return filter_live_event_actions(self.state.core, acts, strict_live_events=True)
                return acts

            def clone(self):
                cloned = super().clone()
                cloned.strict_live_events = self.strict_live_events
                return cloned

        FlexJointEpisode.__module__ = __name__
        FlexJointEpisode.__qualname__ = "FlexJointEpisode"
        globals()["FlexJointEpisode"] = FlexJointEpisode
        _FLEX_JOINT_EPISODE_CLS = FlexJointEpisode
    return _FLEX_JOINT_EPISODE_CLS


@dataclass(frozen=True)
class FlexPreset:
    """支持任意 36 槽合法目标(0..6)的预设对象（不局限于 4,960 目录的 84~132 级限制）。"""

    name: str
    pools: tuple[tuple[int, ...], ...]
    group: str = "custom"

    def __post_init__(self) -> None:
        ordered = tuple(tuple(int(v) for v in row) for row in self.pools)
        if tuple(len(row) for row in ordered) != POOL_LENGTHS:
            raise ValueError(f"Expected pool lengths {POOL_LENGTHS}, got {tuple(len(r) for r in ordered)}")
        if any(not (0 <= v <= 6) for row in ordered for v in row):
            raise ValueError("All potential target levels must be integers in 0..6")
        object.__setattr__(self, "pools", ordered)

    @property
    def cap(self) -> int:
        return sum(sum(row) for row in self.pools)

    def to_dict(self) -> dict:
        return {"name": self.name, "pools": [list(r) for r in self.pools], "group": self.group}


def make_joint_episode(
    pools: Sequence[Sequence[int]],
    seed: int,
    setup,
    *,
    name: str = "custom",
    group: str = "custom",
    config=None,
    concerto_weight: float = 2.0,
    strict_live_events: bool = True,
):
    """创建完整潜能+音符联合对局，底层物理核与随机流与上游 JointEpisode 逐比特一致。"""
    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim
    from stella.joint_current import note_kernel as nk
    from stella.joint_current.world import (
        JointRoot,
        NoteHistory,
        resolve_config,
    )
    from stella.presets import canonical_seed

    preset = FlexPreset(name, tuple(tuple(int(v) for v in r) for r in pools), group)
    if not 0.0 <= concerto_weight <= 5.0:
        raise ValueError("concerto_weight must be in [0, 5]")

    # 创建 JointEpisode 轻量子类实例：不触碰 4,960 目录硬校验，也不修改 upstream/*，保持其余状态与随机流 100% 同步
    ep_cls = _get_flex_joint_episode_cls()
    ep = object.__new__(ep_cls)
    ep.strict_live_events = bool(strict_live_events)
    ep.preset = preset
    ep.config = resolve_config(config)
    ep.steps = 0
    ep._rng = Random(int(seed))
    ep._note_rng = Random(canonical_seed("joint_current_notes", int(seed)))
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
    ep._drain_forced()
    return ep


def encode_pure_actions_flex(state, actions, *, force_flex: bool = False) -> "np.ndarray":
    """柔性版纯潜能动作特征编码器（与上游 encode_actions 逐字节一致，仅解除 72~144 cap 人工限制）。"""
    import math
    import numpy as np

    ensure_trainer_on_path()
    from integrated_r3.stella import features as uf
    from integrated_r3.stella.vendor import stella_sim as sim

    actions = tuple(actions)
    if not actions:
        return np.empty((0, uf.FEATURE_DIM), dtype=np.float32)

    # 若属于标准 4,960/R4 范围（72<=cap<=144 且单角色 18~54），直接复用原版加速缓存路径
    if not force_flex and 72 <= state.cap <= 144:
        try:
            return uf.encode_actions(state, actions)
        except ValueError:
            pass

    # 柔性路径：与 uf._encode_state 逐字段 100% 完全一致，仅解除单角色 >=18 与总 cap >=72 限制
    out = np.zeros(uf.STATE_DIM, dtype=np.float32)
    inventory, h_histogram, h_summary, h_counts, h_total = uf._inventory_features(state.H)
    pools, p_histogram, p_summary, p_counts, p_total = uf._pool_features(state.pools)
    histogram = h_histogram + p_histogram
    out[uf._slices["inventory"]] = inventory
    out[uf._slices["ordered_pools"]] = pools
    if tuple(a + b for a, b in zip(h_counts, p_counts)) != POOL_LENGTHS:
        raise ValueError("Public state does not retain all 36 original ordinary targets")
    if h_total + p_total != state.cap:
        raise ValueError("Public full target inventory disagrees with cap")
    out[uf._slices["original_histogram"]] = histogram.reshape(-1) / 9
    summary = out[uf._slices["inventory_summary"]].reshape(6, 8)
    summary[:, :5] = h_summary
    summary[:, 5:] = p_summary

    out[uf._slices["event_posterior"]] = uf._belief_features(state.eBel, (6, 4))
    out[uf._COIN_BELIEF_SLOTS] = uf._belief_features(state.cBel, (6, 4))
    uf._hot(out, "phase", state.phase, uf.PHASES)
    out[uf._slices["position"]] = (
        state.node / 46,
        state.floor / 20,
        state.shopOrdinal / 4,
        (46 - state.node) / 46,
        (20 - state.floor) / 20,
    )
    uf._hot(out, "return_phase", state.shopReturnPhase, uf.RETURNS)
    out[uf._slices["wallet"]] = (
        state.coins / 2000,
        math.copysign(math.log1p(abs(state.coins)), state.coins) / 10,
        state.freeEnhance,
        state.paidIndex / 6,
        *(n / 8 for row in state.stock for n in row),
        state.restocks / 2,
        state.firstInitial,
        sim.PRICES[min(state.paidIndex, 6)] / 740,
    )
    out[uf._slices["new_history"]] = state.P, state.Q, state.h / 10
    offers = out[uf._slices["offers"]].reshape(3, 31)
    for i, card in enumerate(state.offer):
        offers[i] = uf._card(card)
    if state.source is not None:
        src = state.source
        values = out[uf._slices["source"]]
        values[0] = 1
        values[1 + uf.RARITIES.index(src.rarity)] = 1
        values[4 + uf.MODES.index(src.roleMode)] = 1
        values[7 + src.boundRole] = 1
        values[11 + uf.RETURNS.index(src.returnPhase)] = 1
        values[14] = src.rerollAllowed
    for event in state.seen:
        out[uf._slices["seen_events"].start + uf.EVENTS.index(event)] = 1
    uf._hot(out, "event_id", state.eventId, (0, *uf.EVENTS))
    for option in state.eventOptions:
        out[uf._slices["event_options"].start + uf.OPTIONS.index(option)] = 1
    out[uf._slices["event_history"]] = state.k / 4, 0
    current_score = sim.score(state)
    out[uf._slices["objective"]] = state.cap / 144, current_score / 144, (state.cap - current_score) / 144
    out[uf._slices["affordability"]] = uf._affordability_features(state.coins)

    result = np.zeros((len(actions), uf.FEATURE_DIM), dtype=np.float32)
    result[:, : uf.STATE_DIM] = out
    preferred, common_prior = uf._menu_prior(state, actions, current_score)
    for i, action in enumerate(actions):
        row = result[i]
        card = state.offer[action.index - 1] if action.kind == "SELECT" else None
        event_id = state.eventId if action.kind in ("EVENT_OPTION", "SKIP_EVENT") else 0
        row[uf.STATE_DIM :] = uf._action_template(action, card, event_id)
        row[uf._ACTION_WALLET_INDEX] = (state.coins - action.price) / 2000
        row[uf.HEURISTIC_Q_INDEX] = (common_prior + 0.25 * (action == preferred)) / uf.TARGET_SCALE
    return result

