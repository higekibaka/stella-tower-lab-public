"""Zero-Leakage GPU Lockstep Search Engines for Paired Evaluation & ExIt Teacher Reuse.

Core guarantees & strict event alignment upgrades:
- Physical BLIND_SEED firewall (blocks BLIND_SEED=2026880000 +/- 60000 & +500000 unless explicitly unlocked).
- Zero-leakage public-state contract: every root decision consumes ONLY PublicStateSnapshot.from_joint_root(ep.state);
  every 2-ply inner search extracts ONLY PublicSnapshotC via stella_sim_inspect_env and spawns fresh independent
  particles via stella_sim_spawn_from_public (strict zero-clairvoyance).
- Permanent EVENT override ban: enabled_phases = ("PAGE", "ENHANCE_PAGE", "SHOP") across all GPU search arms
  (both root and 2-ply inner nodes).
- Hard Lv0-must6 unlock safeguard (`force_include_lv0_must6=True`): in PAGE phase within min_floor..max_floor,
  any unchosen SELECT action offering an unacquired (lv==0) must6 (target==6 in original_pools) card bypasses
  the max_q_gap trigger filter and is force-included in candidate rollouts regardless of Q-gap or top_k cap.
- Clean GPU search presets:
  * base
  * v31_f19_20_500ms  (min_floor=19, F19 K=2 M=16+16, F20 K<=3 M=16+32, no-EVENT, Lv0-must6 force-include)
  * v31_afk_2000ms    (min_floor=19, F19 K<=3 M=32+32, F20 K<=3 M=32+64, no-EVENT, Lv0-must6 force-include)
  * full_m128_no_event (F1~20, M=32+96=128, no-EVENT, Lv0-must6 force-include, segmented z-gate + p_grad guard, optional d_c1 >= -0.02 guard)
  * 2ply_f19_20       (zero-clairvoyance 2-ply, default min_floor=19, K1=3, M_outer=32, K2=2, M_inner=16, inner_q_gap=0.22, no-EVENT, Lv0-must6)
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import hashlib
import struct
import time
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

from stellalab import ensure_trainer_on_path
from stellalab.batch_policy import BatchedNumpyPolicy
from stellalab.features_joint import encode_joint_menu
from stellalab.native_sim import (
    EnvInspectC,
    NativeBatchSim,
    _C_DOUBLE_P,
    _C_INT32_P,
    _extract_setup_pools_and_concerto,
    _pack_belief_candidates,
    _pack_objective_config,
    _require_lib,
    _resolve_public_note_belief,
)
from stellalab.objectives import DEFAULT_UNIVERSAL_OBJECTIVE, ModifierBudget, TieredObjectiveConfig
from stellalab.online_search import (
    NativeRolloutBackend,
    OnlineSearchConfig,
    OnlineZGatedSearcher,
    PublicStateSnapshot,
    SearchDecision,
    ZGateConfig,
    evaluate_paired_candidates,
    make_search_preset,
)

DEV_SEED = 2026970000
BLIND_SEED = 2026880000
BLIND_SEED_BASES = (BLIND_SEED, BLIND_SEED + 500000)
BLIND_SEED_MARGIN = 60000

DEFAULT_GPU_SEARCH_PHASES: tuple[str, ...] = ("PAGE", "ENHANCE_PAGE", "SHOP")
_ALLOWED_INNER_PHASE_IDS: frozenset[int] = frozenset((5, 6, 8))  # PHASE_PAGE, PHASE_ENHANCE_PAGE, PHASE_SHOP

WAVE2_ARM_PRESETS: tuple[str, ...] = (
    "base",
    "v31_f19_20_500ms",
    "v31_afk_2000ms",
    "full_m128_no_event",
    "2ply_f19_20",
)


def guard_seed_base(seed_base: int, *, unlock_blind: bool = False) -> None:
    """Physically block BLIND_SEED (2026880000 / 2027380000 +/- 60000) unless explicitly unlocked."""
    if unlock_blind:
        return
    s = int(seed_base)
    for forbidden in BLIND_SEED_BASES:
        if s == forbidden or abs(s - forbidden) < BLIND_SEED_MARGIN:
            raise ValueError(
                f"FORBIDDEN BLIND_SEED RANGE ({forbidden} +/- {BLIND_SEED_MARGIN}) blocked for seed_base={s}. "
                f"Use DEV_SEED={DEV_SEED} for development/probing, or explicitly pass --unlock-blind-final-eval."
            )


def assert_dev_seed_only(seed_base: int) -> None:
    """Unconditionally block BLIND_SEED ranges (alias of guard_seed_base(unlock_blind=False))."""
    guard_seed_base(seed_base, unlock_blind=False)


def _assert_no_event_phase(enabled_phases: Sequence[str]) -> None:
    for ph in enabled_phases:
        if str(ph).upper() == "EVENT":
            raise ValueError(
                "EVENT overrides are permanently disabled in GPU search arms; "
                f"enabled_phases must be a subset of {DEFAULT_GPU_SEARCH_PHASES}, got {tuple(enabled_phases)!r}."
            )


def _assert_public_snapshot(snapshot: Any) -> None:
    if not isinstance(snapshot, PublicStateSnapshot):
        raise TypeError(f"Expected PublicStateSnapshot, got {type(snapshot).__name__}")
    if hasattr(snapshot, "_latent") or hasattr(snapshot, "_note_latent") or hasattr(snapshot, "_rng"):
        raise TypeError("Zero-leakage violation: private latent/rng fields detected!")


def find_lv0_must6_action_indices(
    snapshot: PublicStateSnapshot,
    actions: Sequence[Any],
) -> tuple[int, ...]:
    """Identify SELECT action indices in PAGE phase offering an unacquired (lv==0) must6 (target==6) card.

    Matches exact offer tuple layout `(is_new, role, quality, target, old_lv, new_lv, pool_idx)`:
    - phase == "PAGE"
    - action.kind == "SELECT", 1 <= action.index <= len(core.offer)
    - old_lv == 0 and target == 6 (verified against original_pools when present)
    """
    core = snapshot.core
    if str(core.phase) != "PAGE":
        return ()
    offer = getattr(core, "offer", ()) or ()
    if not offer:
        return ()
    orig_pools = getattr(snapshot, "original_pools", ()) or ()
    out: list[int] = []
    for idx, act in enumerate(actions):
        if str(act.kind) != "SELECT":
            continue
        slot = int(getattr(act, "index", 0)) - 1
        if not (0 <= slot < len(offer)):
            continue
        _is_new, role, quality, target, old_lv, _new_lv, _pool_idx = offer[slot]
        if int(old_lv) != 0 or int(target) != 6:
            continue
        if orig_pools:
            p_slot = 2 * (int(role) - 1) + (int(quality) - 1)
            if 0 <= p_slot < len(orig_pools) and 6 not in orig_pools[p_slot]:
                continue
        out.append(int(idx))
    return tuple(out)


def find_lv0_must6_from_inspect(
    ins: EnvInspectC,
    original_pools: Sequence[Sequence[int]] = (),
) -> tuple[int, ...]:
    """Identify SELECT action indices in C++ EnvInspectC offering an unacquired (lv==0) must6 (target==6) card."""
    if int(ins.pub.phase) != 5:  # PHASE_PAGE
        return ()
    n_act = int(ins.act_count)
    n_off = int(ins.pub.offer_count)
    if n_act <= 0 or n_off <= 0:
        return ()
    out: list[int] = []
    for ai in range(n_act):
        a_off = ai * 5
        if int(ins.actions[a_off + 0]) != 0:  # JK_SELECT
            continue
        slot = int(ins.actions[a_off + 1]) - 1
        if not (0 <= slot < n_off):
            continue
        o_off = slot * 7
        role = int(ins.pub.offer_rows[o_off + 1])
        quality = int(ins.pub.offer_rows[o_off + 2])
        target = int(ins.pub.offer_rows[o_off + 3])
        old_lv = int(ins.pub.offer_rows[o_off + 4])
        if old_lv != 0 or target != 6:
            continue
        if original_pools:
            p_slot = 2 * (role - 1) + (quality - 1)
            if 0 <= p_slot < len(original_pools) and 6 not in original_pools[p_slot]:
                continue
        out.append(int(ai))
    return tuple(out)


def _apply_dc1_guard(
    ovr_final: bool,
    best_k_final: int,
    z_final: float,
    c1_mat: np.ndarray,
    min_dc1_guard: float | None,
) -> tuple[bool, int, float]:
    """Optional c1 regression guard: veto override if mean(c1_cand - c1_base) < min_dc1_guard."""
    if (not ovr_final) or best_k_final <= 0 or min_dc1_guard is None:
        return ovr_final, best_k_final, z_final
    mean_dc1 = float((c1_mat[best_k_final] - c1_mat[0]).mean())
    if mean_dc1 < float(min_dc1_guard) - 1e-12:
        return False, 0, 0.0
    return ovr_final, best_k_final, z_final


_BATTLE_PREFIX_CACHE: list[int] | None = None


def count_battles_before_node(node: int) -> int:
    global _BATTLE_PREFIX_CACHE
    if _BATTLE_PREFIX_CACHE is None:
        ensure_trainer_on_path()
        from integrated_r3.stella.vendor import stella_sim as sim

        pref = [0]
        cnt = 0
        for kind, _fl, _arg in sim.ROUTE:
            if kind == "BATTLE":
                cnt += 1
            pref.append(cnt)
        _BATTLE_PREFIX_CACHE = pref
    idx = max(0, min(int(node) - 1, len(_BATTLE_PREFIX_CACHE) - 1))
    return _BATTLE_PREFIX_CACHE[idx]


def resolve_segmented_zgate(
    floor: int,
    p_grad: float,
    *,
    se_g_floor: float = 0.025,
    se_r_floor: float = 0.8,
    require_stage2_nonneg: bool = True,
) -> ZGateConfig:
    """Floor- & p_grad-segmented risk-gated Z-gate suppressing early-floor W->L variance."""
    fl = int(floor)
    pg = float(p_grad)
    if fl <= 14:
        if pg >= 0.70:
            # High-p_grad guard: strict z_g>=2.6, min_dg>=0.12, disable reward-only override unless mean_dg>=0.03
            return ZGateConfig(
                stage1_z_g=1.2,
                stage1_min_dg=0.06,
                stage1_z_r=1.8,
                stage1_min_dr=2.5,
                z_g_thresh=2.6,
                min_dg=0.12,
                z_r_thresh=3.2,
                min_dr=4.5,
                min_dg_for_r_override=0.03,
                se_g_floor=se_g_floor,
                se_r_floor=se_r_floor,
                require_stage2_nonneg=require_stage2_nonneg,
            )
        return ZGateConfig(
            stage1_z_g=1.0,
            stage1_min_dg=0.05,
            stage1_z_r=1.5,
            stage1_min_dr=2.0,
            z_g_thresh=2.2,
            min_dg=0.10,
            z_r_thresh=2.8,
            min_dr=4.0,
            min_dg_for_r_override=0.0,
            se_g_floor=se_g_floor,
            se_r_floor=se_r_floor,
            require_stage2_nonneg=require_stage2_nonneg,
        )
    if fl <= 18:
        if pg >= 0.75:
            return ZGateConfig(
                stage1_z_g=1.0,
                stage1_min_dg=0.05,
                stage1_z_r=1.5,
                stage1_min_dr=2.0,
                z_g_thresh=2.2,
                min_dg=0.10,
                z_r_thresh=2.6,
                min_dr=3.5,
                min_dg_for_r_override=0.02,
                se_g_floor=se_g_floor,
                se_r_floor=se_r_floor,
                require_stage2_nonneg=require_stage2_nonneg,
            )
        return ZGateConfig(
            stage1_z_g=1.0,
            stage1_min_dg=0.05,
            stage1_z_r=1.5,
            stage1_min_dr=2.0,
            z_g_thresh=1.8,
            min_dg=0.08,
            z_r_thresh=2.3,
            min_dr=3.0,
            min_dg_for_r_override=0.0,
            se_g_floor=se_g_floor,
            se_r_floor=se_r_floor,
            require_stage2_nonneg=require_stage2_nonneg,
        )
    # F19~20
    return ZGateConfig(
        stage1_z_g=1.0,
        stage1_min_dg=0.04,
        stage1_z_r=1.5,
        stage1_min_dr=2.0,
        z_g_thresh=1.5,
        min_dg=0.05,
        z_r_thresh=2.0,
        min_dr=2.5,
        min_dg_for_r_override=-1e-6,
        se_g_floor=se_g_floor,
        se_r_floor=se_r_floor,
        require_stage2_nonneg=require_stage2_nonneg,
    )


def fast_forward_trivial(handle: NativeBatchSim) -> tuple[np.ndarray, int]:
    """Fast-forward all active envs with <= 1 legal action until every active env has >= 2 actions or END."""
    triv_steps = 0
    while True:
        active = handle.active_indices()
        if active.size == 0:
            return active, triv_steps
        act_counts = handle.status()["act_counts"][active]
        triv_mask = act_counts <= 1
        if not bool(np.any(triv_mask)):
            return active, triv_steps
        triv_idx = active[triv_mask]
        handle.batch_step(np.zeros(triv_idx.size, dtype=np.int32), active_indices=triv_idx)
        triv_steps += 1


def rollout_handles_lockstep(
    handles: Sequence[NativeBatchSim],
    rollout_policy: Any,
    *,
    max_gpu_batch: int = 1024,
    deadline: float | None = None,
) -> dict[str, int | bool]:
    """Roll out 1 or many NativeBatchSim handles in lockstep using mega-batched CUDA FP16 inference."""
    live = list(handles)
    steps_done = 0
    nn_forwards = 0
    max_batch_seen = 0
    deadline_hit = False

    while live:
        if deadline is not None and time.perf_counter() >= deadline:
            deadline_hit = True
            break

        next_live: list[NativeBatchSim] = []
        active_list: list[tuple[NativeBatchSim, np.ndarray]] = []
        for h in live:
            act, _ = fast_forward_trivial(h)
            if act.size > 0:
                next_live.append(h)
                active_list.append((h, act))
        live = next_live
        if not active_list:
            break

        # Fast path: single handle
        if len(active_list) == 1:
            h, act = active_list[0]
            b = int(act.size)
            if b > max_batch_seen:
                max_batch_seen = b
            enc = h.batch_encode_menus(active_indices=act)
            chosen = rollout_policy.choose_actions_batch(
                enc["pure_rows"],
                enc["pure_offsets"],
                enc["cond_state"],
                enc["cond_actions"],
                enc["joint_to_pure"],
                enc["act_offsets"],
            )
            nn_forwards += b
            h.batch_step(chosen, active_indices=act)
            steps_done += 1
            continue

        # Multi-handle mega-batch path (chunks of up to max_gpu_batch menus)
        chunk_handles: list[tuple[NativeBatchSim, np.ndarray, dict[str, np.ndarray]]] = []
        chunk_b = 0

        def _flush_chunk() -> None:
            nonlocal nn_forwards, max_batch_seen
            if not chunk_handles:
                return
            total_b = sum(int(a.size) for _, a, _ in chunk_handles)
            if total_b > max_batch_seen:
                max_batch_seen = total_b

            pure_rows_all = np.concatenate([e["pure_rows"] for _, _, e in chunk_handles], axis=0)
            cond_state_all = np.concatenate([e["cond_state"] for _, _, e in chunk_handles], axis=0)
            cond_actions_all = np.concatenate([e["cond_actions"] for _, _, e in chunk_handles], axis=0)
            j2p_all = np.concatenate([e["joint_to_pure"] for _, _, e in chunk_handles], axis=0)

            p_off_parts = [np.zeros(1, dtype=np.int64)]
            a_off_parts = [np.zeros(1, dtype=np.int64)]
            p_cur = 0
            a_cur = 0
            for _, _, e in chunk_handles:
                po = e["pure_offsets"].astype(np.int64, copy=False)
                ao = e["act_offsets"].astype(np.int64, copy=False)
                p_off_parts.append(po[1:] + p_cur)
                a_off_parts.append(ao[1:] + a_cur)
                p_cur += int(po[-1])
                a_cur += int(ao[-1])
            p_off_all = np.concatenate(p_off_parts, axis=0)
            a_off_all = np.concatenate(a_off_parts, axis=0)

            chosen_all = rollout_policy.choose_actions_batch(
                pure_rows_all,
                p_off_all,
                cond_state_all,
                cond_actions_all,
                j2p_all,
                a_off_all,
            )
            nn_forwards += total_b

            cursor = 0
            for h_i, act_i, _ in chunk_handles:
                cnt = int(act_i.size)
                h_i.batch_step(chosen_all[cursor : cursor + cnt], active_indices=act_i)
                cursor += cnt

        for h, act in active_list:
            b_i = int(act.size)
            if chunk_handles and (chunk_b + b_i) > max_gpu_batch:
                _flush_chunk()
                chunk_handles = []
                chunk_b = 0
            enc = h.batch_encode_menus(active_indices=act)
            chunk_handles.append((h, act, enc))
            chunk_b += b_i

        if chunk_handles:
            _flush_chunk()
        steps_done += 1

    return {
        "steps_done": steps_done,
        "nn_forwards": nn_forwards,
        "max_batch_seen": max_batch_seen,
        "deadline_hit": deadline_hit,
    }


def _distinct_order_from_inspect(ins: EnvInspectC, q: np.ndarray) -> list[int]:
    """Deduplicate identical SHOP drinks/notes directly from C++ EnvInspectC (strictly public)."""
    n_act = int(ins.act_count)
    if n_act <= 0:
        return []
    qty_by_sid: dict[int, int] = {}
    for gi in range(int(ins.pub.goods_count)):
        off = gi * 10
        if ins.pub.goods_rows[off + 9] == 0:  # not purchased
            qty_by_sid[int(ins.pub.goods_rows[off + 0])] = int(ins.pub.goods_rows[off + 3])

    def _key(i: int) -> tuple:
        off = i * 5
        k = int(ins.actions[off + 0])
        idx = int(ins.actions[off + 1])
        price = int(ins.actions[off + 2])
        atype = int(ins.actions[off + 3])
        if k == 2:  # JK_BUY
            return (2, price, atype)
        if k == 3:  # JK_BUY_NOTE
            sid = int(ins.actions[off + 4])
            return (3, atype, price, qty_by_sid.get(sid, 0))
        return (k, idx, price, atype)

    base_idx = int(np.argmax(q[:n_act]))
    order = sorted(range(n_act), key=lambda i: (-float(q[i]), i))
    out = [base_idx]
    seen = {_key(base_idx)}
    for idx in order:
        if idx == base_idx:
            continue
        ek = _key(idx)
        if ek in seen:
            continue
        seen.add(ek)
        out.append(int(idx))
    return out


# ============================================================================
# Reference CPU Fused v3 Builder (optional compatibility helper)
# ============================================================================

def build_arm1_v3_searcher(
    root_policy: BatchedNumpyPolicy,
    rules: Any,
    *,
    num_threads: int = 4,
    budget_ms: float = 500.0,
) -> tuple[OnlineZGatedSearcher, NativeRolloutBackend, OnlineSearchConfig]:
    """Build official f19_20_hybrid_500ms searcher via NativeRolloutBackend (FP32 fused C++17)."""
    cfg = make_search_preset(
        "f19_20_hybrid_500ms",
        budget_ms=budget_ms,
        safety_margin_ms=30.0,
        num_threads=num_threads,
    )
    backend = NativeRolloutBackend(
        rules=rules,
        nn_precision="fp32",
        num_threads=num_threads,
        use_fused_rollout=True,
    )
    searcher = OnlineZGatedSearcher(root_policy, backend, cfg)
    return searcher, backend, cfg


# ============================================================================
# 1-Ply GPU Lockstep Engine (v31_f19_20_500ms / v31_afk_2000ms / full_m128_no_event)
# ============================================================================

@dataclass(frozen=True)
class FullM128Config:
    enabled_phases: tuple[str, ...] = DEFAULT_GPU_SEARCH_PHASES
    min_floor: int = 1
    max_floor: int = 20
    top_k: int = 3
    max_candidate_q_gap: float = 2.0
    m1: int = 32
    m2: int = 96
    max_q_gap_by_phase: Mapping[str, float] = field(
        default_factory=lambda: {"PAGE": 0.35, "ENHANCE_PAGE": 0.65, "SHOP": 0.18}
    )
    trigger_on_fatal_slot: bool = True
    late_reroll_q_gap: float = 0.60
    force_include_lv0_must6: bool = True
    budget_ms: float = 60000.0
    base_seed: int = 20261208
    se_g_floor: float = 0.025
    se_r_floor: float = 0.8
    # Optional floor schedule & fixed z-gate (used by v31_f19_20_500ms / v31_afk_2000ms on GPU lockstep)
    floor_schedule: tuple[tuple[int, int, int, int, int], ...] | None = None
    fixed_zgate: ZGateConfig | None = None
    # Optional c1 regression risk guard (e.g. -0.02 vetoes overrides dropping mean all_concerto_lv1 by >2pp)
    min_dc1_guard: float | None = None

    def __post_init__(self) -> None:
        _assert_no_event_phase(self.enabled_phases)


class TorchFullTowerSearcher:
    """Two-stage CRN GPU lockstep searcher (supports full-tower segmented Z-gate & v3.1/AFK fixed presets)."""

    def __init__(
        self,
        root_policy: BatchedNumpyPolicy,
        rollout_policy: Any,
        rules: Any,
        config: FullM128Config = FullM128Config(),
    ) -> None:
        _assert_no_event_phase(config.enabled_phases)
        self.root_policy = root_policy
        self.rollout_policy = rollout_policy
        self.rules = rules
        self.config = config
        self.backend = NativeRolloutBackend(rules=rules, use_fused_rollout=False)

    def _check_trigger(
        self,
        snapshot: PublicStateSnapshot,
        actions: Sequence[Any],
        feat: Mapping[str, np.ndarray],
        q: np.ndarray,
        distinct_order: Sequence[int],
    ) -> tuple[bool, str]:
        cfg = self.config
        if len(distinct_order) < 2:
            return False, "few_distinct_actions"
        phase = str(snapshot.core.phase)
        floor = int(snapshot.core.floor)
        if phase == "EVENT":
            return False, "event_disabled"
        if phase not in cfg.enabled_phases:
            return False, f"phase_filtered:{phase}"
        if not (cfg.min_floor <= floor <= cfg.max_floor):
            return False, f"floor_filtered:{floor}"

        if cfg.force_include_lv0_must6:
            lv0_set = set(find_lv0_must6_action_indices(snapshot, actions))
            if any(idx in lv0_set for idx in distinct_order[1:]):
                return True, "lv0_must6_offer"

        ca = feat["cond_actions"]
        if cfg.trigger_on_fatal_slot and ca.shape[1] > 77 and bool((ca[:, 77] > 0.5).any()):
            return True, "fatal_slot_877"

        base_q = float(q[distinct_order[0]])
        if cfg.late_reroll_q_gap > 0.0 and phase == "PAGE" and floor >= 12:
            for idx in distinct_order[1:]:
                if str(actions[idx].kind) == "REROLL" and (base_q - float(q[idx])) <= cfg.late_reroll_q_gap:
                    return True, "late_reroll_close"

        gap_thr = cfg.max_q_gap_by_phase.get(phase, 0.50)
        q_gap = base_q - float(q[distinct_order[1]])
        if q_gap <= gap_thr:
            return True, f"q_gap:{q_gap:.3f}"
        return False, f"q_gap_wide:{q_gap:.3f}"

    def _resolve_budget(self, floor: int) -> tuple[int, int, int]:
        if self.config.floor_schedule:
            fl = int(floor)
            for f_lo, f_hi, k, m1, m2 in self.config.floor_schedule:
                if f_lo <= fl <= f_hi:
                    return int(k), int(m1), int(m2)
        return int(self.config.top_k), int(self.config.m1), int(self.config.m2)

    def _select_candidates(
        self,
        q: np.ndarray,
        distinct_order: Sequence[int],
        *,
        top_k: int | None = None,
        snapshot: PublicStateSnapshot | None = None,
        actions: Sequence[Any] | None = None,
    ) -> tuple[int, ...]:
        eff_k = int(self.config.top_k) if top_k is None else int(top_k)
        base_idx = int(distinct_order[0])
        base_q = float(q[base_idx])
        cands = [base_idx]
        for idx in distinct_order[1:]:
            if (base_q - float(q[idx])) > self.config.max_candidate_q_gap:
                continue
            cands.append(int(idx))
            if len(cands) >= eff_k:
                break

        if self.config.force_include_lv0_must6 and snapshot is not None and actions is not None:
            lv0_set = set(find_lv0_must6_action_indices(snapshot, actions))
            if lv0_set:
                for idx in distinct_order[1:]:
                    if idx in lv0_set and int(idx) not in cands:
                        cands.append(int(idx))
        return tuple(cands)

    def _rollout_stage(
        self,
        snapshot: PublicStateSnapshot,
        actions: Sequence[Any],
        budget: ModifierBudget,
        objective_cfg: TieredObjectiveConfig,
        candidate_indices: Sequence[int],
        num_particles: int,
        crn_seed: int,
        deadline: float | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, tuple[int, ...], int, int, bool]:
        m = int(num_particles)
        src_handle = self.backend.spawn_from_public_state(snapshot, budget, objective_cfg, m, crn_seed)
        roll_handle = None
        try:
            caller_cands = [actions[idx] for idx in candidate_indices]
            sim_idx_arr = np.asarray(self.backend.resolve_root_action_indices(src_handle, caller_cands), dtype=np.int64)
            if sim_idx_arr.size < 2 or int(sim_idx_arr[0]) < 0:
                return None, None, None, tuple(candidate_indices), 0, 0, False
            valid_pairs = [(int(c), int(s)) for c, s in zip(candidate_indices, sim_idx_arr) if int(s) >= 0]
            if len(valid_pairs) < 2:
                return None, None, None, tuple(candidate_indices), 0, 0, False
            matched_cands = tuple(c for c, _ in valid_pairs)
            sim_cands = np.asarray([s for _, s in valid_pairs], dtype=np.int32)
            k = len(matched_cands)

            roll_handle = src_handle.clone_batch(k)
            src_handle.close()
            src_handle = None

            init_acts = np.repeat(sim_cands, m)
            roll_handle.batch_step(init_acts, active_indices=np.arange(k * m, dtype=np.int32))
            stats = rollout_handles_lockstep([roll_handle], self.rollout_policy, deadline=deadline)
            if stats["deadline_hit"] or roll_handle.active_indices().size > 0:
                return None, None, None, matched_cands, 1 + int(stats["steps_done"]), int(stats["nn_forwards"]), True

            te = roll_handle.batch_terminal_eval()
            g_mat = np.asarray(te["graduated"], dtype=np.float64).reshape(k, m)
            r_mat = np.asarray(te["reward"], dtype=np.float64).reshape(k, m)
            c1_mat = np.asarray(te["all_concerto_lv1"], dtype=np.float64).reshape(k, m)
            return g_mat, r_mat, c1_mat, matched_cands, 1 + int(stats["steps_done"]), int(stats["nn_forwards"]), False
        finally:
            if src_handle is not None:
                src_handle.close()
            if roll_handle is not None:
                roll_handle.close()

    def decide(
        self,
        snapshot: PublicStateSnapshot,
        actions: Sequence[Any],
        rules: Any,
        budget: ModifierBudget,
        objective_cfg: TieredObjectiveConfig = DEFAULT_UNIVERSAL_OBJECTIVE,
        *,
        enforce_deadline: bool = True,
    ) -> SearchDecision:
        _assert_public_snapshot(snapshot)
        t0 = time.perf_counter()
        deadline = (t0 + self.config.budget_ms / 1000.0) if enforce_deadline else None
        actions = tuple(actions)

        view = SimpleNamespace(
            core=snapshot.core,
            notes=snapshot.notes,
            setup=snapshot.setup,
            goods=snapshot.goods,
            event_option_cnt=snapshot.event_option_cnt,
        )
        feat = encode_joint_menu(view, actions, rules, budget, use_fast_cpp=True)
        pred = self.root_policy.predict_encoded(feat)
        q = pred["q"]
        v_state = float(pred["v_state"])
        sp = pred["state_probs"]
        p_grad = float(sp[0])
        base_idx = int(np.argmax(q))
        distinct_order = OnlineZGatedSearcher._distinct_ordered_indices(snapshot, actions, q, base_idx)

        triggered, reason = self._check_trigger(snapshot, actions, feat, q, distinct_order)
        if not triggered:
            return SearchDecision(
                action_index=base_idx, base_action_index=base_idx,
                override_applied=False, search_triggered=False, trigger_reason=reason,
                q_values=q, v_state=v_state, state_probs=sp, candidate_indices=(base_idx,),
                stage1_particles=0, stage2_particles=0, rollout_steps=0, nn_forwards=1,
                deadline_hit=False, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        fl = int(snapshot.core.floor)
        eff_k, eff_m1, eff_m2 = self._resolve_budget(fl)
        cands = self._select_candidates(q, distinct_order, top_k=eff_k, snapshot=snapshot, actions=actions)
        if len(cands) <= 1:
            return SearchDecision(
                action_index=base_idx, base_action_index=base_idx,
                override_applied=False, search_triggered=False, trigger_reason="single_cand",
                q_values=q, v_state=v_state, state_probs=sp, candidate_indices=cands,
                stage1_particles=0, stage2_particles=0, rollout_steps=0, nn_forwards=1,
                deadline_hit=False, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        zgate = (
            self.config.fixed_zgate
            if self.config.fixed_zgate is not None
            else resolve_segmented_zgate(
                fl, p_grad,
                se_g_floor=self.config.se_g_floor, se_r_floor=self.config.se_r_floor,
                require_stage2_nonneg=True,
            )
        )
        crn_seed = snapshot.public_fingerprint_seed(self.config.base_seed)

        # Stage 1: K * eff_m1
        g1, r1, c1_1, cands, steps1, fwd1, hit1 = self._rollout_stage(
            snapshot, actions, budget, objective_cfg, cands, eff_m1, crn_seed, deadline
        )
        total_steps = steps1
        total_fwd = 1 + fwd1
        if g1 is None or r1 is None or c1_1 is None:
            return SearchDecision(
                action_index=base_idx, base_action_index=base_idx,
                override_applied=False, search_triggered=True, trigger_reason=reason,
                q_values=q, v_state=v_state, state_probs=sp, candidate_indices=cands,
                stage1_particles=0, stage2_particles=0, rollout_steps=total_steps, nn_forwards=total_fwd,
                deadline_hit=bool(hit1), elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        ovr1, best_k1, z1, stats1 = evaluate_paired_candidates(g1, r1, cands, zgate)
        if eff_m2 <= 0:
            ovr1, best_k1, z1 = _apply_dc1_guard(ovr1, best_k1, z1, c1_1, self.config.min_dc1_guard)
            chosen_idx = cands[best_k1] if ovr1 else base_idx
            return SearchDecision(
                action_index=int(chosen_idx), base_action_index=base_idx,
                override_applied=bool(ovr1), search_triggered=True, trigger_reason=reason,
                q_values=q, v_state=v_state, state_probs=sp, candidate_indices=cands,
                stage1_particles=eff_m1, stage2_particles=0, rollout_steps=total_steps, nn_forwards=total_fwd,
                deadline_hit=bool(hit1), elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                challenger_stats=stats1, chosen_z=float(z1 if ovr1 else 0.0),
            )

        screened = [(ci + 1, st) for ci, st in enumerate(stats1) if st.passes_screen]
        if not screened:
            return SearchDecision(
                action_index=base_idx, base_action_index=base_idx,
                override_applied=False, search_triggered=True, trigger_reason=reason,
                q_values=q, v_state=v_state, state_probs=sp, candidate_indices=cands,
                stage1_particles=eff_m1, stage2_particles=0, rollout_steps=total_steps, nn_forwards=total_fwd,
                deadline_hit=bool(hit1), elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                challenger_stats=stats1, chosen_z=0.0,
            )

        # Stage 2: 2 * eff_m2 (total M = eff_m1 + eff_m2)
        best_screen_k, _ = max(screened, key=lambda pair: (pair[1].mean_dg, pair[1].mean_dr))
        pair_cands = (cands[0], cands[best_screen_k])
        g2, r2, c1_2, pair_cands, steps2, fwd2, hit2 = self._rollout_stage(
            snapshot, actions, budget, objective_cfg, pair_cands, eff_m2, crn_seed + eff_m1, deadline
        )
        total_steps += steps2
        total_fwd += fwd2
        if g2 is None or r2 is None or c1_2 is None:
            return SearchDecision(
                action_index=base_idx, base_action_index=base_idx,
                override_applied=False, search_triggered=True, trigger_reason=reason,
                q_values=q, v_state=v_state, state_probs=sp, candidate_indices=cands,
                stage1_particles=eff_m1, stage2_particles=0, rollout_steps=total_steps, nn_forwards=total_fwd,
                deadline_hit=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                challenger_stats=stats1, chosen_z=0.0,
            )

        g_pair = np.concatenate((g1[[0, best_screen_k], :], g2), axis=1)
        r_pair = np.concatenate((r1[[0, best_screen_k], :], r2), axis=1)
        c1_pair = np.concatenate((c1_1[[0, best_screen_k], :], c1_2), axis=1)
        ovr_final, best_k_final, z_final, stats_final = evaluate_paired_candidates(g_pair, r_pair, pair_cands, zgate)
        if ovr_final and zgate.require_stage2_nonneg:
            s2_dg = float((g2[1] - g2[0]).mean())
            s2_dr = float((r2[1] - r2[0]).mean())
            if s2_dg < -1e-6 or (abs(s2_dg) <= 1e-6 and s2_dr <= 0.0):
                ovr_final = False
                best_k_final = 0
                z_final = 0.0
        ovr_final, best_k_final, z_final = _apply_dc1_guard(
            ovr_final, best_k_final, z_final, c1_pair, self.config.min_dc1_guard
        )

        chosen_idx = pair_cands[best_k_final] if ovr_final else base_idx
        return SearchDecision(
            action_index=int(chosen_idx), base_action_index=base_idx,
            override_applied=bool(ovr_final), search_triggered=True, trigger_reason=reason,
            q_values=q, v_state=v_state, state_probs=sp, candidate_indices=pair_cands,
            stage1_particles=eff_m1, stage2_particles=eff_m2,
            rollout_steps=total_steps, nn_forwards=total_fwd,
            deadline_hit=bool(hit1 or hit2), elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            challenger_stats=stats_final, chosen_z=float(z_final if ovr_final else 0.0),
        )


# ============================================================================
# Zero-Clairvoyance Massively Batched 2-Ply MCTS (default min_floor=19)
# ============================================================================

@dataclass(frozen=True)
class TwoPlyMCTSConfig:
    enabled_phases: tuple[str, ...] = DEFAULT_GPU_SEARCH_PHASES
    min_floor: int = 19
    max_floor: int = 20
    k1: int = 3
    m_outer: int = 32
    k2: int = 2
    m_inner: int = 16
    max_candidate_q_gap_root: float = 0.80
    max_candidate_q_gap_inner: float = 0.80
    max_q_gap_by_phase: Mapping[str, float] = field(
        default_factory=lambda: {"PAGE": 0.28, "ENHANCE_PAGE": 0.55, "SHOP": 0.15}
    )
    inner_q_gap: float = 0.22
    trigger_on_fatal_slot: bool = True
    late_reroll_q_gap: float = 0.45
    force_include_lv0_must6: bool = True
    max_gpu_batch: int = 2048
    budget_ms: float = 120000.0
    base_seed: int = 20261208
    root_se_g_floor: float = 0.035
    root_se_r_floor: float = 1.0
    min_dc1_guard: float | None = None
    inner_zgate: ZGateConfig = field(
        default_factory=lambda: ZGateConfig(
            z_g_thresh=1.5,
            min_dg=0.06,
            z_r_thresh=2.0,
            min_dr=2.5,
            min_dg_for_r_override=-1e-6,
            se_g_floor=0.04,
            se_r_floor=1.0,
            require_stage2_nonneg=False,
        )
    )

    def __post_init__(self) -> None:
        _assert_no_event_phase(self.enabled_phases)


class TwoPlyZeroClairvoyanceSearcher:
    """Unbiased zero-clairvoyance 2-ply deep tree search on CUDA FP16 (no-EVENT + Lv0-must6 safeguard)."""

    def __init__(
        self,
        root_policy: BatchedNumpyPolicy,
        rollout_policy: Any,
        rules: Any,
        config: TwoPlyMCTSConfig = TwoPlyMCTSConfig(),
    ) -> None:
        _assert_no_event_phase(config.enabled_phases)
        self.root_policy = root_policy
        self.rollout_policy = rollout_policy
        self.rules = rules
        self.config = config
        self.backend = NativeRolloutBackend(rules=rules, use_fused_rollout=False)
        self._lib = _require_lib()
        self.inner_searches_total = 0
        self.inner_overrides_total = 0
        self.inner_max_batch = 0

    def reset_telemetry(self) -> None:
        self.inner_searches_total = 0
        self.inner_overrides_total = 0
        self.inner_max_batch = 0

    def _check_root_trigger(
        self,
        snapshot: PublicStateSnapshot,
        actions: Sequence[Any],
        feat: Mapping[str, np.ndarray],
        q: np.ndarray,
        distinct_order: Sequence[int],
    ) -> tuple[bool, str]:
        cfg = self.config
        if len(distinct_order) < 2:
            return False, "few_distinct_actions"
        phase = str(snapshot.core.phase)
        floor = int(snapshot.core.floor)
        if phase == "EVENT":
            return False, "event_disabled"
        if phase not in cfg.enabled_phases:
            return False, f"phase_filtered:{phase}"
        if not (cfg.min_floor <= floor <= cfg.max_floor):
            return False, f"floor_filtered:{floor}"

        if cfg.force_include_lv0_must6:
            lv0_set = set(find_lv0_must6_action_indices(snapshot, actions))
            if any(idx in lv0_set for idx in distinct_order[1:]):
                return True, "lv0_must6_offer"

        ca = feat["cond_actions"]
        if cfg.trigger_on_fatal_slot and ca.shape[1] > 77 and bool((ca[:, 77] > 0.5).any()):
            return True, "fatal_slot_877"

        base_q = float(q[distinct_order[0]])
        if phase == "PAGE" and floor >= 12:
            for idx in distinct_order[1:]:
                if str(actions[idx].kind) == "REROLL" and (base_q - float(q[idx])) <= cfg.late_reroll_q_gap:
                    return True, "late_reroll_close"

        gap_thr = cfg.max_q_gap_by_phase.get(phase, 0.55)
        q_gap = base_q - float(q[distinct_order[1]])
        if q_gap <= gap_thr:
            return True, f"q_gap:{q_gap:.3f}"
        return False, f"q_gap_wide:{q_gap:.3f}"

    def _select_root_cands(
        self,
        q: np.ndarray,
        distinct_order: Sequence[int],
        *,
        snapshot: PublicStateSnapshot | None = None,
        actions: Sequence[Any] | None = None,
    ) -> tuple[int, ...]:
        base_idx = int(distinct_order[0])
        base_q = float(q[base_idx])
        cands = [base_idx]
        for idx in distinct_order[1:]:
            if (base_q - float(q[idx])) > self.config.max_candidate_q_gap_root:
                continue
            cands.append(int(idx))
            if len(cands) >= self.config.k1:
                break

        if self.config.force_include_lv0_must6 and snapshot is not None and actions is not None:
            lv0_set = set(find_lv0_must6_action_indices(snapshot, actions))
            if lv0_set:
                for idx in distinct_order[1:]:
                    if idx in lv0_set and int(idx) not in cands:
                        cands.append(int(idx))
        return tuple(cands)

    def _spawn_inner_from_public_c(
        self,
        pub_snap: Any,
        packed_setup: dict[str, Any],
        obj_c: Any,
        budget: ModifierBudget,
        cand_arr: np.ndarray | None,
        w_arr: np.ndarray | None,
        proc_arr: np.ndarray | None,
        num_particles: int,
        inner_seed: int,
    ) -> NativeBatchSim:
        """Spawn fresh independent particles STRICTLY from C++ PublicSnapshotC (zero clairvoyance)."""
        p_D = packed_setup["pool_D"]
        p_C = packed_setup["pool_C"]
        p_N = packed_setup["pool_N"]
        n_cand = 0 if (w_arr is None or cand_arr is None) else len(w_arr)
        h_ptr = self._lib.stella_sim_spawn_from_public(
            ctypes.byref(pub_snap),
            len(p_D), p_D.ctypes.data_as(_C_INT32_P) if len(p_D) else None,
            len(p_C), p_C.ctypes.data_as(_C_INT32_P) if len(p_C) else None,
            len(p_N), p_N.ctypes.data_as(_C_INT32_P) if len(p_N) else None,
            packed_setup["g_count"],
            packed_setup["group_tier_offsets"].ctypes.data_as(_C_INT32_P),
            packed_setup["tier_req_offsets"].ctypes.data_as(_C_INT32_P),
            packed_setup["req_note_idx"].ctypes.data_as(_C_INT32_P),
            packed_setup["req_cnt"].ctypes.data_as(_C_INT32_P),
            packed_setup["tier_scores"].ctypes.data_as(_C_INT32_P),
            ctypes.byref(obj_c),
            int(budget.pot_budget),
            int(budget.note_budget),
            n_cand,
            cand_arr.ctypes.data_as(_C_INT32_P) if n_cand > 0 else None,
            w_arr.ctypes.data_as(_C_DOUBLE_P) if n_cand > 0 else None,
            len(proc_arr) if (n_cand > 0 and proc_arr is not None) else 0,
            proc_arr.ctypes.data_as(_C_INT32_P) if (n_cand > 0 and proc_arr is not None and len(proc_arr) > 0) else None,
            int(num_particles),
            ctypes.c_uint64(int(inner_seed) & 0xFFFFFFFFFFFFFFFF),
        )
        if not h_ptr:
            raise RuntimeError("stella_sim_spawn_from_public returned NULL for inner ply-2 child")
        return NativeBatchSim(h_ptr, self._lib, int(num_particles))

    @staticmethod
    def _independent_inner_seed(root_crn_seed: int, env_idx: int, pub_snap: Any) -> int:
        raw = struct.pack(
            "<QQiiiiiii",
            int(root_crn_seed) & 0xFFFFFFFFFFFFFFFF,
            0x5A172B17C3D4E5F6,
            int(env_idx),
            int(pub_snap.node),
            int(pub_snap.floor),
            int(pub_snap.phase),
            int(pub_snap.coins),
            int(pub_snap.steps),
            int(pub_snap.restocks),
        )
        return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")

    def decide(
        self,
        snapshot: PublicStateSnapshot,
        actions: Sequence[Any],
        rules: Any,
        budget: ModifierBudget,
        objective_cfg: TieredObjectiveConfig = DEFAULT_UNIVERSAL_OBJECTIVE,
    ) -> SearchDecision:
        _assert_public_snapshot(snapshot)
        t0 = time.perf_counter()
        deadline = t0 + self.config.budget_ms / 1000.0
        actions = tuple(actions)

        view = SimpleNamespace(
            core=snapshot.core,
            notes=snapshot.notes,
            setup=snapshot.setup,
            goods=snapshot.goods,
            event_option_cnt=snapshot.event_option_cnt,
        )
        feat = encode_joint_menu(view, actions, rules, budget, use_fast_cpp=True)
        pred = self.root_policy.predict_encoded(feat)
        q = pred["q"]
        v_state = float(pred["v_state"])
        sp = pred["state_probs"]
        p_grad = float(sp[0])
        base_idx = int(np.argmax(q))
        distinct_order = OnlineZGatedSearcher._distinct_ordered_indices(snapshot, actions, q, base_idx)

        triggered, reason = self._check_root_trigger(snapshot, actions, feat, q, distinct_order)
        if not triggered:
            return SearchDecision(
                action_index=base_idx, base_action_index=base_idx,
                override_applied=False, search_triggered=False, trigger_reason=reason,
                q_values=q, v_state=v_state, state_probs=sp, candidate_indices=(base_idx,),
                stage1_particles=0, stage2_particles=0, rollout_steps=0, nn_forwards=1,
                deadline_hit=False, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        cands = self._select_root_cands(q, distinct_order, snapshot=snapshot, actions=actions)
        if len(cands) <= 1:
            return SearchDecision(
                action_index=base_idx, base_action_index=base_idx,
                override_applied=False, search_triggered=False, trigger_reason="single_cand",
                q_values=q, v_state=v_state, state_probs=sp, candidate_indices=cands,
                stage1_particles=0, stage2_particles=0, rollout_steps=0, nn_forwards=1,
                deadline_hit=False, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        cfg = self.config
        m_out = int(cfg.m_outer)
        m_in = int(cfg.m_inner)
        crn_seed = snapshot.public_fingerprint_seed(cfg.base_seed)

        packed_setup = _extract_setup_pools_and_concerto(snapshot.setup, rules)
        obj_c = _pack_objective_config(objective_cfg, enforce_score_gate=False)
        root_cand_arr = None
        root_w_arr = None
        root_proc_arr = None
        if snapshot.note_history:
            rb = _resolve_public_note_belief(
                packed_setup["drop_ids"], packed_setup["preferred_ids"], tuple(snapshot.note_history)
            )
            root_cand_arr, root_w_arr, root_proc_arr = _pack_belief_candidates(rb)
        root_battles = count_battles_before_node(int(snapshot.core.node))

        src_handle = self.backend.spawn_from_public_state(snapshot, budget, objective_cfg, m_out, crn_seed)
        roll_outer = None
        inner_jobs: list[tuple[int, NativeBatchSim, tuple[int, ...]]] = []
        total_steps = 0
        total_fwd = 1
        deadline_hit = False
        try:
            caller_cands = [actions[idx] for idx in cands]
            sim_idx_arr = np.asarray(self.backend.resolve_root_action_indices(src_handle, caller_cands), dtype=np.int64)
            if sim_idx_arr.size < 2 or int(sim_idx_arr[0]) < 0:
                return SearchDecision(
                    action_index=base_idx, base_action_index=base_idx,
                    override_applied=False, search_triggered=True, trigger_reason=reason,
                    q_values=q, v_state=v_state, state_probs=sp, candidate_indices=cands,
                    stage1_particles=0, stage2_particles=0, rollout_steps=0, nn_forwards=1,
                    deadline_hit=False, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            valid_pairs = [(int(c), int(s)) for c, s in zip(cands, sim_idx_arr) if int(s) >= 0]
            if len(valid_pairs) < 2:
                return SearchDecision(
                    action_index=base_idx, base_action_index=base_idx,
                    override_applied=False, search_triggered=True, trigger_reason=reason,
                    q_values=q, v_state=v_state, state_probs=sp, candidate_indices=cands,
                    stage1_particles=0, stage2_particles=0, rollout_steps=0, nn_forwards=1,
                    deadline_hit=False, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            matched_cands = tuple(c for c, _ in valid_pairs)
            sim_cands = np.asarray([s for _, s in valid_pairs], dtype=np.int32)
            k1 = len(matched_cands)

            # Ply 1: Clone M_outer CRN particles x K1 and step 1 ply
            roll_outer = src_handle.clone_batch(k1)
            src_handle.close()
            src_handle = None

            roll_outer.batch_step(np.repeat(sim_cands, m_out), active_indices=np.arange(k1 * m_out, dtype=np.int32))
            total_steps += 1
            active_outer, _ = fast_forward_trivial(roll_outer)

            # Ply 2: Evaluate all active children in one GPU batch -> spawn independent inner CRN searches
            if active_outer.size > 0:
                enc_c = roll_outer.batch_encode_menus(active_indices=active_outer)
                pred_c = self.rollout_policy.predict_batch(
                    enc_c["pure_rows"],
                    enc_c["pure_offsets"],
                    enc_c["cond_state"],
                    enc_c["cond_actions"],
                    enc_c["joint_to_pure"],
                    enc_c["act_offsets"],
                    rollout_only=False,
                )
                total_fwd += int(active_outer.size)
                q_c_all = pred_c["q"]
                ao_c = enc_c["act_offsets"]
                ca_c_all = enc_c["cond_actions"]

                chosen_a2 = np.empty(active_outer.size, dtype=np.int32)
                ins = EnvInspectC()
                for pos, env_idx in enumerate(active_outer):
                    a0 = int(ao_c[pos])
                    a1 = int(ao_c[pos + 1])
                    q_j = q_c_all[a0:a1]
                    ca_j = ca_c_all[a0:a1]

                    rc = self._lib.stella_sim_inspect_env(
                        ctypes.c_void_p(roll_outer._handle), int(env_idx), ctypes.byref(ins)
                    )
                    if rc != 0:
                        chosen_a2[pos] = int(np.argmax(q_j))
                        continue

                    dist_j = _distinct_order_from_inspect(ins, q_j)
                    a2_base = dist_j[0] if dist_j else int(np.argmax(q_j))
                    chosen_a2[pos] = a2_base

                    # Strictly enforce no-EVENT at inner ply-2 nodes too!
                    if len(dist_j) < 2 or int(ins.pub.phase) not in _ALLOWED_INNER_PHASE_IDS:
                        continue

                    lv0_in_set: set[int] = set()
                    lv0_in_non_base: list[int] = []
                    if cfg.force_include_lv0_must6:
                        lv0_in_set = set(find_lv0_must6_from_inspect(ins, snapshot.original_pools))
                        lv0_in_non_base = [int(i) for i in dist_j[1:] if i in lv0_in_set]

                    q_gap_j = float(q_j[dist_j[0]] - q_j[dist_j[1]])
                    fatal_j = ca_j.shape[1] > 77 and bool((ca_j[:, 77] > 0.5).any())
                    reroll_close_j = False
                    if int(ins.pub.phase) == 5:  # PHASE_PAGE
                        for cand_i in dist_j[1:]:
                            if int(ins.actions[cand_i * 5 + 0]) == 1 and (float(q_j[a2_base]) - float(q_j[cand_i])) <= 0.35:
                                reroll_close_j = True
                                break

                    if not (lv0_in_non_base or q_gap_j <= cfg.inner_q_gap or fatal_j or reroll_close_j):
                        continue

                    # Select child K2 candidates (+ force-include any Lv0-must6 offers!)
                    c_cands = [a2_base]
                    base_qj = float(q_j[a2_base])
                    for cand_i in dist_j[1:]:
                        if (base_qj - float(q_j[cand_i])) > cfg.max_candidate_q_gap_inner:
                            continue
                        c_cands.append(int(cand_i))
                        if len(c_cands) >= cfg.k2:
                            break
                    for lv0_i in lv0_in_non_base:
                        if lv0_i not in c_cands:
                            c_cands.append(int(lv0_i))
                    if len(c_cands) < 2:
                        continue

                    # ZERO-CLAIRVOYANCE INNER SPAWN strictly from ins.pub!
                    c_battles = count_battles_before_node(int(ins.pub.node))
                    use_root_belief = (c_battles == root_battles) and (root_w_arr is not None)
                    in_seed = self._independent_inner_seed(crn_seed, int(env_idx), ins.pub)
                    h_in_src = self._spawn_inner_from_public_c(
                        ins.pub,
                        packed_setup,
                        obj_c,
                        budget,
                        root_cand_arr if use_root_belief else None,
                        root_w_arr if use_root_belief else None,
                        root_proc_arr if use_root_belief else None,
                        m_in,
                        in_seed,
                    )
                    k2_j = len(c_cands)
                    h_in = h_in_src.clone_batch(k2_j)
                    h_in_src.close()
                    h_in.batch_step(
                        np.repeat(np.asarray(c_cands, dtype=np.int32), m_in),
                        active_indices=np.arange(k2_j * m_in, dtype=np.int32),
                    )
                    inner_jobs.append((pos, h_in, tuple(c_cands)))

                # Massively batched lockstep inner rollout across ALL inner handles!
                if inner_jobs:
                    self.inner_searches_total += len(inner_jobs)
                    in_handles = [h_in for _, h_in, _ in inner_jobs]
                    in_stats = rollout_handles_lockstep(
                        in_handles,
                        self.rollout_policy,
                        max_gpu_batch=cfg.max_gpu_batch,
                        deadline=deadline,
                    )
                    total_steps += int(in_stats["steps_done"])
                    total_fwd += int(in_stats["nn_forwards"])
                    if int(in_stats["max_batch_seen"]) > self.inner_max_batch:
                        self.inner_max_batch = int(in_stats["max_batch_seen"])
                    if in_stats["deadline_hit"]:
                        deadline_hit = True

                    for pos, h_in, c_cands in inner_jobs:
                        if not deadline_hit and h_in.active_indices().size == 0:
                            te_in = h_in.batch_terminal_eval()
                            k2_j = len(c_cands)
                            g_in = np.asarray(te_in["graduated"], dtype=np.float64).reshape(k2_j, m_in)
                            r_in = np.asarray(te_in["reward"], dtype=np.float64).reshape(k2_j, m_in)
                            ovr_in, best_k_in, _, _ = evaluate_paired_candidates(g_in, r_in, c_cands, cfg.inner_zgate)
                            if ovr_in:
                                chosen_a2[pos] = int(c_cands[best_k_in])
                                self.inner_overrides_total += 1
                        h_in.close()
                    inner_jobs.clear()

                roll_outer.batch_step(chosen_a2, active_indices=active_outer)
                total_steps += 1

            # Roll out outer particles from ply-2 post-state to F20 terminal
            if not deadline_hit:
                out_stats = rollout_handles_lockstep(
                    [roll_outer],
                    self.rollout_policy,
                    max_gpu_batch=cfg.max_gpu_batch,
                    deadline=deadline,
                )
                total_steps += int(out_stats["steps_done"])
                total_fwd += int(out_stats["nn_forwards"])
                if out_stats["deadline_hit"] or roll_outer.active_indices().size > 0:
                    deadline_hit = True

            if deadline_hit:
                return SearchDecision(
                    action_index=base_idx, base_action_index=base_idx,
                    override_applied=False, search_triggered=True, trigger_reason=reason,
                    q_values=q, v_state=v_state, state_probs=sp, candidate_indices=matched_cands,
                    stage1_particles=m_out, stage2_particles=0,
                    rollout_steps=total_steps, nn_forwards=total_fwd,
                    deadline_hit=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )

            te_out = roll_outer.batch_terminal_eval()
            g_out = np.asarray(te_out["graduated"], dtype=np.float64).reshape(k1, m_out)
            r_out = np.asarray(te_out["reward"], dtype=np.float64).reshape(k1, m_out)
            c1_out = np.asarray(te_out["all_concerto_lv1"], dtype=np.float64).reshape(k1, m_out)

            root_zgate = resolve_segmented_zgate(
                int(snapshot.core.floor), p_grad,
                se_g_floor=cfg.root_se_g_floor, se_r_floor=cfg.root_se_r_floor,
                require_stage2_nonneg=False,
            )
            ovr_r, best_k_r, z_r, stats_r = evaluate_paired_candidates(g_out, r_out, matched_cands, root_zgate)
            ovr_r, best_k_r, z_r = _apply_dc1_guard(ovr_r, best_k_r, z_r, c1_out, cfg.min_dc1_guard)
            chosen_idx = matched_cands[best_k_r] if ovr_r else base_idx
            return SearchDecision(
                action_index=int(chosen_idx), base_action_index=base_idx,
                override_applied=bool(ovr_r), search_triggered=True, trigger_reason=reason,
                q_values=q, v_state=v_state, state_probs=sp, candidate_indices=matched_cands,
                stage1_particles=m_out, stage2_particles=m_in,
                rollout_steps=total_steps, nn_forwards=total_fwd,
                deadline_hit=False, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                challenger_stats=stats_r, chosen_z=float(z_r if ovr_r else 0.0),
            )
        finally:
            for _, h_in, _ in inner_jobs:
                try:
                    h_in.close()
                except Exception:
                    pass
            if src_handle is not None:
                src_handle.close()
            if roll_outer is not None:
                roll_outer.close()


# ============================================================================
# Clean Arm Preset Factory
# ============================================================================

def make_gpu_arm_config(
    arm_name: str,
    *,
    two_ply_min_floor: int = 19,
    force_include_lv0_must6: bool = True,
    min_dc1_guard: float | None = -0.02,
    m_outer: int = 32,
    k2: int = 2,
    m_inner: int = 16,
    inner_q_gap: float = 0.22,
    max_gpu_batch: int = 2048,
    base_seed: int = 20261208,
) -> FullM128Config | TwoPlyMCTSConfig | None:
    """Build clean GPU arm config by canonical preset name."""
    key = str(arm_name).strip().lower()
    if key == "base":
        return None

    v31_zgate = ZGateConfig(
        stage1_z_g=1.0,
        stage1_min_dg=0.06,
        stage1_z_r=1.5,
        stage1_min_dr=2.0,
        z_g_thresh=1.65,
        min_dg=0.06,
        z_r_thresh=2.0,
        min_dr=2.5,
        min_dg_for_r_override=-1e-6,
        se_g_floor=0.04,
        se_r_floor=1.0,
        require_stage2_nonneg=True,
    )

    if key == "v31_f19_20_500ms":
        return FullM128Config(
            enabled_phases=DEFAULT_GPU_SEARCH_PHASES,
            min_floor=19,
            max_floor=20,
            top_k=2,
            max_candidate_q_gap=0.5,
            m1=16,
            m2=16,
            max_q_gap_by_phase={"PAGE": 0.40, "SHOP": 0.18, "ENHANCE_PAGE": 0.80},
            trigger_on_fatal_slot=True,
            late_reroll_q_gap=0.0,
            force_include_lv0_must6=bool(force_include_lv0_must6),
            budget_ms=500.0,
            base_seed=int(base_seed),
            se_g_floor=0.04,
            se_r_floor=1.0,
            floor_schedule=((19, 19, 2, 16, 16), (20, 20, 3, 16, 32)),
            fixed_zgate=v31_zgate,
            min_dc1_guard=None,
        )

    if key == "v31_afk_2000ms":
        return FullM128Config(
            enabled_phases=DEFAULT_GPU_SEARCH_PHASES,
            min_floor=19,
            max_floor=20,
            top_k=3,
            max_candidate_q_gap=1.0,
            m1=32,
            m2=32,
            max_q_gap_by_phase={"PAGE": 0.45, "SHOP": 0.22, "ENHANCE_PAGE": 0.85},
            trigger_on_fatal_slot=True,
            late_reroll_q_gap=0.0,
            force_include_lv0_must6=bool(force_include_lv0_must6),
            budget_ms=2000.0,
            base_seed=int(base_seed),
            se_g_floor=0.04,
            se_r_floor=1.0,
            floor_schedule=((19, 19, 3, 32, 32), (20, 20, 3, 32, 64)),
            fixed_zgate=v31_zgate,
            min_dc1_guard=None,
        )

    if key == "full_m128_no_event":
        return FullM128Config(
            enabled_phases=DEFAULT_GPU_SEARCH_PHASES,
            min_floor=1,
            max_floor=20,
            top_k=3,
            max_candidate_q_gap=2.0,
            m1=32,
            m2=96,
            max_q_gap_by_phase={"PAGE": 0.35, "ENHANCE_PAGE": 0.65, "SHOP": 0.18},
            trigger_on_fatal_slot=True,
            late_reroll_q_gap=0.60,
            force_include_lv0_must6=bool(force_include_lv0_must6),
            budget_ms=60000.0,
            base_seed=int(base_seed),
            se_g_floor=0.025,
            se_r_floor=0.8,
            floor_schedule=None,
            fixed_zgate=None,
            min_dc1_guard=min_dc1_guard,
        )

    if key == "2ply_f19_20":
        return TwoPlyMCTSConfig(
            enabled_phases=DEFAULT_GPU_SEARCH_PHASES,
            min_floor=int(two_ply_min_floor),
            max_floor=20,
            k1=3,
            m_outer=int(m_outer),
            k2=int(k2),
            m_inner=int(m_inner),
            max_candidate_q_gap_root=0.80,
            max_candidate_q_gap_inner=0.80,
            max_q_gap_by_phase={"PAGE": 0.28, "ENHANCE_PAGE": 0.55, "SHOP": 0.15},
            inner_q_gap=float(inner_q_gap),
            trigger_on_fatal_slot=True,
            late_reroll_q_gap=0.45,
            force_include_lv0_must6=bool(force_include_lv0_must6),
            max_gpu_batch=int(max_gpu_batch),
            budget_ms=120000.0,
            base_seed=int(base_seed),
            root_se_g_floor=0.035,
            root_se_r_floor=1.0,
            min_dc1_guard=None,
        )

    raise ValueError(f"Unknown GPU arm preset={arm_name!r}; expected one of {WAVE2_ARM_PRESETS}")


# ============================================================================
# High-Throughput Multi-Game Lockstep Runner (Bit-Exact w/ Single-Game)
# ============================================================================

def run_full_m128_lockstep_shard(
    searcher: TorchFullTowerSearcher,
    shard_items: list[tuple[int, int, str, tuple, Any, Any, dict[str, Any]]],
    mode: tuple[int, int],
    rules: Any,
    *,
    lockstep_games: int = 16,
    max_gpu_batch: int = 2048,
    arm_tag: str = "gpu_lockstep",
) -> dict[str, Any]:
    """Run TorchFullTowerSearcher on a shard of games with G-game lockstep GPU batching.

    Mathematically IDENTICAL to sequential TorchFullTowerSearcher.decide(enforce_deadline=False)
    per game (same PublicStateSnapshot, same deterministic CRN seeds, same Lv0-must6 force-include,
    same Z-gates & optional d_c1 guard, zero cross-game leakage), while coalescing Stage-1 and
    Stage-2 rollouts across up to `lockstep_games` simultaneous games into B=1024..2048 batches.

    shard_items entries: (game_idx, ep_seed, tid, pools, setup, obj_cfg, base_rec_dict)
    """
    from stellalab.fast_env import make_fast_joint_episode
    from stellalab.objectives import evaluate_terminal_state

    budget = ModifierBudget(*mode)
    cfg = searcher.config
    queue = list(shard_items)
    q_pos = 0

    all_step_ms: list[float] = []
    trig_step_ms: list[float] = []
    decision_steps = 0
    triggered_steps = 0
    override_steps = 0
    deadline_hits = 0
    stage2_steps = 0
    rollout_steps_sum = 0
    nn_forwards_sum = 0
    max_batch_seen = 0
    phase_stats: dict[str, dict[str, int]] = {}
    floor_stats: dict[str, dict[str, int]] = {}
    completed_records: list[dict[str, Any]] = []
    cand_pot_eff: list[int] = []
    cand_conc_sum: list[int] = []

    def _open_slot() -> dict[str, Any] | None:
        nonlocal q_pos
        if q_pos >= len(queue):
            return None
        g_idx, ep_seed, tid, pools, setup, obj_cfg, base_rec = queue[q_pos]
        q_pos += 1
        ep = make_fast_joint_episode(pools, seed=ep_seed, setup=setup, name=tid, group=f"eval_{arm_tag}")
        return {
            "game_idx": g_idx,
            "seed": ep_seed,
            "team_id": tid,
            "must6_total": sum(1 for row in pools for v in row if int(v) == 6),
            "obj_cfg": obj_cfg,
            "base_rec": base_rec,
            "ep": ep,
            "overrides": [],
            "triggered": 0,
            "pending": None,
        }

    def _finish_slot(slot: dict[str, Any]) -> None:
        ep_s = slot["ep"]
        c_ev = evaluate_terminal_state(
            ep_s.state.core.H, ep_s.state.core.pools, ep_s.state.notes,
            ep_s.state.setup.main_disc_ids, rules, budget, slot["obj_cfg"],
        )
        br = slot["base_rec"]
        cand_pot_eff.append(int(c_ev.mod_potential_effective))
        cand_conc_sum.append(int(c_ev.mod_concerto_level_sum))
        completed_records.append({
            "game_idx": slot["game_idx"],
            "seed": slot["seed"],
            "team_id": slot["team_id"],
            "must6_total": slot["must6_total"],
            "base_grad": bool(br["base_grad"]),
            "cand_grad": bool(c_ev.mod_graduated),
            "base_m6": bool(br["base_m6"]),
            "cand_m6": bool(c_ev.mod_all_must6),
            "base_unlk": bool(br["base_unlk"]),
            "cand_unlk": bool(c_ev.mod_must6_unlocked == c_ev.raw_must6_total),
            "base_c1": bool(br["base_c1"]),
            "cand_c1": bool(c_ev.mod_all_concerto_lv1),
            "base_R": float(br["base_R"]),
            "cand_R": round(float(c_ev.tiered_reward), 3),
            "dR": round(float(c_ev.tiered_reward) - float(br["base_R"]), 3),
            "triggered": slot["triggered"],
            "overrides": slot["overrides"],
        })

    slots: list[dict[str, Any]] = []
    for _ in range(min(lockstep_games, len(queue))):
        s = _open_slot()
        if s is not None:
            slots.append(s)

    while slots:
        # 1. Advance every active slot until ep.done or paused at a triggered decision
        still_active: list[dict[str, Any]] = []
        paused_s1: list[dict[str, Any]] = []
        for slot in slots:
            ep_s = slot["ep"]
            paused = False
            while not ep_s.done:
                if len(ep_s.actions) == 1:
                    ep_s.step(ep_s.actions[0])
                    continue
                t_step = time.perf_counter()
                core = ep_s.state.core
                ph = str(core.phase)
                fl = int(core.floor)
                snap = PublicStateSnapshot.from_joint_root(ep_s.state)
                actions = tuple(ep_s.actions)
                view = SimpleNamespace(
                    core=snap.core, notes=snap.notes, setup=snap.setup,
                    goods=snap.goods, event_option_cnt=snap.event_option_cnt,
                )
                feat = encode_joint_menu(view, actions, rules, budget, use_fast_cpp=True)
                pred = searcher.root_policy.predict_encoded(feat)
                q = pred["q"]
                p_grad = float(pred["state_probs"][0])
                base_idx = int(np.argmax(q))
                distinct_order = OnlineZGatedSearcher._distinct_ordered_indices(snap, actions, q, base_idx)
                triggered, reason = searcher._check_trigger(snap, actions, feat, q, distinct_order)
                decision_steps += 1
                ps = phase_stats.setdefault(ph, {"decisions": 0, "triggered": 0, "overrides": 0, "timeouts": 0})
                ps["decisions"] += 1
                fs = floor_stats.setdefault(str(fl), {"decisions": 0, "triggered": 0, "overrides": 0, "timeouts": 0})
                fs["decisions"] += 1

                if not triggered:
                    all_step_ms.append((time.perf_counter() - t_step) * 1000.0)
                    ep_s.step(actions[base_idx])
                    continue

                eff_k, eff_m1, eff_m2 = searcher._resolve_budget(fl)
                cands = searcher._select_candidates(q, distinct_order, top_k=eff_k, snapshot=snap, actions=actions)
                if len(cands) <= 1:
                    all_step_ms.append((time.perf_counter() - t_step) * 1000.0)
                    ep_s.step(actions[base_idx])
                    continue

                zgate = (
                    cfg.fixed_zgate
                    if cfg.fixed_zgate is not None
                    else resolve_segmented_zgate(
                        fl, p_grad, se_g_floor=cfg.se_g_floor, se_r_floor=cfg.se_r_floor, require_stage2_nonneg=True
                    )
                )
                crn_seed = snap.public_fingerprint_seed(cfg.base_seed)
                slot["pending"] = {
                    "snap": snap,
                    "actions": actions,
                    "fl": fl,
                    "ph": ph,
                    "base_idx": base_idx,
                    "cands": cands,
                    "m1": eff_m1,
                    "m2": eff_m2,
                    "zgate": zgate,
                    "crn_seed": crn_seed,
                    "reason": reason,
                    "pre_ms": (time.perf_counter() - t_step) * 1000.0,
                }
                paused = True
                break

            if paused:
                still_active.append(slot)
                paused_s1.append(slot)
            else:
                _finish_slot(slot)
                nxt = _open_slot()
                if nxt is not None:
                    still_active.append(nxt)

        slots = still_active
        if not paused_s1:
            continue

        # 2. Spawn Stage-1 handles for all paused slots and roll out in ONE mega-batched lockstep!
        s1_entries: list[tuple[dict[str, Any], NativeBatchSim, tuple[int, ...], int, int]] = []
        s2_entries: list[
            tuple[dict[str, Any], NativeBatchSim, tuple[int, ...], np.ndarray, np.ndarray, np.ndarray, int, float, int]
        ] = []
        try:
            t_s1 = time.perf_counter()
            for slot in paused_s1:
                pend = slot["pending"]
                snap = pend["snap"]
                actions = pend["actions"]
                cands = pend["cands"]
                eff_m1 = int(pend["m1"])
                src_h = searcher.backend.spawn_from_public_state(snap, budget, slot["obj_cfg"], eff_m1, pend["crn_seed"])
                try:
                    caller_cands = [actions[idx] for idx in cands]
                    sim_idx_arr = np.asarray(searcher.backend.resolve_root_action_indices(src_h, caller_cands), dtype=np.int64)
                    valid_pairs = [(int(c), int(s)) for c, s in zip(cands, sim_idx_arr) if int(s) >= 0]
                    if len(valid_pairs) < 2 or int(sim_idx_arr[0]) < 0:
                        slot["ep"].step(actions[pend["base_idx"]])
                        slot["pending"] = None
                        all_step_ms.append(pend["pre_ms"])
                        continue
                    matched_cands = tuple(c for c, _ in valid_pairs)
                    sim_cands = np.asarray([s for _, s in valid_pairs], dtype=np.int32)
                    k = len(matched_cands)
                    roll_h = src_h.clone_batch(k)
                finally:
                    src_h.close()
                roll_h.batch_step(np.repeat(sim_cands, eff_m1), active_indices=np.arange(k * eff_m1, dtype=np.int32))
                s1_entries.append((slot, roll_h, matched_cands, k, eff_m1))

            if s1_entries:
                st1 = rollout_handles_lockstep(
                    [h for _, h, _, _, _ in s1_entries], searcher.rollout_policy, max_gpu_batch=max_gpu_batch
                )
                s1_wall_ms = (time.perf_counter() - t_s1) * 1000.0
                s1_amort_ms = s1_wall_ms / max(1, len(s1_entries))
                if int(st1["max_batch_seen"]) > max_batch_seen:
                    max_batch_seen = int(st1["max_batch_seen"])
                rollout_steps_sum += int(st1["steps_done"]) + len(s1_entries)
                nn_forwards_sum += int(st1["nn_forwards"]) + len(s1_entries)

                for slot, roll_h, matched_cands, k, eff_m1 in s1_entries:
                    te1 = roll_h.batch_terminal_eval()
                    roll_h.close()
                    g1 = np.asarray(te1["graduated"], dtype=np.float64).reshape(k, eff_m1)
                    r1 = np.asarray(te1["reward"], dtype=np.float64).reshape(k, eff_m1)
                    c1_1 = np.asarray(te1["all_concerto_lv1"], dtype=np.float64).reshape(k, eff_m1)
                    pend = slot["pending"]
                    fl, ph = pend["fl"], pend["ph"]
                    eff_m2 = int(pend["m2"])
                    triggered_steps += 1
                    slot["triggered"] += 1
                    phase_stats[ph]["triggered"] += 1
                    floor_stats[str(fl)]["triggered"] += 1

                    ovr1, best_k1, z1, stats1 = evaluate_paired_candidates(g1, r1, matched_cands, pend["zgate"])
                    if eff_m2 <= 0:
                        ovr1, best_k1, z1 = _apply_dc1_guard(ovr1, best_k1, z1, c1_1, cfg.min_dc1_guard)
                        step_ms = pend["pre_ms"] + s1_amort_ms
                        all_step_ms.append(step_ms)
                        trig_step_ms.append(step_ms)
                        chosen_idx = matched_cands[best_k1] if ovr1 else pend["base_idx"]
                        if ovr1:
                            override_steps += 1
                            phase_stats[ph]["overrides"] += 1
                            floor_stats[str(fl)]["overrides"] += 1
                            slot["overrides"].append({
                                "floor": fl,
                                "phase": ph,
                                "trigger_reason": pend["reason"],
                                "base_kind": str(pend["actions"][pend["base_idx"]].kind),
                                "chosen_kind": str(pend["actions"][chosen_idx].kind),
                                "z": round(float(z1), 3),
                                "elapsed_ms": round(float(step_ms), 2),
                            })
                        slot["ep"].step(pend["actions"][chosen_idx])
                        slot["pending"] = None
                        continue

                    screened = [(ci + 1, st) for ci, st in enumerate(stats1) if st.passes_screen]
                    if not screened:
                        step_ms = pend["pre_ms"] + s1_amort_ms
                        all_step_ms.append(step_ms)
                        trig_step_ms.append(step_ms)
                        slot["ep"].step(pend["actions"][pend["base_idx"]])
                        slot["pending"] = None
                        continue

                    best_screen_k, _ = max(screened, key=lambda pair: (pair[1].mean_dg, pair[1].mean_dr))
                    pair_cands = (matched_cands[0], matched_cands[best_screen_k])
                    src2 = searcher.backend.spawn_from_public_state(
                        pend["snap"], budget, slot["obj_cfg"], eff_m2, pend["crn_seed"] + eff_m1
                    )
                    try:
                        caller_p = [pend["actions"][idx] for idx in pair_cands]
                        s_idx2 = np.asarray(searcher.backend.resolve_root_action_indices(src2, caller_p), dtype=np.int64)
                        if s_idx2.size < 2 or int(s_idx2[0]) < 0 or int(s_idx2[1]) < 0:
                            step_ms = pend["pre_ms"] + s1_amort_ms
                            all_step_ms.append(step_ms)
                            trig_step_ms.append(step_ms)
                            slot["ep"].step(pend["actions"][pend["base_idx"]])
                            slot["pending"] = None
                            continue
                        roll2 = src2.clone_batch(2)
                    finally:
                        src2.close()
                    roll2.batch_step(
                        np.repeat(s_idx2[:2].astype(np.int32), eff_m2),
                        active_indices=np.arange(2 * eff_m2, dtype=np.int32),
                    )
                    s2_entries.append(
                        (slot, roll2, pair_cands, g1, r1, c1_1, best_screen_k, pend["pre_ms"] + s1_amort_ms, eff_m2)
                    )
                s1_entries.clear()

            # 3. Roll out all Stage-2 handles in ONE mega-batched lockstep!
            if s2_entries:
                t_s2 = time.perf_counter()
                st2 = rollout_handles_lockstep(
                    [h for _, h, *_ in s2_entries], searcher.rollout_policy, max_gpu_batch=max_gpu_batch
                )
                s2_amort_ms = (time.perf_counter() - t_s2) * 1000.0 / max(1, len(s2_entries))
                if int(st2["max_batch_seen"]) > max_batch_seen:
                    max_batch_seen = int(st2["max_batch_seen"])
                rollout_steps_sum += int(st2["steps_done"]) + len(s2_entries)
                nn_forwards_sum += int(st2["nn_forwards"])

                for slot, roll2, pair_cands, g1, r1, c1_1, best_screen_k, acc_ms, eff_m2 in s2_entries:
                    te2 = roll2.batch_terminal_eval()
                    roll2.close()
                    stage2_steps += 1
                    g2 = np.asarray(te2["graduated"], dtype=np.float64).reshape(2, eff_m2)
                    r2 = np.asarray(te2["reward"], dtype=np.float64).reshape(2, eff_m2)
                    c1_2 = np.asarray(te2["all_concerto_lv1"], dtype=np.float64).reshape(2, eff_m2)
                    pend = slot["pending"]
                    zgate = pend["zgate"]
                    g_pair = np.concatenate((g1[[0, best_screen_k], :], g2), axis=1)
                    r_pair = np.concatenate((r1[[0, best_screen_k], :], r2), axis=1)
                    c1_pair = np.concatenate((c1_1[[0, best_screen_k], :], c1_2), axis=1)
                    ovr_final, best_k_final, z_final, _ = evaluate_paired_candidates(g_pair, r_pair, pair_cands, zgate)
                    if ovr_final and zgate.require_stage2_nonneg:
                        s2_dg = float((g2[1] - g2[0]).mean())
                        s2_dr = float((r2[1] - r2[0]).mean())
                        if s2_dg < -1e-6 or (abs(s2_dg) <= 1e-6 and s2_dr <= 0.0):
                            ovr_final = False
                            best_k_final = 0
                            z_final = 0.0
                    ovr_final, best_k_final, z_final = _apply_dc1_guard(
                        ovr_final, best_k_final, z_final, c1_pair, cfg.min_dc1_guard
                    )

                    step_ms = acc_ms + s2_amort_ms
                    all_step_ms.append(step_ms)
                    trig_step_ms.append(step_ms)
                    chosen_idx = pair_cands[best_k_final] if ovr_final else pend["base_idx"]
                    if ovr_final:
                        override_steps += 1
                        phase_stats[pend["ph"]]["overrides"] += 1
                        floor_stats[str(pend["fl"])]["overrides"] += 1
                        slot["overrides"].append({
                            "floor": pend["fl"],
                            "phase": pend["ph"],
                            "trigger_reason": pend["reason"],
                            "base_kind": str(pend["actions"][pend["base_idx"]].kind),
                            "chosen_kind": str(pend["actions"][chosen_idx].kind),
                            "z": round(float(z_final), 3),
                            "elapsed_ms": round(float(step_ms), 2),
                        })
                    slot["ep"].step(pend["actions"][chosen_idx])
                    slot["pending"] = None
                s2_entries.clear()
        finally:
            for _, h, _, _, _ in s1_entries:
                try:
                    h.close()
                except Exception:
                    pass
            for _, h, *_ in s2_entries:
                try:
                    h.close()
                except Exception:
                    pass

    return {
        "per_game": completed_records,
        "cand_pot_eff": cand_pot_eff,
        "cand_conc_sum": cand_conc_sum,
        "all_step_ms": all_step_ms,
        "trig_step_ms": trig_step_ms,
        "decision_steps": decision_steps,
        "triggered_steps": triggered_steps,
        "override_steps": override_steps,
        "deadline_hits": deadline_hits,
        "stage2_steps": stage2_steps,
        "rollout_steps_sum": rollout_steps_sum,
        "nn_forwards_sum": nn_forwards_sum,
        "max_batch_seen": max_batch_seen,
        "phase_stats": phase_stats,
        "floor_stats": floor_stats,
    }


__all__ = [
    "BLIND_SEED",
    "BLIND_SEED_BASES",
    "BLIND_SEED_MARGIN",
    "DEFAULT_GPU_SEARCH_PHASES",
    "DEV_SEED",
    "FullM128Config",
    "TorchFullTowerSearcher",
    "TwoPlyMCTSConfig",
    "TwoPlyZeroClairvoyanceSearcher",
    "WAVE2_ARM_PRESETS",
    "assert_dev_seed_only",
    "build_arm1_v3_searcher",
    "count_battles_before_node",
    "fast_forward_trivial",
    "find_lv0_must6_action_indices",
    "find_lv0_must6_from_inspect",
    "guard_seed_base",
    "make_gpu_arm_config",
    "resolve_segmented_zgate",
    "rollout_handles_lockstep",
    "run_full_m128_lockstep_shard",
]
