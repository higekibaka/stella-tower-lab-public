"""v4 High-SNR Pure Z-Gated ExIt RSI Trainer with CUDA Lockstep, NativeBatchSim, F20 Exact DP & Dual-Slice N=512 Validation.

Core design & guarantees:
1. Warm-Start & Frozen Pure Core:
   - Constructs `ConditionedJointGradNet.from_cadenza_ii(..., dual_stage_head=True, freeze_pure=True)`
     and warm-starts losslessly via `model.load_warmstart_compatible(init_ckpt)` (supports both `.pt` and `.npz`,
     e.g. `stella_universal_joint_v2.npz` or `stella_light_dust_rsi_v2.npz`).
   - Keeps `pure_core` and `tail_action` frozen (`--unfreeze-round 999` default) and strictly blocks
     `state_val_head` / `state_prob_head` / `action_prob_head` gradients from flowing into `root_blocks`
     (`detach_root_for_state_heads=True`).
2. Ultra-Fast High-SNR Two-Tier Teacher (Zero-Leakage Public-State Contract):
   - Live episodes run with `FastJointEpisode(..., strict_live_events=True)` + `BatchedTorchPolicy.from_model(...)`
     CUDA FP16 lockstep across concurrent batches.
   - Branch mining across 5 zero-EVENT buckets (`PAGE_LV0_MUST6`, `SHOP_RESTOCK_SPEC`, `PAGE_LATE_REROLL`,
     `PAGE_CRITICAL`, `ENHANCE_PAGE`; ZERO `EVENT` branches!), prioritizing near-miss games, Lv0-must6 pages
     (force-included in candidate rollouts), `c1>=6` collapse shops, and restock-decision shops.
   - Tier 1: On F20 low-coin/no-restock shops (`shopOrdinal==4, restocks==0, phase=="SHOP"`), invokes
     `solve_f20_exact(...)` first! Zero sampling variance exact overrides (`z_eff = 5.0`) when beating greedy
     by `d_grad >= 0.03` or `d_R >= 1.5` (with `d_c1 >= -0.02`), or exact keep-anchors otherwise.
   - Tier 2: Two-stage CRN GPU lockstep via `NativeBatchSim.spawn_from_public_state(..., strict_live_events=True)`
     + `BatchedTorchPolicy` FP16 (`M1=32 -> M2=96`, total `M=128`) with anti-noise gate
     (`Stage1 mean_dr>=2.0`, `Stage2 mean_dr>=2.5, z_g>=1.8, min_dg>=0.06, z_r>=2.2`, `d_c1>=-0.02`, Stage-2 non-neg).
3. Two Focused Training Stages:
   - `--stage universal_v4`: 80% `must6=8~12` graduatable buckets (`meta32<=12` + broad spectrum + catalogue),
     10% `must6=13` retention, 10% `light_dust_guide` + `yemao`; budget mix `58% (5,15), 22% (0,0), 10% (5,0), 10% (0,15)`
     with `concerto_extra_w = 0.02` (`note>0`) and `0.15` (`note==0`, preserving `0/0` concerto activation).
   - `--stage light_dust_v4`: `light_dust_guide` across all 4 loadout variants, `88% (5,15) + 12% (0,0)`,
     `concerto_extra_w = 0.02`.
4. Anti-Winner's-Curse Dual-Slice N=512 Validation (`DEV1=2026970000`, `DEV2=2026990000`):
   - Physically blocks `BLIND_SEED=2026880000 ± 60000` and `+500000 ± 60000`.
   - Evaluates two mutually disjoint slices (`256 + 256 = 512`) in GPU lockstep plus `0/0` non-regression slice
     (`N=192` on `DEV1+500000`) for `universal_v4` with HARD `0/0` guard (`dR >= -1.0`, `dGrad >= -0.015`).
   - Promotes `best.pt` strictly on conservative worst-slice score `min(score_A, score_B)` (or `0.5*min + 0.5*mean`).
5. Lossless Terminal Calibration & Auto `.npz` Export:
   - Freezes all Q/policy weights, calibrates `state_prob_head` on 16,384–32,768 trajectories,
     asserts `max|ΔQ| == 0.0`, saves `best_calibrated.pt`, and auto-exports `best.npz`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, replace
import json
import math
import os
from pathlib import Path
from random import Random
import shutil
import sys
import time
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import ensure_trainer_on_path
from stellalab.batch_policy import collate_encoded_menus
from stellalab.env import make_joint_episode
from stellalab.eval_online_search import build_eval_suites
from stellalab.export_maa import export_pt_to_npz
from stellalab.f20_exact import solve_f20_exact
from stellalab.features_joint import (
    COND_ACTION_DIM,
    COND_STATE_DIM,
    encode_joint_menu,
    is_fast_cpp_active,
    set_fast_cpp_enabled,
)
from stellalab.gpu_search import (
    find_lv0_must6_action_indices,
    rollout_handles_lockstep,
)
from stellalab.model_cond import CADENZA_II_PT, ConditionedJointGradNet
from stellalab.native_sim import build_native_sim_lib, is_native_sim_available
from stellalab.objectives import (
    DEFAULT_UNIVERSAL_OBJECTIVE,
    ModifierBudget,
    TieredObjectiveConfig,
    evaluate_terminal_state,
    make_rsi_training_objective,
)
from stellalab.online_search import (
    NativeRolloutBackend,
    OnlineZGatedSearcher,
    PublicStateSnapshot,
)
from stellalab.presets_full import (
    draw_setup_for_element,
    load_meta_32_presets,
    preset_code_to_six_pools,
    sample_broad_spectrum_pools,
)
from stellalab.teams import build_light_dust_guide_spec
from stellalab.torch_batch_policy import BatchedTorchPolicy

# ============================================================================
# Constants & Physical BLIND_SEED Firewall
# ============================================================================

DEV1_SEED = 2026970000
DEV2_SEED = 2026990000
BLIND_SEED = 2026880000
BLIND_SEED_BASES = (BLIND_SEED, BLIND_SEED + 500000)
BLIND_SEED_MARGIN = 60000

V4_STAGES = ("universal_v4", "light_dust_v4")

# Zero-EVENT 5-bucket branch quotas for v4 High-SNR ExIt mining
V4_BRANCH_BUCKET_QUOTAS: tuple[tuple[str, float], ...] = (
    ("PAGE_LV0_MUST6", 0.24),
    ("SHOP_RESTOCK_SPEC", 0.28),
    ("PAGE_LATE_REROLL", 0.20),
    ("PAGE_CRITICAL", 0.16),
    ("ENHANCE_PAGE", 0.12),
)

# Universal v4 modifier budget mix: explicit 0/0 retention
UNIVERSAL_V4_BUDGET_MIX: tuple[tuple[tuple[int, int], float], ...] = (
    ((5, 15), 0.58),
    ((0, 0), 0.22),
    ((5, 0), 0.10),
    ((0, 15), 0.10),
)

# Light-dust v4 modifier budget mix
LIGHT_DUST_V4_BUDGET_MIX: tuple[tuple[tuple[int, int], float], ...] = (
    ((5, 15), 0.88),
    ((0, 0), 0.12),
)

DUAL_STAGE_PARAM_PREFIXES: tuple[str, ...] = (
    "early_head",
    "late_head",
    "stage_gate",
)


def validate_v4_seed_base(seed_base: int, *, label: str = "seed_base") -> None:
    """Physically block BLIND_SEED=2026880000 ± 60000 and +500000 ± 60000."""
    s = int(seed_base)
    for forbidden in BLIND_SEED_BASES:
        if s == forbidden or abs(s - forbidden) < BLIND_SEED_MARGIN:
            raise ValueError(
                f"FORBIDDEN BLIND_SEED collision for {label}={s}: within ±{BLIND_SEED_MARGIN} of {forbidden}. "
                f"Use DEV1={DEV1_SEED} and DEV2={DEV2_SEED}."
            )


def validate_dual_slice_seeds(
    val_seed_1: int,
    val_seed_2: int,
    val_games_per_slice: int,
    *,
    val_00_seed: int | None = None,
) -> None:
    """Validate both disjoint dev slices (and 0/0 guard slice) against BLIND_SEED & overlap."""
    validate_v4_seed_base(val_seed_1, label="val_seed_1")
    validate_v4_seed_base(val_seed_2, label="val_seed_2")
    eff_00 = (int(val_seed_1) + 500000) if val_00_seed is None else int(val_00_seed)
    validate_v4_seed_base(eff_00, label="val_00_seed")
    if abs(int(val_seed_1) - int(val_seed_2)) < max(1, int(val_games_per_slice)):
        raise ValueError(
            f"Dual validation slices must be disjoint: val_seed_1={val_seed_1}, val_seed_2={val_seed_2}, "
            f"val_games_per_slice={val_games_per_slice}."
        )


def _resolve_episode_factory(use_fast_cpp: bool):
    set_fast_cpp_enabled(bool(use_fast_cpp))
    if use_fast_cpp:
        try:
            from stellalab.fast_env import make_fast_joint_episode

            return make_fast_joint_episode
        except Exception:
            pass
    return make_joint_episode


def _must6_count(pools: Sequence[Sequence[int]]) -> int:
    return sum(1 for row in pools for v in row if int(v) == 6)


def _shuffle_pools(rng: Random, raw_pools: Sequence[Sequence[int]]) -> tuple[tuple[int, ...], ...]:
    out: list[tuple[int, ...]] = []
    for row in raw_pools:
        lst = [int(v) for v in row]
        rng.shuffle(lst)
        out.append(tuple(lst))
    return tuple(out)


def _resolve_compute_dtype(compute_dtype: str, device: torch.device) -> str:
    key = str(compute_dtype).strip().lower()
    if key == "auto":
        return "float16" if device.type == "cuda" else "float32"
    if device.type != "cuda" and key in ("float16", "fp16"):
        return "float32"
    return key


def _make_live_torch_policy(
    model: ConditionedJointGradNet,
    device: torch.device,
    compute_dtype: str = "auto",
) -> BatchedTorchPolicy:
    eff_dt = _resolve_compute_dtype(compute_dtype, device)
    return BatchedTorchPolicy.from_model(model, device=device, compute_dtype=eff_dt)


# ============================================================================
# Task & Budget Sampling (universal_v4 & light_dust_v4)
# ============================================================================

def _sample_weighted_budget(rng: Random, mix: Sequence[tuple[tuple[int, int], float]]) -> ModifierBudget:
    u = rng.random()
    acc = 0.0
    for mode, w in mix:
        acc += float(w)
        if u <= acc:
            return ModifierBudget(int(mode[0]), int(mode[1]))
    last_mode = mix[-1][0]
    return ModifierBudget(int(last_mode[0]), int(last_mode[1]))


def sample_v4_budget(rng: Random, stage: str) -> ModifierBudget:
    if stage == "light_dust_v4":
        return _sample_weighted_budget(rng, LIGHT_DUST_V4_BUDGET_MIX)
    return _sample_weighted_budget(rng, UNIVERSAL_V4_BUDGET_MIX)


def _sample_broad_spectrum_bounded(rng: Random, min_m6: int, max_m6: int) -> tuple[tuple[int, ...], ...]:
    """Sample a realistic broad-spectrum team with must6 strictly in [min_m6, max_m6]."""
    for _ in range(32):
        pools = sample_broad_spectrum_pools(rng)
        cnt = _must6_count(pools)
        if min_m6 <= cnt <= max_m6:
            return pools
    # Deterministic fallback construction matching requested must6 count
    target_m6 = rng.randint(min_m6, max_m6)
    m6_r = [0, 0, 0]
    if target_m6 <= 10:
        m6_r[0] = min(7, max(4, target_m6 - 3))
    else:
        m6_r[0] = min(7, max(3, rng.randint(3, 6)))
    rem = target_m6 - m6_r[0]
    m6_r[1] = min(6, max(1, rem // 2 + rng.randint(0, 1)))
    m6_r[2] = max(0, rem - m6_r[1])
    if m6_r[2] > 6:
        overflow = m6_r[2] - 6
        m6_r[2] = 6
        m6_r[0] = min(9, m6_r[0] + overflow)
    pools_out: list[tuple[int, ...]] = []
    for m6 in m6_r:
        rare_m6 = min(3, max(1 if m6 >= 1 else 0, rng.randint(max(0, m6 - 9), min(3, m6))))
        norm_m6 = m6 - rare_m6
        rare_row = [6] * rare_m6 + [0] * (3 - rare_m6)
        norm_row = [6] * norm_m6 + [0] * (9 - norm_m6)
        rng.shuffle(rare_row)
        rng.shuffle(norm_row)
        pools_out.append(tuple(rare_row))
        pools_out.append(tuple(norm_row))
    return tuple(pools_out)


class V4TaskSampler:
    """Zero-leakage stage-aware task sampler for universal_v4 and light_dust_v4."""

    def __init__(self, rules: Any, catalogue: Sequence[Any]) -> None:
        self.rules = rules
        self.meta32 = load_meta_32_presets()
        self.meta32_grad = tuple(m for m in self.meta32 if 8 <= _must6_count(m.pools) <= 12)
        self.meta32_m13 = tuple(m for m in self.meta32 if _must6_count(m.pools) == 13)
        if not self.meta32_m13:
            self.meta32_m13 = tuple(m for m in self.meta32 if _must6_count(m.pools) >= 13) or self.meta32
        self.cat_grad = tuple(p for p in catalogue if 8 <= _must6_count(p.pools) <= 12)
        self.guide = build_light_dust_guide_spec()
        _, self.yemao_pools = preset_code_to_six_pools("AAAAogAAAHMAAABrzbADbYbFkAgMAGyQACQA")

    def _sample_light_dust(self, rng: Random, *, include_yemao: bool) -> tuple[str, tuple, Any, TieredObjectiveConfig]:
        ensure_trainer_on_path()
        from stella.note_rules import NoteSetup

        if (not include_yemao) or rng.random() < 0.70:
            raw_pools = self.guide.pools
            tid = "light_dust_guide"
        else:
            raw_pools = self.yemao_pools
            tid = "light_dust_yemao"
        pools = _shuffle_pools(rng, raw_pools)
        main_discs, aux_discs = rng.choice(self.guide.loadout_variants)
        setup = NoteSetup(
            tower=self.guide.tower,
            main_disc_ids=main_discs,
            auxiliary_discs=aux_discs,
            lead_element=self.guide.lead_element,
        )
        return tid, pools, setup, self.guide.objective

    def sample(
        self,
        rng: Random,
        stage: str,
        *,
        concerto_extra_w_515: float = 0.02,
        concerto_extra_w_00: float = 0.15,
        use_rsi_shaping: bool = True,
    ) -> tuple[str, tuple, Any, ModifierBudget, TieredObjectiveConfig]:
        ensure_trainer_on_path()
        from stella.joint_current.loadouts import draw_setup

        budget = sample_v4_budget(rng, stage)
        if stage == "light_dust_v4":
            tid, pools, setup, base_obj = self._sample_light_dust(rng, include_yemao=False)
            eff_c_w = float(concerto_extra_w_515)
        else:
            # universal_v4: 80% must6=8~12 graduatable | 10% must6=13 retention | 10% light_dust_guide + yemao
            u = rng.random()
            seed_setup = rng.randrange(1, 2**62)
            if u < 0.80:
                sub = rng.random()
                if sub < 0.45 and self.meta32_grad:
                    m = rng.choice(self.meta32_grad)
                    pools = _shuffle_pools(rng, m.pools)
                    setup = draw_setup_for_element(
                        seed_setup, m.tower, m.lead_element, self.rules, disc_eet=m.element_eet
                    )
                    tid = m.team_id
                elif sub < 0.80 or not self.cat_grad:
                    pools = _sample_broad_spectrum_bounded(rng, 8, 12)
                    setup = draw_setup(seed_setup, rules=self.rules)
                    tid = "broad_m8_12"
                else:
                    preset = rng.choice(self.cat_grad)
                    pools = _shuffle_pools(rng, preset.pools)
                    setup = draw_setup(seed_setup, rules=self.rules)
                    tid = preset.name
                base_obj = DEFAULT_UNIVERSAL_OBJECTIVE
            elif u < 0.90:
                if rng.random() < 0.65 and self.meta32_m13:
                    m = rng.choice(self.meta32_m13)
                    pools = _shuffle_pools(rng, m.pools)
                    setup = draw_setup_for_element(
                        seed_setup, m.tower, m.lead_element, self.rules, disc_eet=m.element_eet
                    )
                    tid = m.team_id
                else:
                    pools = _sample_broad_spectrum_bounded(rng, 13, 13)
                    setup = draw_setup(seed_setup, rules=self.rules)
                    tid = "broad_m13"
                base_obj = DEFAULT_UNIVERSAL_OBJECTIVE
            else:
                tid, pools, setup, base_obj = self._sample_light_dust(rng, include_yemao=True)

            # Explicit 0/0 retention weighting so 0/0 concerto activation never degrades
            eff_c_w = float(concerto_extra_w_00) if budget.note_budget == 0 else float(concerto_extra_w_515)

        if use_rsi_shaping:
            obj_cfg = make_rsi_training_objective(base_obj, concerto_extra_level=eff_c_w)
        else:
            obj_cfg = replace(base_obj, w_concerto_extra_level=eff_c_w)
        return tid, pools, setup, budget, obj_cfg


# ============================================================================
# v4 Zero-EVENT Branch Mining & Two-Tier High-SNR Teacher (F20 Exact + CRN)
# ============================================================================

@dataclass(frozen=True)
class V4TeacherGateConfig:
    """Two-stage CRN & F20 exact anti-noise gate configuration."""

    # Stage 1 screen (M1=32)
    s1_z_g: float = 1.1
    s1_min_dg: float = 0.05
    s1_z_r: float = 1.5
    s1_min_dr: float = 2.0
    s1_min_dc1: float = -0.04

    # Stage 2 final gate (M1+M2=128)
    s2_z_g: float = 1.8
    s2_min_dg: float = 0.06
    s2_z_r: float = 2.2
    s2_min_dr: float = 2.5
    min_dg_for_r_override: float = -1e-6
    min_dc1_guard: float = -0.02

    # SE floors & Stage-2 non-negativity anti-winner's-curse guard
    se_g_floor: float = 0.025
    se_r_floor: float = 0.8
    require_stage2_nonneg: bool = True

    # Tier 1: F20 exact DP override gate (zero sampling variance!)
    f20_min_dg: float = 0.03
    f20_min_dr: float = 1.5
    f20_exact_z: float = 5.0
    f20_max_states: int = 20000


def classify_v4_branch_bucket(
    snapshot: PublicStateSnapshot,
    actions: Sequence[Any],
    feat: Mapping[str, np.ndarray],
    q_vals: np.ndarray,
    greedy_idx: int,
) -> tuple[str, float]:
    """Classify a decision menu into 5 zero-EVENT v4 branch buckets (NEVER mines EVENT)."""
    if len(actions) <= 1:
        return "SKIP", 0.0
    core = snapshot.core
    phase = str(core.phase)
    if phase == "EVENT":
        # Strictly ZERO EVENT branches!
        return "SKIP", 0.0

    ca = feat["cond_actions"]
    cs = feat["cond_state"]
    q_arr = np.asarray(q_vals, dtype=np.float64)
    if q_arr.size >= 2:
        part = np.partition(q_arr, -2)
        q_gap = float(part[-1] - part[-2])
    else:
        q_gap = 99.0
    close_bonus = 0.45 if q_gap <= 0.40 else (0.20 if q_gap <= 0.80 else 0.0)

    if phase == "PAGE":
        lv0_m6 = find_lv0_must6_action_indices(snapshot, actions)
        if lv0_m6:
            greedy_missed = int(greedy_idx) not in set(lv0_m6)
            is_rare_lv0 = bool(cs.shape[0] > 169 and cs[169] > 0.5)
            prio = (4.5 if greedy_missed else 3.2) + (0.35 if is_rare_lv0 else 0.0) + close_bonus
            return "PAGE_LV0_MUST6", float(prio)

        has_fatal_slot = bool(ca.shape[1] > 77 and (ca[:, 77] > 0.5).any())
        has_reroll = any(str(a.kind) == "REROLL" for a in actions)
        has_reroll_spec = bool(ca.shape[1] > 87 and (ca[:, 87] > 0.5).any())
        if int(core.floor) >= 12 and has_reroll:
            breaches_safe = bool((ca[:, 69] > 0.5).any() or (ca[:, 70] > 0.5).any())
            near_safe = bool(cs.shape[0] > 156 and cs[156] < 0.2)
            if has_fatal_slot or has_reroll_spec:
                base = 3.7
            elif int(core.floor) >= 17 and breaches_safe:
                base = 3.5
            elif int(core.floor) >= 17:
                base = 3.2
            elif breaches_safe or near_safe:
                base = 2.9
            else:
                base = 2.4
            return "PAGE_LATE_REROLL", float(base + close_bonus)

        has_pollute = bool(ca.shape[1] > 86 and (ca[:, 86] > 0.5).any())
        if has_fatal_slot:
            return "PAGE_CRITICAL", float(3.6 + close_bonus)
        if has_pollute:
            return "PAGE_CRITICAL", float(3.1 + close_bonus)
        if (ca[:, 19] > 0.5).any() or (ca[:, 26] > 0.05).any():
            return "PAGE_CRITICAL", float(2.8 + close_bonus)
        base = 2.0 if (ca[:, 16] > 0.5).any() else 1.4
        return "PAGE_CRITICAL", float(base + close_bonus)

    if phase == "SHOP":
        c1_collapse = bool(cs.shape[0] > 160 and cs[160] > 0.5)
        f20_spec_crisis = bool(cs.shape[0] > 165 and cs[165] > 0.5)
        has_restock = any(str(a.kind) == "RESTOCK" for a in actions)
        has_burn_restock = bool(ca.shape[1] > 83 and (ca[:, 83] > 0.5).any())
        has_spec_buy = bool(ca.shape[1] > 84 and (ca[:, 84] > 0.5).any())
        has_note = any(str(a.kind) == "BUY_NOTE" for a in actions)
        is_f20_exact_cand = bool(int(core.shopOrdinal) == 4 and int(core.restocks) == 0)

        if f20_spec_crisis or (c1_collapse and has_spec_buy):
            base = 4.4
        elif c1_collapse:
            base = 4.0
        elif has_burn_restock or (has_restock and int(core.shopOrdinal) >= 3):
            base = 3.8
        elif is_f20_exact_cand:
            base = 3.6
        elif has_restock:
            base = 3.3
        elif has_note:
            base = 3.0
        else:
            base = 2.5
        return "SHOP_RESTOCK_SPEC", float(base + close_bonus)

    if phase == "ENHANCE_PAGE":
        if (ca[:, 19] > 0.5).any() or (ca[:, 26] > 0.05).any():
            return "ENHANCE_PAGE", float(2.8 + close_bonus)
        if (ca[:, 16] > 0.5).any():
            return "ENHANCE_PAGE", float(2.3 + close_bonus)
        return "ENHANCE_PAGE", float(1.7 + close_bonus)

    return "SKIP", 0.0


def select_v4_bucketed_branches(
    candidates: Sequence[tuple],
    n_branches: int,
    quotas_spec: Sequence[tuple[str, float]] = V4_BRANCH_BUCKET_QUOTAS,
) -> tuple[list[tuple], dict[str, int]]:
    """Select up to `n_branches` menus across the 5 zero-EVENT buckets using largest-remainder quotas."""
    bucket_names = [name for name, _ in quotas_spec]
    counts_out = {name: 0 for name in bucket_names}
    if n_branches <= 0 or not candidates:
        return [], counts_out

    grouped: dict[str, list[tuple]] = {name: [] for name in bucket_names}
    for item in candidates:
        bname = str(item[0])
        if bname in grouped:
            grouped[bname].append(item)
    for arr in grouped.values():
        arr.sort(key=lambda x: float(x[1]), reverse=True)

    raw = [(name, n_branches * float(frac)) for name, frac in quotas_spec]
    quotas = {name: int(math.floor(val)) for name, val in raw}
    rem = int(n_branches) - sum(quotas.values())
    if rem > 0:
        order = sorted(
            range(len(raw)),
            key=lambda idx: (raw[idx][1] - math.floor(raw[idx][1]), -idx),
            reverse=True,
        )
        for idx in order[:rem]:
            quotas[raw[idx][0]] += 1

    selected: list[tuple] = []
    ptrs = {name: 0 for name in bucket_names}
    for name in bucket_names:
        take = min(quotas[name], len(grouped[name]))
        if take > 0:
            selected.extend(grouped[name][:take])
            ptrs[name] = take
            counts_out[name] += take

    while len(selected) < n_branches:
        progressed = False
        for name in bucket_names:
            arr = grouped[name]
            p = ptrs[name]
            if p < len(arr):
                selected.append(arr[p])
                ptrs[name] = p + 1
                counts_out[name] += 1
                progressed = True
                if len(selected) >= n_branches:
                    break
        if not progressed:
            break

    return selected, counts_out


def select_v4_branch_candidates(
    snapshot: PublicStateSnapshot,
    actions: Sequence[Any],
    q_vals: np.ndarray,
    greedy_idx: int,
    *,
    top_k: int = 4,
    max_cand_q_gap: float = 3.5,
) -> tuple[int, ...]:
    """Select distinct candidate action indices for CRN rollout; ALWAYS force-includes Lv0-must6 & key SHOP decisions."""
    distinct = OnlineZGatedSearcher._distinct_ordered_indices(snapshot, actions, q_vals, int(greedy_idx))
    if len(distinct) <= 1:
        return tuple(distinct)

    phase = str(snapshot.core.phase)
    eff_k = max(2, int(top_k) + (1 if phase == "SHOP" else 0))
    base_idx = int(distinct[0])
    base_q = float(q_vals[base_idx])
    cands = [base_idx]
    for idx in distinct[1:]:
        if len(cands) >= eff_k:
            break
        if (base_q - float(q_vals[idx])) > max_cand_q_gap and len(cands) >= 2:
            continue
        cands.append(int(idx))

    # Hard force-include: Lv0 must6 cards on PAGE regardless of Q-gap or top_k!
    if phase == "PAGE":
        lv0_set = set(find_lv0_must6_action_indices(snapshot, actions))
        for idx in distinct[1:]:
            if idx in lv0_set and int(idx) not in cands:
                cands.append(int(idx))
    elif phase == "SHOP":
        # Ensure RESTOCK, ENHANCE, LEAVE, and specified drinks (type==2) are explored under collapse/restock shops
        for idx in distinct[1:]:
            if int(idx) in cands:
                continue
            act = actions[idx]
            ak = str(act.kind)
            if ak in ("RESTOCK", "ENHANCE", "LEAVE") or (ak == "BUY" and int(getattr(act, "type", 0)) == 2):
                cands.append(int(idx))
                if len(cands) >= eff_k + 3:
                    break

    return tuple(cands)


def try_extract_f20_exact_label(
    snapshot: PublicStateSnapshot,
    actions: Sequence[Any],
    rules: Any,
    budget: ModifierBudget,
    obj_cfg: TieredObjectiveConfig,
    greedy_idx: int,
    *,
    gate: V4TeacherGateConfig = V4TeacherGateConfig(),
) -> dict[str, Any] | None:
    """Tier-1 Zero-Variance Exact Teacher: invoke `solve_f20_exact` when shopOrdinal==4, restocks==0, phase=="SHOP".

    Returns None when outside exact envelope or unsolved; otherwise returns exact Q/P arrays and override decision.
    """
    core = snapshot.core
    if (
        str(core.phase) != "SHOP"
        or int(core.shopOrdinal) != 4
        or int(core.restocks) != 0
        or str(core.shopReturnPhase) != "END"
    ):
        return None

    res = solve_f20_exact(
        snapshot,
        actions,
        rules,
        budget,
        obj_cfg,
        max_states=int(gate.f20_max_states),
        allow_single_no_reroll_drink=True,
    )
    if not res.solved:
        return None

    na = len(actions)
    ga = min(max(0, int(greedy_idx)), max(0, na - 1))
    r_mean = res.q_reward.astype(np.float32, copy=True)
    p_mean = np.stack([res.p_grad, res.p_must6, res.p_c1], axis=-1).astype(np.float32)

    best_a = ga
    best_key = (0.0, 0.0)
    best_dg = 0.0
    best_dr = 0.0
    best_dc1 = 0.0
    for a_i in range(na):
        if a_i == ga:
            continue
        dg = float(res.p_grad[a_i] - res.p_grad[ga])
        dr = float(res.q_reward[a_i] - res.q_reward[ga])
        dc1 = float(res.p_c1[a_i] - res.p_c1[ga])
        if dc1 < float(gate.min_dc1_guard) - 1e-12:
            continue
        pass_g = dg >= float(gate.f20_min_dg)
        pass_r = (dg >= float(gate.min_dg_for_r_override)) and (dr >= float(gate.f20_min_dr))
        if pass_g or pass_r:
            cand_key = (dg, dr)
            if cand_key > best_key:
                best_key = cand_key
                best_a = a_i
                best_dg = dg
                best_dr = dr
                best_dc1 = dc1

    is_override = best_a != ga
    return {
        "solved": True,
        "exact_mode": str(res.exact_mode),
        "is_override": bool(is_override),
        "expert_idx": int(best_a if is_override else ga),
        "expert_z": float(gate.f20_exact_z if is_override else 0.0),
        "r_mean": r_mean,
        "p_mean": p_mean,
        "eval_mask": np.ones(na, dtype=np.bool_),
        "d_grad": float(best_dg),
        "d_R": float(best_dr),
        "d_c1": float(best_dc1),
        "states_expanded": int(res.states_expanded),
        "elapsed_ms": float(res.elapsed_ms),
    }


def screen_v4_stage1(
    g1: np.ndarray,
    r1: np.ndarray,
    c1_1: np.ndarray,
    gate: V4TeacherGateConfig = V4TeacherGateConfig(),
) -> int | None:
    """Stage-1 CRN anti-noise screen over candidate-major matrices [K, M1] (row 0 = greedy)."""
    k, m1 = g1.shape
    if k <= 1 or m1 <= 1:
        return None
    sqrt_m = math.sqrt(float(m1))
    best_ci: int | None = None
    best_key = (-1e9, -1e9)
    for ci in range(1, k):
        dg = g1[ci] - g1[0]
        dr = r1[ci] - r1[0]
        dc1 = c1_1[ci] - c1_1[0]
        mean_dg = float(dg.mean())
        mean_dr = float(dr.mean())
        mean_dc1 = float(dc1.mean())
        if mean_dc1 < float(gate.s1_min_dc1) - 1e-12:
            continue
        se_g = float(dg.std(ddof=1) / sqrt_m)
        se_r = float(dr.std(ddof=1) / sqrt_m)
        z_g = mean_dg / max(se_g, float(gate.se_g_floor))
        z_r = mean_dr / max(se_r, float(gate.se_r_floor))
        pass_g = (z_g >= float(gate.s1_z_g) and mean_dg >= float(gate.s1_min_dg)) or (
            mean_dg >= float(gate.s1_min_dg) + 0.03
        )
        pass_r = (
            mean_dg >= float(gate.min_dg_for_r_override)
            and z_r >= float(gate.s1_z_r)
            and mean_dr >= float(gate.s1_min_dr)
        )
        if pass_g or pass_r:
            cand_key = (mean_dg, mean_dr)
            if cand_key > best_key:
                best_key = cand_key
                best_ci = ci
    return best_ci


def confirm_v4_stage2(
    g1_pair: np.ndarray,
    r1_pair: np.ndarray,
    c1_1_pair: np.ndarray,
    g2_pair: np.ndarray | None,
    r2_pair: np.ndarray | None,
    c1_2_pair: np.ndarray | None,
    gate: V4TeacherGateConfig = V4TeacherGateConfig(),
) -> tuple[bool, float, dict[str, float]]:
    """Stage-2 CRN final confirmation gate (`z_g>=1.8, min_dg>=0.06, z_r>=2.2, mean_dr>=2.5, d_c1>=-0.02`)."""
    if g2_pair is not None and r2_pair is not None and c1_2_pair is not None:
        g_tot = np.concatenate((g1_pair, g2_pair), axis=1)
        r_tot = np.concatenate((r1_pair, r2_pair), axis=1)
        c1_tot = np.concatenate((c1_1_pair, c1_2_pair), axis=1)
    else:
        g_tot, r_tot, c1_tot = g1_pair, r1_pair, c1_1_pair

    m_tot = int(g_tot.shape[1])
    if m_tot <= 1:
        return False, 0.0, {"mean_dg": 0.0, "mean_dr": 0.0, "mean_dc1": 0.0, "z_g": 0.0, "z_r": 0.0}

    sqrt_m = math.sqrt(float(m_tot))
    dg = g_tot[1] - g_tot[0]
    dr = r_tot[1] - r_tot[0]
    dc1 = c1_tot[1] - c1_tot[0]
    mean_dg = float(dg.mean())
    mean_dr = float(dr.mean())
    mean_dc1 = float(dc1.mean())
    se_g = float(dg.std(ddof=1) / sqrt_m)
    se_r = float(dr.std(ddof=1) / sqrt_m)
    z_g = mean_dg / max(se_g, float(gate.se_g_floor))
    z_r = mean_dr / max(se_r, float(gate.se_r_floor))

    pass_g = (z_g >= float(gate.s2_z_g)) and (mean_dg >= float(gate.s2_min_dg))
    pass_r = (
        (mean_dg >= float(gate.min_dg_for_r_override))
        and (z_r >= float(gate.s2_z_r))
        and (mean_dr >= float(gate.s2_min_dr))
    )
    pass_c1 = mean_dc1 >= float(gate.min_dc1_guard) - 1e-12

    pass_s2_nonneg = True
    if g2_pair is not None and r2_pair is not None and gate.require_stage2_nonneg:
        s2_dg = float((g2_pair[1] - g2_pair[0]).mean())
        s2_dr = float((r2_pair[1] - r2_pair[0]).mean())
        if s2_dg < -1e-6 or (abs(s2_dg) <= 1e-6 and s2_dr <= 0.0):
            pass_s2_nonneg = False

    is_override = bool((pass_g or pass_r) and pass_c1 and pass_s2_nonneg)
    z_eff = float(max(z_g if pass_g else 0.0, 0.75 * z_r if pass_r else 0.0)) if is_override else 0.0
    stats = {
        "mean_dg": mean_dg,
        "mean_dr": mean_dr,
        "mean_dc1": mean_dc1,
        "z_g": z_g,
        "z_r": z_r,
    }
    return is_override, z_eff, stats


# ============================================================================
# Lockstep Self-Play Episode Collection & High-SNR Teacher Labeling
# ============================================================================

def _run_lockstep_episodes(
    live_policy: BatchedTorchPolicy,
    episodes: list[Any],
    budgets: list[ModifierBudget],
    rules: Any,
    pure_legal_fn: Any,
    *,
    epsilon: float = 0.0,
    temperature: float = 0.0,
    rng: Random | None = None,
    record_steps: bool = False,
    record_mid_probs: bool = False,
) -> tuple[list[list[tuple]], list[np.ndarray | None]]:
    """Run a concurrent batch of FastJointEpisodes in GPU lockstep using BatchedTorchPolicy."""
    n = len(episodes)
    traces: list[list[tuple]] = [[] for _ in range(n)]
    mid_probs: list[np.ndarray | None] = [None] * n
    active = [i for i in range(n) if not episodes[i].done]

    while active:
        need: list[int] = []
        for idx in active:
            ep = episodes[idx]
            while not ep.done and len(ep.actions) == 1:
                ep.step(ep.actions[0])
            if not ep.done:
                need.append(idx)
        if not need:
            break

        feats = [
            encode_joint_menu(
                episodes[i].state,
                episodes[i].actions,
                rules,
                budgets[i],
                pure_legal_actions_fn=pure_legal_fn,
            )
            for i in need
        ]
        packed = collate_encoded_menus(feats)
        need_full = bool(record_steps or record_mid_probs or (rng is not None and temperature > 1e-6))
        pred = live_policy.predict_batch(
            packed.pure_rows,
            packed.pure_offsets,
            packed.cond_state,
            packed.cond_actions,
            packed.joint_to_pure,
            packed.act_offsets,
            rollout_only=(not need_full),
            return_scores=need_full,
        )
        a_off = packed.act_offsets
        q_flat = pred["q"] if need_full else None
        sp_mat = pred["state_probs"] if need_full else None
        chosen_batch = pred["chosen"]

        next_active: list[int] = []
        for row_i, ep_idx in enumerate(need):
            ep = episodes[ep_idx]
            acts = tuple(ep.actions)
            na = len(acts)
            greedy_a = int(chosen_batch[row_i])
            if need_full and q_flat is not None:
                st_a = int(a_off[row_i])
                ed_a = int(a_off[row_i + 1])
                q_vals = q_flat[st_a:ed_a]
            else:
                q_vals = None

            if record_mid_probs and sp_mat is not None and mid_probs[ep_idx] is None and int(ep.state.core.floor) >= 11:
                mid_probs[ep_idx] = sp_mat[row_i].copy()

            if rng is not None and epsilon > 0.0 and rng.random() < epsilon:
                chosen = rng.randrange(na)
            elif rng is not None and temperature > 1e-6 and q_vals is not None:
                shifted = (q_vals - float(q_vals.max())) / float(temperature)
                probs = np.exp(np.clip(shifted, -30.0, 0.0))
                probs = probs / max(1e-12, float(probs.sum()))
                u = rng.random()
                c = 0.0
                chosen = na - 1
                for j, p in enumerate(probs):
                    c += float(p)
                    if u <= c:
                        chosen = j
                        break
            else:
                chosen = greedy_a

            if record_steps and q_vals is not None:
                snap = PublicStateSnapshot.from_joint_root(ep.state)
                bucket, prio = classify_v4_branch_bucket(snap, acts, feats[row_i], q_vals, greedy_a)
                # Keep zero-leakage PublicStateSnapshot only for eligible non-EVENT buckets
                keep_snap = snap if bucket != "SKIP" else None
                traces[ep_idx].append(
                    (
                        feats[row_i],
                        int(chosen),
                        int(greedy_a),
                        q_vals.astype(np.float32, copy=True),
                        keep_snap,
                        acts if keep_snap is not None else None,
                        bucket,
                        float(prio),
                    )
                )

            ep.step(acts[chosen])
            if not ep.done:
                next_active.append(ep_idx)
        active = next_active

    return traces, mid_probs


def collect_v4_round_data(
    live_policy: BatchedTorchPolicy,
    task_sampler: V4TaskSampler,
    rules: Any,
    pure_legal_fn: Any,
    backend: NativeRolloutBackend,
    *,
    stage: str,
    n_episodes: int,
    n_branches: int,
    sim_batch: int,
    m1: int,
    m2: int,
    branch_top_k: int,
    branch_chunk: int,
    max_gpu_batch: int,
    epsilon: float,
    temperature: float,
    concerto_extra_w_515: float,
    concerto_extra_w_00: float,
    use_rsi_shaping: bool,
    gate: V4TeacherGateConfig,
    ep_factory: Any,
    rng: Random,
) -> dict[str, Any]:
    """Collect on-policy episodes + mine zero-EVENT branches + label via F20 Exact DP & Two-Stage CRN GPU Lockstep."""
    mc_samples: list[tuple[dict[str, np.ndarray], int, float, np.ndarray]] = []
    branch_candidates: list[tuple] = []
    near_miss_eps = 0
    grad_eps = 0
    budget_00_eps = 0

    ep_done = 0
    while ep_done < n_episodes:
        cur_b = min(max(1, int(sim_batch)), n_episodes - ep_done)
        eps: list[Any] = []
        budgets: list[ModifierBudget] = []
        objs: list[TieredObjectiveConfig] = []
        for _ in range(cur_b):
            ep_seed = rng.randrange(1, 2**62)
            tid, pools, setup, budget, obj_cfg = task_sampler.sample(
                rng,
                stage,
                concerto_extra_w_515=concerto_extra_w_515,
                concerto_extra_w_00=concerto_extra_w_00,
                use_rsi_shaping=use_rsi_shaping,
            )
            if budget.pot_budget == 0 and budget.note_budget == 0:
                budget_00_eps += 1
            ep = ep_factory(
                pools,
                seed=ep_seed,
                setup=setup,
                name=tid,
                group=stage,
                strict_live_events=True,
            )
            eps.append(ep)
            budgets.append(budget)
            objs.append(obj_cfg)

        traces, _ = _run_lockstep_episodes(
            live_policy,
            eps,
            budgets,
            rules,
            pure_legal_fn,
            epsilon=epsilon,
            temperature=temperature,
            rng=rng,
            record_steps=True,
            record_mid_probs=False,
        )

        for ep, budget, obj_cfg, tr in zip(eps, budgets, objs, traces):
            ev = evaluate_terminal_state(
                ep.state.core.H,
                ep.state.core.pools,
                ep.state.notes,
                ep.state.setup.main_disc_ids,
                rules,
                budget,
                obj_cfg,
            )
            r_val = float(ev.tiered_reward)
            y_prob = np.array(
                [float(ev.mod_graduated), float(ev.mod_all_must6), float(ev.mod_all_concerto_lv1)],
                dtype=np.float32,
            )
            if ev.mod_graduated:
                grad_eps += 1

            must6_unacq = max(0, int(ev.raw_must6_total) - int(ev.mod_must6_unlocked))
            f19_20_rerolls = sum(
                1
                for item in tr
                if item[0]["cond_state"][127] > 0.5 and item[0]["cond_actions"][item[1], 1] > 0.5
            )
            had_fatal_slot = any(
                item[0]["cond_actions"].shape[1] > 77 and (item[0]["cond_actions"][:, 77] > 0.5).any()
                for item in tr
            )
            c1_miss = bool(ev.mod_all_must6 and (not ev.mod_all_concerto_lv1))
            is_near_miss = (not ev.mod_graduated) and (
                must6_unacq <= 2 or c1_miss or f19_20_rerolls >= 2 or had_fatal_slot
            )
            if is_near_miss:
                near_miss_eps += 1

            nm_bonus = 0.80 if is_near_miss else 0.0
            step_stride = max(1, len(tr) // 16)
            for s_idx, (feat, chosen, greedy_a, q_vals, snap, acts, bucket, prio) in enumerate(tr):
                if s_idx % step_stride == 0 or prio >= 2.8:
                    mc_samples.append((feat, chosen, r_val, y_prob))
                if snap is not None and acts is not None and bucket != "SKIP":
                    eff_prio = prio + nm_bonus + rng.random() * 0.60
                    branch_candidates.append(
                        (bucket, eff_prio, feat, snap, acts, budget, obj_cfg, greedy_a, q_vals)
                    )
        ep_done += cur_b

    selected, bucket_counts = select_v4_bucketed_branches(branch_candidates, n_branches)

    branch_samples: list[dict[str, Any]] = []
    f20_exact_solved = 0
    f20_exact_overrides = 0
    crn_evaluated = 0
    stage2_confirmed = 0
    crn_overrides = 0
    dc1_vetoes = 0

    crn_queue: list[tuple] = []
    for item in selected:
        bucket, _prio, feat, snap, acts, budget, obj_cfg, greedy_a, q_vals = item
        # Tier 1: Zero-variance F20 exact Expectimax FIRST!
        f20_lbl = try_extract_f20_exact_label(snap, acts, rules, budget, obj_cfg, greedy_a, gate=gate)
        if f20_lbl is not None:
            f20_exact_solved += 1
            if f20_lbl["is_override"]:
                f20_exact_overrides += 1
            branch_samples.append(
                {
                    "feat": feat,
                    "r_mean": f20_lbl["r_mean"],
                    "p_mean": f20_lbl["p_mean"],
                    "eval_mask": f20_lbl["eval_mask"],
                    "expert_idx": int(f20_lbl["expert_idx"]),
                    "expert_z": float(f20_lbl["expert_z"]),
                    "is_override": bool(f20_lbl["is_override"]),
                    "greedy_idx": int(greedy_a),
                    "source": "f20_exact",
                    "bucket": bucket,
                }
            )
            continue
        crn_queue.append(item)

    # Tier 2: Two-stage CRN GPU Lockstep over all remaining branches in chunks
    eff_chunk = max(1, int(branch_chunk))
    for st in range(0, len(crn_queue), eff_chunk):
        chunk = crn_queue[st : st + eff_chunk]
        s1_entries: list[tuple] = []
        s2_entries: list[tuple] = []
        try:
            # Stage 1 spawn & initial candidate step
            for item in chunk:
                bucket, _prio, feat, snap, acts, budget, obj_cfg, greedy_a, q_vals = item
                na = len(acts)
                cands = select_v4_branch_candidates(
                    snap, acts, q_vals, greedy_a, top_k=branch_top_k
                )
                if len(cands) <= 1 or m1 <= 0:
                    continue
                crn_seed = rng.randrange(1, 2**62)
                src_h = backend.spawn_from_public_state(snap, budget, obj_cfg, int(m1), crn_seed)
                try:
                    caller_cands = [acts[idx] for idx in cands]
                    sim_idx_arr = np.asarray(
                        backend.resolve_root_action_indices(src_h, caller_cands), dtype=np.int64
                    )
                    valid_pairs = [(int(c), int(s)) for c, s in zip(cands, sim_idx_arr) if int(s) >= 0]
                    if len(valid_pairs) < 2 or int(sim_idx_arr[0]) < 0:
                        continue
                    matched_cands = tuple(c for c, _ in valid_pairs)
                    sim_cands = np.asarray([s for _, s in valid_pairs], dtype=np.int32)
                    k = len(matched_cands)
                    roll_h = src_h.clone_batch(k)
                finally:
                    src_h.close()
                roll_h.batch_step(
                    np.repeat(sim_cands, int(m1)),
                    active_indices=np.arange(k * int(m1), dtype=np.int32),
                )
                s1_entries.append(
                    (bucket, feat, snap, acts, budget, obj_cfg, int(greedy_a), na, matched_cands, crn_seed, roll_h)
                )

            if s1_entries:
                rollout_handles_lockstep(
                    [e[-1] for e in s1_entries],
                    live_policy,
                    max_gpu_batch=int(max_gpu_batch),
                )
                for entry in s1_entries:
                    bucket, feat, snap, acts, budget, obj_cfg, greedy_a, na, matched_cands, crn_seed, roll_h = entry
                    te1 = roll_h.batch_terminal_eval()
                    roll_h.close()
                    crn_evaluated += 1
                    k = len(matched_cands)
                    g1 = np.asarray(te1["graduated"], dtype=np.float64).reshape(k, int(m1))
                    r1 = np.asarray(te1["reward"], dtype=np.float64).reshape(k, int(m1))
                    m6_1 = np.asarray(te1["all_must6_maxed"], dtype=np.float64).reshape(k, int(m1))
                    c1_1 = np.asarray(te1["all_concerto_lv1"], dtype=np.float64).reshape(k, int(m1))

                    r_mean = np.zeros(na, dtype=np.float32)
                    p_mean = np.zeros((na, 3), dtype=np.float32)
                    eval_mask = np.zeros(na, dtype=np.bool_)
                    for loc_k, act_idx in enumerate(matched_cands):
                        r_mean[act_idx] = float(r1[loc_k].mean())
                        p_mean[act_idx, 0] = float(g1[loc_k].mean())
                        p_mean[act_idx, 1] = float(m6_1[loc_k].mean())
                        p_mean[act_idx, 2] = float(c1_1[loc_k].mean())
                        eval_mask[act_idx] = True

                    best_ci = screen_v4_stage1(g1, r1, c1_1, gate)
                    if best_ci is None:
                        branch_samples.append(
                            {
                                "feat": feat,
                                "r_mean": r_mean,
                                "p_mean": p_mean,
                                "eval_mask": eval_mask,
                                "expert_idx": greedy_a,
                                "expert_z": 0.0,
                                "is_override": False,
                                "greedy_idx": greedy_a,
                                "source": "crn_keep",
                                "bucket": bucket,
                            }
                        )
                        continue

                    if int(m2) <= 0:
                        is_ovr, z_eff, st_d = confirm_v4_stage2(
                            g1[[0, best_ci]], r1[[0, best_ci]], c1_1[[0, best_ci]], None, None, None, gate
                        )
                        if (not is_ovr) and st_d["mean_dc1"] < float(gate.min_dc1_guard) - 1e-12:
                            dc1_vetoes += 1
                        if is_ovr:
                            crn_overrides += 1
                        branch_samples.append(
                            {
                                "feat": feat,
                                "r_mean": r_mean,
                                "p_mean": p_mean,
                                "eval_mask": eval_mask,
                                "expert_idx": int(matched_cands[best_ci] if is_ovr else greedy_a),
                                "expert_z": float(z_eff),
                                "is_override": bool(is_ovr),
                                "greedy_idx": greedy_a,
                                "source": "crn_s1_ovr" if is_ovr else "crn_keep",
                                "bucket": bucket,
                            }
                        )
                        continue

                    # Spawn Stage 2 independent CRN particles for (greedy, best_challenger)
                    pair_cands = (matched_cands[0], matched_cands[best_ci])
                    src2 = backend.spawn_from_public_state(snap, budget, obj_cfg, int(m2), crn_seed + int(m1))
                    try:
                        caller_p = [acts[idx] for idx in pair_cands]
                        s_idx2 = np.asarray(backend.resolve_root_action_indices(src2, caller_p), dtype=np.int64)
                        if s_idx2.size < 2 or int(s_idx2[0]) < 0 or int(s_idx2[1]) < 0:
                            branch_samples.append(
                                {
                                    "feat": feat,
                                    "r_mean": r_mean,
                                    "p_mean": p_mean,
                                    "eval_mask": eval_mask,
                                    "expert_idx": greedy_a,
                                    "expert_z": 0.0,
                                    "is_override": False,
                                    "greedy_idx": greedy_a,
                                    "source": "crn_keep",
                                    "bucket": bucket,
                                }
                            )
                            continue
                        roll2 = src2.clone_batch(2)
                    finally:
                        src2.close()
                    roll2.batch_step(
                        np.repeat(s_idx2[:2].astype(np.int32), int(m2)),
                        active_indices=np.arange(2 * int(m2), dtype=np.int32),
                    )
                    s2_entries.append(
                        (
                            bucket,
                            feat,
                            greedy_a,
                            r_mean,
                            p_mean,
                            eval_mask,
                            pair_cands,
                            g1[[0, best_ci]],
                            r1[[0, best_ci]],
                            m6_1[[0, best_ci]],
                            c1_1[[0, best_ci]],
                            roll2,
                        )
                    )
                s1_entries.clear()

            if s2_entries:
                rollout_handles_lockstep(
                    [e[-1] for e in s2_entries],
                    live_policy,
                    max_gpu_batch=int(max_gpu_batch),
                )
                for entry in s2_entries:
                    (
                        bucket,
                        feat,
                        greedy_a,
                        r_mean,
                        p_mean,
                        eval_mask,
                        pair_cands,
                        g1_p,
                        r1_p,
                        m6_1_p,
                        c1_1_p,
                        roll2,
                    ) = entry
                    te2 = roll2.batch_terminal_eval()
                    roll2.close()
                    stage2_confirmed += 1
                    g2_p = np.asarray(te2["graduated"], dtype=np.float64).reshape(2, int(m2))
                    r2_p = np.asarray(te2["reward"], dtype=np.float64).reshape(2, int(m2))
                    m6_2_p = np.asarray(te2["all_must6_maxed"], dtype=np.float64).reshape(2, int(m2))
                    c1_2_p = np.asarray(te2["all_concerto_lv1"], dtype=np.float64).reshape(2, int(m2))

                    # Update pair action targets with full M1+M2 high-SNR averages
                    g_comb = np.concatenate((g1_p, g2_p), axis=1)
                    r_comb = np.concatenate((r1_p, r2_p), axis=1)
                    m6_comb = np.concatenate((m6_1_p, m6_2_p), axis=1)
                    c1_comb = np.concatenate((c1_1_p, c1_2_p), axis=1)
                    for row_k, act_idx in enumerate(pair_cands):
                        r_mean[act_idx] = float(r_comb[row_k].mean())
                        p_mean[act_idx, 0] = float(g_comb[row_k].mean())
                        p_mean[act_idx, 1] = float(m6_comb[row_k].mean())
                        p_mean[act_idx, 2] = float(c1_comb[row_k].mean())
                        eval_mask[act_idx] = True

                    is_ovr, z_eff, st_d = confirm_v4_stage2(g1_p, r1_p, c1_1_p, g2_p, r2_p, c1_2_p, gate)
                    if (not is_ovr) and st_d["mean_dc1"] < float(gate.min_dc1_guard) - 1e-12:
                        dc1_vetoes += 1
                    if is_ovr:
                        crn_overrides += 1
                    branch_samples.append(
                        {
                            "feat": feat,
                            "r_mean": r_mean,
                            "p_mean": p_mean,
                            "eval_mask": eval_mask,
                            "expert_idx": int(pair_cands[1] if is_ovr else greedy_a),
                            "expert_z": float(z_eff),
                            "is_override": bool(is_ovr),
                            "greedy_idx": greedy_a,
                            "source": "crn_s2_ovr" if is_ovr else "crn_s2_keep",
                            "bucket": bucket,
                        }
                    )
                s2_entries.clear()
        finally:
            for e in s1_entries:
                try:
                    e[-1].close()
                except Exception:
                    pass
            for e in s2_entries:
                try:
                    e[-1].close()
                except Exception:
                    pass

    return {
        "mc_samples": mc_samples,
        "branch_samples": branch_samples,
        "bucket_counts": bucket_counts,
        "episodes_grad_rate": grad_eps / max(1, n_episodes),
        "near_miss_eps": near_miss_eps,
        "budget_00_eps": budget_00_eps,
        "f20_exact_solved": f20_exact_solved,
        "f20_exact_overrides": f20_exact_overrides,
        "crn_evaluated": crn_evaluated,
        "stage2_confirmed": stage2_confirmed,
        "crn_overrides": crn_overrides,
        "total_overrides": f20_exact_overrides + crn_overrides,
        "dc1_vetoes": dc1_vetoes,
    }


# ============================================================================
# Stable v4 ExIt Training Updates & Optimizer with Dual-Stage Head LR Scaling
# ============================================================================

def _collate_menus_torch(feats: Sequence[Mapping[str, np.ndarray]], device: torch.device) -> dict[str, torch.Tensor]:
    b = len(feats)
    max_p = max(int(f["pure_rows"].shape[0]) for f in feats)
    max_a = max(int(f["cond_actions"].shape[0]) for f in feats)
    pure_dim = int(feats[0]["pure_rows"].shape[1])
    cs_dim = int(feats[0]["cond_state"].shape[0])
    ca_dim = int(feats[0]["cond_actions"].shape[1])

    pure_rows = np.zeros((b, max_p, pure_dim), dtype=np.float32)
    pure_mask = np.zeros((b, max_p), dtype=np.bool_)
    j2p = np.full((b, max_a), -1, dtype=np.int64)
    c_state = np.zeros((b, cs_dim), dtype=np.float32)
    c_act = np.zeros((b, max_a, ca_dim), dtype=np.float32)
    a_mask = np.zeros((b, max_a), dtype=np.bool_)

    for i, f in enumerate(feats):
        np_len = f["pure_rows"].shape[0]
        na_len = f["cond_actions"].shape[0]
        pure_rows[i, :np_len] = f["pure_rows"]
        pure_mask[i, :np_len] = True
        j2p[i, :na_len] = f["joint_to_pure"]
        c_state[i] = f["cond_state"]
        c_act[i, :na_len] = f["cond_actions"]
        a_mask[i, :na_len] = True

    return {
        "pure_rows": torch.from_numpy(pure_rows).to(device, non_blocking=True),
        "pure_mask": torch.from_numpy(pure_mask).to(device, non_blocking=True),
        "joint_to_pure": torch.from_numpy(j2p).to(device, non_blocking=True),
        "cond_state": torch.from_numpy(c_state).to(device, non_blocking=True),
        "cond_actions": torch.from_numpy(c_act).to(device, non_blocking=True),
        "action_mask": torch.from_numpy(a_mask).to(device, non_blocking=True),
    }


def _is_no_decay_param(name: str, param: nn.Parameter) -> bool:
    lname = name.lower()
    return (
        param.ndim <= 1
        or lname.endswith(".bias")
        or "norm" in lname
        or "prior_scale" in lname
        or lname.startswith("tail_action.")
    )


def _is_dual_stage_param(name: str) -> bool:
    return any(name.startswith(pref) for pref in DUAL_STAGE_PARAM_PREFIXES)


def make_v4_optimizer(
    model: ConditionedJointGradNet,
    *,
    lr: float,
    dual_head_lr_mult: float = 2.5,
    unfreeze_pure: bool = False,
    pure_lr: float = 4.0e-6,
) -> torch.optim.Optimizer:
    """Create AdamW with frozen pure_core/tail_action and 2.5x LR on zero-init dual-stage head."""
    model.set_pure_trainable(bool(unfreeze_pure), include_tail=False)
    pure_ids = {id(p) for p in model.pure_core.parameters()}

    trunk_decay: list[nn.Parameter] = []
    trunk_no_decay: list[nn.Parameter] = []
    dual_decay: list[nn.Parameter] = []
    dual_no_decay: list[nn.Parameter] = []
    pure_params: list[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in pure_ids:
            pure_params.append(p)
        elif _is_dual_stage_param(name):
            if _is_no_decay_param(name, p):
                dual_no_decay.append(p)
            else:
                dual_decay.append(p)
        else:
            if _is_no_decay_param(name, p):
                trunk_no_decay.append(p)
            else:
                trunk_decay.append(p)

    eff_trunk_lr = float(lr) * (0.4 if unfreeze_pure else 1.0)
    eff_dual_lr = float(lr) * float(dual_head_lr_mult)
    groups: list[dict[str, Any]] = []
    if trunk_decay:
        groups.append({"params": trunk_decay, "lr": eff_trunk_lr, "weight_decay": 1e-4, "name": "trunk_decay"})
    if trunk_no_decay:
        groups.append({"params": trunk_no_decay, "lr": eff_trunk_lr, "weight_decay": 0.0, "name": "trunk_no_decay"})
    if dual_decay:
        groups.append({"params": dual_decay, "lr": eff_dual_lr, "weight_decay": 1e-4, "name": "dual_decay"})
    if dual_no_decay:
        groups.append({"params": dual_no_decay, "lr": eff_dual_lr, "weight_decay": 0.0, "name": "dual_no_decay"})
    if pure_params:
        groups.append({"params": pure_params, "lr": float(pure_lr), "weight_decay": 0.0, "name": "pure_core"})
    return torch.optim.AdamW(groups)


def train_v4_exit_updates(
    model: ConditionedJointGradNet,
    ref_model: ConditionedJointGradNet,
    optimizer: torch.optim.Optimizer,
    mc_pool: Sequence[tuple],
    branch_pool: Sequence[Mapping[str, Any]],
    device: torch.device,
    *,
    steps: int,
    batch_size: int,
    rng: Random,
    exit_margin_weight: float = 0.5,
    keep_anchor_weight: float = 3.0,
    other_anchor_weight: float = 0.5,
    max_ovr_z_weight: float = 2.5,
    max_ovr_epochs: float = 6.0,
    pure_ref: Mapping[str, torch.Tensor] | None = None,
    pure_anchor_reg: float = 10.0,
    eff_pure_lr: float = 0.0,
) -> dict[str, float]:
    """Stable Pure Z-Gated ExIt updates: bounded margin + keep-anchor + detached state/prob heads."""
    model.train()
    ref_model.eval()
    pure_id_set = {id(p) for p in model.pure_core.parameters()}
    pure_params = [p for p in model.pure_core.parameters() if p.requires_grad]
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in pure_id_set]
    pure_unfrozen = bool(pure_params)
    if not pure_unfrozen:
        model.pure_core.eval()
    if not any(p.requires_grad for p in model.tail_action.parameters()):
        model.tail_action.eval()

    # Enforce hard invariant: max effective override weight <= 3.0 * keep_anchor_weight
    eff_max_zw = min(float(max_ovr_z_weight), (3.0 * float(keep_anchor_weight)) / max(1e-6, float(exit_margin_weight)))

    logs = {
        "steps_run": 0.0,
        "loss_total": 0.0,
        "loss_policy_total": 0.0,
        "loss_exit_margin": 0.0,
        "loss_anchor_keep": 0.0,
        "loss_anchor_other": 0.0,
        "loss_branch_val": 0.0,
        "loss_prob": 0.0,
        "loss_p_grad_pair": 0.0,
        "loss_mc": 0.0,
    }
    if not mc_pool and not branch_pool:
        return logs

    ovr_pool = [x for x in branch_pool if bool(x["is_override"])]
    keep_pool = [x for x in branch_pool if not bool(x["is_override"])]

    nb_est = max(1, min(batch_size // 2 if mc_pool else batch_size, max(1, len(branch_pool))))
    if branch_pool:
        if ovr_pool:
            # Cap at ~6 epochs over ovr_pool to prevent overfitting small high-SNR override sets
            branch_steps = min(int(steps), max(16, int(float(max_ovr_epochs) * len(ovr_pool) / max(1, nb_est // 2))))
        else:
            branch_steps = min(int(steps), 8)
        effective_steps = max(1, min(int(steps), branch_steps))
    else:
        effective_steps = max(1, int(steps))
        branch_steps = 0

    for step_i in range(effective_steps):
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)
        did_branch = bool(branch_pool and step_i < branch_steps)

        if did_branch:
            nb = max(1, min(batch_size // 2 if mc_pool else batch_size, len(branch_pool)))
            if ovr_pool and keep_pool and nb >= 2:
                n_ovr = nb // 2
                n_keep = nb - n_ovr
                chosen_b = (
                    [ovr_pool[rng.randrange(len(ovr_pool))] for _ in range(n_ovr)]
                    + [keep_pool[rng.randrange(len(keep_pool))] for _ in range(n_keep)]
                )
            else:
                chosen_b = [branch_pool[rng.randrange(len(branch_pool))] for _ in range(nb)]

            batch_b = _collate_menus_torch([x["feat"] for x in chosen_b], device)
            out_b = model(
                batch_b["pure_rows"],
                batch_b["pure_mask"],
                batch_b["joint_to_pure"],
                batch_b["cond_state"],
                batch_b["cond_actions"],
                batch_b["action_mask"],
                detach_pure_all=(not pure_unfrozen),
                detach_root_for_state_heads=True,
            )
            with torch.no_grad():
                ref_out = ref_model(
                    batch_b["pure_rows"],
                    batch_b["pure_mask"],
                    batch_b["joint_to_pure"],
                    batch_b["cond_state"],
                    batch_b["cond_actions"],
                    batch_b["action_mask"],
                    detach_pure_all=True,
                    detach_root_for_state_heads=True,
                )
                ref_adv_t = ref_out["adv_delta"].detach()

            bsz = len(chosen_b)
            max_a = int(batch_b["action_mask"].shape[1])
            r_tgt = np.zeros((bsz, max_a), dtype=np.float32)
            p_tgt = np.zeros((bsz, max_a, 3), dtype=np.float32)
            ev_mask = np.zeros((bsz, max_a), dtype=np.bool_)
            expert_idx_arr = np.zeros(bsz, dtype=np.int64)
            expert_z_arr = np.zeros(bsz, dtype=np.float32)
            is_ovr_arr = np.zeros(bsz, dtype=np.bool_)
            greedy_idx_arr = np.zeros(bsz, dtype=np.int64)

            for i, item in enumerate(chosen_b):
                rm = item["r_mean"]
                pm = item["p_mean"]
                em = item["eval_mask"]
                na = len(rm)
                r_tgt[i, :na] = rm
                p_tgt[i, :na] = pm
                ev_mask[i, :na] = em
                expert_idx_arr[i] = min(max(0, int(item["expert_idx"])), max(0, na - 1))
                expert_z_arr[i] = float(item["expert_z"])
                is_ovr_arr[i] = bool(item["is_override"])
                greedy_idx_arr[i] = min(max(0, int(item["greedy_idx"])), max(0, na - 1))

            r_tgt_t = torch.from_numpy(r_tgt).to(device)
            p_tgt_t = torch.from_numpy(p_tgt).to(device)
            ev_mask_t = torch.from_numpy(ev_mask).to(device) & batch_b["action_mask"]
            expert_idx_t = torch.from_numpy(expert_idx_arr).to(device)
            expert_z_t = torch.from_numpy(expert_z_arr).to(device)
            is_ovr_t = torch.from_numpy(is_ovr_arr).to(device)
            greedy_idx_t = torch.from_numpy(greedy_idx_arr).to(device)

            mask = batch_b["action_mask"]
            mask_f = mask.float()
            ev_f = ev_mask_t.float()
            ev_cnt_per = ev_f.sum(dim=-1)
            ev_sum = ev_f.sum().clamp_min(1.0)

            # Detached auxiliary heads supervised strictly on evaluated actions
            has_ev_row = ev_cnt_per > 0.5
            if has_ev_row.any():
                r_mean_menu = (r_tgt_t[has_ev_row] * ev_f[has_ev_row]).sum(dim=-1) / ev_cnt_per[has_ev_row]
                loss_b_val = F.smooth_l1_loss(out_b["v_state"][has_ev_row] / 20.0, r_mean_menu / 20.0, beta=0.25)
                act_bce = F.binary_cross_entropy_with_logits(
                    out_b["action_prob_logits"], p_tgt_t, reduction="none"
                ).mean(dim=-1)
                loss_p_act = (act_bce * ev_f).sum() / ev_sum

                pair_mask = (ev_mask_t.unsqueeze(2) & ev_mask_t.unsqueeze(1)).float()
                eye = torch.eye(max_a, device=device, dtype=torch.bool).unsqueeze(0)
                pair_mask = pair_mask * (~eye).float()
                if pair_mask.sum() > 0.5:
                    p_grad_pred = torch.sigmoid(out_b["action_prob_logits"][:, :, 0])
                    p_grad_tgt = p_tgt_t[:, :, 0]
                    pg_diff = p_grad_pred.unsqueeze(2) - p_grad_pred.unsqueeze(1)
                    tg_diff = p_grad_tgt.unsqueeze(2) - p_grad_tgt.unsqueeze(1)
                    pg_pair_err = F.smooth_l1_loss(pg_diff, tg_diff, reduction="none", beta=0.10)
                    loss_p_grad_pair = (pg_pair_err * pair_mask).sum() / pair_mask.sum().clamp_min(1.0)
                else:
                    loss_p_grad_pair = torch.zeros((), device=device)
            else:
                loss_b_val = torch.zeros((), device=device)
                loss_p_act = torch.zeros((), device=device)
                loss_p_grad_pair = torch.zeros((), device=device)

            # Policy ExIt Loss: hard keep-anchor + bounded margin on verified overrides
            q_pred = out_b["q_pair"]
            adv_delta = out_b["adv_delta"]

            keep_mask_a = (~is_ovr_t).unsqueeze(1) & mask
            if keep_mask_a.any():
                keep_f = keep_mask_a.float()
                loss_anchor_keep = ((adv_delta - ref_adv_t).pow(2) * keep_f).sum() / keep_f.sum().clamp_min(1.0)
            else:
                loss_anchor_keep = torch.zeros((), device=device)

            ovr_valid = is_ovr_t & (mask_f.sum(dim=-1) > 1.5) & (expert_idx_t != greedy_idx_t)
            if ovr_valid.any():
                q_exp = q_pred[ovr_valid].gather(1, expert_idx_t[ovr_valid].unsqueeze(1)).squeeze(1)
                q_grd = q_pred[ovr_valid].gather(1, greedy_idx_t[ovr_valid].unsqueeze(1)).squeeze(1)
                z_ovr = expert_z_t[ovr_valid]
                target_margin = torch.clamp(1.8 + 1.2 * (z_ovr - 1.5), 1.8, 5.0)
                z_w = torch.clamp(z_ovr / 1.5, 1.0, eff_max_zw)
                margin_per = F.softplus(target_margin - (q_exp - q_grd)) * z_w
                loss_exit_margin = margin_per.sum() / float(max(1, bsz))

                a_arange = torch.arange(max_a, device=device).unsqueeze(0)
                is_pair_act = (a_arange == expert_idx_t.unsqueeze(1)) | (a_arange == greedy_idx_t.unsqueeze(1))
                other_mask_a = ovr_valid.unsqueeze(1) & mask & (~is_pair_act)
                if other_mask_a.any():
                    other_f = other_mask_a.float()
                    loss_anchor_other = ((adv_delta - ref_adv_t).pow(2) * other_f).sum() / other_f.sum().clamp_min(1.0)
                else:
                    loss_anchor_other = torch.zeros((), device=device)
            else:
                loss_exit_margin = torch.zeros((), device=device)
                loss_anchor_other = torch.zeros((), device=device)

            loss_policy = (
                float(keep_anchor_weight) * loss_anchor_keep
                + float(exit_margin_weight) * loss_exit_margin
                + float(other_anchor_weight) * loss_anchor_other
            )
            total_loss = (
                total_loss
                + loss_policy
                + 1.0 * loss_b_val
                + 0.8 * loss_p_act
                + 1.5 * loss_p_grad_pair
            )
            logs["loss_policy_total"] += float(loss_policy.item())
            logs["loss_exit_margin"] += float(loss_exit_margin.item())
            logs["loss_anchor_keep"] += float(loss_anchor_keep.item())
            logs["loss_anchor_other"] += float(loss_anchor_other.item())
            logs["loss_branch_val"] += float(loss_b_val.item())
            logs["loss_prob"] += float(loss_p_act.item())
            logs["loss_p_grad_pair"] += float(loss_p_grad_pair.item())

        # On-policy MC state value & probability heads (strictly detached from root_blocks!)
        if mc_pool:
            nm = max(1, min(batch_size, len(mc_pool)))
            chosen_m = [mc_pool[rng.randrange(len(mc_pool))] for _ in range(nm)]
            batch_m = _collate_menus_torch([x[0] for x in chosen_m], device)
            out_m = model(
                batch_m["pure_rows"],
                batch_m["pure_mask"],
                batch_m["joint_to_pure"],
                batch_m["cond_state"],
                batch_m["cond_actions"],
                batch_m["action_mask"],
                detach_pure_all=True,
                detach_root_for_state_heads=True,
            )
            r_mc = torch.tensor([x[2] for x in chosen_m], dtype=torch.float32, device=device)
            y_mc = torch.from_numpy(np.stack([x[3] for x in chosen_m], axis=0)).to(device)
            loss_mc_v = F.smooth_l1_loss(out_m["v_state"] / 20.0, r_mc / 20.0, beta=0.35)
            loss_mc_p = F.binary_cross_entropy_with_logits(out_m["state_prob_logits"], y_mc)
            total_loss = total_loss + 0.50 * loss_mc_v + 0.80 * loss_mc_p
            logs["loss_mc"] += float((loss_mc_v + loss_mc_p).item())

        total_loss.backward()
        if head_params:
            torch.nn.utils.clip_grad_norm_(head_params, 1.0)
        if pure_params:
            torch.nn.utils.clip_grad_norm_(pure_params, 1.0)
        optimizer.step()

        if did_branch and pure_unfrozen and pure_ref is not None and pure_anchor_reg > 0.0 and eff_pure_lr > 0.0:
            l2sp_coeff = min(0.5, float(eff_pure_lr) * float(pure_anchor_reg))
            with torch.no_grad():
                for name, p in model.pure_core.named_parameters():
                    if not p.requires_grad:
                        continue
                    ref_p = pure_ref.get(name)
                    if ref_p is None:
                        continue
                    if ref_p.device != p.device or ref_p.dtype != p.dtype:
                        ref_p = ref_p.to(device=p.device, dtype=p.dtype)
                    p.sub_(l2sp_coeff * (p - ref_p))

        logs["loss_total"] += float(total_loss.item())

    b_den = max(1, branch_steps)
    for k in (
        "loss_policy_total",
        "loss_exit_margin",
        "loss_anchor_keep",
        "loss_anchor_other",
        "loss_branch_val",
        "loss_prob",
        "loss_p_grad_pair",
    ):
        logs[k] /= b_den
    logs["loss_total"] /= max(1, effective_steps)
    logs["loss_mc"] /= max(1, effective_steps)
    logs["steps_run"] = float(effective_steps)
    return logs


# ============================================================================
# Anti-Winner's-Curse Dual-Slice N=512 Validation + HARD 0/0 Guard
# ============================================================================

def _summarize_evs_slice(
    evs: Sequence[Any],
    mid_probs: Sequence[np.ndarray | None],
) -> dict[str, Any]:
    n = max(1, len(evs))
    brier_g = [
        (float(p[0]) - float(ev.mod_graduated)) ** 2
        for p, ev in zip(mid_probs, evs)
        if p is not None
    ]

    def _agg(sub_evs: Sequence[Any]) -> dict[str, Any]:
        sn = max(1, len(sub_evs))
        return {
            "games": len(sub_evs),
            "graduated_rate": sum(bool(e.mod_graduated) for e in sub_evs) / sn,
            "all_must6_rate": sum(bool(e.mod_all_must6) for e in sub_evs) / sn,
            "must6_all_unlocked_rate": sum(int(e.mod_must6_unlocked) == int(e.raw_must6_total) for e in sub_evs) / sn,
            "all_concerto_lv1_rate": sum(bool(e.mod_all_concerto_lv1) for e in sub_evs) / sn,
            "avg_concerto_level_sum": sum(float(e.mod_concerto_level_sum) for e in sub_evs) / sn,
            "avg_pot_effective": sum(float(e.mod_potential_effective) for e in sub_evs) / sn,
            "avg_tiered_reward": sum(float(e.tiered_reward) for e in sub_evs) / sn,
        }

    out = _agg(evs)
    out["mid_grad_brier"] = float(np.mean(brier_g)) if brier_g else 0.0

    # Per-must6 single buckets (10/11/12/13) + combined 10~12 & <=12 buckets
    by_m6: dict[int, list[Any]] = defaultdict(list)
    for ev in evs:
        by_m6[int(ev.raw_must6_total)].append(ev)
    buckets: dict[str, dict[str, Any]] = {}
    for k in sorted(by_m6):
        buckets[str(k)] = _agg(by_m6[k])
    comb_10_12 = [e for e in evs if 10 <= int(e.raw_must6_total) <= 12]
    if comb_10_12:
        buckets["10~12"] = _agg(comb_10_12)
    comb_le12 = [e for e in evs if int(e.raw_must6_total) <= 12]
    if comb_le12:
        buckets["<=12"] = _agg(comb_le12)
    out["must6_buckets"] = buckets
    return out


def compute_slice_score(slice_res: Mapping[str, Any], *, stage: str) -> float:
    """Compute scalar slice score prioritizing `grad + 0.002 * R` on `must6<=12` (universal) or overall (light_dust)."""
    if stage == "universal_v4":
        buckets = slice_res.get("must6_buckets", {})
        target = buckets.get("<=12") or buckets.get("10~12") or slice_res
    else:
        target = slice_res
    return float(target["graduated_rate"]) + 0.002 * float(target["avg_tiered_reward"])


def evaluate_v4_promotion(
    val_res: Mapping[str, Any],
    best_score: float,
    *,
    stage: str,
    promote_mode: str = "min",
    round0_00_R: float | None = None,
    round0_00_grad: float | None = None,
    guard_00_max_r_drop: float = 1.0,
    guard_00_max_grad_drop: float = 0.015,
    enforce_00_guard: bool | None = None,
) -> dict[str, Any]:
    """Conservative dual-slice promotion decision + HARD 0/0 non-regression guard."""
    score_a = compute_slice_score(val_res["slice_a"], stage=stage)
    score_b = compute_slice_score(val_res["slice_b"], stage=stage)
    min_sc = min(score_a, score_b)
    mean_sc = 0.5 * (score_a + score_b)
    if promote_mode == "blend":
        promo_score = 0.5 * min_sc + 0.5 * mean_sc
    else:
        promo_score = min_sc

    want_00_guard = (stage == "universal_v4") if enforce_00_guard is None else bool(enforce_00_guard)
    guard_00_passed = True
    guard_00_reason = "ok"
    delta_00_R = None
    delta_00_grad = None

    slice_00 = val_res.get("slice_00")
    if want_00_guard and slice_00 is not None and round0_00_R is not None and round0_00_grad is not None:
        cur_00_R = float(slice_00["avg_tiered_reward"])
        cur_00_grad = float(slice_00["graduated_rate"])
        delta_00_R = cur_00_R - float(round0_00_R)
        delta_00_grad = cur_00_grad - float(round0_00_grad)
        reasons: list[str] = []
        if delta_00_R < -float(guard_00_max_r_drop) - 1e-9:
            reasons.append(f"0/0_R_drop:{delta_00_R:+.3f}<-{guard_00_max_r_drop:.2f}")
        if delta_00_grad < -float(guard_00_max_grad_drop) - 1e-9:
            reasons.append(f"0/0_grad_drop:{delta_00_grad*100:+.2f}pp<-{guard_00_max_grad_drop*100:.2f}pp")
        if reasons:
            guard_00_passed = False
            guard_00_reason = ";".join(reasons)

    beats_best = promo_score > float(best_score) + 1e-12
    promoted = bool(beats_best and guard_00_passed)
    return {
        "score_a": float(score_a),
        "score_b": float(score_b),
        "min_score": float(min_sc),
        "mean_score": float(mean_sc),
        "promotion_score": float(promo_score),
        "promote_mode": str(promote_mode),
        "beats_best": bool(beats_best),
        "guard_00_passed": bool(guard_00_passed),
        "guard_00_reason": guard_00_reason,
        "delta_00_R": delta_00_R,
        "delta_00_grad": delta_00_grad,
        "promoted": promoted,
    }


@torch.inference_mode()
def evaluate_v4_dual_slice(
    model: ConditionedJointGradNet,
    device: torch.device,
    *,
    stage: str,
    val_seed_1: int = DEV1_SEED,
    val_seed_2: int = DEV2_SEED,
    val_games_per_slice: int = 256,
    val_00_games: int = 192,
    val_00_seed: int | None = None,
    eval_batch: int = 256,
    compute_dtype: str = "auto",
    use_fast_cpp: bool = True,
    promote_mode: str = "min",
    rules: Any = None,
    pure_legal_fn: Any = None,
) -> dict[str, Any]:
    """Run fast GPU Lockstep Dual-Slice N=512 validation (+ 0/0 guard slice for universal_v4)."""
    eff_00_seed = (int(val_seed_1) + 500000) if val_00_seed is None else int(val_00_seed)
    validate_dual_slice_seeds(val_seed_1, val_seed_2, val_games_per_slice, val_00_seed=eff_00_seed)

    ep_factory = _resolve_episode_factory(bool(use_fast_cpp))
    ensure_trainer_on_path()
    if pure_legal_fn is None:
        from integrated_r3.stella.environment import legal_actions as pure_legal_fn
    if rules is None:
        from stella.joint_current.world import JointWorld

        rules = JointWorld().config.rules

    model.eval()
    live_policy = _make_live_torch_policy(model, device, compute_dtype=compute_dtype)
    suite_key = "meta32_all_elements" if stage == "universal_v4" else "light_dust_guide"

    def _run_one_slice(seed_base: int, n_games: int, mode: tuple[int, int]) -> tuple[dict[str, Any], list[Any], list[np.ndarray | None]]:
        tasks = build_eval_suites(int(n_games), int(seed_base), rules)[suite_key]
        budget = ModifierBudget(int(mode[0]), int(mode[1]))
        all_evs: list[Any] = []
        all_mids: list[np.ndarray | None] = []
        chunk = max(1, int(eval_batch))
        for st in range(0, len(tasks), chunk):
            sub_tasks = tasks[st : st + chunk]
            eps = [
                ep_factory(
                    pools,
                    seed=int(seed_base) + st + i,
                    setup=setup,
                    name=tid,
                    group="val_v4",
                    strict_live_events=True,
                )
                for i, (tid, pools, setup, _obj) in enumerate(sub_tasks)
            ]
            _, mids = _run_lockstep_episodes(
                live_policy,
                eps,
                [budget] * len(eps),
                rules,
                pure_legal_fn,
                epsilon=0.0,
                temperature=0.0,
                rng=None,
                record_steps=False,
                record_mid_probs=True,
            )
            for ep, (_tid, _pools, _setup, true_obj) in zip(eps, sub_tasks):
                all_evs.append(
                    evaluate_terminal_state(
                        ep.state.core.H,
                        ep.state.core.pools,
                        ep.state.notes,
                        ep.state.setup.main_disc_ids,
                        rules,
                        budget,
                        true_obj,
                    )
                )
            all_mids.extend(mids)
        return _summarize_evs_slice(all_evs, all_mids), all_evs, all_mids

    t0 = time.perf_counter()
    slice_a, evs_a, mids_a = _run_one_slice(val_seed_1, val_games_per_slice, (5, 15))
    slice_b, evs_b, mids_b = _run_one_slice(val_seed_2, val_games_per_slice, (5, 15))
    combined = _summarize_evs_slice(evs_a + evs_b, mids_a + mids_b)

    slice_00 = None
    if int(val_00_games) > 0:
        slice_00, _, _ = _run_one_slice(eff_00_seed, val_00_games, (0, 0))

    score_a = compute_slice_score(slice_a, stage=stage)
    score_b = compute_slice_score(slice_b, stage=stage)
    min_sc = min(score_a, score_b)
    mean_sc = 0.5 * (score_a + score_b)
    promo_sc = (0.5 * min_sc + 0.5 * mean_sc) if promote_mode == "blend" else min_sc

    return {
        "stage": stage,
        "suite": suite_key,
        "val_seed_1": int(val_seed_1),
        "val_seed_2": int(val_seed_2),
        "val_00_seed": int(eff_00_seed),
        "val_games_per_slice": int(val_games_per_slice),
        "total_515_games": int(len(evs_a) + len(evs_b)),
        "slice_a": slice_a,
        "slice_b": slice_b,
        "combined_512": combined,
        "slice_00": slice_00,
        "score_a": float(score_a),
        "score_b": float(score_b),
        "min_score": float(min_sc),
        "mean_score": float(mean_sc),
        "promotion_score": float(promo_sc),
        "promote_mode": str(promote_mode),
        "val_seconds": round(time.perf_counter() - t0, 2),
    }


# ============================================================================
# Lossless Terminal Calibration (`max|ΔQ| == 0.0`) & Auto `.npz` Export
# ============================================================================

@torch.inference_mode()
def _probe_q_outputs(
    model: ConditionedJointGradNet,
    probe_feats: Sequence[Mapping[str, np.ndarray]],
    device: torch.device,
) -> np.ndarray:
    model.eval()
    batch = _collate_menus_torch(probe_feats, device)
    out = model(
        batch["pure_rows"],
        batch["pure_mask"],
        batch["joint_to_pure"],
        batch["cond_state"],
        batch["cond_actions"],
        batch["action_mask"],
    )
    q = out["q"].masked_fill(~batch["action_mask"], 0.0).float().cpu().numpy()
    return q.copy()


def calibrate_state_prob_head_lossless(
    model: ConditionedJointGradNet,
    mc_pool: Sequence[tuple],
    device: torch.device,
    *,
    max_samples: int = 32768,
    steps: int = 400,
    batch_size: int = 256,
    lr: float = 1e-3,
    min_lr: float = 1e-4,
    rng: Random,
) -> dict[str, Any]:
    """Freeze ALL non-state_prob_head params, calibrate state_prob_head, and assert `max|ΔQ| == 0.0`."""
    if not mc_pool:
        return {"cal_samples": 0, "cal_bce_loss": 0.0, "max_delta_q": 0.0}

    probe_n = min(32, len(mc_pool))
    probe_feats = [mc_pool[i][0] for i in range(probe_n)]
    q_before = _probe_q_outputs(model, probe_feats, device)

    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.state_prob_head.parameters():
        p.requires_grad_(True)
    model.eval()

    n_pool = len(mc_pool)
    n_take = min(n_pool, max(1, int(max_samples)))
    if n_pool <= n_take:
        chosen = list(mc_pool)
    else:
        chosen = [mc_pool[idx] for idx in rng.sample(range(n_pool), n_take)]

    captured_r: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        captured_r.append(out.detach().float())

    handle = model.root_norm.register_forward_hook(_hook)
    r_chunks: list[torch.Tensor] = []
    y_chunks: list[np.ndarray] = []
    extract_bs = max(32, min(int(batch_size), 256))
    try:
        with torch.inference_mode():
            for st in range(0, len(chosen), extract_bs):
                sub = chosen[st : st + extract_bs]
                captured_r.clear()
                bm = _collate_menus_torch([x[0] for x in sub], device)
                _ = model(
                    bm["pure_rows"],
                    bm["pure_mask"],
                    bm["joint_to_pure"],
                    bm["cond_state"],
                    bm["cond_actions"],
                    bm["action_mask"],
                )
                r_chunks.append(captured_r[0])
                y_chunks.append(np.stack([x[3] for x in sub], axis=0))
    finally:
        handle.remove()

    r_all = torch.cat(r_chunks, dim=0)
    y_all = torch.from_numpy(np.concatenate(y_chunks, axis=0)).to(device=device, dtype=torch.float32)
    n_cal = int(r_all.shape[0])

    model.state_prob_head.train()
    opt = torch.optim.AdamW(model.state_prob_head.parameters(), lr=float(lr), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=float(min_lr))
    bce_sum = 0.0
    cal_bs = min(int(batch_size), n_cal)
    for _ in range(int(steps)):
        idx = torch.randint(0, n_cal, (cal_bs,), device=device)
        opt.zero_grad(set_to_none=True)
        logits = model.state_prob_head(r_all[idx])
        loss = F.binary_cross_entropy_with_logits(logits, y_all[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.state_prob_head.parameters(), 1.0)
        opt.step()
        scheduler.step()
        bce_sum += float(loss.item())

    model.eval()
    q_after = _probe_q_outputs(model, probe_feats, device)
    max_delta_q = float(np.max(np.abs(q_after - q_before)))
    if max_delta_q != 0.0:
        raise RuntimeError(f"Lossless calibration invariant violated: max|ΔQ|={max_delta_q:.3e} != 0.0")

    return {
        "cal_samples": n_cal,
        "cal_bce_loss": bce_sum / max(1, int(steps)),
        "max_delta_q": max_delta_q,
    }


def save_v4_ckpt(path: Path, model: ConditionedJointGradNet, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "architecture": model.architecture,
            "model_kwargs": {
                "width": int(model.width),
                "state_blocks": int(model.state_blocks_count),
                "action_blocks": int(model.action_blocks_count),
                "dual_stage_head": bool(getattr(model, "dual_stage_head", False)),
            },
            "cond_state_dim": int(COND_STATE_DIM),
            "cond_action_dim": int(COND_ACTION_DIM),
            "state_dict": model.state_dict(),
            "meta": meta,
        },
        tmp,
    )
    os.replace(tmp, path)


def _format_val_summary(val_res: Mapping[str, Any], promo: Mapping[str, Any] | None = None) -> str:
    sa = val_res["slice_a"]
    sb = val_res["slice_b"]
    cb = val_res["combined_512"]
    parts = [
        f"N={val_res['total_515_games']}({val_res['val_seconds']:.1f}s) "
        f"A:{sa['graduated_rate']*100:.1f}%/R={sa['avg_tiered_reward']:.2f}(sc={val_res['score_a']:.4f}) "
        f"B:{sb['graduated_rate']*100:.1f}%/R={sb['avg_tiered_reward']:.2f}(sc={val_res['score_b']:.4f}) "
        f"comb:grad={cb['graduated_rate']*100:.1f}% m6={cb['all_must6_rate']*100:.1f}% "
        f"unlk={cb['must6_all_unlocked_rate']*100:.1f}% c1={cb['all_concerto_lv1_rate']*100:.1f}% "
        f"R={cb['avg_tiered_reward']:.2f} brier={cb['mid_grad_brier']:.3f}"
    ]
    mb = cb.get("must6_buckets", {})
    if "10~12" in mb:
        b1012 = mb["10~12"]
        m_parts = [f"10~12:{b1012['graduated_rate']*100:.1f}%"]
        for k in ("10", "11", "12", "13"):
            if k in mb:
                m_parts.append(f"{k}:{mb[k]['graduated_rate']*100:.1f}%")
        parts.append("m6[" + "/".join(m_parts) + "]")
    s00 = val_res.get("slice_00")
    if s00 is not None:
        parts.append(
            f"0/0(N={s00['games']}):grad={s00['graduated_rate']*100:.1f}% "
            f"c1={s00['all_concerto_lv1_rate']*100:.1f}% R={s00['avg_tiered_reward']:.2f}"
        )
    if promo is not None:
        g00 = "OK" if promo["guard_00_passed"] else f"BLOCKED({promo['guard_00_reason']})"
        parts.append(f"promo={promo['promotion_score']:.4f} 0/0={g00}")
    return " | ".join(parts)


# ============================================================================
# CLI & Main Training Loop
# ============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stella Tower Lab v4 High-SNR ExIt Trainer (CUDA Lockstep + Dual-Slice N=512)")
    p.add_argument("--stage", choices=V4_STAGES, default="universal_v4")
    p.add_argument("--init-ckpt", "--init-checkpoint", dest="init_ckpt", type=Path, default=None, help="Warm-start .pt or .npz checkpoint")
    p.add_argument("--run-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "runs" / "v4_run")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--compute-dtype", choices=("auto", "float16", "float32"), default="auto")
    p.add_argument("--dual-stage-head", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--state-blocks", type=int, default=3)
    p.add_argument("--action-blocks", type=int, default=2)

    # Round / sampling / teacher budget
    p.add_argument("--rounds", type=int, default=16)
    p.add_argument("--episodes", type=int, default=512, help="Self-play episodes per round")
    p.add_argument("--branches", type=int, default=384, help="Zero-EVENT branches mined per round")
    p.add_argument("--m1", type=int, default=32, help="CRN Stage-1 particles per candidate")
    p.add_argument("--m2", type=int, default=96, help="CRN Stage-2 extra particles (total M = M1+M2)")
    p.add_argument("--branch-top-k", type=int, default=4, help="Max top-K distinct candidates per branch (Lv0-must6 always force-included)")
    p.add_argument("--sim-batch", type=int, default=128, help="Concurrent self-play lockstep batch size")
    p.add_argument("--branch-chunk", type=int, default=32, help="Concurrent CRN branches per lockstep mega-batch")
    p.add_argument("--max-gpu-batch", type=int, default=2048, help="Max menus per BatchedTorchPolicy forward")
    p.add_argument("--f20-max-states", type=int, default=20000, help="State budget for Tier-1 F20 exact DP")

    # Optimization & ExIt stability
    p.add_argument("--updates-per-round", type=int, default=64)
    p.add_argument("--train-batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--min-lr", type=float, default=6.0e-6)
    p.add_argument("--dual-head-lr-mult", type=float, default=2.5)
    p.add_argument("--exit-margin-weight", type=float, default=0.5)
    p.add_argument("--keep-anchor-weight", type=float, default=3.0)
    p.add_argument("--max-ovr-epochs", type=float, default=6.0)
    p.add_argument("--unfreeze-round", type=int, default=999, help="Keep pure_core & tail_action frozen (999 = always frozen)")
    p.add_argument("--pure-lr", type=float, default=4.0e-6)
    p.add_argument("--pure-anchor-reg", type=float, default=10.0)
    p.add_argument("--train-concerto-extra-w", type=float, default=0.02, help="Concerto extra weight for 5/15 (and light_dust_v4)")
    p.add_argument("--train-concerto-extra-w-00", type=float, default=0.15, help="Concerto extra weight for 0/0 retention in universal_v4")
    p.add_argument("--use-rsi-shaping", action=argparse.BooleanOptionalAction, default=True)

    # Dual-Slice N=512 validation & anti-winner's-curse promotion
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--val-seed-1", type=int, default=DEV1_SEED)
    p.add_argument("--val-seed-2", type=int, default=DEV2_SEED)
    p.add_argument("--val-games-per-slice", type=int, default=256)
    p.add_argument("--val-00-games", type=int, default=192)
    p.add_argument("--eval-batch", type=int, default=256)
    p.add_argument("--promote-mode", choices=("min", "blend"), default="min")
    p.add_argument("--guard-00-max-r-drop", type=float, default=1.0)
    p.add_argument("--guard-00-max-grad-drop", type=float, default=0.015)
    p.add_argument("--rollback-tol", type=float, default=0.025)

    # Terminal lossless calibration & auto .npz export
    p.add_argument("--cal-collect-episodes", type=int, default=512, help="Fresh best.pt on-policy episodes for terminal calibration (0=use mc_buffer only)")
    p.add_argument("--cal-max-samples", type=int, default=32768)
    p.add_argument("--cal-steps", type=int, default=400)
    p.add_argument("--model-id", type=str, default="", help="Export model_id for best.npz (defaults to stage)")

    # Control flags
    p.add_argument("--use-fast-cpp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=2026400001)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--val-only", action="store_true", help="Skip training; evaluate init_ckpt on dual-slice N=512 and exit")
    return p


def run_v4_training(args: argparse.Namespace) -> dict[str, Any]:
    validate_dual_slice_seeds(
        args.val_seed_1,
        args.val_seed_2,
        args.val_games_per_slice,
    )
    validate_v4_seed_base(args.seed, label="train_seed")

    ep_factory = _resolve_episode_factory(bool(args.use_fast_cpp))
    if not is_native_sim_available():
        build_native_sim_lib(force=False)

    ensure_trainer_on_path()
    from integrated_r3.stella.environment import legal_actions as pure_legal_fn
    from stella.joint_current.world import JointWorld
    from stella.preset_catalogue import catalogue_presets

    world = JointWorld()
    rules = world.config.rules
    catalogue = catalogue_presets()
    task_sampler = V4TaskSampler(rules, catalogue)
    backend = NativeRolloutBackend(rules=rules, use_fused_rollout=False, strict_live_events=True)

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    args.run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.run_dir / "metrics.jsonl"
    best_path = args.run_dir / "best.pt"
    best_cal_path = args.run_dir / "best_calibrated.pt"
    best_npz_path = args.run_dir / "best.npz"
    latest_path = args.run_dir / "latest.pt"

    model_kwargs = {
        "width": int(args.width),
        "state_blocks": int(args.state_blocks),
        "action_blocks": int(args.action_blocks),
        "dual_stage_head": bool(args.dual_stage_head),
    }
    model = ConditionedJointGradNet.from_cadenza_ii(
        CADENZA_II_PT,
        device=device,
        freeze_pure=True,
        **model_kwargs,
    )
    pure_ref = model.snapshot_pure_params()

    start_round = 1
    best_score = -1e18
    round0_00_R: float | None = None
    round0_00_grad: float | None = None

    if args.resume and latest_path.is_file():
        saved = torch.load(latest_path, map_location="cpu", weights_only=True)
        load_info = model.load_warmstart_compatible(latest_path)
        meta = saved.get("meta", {})
        start_round = int(meta.get("round", 0)) + 1
        best_score = float(meta.get("best_score", -1e18))
        round0_00_R = meta.get("round0_00_R")
        round0_00_grad = meta.get("round0_00_grad")
        print(f"[resume] Loaded {latest_path} -> round={start_round} best={best_score:.4f} info={load_info}", flush=True)
    elif args.init_ckpt is not None:
        if not Path(args.init_ckpt).is_file():
            raise FileNotFoundError(f"Missing --init-ckpt: {args.init_ckpt}")
        load_info = model.load_warmstart_compatible(args.init_ckpt)
        print(f"[init] Warm-started from {args.init_ckpt} -> {load_info}", flush=True)

    model.to(device)
    model.set_pure_trainable(False, include_tail=False)
    print(
        f"[init] stage={args.stage} device={device} dtype={_resolve_compute_dtype(args.compute_dtype, device)} "
        f"dims=({COND_STATE_DIM},{COND_ACTION_DIM}) dual_stage={args.dual_stage_head} "
        f"fast_cpp={is_fast_cpp_active()} native_sim={is_native_sim_available()} "
        f"params={model.trainable_parameter_summary()}",
        flush=True,
    )

    val_00_eff = int(args.val_00_games) if args.stage == "universal_v4" else 0

    # Validation-only fast path
    if args.val_only:
        val_res = evaluate_v4_dual_slice(
            model,
            device,
            stage=args.stage,
            val_seed_1=args.val_seed_1,
            val_seed_2=args.val_seed_2,
            val_games_per_slice=args.val_games_per_slice,
            val_00_games=val_00_eff,
            eval_batch=args.eval_batch,
            compute_dtype=args.compute_dtype,
            use_fast_cpp=args.use_fast_cpp,
            promote_mode=args.promote_mode,
            rules=rules,
            pure_legal_fn=pure_legal_fn,
        )
        rep = {"mode": "val_only", "init_ckpt": str(args.init_ckpt or ""), "val": val_res}
        (args.run_dir / "val_only_report.json").write_text(
            json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"round": "val_only", **rep}, ensure_ascii=False) + "\n")
        print(f"[val-only] {_format_val_summary(val_res)}", flush=True)
        return rep

    # Round 0 baseline evaluation
    val0 = None
    if start_round == 1:
        val0 = evaluate_v4_dual_slice(
            model,
            device,
            stage=args.stage,
            val_seed_1=args.val_seed_1,
            val_seed_2=args.val_seed_2,
            val_games_per_slice=args.val_games_per_slice,
            val_00_games=val_00_eff,
            eval_batch=args.eval_batch,
            compute_dtype=args.compute_dtype,
            use_fast_cpp=args.use_fast_cpp,
            promote_mode=args.promote_mode,
            rules=rules,
            pure_legal_fn=pure_legal_fn,
        )
        best_score = float(val0["promotion_score"])
        if val0.get("slice_00") is not None:
            round0_00_R = float(val0["slice_00"]["avg_tiered_reward"])
            round0_00_grad = float(val0["slice_00"]["graduated_rate"])
        save_v4_ckpt(
            best_path,
            model,
            {
                "round": 0,
                "stage": args.stage,
                "best_score": best_score,
                "round0_00_R": round0_00_R,
                "round0_00_grad": round0_00_grad,
                "val": val0,
            },
        )
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"round": 0, "stage": args.stage, "best_score": best_score, "val": val0}, ensure_ascii=False) + "\n")
        print(f"[round 00 BASELINE] {_format_val_summary(val0)}", flush=True)

    # Resident GPU reference model strictly tracking best.pt (zero gradients!)
    ref_model = ConditionedJointGradNet.from_cadenza_ii(
        CADENZA_II_PT,
        device=device,
        freeze_pure=True,
        **model_kwargs,
    )
    if best_path.is_file():
        ref_model.load_warmstart_compatible(best_path)
    else:
        ref_model.load_state_dict(model.state_dict(), strict=True)
        save_v4_ckpt(
            best_path,
            model,
            {
                "round": max(0, start_round - 1),
                "stage": args.stage,
                "best_score": best_score,
                "round0_00_R": round0_00_R,
                "round0_00_grad": round0_00_grad,
            },
        )
    ref_model.to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    gate = V4TeacherGateConfig(f20_max_states=int(args.f20_max_states))
    lr_decay_mult = 1.0
    is_unfrozen = start_round >= int(args.unfreeze_round)
    optimizer = make_v4_optimizer(
        model,
        lr=float(args.lr),
        dual_head_lr_mult=float(args.dual_head_lr_mult),
        unfreeze_pure=is_unfrozen,
        pure_lr=float(args.pure_lr),
    )

    mc_buffer: deque = deque(maxlen=40000)
    branch_buffer: deque = deque(maxlen=2400)
    rng = Random(int(args.seed) + start_round * 997)
    actor_policy = _make_live_torch_policy(ref_model, device, compute_dtype=args.compute_dtype)

    for r in range(start_round, int(args.rounds) + 1):
        t_r = time.perf_counter()
        frac = (r - 1) / max(1, int(args.rounds) - 1)
        cos_lr = float(args.min_lr) + 0.5 * (float(args.lr) - float(args.min_lr)) * (1.0 + math.cos(math.pi * frac))
        cur_lr = max(float(args.min_lr) * 0.5, cos_lr * lr_decay_mult)

        if (not is_unfrozen) and r >= int(args.unfreeze_round):
            is_unfrozen = True
            optimizer = make_v4_optimizer(
                model,
                lr=cur_lr,
                dual_head_lr_mult=float(args.dual_head_lr_mult),
                unfreeze_pure=True,
                pure_lr=float(args.pure_lr),
            )
            print(f"[round {r:02d}] Unfroze pure_core (tail_action frozen)", flush=True)
        else:
            for grp in optimizer.param_groups:
                gname = grp.get("name", "")
                if gname.startswith("dual_"):
                    grp["lr"] = cur_lr * float(args.dual_head_lr_mult)
                elif gname == "pure_core":
                    grp["lr"] = float(args.pure_lr) * (cur_lr / max(1e-12, float(args.lr)))
                else:
                    grp["lr"] = cur_lr * (0.4 if is_unfrozen else 1.0)

        # Mild exploration annealing preserving Cadenza-II precision
        eps_r = max(0.015, 0.06 - 0.045 * frac)
        temp_r = max(0.08, 0.24 - 0.16 * frac)

        # 1. High-SNR on-policy data & two-tier teacher collection (always from clean ref_model = best.pt!)
        t_col = time.perf_counter()
        col = collect_v4_round_data(
            actor_policy,
            task_sampler,
            rules,
            pure_legal_fn,
            backend,
            stage=args.stage,
            n_episodes=int(args.episodes),
            n_branches=int(args.branches),
            sim_batch=int(args.sim_batch),
            m1=int(args.m1),
            m2=int(args.m2),
            branch_top_k=int(args.branch_top_k),
            branch_chunk=int(args.branch_chunk),
            max_gpu_batch=int(args.max_gpu_batch),
            epsilon=eps_r,
            temperature=temp_r,
            concerto_extra_w_515=float(args.train_concerto_extra_w),
            concerto_extra_w_00=float(args.train_concerto_extra_w_00),
            use_rsi_shaping=bool(args.use_rsi_shaping),
            gate=gate,
            ep_factory=ep_factory,
            rng=rng,
        )
        col_sec = time.perf_counter() - t_col

        mc_buffer.extend(col["mc_samples"])
        branch_buffer.extend(col["branch_samples"])

        # 2. Stable ExIt updates with bounded margin & keep-anchor
        t_opt = time.perf_counter()
        eff_pure_lr_r = float(args.pure_lr) * (cur_lr / max(1e-12, float(args.lr)))
        train_logs = train_v4_exit_updates(
            model,
            ref_model,
            optimizer,
            list(mc_buffer),
            list(branch_buffer),
            device,
            steps=int(args.updates_per_round),
            batch_size=int(args.train_batch),
            rng=rng,
            exit_margin_weight=float(args.exit_margin_weight),
            keep_anchor_weight=float(args.keep_anchor_weight),
            max_ovr_epochs=float(args.max_ovr_epochs),
            pure_ref=pure_ref,
            pure_anchor_reg=float(args.pure_anchor_reg),
            eff_pure_lr=eff_pure_lr_r,
        )
        opt_sec = time.perf_counter() - t_opt

        # 3. Dual-Slice N=512 validation & conservative promotion with HARD 0/0 guard
        val_res = None
        promo = None
        promoted = False
        rolled_back = False
        if (r % max(1, int(args.eval_every)) == 0) or (r == int(args.rounds)):
            val_res = evaluate_v4_dual_slice(
                model,
                device,
                stage=args.stage,
                val_seed_1=args.val_seed_1,
                val_seed_2=args.val_seed_2,
                val_games_per_slice=args.val_games_per_slice,
                val_00_games=val_00_eff,
                eval_batch=args.eval_batch,
                compute_dtype=args.compute_dtype,
                use_fast_cpp=args.use_fast_cpp,
                promote_mode=args.promote_mode,
                rules=rules,
                pure_legal_fn=pure_legal_fn,
            )
            promo = evaluate_v4_promotion(
                val_res,
                best_score,
                stage=args.stage,
                promote_mode=args.promote_mode,
                round0_00_R=round0_00_R,
                round0_00_grad=round0_00_grad,
                guard_00_max_r_drop=float(args.guard_00_max_r_drop),
                guard_00_max_grad_drop=float(args.guard_00_max_grad_drop),
            )
            if promo["promoted"]:
                best_score = float(promo["promotion_score"])
                promoted = True
                save_v4_ckpt(
                    best_path,
                    model,
                    {
                        "round": r,
                        "stage": args.stage,
                        "best_score": best_score,
                        "round0_00_R": round0_00_R,
                        "round0_00_grad": round0_00_grad,
                        "promo": promo,
                        "val": val_res,
                    },
                )
                ref_model.load_state_dict(model.state_dict(), strict=True)
                ref_model.eval()
                actor_policy = _make_live_torch_policy(ref_model, device, compute_dtype=args.compute_dtype)
                # Trim stale branch labels beyond 2 rounds after advancing policy generation
                max_fresh = max(len(col["branch_samples"]), 2 * int(args.branches))
                while len(branch_buffer) > max_fresh:
                    branch_buffer.popleft()
            else:
                severe_00 = (
                    not promo["guard_00_passed"]
                    and (
                        (promo["delta_00_R"] is not None and promo["delta_00_R"] < -2.0 * float(args.guard_00_max_r_drop))
                        or (
                            promo["delta_00_grad"] is not None
                            and promo["delta_00_grad"] < -2.0 * float(args.guard_00_max_grad_drop)
                        )
                    )
                )
                if promo["promotion_score"] < best_score - float(args.rollback_tol) or severe_00:
                    rolled_back = True
                    lr_decay_mult = max(0.35, lr_decay_mult * 0.7)
                    model.load_state_dict(ref_model.state_dict(), strict=True)
                    optimizer = make_v4_optimizer(
                        model,
                        lr=max(float(args.min_lr) * 0.5, cur_lr * 0.7),
                        dual_head_lr_mult=float(args.dual_head_lr_mult),
                        unfreeze_pure=is_unfrozen,
                        pure_lr=float(args.pure_lr),
                    )

        save_v4_ckpt(
            latest_path,
            model,
            {
                "round": r,
                "stage": args.stage,
                "best_score": best_score,
                "round0_00_R": round0_00_R,
                "round0_00_grad": round0_00_grad,
            },
        )

        row = {
            "round": r,
            "stage": args.stage,
            "lr": cur_lr,
            "dual_lr": cur_lr * float(args.dual_head_lr_mult),
            "eps": round(eps_r, 4),
            "temp": round(temp_r, 4),
            "new_mc": len(col["mc_samples"]),
            "new_branches": len(col["branch_samples"]),
            "branch_buf": len(branch_buffer),
            "bucket_counts": col["bucket_counts"],
            "near_miss_eps": col["near_miss_eps"],
            "budget_00_eps": col["budget_00_eps"],
            "f20_exact_solved": col["f20_exact_solved"],
            "f20_exact_overrides": col["f20_exact_overrides"],
            "crn_evaluated": col["crn_evaluated"],
            "stage2_confirmed": col["stage2_confirmed"],
            "crn_overrides": col["crn_overrides"],
            "total_overrides": col["total_overrides"],
            "dc1_vetoes": col["dc1_vetoes"],
            "collect_sec": round(col_sec, 2),
            "opt_sec": round(opt_sec, 2),
            "round_sec": round(time.perf_counter() - t_r, 2),
            "train": {k: round(v, 5) for k, v in train_logs.items()},
            "promoted": promoted,
            "rolled_back": rolled_back,
            "best_score": round(best_score, 5),
            "promo": promo,
            "val": val_res,
        }
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        b_str = "/".join(f"{k[:6]}={v}" for k, v in col["bucket_counts"].items())
        tag = " *BEST*" if promoted else (" [ROLLBACK]" if rolled_back else "")
        msg = (
            f"[round {r:02d}/{args.rounds}] col={col_sec:.1f}s opt={opt_sec:.1f}s lr={cur_lr:.2e} "
            f"br={len(col['branch_samples'])}(f20={col['f20_exact_solved']}/{col['f20_exact_overrides']},"
            f"s2={col['stage2_confirmed']},ovr={col['total_overrides']},c1veto={col['dc1_vetoes']},{b_str}) "
            f"loss={train_logs['loss_total']:.4f}(mgn={train_logs['loss_exit_margin']:.4f},keep={train_logs['loss_anchor_keep']:.4f})"
        )
        if val_res is not None:
            msg += f" | VAL{tag} {_format_val_summary(val_res, promo)}"
        print(msg, flush=True)

    # 4. Lossless Terminal Calibration (`max|ΔQ| == 0.0`) & Auto `.npz` Export
    cal_summary: dict[str, Any] | None = None
    export_meta: dict[str, Any] | None = None
    if best_path.is_file():
        t_cal = time.perf_counter()
        best_ckpt = torch.load(best_path, map_location="cpu", weights_only=True)
        model.load_state_dict(best_ckpt["state_dict"], strict=True)
        model.to(device)
        model.eval()

        cal_pool: list[tuple] = []
        if int(args.cal_collect_episodes) > 0:
            cal_policy = _make_live_torch_policy(model, device, compute_dtype=args.compute_dtype)
            cal_col = collect_v4_round_data(
                cal_policy,
                task_sampler,
                rules,
                pure_legal_fn,
                backend,
                stage=args.stage,
                n_episodes=int(args.cal_collect_episodes),
                n_branches=0,
                sim_batch=int(args.sim_batch),
                m1=0,
                m2=0,
                branch_top_k=2,
                branch_chunk=1,
                max_gpu_batch=int(args.max_gpu_batch),
                epsilon=0.0,
                temperature=0.0,
                concerto_extra_w_515=float(args.train_concerto_extra_w),
                concerto_extra_w_00=float(args.train_concerto_extra_w_00),
                use_rsi_shaping=False,
                gate=gate,
                ep_factory=ep_factory,
                rng=rng,
            )
            cal_pool.extend(cal_col["mc_samples"])
        if len(cal_pool) < int(args.cal_max_samples) and mc_buffer:
            cal_pool.extend(list(mc_buffer))

        pre_val = best_ckpt.get("meta", {}).get("val")
        pre_brier = (
            float(pre_val["combined_512"]["mid_grad_brier"])
            if isinstance(pre_val, dict) and isinstance(pre_val.get("combined_512"), dict)
            else None
        )

        cal_logs = calibrate_state_prob_head_lossless(
            model,
            cal_pool,
            device,
            max_samples=int(args.cal_max_samples),
            steps=int(args.cal_steps),
            batch_size=256,
            lr=1e-3,
            min_lr=1e-4,
            rng=rng,
        )
        cal_val = evaluate_v4_dual_slice(
            model,
            device,
            stage=args.stage,
            val_seed_1=args.val_seed_1,
            val_seed_2=args.val_seed_2,
            val_games_per_slice=args.val_games_per_slice,
            val_00_games=val_00_eff,
            eval_batch=args.eval_batch,
            compute_dtype=args.compute_dtype,
            use_fast_cpp=args.use_fast_cpp,
            promote_mode=args.promote_mode,
            rules=rules,
            pure_legal_fn=pure_legal_fn,
        )
        post_brier = float(cal_val["combined_512"]["mid_grad_brier"])
        brier_improved = pre_brier is None or (post_brier <= pre_brier + 1e-6)

        save_v4_ckpt(
            best_cal_path,
            model,
            {
                "round": "calibrate_prob_head",
                "stage": args.stage,
                "best_score": float(cal_val["promotion_score"]),
                "calibrated_state_prob_head": True,
                "max_delta_q": float(cal_logs["max_delta_q"]),
                "pre_brier": pre_brier,
                "post_brier": post_brier,
                "val": cal_val,
            },
        )
        export_src = best_cal_path if brier_improved else best_path
        export_model_id = (args.model_id or "").strip() or f"stella_{args.stage}"
        export_meta = export_pt_to_npz(
            export_src,
            best_npz_path,
            model_id=export_model_id,
            extra_metadata={
                "stage": args.stage,
                "dual_stage_head": bool(args.dual_stage_head),
                "calibrated_state_prob_head": bool(export_src == best_cal_path),
                "max_delta_q_calibration": float(cal_logs["max_delta_q"]),
            },
        )
        cal_summary = {
            "round": "calibrate_and_export",
            "stage": args.stage,
            "cal_sec": round(time.perf_counter() - t_cal, 2),
            "cal": cal_logs,
            "pre_brier": pre_brier,
            "post_brier": post_brier,
            "brier_improved": brier_improved,
            "export_src": export_src.name,
            "npz_bytes": export_meta.get("npz_bytes"),
            "npz_sha256": export_meta.get("npz_sha256"),
            "val": cal_val,
        }
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(cal_summary, ensure_ascii=False) + "\n")
        print(
            f"[calibrate+export] samples={cal_logs['cal_samples']} max|ΔQ|={cal_logs['max_delta_q']:.1e} "
            f"brier={pre_brier if pre_brier is not None else -1:.4f}->{post_brier:.4f} "
            f"exported={best_npz_path.name}({export_meta.get('npz_bytes', 0)/1024/1024:.2f}MB) "
            f"({cal_summary['cal_sec']:.1f}s)",
            flush=True,
        )

    return {
        "stage": args.stage,
        "best_score": best_score,
        "best_pt": str(best_path),
        "best_calibrated_pt": str(best_cal_path) if best_cal_path.is_file() else "",
        "best_npz": str(best_npz_path) if best_npz_path.is_file() else "",
        "calibration": cal_summary,
        "export_meta": export_meta,
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    run_v4_training(args)


if __name__ == "__main__":
    main()
