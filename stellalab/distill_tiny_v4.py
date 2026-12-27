"""Distiller for 0.55M L3-Resident Rollout Tiny-Net (`RolloutTinyNet`) from ANY Frozen v2/v4 Teacher.

Pipeline:
1. Physical BLIND_SEED firewall (`2026880000 ± 60000` & `+500000 ± 60000` blocked unconditionally).
2. Loads ANY frozen teacher `.npz` or `.pt` via `BatchedTorchPolicy` (CUDA FP16 on Colab L4, FP32 on CPU).
3. Collects `N_states` (e.g., 250,000+ on Colab L4) via lockstep `FastJointEpisode(..., strict_live_events=True)`
   across F1~20 with extra sampling weight on F12~20 + `5/15` + `0/0` (universal) or `light_dust_guide` (LD),
   with mild exploratory rollouts (`explore_eps=0.08`) to eliminate multi-step covariate shift.
4. Trains `RolloutTinyNet` with:
   - Multi-temperature policy KL (`T=0.5, T=1.0`)
   - Top-1 margin ranking hinge loss
   - Centered advantage Huber loss (preserves Q-gap scale for 2-ply inner trigger)
   - Aux state value/prob SmoothL1 + BCE (`[V, P_grad, P_must6, P_conc1]`)
5. Evaluates teacher-student top-1 argmax agreement (overall, F15~20, F19~20, SHOP, PAGE, ENHANCE_PAGE)
   AND full-tower rollout parity on `DEV_SEED=2026970000`, then exports pure-NumPy `best_tiny.npz` + `metrics.json`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from random import Random
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import ensure_trainer_on_path
from stellalab.batch_policy import collate_encoded_menus
from stellalab.env import make_joint_episode
from stellalab.features_joint import (
    COND_ACTION_DIM,
    COND_STATE_DIM,
    encode_joint_menu,
    set_fast_cpp_enabled,
)
from stellalab.gpu_search import rollout_handles_lockstep
from stellalab.native_sim import NativeBatchSim, NativeTinyNNModel, is_native_sim_available
from stellalab.objectives import DEFAULT_UNIVERSAL_OBJECTIVE, ModifierBudget
from stellalab.presets_full import draw_setup_for_element, load_meta_32_presets
from stellalab.teams import build_light_dust_guide_spec
from stellalab.tiny_rollout import (
    BatchedTinyRolloutPolicy,
    DEFAULT_TINY_ACT_BLOCKS,
    DEFAULT_TINY_ACT_DIM,
    DEFAULT_TINY_ACT_HIDDEN,
    DEFAULT_TINY_AUX_HIDDEN,
    DEFAULT_TINY_ROOT_BLOCKS,
    DEFAULT_TINY_ROOT_DIM,
    DEFAULT_TINY_ROOT_HIDDEN,
    PURE_ACTION_DIM,
    PURE_STATE_DIM,
    RolloutTinyNet,
    export_tiny_to_npz,
)
from stellalab.torch_batch_policy import BatchedTorchPolicy
from stellalab.train_v4_colab import V4TaskSampler

# ============================================================================
# Constants & Physical BLIND_SEED Firewall
# ============================================================================

DEFAULT_TRAIN_SEED = 2026300000
DEV_SEED = 2026970000
BLIND_SEED = 2026880000
BLIND_SEED_BASES = (BLIND_SEED, BLIND_SEED + 500000)
BLIND_SEED_MARGIN = 60000

PHASE_NAME_TO_ID = {
    "PAGE": 0,
    "ENHANCE_PAGE": 1,
    "SHOP": 2,
    "EVENT": 3,
}
ID_TO_PHASE_NAME = {v: k for k, v in PHASE_NAME_TO_ID.items()}


def normalize_distill_stage(stage: str) -> str:
    key = str(stage).strip().lower()
    if key in ("universal", "universal_v4", "univ"):
        return "universal_v4"
    if key in ("light_dust", "light_dust_v4", "ld"):
        return "light_dust_v4"
    raise ValueError(f"Unsupported stage={stage!r}; expected universal/universal_v4 or light_dust/light_dust_v4")


def validate_distill_seeds(train_seed: int, val_seed: int) -> None:
    """Physically block BLIND_SEED=2026880000 ± 60000 and +500000 ± 60000."""
    checks = (
        ("train_seed", int(train_seed)),
        ("val_seed", int(val_seed)),
        ("val_seed_00", int(val_seed) + 500000),
    )
    for label, s in checks:
        for forbidden in BLIND_SEED_BASES:
            if s == forbidden or abs(s - forbidden) < BLIND_SEED_MARGIN:
                raise ValueError(
                    f"FORBIDDEN BLIND_SEED collision for {label}={s}: within ±{BLIND_SEED_MARGIN} of {forbidden}. "
                    f"Use train_seed={DEFAULT_TRAIN_SEED} and val_seed={DEV_SEED}."
                )


def _resolve_device(device_arg: str) -> torch.device:
    key = str(device_arg).strip().lower()
    if key == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(key)


def _resolve_compute_dtype(dtype_arg: str, device: torch.device) -> str:
    key = str(dtype_arg).strip().lower()
    if key == "auto":
        return "float16" if device.type == "cuda" else "float32"
    if device.type != "cuda" and key in ("float16", "fp16"):
        return "float32"
    return "float16" if key in ("float16", "fp16") else "float32"


def load_teacher_policy(
    teacher_path: str | Path,
    *,
    device: torch.device,
    compute_dtype: str = "auto",
) -> tuple[BatchedTorchPolicy, dict[str, Any]]:
    """Load ANY frozen teacher checkpoint (`.npz` or `.pt`) into `BatchedTorchPolicy`."""
    p = Path(teacher_path)
    if not p.is_file():
        raise FileNotFoundError(f"Frozen teacher checkpoint not found: {p}")

    eff_dt = _resolve_compute_dtype(compute_dtype, device)
    use_fp16 = eff_dt == "float16" and device.type == "cuda"

    if p.suffix.lower() == ".npz":
        pol = BatchedTorchPolicy.load(p, device=device, use_fp16_gemm=use_fp16)
        return pol, dict(pol.metadata)

    # .pt checkpoint
    saved = torch.load(p, map_location="cpu", weights_only=True)
    sd = saved["state_dict"] if isinstance(saved, Mapping) and "state_dict" in saved else saved
    cp_probe = "pure_core.structured_core.weights.root_projection_W"
    if cp_probe in sd:
        mk = dict(saved.get("model_kwargs") or {}) if isinstance(saved, Mapping) else {}
        if "width" not in mk:
            mk["width"] = int(sd["root_in.2.weight"].shape[0])
        if "state_blocks" not in mk:
            sb = 0
            while f"root_blocks.{sb}.fc1.weight" in sd:
                sb += 1
            mk["state_blocks"] = sb
        if "action_blocks" not in mk:
            ab = 0
            while f"action_blocks.{ab}.fc1.weight" in sd:
                ab += 1
            mk["action_blocks"] = ab
        meta = {
            "model_kwargs": mk,
            "source_pt": p.name,
            "train_meta": dict(saved.get("meta") or {}) if isinstance(saved, Mapping) else {},
        }
        pol = BatchedTorchPolicy(sd, meta, device=device, use_fp16_gemm=use_fp16)
        return pol, meta

    # Fallback: partial warmstart checkpoint requiring Cadenza-II base
    from stellalab.model_cond import ConditionedJointGradNet

    has_dual = "early_head_out.weight" in sd
    model = ConditionedJointGradNet.from_cadenza_ii(device="cpu", dual_stage_head=has_dual)
    model.load_warmstart_compatible(p)
    model.eval()
    pol = BatchedTorchPolicy.from_model(model, device=device, compute_dtype=eff_dt)
    return pol, dict(pol.metadata)


# ============================================================================
# Compact Variable-Length Distillation Dataset & Lockstep Collector
# ============================================================================

@dataclass
class DistillDataset:
    pure_state: np.ndarray     # float32 [N, 809]
    cond_state: np.ndarray     # float32 [N, Ds]
    pure_action: np.ndarray    # float32 [A, 149]
    has_pure: np.ndarray       # float32 [A]
    cond_actions: np.ndarray   # float32 [A, Da]
    act_offsets: np.ndarray    # int64   [N + 1]
    teacher_q: np.ndarray      # float32 [A]
    teacher_adv: np.ndarray    # float32 [A]
    teacher_v: np.ndarray      # float32 [N]
    teacher_sp: np.ndarray     # float32 [N, 3]
    floors: np.ndarray         # int16   [N]
    phase_ids: np.ndarray      # int8    [N]
    sample_weight: np.ndarray  # float32 [N]

    @property
    def num_states(self) -> int:
        return int(self.pure_state.shape[0])

    @property
    def num_actions(self) -> int:
        return int(self.cond_actions.shape[0])


def _compute_state_weight(
    floor: int,
    phase_id: int,
    q_slice: np.ndarray,
    cs_row: np.ndarray,
) -> float:
    """Extra sampling weight on F12~20, close Q-gap SHOP/PAGE, and Lv0-must6 menus."""
    if floor >= 19:
        w = 2.5
    elif floor >= 15:
        w = 1.8
    elif floor >= 12:
        w = 1.4
    else:
        w = 1.0

    if phase_id in (0, 2):  # PAGE or SHOP
        if q_slice.size >= 2:
            part = np.partition(q_slice, -2)
            gap = float(part[-1] - part[-2])
            if gap <= 0.5:
                w *= 1.4
            elif gap <= 1.0:
                w *= 1.15
    if cs_row.shape[0] > 168 and float(cs_row[168]) > 0.5:
        w *= 1.6  # Lv0 must6 offer
    return float(w)


def _resolve_episode_factory(use_fast_cpp: bool):
    set_fast_cpp_enabled(bool(use_fast_cpp))
    if use_fast_cpp:
        try:
            from stellalab.fast_env import make_fast_joint_episode

            return make_fast_joint_episode
        except Exception:
            pass
    return make_joint_episode


def collect_teacher_states(
    teacher: BatchedTorchPolicy,
    rules: Any,
    catalogue: Sequence[Any],
    *,
    stage: str,
    seed_base: int,
    target_states: int = 250000,
    n_games: int = 0,
    sim_batch: int = 128,
    explore_eps: float = 0.08,
    use_fast_cpp: bool = True,
) -> tuple[DistillDataset, dict[str, Any]]:
    """Collect teacher-labeled menus across F1~20 using lockstep FastJointEpisode (`strict_live_events=True`)."""
    t0 = time.perf_counter()
    ep_factory = _resolve_episode_factory(use_fast_cpp)
    sampler = V4TaskSampler(rules, catalogue)
    rng = Random(int(seed_base))
    np_rng = np.random.default_rng(int(seed_base) & 0xFFFFFFFF)

    ensure_trainer_on_path()
    from integrated_r3.stella.environment import legal_actions as pure_legal_fn

    eff_batch = max(1, int(sim_batch))
    if n_games > 0:
        eff_batch = min(eff_batch, int(n_games))

    ps_list: list[np.ndarray] = []
    cs_list: list[np.ndarray] = []
    pa_list: list[np.ndarray] = []
    hp_list: list[np.ndarray] = []
    ca_list: list[np.ndarray] = []
    acnt_list: list[int] = []
    tq_list: list[np.ndarray] = []
    tadv_list: list[np.ndarray] = []
    tv_list: list[float] = []
    tsp_list: list[np.ndarray] = []
    fl_list: list[int] = []
    ph_list: list[int] = []
    wt_list: list[float] = []

    games_started = 0
    games_finished = 0
    total_states = 0

    def _can_start_more() -> bool:
        if n_games > 0:
            return games_started < n_games
        return total_states < target_states

    def _spawn_one() -> dict[str, Any] | None:
        nonlocal games_started
        if not _can_start_more():
            return None
        tid, pools, setup, budget, _obj = sampler.sample(rng, stage, use_rsi_shaping=True)
        ep_seed = int(seed_base) + games_started
        games_started += 1
        ep = ep_factory(
            pools,
            seed=ep_seed,
            setup=setup,
            name=tid,
            group=f"distill_{stage}",
            strict_live_events=True,
        )
        return {"ep": ep, "budget": budget}

    active: list[dict[str, Any]] = []
    for _ in range(eff_batch):
        slot = _spawn_one()
        if slot is not None:
            active.append(slot)

    while active:
        # Drain trivial 1-action steps and retire finished episodes
        decision_slots: list[dict[str, Any]] = []
        next_active: list[dict[str, Any]] = []
        for slot in active:
            ep = slot["ep"]
            while not ep.done and len(ep.actions) <= 1:
                ep.step(ep.actions[0])
            if ep.done:
                games_finished += 1
                repl = _spawn_one()
                if repl is not None:
                    while not repl["ep"].done and len(repl["ep"].actions) <= 1:
                        repl["ep"].step(repl["ep"].actions[0])
                    if not repl["ep"].done:
                        next_active.append(repl)
                        decision_slots.append(repl)
                    else:
                        games_finished += 1
            else:
                next_active.append(slot)
                decision_slots.append(slot)
        active = next_active
        if not decision_slots:
            break
        if n_games <= 0 and total_states >= target_states:
            break

        # Encode all decision slots in batch
        feats = [
            encode_joint_menu(
                sl["ep"].state,
                sl["ep"].actions,
                rules,
                sl["budget"],
                pure_legal_actions_fn=pure_legal_fn,
                use_fast_cpp=use_fast_cpp,
            )
            for sl in decision_slots
        ]
        batch = collate_encoded_menus(feats)
        pred = teacher.predict_batch(
            batch.pure_rows,
            batch.pure_offsets,
            batch.cond_state,
            batch.cond_actions,
            batch.joint_to_pure,
            batch.act_offsets,
            rollout_only=False,
        )
        q_all = pred["q"]
        v_all = pred["v_state"]
        sp_all = pred["state_probs"]
        a_off = batch.act_offsets
        p_off = batch.pure_offsets

        for bi, sl in enumerate(decision_slots):
            ep = sl["ep"]
            a0, a1 = int(a_off[bi]), int(a_off[bi + 1])
            p0, p1 = int(p_off[bi]), int(p_off[bi + 1])
            na = a1 - a0
            if na < 2:
                ep.step(ep.actions[0])
                continue

            q_b = q_all[a0:a1].astype(np.float32, copy=True)
            adv_b = (q_b - float(q_b.mean())).astype(np.float32)
            v_b = float(v_all[bi])
            sp_b = sp_all[bi].astype(np.float32, copy=True)

            # Extract compact 809 pure_state + [na, 149] pure_action + [na] has_pure
            ps_row = batch.pure_rows[p0, :PURE_STATE_DIM].astype(np.float32, copy=True)
            cs_row = batch.cond_state[bi].astype(np.float32, copy=True)
            ca_mat = batch.cond_actions[a0:a1].astype(np.float32, copy=True)
            j2p_b = batch.joint_to_pure[a0:a1]
            p_cnt = p1 - p0
            pa_mat = np.zeros((na, PURE_ACTION_DIM), dtype=np.float32)
            hp_vec = np.zeros((na,), dtype=np.float32)
            for ai in range(na):
                jp = int(j2p_b[ai])
                if 0 <= jp < p_cnt:
                    pa_mat[ai] = batch.pure_rows[p0 + jp, PURE_STATE_DIM : PURE_STATE_DIM + PURE_ACTION_DIM]
                    hp_vec[ai] = 1.0

            fl = int(ep.state.core.floor)
            ph_id = PHASE_NAME_TO_ID.get(str(ep.state.core.phase), 0)
            w_s = _compute_state_weight(fl, ph_id, q_b, cs_row)

            if n_games > 0 or total_states < target_states:
                ps_list.append(ps_row)
                cs_list.append(cs_row)
                pa_list.append(pa_mat)
                hp_list.append(hp_vec)
                ca_list.append(ca_mat)
                acnt_list.append(na)
                tq_list.append(q_b)
                tadv_list.append(adv_b)
                tv_list.append(v_b)
                tsp_list.append(sp_b)
                fl_list.append(fl)
                ph_list.append(ph_id)
                wt_list.append(w_s)
                total_states += 1

            # Step episode (with mild Boltzmann / top-2 exploration for off-policy coverage)
            greedy_i = int(np.argmax(q_b))
            if explore_eps > 0.0 and na >= 2 and float(np_rng.random()) < explore_eps:
                logits = (q_b - float(q_b.max())) / 0.5
                probs = np.exp(np.clip(logits, -30.0, 0.0))
                probs = probs / max(float(probs.sum()), 1e-12)
                chosen_i = int(np_rng.choice(na, p=probs))
            else:
                chosen_i = greedy_i
            ep.step(ep.actions[chosen_i])

    n_st = len(ps_list)
    if n_st == 0:
        raise RuntimeError("Collected 0 decision states; check teacher and episode settings.")

    act_offsets = np.zeros(n_st + 1, dtype=np.int64)
    np.cumsum(np.asarray(acnt_list, dtype=np.int64), out=act_offsets[1:])

    ds = DistillDataset(
        pure_state=np.ascontiguousarray(np.stack(ps_list, axis=0), dtype=np.float32),
        cond_state=np.ascontiguousarray(np.stack(cs_list, axis=0), dtype=np.float32),
        pure_action=np.ascontiguousarray(np.concatenate(pa_list, axis=0), dtype=np.float32),
        has_pure=np.ascontiguousarray(np.concatenate(hp_list, axis=0), dtype=np.float32),
        cond_actions=np.ascontiguousarray(np.concatenate(ca_list, axis=0), dtype=np.float32),
        act_offsets=act_offsets,
        teacher_q=np.ascontiguousarray(np.concatenate(tq_list, axis=0), dtype=np.float32),
        teacher_adv=np.ascontiguousarray(np.concatenate(tadv_list, axis=0), dtype=np.float32),
        teacher_v=np.ascontiguousarray(np.asarray(tv_list, dtype=np.float32)),
        teacher_sp=np.ascontiguousarray(np.stack(tsp_list, axis=0), dtype=np.float32),
        floors=np.asarray(fl_list, dtype=np.int16),
        phase_ids=np.asarray(ph_list, dtype=np.int8),
        sample_weight=np.asarray(wt_list, dtype=np.float32),
    )
    elapsed_s = time.perf_counter() - t0
    stats = {
        "num_states": ds.num_states,
        "num_actions": ds.num_actions,
        "games_started": games_started,
        "games_finished": games_finished,
        "elapsed_s": round(elapsed_s, 2),
        "states_per_sec": round(ds.num_states / max(elapsed_s, 1e-6), 1),
        "f15_20_frac": round(float((ds.floors >= 15).mean()), 4),
        "f19_20_frac": round(float((ds.floors >= 19).mean()), 4),
    }
    return ds, stats


# ============================================================================
# Vectorized Multi-Objective Distillation Loss & Evaluation
# ============================================================================

def _gather_minibatch(
    ds: DistillDataset,
    indices: np.ndarray,
    device: torch.device,
) -> dict[str, Tensor]:
    idx = np.asarray(indices, dtype=np.int64)
    b = len(idx)
    a_starts = ds.act_offsets[idx]
    a_ends = ds.act_offsets[idx + 1]
    a_counts = a_ends - a_starts
    tot_a = int(a_counts.sum())

    # Vectorized flat index expansion across variable-length menus
    menu_idx = np.repeat(np.arange(b, dtype=np.int64), a_counts)
    local_offs = np.zeros(b + 1, dtype=np.int64)
    np.cumsum(a_counts, out=local_offs[1:])
    slot_idx = np.arange(tot_a, dtype=np.int64) - np.repeat(local_offs[:-1], a_counts)
    flat_a_idx = np.repeat(a_starts, a_counts) + slot_idx

    return {
        "pure_state": torch.from_numpy(ds.pure_state[idx]).to(device=device, non_blocking=True),
        "cond_state": torch.from_numpy(ds.cond_state[idx]).to(device=device, non_blocking=True),
        "pure_action": torch.from_numpy(ds.pure_action[flat_a_idx]).to(device=device, non_blocking=True),
        "has_pure": torch.from_numpy(ds.has_pure[flat_a_idx]).to(device=device, non_blocking=True),
        "cond_actions": torch.from_numpy(ds.cond_actions[flat_a_idx]).to(device=device, non_blocking=True),
        "act_menu_idx": torch.from_numpy(menu_idx).to(device=device, non_blocking=True),
        "slot_idx": torch.from_numpy(slot_idx).to(device=device, non_blocking=True),
        "act_counts": torch.from_numpy(a_counts).to(device=device, non_blocking=True),
        "teacher_q": torch.from_numpy(ds.teacher_q[flat_a_idx]).to(device=device, non_blocking=True),
        "teacher_adv": torch.from_numpy(ds.teacher_adv[flat_a_idx]).to(device=device, non_blocking=True),
        "teacher_v": torch.from_numpy(ds.teacher_v[idx]).to(device=device, non_blocking=True),
        "teacher_sp": torch.from_numpy(ds.teacher_sp[idx]).to(device=device, non_blocking=True),
        "sample_weight": torch.from_numpy(ds.sample_weight[idx]).to(device=device, non_blocking=True),
    }


def compute_distill_loss(
    out: Mapping[str, Tensor],
    mb: Mapping[str, Tensor],
    *,
    has_aux_head: bool,
    w_kl_05: float = 0.60,
    w_kl_10: float = 0.40,
    w_margin: float = 1.0,
    w_adv: float = 0.50,
    w_aux_v: float = 0.05,
    w_aux_prob: float = 0.25,
) -> tuple[Tensor, dict[str, float]]:
    scores_s = out["scores"]
    adv_s = out["adv_delta"]
    menu_idx = mb["act_menu_idx"]
    slot_idx = mb["slot_idx"]
    act_counts = mb["act_counts"]
    adv_t = mb["teacher_adv"]
    weights = mb["sample_weight"]
    w_norm = weights / weights.mean().clamp_min(1e-6)

    b = int(act_counts.shape[0])
    max_a = int(act_counts.max().item())
    dev = scores_s.device

    neg_inf = torch.tensor(-1e9, device=dev, dtype=torch.float32)
    s_pad = torch.full((b, max_a), -1e9, device=dev, dtype=torch.float32)
    t_pad = torch.full((b, max_a), -1e9, device=dev, dtype=torch.float32)
    mask = torch.zeros((b, max_a), device=dev, dtype=torch.bool)
    s_pad[menu_idx, slot_idx] = scores_s
    t_pad[menu_idx, slot_idx] = adv_t
    mask[menu_idx, slot_idx] = True

    def _kl_at_temp(temp: float) -> Tensor:
        inv_t = 1.0 / float(temp)
        t_scaled = torch.where(mask, t_pad * inv_t, neg_inf)
        s_scaled = torch.where(mask, s_pad * inv_t, neg_inf)
        p_t = F.softmax(t_scaled, dim=-1)
        log_p_t = F.log_softmax(t_scaled, dim=-1)
        log_q_s = F.log_softmax(s_scaled, dim=-1)
        diff = torch.where(mask, p_t * (log_p_t - log_q_s), torch.zeros_like(p_t))
        return diff.sum(dim=-1)

    kl_05_vec = _kl_at_temp(0.5)
    kl_10_vec = _kl_at_temp(1.0)
    loss_kl_05 = (kl_05_vec * w_norm).mean()
    loss_kl_10 = (kl_10_vec * w_norm).mean()

    # Top-1 margin ranking hinge loss
    t_top1 = t_pad.argmax(dim=-1)
    t_best = t_pad.gather(1, t_top1[:, None])
    s_best = s_pad.gather(1, t_top1[:, None])
    gap_t = t_best - t_pad
    target_margin = gap_t.clamp(0.0, 2.0)
    pred_margin = s_best - s_pad
    col_ids = torch.arange(max_a, device=dev)[None, :]
    non_top1 = mask & (col_ids != t_top1[:, None]) & (gap_t > 0.02)
    viol = torch.where(non_top1, F.relu(target_margin - pred_margin), torch.zeros_like(pred_margin))
    margin_vec = viol.sum(dim=-1) / non_top1.sum(dim=-1).clamp_min(1).float()
    loss_margin = (margin_vec * w_norm).mean()

    # Centered advantage Huber loss
    adv_huber_flat = F.smooth_l1_loss(adv_s, adv_t, beta=0.5, reduction="none")
    adv_sum = torch.zeros(b, device=dev, dtype=torch.float32)
    adv_sum.index_add_(0, menu_idx, adv_huber_flat)
    adv_vec = adv_sum / act_counts.float().clamp_min(1.0)
    loss_adv = (adv_vec * w_norm).mean()

    total = w_kl_05 * loss_kl_05 + w_kl_10 * loss_kl_10 + w_margin * loss_margin + w_adv * loss_adv

    if has_aux_head:
        v_vec = F.smooth_l1_loss(out["v_state"] / 50.0, mb["teacher_v"] / 50.0, beta=0.2, reduction="none")
        sp_target = mb["teacher_sp"].clamp(1e-5, 1.0 - 1e-5)
        prob_vec = F.binary_cross_entropy_with_logits(out["state_logits"], sp_target, reduction="none").mean(dim=-1)
        loss_v = (v_vec * w_norm).mean()
        loss_prob = (prob_vec * w_norm).mean()
        total = total + w_aux_v * loss_v + w_aux_prob * loss_prob
    else:
        loss_v = torch.zeros((), device=dev)
        loss_prob = torch.zeros((), device=dev)

    parts = {
        "total": float(total.detach().item()),
        "kl_05": float(loss_kl_05.detach().item()),
        "kl_10": float(loss_kl_10.detach().item()),
        "margin": float(loss_margin.detach().item()),
        "adv": float(loss_adv.detach().item()),
        "aux_v": float(loss_v.detach().item()),
        "aux_prob": float(loss_prob.detach().item()),
    }
    return total, parts


@torch.no_grad()
def evaluate_agreement(
    student: RolloutTinyNet,
    ds: DistillDataset,
    *,
    device: torch.device,
    batch_size: int = 1024,
) -> dict[str, Any]:
    """Evaluate teacher-student top-1 argmax agreement & mean teacher Q-regret by floor & phase."""
    student.eval()
    n = ds.num_states
    matches = np.zeros(n, dtype=np.bool_)
    regrets = np.zeros(n, dtype=np.float32)
    adv_mae_acc = 0.0
    adv_cnt = 0

    for s0 in range(0, n, batch_size):
        s1 = min(n, s0 + batch_size)
        idx = np.arange(s0, s1, dtype=np.int64)
        mb = _gather_minibatch(ds, idx, device)
        out = student.forward_prepacked(
            mb["pure_state"],
            mb["cond_state"],
            mb["pure_action"],
            mb["has_pure"],
            mb["cond_actions"],
            mb["act_menu_idx"],
            mb["act_counts"],
            rollout_only=False,
        )
        scores_s = out["scores"].detach().cpu().numpy()
        adv_s = out["adv_delta"].detach().cpu().numpy()
        adv_t = mb["teacher_adv"].detach().cpu().numpy()
        q_t = mb["teacher_q"].detach().cpu().numpy()
        cnts = mb["act_counts"].detach().cpu().numpy()

        adv_mae_acc += float(np.abs(adv_s - adv_t).sum())
        adv_cnt += int(adv_s.size)

        cur = 0
        for local_i, c in enumerate(cnts):
            c_i = int(c)
            qs = scores_s[cur : cur + c_i]
            qt = q_t[cur : cur + c_i]
            a_s = int(np.argmax(qs))
            a_t = int(np.argmax(qt))
            matches[s0 + local_i] = (a_s == a_t)
            regrets[s0 + local_i] = float(qt[a_t] - qt[a_s])
            cur += c_i

    def _sub(mask: np.ndarray) -> dict[str, Any]:
        cnt = int(mask.sum())
        if cnt == 0:
            return {"count": 0, "top1_agree": 0.0, "mean_q_regret": 0.0}
        return {
            "count": cnt,
            "top1_agree": round(float(matches[mask].mean()), 5),
            "mean_q_regret": round(float(regrets[mask].mean()), 5),
        }

    all_mask = np.ones(n, dtype=np.bool_)
    out_metrics = {
        "overall": _sub(all_mask),
        "f15_20": _sub(ds.floors >= 15),
        "f19_20": _sub(ds.floors >= 19),
        "SHOP": _sub(ds.phase_ids == PHASE_NAME_TO_ID["SHOP"]),
        "PAGE": _sub(ds.phase_ids == PHASE_NAME_TO_ID["PAGE"]),
        "ENHANCE_PAGE": _sub(ds.phase_ids == PHASE_NAME_TO_ID["ENHANCE_PAGE"]),
        "EVENT": _sub(ds.phase_ids == PHASE_NAME_TO_ID["EVENT"]),
        "adv_mae": round(adv_mae_acc / max(adv_cnt, 1), 5),
    }
    return out_metrics


@torch.no_grad()
def evaluate_rollout_parity(
    teacher: BatchedTorchPolicy,
    student: RolloutTinyNet,
    rules: Any,
    *,
    stage: str,
    val_seed: int,
    n_games: int = 64,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Compare full-tower rollout metrics (teacher vs student) on identical `DEV_SEED` games."""
    if n_games <= 0:
        return {"n_games": 0}
    validate_distill_seeds(DEFAULT_TRAIN_SEED, val_seed)
    student.eval()

    ensure_trainer_on_path()
    from stella.note_rules import NoteSetup

    budget = ModifierBudget(5, 15)
    guide = build_light_dust_guide_spec()
    meta32 = load_meta_32_presets()

    # Build deterministic paired game specs
    specs: list[tuple[tuple, Any, int, Any]] = []
    for gi in range(int(n_games)):
        ep_seed = int(val_seed) + gi
        if stage == "light_dust_v4":
            main_d, aux_d = guide.loadout_variants[gi % len(guide.loadout_variants)]
            setup = NoteSetup(
                tower=guide.tower,
                main_disc_ids=main_d,
                auxiliary_discs=aux_d,
                lead_element=guide.lead_element,
            )
            specs.append((guide.pools, setup, ep_seed, guide.objective))
        else:
            m = meta32[gi % len(meta32)]
            setup = draw_setup_for_element(
                ep_seed + 100000, m.tower, m.lead_element, rules, disc_eet=m.element_eet
            )
            specs.append((m.pools, setup, ep_seed, DEFAULT_UNIVERSAL_OBJECTIVE))

    def _run_policy(pol: Any) -> dict[str, float]:
        grads: list[float] = []
        rewards: list[float] = []
        m6s: list[float] = []
        c1s: list[float] = []
        for s0 in range(0, len(specs), max(1, int(batch_size))):
            chunk = specs[s0 : s0 + max(1, int(batch_size))]
            handles = [
                NativeBatchSim.create_episodes(
                    pools, setup, rules, [ep_seed],
                    objective_cfg=obj_cfg, budget=budget, strict_live_events=True,
                )
                for pools, setup, ep_seed, obj_cfg in chunk
            ]
            try:
                rollout_handles_lockstep(handles, pol, max_gpu_batch=1024)
                for h in handles:
                    te = h.batch_terminal_eval()
                    grads.append(float(te["graduated"][0]))
                    rewards.append(float(te["reward"][0]))
                    m6s.append(float(te["all_must6_maxed"][0]))
                    c1s.append(float(te["all_concerto_lv1"][0]))
            finally:
                for h in handles:
                    h.close()
        return {
            "grad_rate": round(float(np.mean(grads)), 5),
            "avg_R": round(float(np.mean(rewards)), 4),
            "m6_rate": round(float(np.mean(m6s)), 5),
            "c1_rate": round(float(np.mean(c1s)), 5),
        }

    t_res = _run_policy(teacher)
    s_res = _run_policy(student)
    return {
        "n_games": int(n_games),
        "val_seed": int(val_seed),
        "teacher": t_res,
        "student": s_res,
        "delta_grad_pp": round((s_res["grad_rate"] - t_res["grad_rate"]) * 100.0, 3),
        "delta_R": round(s_res["avg_R"] - t_res["avg_R"], 4),
    }


# ============================================================================
# End-to-End Distillation Entrypoint
# ============================================================================

def distill_tiny(args: argparse.Namespace) -> dict[str, Any]:
    stage = normalize_distill_stage(args.stage)
    validate_distill_seeds(args.train_seed, args.val_seed)

    device = _resolve_device(args.device)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(int(args.train_seed) & 0xFFFFFFFF)
    np.random.seed(int(args.train_seed) & 0xFFFFFFFF)

    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stella.preset_catalogue import catalogue_presets

    world = JointWorld()
    rules = world.config.rules
    catalogue = catalogue_presets()

    print(
        f"[distill] stage={stage} teacher={args.teacher} device={device} "
        f"train_seed={args.train_seed} val_seed={args.val_seed}",
        flush=True,
    )
    teacher, teacher_meta = load_teacher_policy(
        args.teacher, device=device, compute_dtype=args.compute_dtype
    )

    # 1. Collect training states
    train_ds, train_col_stats = collect_teacher_states(
        teacher,
        rules,
        catalogue,
        stage=stage,
        seed_base=int(args.train_seed),
        target_states=int(args.target_states),
        n_games=int(args.n_games),
        sim_batch=int(args.sim_batch),
        explore_eps=float(args.explore_eps),
        use_fast_cpp=bool(args.use_fast_cpp),
    )
    print(f"[distill] Collected train states: {train_col_stats}", flush=True)

    # 2. Collect held-out DEV validation states (strictly non-blind, zero explore_eps)
    val_ds, val_col_stats = collect_teacher_states(
        teacher,
        rules,
        catalogue,
        stage=stage,
        seed_base=int(args.val_seed) + 20000,
        target_states=0,
        n_games=max(1, int(args.val_states_games)),
        sim_batch=min(max(1, int(args.sim_batch)), max(1, int(args.val_states_games))),
        explore_eps=0.0,
        use_fast_cpp=bool(args.use_fast_cpp),
    )
    print(f"[distill] Collected val states: {val_col_stats}", flush=True)

    # 3. Build RolloutTinyNet
    student = RolloutTinyNet(
        cond_state_dim=int(train_ds.cond_state.shape[1]),
        cond_action_dim=int(train_ds.cond_actions.shape[1]),
        root_dim=int(args.root_dim),
        root_hidden=int(args.root_hidden),
        root_blocks=int(args.root_blocks),
        act_dim=int(args.act_dim),
        act_hidden=int(args.act_hidden),
        act_blocks=int(args.act_blocks),
        has_aux_head=bool(args.has_aux_head),
        aux_hidden=int(args.aux_hidden),
    ).to(device)
    print(f"[distill] RolloutTinyNet params={student.param_count:,} ({student.param_count * 4 / 1024 / 1024:.2f} MB FP32)", flush=True)

    optimizer = torch.optim.AdamW(
        student.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
    )
    epochs = max(1, int(args.epochs))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=float(args.min_lr)
    )

    n_train = train_ds.num_states
    bs = max(1, int(args.batch_size))
    perm_rng = np.random.default_rng((int(args.train_seed) + 777) & 0xFFFFFFFF)

    best_score = -1e18
    best_epoch = 0
    best_val_agree: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    best_pt_path = run_dir / "best_tiny.pt"

    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        student.train()
        order = perm_rng.permutation(n_train)
        loss_acc: dict[str, float] = {}
        n_batches = 0

        for s0 in range(0, n_train, bs):
            idx = order[s0 : s0 + bs]
            mb = _gather_minibatch(train_ds, idx, device)
            optimizer.zero_grad(set_to_none=True)
            out = student.forward_prepacked(
                mb["pure_state"],
                mb["cond_state"],
                mb["pure_action"],
                mb["has_pure"],
                mb["cond_actions"],
                mb["act_menu_idx"],
                mb["act_counts"],
                rollout_only=False,
            )
            loss, parts = compute_distill_loss(
                out,
                mb,
                has_aux_head=student.has_aux_head,
                w_kl_05=float(args.w_kl_05),
                w_kl_10=float(args.w_kl_10),
                w_margin=float(args.w_margin),
                w_adv=float(args.w_adv),
                w_aux_v=float(args.w_aux_v),
                w_aux_prob=float(args.w_aux_prob),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), float(args.grad_clip))
            optimizer.step()
            for k, v in parts.items():
                loss_acc[k] = loss_acc.get(k, 0.0) + v
            n_batches += 1

        scheduler.step()
        avg_loss = {k: round(v / max(n_batches, 1), 5) for k, v in loss_acc.items()}
        val_agree = evaluate_agreement(student, val_ds, device=device)

        f15_acc = val_agree["f15_20"]["top1_agree"] if val_agree["f15_20"]["count"] > 0 else val_agree["overall"]["top1_agree"]
        f15_reg = val_agree["f15_20"]["mean_q_regret"] if val_agree["f15_20"]["count"] > 0 else val_agree["overall"]["mean_q_regret"]
        sel_score = 0.55 * f15_acc + 0.45 * val_agree["overall"]["top1_agree"] - 0.15 * f15_reg

        promoted = sel_score > best_score
        if promoted:
            best_score = sel_score
            best_epoch = ep
            best_val_agree = val_agree
            torch.save(
                {
                    "architecture": student.architecture,
                    "model_kwargs": student.model_kwargs,
                    "state_dict": {k: v.detach().cpu() for k, v in student.state_dict().items()},
                    "meta": {
                        "stage": stage,
                        "best_epoch": ep,
                        "teacher_path": str(args.teacher),
                        "teacher_model_id": teacher_meta.get("model_id", ""),
                        "val_agreement": val_agree,
                    },
                },
                best_pt_path,
            )

        rec = {
            "epoch": ep,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
            "train_loss": avg_loss,
            "val_agreement": val_agree,
            "sel_score": round(sel_score, 5),
            "promoted": promoted,
            "elapsed_s": round(time.perf_counter() - t_ep, 2),
        }
        history.append(rec)
        print(
            f"[distill] ep={ep:02d}/{epochs} loss={avg_loss['total']:.4f} "
            f"(kl05={avg_loss['kl_05']:.4f} mrg={avg_loss['margin']:.4f} adv={avg_loss['adv']:.4f}) "
            f"val_top1={val_agree['overall']['top1_agree']*100:.2f}% "
            f"f15_20={f15_acc*100:.2f}% shop={val_agree['SHOP']['top1_agree']*100:.2f}% "
            f"page={val_agree['PAGE']['top1_agree']*100:.2f}% "
            f"regret={val_agree['overall']['mean_q_regret']:.4f} "
            f"{'*BEST*' if promoted else ''} ({rec['elapsed_s']:.1f}s)",
            flush=True,
        )

    # 4. Reload best checkpoint, evaluate rollout parity on DEV_SEED, and export pure-NumPy .npz
    best_saved = torch.load(best_pt_path, map_location="cpu", weights_only=True)
    student.load_state_dict(best_saved["state_dict"], strict=True)
    student.to(device).eval()

    rollout_parity = evaluate_rollout_parity(
        teacher,
        student,
        rules,
        stage=stage,
        val_seed=int(args.val_seed),
        n_games=int(args.val_rollout_games),
        batch_size=min(32, max(1, int(args.val_rollout_games))),
    )
    print(f"[distill] Rollout parity (DEV_SEED={args.val_seed}): {rollout_parity}", flush=True)

    model_id = str(args.model_id).strip() or f"stella_tiny_rollout_{stage}"
    npz_path = run_dir / "best_tiny.npz"
    export_meta = export_tiny_to_npz(
        best_pt_path,
        npz_path,
        model_id=model_id,
        metadata={
            "stage": stage,
            "teacher_model_id": teacher_meta.get("model_id", Path(args.teacher).stem),
            "best_epoch": best_epoch,
            "val_agreement": best_val_agree,
            "rollout_parity": rollout_parity,
        },
    )

    # Sanity-verify exported .npz loads cleanly in pure-NumPy and (when built) C++17 NativeTinyNNModel
    np_pol = BatchedTinyRolloutPolicy.load(npz_path)
    native_loaded = False
    if is_native_sim_available():
        with NativeTinyNNModel.load(npz_path, precision="fp32", num_threads=2) as nat_pol:
            native_loaded = nat_pol.cond_state_dim == np_pol.cond_state_dim

    summary = {
        "stage": stage,
        "model_id": model_id,
        "teacher": str(args.teacher),
        "param_count": student.param_count,
        "npz_path": str(npz_path),
        "npz_bytes": export_meta["npz_bytes"],
        "npz_sha256": export_meta["npz_sha256"],
        "native_loaded": native_loaded,
        "train_collection": train_col_stats,
        "val_collection": val_col_stats,
        "best_epoch": best_epoch,
        "best_val_agreement": best_val_agree,
        "rollout_parity": rollout_parity,
        "history": history,
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[distill] Exported {npz_path} ({export_meta['npz_bytes'] / 1024 / 1024:.2f} MB, "
        f"sha256={export_meta['npz_sha256'][:16]}..., native_loaded={native_loaded})",
        flush=True,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Distill 0.55M RolloutTinyNet from frozen v2/v4 teacher")
    p.add_argument("--teacher", type=Path, required=True, help="Frozen teacher .npz or .pt checkpoint")
    p.add_argument("--stage", type=str, default="universal_v4", help="universal_v4 or light_dust_v4")
    p.add_argument("--run-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "runs" / "distill_tiny_v4")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--compute-dtype", choices=("auto", "float16", "float32"), default="auto")
    p.add_argument("--model-id", type=str, default="")

    # Collection
    p.add_argument("--target-states", type=int, default=250000)
    p.add_argument("--n-games", type=int, default=0, help="If >0, collect exact N episodes instead of target-states")
    p.add_argument("--sim-batch", type=int, default=128)
    p.add_argument("--explore-eps", type=float, default=0.08)
    p.add_argument("--train-seed", type=int, default=DEFAULT_TRAIN_SEED)
    p.add_argument("--val-seed", type=int, default=DEV_SEED)
    p.add_argument("--val-states-games", type=int, default=48)
    p.add_argument("--val-rollout-games", type=int, default=64)
    p.add_argument("--use-fast-cpp", action=argparse.BooleanOptionalAction, default=True)

    # Architecture
    p.add_argument("--root-dim", type=int, default=DEFAULT_TINY_ROOT_DIM)
    p.add_argument("--root-hidden", type=int, default=DEFAULT_TINY_ROOT_HIDDEN)
    p.add_argument("--root-blocks", type=int, default=DEFAULT_TINY_ROOT_BLOCKS)
    p.add_argument("--act-dim", type=int, default=DEFAULT_TINY_ACT_DIM)
    p.add_argument("--act-hidden", type=int, default=DEFAULT_TINY_ACT_HIDDEN)
    p.add_argument("--act-blocks", type=int, default=DEFAULT_TINY_ACT_BLOCKS)
    p.add_argument("--has-aux-head", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--aux-hidden", type=int, default=DEFAULT_TINY_AUX_HIDDEN)

    # Optimization
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--min-lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--w-kl-05", type=float, default=0.60)
    p.add_argument("--w-kl-10", type=float, default=0.40)
    p.add_argument("--w-margin", type=float, default=1.0)
    p.add_argument("--w-adv", type=float, default=0.50)
    p.add_argument("--w-aux-v", type=float, default=0.05)
    p.add_argument("--w-aux-prob", type=float, default=0.25)
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    return distill_tiny(args)


if __name__ == "__main__":
    main()
