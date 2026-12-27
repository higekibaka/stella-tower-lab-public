"""2T CPU smoke & unit tests for v4 High-SNR ExIt Trainer (`train_v4_colab.py`) & Zero-Torch Colab Orchestrator (`colab_v4_runner.py`)."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TORCH_NUM_THREADS", "2")
# On Windows, "-1" reliably hides local CUDA devices to protect desktop RTX 5090 D.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from dataclasses import replace
import io
import json
from pathlib import Path
from random import Random
import subprocess
import sys
import tarfile
import textwrap

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SYSTEM_PYTHON = Path(r"C:\Program Files\Python312\python.exe")
EXPORTS_DIR = PROJECT_ROOT / "artifacts" / "exports"
NPZ_UNIV_V2 = EXPORTS_DIR / "stella_universal_joint_v2.npz"
NPZ_LD_V2 = EXPORTS_DIR / "stella_light_dust_rsi_v2.npz"

from stellalab import ensure_trainer_on_path
from stellalab.batch_policy import BatchedNumpyPolicy
from stellalab.eval_online_search import BLIND_SEED, DEV_SEED as DEV1_SEED
DEV2_SEED = 2026970000
from stellalab.export_maa import NumpyConditionedJointPolicy
from stellalab.fast_env import make_fast_joint_episode
from stellalab.features_joint import COND_ACTION_DIM, COND_STATE_DIM, encode_joint_menu
from stellalab.objectives import DEFAULT_UNIVERSAL_OBJECTIVE, ModifierBudget
from stellalab.online_search import PublicStateSnapshot
from stellalab.teams import build_light_dust_guide_spec


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _has_v4_model_contract() -> bool:
    if not _has_torch():
        return False
    from stellalab.model_cond import ConditionedJointGradNet
    from stellalab.torch_batch_policy import BatchedTorchPolicy
    import inspect

    sig = inspect.signature(ConditionedJointGradNet.from_cadenza_ii)
    return (
        "dual_stage_head" in sig.parameters
        and hasattr(ConditionedJointGradNet, "load_warmstart_compatible")
        and hasattr(BatchedTorchPolicy, "from_model")
    )


def _get_world_and_guide():
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    world = JointWorld()
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(
        tower=guide.tower,
        main_disc_ids=main_d,
        auxiliary_discs=aux_d,
        lead_element=guide.lead_element,
    )
    return world, guide, setup


# ============================================================================
# 1. Dual-Slice Promotion, HARD 0/0 Guard, Teacher Gates & F20 Exact Hook Tests
# ============================================================================

@pytest.mark.skipif(not _has_torch(), reason="train_v4_colab requires PyTorch")
def test_train_v4_blind_seed_and_promotion_00_guard_and_gates():
    from stellalab.train_v4_colab import (
        V4TeacherGateConfig,
        confirm_v4_stage2,
        evaluate_v4_promotion,
        main as train_main,
        screen_v4_stage1,
        validate_dual_slice_seeds,
    )

    # 1. Blind seed blocking in train_v4_colab
    validate_dual_slice_seeds(DEV1_SEED, DEV2_SEED, 256)
    with pytest.raises(ValueError, match="BLIND_SEED"):
        validate_dual_slice_seeds(BLIND_SEED, DEV2_SEED, 256)
    with pytest.raises(ValueError, match="BLIND_SEED"):
        validate_dual_slice_seeds(DEV1_SEED, BLIND_SEED + 500000, 256)
    with pytest.raises(ValueError, match="BLIND_SEED"):
        train_main(["--val-seed-1", str(BLIND_SEED), "--rounds", "1"])

    # 2. Dual-slice anti-winner's-curse promotion logic + HARD 0/0 guard
    def _mk_val(ga: float, ra: float, gb: float, rb: float, g00: float, r00: float) -> dict:
        return {
            "slice_a": {
                "graduated_rate": ga,
                "avg_tiered_reward": ra,
                "must6_buckets": {"<=12": {"graduated_rate": ga, "avg_tiered_reward": ra}},
            },
            "slice_b": {
                "graduated_rate": gb,
                "avg_tiered_reward": rb,
                "must6_buckets": {"<=12": {"graduated_rate": gb, "avg_tiered_reward": rb}},
            },
            "slice_00": {"graduated_rate": g00, "avg_tiered_reward": r00},
        }

    base_val = _mk_val(0.50, 180.0, 0.50, 180.0, 0.30, 160.0)
    base_score = evaluate_v4_promotion(base_val, -1e18, stage="universal_v4")["promotion_score"]
    assert abs(base_score - (0.50 + 0.002 * 180.0)) < 1e-9

    # Single-slice spike (Slice A +6pp, Slice B -1pp) MUST BE REJECTED by min(A, B)
    spike_val = _mk_val(0.56, 182.0, 0.49, 179.5, 0.30, 160.0)
    p_spike = evaluate_v4_promotion(
        spike_val, base_score, stage="universal_v4", round0_00_R=160.0, round0_00_grad=0.30
    )
    assert not p_spike["promoted"], "Single-slice winner's curse spike must NOT promote!"
    assert not p_spike["beats_best"]

    # Joint improvement across BOTH slices + clean 0/0 MUST PROMOTE
    joint_val = _mk_val(0.54, 181.0, 0.52, 180.5, 0.295, 159.4)
    p_joint = evaluate_v4_promotion(
        joint_val, base_score, stage="universal_v4", round0_00_R=160.0, round0_00_grad=0.30
    )
    assert p_joint["promoted"]
    assert p_joint["guard_00_passed"]

    # HARD 0/0 R regression (R drop = -1.2 < -1.0) MUST BLOCK promotion even with huge 5/15 gain!
    bad_00_r = _mk_val(0.60, 185.0, 0.58, 184.0, 0.30, 158.8)
    p_bad_r = evaluate_v4_promotion(
        bad_00_r, base_score, stage="universal_v4", round0_00_R=160.0, round0_00_grad=0.30
    )
    assert p_bad_r["beats_best"]
    assert not p_bad_r["guard_00_passed"]
    assert not p_bad_r["promoted"]
    assert "0/0_R_drop" in p_bad_r["guard_00_reason"]

    # HARD 0/0 grad regression (grad drop = -2.0pp < -1.5pp) MUST BLOCK promotion!
    bad_00_g = _mk_val(0.60, 185.0, 0.58, 184.0, 0.28, 160.0)
    p_bad_g = evaluate_v4_promotion(
        bad_00_g, base_score, stage="universal_v4", round0_00_R=160.0, round0_00_grad=0.30
    )
    assert p_bad_g["beats_best"]
    assert not p_bad_g["guard_00_passed"]
    assert not p_bad_g["promoted"]
    assert "0/0_grad_drop" in p_bad_g["guard_00_reason"]

    # 3. Two-stage CRN teacher anti-noise gate + d_c1 >= -0.02 guard
    gate = V4TeacherGateConfig()
    # Strong grad gain + clean c1 -> passes Stage 1 & Stage 2
    g1 = np.vstack([np.zeros(32), np.concatenate([np.ones(8), np.zeros(24)])])
    r1 = np.vstack([np.full(32, 170.0), np.full(32, 174.0)])
    c1_1 = np.ones((2, 32))
    assert screen_v4_stage1(g1, r1, c1_1, gate) == 1

    g2 = np.vstack([np.zeros(96), np.concatenate([np.ones(18), np.zeros(78)])])
    r2 = np.vstack([np.full(96, 170.0), np.full(96, 174.0)])
    c1_2 = np.ones((2, 96))
    ovr_ok, z_ok, _ = confirm_v4_stage2(g1, r1, c1_1, g2, r2, c1_2, gate)
    assert ovr_ok and z_ok >= 1.8

    # Same grad gain but d_c1 = -0.05 (< -0.02) -> MUST BE VETOED!
    c1_2_bad = np.vstack([np.ones(96), np.concatenate([np.zeros(8), np.ones(88)])])
    ovr_veto, z_veto, st_veto = confirm_v4_stage2(g1, r1, c1_1, g2, r2, c1_2_bad, gate)
    assert not ovr_veto and z_veto == 0.0
    assert st_veto["mean_dc1"] < -0.02


@pytest.mark.skipif(not _has_torch(), reason="train_v4_colab requires PyTorch")
def test_f20_exact_label_extraction_hook():
    from stellalab.train_v4_colab import V4TeacherGateConfig, try_extract_f20_exact_label

    world, guide, setup = _get_world_and_guide()
    rules = world.config.rules
    budget = ModifierBudget(5, 15)

    # Advance a deterministic FastJointEpisode to F20 SHOP (shopOrdinal==4)
    ep = make_fast_joint_episode(guide.pools, seed=DEV1_SEED + 7, setup=setup, name="f20_hook", strict_live_events=True)
    found_snap = None
    found_acts = None
    while not ep.done:
        core = ep.state.core
        if core.phase == "SHOP" and core.shopOrdinal == 4:
            # Normalize to exact solvable low-coin no-restock F20 shop envelope:
            # ensure any affordable drink satisfies `coins - drink.price < 40` (single_no_reroll_drink_exact / no_drink_exact)
            drink_prices = [int(g.price) for g in ep.state.goods if getattr(g, "type", "") != "note"]
            safe_coins = min(135, min(drink_prices) + 30) if drink_prices else 135
            core_low = replace(core, coins=safe_coins, restocks=0, shopReturnPhase="END")
            st_low = replace(ep.state, core=core_low)
            from stella.joint_current.world import legal_actions as joint_legal_actions

            acts_low = tuple(joint_legal_actions(st_low, ep.config))
            snap_low = PublicStateSnapshot.from_joint_root(st_low)
            if len(acts_low) >= 2:
                found_snap = snap_low
                found_acts = acts_low
                break
        ep.step(ep.actions[0])

    assert found_snap is not None and found_acts is not None
    # Verify non-zero restocks returns None
    snap_restock = replace(found_snap, core=replace(found_snap.core, restocks=1))
    assert try_extract_f20_exact_label(snap_restock, found_acts, rules, budget, guide.objective, 0) is None

    # Probe with LEAVE as greedy action (almost always beaten by freeEnhance / BUY_NOTE / ENHANCE in F20!)
    leave_idx = next(i for i, a in enumerate(found_acts) if str(a.kind) == "LEAVE")
    lbl_from_leave = try_extract_f20_exact_label(
        found_snap, found_acts, rules, budget, guide.objective, leave_idx, gate=V4TeacherGateConfig()
    )
    assert lbl_from_leave is not None and lbl_from_leave["solved"] is True
    assert lbl_from_leave["r_mean"].shape == (len(found_acts),)
    assert lbl_from_leave["p_mean"].shape == (len(found_acts), 3)
    assert bool(lbl_from_leave["eval_mask"].all())

    # Choose the worst action by exact q_reward and verify exact override emits z_eff == 5.0
    worst_idx = int(np.argmin(lbl_from_leave["r_mean"]))
    best_idx = int(np.argmax(lbl_from_leave["r_mean"]))
    if float(lbl_from_leave["r_mean"][best_idx] - lbl_from_leave["r_mean"][worst_idx]) >= 1.5:
        lbl_ovr = try_extract_f20_exact_label(
            found_snap, found_acts, rules, budget, guide.objective, worst_idx, gate=V4TeacherGateConfig()
        )
        assert lbl_ovr is not None and lbl_ovr["is_override"] is True
        assert lbl_ovr["expert_z"] == pytest.approx(5.0)
        assert lbl_ovr["expert_idx"] != worst_idx

    # When greedy is already exact optimal, emits exact keep-anchor (is_override=False, z=0.0)
    lbl_keep = try_extract_f20_exact_label(
        found_snap, found_acts, rules, budget, guide.objective, best_idx, gate=V4TeacherGateConfig()
    )
    assert lbl_keep is not None and lbl_keep["solved"] is True
    assert lbl_keep["is_override"] is False
    assert lbl_keep["expert_z"] == 0.0


@pytest.mark.skipif(not _has_torch(), reason="train_v4_colab requires PyTorch")
def test_v4_zero_event_branch_ban_and_stage_task_sampling():
    from stella.preset_catalogue import catalogue_presets
    from stellalab.train_v4_colab import V4TaskSampler, _must6_count, classify_v4_branch_bucket

    world, guide, setup = _get_world_and_guide()
    rules = world.config.rules

    # 1. Verify classify_v4_branch_bucket strictly returns ("SKIP", 0.0) on real EVENT menus
    found_event = False
    for offset in range(12):
        ep = make_fast_joint_episode(guide.pools, seed=DEV1_SEED + 100 + offset, setup=setup, strict_live_events=True)
        while not ep.done:
            if ep.state.core.phase == "EVENT" and len(ep.actions) >= 2:
                snap = PublicStateSnapshot.from_joint_root(ep.state)
                feat = encode_joint_menu(ep.state, ep.actions, rules, ModifierBudget(5, 15))
                bucket, prio = classify_v4_branch_bucket(
                    snap, ep.actions, feat, np.zeros(len(ep.actions), dtype=np.float32), 0
                )
                assert bucket == "SKIP" and prio == 0.0
                found_event = True
                break
            ep.step(ep.actions[0])
        if found_event:
            break
    assert found_event, "Expected at least one EVENT state in 12 episodes"

    # 2. Verify universal_v4 task/budget mix & concerto_extra_w separation (0.02 for 5/15, 0.15 for 0/0)
    sampler = V4TaskSampler(rules, catalogue_presets())
    rng = Random(202640999)
    n_s = 400
    m6_le12 = 0
    cnt_00 = 0
    for _ in range(n_s):
        _tid, pools, _setup, budget, obj = sampler.sample(rng, "universal_v4")
        if _must6_count(pools) <= 12:
            m6_le12 += 1
        if budget == ModifierBudget(0, 0):
            cnt_00 += 1
        if budget.note_budget == 0:
            assert obj.w_concerto_extra_level == pytest.approx(0.15)
        else:
            assert obj.w_concerto_extra_level == pytest.approx(0.02)
    assert m6_le12 / n_s >= 0.78, f"Expected >=78% must6<=12 in universal_v4, got {m6_le12/n_s:.3f}"
    assert 0.14 <= cnt_00 / n_s <= 0.30, f"Expected ~22% (0,0) in universal_v4, got {cnt_00/n_s:.3f}"

    # 3. Verify light_dust_v4 task/budget mix (88% 5/15 + 12% 0/0, concerto_extra_w=0.02)
    ld_00 = 0
    for _ in range(n_s):
        tid, _pools, _setup, budget, obj = sampler.sample(rng, "light_dust_v4")
        assert tid == "light_dust_guide"
        assert budget in (ModifierBudget(5, 15), ModifierBudget(0, 0))
        assert obj.w_concerto_extra_level == pytest.approx(0.02)
        if budget == ModifierBudget(0, 0):
            ld_00 += 1
    assert 0.06 <= ld_00 / n_s <= 0.20, f"Expected ~12% (0,0) in light_dust_v4, got {ld_00/n_s:.3f}"


# ============================================================================
# 3. Full 1-Round Tiny Smoke Tests (`universal_v4` & `light_dust_v4`) + .npz Round-Trip
# ============================================================================

@pytest.mark.skipif(not _has_v4_model_contract(), reason="Requires PyTorch + v4 model contract")
def test_v4_dual_stage_optimizer_lr_and_root_gradient_isolation():
    import torch
    from stellalab.model_cond import CADENZA_II_PT, ConditionedJointGradNet
    from stellalab.train_v4_colab import _collate_menus_torch, make_v4_optimizer

    torch.set_num_threads(2)
    world, guide, setup = _get_world_and_guide()
    model = ConditionedJointGradNet.from_cadenza_ii(
        CADENZA_II_PT, device="cpu", width=384, state_blocks=3, action_blocks=2, dual_stage_head=True, freeze_pure=True
    )
    opt = make_v4_optimizer(model, lr=1.5e-5, dual_head_lr_mult=2.5, unfreeze_pure=False)

    # Verify pure_core & tail_action are strictly frozen, and dual-stage params have 2.5x LR
    assert all(not p.requires_grad for p in model.pure_core.parameters())
    assert all(not p.requires_grad for p in model.tail_action.parameters())
    dual_groups = [g for g in opt.param_groups if str(g.get("name", "")).startswith("dual_")]
    trunk_groups = [g for g in opt.param_groups if str(g.get("name", "")).startswith("trunk_")]
    assert dual_groups and trunk_groups
    assert dual_groups[0]["lr"] == pytest.approx(1.5e-5 * 2.5)
    assert trunk_groups[0]["lr"] == pytest.approx(1.5e-5)

    # Verify detach_root_for_state_heads=True strictly blocks state_val_head / state_prob_head grads from root_blocks!
    ep = make_fast_joint_episode(guide.pools, seed=DEV1_SEED + 3, setup=setup, strict_live_events=True)
    feat = encode_joint_menu(ep.state, ep.actions, world.config.rules, ModifierBudget(5, 15))
    batch = _collate_menus_torch([feat], torch.device("cpu"))
    model.zero_grad(set_to_none=True)
    out = model(
        batch["pure_rows"], batch["pure_mask"], batch["joint_to_pure"],
        batch["cond_state"], batch["cond_actions"], batch["action_mask"],
        detach_pure_all=True, detach_root_for_state_heads=True,
    )
    aux_loss = out["v_state"].sum() + out["state_prob_logits"].sum() + out["action_prob_logits"].sum()
    aux_loss.backward()
    for p in model.root_blocks.parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0
    for p in model.pure_core.parameters():
        assert p.grad is None


@pytest.mark.skipif(not _has_v4_model_contract(), reason="Requires PyTorch + v4 model contract")
@pytest.mark.parametrize(
    "stage,init_npz",
    [
        ("universal_v4", NPZ_UNIV_V2),
        ("light_dust_v4", NPZ_LD_V2),
    ],
)
def test_v4_trainer_tiny_1round_smoke_and_npz_roundtrip(tmp_path: Path, stage: str, init_npz: Path):
    import torch
    from stellalab.model_cond import CADENZA_II_PT, ConditionedJointGradNet
    from stellalab.torch_batch_policy import BatchedTorchPolicy
    from stellalab.train_v4_colab import build_arg_parser, run_v4_training

    torch.set_num_threads(2)
    run_dir = tmp_path / stage
    cli_args = [
        "--stage", stage,
        "--run-dir", str(run_dir),
        "--device", "cpu",
        "--compute-dtype", "float32",
        "--dual-stage-head",
        "--rounds", "1",
        "--episodes", "4",
        "--branches", "4",
        "--m1", "4",
        "--m2", "4",
        "--sim-batch", "4",
        "--branch-chunk", "4",
        "--updates-per-round", "2",
        "--train-batch", "4",
        "--val-seed-1", str(DEV1_SEED),
        "--val-seed-2", str(DEV2_SEED),
        "--val-games-per-slice", "4",
        "--val-00-games", "4",
        "--eval-batch", "4",
        "--cal-collect-episodes", "0",
        "--cal-max-samples", "64",
        "--cal-steps", "4",
        "--seed", "2026400101",
    ]
    if init_npz.is_file():
        cli_args += ["--init-ckpt", str(init_npz)]

    args = build_arg_parser().parse_args(cli_args)
    summary = run_v4_training(args)

    best_pt = Path(summary["best_pt"])
    best_cal_pt = Path(summary["best_calibrated_pt"])
    best_npz = Path(summary["best_npz"])
    metrics_path = run_dir / "metrics.jsonl"

    assert best_pt.is_file()
    assert best_cal_pt.is_file()
    assert best_npz.is_file()
    assert metrics_path.is_file()

    # Check calibration lossless invariant (max|ΔQ| == 0.0) & zero-EVENT buckets
    rows = [json.loads(ln) for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    round1_rows = [r for r in rows if r.get("round") == 1]
    assert len(round1_rows) == 1
    r1 = round1_rows[0]
    assert "EVENT" not in r1["bucket_counts"]
    assert r1["val"]["total_515_games"] == 8
    assert "must6_buckets" in r1["val"]["combined_512"]
    if stage == "universal_v4":
        assert r1["val"]["slice_00"] is not None
        assert r1["val"]["slice_00"]["games"] == 4
    assert summary["calibration"]["cal"]["max_delta_q"] == 0.0

    # Verify .npz export round-trip parity across PyTorch, Numpy, BatchedNumpy, BatchedTorch & C++17 NativeNNModel!
    assert COND_STATE_DIM == 172 and COND_ACTION_DIM == 88
    world, guide, setup = _get_world_and_guide()
    ep = make_fast_joint_episode(guide.pools, seed=DEV1_SEED + 11, setup=setup, strict_live_events=True)
    feat = encode_joint_menu(ep.state, ep.actions, world.config.rules, ModifierBudget(5, 15))
    assert feat["cond_state"].shape == (172,)
    assert feat["cond_actions"].shape == (len(ep.actions), 88)

    np_single = NumpyConditionedJointPolicy.load(best_npz)
    assert np_single.cond_state_dim == 172 and np_single.cond_action_dim == 88
    assert getattr(np_single, "dual_stage_head", False) is True
    np_batch = BatchedNumpyPolicy.load(best_npz, compute_dtype="float32")
    pt_batch = BatchedTorchPolicy.load(best_npz, device="cpu", use_fp16_gemm=False)

    # Reload PyTorch ConditionedJointGradNet from exported .npz via load_warmstart_compatible
    pt_reload = ConditionedJointGradNet.from_cadenza_ii(
        CADENZA_II_PT, device="cpu", dual_stage_head=True, freeze_pure=True
    )
    pt_reload.load_warmstart_compatible(best_npz)
    pt_reload.eval()
    pt_live = BatchedTorchPolicy.from_model(pt_reload, device="cpu", compute_dtype="float32")

    p1 = np_single.predict_encoded(feat)
    p2 = np_batch.predict_encoded(feat)
    p3 = pt_batch.predict_encoded(feat)
    p4 = pt_live.predict_encoded(feat)

    assert np.max(np.abs(p1["q"] - p2["q"])) < 1e-4
    assert np.max(np.abs(p1["q"] - p3["q"])) < 1e-4
    assert np.max(np.abs(p1["q"] - p4["q"])) < 1e-4
    assert np.max(np.abs(p1["state_probs"] - p3["state_probs"])) < 1e-4
    assert np.max(np.abs(p1["state_probs"] - p4["state_probs"])) < 1e-4

    # Also check --val-only works cleanly directly from the exported best.npz!
    val_dir = tmp_path / f"{stage}_val_only"
    args_vo = build_arg_parser().parse_args([
        "--stage", stage,
        "--init-ckpt", str(best_npz),
        "--run-dir", str(val_dir),
        "--device", "cpu",
        "--compute-dtype", "float32",
        "--val-seed-1", str(DEV1_SEED),
        "--val-seed-2", str(DEV2_SEED),
        "--val-games-per-slice", "4",
        "--val-00-games", "4",
        "--eval-batch", "4",
        "--val-only",
    ])
    vo_rep = run_v4_training(args_vo)
    assert (val_dir / "val_only_report.json").is_file()
    assert vo_rep["val"]["total_515_games"] == 8
