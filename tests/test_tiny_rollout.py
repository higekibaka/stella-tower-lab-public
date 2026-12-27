"""Unit, parity, 2-ply, mini-distillation, zero-torch & 4T CPU speedup tests for 0.55M Rollout Tiny-Net."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TORCH_NUM_THREADS", "2")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import textwrap
import time

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SYSTEM_PYTHON = Path(r"C:\Program Files\Python312\python.exe")
EXPORTS_DIR = PROJECT_ROOT / "artifacts" / "exports"
V2_LD_NPZ = EXPORTS_DIR / "stella_light_dust_rsi_v2.npz"
V2_UNIV_NPZ = EXPORTS_DIR / "stella_universal_joint_v2.npz"
DEV_SEED = 2026970000
BLIND_SEED = 2026880000

from stellalab import ensure_trainer_on_path, native_sim
from stellalab.batch_policy import BatchedNumpyPolicy
from stellalab.fast_env import make_fast_joint_episode
from stellalab.native_sim import NativeBatchSim, NativeNNModel, NativeTinyNNModel
from stellalab.objectives import DEFAULT_UNIVERSAL_OBJECTIVE, ModifierBudget
from stellalab.online_search import (
    NativeRolloutBackend,
    OnlineZGatedSearcher,
    PublicStateSnapshot,
    SEARCH_PRESETS,
    make_search_preset,
)
from stellalab.teams import build_light_dust_guide_spec
from stellalab.tiny_rollout import (
    BatchedTinyRolloutPolicy,
    PURE_ACTION_DIM,
    PURE_STATE_DIM,
    count_tiny_params,
    export_tiny_to_npz,
)


def _has_torch() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("torch") is not None
    except Exception:
        return False


def _ensure_native_sim() -> None:
    if not native_sim.is_native_sim_available():
        pytest.skip("stella_sim_native not built; run scripts/build_native.py first")
    assert hasattr(native_sim._get_lib(), "stella_tiny_nn_create"), "Missing tiny NN C ABI symbols"


def _make_random_tiny_params(
    *,
    seed: int = 12345,
    cond_state_dim: int = 172,
    cond_action_dim: int = 88,
    root_dim: int = 192,
    root_hidden: int = 256,
    root_blocks: int = 2,
    act_dim: int = 160,
    act_hidden: int = 256,
    act_blocks: int = 1,
    has_aux_head: bool = True,
    aux_hidden: int = 64,
) -> tuple[dict[str, np.ndarray], dict]:
    """Generate deterministic non-zero randomized Tiny-Net weights with ZERO torch dependency."""
    rng = np.random.default_rng(seed)

    def _w(out_d: int, in_d: int, scale: float = 0.08) -> np.ndarray:
        return (rng.standard_normal((out_d, in_d)) * scale).astype(np.float32)

    def _b(d: int, scale: float = 0.05) -> np.ndarray:
        return (rng.standard_normal((d,)) * scale).astype(np.float32)

    p: dict[str, np.ndarray] = {
        "root_in.weight": _w(root_dim, PURE_STATE_DIM + cond_state_dim, 0.04),
        "root_in.bias": _b(root_dim),
    }
    for i in range(root_blocks):
        p[f"root_blocks.{i}.norm.weight"] = (1.0 + _b(root_dim, 0.1)).astype(np.float32)
        p[f"root_blocks.{i}.norm.bias"] = _b(root_dim, 0.05)
        p[f"root_blocks.{i}.film.weight"] = _w(root_dim * 2, 4, 0.15)
        p[f"root_blocks.{i}.film.bias"] = _b(root_dim * 2, 0.05)
        p[f"root_blocks.{i}.fc1.weight"] = _w(root_hidden, root_dim, 0.07)
        p[f"root_blocks.{i}.fc1.bias"] = _b(root_hidden)
        p[f"root_blocks.{i}.fc2.weight"] = _w(root_dim, root_hidden, 0.07)
        p[f"root_blocks.{i}.fc2.bias"] = _b(root_dim)
    p["root_norm.weight"] = (1.0 + _b(root_dim, 0.1)).astype(np.float32)
    p["root_norm.bias"] = _b(root_dim, 0.05)

    p["act_in.weight"] = _w(act_dim, root_dim + PURE_ACTION_DIM + 1 + cond_action_dim, 0.05)
    p["act_in.bias"] = _b(act_dim)
    for i in range(act_blocks):
        p[f"act_blocks.{i}.norm.weight"] = (1.0 + _b(act_dim, 0.1)).astype(np.float32)
        p[f"act_blocks.{i}.norm.bias"] = _b(act_dim, 0.05)
        p[f"act_blocks.{i}.film.weight"] = _w(act_dim * 2, 4, 0.15)
        p[f"act_blocks.{i}.film.bias"] = _b(act_dim * 2, 0.05)
        p[f"act_blocks.{i}.fc1.weight"] = _w(act_hidden, act_dim, 0.07)
        p[f"act_blocks.{i}.fc1.bias"] = _b(act_hidden)
        p[f"act_blocks.{i}.fc2.weight"] = _w(act_dim, act_hidden, 0.07)
        p[f"act_blocks.{i}.fc2.bias"] = _b(act_dim)
    p["act_norm.weight"] = (1.0 + _b(act_dim, 0.1)).astype(np.float32)
    p["act_norm.bias"] = _b(act_dim, 0.05)
    p["q_out.weight"] = _w(1, act_dim, 0.25)
    p["q_out.bias"] = _b(1, 0.1)

    if has_aux_head:
        p["aux_head.0.weight"] = _w(aux_hidden, root_dim, 0.08)
        p["aux_head.0.bias"] = _b(aux_hidden)
        p["aux_head.2.weight"] = _w(4, aux_hidden, 0.20)
        p["aux_head.2.bias"] = np.array([175.0, 0.2, 0.3, 1.5], dtype=np.float32)

    meta = {
        "model_kwargs": {
            "pure_state_dim": PURE_STATE_DIM,
            "pure_action_dim": PURE_ACTION_DIM,
            "cond_state_dim": cond_state_dim,
            "cond_action_dim": cond_action_dim,
            "root_dim": root_dim,
            "root_hidden": root_hidden,
            "root_blocks": root_blocks,
            "act_dim": act_dim,
            "act_hidden": act_hidden,
            "act_blocks": act_blocks,
            "has_aux_head": has_aux_head,
            "aux_hidden": aux_hidden,
        }
    }
    return p, meta


def _collect_real_172_88_menus(n_menus: int = 36) -> dict[str, np.ndarray]:
    """Collect diverse real 172/88 menus (PAGE/ENHANCE_PAGE/SHOP/EVENT including joint_to_pure == -1 BUY_NOTE)."""
    _ensure_native_sim()
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    rules = JointWorld().config.rules
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)

    p_list, cs_list, ca_list, j2p_list, p_cnts, a_cnts = [], [], [], [], [], []
    # Mix budgets (5/15 and 0/0) so FiLM receives non-constant cond4 too!
    for b_idx, budget in enumerate((ModifierBudget(5, 15), ModifierBudget(0, 0))):
        with NativeBatchSim.create_episodes(
            guide.pools, setup, rules, [DEV_SEED + 300 + b_idx * 10 + i for i in range(4)], budget=budget
        ) as sim:
            step_k = 0
            target = (n_menus // 2) * (b_idx + 1)
            while len(cs_list) < target:
                ai = sim.active_indices()
                if len(ai) == 0:
                    break
                enc = sim.batch_encode_menus(ai)
                st = sim.status()
                for bi, ei in enumerate(ai):
                    if step_k % 4 == 0 or st["phases"][ei] == 8 or st["floors"][ei] >= 19:
                        p0, p1 = int(enc["pure_offsets"][bi]), int(enc["pure_offsets"][bi + 1])
                        a0, a1 = int(enc["act_offsets"][bi]), int(enc["act_offsets"][bi + 1])
                        p_list.append(enc["pure_rows"][p0:p1].copy())
                        cs_list.append(enc["cond_state"][bi].copy())
                        ca_list.append(enc["cond_actions"][a0:a1].copy())
                        j2p_list.append(enc["joint_to_pure"][a0:a1].copy())
                        p_cnts.append(p1 - p0)
                        a_cnts.append(a1 - a0)
                        if len(cs_list) >= target:
                            break
                sim.batch_step(np.zeros(len(ai), dtype=np.int32), ai)
                step_k += 1

    B = len(cs_list)
    pure_off = np.zeros(B + 1, dtype=np.int32)
    act_off = np.zeros(B + 1, dtype=np.int32)
    for k in range(B):
        pure_off[k + 1] = pure_off[k] + p_cnts[k]
        act_off[k + 1] = act_off[k] + a_cnts[k]

    j2p_all = np.ascontiguousarray(np.concatenate(j2p_list, axis=0), dtype=np.int64)
    assert bool((j2p_all == -1).any()), "Expected at least one SHOP BUY_NOTE action with joint_to_pure == -1"
    return {
        "pure_rows": np.ascontiguousarray(np.concatenate(p_list, axis=0), dtype=np.float32),
        "pure_offsets": pure_off,
        "cond_state": np.ascontiguousarray(np.stack(cs_list, axis=0), dtype=np.float32),
        "cond_actions": np.ascontiguousarray(np.concatenate(ca_list, axis=0), dtype=np.float32),
        "joint_to_pure": j2p_all,
        "act_offsets": act_off,
    }


# ============================================================================
# 1. Architecture Param Count & Zero-Torch Import Discipline
# ============================================================================

def test_tiny_param_count_and_zero_torch_imports(tmp_path: Path):
    """Verify ~0.55M param budget (~2.2 MB FP32) and strict zero-torch imports in subprocesses."""
    n_with_aux = count_tiny_params(cond_state_dim=172, cond_action_dim=88, has_aux_head=True)
    n_no_aux = count_tiny_params(cond_state_dim=172, cond_action_dim=88, has_aux_head=False)
    assert 520_000 <= n_with_aux <= 570_000, f"Unexpected tiny param count with aux: {n_with_aux}"
    assert 500_000 <= n_no_aux <= 560_000, f"Unexpected tiny param count without aux: {n_no_aux}"

    # Verify export_tiny_to_npz from pure numpy dict works with zero torch
    params, meta = _make_random_tiny_params(seed=42)
    npz_path = tmp_path / "tiny_rand.npz"
    exp_meta = export_tiny_to_npz(params, npz_path, model_id="tiny_rand_test")
    assert exp_meta["param_count"] == n_with_aux
    assert npz_path.is_file() and npz_path.stat().st_size < 2_500_000

    # Verify `"torch" not in sys.modules` in BOTH current interpreter AND System Py3.12!
    pythons = [Path(sys.executable)]
    if SYSTEM_PYTHON.is_file() and SYSTEM_PYTHON.resolve() != Path(sys.executable).resolve():
        pythons.append(SYSTEM_PYTHON)

    check_code = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(PROJECT_ROOT)!r})
        import stellalab.tiny_rollout as tr
        import stellalab.native_sim as ns
        import stellalab.online_search as osrch
        pol = tr.BatchedTinyRolloutPolicy.load({str(npz_path)!r})
        assert pol.param_count == {n_with_aux}
        assert "torch" not in sys.modules, "Non-torch modules MUST NOT import torch!"
        print("ZERO_TORCH_STRICT_OK")
        """
    )
    for py_exe in pythons:
        proc = subprocess.run([str(py_exe), "-c", check_code], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Zero-torch check failed under {py_exe}:\n{proc.stdout}\n{proc.stderr}"
        assert "ZERO_TORCH_STRICT_OK" in proc.stdout


# ============================================================================
# 2. PyTorch <-> Pure NumPy <-> C++17 FP32/F16C Parity (< 1e-4, 100% Argmax)
# ============================================================================

def test_tiny_numpy_cpp_and_torch_parity(tmp_path: Path):
    """Verify exact <1e-4 parity & 100% argmax match across PyTorch, pure NumPy, and C++17 FP32/F16C."""
    _ensure_native_sim()
    menus = _collect_real_172_88_menus(36)
    B = len(menus["act_offsets"]) - 1

    for has_aux, cs_dim, ca_dim in ((True, 172, 88), (False, 172, 88), (True, 160, 80)):
        params, meta = _make_random_tiny_params(
            seed=1000 + cs_dim + (1 if has_aux else 0),
            cond_state_dim=cs_dim,
            cond_action_dim=ca_dim,
            has_aux_head=has_aux,
        )
        npz_path = tmp_path / f"tiny_{cs_dim}_{ca_dim}_{int(has_aux)}.npz"
        export_tiny_to_npz(params, npz_path, model_id="parity_test")

        np_pol = BatchedTinyRolloutPolicy.load(npz_path)
        np_full = np_pol.predict_batch(
            menus["pure_rows"], menus["pure_offsets"], menus["cond_state"],
            menus["cond_actions"], menus["joint_to_pure"], menus["act_offsets"],
            rollout_only=False,
        )
        np_ro = np_pol.predict_batch(
            menus["pure_rows"], menus["pure_offsets"], menus["cond_state"],
            menus["cond_actions"], menus["joint_to_pure"], menus["act_offsets"],
            rollout_only=True,
        )
        np_sv = np_pol.predict_state_value_batch(
            menus["pure_rows"], menus["pure_offsets"], menus["cond_state"], need_probs=True
        )
        assert np.array_equal(np_full["chosen"], np_ro["chosen"])

        # C++17 FP32 and F16C parity
        for prec in ("fp32", "f16c"):
            with NativeTinyNNModel.load(npz_path, precision=prec, num_threads=2) as cpp_pol:
                c_full = cpp_pol.predict_batch(
                    menus["pure_rows"], menus["pure_offsets"], menus["cond_state"],
                    menus["cond_actions"], menus["joint_to_pure"], menus["act_offsets"],
                    rollout_only=False,
                )
                c_ro = cpp_pol.predict_batch(
                    menus["pure_rows"], menus["pure_offsets"], menus["cond_state"],
                    menus["cond_actions"], menus["joint_to_pure"], menus["act_offsets"],
                    rollout_only=True,
                )
                c_sv = cpp_pol.predict_state_value_batch(
                    menus["pure_rows"], menus["pure_offsets"], menus["cond_state"], need_probs=True
                )
                assert np.array_equal(c_full["chosen"], c_ro["chosen"])

                if prec == "fp32":
                    max_dq = float(np.max(np.abs(c_full["q"] - np_full["q"])))
                    assert max_dq < 1e-4, f"C++ FP32 vs NumPy max|dQ|={max_dq} >= 1e-4"
                    assert np.allclose(c_full["adv_delta"], np_full["adv_delta"], rtol=1e-5, atol=1e-4)
                    assert np.allclose(c_full["v_state"], np_full["v_state"], rtol=1e-5, atol=1e-4)
                    assert np.allclose(c_full["state_probs"], np_full["state_probs"], rtol=1e-5, atol=1e-4)
                    assert np.allclose(c_ro["scores"], np_ro["scores"], rtol=1e-5, atol=1e-4)
                    assert np.allclose(c_sv["v_state"], np_sv["v_state"], rtol=1e-5, atol=1e-4)
                    assert np.allclose(c_sv["state_probs"], np_sv["state_probs"], rtol=1e-5, atol=1e-4)
                    for b in range(B):
                        a0, a1 = int(menus["act_offsets"][b]), int(menus["act_offsets"][b + 1])
                        qs = np_ro["scores"][a0:a1]
                        if len(qs) > 1:
                            s_qs = np.sort(qs)
                            if float(s_qs[-1] - s_qs[-2]) > 1e-4:
                                assert int(c_ro["chosen"][b]) == int(np_ro["chosen"][b]), (
                                    f"FP32 non-tie argmax mismatch at menu {b}: gap={s_qs[-1]-s_qs[-2]}"
                                )
                            regret = float(qs[int(np_ro["chosen"][b])] - qs[int(c_ro["chosen"][b])])
                            assert regret <= 1e-4, f"FP32 menu {b} regret={regret}"
                else:
                    # F16C: tiny FP16 rounding tolerance + 100% argmax match on non-ties
                    assert float(np.max(np.abs(c_ro["scores"] - np_ro["scores"]))) < 5e-3
                    for b in range(B):
                        a0, a1 = int(menus["act_offsets"][b]), int(menus["act_offsets"][b + 1])
                        qs = np_ro["scores"][a0:a1]
                        if len(qs) > 1:
                            s_qs = np.sort(qs)
                            if float(s_qs[-1] - s_qs[-2]) > 5e-3:
                                assert int(c_ro["chosen"][b]) == int(np_ro["chosen"][b])

        # PyTorch parity (when torch is installed)
        if _has_torch():
            import torch
            from stellalab.tiny_rollout import RolloutTinyNet

            net = RolloutTinyNet(
                cond_state_dim=cs_dim,
                cond_action_dim=ca_dim,
                has_aux_head=has_aux,
            )
            net.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in params.items()}, strict=True)
            net.eval()
            with torch.no_grad():
                pt_full = net(
                    torch.from_numpy(menus["pure_rows"]),
                    torch.from_numpy(menus["pure_offsets"]),
                    torch.from_numpy(menus["cond_state"]),
                    torch.from_numpy(menus["cond_actions"]),
                    torch.from_numpy(menus["joint_to_pure"]),
                    torch.from_numpy(menus["act_offsets"]),
                    rollout_only=False,
                )
                pt_chosen = net.choose_actions_batch(
                    menus["pure_rows"], menus["pure_offsets"], menus["cond_state"],
                    menus["cond_actions"], menus["joint_to_pure"], menus["act_offsets"],
                )
            max_dq_pt = float(np.max(np.abs(pt_full["q"].numpy() - np_full["q"])))
            assert max_dq_pt < 1e-4, f"PyTorch vs NumPy max|dQ|={max_dq_pt} >= 1e-4"
            assert np.allclose(pt_full["v_state"].numpy(), np_full["v_state"], rtol=1e-5, atol=1e-4)
            assert np.allclose(pt_full["state_probs"].numpy(), np_full["state_probs"], rtol=1e-5, atol=1e-4)
            for b in range(B):
                a0, a1 = int(menus["act_offsets"][b]), int(menus["act_offsets"][b + 1])
                qs = np_ro["scores"][a0:a1]
                if len(qs) > 1:
                    s_qs = np.sort(qs)
                    if float(s_qs[-1] - s_qs[-2]) > 1e-4:
                        assert int(pt_chosen[b]) == int(np_ro["chosen"][b])
                    regret = float(qs[int(np_ro["chosen"][b])] - qs[int(pt_chosen[b])])
                    assert regret <= 1e-4


# ============================================================================
# 3. `rollout_to_end_tiny_fused` 0.0e+00 Equivalence + Truncation + Timeout
# ============================================================================

def test_rollout_to_end_tiny_fused_exact_equivalence(tmp_path: Path):
    """Verify C++17 `rollout_to_end_tiny_fused` matches Python BatchedTinyRolloutPolicy loop with 0.0e+00 delta."""
    _ensure_native_sim()
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    rules = JointWorld().config.rules
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
    budget = ModifierBudget(5, 15)

    params, _ = _make_random_tiny_params(seed=2026)
    npz_path = tmp_path / "tiny_roll_eq.npz"
    export_tiny_to_npz(params, npz_path)
    np_pol = BatchedTinyRolloutPolicy.load(npz_path)

    ep0 = make_fast_joint_episode(guide.pools, seed=DEV_SEED + 15, setup=setup)
    while ep0.state.core.floor < 14 and not ep0.done:
        ep0.step(ep0.actions[0])

    with NativeTinyNNModel.load(npz_path, precision="fp32", num_threads=2) as tiny_fp32:
        with NativeBatchSim.spawn_from_public_state(
            ep0.state, setup, rules, DEFAULT_UNIVERSAL_OBJECTIVE, budget, num_particles=16, crn_seed=DEV_SEED + 500
        ) as base16:
            # Python reference rollout loop
            with base16.clone_batch(1) as sim_ref:
                while True:
                    ai = sim_ref.active_indices()
                    if len(ai) == 0:
                        break
                    enc = sim_ref.batch_encode_menus(ai)
                    ch = np_pol.choose_actions_batch(
                        enc["pure_rows"], enc["pure_offsets"], enc["cond_state"],
                        enc["cond_actions"], enc["joint_to_pure"], enc["act_offsets"],
                    )
                    sim_ref.batch_step(ch, ai)
                ev_ref = sim_ref.batch_terminal_eval()

            # C++17 fused tiny rollout
            with base16.clone_batch(1) as sim_fused:
                res = sim_fused.rollout_to_end_tiny_fused(tiny_fp32, num_threads=2)
                assert bool(np.all(res["done_mask"]))
                assert res["completed_envs"] == 16
                assert not res["timed_out"]
                ev_f = res["terminal_eval"]
                max_dr = float(np.max(np.abs(ev_f["reward"] - ev_ref["reward"])))
                assert max_dr == 0.0, f"Expected 0.0e+00 terminal reward delta, got {max_dr}"
                assert np.array_equal(ev_f["graduated"], ev_ref["graduated"])
                assert np.array_equal(ev_f["all_must6_maxed"], ev_ref["all_must6_maxed"])
                assert np.array_equal(ev_f["all_concerto_lv1"], ev_ref["all_concerto_lv1"])

            # Truncated depth + leaf aux head parity
            with base16.clone_batch(1) as sim_trunc:
                res_t = sim_trunc.rollout_to_end_tiny_fused(
                    tiny_fp32, max_steps=4, num_threads=2, return_leaf_val=True
                )
                assert not res_t["timed_out"]
                unfinished = np.where(~res_t["done_mask"])[0].astype(np.int32)
                assert len(unfinished) > 0
                enc_rem = sim_trunc.batch_encode_menus(unfinished)
                sv_check = tiny_fp32.predict_state_value_batch(
                    enc_rem["pure_rows"], enc_rem["pure_offsets"], enc_rem["cond_state"], need_probs=True
                )
                assert np.allclose(res_t["leaf_v_state"][unfinished], sv_check["v_state"], rtol=1e-5, atol=1e-4)
                assert np.allclose(res_t["leaf_state_probs"][unfinished], sv_check["state_probs"], rtol=1e-5, atol=1e-4)

            # Wall-clock deadline guard
            with base16.clone_batch(1) as sim_to:
                res_to = sim_to.rollout_to_end_tiny_fused(
                    tiny_fp32, max_steps=200, deadline_ms=0.001, num_threads=2, return_leaf_val=True
                )
                assert res_to["timed_out"] is True
                assert res_to["steps_run"] <= 1


# ============================================================================
# 4. 4T CPU Speedup Benchmark: 0.55M Tiny-Net vs Full 8.9M (F19_SHOP & F20_SHOP B=64)
# ============================================================================

def test_4t_cpu_speedup_benchmark_f19_f20_shop_b64(tmp_path: Path):
    """Measure real 4T CPU rollout latency of C++17 Tiny-Net (FP32 & F16C) vs full 8.9M NativeNNModel."""
    _ensure_native_sim()
    if not V2_LD_NPZ.is_file():
        pytest.skip(f"Missing baseline 8.9M checkpoint: {V2_LD_NPZ}")
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    rules = JointWorld().config.rules
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
    budget = ModifierBudget(5, 15)

    # Locate real F19_SHOP and F20_SHOP public snapshots via full policy
    full_pol = BatchedNumpyPolicy.load(V2_LD_NPZ)
    ep = make_fast_joint_episode(guide.pools, seed=DEV_SEED + 3, setup=setup, strict_live_events=True)
    snap_f19 = None
    snap_f20 = None
    while not ep.done:
        core = ep.state.core
        if core.phase == "SHOP" and core.floor == 19 and snap_f19 is None:
            snap_f19 = ep.state
        if core.phase == "SHOP" and core.floor == 20 and snap_f20 is None:
            snap_f20 = ep.state
            break
        if len(ep.actions) == 1:
            ep.step(ep.actions[0])
        else:
            from stellalab.features_joint import encode_joint_menu
            feat = encode_joint_menu(ep.state, ep.actions, rules, budget, use_fast_cpp=True)
            pred = full_pol.predict_encoded(feat)
            ep.step(ep.actions[int(np.argmax(pred["q"]))])
    assert snap_f19 is not None and snap_f20 is not None

    params, _ = _make_random_tiny_params(seed=9999)
    tiny_npz = tmp_path / "tiny_bench.npz"
    export_tiny_to_npz(params, tiny_npz)

    def _bench(base_sim: NativeBatchSim, runner_fn, reps: int = 3) -> tuple[float, float]:
        # Warmup
        with base_sim.clone_batch(1) as w:
            runner_fn(w)
        times = []
        steps = []
        for _ in range(reps):
            with base_sim.clone_batch(1) as s:
                t0 = time.perf_counter()
                res = runner_fn(s)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                assert bool(np.all(res["done_mask"]))
                times.append(dt_ms)
                steps.append(int(res["nn_forwards"]))
        times.sort()
        return float(times[len(times) // 2]), float(np.mean(steps))

    with (
        NativeNNModel.load(V2_LD_NPZ, precision="fp32", num_threads=4) as full_fp32,
        NativeTinyNNModel.load(tiny_npz, precision="fp32", num_threads=4) as tiny_fp32,
        NativeTinyNNModel.load(tiny_npz, precision="f16c", num_threads=4) as tiny_f16c,
    ):
        for label, snap in (("F19_SHOP", snap_f19), ("F20_SHOP", snap_f20)):
            with NativeBatchSim.spawn_from_public_state(
                snap, setup, rules, DEFAULT_UNIVERSAL_OBJECTIVE, budget, num_particles=64, crn_seed=DEV_SEED + 700
            ) as base64:
                ms_full, fwd_full = _bench(base64, lambda s: s.rollout_to_end_fused(full_fp32, num_threads=4))
                ms_t32, fwd_t32 = _bench(base64, lambda s: s.rollout_to_end_tiny_fused(tiny_fp32, num_threads=4))
                ms_t16, fwd_t16 = _bench(base64, lambda s: s.rollout_to_end_tiny_fused(tiny_f16c, num_threads=4))

                per_fwd_full = ms_full / max(fwd_full, 1.0)
                per_fwd_t32 = ms_t32 / max(fwd_t32, 1.0)
                per_fwd_t16 = ms_t16 / max(fwd_t16, 1.0)
                spd_wall_32 = ms_full / max(ms_t32, 1e-6)
                spd_fwd_32 = per_fwd_full / max(per_fwd_t32, 1e-6)
                spd_fwd_16 = per_fwd_full / max(per_fwd_t16, 1e-6)
                print(
                    f"\n[4T CPU B=64 {label}] full_8.9M_fp32={ms_full:.2f}ms ({fwd_full:.0f} fwds, {per_fwd_full*1000:.1f}us/fwd) | "
                    f"tiny_0.55M_fp32={ms_t32:.2f}ms ({fwd_t32:.0f} fwds, {per_fwd_t32*1000:.1f}us/fwd, "
                    f"wall={spd_wall_32:.2f}x, per_fwd={spd_fwd_32:.2f}x) | "
                    f"tiny_0.55M_f16c={ms_t16:.2f}ms ({fwd_t16:.0f} fwds, {per_fwd_t16*1000:.1f}us/fwd, per_fwd={spd_fwd_16:.2f}x)"
                )
                min_spd = 4.0 if os.environ.get("STELLA_STRICT_BENCH", "").strip() == "1" else 2.0
                assert spd_fwd_32 >= min_spd, f"Expected >={min_spd:.1f}x per-forward speedup on {label}, got {spd_fwd_32:.2f}x"


# ============================================================================
# 5. End-to-End CPU Zero-Clairvoyance `v4_tiny_2ply_500ms` + `use_f20_exact=True`
# ============================================================================

def test_online_search_v4_tiny_presets_and_2ply_smoke(tmp_path: Path):
    """Verify all 3 v4_tiny_* presets + end-to-end CPU zero-clairvoyance 2-ply on 2 DEV games."""
    _ensure_native_sim()
    if not V2_LD_NPZ.is_file():
        pytest.skip(f"Missing full policy checkpoint: {V2_LD_NPZ}")
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    for name in ("v4_tiny_500ms", "v4_tiny_2ply_500ms", "v4_tiny_2ply_afk_2000ms"):
        assert name in SEARCH_PRESETS
        cfg = make_search_preset(name, num_threads=2)
        assert cfg.trigger.min_floor == 19
        assert "EVENT" not in cfg.trigger.enabled_phases
        assert cfg.force_include_lv0_must6 is True
        assert cfg.allow_timeout_override is False
        assert cfg.use_f20_exact is True

    cfg_1ply = make_search_preset("v4_tiny_500ms", num_threads=2)
    assert not cfg_1ply.two_ply_enabled
    assert cfg_1ply.floor_schedule == ((19, 19, 3, 32, 64), (20, 20, 3, 32, 96))

    cfg_2ply = make_search_preset("v4_tiny_2ply_500ms", num_threads=2)
    assert cfg_2ply.two_ply_enabled
    assert (cfg_2ply.top_k, cfg_2ply.two_ply_m_outer, cfg_2ply.two_ply_k2, cfg_2ply.two_ply_m_inner) == (3, 24, 2, 12)
    assert cfg_2ply.budget_ms == 500.0

    cfg_afk = make_search_preset("v4_tiny_2ply_afk_2000ms", num_threads=2)
    assert cfg_afk.two_ply_enabled
    assert (cfg_afk.top_k, cfg_afk.two_ply_m_outer, cfg_afk.two_ply_k2, cfg_afk.two_ply_m_inner) == (3, 32, 2, 16)
    assert cfg_afk.budget_ms == 2000.0

    # End-to-end 2 DEV games with root=8.9M, rollout=0.55M Tiny-Net, preset=v4_tiny_2ply_500ms + use_f20_exact=True
    rules = JointWorld().config.rules
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
    budget = ModifierBudget(5, 15)

    full_pol = BatchedNumpyPolicy.load(V2_LD_NPZ)
    tiny_params, _ = _make_random_tiny_params(seed=7777)
    tiny_npz = tmp_path / "tiny_2ply_smoke.npz"
    export_tiny_to_npz(tiny_params, tiny_npz)
    tiny_pol = BatchedTinyRolloutPolicy.load(tiny_npz)

    backend = NativeRolloutBackend(rules=rules, nn_precision="fp32", num_threads=2, use_fused_rollout=True)
    # Use a wider Q-gap for smoke test so 2-ply definitely triggers at least once across 2 DEV games!
    smoke_cfg = make_search_preset("v4_tiny_2ply_500ms", num_threads=2, use_f20_exact=True)
    from dataclasses import replace as dc_replace
    smoke_cfg = dc_replace(
        smoke_cfg,
        trigger=dc_replace(
            smoke_cfg.trigger,
            max_q_gap=2.0,
            max_q_gap_by_phase={"PAGE": 2.0, "SHOP": 2.0, "ENHANCE_PAGE": 2.0},
        ),
    )
    searcher = OnlineZGatedSearcher(full_pol, backend, smoke_cfg, rollout_tiny_policy=tiny_pol)

    two_ply_triggered = 0
    f20_exact_triggered = 0
    try:
        for gi in range(2):
            ep = make_fast_joint_episode(guide.pools, seed=DEV_SEED + 40 + gi, setup=setup, strict_live_events=True)
            while not ep.done:
                if len(ep.actions) == 1:
                    ep.step(ep.actions[0])
                    continue
                snap = PublicStateSnapshot.from_joint_root(ep.state)
                dec = searcher.decide(snap, ep.actions, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
                assert 0 <= dec.action_index < len(ep.actions)
                if dec.search_triggered:
                    if dec.trigger_reason.startswith("f20_exact:"):
                        f20_exact_triggered += 1
                    else:
                        assert int(snap.core.floor) >= 19
                        assert str(snap.core.phase) != "EVENT"
                        assert dec.stage1_particles == 24 and dec.stage2_particles == 12
                        assert dec.elapsed_ms < 1500.0
                        two_ply_triggered += 1
                ep.step(ep.actions[dec.action_index])
            assert ep.done
        assert two_ply_triggered >= 1, "Expected 2-ply to trigger at least once in 2 DEV games"
        # Verify NativeRolloutBackend auto-loaded NativeTinyNNModel
        assert backend._owned_tiny_nn_model is not None

        # Verify strict allow_timeout_override=False under impossibly tight 0.01ms deadline
        ep_to = make_fast_joint_episode(guide.pools, seed=DEV_SEED + 42, setup=setup, strict_live_events=True)
        while not ep_to.done and not (ep_to.state.core.floor >= 19 and ep_to.state.core.phase in ("PAGE", "SHOP") and len(ep_to.actions) >= 2):
            ep_to.step(ep_to.actions[0])
        if not ep_to.done:
            tight_cfg = dc_replace(smoke_cfg, budget_ms=1.0, safety_margin_ms=0.999, use_f20_exact=False)
            s_tight = OnlineZGatedSearcher(full_pol, backend, tight_cfg, rollout_tiny_policy=tiny_pol)
            d_to = s_tight.decide(PublicStateSnapshot.from_joint_root(ep_to.state), ep_to.actions, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
            assert not d_to.override_applied
            assert d_to.action_index == d_to.base_action_index
    finally:
        backend.close_nn()


# ============================================================================
# 6. Mini Distillation Smoke (optional PyTorch)
# ============================================================================


@pytest.mark.skipif(not _has_torch(), reason="distill_tiny_v4 requires PyTorch")
def test_distill_tiny_v4_mini_smoke_and_cpp_load(tmp_path: Path):
    """End-to-end 2T CPU mini distillation (N_games=4, epochs=2) -> export .npz -> load in C++17."""
    _ensure_native_sim()
    if not V2_LD_NPZ.is_file():
        pytest.skip(f"Missing frozen teacher checkpoint: {V2_LD_NPZ}")

    from stellalab.distill_tiny_v4 import main as distill_main, validate_distill_seeds

    with pytest.raises(ValueError, match="BLIND_SEED"):
        validate_distill_seeds(BLIND_SEED, DEV_SEED)
    with pytest.raises(ValueError, match="BLIND_SEED"):
        distill_main(["--teacher", str(V2_LD_NPZ), "--val-seed", str(BLIND_SEED)])

    run_dir = tmp_path / "mini_distill_run"
    summary = distill_main([
        "--teacher", str(V2_LD_NPZ),
        "--stage", "light_dust_v4",
        "--run-dir", str(run_dir),
        "--device", "cpu",
        "--compute-dtype", "float32",
        "--n-games", "4",
        "--sim-batch", "4",
        "--val-states-games", "2",
        "--val-rollout-games", "2",
        "--epochs", "2",
        "--batch-size", "32",
        "--train-seed", "2026300000",
        "--val-seed", str(DEV_SEED),
    ])

    npz_path = run_dir / "best_tiny.npz"
    metrics_path = run_dir / "metrics.json"
    assert npz_path.is_file()
    assert metrics_path.is_file()
    assert summary["native_loaded"] is True
    assert summary["train_collection"]["num_states"] >= 40
    assert summary["best_val_agreement"]["overall"]["count"] > 0
    assert summary["rollout_parity"]["n_games"] == 2

    # Load exported .npz in BOTH pure NumPy and C++17 NativeTinyNNModel and verify parity
    np_pol = BatchedTinyRolloutPolicy.load(npz_path)
    menus = _collect_real_172_88_menus(12)
    with NativeTinyNNModel.load(npz_path, precision="fp32", num_threads=2) as cpp_pol:
        o_np = np_pol.predict_batch(
            menus["pure_rows"], menus["pure_offsets"], menus["cond_state"],
            menus["cond_actions"], menus["joint_to_pure"], menus["act_offsets"],
            rollout_only=False,
        )
        o_cpp = cpp_pol.predict_batch(
            menus["pure_rows"], menus["pure_offsets"], menus["cond_state"],
            menus["cond_actions"], menus["joint_to_pure"], menus["act_offsets"],
            rollout_only=False,
        )
        assert float(np.max(np.abs(o_cpp["q"] - o_np["q"]))) < 1e-4
        for b in range(len(menus["act_offsets"]) - 1):
            a0, a1 = int(menus["act_offsets"][b]), int(menus["act_offsets"][b + 1])
            qs = o_np["q"][a0:a1]
            if len(qs) > 1 and float(np.sort(qs)[-1] - np.sort(qs)[-2]) > 1e-4:
                assert int(o_cpp["chosen"][b]) == int(o_np["chosen"][b])
