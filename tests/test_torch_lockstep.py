"""Local 2T CPU tests for absorbed CUDA Lockstep core (torch_batch_policy, gpu_search, eval_gpu_probe, colab_probe_runner)."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TORCH_NUM_THREADS", "2")
# On Windows, empty string unsets the env var; "-1" reliably hides local CUDA devices.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from dataclasses import replace
import io
from pathlib import Path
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
NPZ_LD = PROJECT_ROOT / "artifacts" / "exports" / "stella_light_dust_rsi_v2.npz"

from stellalab import ensure_trainer_on_path
from stellalab.batch_policy import BatchedNumpyPolicy, collate_encoded_menus
from stellalab.eval_gpu_probe import (
    classify_override_floor_set,
    collect_real_menus,
    compute_floor_and_set_attribution,
    compute_h2h_summary,
    compute_must6_buckets,
    enrich_suite_h2h_reports,
    mcnemar_exact_p,
    render_probe_markdown,
)
from stellalab.eval_online_search import build_eval_suites
from stellalab.fast_env import make_fast_joint_episode
from stellalab.gpu_search import (
    BLIND_SEED,
    DEFAULT_GPU_SEARCH_PHASES,
    DEV_SEED,
    FullM128Config,
    TorchFullTowerSearcher,
    TwoPlyMCTSConfig,
    TwoPlyZeroClairvoyanceSearcher,
    WAVE2_ARM_PRESETS,
    assert_dev_seed_only,
    find_lv0_must6_action_indices,
    find_lv0_must6_from_inspect,
    guard_seed_base,
    make_gpu_arm_config,
    run_full_m128_lockstep_shard,
)
from stellalab.native_sim import EnvInspectC, is_native_sim_available
from stellalab.objectives import ModifierBudget, evaluate_terminal_state
from stellalab.online_search import PublicStateSnapshot, ZGateConfig


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _get_rules():
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    return JointWorld().config.rules


# ============================================================================
# 1. Blind-Seed Firewall Tests
# ============================================================================

def test_blind_seed_firewall():
    guard_seed_base(DEV_SEED)
    assert_dev_seed_only(DEV_SEED)

    for bad_seed in (
        BLIND_SEED,
        BLIND_SEED - 59999,
        BLIND_SEED + 59999,
        BLIND_SEED + 500000,
        BLIND_SEED + 500000 - 1000,
        BLIND_SEED + 500000 + 59999,
    ):
        with pytest.raises(ValueError, match="BLIND_SEED"):
            guard_seed_base(bad_seed)
        with pytest.raises(ValueError, match="BLIND_SEED"):
            assert_dev_seed_only(bad_seed)

    # Explicit unlock allows blind final eval
    guard_seed_base(BLIND_SEED, unlock_blind=True)
    guard_seed_base(BLIND_SEED + 500000, unlock_blind=True)

    # CLI entrypoints block BLIND_SEED before doing any work
    from stellalab import eval_gpu_probe

    with pytest.raises(ValueError, match="BLIND_SEED"):
        eval_gpu_probe.main(["--seed-base", str(BLIND_SEED), "--games", "1"])


# ============================================================================
# 2. No-EVENT Enforcement & GPU Search Presets
# ============================================================================

def test_no_event_enforcement_and_wave2_presets():
    assert DEFAULT_GPU_SEARCH_PHASES == ("PAGE", "ENHANCE_PAGE", "SHOP")
    assert "EVENT" not in DEFAULT_GPU_SEARCH_PHASES

    # Attempting to re-enable EVENT must raise ValueError
    with pytest.raises(ValueError, match="EVENT"):
        FullM128Config(enabled_phases=("PAGE", "ENHANCE_PAGE", "SHOP", "EVENT"))
    with pytest.raises(ValueError, match="EVENT"):
        TwoPlyMCTSConfig(enabled_phases=("SHOP", "EVENT"))

    # Verify all GPU search presets
    assert make_gpu_arm_config("base") is None

    c_v31 = make_gpu_arm_config("v31_f19_20_500ms")
    assert isinstance(c_v31, FullM128Config)
    assert c_v31.enabled_phases == ("PAGE", "ENHANCE_PAGE", "SHOP")
    assert c_v31.min_floor == 19 and c_v31.max_floor == 20
    assert c_v31.floor_schedule == ((19, 19, 2, 16, 16), (20, 20, 3, 16, 32))
    assert c_v31.force_include_lv0_must6 is True
    assert c_v31.fixed_zgate is not None and c_v31.fixed_zgate.z_g_thresh == pytest.approx(1.65)

    c_afk = make_gpu_arm_config("v31_afk_2000ms")
    assert isinstance(c_afk, FullM128Config)
    assert c_afk.enabled_phases == ("PAGE", "ENHANCE_PAGE", "SHOP")
    assert c_afk.min_floor == 19 and c_afk.max_floor == 20
    assert c_afk.floor_schedule == ((19, 19, 3, 32, 32), (20, 20, 3, 32, 64))
    assert c_afk.force_include_lv0_must6 is True
    assert c_afk.budget_ms == pytest.approx(2000.0)

    c_full = make_gpu_arm_config("full_m128_no_event")
    assert isinstance(c_full, FullM128Config)
    assert c_full.enabled_phases == ("PAGE", "ENHANCE_PAGE", "SHOP")
    assert c_full.min_floor == 1 and c_full.max_floor == 20
    assert c_full.m1 == 32 and c_full.m2 == 96
    assert c_full.force_include_lv0_must6 is True
    assert c_full.fixed_zgate is None
    assert c_full.min_dc1_guard == pytest.approx(-0.02)

    c_2ply_19 = make_gpu_arm_config("2ply_f19_20")
    assert isinstance(c_2ply_19, TwoPlyMCTSConfig)
    assert c_2ply_19.enabled_phases == ("PAGE", "ENHANCE_PAGE", "SHOP")
    assert c_2ply_19.min_floor == 19 and c_2ply_19.max_floor == 20
    assert (c_2ply_19.k1, c_2ply_19.m_outer, c_2ply_19.k2, c_2ply_19.m_inner) == (3, 32, 2, 16)
    assert c_2ply_19.inner_q_gap == pytest.approx(0.22)
    assert c_2ply_19.force_include_lv0_must6 is True

    c_2ply_17 = make_gpu_arm_config("2ply_f19_20", two_ply_min_floor=17)
    assert isinstance(c_2ply_17, TwoPlyMCTSConfig)
    assert c_2ply_17.min_floor == 17

    # Runtime check: EVENT snapshot is never triggered even with zero q_gap
    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim
    from stellalab.teams import build_light_dust_guide_spec
    from stella.note_rules import NoteSetup

    rules = _get_rules()
    spec = build_light_dust_guide_spec()
    core_ev = replace(sim.initial_from_pools(spec.pools), phase="EVENT", floor=19, eventId=105)
    setup = NoteSetup(tower=spec.tower, main_disc_ids=spec.loadout_variants[0][0], auxiliary_discs=(), lead_element=spec.lead_element)
    snap_ev = PublicStateSnapshot(core=core_ev, notes=(0,) * 13, setup=setup, original_pools=spec.pools)
    acts = (sim.Action("EVENT_OPTION", index=10501), sim.Action("EVENT_OPTION", index=10502))
    feat = {"cond_actions": np.zeros((2, 80), dtype=np.float32)}
    q = np.array([1.0, 1.0], dtype=np.float32)

    s_full = TorchFullTowerSearcher(None, None, rules, c_full)  # type: ignore[arg-type]
    trig, reason = s_full._check_trigger(snap_ev, acts, feat, q, [0, 1])
    assert trig is False and reason == "event_disabled"

    if is_native_sim_available():
        s_2ply = TwoPlyZeroClairvoyanceSearcher(None, None, rules, c_2ply_19)  # type: ignore[arg-type]
        trig2, reason2 = s_2ply._check_root_trigger(snap_ev, acts, feat, q, [0, 1])
        assert trig2 is False and reason2 == "event_disabled"


# ============================================================================
# 3. Lv0-Must6 Force-Include Safeguard Tests
# ============================================================================

def test_lv0_must6_force_include_root_and_inspect():
    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim
    from stella.note_rules import NoteSetup
    from stellalab.teams import build_light_dust_guide_spec

    rules = _get_rules()
    spec = build_light_dust_guide_spec()
    setup = NoteSetup(tower=spec.tower, main_disc_ids=spec.loadout_variants[0][0], auxiliary_discs=(), lead_element=spec.lead_element)

    # Synthetic Run #5 F19 c=1685 scenario:
    # slot 1: held must6 5->6 (is_new=0, role=1, qual=1, target=6, old=5, new=6, idx=0) -> Q = -1.24 (greedy pick)
    # slot 2: unacquired Lv0 must6 0->1 (is_new=1, role=1, qual=1, target=6, old=0, new=1, idx=1) -> Q = -2.39 (gap=1.15!)
    # slot 3: common filler 0->1 (is_new=1, role=1, qual=2, target=0, old=0, new=1, idx=2) -> Q = -1.90
    offer = (
        (0, 1, 1, 6, 5, 6, 0),
        (1, 1, 1, 6, 0, 1, 1),
        (1, 1, 2, 0, 0, 1, 2),
    )
    core_f19 = replace(sim.initial_from_pools(spec.pools), phase="PAGE", floor=19, coins=1685, offer=offer)
    snap_f19 = PublicStateSnapshot(core=core_f19, notes=(0,) * 13, setup=setup, original_pools=spec.pools)
    actions = (
        sim.Action("SELECT", index=1),
        sim.Action("SELECT", index=2),
        sim.Action("SELECT", index=3),
        sim.Action("REROLL", price=40),
    )
    feat = {"cond_actions": np.zeros((4, 80), dtype=np.float32)}
    # Wide Q gap (0.66 to 2nd, 1.15 to Lv0-must6 slot 2) exceeding PAGE trigger gap 0.40 & max_candidate_q_gap 0.50
    q_wide = np.array([-1.24, -2.39, -1.90, -2.50], dtype=np.float32)
    distinct_wide = [0, 2, 1, 3]

    assert find_lv0_must6_action_indices(snap_f19, actions) == (1,)

    # All presets MUST trigger "lv0_must6_offer" and force-include index 1 despite gap=1.15 > 0.50 & top_k=2
    for arm_name in ("v31_f19_20_500ms", "v31_afk_2000ms", "full_m128_no_event"):
        cfg = make_gpu_arm_config(arm_name)
        assert isinstance(cfg, FullM128Config)
        srch = TorchFullTowerSearcher(None, None, rules, cfg)  # type: ignore[arg-type]
        trig, reason = srch._check_trigger(snap_f19, actions, feat, q_wide, distinct_wide)
        assert trig is True and reason == "lv0_must6_offer", (arm_name, trig, reason)
        eff_k, _, _ = srch._resolve_budget(19)
        cands = srch._select_candidates(q_wide, distinct_wide, top_k=eff_k, snapshot=snap_f19, actions=actions)
        assert 0 in cands and 1 in cands, (arm_name, cands)

    # Even when top_k=2 is already full (slot 3 close at Q=-1.40), Lv0-must6 slot 2 (index 1) MUST still be appended!
    q_full_k = np.array([-1.24, -2.39, -1.40, -2.50], dtype=np.float32)
    cfg_v31 = make_gpu_arm_config("v31_f19_20_500ms")
    assert isinstance(cfg_v31, FullM128Config)
    s_v31 = TorchFullTowerSearcher(None, None, rules, cfg_v31)  # type: ignore[arg-type]
    cands_extra = s_v31._select_candidates(q_full_k, [0, 2, 1, 3], top_k=2, snapshot=snap_f19, actions=actions)
    assert cands_extra == (0, 2, 1)

    # Respects min_floor=19 boundary (floor=18 filtered out for v31_f19_20_500ms)
    snap_f18 = PublicStateSnapshot(core=replace(core_f19, floor=18), notes=(0,) * 13, setup=setup, original_pools=spec.pools)
    trig18, reason18 = s_v31._check_trigger(snap_f18, actions, feat, q_wide, distinct_wide)
    assert trig18 is False and reason18 == "floor_filtered:18"

    # Disabling force_include_lv0_must6 restores Q-gap filtering & candidate pruning
    cfg_off = make_gpu_arm_config("v31_f19_20_500ms", force_include_lv0_must6=False)
    assert isinstance(cfg_off, FullM128Config)
    s_off = TorchFullTowerSearcher(None, None, rules, cfg_off)  # type: ignore[arg-type]
    trig_off, _ = s_off._check_trigger(snap_f19, actions, feat, q_wide, distinct_wide)
    assert trig_off is False
    cands_off = s_off._select_candidates(q_wide, distinct_wide, top_k=2, snapshot=snap_f19, actions=actions)
    assert 1 not in cands_off

    # TwoPlyZeroClairvoyanceSearcher root & C++ EnvInspectC inner detection
    if is_native_sim_available():
        cfg_2p = make_gpu_arm_config("2ply_f19_20")
        assert isinstance(cfg_2p, TwoPlyMCTSConfig)
        s_2p = TwoPlyZeroClairvoyanceSearcher(None, None, rules, cfg_2p)  # type: ignore[arg-type]
        trig2p, reason2p = s_2p._check_root_trigger(snap_f19, actions, feat, q_wide, distinct_wide)
        assert trig2p is True and reason2p == "lv0_must6_offer"
        cands2p = s_2p._select_root_cands(q_wide, distinct_wide, snapshot=snap_f19, actions=actions)
        assert 0 in cands2p and 1 in cands2p

    ins = EnvInspectC()
    ins.pub.phase = 5  # PHASE_PAGE
    ins.pub.offer_count = 3
    for si, row in enumerate(offer):
        for j, val in enumerate(row):
            ins.pub.offer_rows[si * 7 + j] = int(val)
    ins.act_count = 4
    # actions: (kind, index, price, type, sid)
    for ai, (k, idx) in enumerate(((0, 1), (0, 2), (0, 3), (1, 0))):
        ins.actions[ai * 5 + 0] = k
        ins.actions[ai * 5 + 1] = idx
    assert find_lv0_must6_from_inspect(ins, spec.pools) == (1,)
    ins.pub.phase = 6  # PHASE_ENHANCE_PAGE -> must NOT trigger
    assert find_lv0_must6_from_inspect(ins, spec.pools) == ()


# ============================================================================
# 4. BatchedTorchPolicy FP32 Parity vs BatchedNumpyPolicy (incl. Tail Domain)
# ============================================================================

@pytest.mark.skipif(not _has_torch() or not NPZ_LD.is_file(), reason="Requires PyTorch and stella_light_dust_rsi_v2.npz")
def test_batched_torch_policy_fp32_parity():
    import torch
    from stellalab.torch_batch_policy import BatchedTorchPolicy

    torch.set_num_threads(2)
    rules = _get_rules()
    np_pol = BatchedNumpyPolicy.load(NPZ_LD, pretranspose=True, compute_dtype="float32")
    pt_pol = BatchedTorchPolicy.load(NPZ_LD, device="cpu", use_fp16_gemm=False)
    assert pt_pol.device.type == "cpu" and not pt_pol.use_fp16_gemm
    assert not torch.cuda.is_available(), "CUDA_VISIBLE_DEVICES='-1' must hide local GPU"
    menus, is_tail = collect_real_menus(rules, np_pol, n_games=3, seed_base=DEV_SEED)
    sel_menus = menus[:80] + [m for m, t in zip(menus, is_tail) if t]
    assert any(is_tail), "Expected F20 tail_domain menus in parity sample"

    batch = collate_encoded_menus(sel_menus)
    ref = np_pol.predict_batch(
        batch.pure_rows, batch.pure_offsets, batch.cond_state,
        batch.cond_actions, batch.joint_to_pure, batch.act_offsets, rollout_only=False,
    )
    got = pt_pol.predict_batch(
        batch.pure_rows, batch.pure_offsets, batch.cond_state,
        batch.cond_actions, batch.joint_to_pure, batch.act_offsets, rollout_only=False,
    )
    got_ro = pt_pol.choose_actions_batch(
        batch.pure_rows, batch.pure_offsets, batch.cond_state,
        batch.cond_actions, batch.joint_to_pure, batch.act_offsets,
    )

    dq = float(np.max(np.abs(got["q"] - ref["q"])))
    dv = float(np.max(np.abs(got["v_state"] - ref["v_state"])))
    dp = float(np.max(np.abs(got["state_probs"][:, 0] - ref["state_probs"][:, 0])))
    b = len(batch.act_offsets) - 1
    agree_full = sum(
        int(np.argmax(got["q"][int(batch.act_offsets[bi]) : int(batch.act_offsets[bi + 1])]))
        == int(np.argmax(ref["q"][int(batch.act_offsets[bi]) : int(batch.act_offsets[bi + 1])]))
        for bi in range(b)
    )
    agree_ro = sum(
        int(got_ro[bi]) == int(np.argmax(ref["q"][int(batch.act_offsets[bi]) : int(batch.act_offsets[bi + 1])]))
        for bi in range(b)
    )
    assert dq < 2e-4, f"max|dQ|={dq}"
    assert dv < 2e-4, f"max|dV|={dv}"
    assert dp < 1e-4, f"max|dP_grad|={dp}"
    assert agree_full == b and agree_ro == b


# ============================================================================
# 5. Lockstep Bit-Exactness vs Sequential TorchFullTowerSearcher
# ============================================================================

@pytest.mark.skipif(
    not _has_torch() or not NPZ_LD.is_file() or not is_native_sim_available(),
    reason="Requires PyTorch, stella_light_dust_rsi_v2.npz, and native sim lib",
)
def test_lockstep_bit_exact_vs_sequential():
    import torch
    from stellalab.torch_batch_policy import BatchedTorchPolicy

    torch.set_num_threads(2)
    rules = _get_rules()
    np_pol = BatchedNumpyPolicy.load(NPZ_LD, pretranspose=True, compute_dtype="float32")
    pt_pol = BatchedTorchPolicy.load(NPZ_LD, device="cpu", use_fp16_gemm=False)
    assert pt_pol.device.type == "cpu" and not pt_pol.use_fp16_gemm
    tasks = build_eval_suites(2, DEV_SEED, rules)["light_dust_guide"]
    budget = ModifierBudget(5, 15)

    configs = [
        FullM128Config(min_floor=19, m1=4, m2=4, force_include_lv0_must6=True, min_dc1_guard=-0.02),
        FullM128Config(
            min_floor=19,
            max_floor=20,
            top_k=2,
            max_candidate_q_gap=0.5,
            m1=4,
            m2=4,
            max_q_gap_by_phase={"PAGE": 0.40, "SHOP": 0.18, "ENHANCE_PAGE": 0.80},
            late_reroll_q_gap=0.0,
            force_include_lv0_must6=True,
            floor_schedule=((19, 19, 2, 4, 4), (20, 20, 3, 4, 4)),
            fixed_zgate=ZGateConfig(z_g_thresh=1.65, min_dg=0.06, z_r_thresh=2.0, min_dr=2.5),
        ),
    ]

    for cfg in configs:
        srch = TorchFullTowerSearcher(np_pol, pt_pol, rules, cfg)
        seq_res = []
        shard_items = []
        for i, (tid, pools, setup, obj_cfg) in enumerate(tasks):
            ep_s = make_fast_joint_episode(pools, seed=DEV_SEED + i, setup=setup, name=tid, group="seq")
            ovrs = []
            trigs = 0
            while not ep_s.done:
                if len(ep_s.actions) == 1:
                    ep_s.step(ep_s.actions[0])
                    continue
                snap = PublicStateSnapshot.from_joint_root(ep_s.state)
                dec = srch.decide(snap, ep_s.actions, rules, budget, obj_cfg, enforce_deadline=False)
                if dec.search_triggered:
                    trigs += 1
                    if dec.override_applied:
                        ovrs.append((
                            int(ep_s.state.core.floor),
                            str(ep_s.state.core.phase),
                            str(ep_s.actions[dec.base_action_index].kind),
                            str(ep_s.actions[dec.action_index].kind),
                        ))
                ep_s.step(ep_s.actions[dec.action_index])
            ev = evaluate_terminal_state(
                ep_s.state.core.H, ep_s.state.core.pools, ep_s.state.notes,
                ep_s.state.setup.main_disc_ids, rules, budget, obj_cfg,
            )
            seq_res.append((bool(ev.mod_graduated), round(float(ev.tiered_reward), 3), trigs, ovrs))
            shard_items.append((
                i, DEV_SEED + i, tid, pools, setup, obj_cfg,
                {"base_grad": False, "base_m6": False, "base_unlk": False, "base_c1": True, "base_R": 180.0},
            ))

        sh_out = run_full_m128_lockstep_shard(srch, shard_items, (5, 15), rules, lockstep_games=2, max_gpu_batch=256)
        lock_recs = sorted(sh_out["per_game"], key=lambda r: r["game_idx"])
        for i in range(2):
            g_seq, r_seq, t_seq, o_seq = seq_res[i]
            lr = lock_recs[i]
            o_lock = [(int(o["floor"]), str(o["phase"]), str(o["base_kind"]), str(o["chosen_kind"])) for o in lr["overrides"]]
            assert g_seq == lr["cand_grad"]
            assert abs(r_seq - lr["cand_R"]) < 1e-6
            assert t_seq == lr["triggered"]
            assert o_seq == o_lock
            assert all(ph != "EVENT" for _, ph, _, _ in o_lock)


@pytest.mark.skipif(
    not _has_torch() or not NPZ_LD.is_file() or not is_native_sim_available(),
    reason="Requires PyTorch, stella_light_dust_rsi_v2.npz, and native sim lib",
)
def test_two_ply_zero_clairvoyance_smoke():
    import torch
    from stellalab.torch_batch_policy import BatchedTorchPolicy

    torch.set_num_threads(2)
    rules = _get_rules()
    np_pol = BatchedNumpyPolicy.load(NPZ_LD, pretranspose=True, compute_dtype="float32")
    pt_pol = BatchedTorchPolicy.load(NPZ_LD, device="cpu", use_fp16_gemm=False)
    assert pt_pol.device.type == "cpu" and not pt_pol.use_fp16_gemm

    cfg = make_gpu_arm_config("2ply_f19_20", two_ply_min_floor=19, m_outer=4, k2=2, m_inner=4, max_gpu_batch=256)
    assert isinstance(cfg, TwoPlyMCTSConfig)
    srch = TwoPlyZeroClairvoyanceSearcher(np_pol, pt_pol, rules, cfg)

    tid, pools, setup, obj_cfg = build_eval_suites(1, DEV_SEED, rules)["light_dust_guide"][0]
    ep = make_fast_joint_episode(pools, seed=DEV_SEED, setup=setup, name=tid, group="2ply_smoke")
    budget = ModifierBudget(5, 15)
    triggered_phases: list[str] = []
    override_phases: list[str] = []
    while not ep.done:
        if len(ep.actions) == 1:
            ep.step(ep.actions[0])
            continue
        snap = PublicStateSnapshot.from_joint_root(ep.state)
        dec = srch.decide(snap, ep.actions, rules, budget, obj_cfg)
        if dec.search_triggered:
            triggered_phases.append(str(ep.state.core.phase))
            assert int(ep.state.core.floor) >= 19
            if dec.override_applied:
                override_phases.append(str(ep.state.core.phase))
        ep.step(ep.actions[dec.action_index])

    assert len(triggered_phases) > 0, "Expected 2ply_f19_20 to trigger at least once on F19-20"
    assert "EVENT" not in triggered_phases and "EVENT" not in override_phases
    assert srch.inner_searches_total >= 0


# ============================================================================
# 6. Rich Reporting (McNemar, H2H, must6 10~12 / 11~12, Floor-Set) & Bundle
# ============================================================================

def test_rich_reporting_mcnemar_must6_and_floor_set():
    assert mcnemar_exact_p(0, 0) == pytest.approx(1.0)
    assert mcnemar_exact_p(9, 5) == pytest.approx(0.42395, abs=1e-4)
    assert mcnemar_exact_p(17, 8) == pytest.approx(0.10775, abs=1e-4)
    assert mcnemar_exact_p(12, 4) == pytest.approx(0.07681, abs=1e-4)

    assert classify_override_floor_set([]) == "NO_OVR"
    assert classify_override_floor_set([{"floor": 19}, {"floor": 20}]) == "ONLY_F19_20"
    assert classify_override_floor_set([{"floor": 5}, {"floor": 14}]) == "ONLY_F01_18"
    assert classify_override_floor_set([{"floor": 12}, {"floor": 19}]) == "BOTH"

    def _mk_rec(gi: int, m6: int, bg: bool, cg: bool, br: float, cr: float, ovrs: list[dict]):
        return {
            "game_idx": gi, "seed": DEV_SEED + gi, "team_id": f"t{gi}", "must6_total": m6,
            "base_grad": bg, "cand_grad": cg, "base_m6": bg, "cand_m6": cg,
            "base_unlk": True, "cand_unlk": True, "base_c1": True, "cand_c1": True,
            "base_R": br, "cand_R": cr, "dR": cr - br, "triggered": len(ovrs), "overrides": ovrs,
        }

    # 4 games covering must6=10, 11, 12, 13 and all 4 floor sets
    pg_base = [
        _mk_rec(0, 10, False, False, 180.0, 180.0, []),
        _mk_rec(1, 11, False, False, 180.0, 180.0, []),
        _mk_rec(2, 12, False, False, 180.0, 180.0, []),
        _mk_rec(3, 13, False, False, 170.0, 170.0, []),
    ]
    pg_v31 = [
        _mk_rec(0, 10, False, True, 180.0, 210.0, [{"floor": 19, "phase": "SHOP"}]),
        _mk_rec(1, 11, False, False, 180.0, 185.0, [{"floor": 20, "phase": "PAGE"}]),
        _mk_rec(2, 12, False, False, 180.0, 182.0, []),
        _mk_rec(3, 13, False, False, 170.0, 170.0, []),
    ]
    pg_full = [
        _mk_rec(0, 10, False, True, 180.0, 212.0, [{"floor": 19, "phase": "SHOP"}]),              # ONLY_F19_20
        _mk_rec(1, 11, False, True, 180.0, 215.0, [{"floor": 10, "phase": "PAGE"}]),              # ONLY_F01_18
        _mk_rec(2, 12, False, True, 180.0, 220.0, [{"floor": 13, "phase": "SHOP"}, {"floor": 20, "phase": "PAGE"}]),  # BOTH
        _mk_rec(3, 13, False, False, 170.0, 170.0, []),                                           # NO_OVR
    ]

    h2h = compute_h2h_summary(pg_full, pg_v31, ref_name="v31_f19_20_500ms")
    assert h2h["graduated"]["wins"] == 2 and h2h["graduated"]["losses"] == 0
    assert "mcnemar_p" in h2h["graduated"]

    ref_by_idx = {r["game_idx"]: r for r in pg_v31}
    buckets = compute_must6_buckets(pg_full, ref_by_idx=ref_by_idx)
    assert set(("10", "11", "12", "13", "10~12", "11~12")).issubset(buckets.keys())
    assert buckets["10~12"]["games"] == 3 and buckets["10~12"]["graduated"]["cand_mean"] == pytest.approx(1.0)
    assert buckets["11~12"]["games"] == 2 and buckets["11~12"]["h2h_vs_ref"]["graduated"]["wins"] == 2

    fa = compute_floor_and_set_attribution(pg_full, ref_by_idx=ref_by_idx)
    assert set(fa["by_override_floor_set"].keys()) == {"ONLY_F19_20", "ONLY_F01_18", "BOTH", "NO_OVR"}
    assert set(fa["by_first_override_floor"].keys()) == {"F01-11", "F12-14", "F19", "NONE"}

    # Build minimal suite_res & verify Markdown report rendering
    def _mk_arm(name, pg):
        return {
            "arm_name": name,
            "games": len(pg),
            "sec_per_game": 0.5,
            "graduated": {"cand_mean": np.mean([r["cand_grad"] for r in pg]), "base_mean": 0.0, "delta": np.mean([r["cand_grad"] for r in pg]), "se": 0.1, "ci95_low": 0.0, "ci95_high": 1.0, "wins": sum(r["cand_grad"] for r in pg), "losses": 0, "ties": 0, "mcnemar_p": 0.5},
            "all_must6": {"cand_mean": 0.5, "base_mean": 0.0, "delta": 0.5},
            "must6_all_unlocked": {"cand_mean": 1.0, "base_mean": 1.0, "delta": 0.0},
            "all_concerto_lv1": {"cand_mean": 1.0, "base_mean": 1.0, "delta": 0.0},
            "tiered_reward": {"cand_mean": 200.0, "base_mean": 177.5, "delta": 22.5},
            "telemetry": {"triggered_per_game": 2.0, "override_steps": 3},
            "per_game": pg,
        }

    suite_res = enrich_suite_h2h_reports({
        "probe": "Probe_B_meta32",
        "suite": "meta32_all_elements",
        "npz": "stella_universal_joint_v2.npz",
        "seed_base": DEV_SEED,
        "games": 4,
        "elapsed_seconds": 1.0,
        "audit": {"zero_leakage": True, "zero_clairvoyance_2ply": True, "blind_seed_blocked": True, "gpu_name": "CPU"},
        "arms": {"base": _mk_arm("base", pg_base), "v31_f19_20_500ms": _mk_arm("v31_f19_20_500ms", pg_v31), "full_m128_no_event": _mk_arm("full_m128_no_event", pg_full)},
    })
    md = render_probe_markdown([suite_res])
    for token in ("H2H vs `v31_f19_20_500ms`", "`10~12`", "`11~12`", "`ONLY_F19_20`", "`ONLY_F01_18`", "`BOTH`", "`NO_OVR`"):
        assert token in md, f"Missing {token!r} in markdown report"


# ============================================================================
# 7. Zero-Torch System Python Import Safety Check
# ============================================================================

def test_zero_torch_system_python_stellalab_import():
    py_exe = SYSTEM_PYTHON if SYSTEM_PYTHON.is_file() else Path(sys.executable)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["CUDA_VISIBLE_DEVICES"] = ""
    script = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, r"{PROJECT_ROOT}")
        import stellalab
        import stellalab.online_search
        import stellalab.gpu_search
        import stellalab.eval_gpu_probe
        assert "torch" not in sys.modules
        print("ZERO_TORCH_STELLALAB_IMPORT_OK")
        """
    )
    proc = subprocess.run([str(py_exe), "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Zero-torch import check failed:\n{proc.stdout}\n{proc.stderr}"
    assert "ZERO_TORCH_STELLALAB_IMPORT_OK" in proc.stdout
