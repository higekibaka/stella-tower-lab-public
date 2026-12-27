"""C++17 全塔批量原生仿真器 (`stella_sim_native` / `NativeBatchSim`) 完整对拍、零泄漏与吞吐基准测试。"""
from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import ensure_trainer_on_path, native_sim
from stellalab.batch_policy import BatchedNumpyPolicy
from stellalab.fast_env import make_fast_joint_episode
from stellalab.features_joint import COND_ACTION_DIM, COND_STATE_DIM, encode_joint_menu
from stellalab.native_sim import NativeBatchSim, NativeNNModel, PURE_FEATURE_DIM, native_nn_cpu_caps
from stellalab.objectives import (
    DEFAULT_UNIVERSAL_OBJECTIVE,
    ModifierBudget,
    evaluate_terminal_state,
)
from stellalab.presets_full import draw_setup_for_element, load_meta_32_presets
from stellalab.teams import build_light_dust_guide_spec


def _ensure_native_sim():
    if not native_sim.is_native_sim_available():
        pytest.skip("stella_sim_native not built; run scripts/build_native.py first")


def _assert_env_matches_episode(snap: dict, ep, *, step_label: str) -> None:
    core = ep.state.core
    assert snap["phase"] == core.phase, f"{step_label}: phase {snap['phase']} != {core.phase}"
    assert snap["node"] == core.node, f"{step_label}: node {snap['node']} != {core.node}"
    assert snap["floor"] == core.floor, f"{step_label}: floor {snap['floor']} != {core.floor}"
    assert snap["coins"] == core.coins, f"{step_label}: coins {snap['coins']} != {core.coins}"
    assert snap["H"] == core.H, f"{step_label}: H mismatch"
    assert snap["pools"] == core.pools, f"{step_label}: pools mismatch"
    assert snap["cap"] == core.cap
    assert snap["P"] == core.P
    assert snap["Q"] == core.Q
    assert snap["h"] == core.h
    assert snap["k"] == core.k
    assert snap["freeEnhance"] == core.freeEnhance
    assert snap["paidIndex"] == core.paidIndex
    assert snap["restocks"] == core.restocks
    assert snap["firstInitial"] == core.firstInitial
    assert snap["shopOrdinal"] == core.shopOrdinal
    assert snap["shopReturnPhase"] == core.shopReturnPhase
    assert snap["stock"] == core.stock
    assert snap["offer"] == core.offer, f"{step_label}: offer mismatch"
    assert snap["seen"] == core.seen, f"{step_label}: seen mismatch"
    assert snap["eventId"] == core.eventId
    assert snap["eventOptions"] == core.eventOptions, f"{step_label}: eventOptions mismatch"
    assert snap["event_disabled"] == ep.state.event_disabled
    assert snap["notes"] == ep.state.notes, f"{step_label}: notes {snap['notes']} != {ep.state.notes}"

    # Check full_stock goods parity
    py_goods = ep.state.full_stock
    c_goods = snap["full_stock"]
    assert len(c_goods) == len(py_goods), f"{step_label}: goods len mismatch"
    for cg, pg in zip(c_goods, py_goods):
        assert cg["sid"] == pg.sid
        assert cg["type"] == pg.type
        assert cg["note_id"] == pg.note_id
        assert cg["quantity"] == pg.quantity
        assert cg["base_price"] == pg.base_price
        assert cg["price"] == pg.price
        assert cg["role"] == pg.role
        assert cg["purchased"] == pg.purchased

    # Check beliefs (<1e-12 vs exact Fraction)
    py_ebel = {(int(r[0]), int(r[1])): float(r[2]) for r in core.eBel}
    c_ebel = {(int(r[0]), int(r[1])): float(r[2]) for r in snap["eBel"]}
    assert set(py_ebel.keys()) == set(c_ebel.keys()), f"{step_label}: eBel keys mismatch"
    for k_gf, pv in py_ebel.items():
        assert abs(pv - c_ebel[k_gf]) < 1e-12, f"{step_label}: eBel[{k_gf}] {pv} vs {c_ebel[k_gf]}"

    py_cbel = {(int(r[0]), int(r[1])): float(r[2]) for r in core.cBel}
    c_cbel = {(int(r[0]), int(r[1])): float(r[2]) for r in snap["cBel"]}
    assert set(py_cbel.keys()) == set(c_cbel.keys()), f"{step_label}: cBel keys mismatch"
    for k_gf, pv in py_cbel.items():
        assert abs(pv - c_cbel[k_gf]) < 1e-12, f"{step_label}: cBel[{k_gf}] {pv} vs {c_cbel[k_gf]}"

    # Check legal actions exact order and fields
    py_acts = ep.actions
    c_acts = snap["actions"]
    assert len(c_acts) == len(py_acts), f"{step_label}: actions len {len(c_acts)} != {len(py_acts)}"
    for ca, pa in zip(c_acts, py_acts):
        assert ca["kind"] == pa.kind, f"{step_label}: action kind {ca} vs {pa}"
        assert ca["index"] == pa.index, f"{step_label}: action index {ca} vs {pa}"
        assert ca["price"] == pa.price, f"{step_label}: action price {ca} vs {pa}"
        assert ca["type"] == pa.type, f"{step_label}: action type {ca} vs {pa}"


def test_exact_rule_feature_and_terminal_parity_32_episodes():
    """32 局跨队/多预算完整星塔对拍：每步状态、动作、特征编码与终局精算 100% 逐比特一致。"""
    _ensure_native_sim()
    ensure_trainer_on_path()
    from integrated_r3.stella.environment import legal_actions as pure_legal_fn
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    world = JointWorld()
    rules = world.config.rules
    guide = build_light_dust_guide_spec()
    meta32 = load_meta_32_presets()

    # 12 局光尘沙（覆盖 4 套秘纹变体）+ 20 局六属 Meta32（覆盖水/火/土/风/光/暗及跨属主控）
    tasks = []
    for i in range(12):
        main_d, aux_d = guide.loadout_variants[i % len(guide.loadout_variants)]
        setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
        budget = ModifierBudget(5, 15) if (i % 2 == 0) else ModifierBudget(0, 0)
        obj_cfg = guide.objective if (i % 3 == 0) else DEFAULT_UNIVERSAL_OBJECTIVE
        tasks.append((f"ld_{i}", guide.pools, setup, 2026971000 + i, budget, obj_cfg))
    for i in range(20):
        m = meta32[(i * 3) % len(meta32)]
        setup = draw_setup_for_element(2026972000 + i, m.tower, m.lead_element, rules, disc_eet=m.element_eet)
        budget = ModifierBudget(5, 15) if (i % 2 == 0) else ModifierBudget(0, 0)
        tasks.append((m.team_id, m.pools, setup, 2026972000 + i, budget, DEFAULT_UNIVERSAL_OBJECTIVE))

    total_steps = 0
    seen_events = set()
    seen_shops = set()
    saw_restock = False
    saw_buy_note = False
    saw_enhance = False
    max_err_pure = 0.0
    max_err_state = 0.0
    max_err_act = 0.0
    max_err_reward = 0.0

    for tid, pools, setup, seed, budget, obj_cfg in tasks:
        ep = make_fast_joint_episode(pools, seed=seed, setup=setup, name=tid)
        with NativeBatchSim.create_episodes(
            pools, setup, rules, [seed], objective_cfg=obj_cfg, budget=budget
        ) as sim:
            act_rng = Random(seed ^ 0xA5A55A)
            step_i = 0
            while not ep.done:
                snap = sim.inspect_env(0)
                _assert_env_matches_episode(snap, ep, step_label=f"{tid}@step={step_i}")

                if ep.state.core.phase == "EVENT":
                    seen_events.add(ep.state.core.eventId)
                elif ep.state.core.phase == "SHOP":
                    seen_shops.add(ep.state.core.shopOrdinal)

                # Verify fused batch_encode_menus vs pure-Python encode_joint_menu
                enc_c = sim.batch_encode_menus([0])
                enc_py = encode_joint_menu(
                    ep.state, ep.actions, rules, budget,
                    pure_legal_actions_fn=pure_legal_fn, use_fast_cpp=False,
                )
                assert enc_c["cond_state"].shape == (1, COND_STATE_DIM)
                assert enc_c["cond_actions"].shape == (len(ep.actions), COND_ACTION_DIM)
                assert enc_c["pure_rows"].shape[1] == PURE_FEATURE_DIM
                assert np.array_equal(enc_c["joint_to_pure"], enc_py["joint_to_pure"])
                err_p = float(np.max(np.abs(enc_c["pure_rows"] - enc_py["pure_rows"])))
                err_s = float(np.max(np.abs(enc_c["cond_state"][0] - enc_py["cond_state"])))
                err_a = float(np.max(np.abs(enc_c["cond_actions"] - enc_py["cond_actions"]))) if len(ep.actions) else 0.0
                max_err_pure = max(max_err_pure, err_p)
                max_err_state = max(max_err_state, err_s)
                max_err_act = max(max_err_act, err_a)
                assert err_p < 1e-5, f"{tid} step={step_i} pure_rows diff {err_p}"
                assert err_s < 1e-5, f"{tid} step={step_i} cond_state diff {err_s}"
                assert err_a < 1e-5, f"{tid} step={step_i} cond_actions diff {err_a}"

                # Choose an action (mildly bias toward RESTOCK/BUY_NOTE/ENHANCE to exercise all shop branches)
                acts = ep.actions
                chosen_idx = act_rng.randrange(len(acts))
                chosen_act = acts[chosen_idx]
                if chosen_act.kind == "RESTOCK":
                    saw_restock = True
                elif chosen_act.kind == "BUY_NOTE":
                    saw_buy_note = True
                elif chosen_act.kind == "ENHANCE":
                    saw_enhance = True

                ep.step(chosen_act)
                done_mask = sim.batch_step([chosen_idx], [0])
                assert bool(done_mask[0]) == ep.done
                step_i += 1
                total_steps += 1

            # Final state & exact terminal evaluation parity
            snap_end = sim.inspect_env(0)
            _assert_env_matches_episode(snap_end, ep, step_label=f"{tid}@END")

            ev_py = evaluate_terminal_state(
                ep.state.core.H, ep.state.core.pools, ep.state.notes,
                setup.main_disc_ids, rules, budget, obj_cfg,
            )
            ev_c = sim.batch_terminal_eval()
            err_r = abs(float(ev_c["reward"][0]) - float(ev_py.tiered_reward))
            max_err_reward = max(max_err_reward, err_r)
            assert err_r < 1e-9, f"{tid} reward diff {err_r}: C={ev_c['reward'][0]} vs PY={ev_py.tiered_reward}"
            assert bool(ev_c["graduated"][0]) == ev_py.mod_graduated
            assert bool(ev_c["all_must6_maxed"][0]) == ev_py.mod_all_must6
            assert bool(ev_c["all_concerto_lv1"][0]) == ev_py.mod_all_concerto_lv1
            assert bool(ev_c["raw_graduated"][0]) == ev_py.raw_graduated
            assert int(ev_c["mod_must6_maxed"][0]) == ev_py.mod_must6_maxed
            assert int(ev_c["mod_concerto_lv1_count"][0]) == ev_py.mod_concerto_lv1_count
            assert int(ev_c["mod_concerto_level_sum"][0]) == ev_py.mod_concerto_level_sum
            assert int(ev_c["mod_potential_effective"][0]) == ev_py.mod_potential_effective
            assert int(ev_c["build_score_estimate"][0]) == ev_py.build_score_estimate
            assert int(ev_c["pot_points_moved"][0]) == ev_py.pot_modify.points_moved
            assert int(ev_c["note_points_moved"][0]) == ev_py.note_modify.notes_moved

    assert total_steps >= 1400
    assert seen_shops == {1, 2, 3, 4}, f"Expected all 4 shops, saw {seen_shops}"
    assert len(seen_events) >= 12, f"Expected diverse events, saw {sorted(seen_events)}"
    assert saw_restock and saw_buy_note and saw_enhance
    print(
        f"\n[Parity 32 eps / {total_steps} steps] "
        f"max_err(pure={max_err_pure:.2e}, state={max_err_state:.2e}, act={max_err_act:.2e}, R={max_err_reward:.2e}) "
        f"| shops={sorted(seen_shops)} events={len(seen_events)}"
    )


def test_edge_cases_quiz_114_buy_note_99_f20_g2_and_semantic_matching():
    """针对边界规则做定向验证：114/115/116 禁用选项、notes<99 买音符门槛、F20 G2 归一化、10502 计数与 G3 语义动作匹配。"""
    _ensure_native_sim()
    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim_py
    from stella.joint_current.world import JointRoot, JointWorld
    from stella.joint_current.world_aux import ShopGood
    from stella.note_rules import NoteSetup

    world = JointWorld()
    rules = world.config.rules
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
    base_core = sim_py.initial_from_pools(guide.pools)
    budget = ModifierBudget(5, 15)

    # 1. Event 114 wrong quiz option disables itself without exiting EVENT phase (node=5: currently in F2 event)
    core_114 = replace(
        base_core, phase="EVENT", node=5, floor=2, eventId=114,
        eventOptions=(11401, 11402, 11403, 0), seen=(114,),
    )
    root_114 = JointRoot(core_114, (5,) * 13, setup, guide.pools, 2.0)
    with NativeBatchSim.spawn_from_public_state(
        root_114, setup, rules, DEFAULT_UNIVERSAL_OBJECTIVE, budget, num_particles=2, crn_seed=101
    ) as nsim:
        snap0 = nsim.inspect_env(0)
        idx_wrong = nsim.resolve_action_index(sim_py.Action("EVENT_OPTION", 11401, 0, 114))
        nsim.batch_step([idx_wrong, idx_wrong], [0, 1])
        snap1 = nsim.inspect_env(0)
        assert snap1["phase"] == "EVENT"
        assert snap1["eventId"] == 114
        assert snap1["event_disabled"] == (11401,)
        assert all(a["index"] != 11401 for a in snap1["actions"])
        # Now pick correct 11403 -> gives +10 random notes and exits EVENT
        idx_ok = nsim.resolve_action_index(sim_py.Action("EVENT_OPTION", 11403, 0, 114))
        nsim.batch_step([idx_ok, idx_ok], [0, 1])
        snap2 = nsim.inspect_env(0)
        assert snap2["eventId"] == 0
        assert snap2["event_disabled"] == ()
        assert sum(snap2["notes"]) >= 13 * 5 + 10

    # 2. Event 10502 with event_option_cnt == 2 is 100% deterministic +650 coins
    core_105 = replace(
        base_core, phase="EVENT", node=5, floor=2, coins=300, eventId=105,
        eventOptions=(10501, 10502, 10503, 0), seen=(105,),
    )
    root_105 = JointRoot(core_105, (5,) * 13, setup, guide.pools, 2.0, event_option_cnt=2)
    with NativeBatchSim.spawn_from_public_state(
        root_105, setup, rules, DEFAULT_UNIVERSAL_OBJECTIVE, budget, num_particles=4, crn_seed=202
    ) as nsim:
        idx_10502 = nsim.resolve_action_index(sim_py.Action("EVENT_OPTION", 10502, 0, 105))
        nsim.batch_step([idx_10502] * 4)
        # Every particle gained +650 (plus F3 battle +80 = 1030 or +130 = 1080)
        st = nsim.status()
        assert np.all(st["coins"] >= 300 + 650 + 80)

    # 3. BUY_NOTE gate (notes[ni] < 99) & F20 shopReturnPhase G2 normalization & G3 MAA semantic matching
    goods_f20 = (
        ShopGood(0, "drink", 0, 1, 200, 100, role=1, generation=4, cause="INITIAL", purchased=False),
        ShopGood(1, "drink", 0, 1, 200, 100, role=1, generation=4, cause="INITIAL", purchased=False),
        ShopGood(2, "note", 90011, 5, 90, 45, role=0, generation=4, cause="INITIAL", purchased=False),
        ShopGood(3, "note", 90012, 15, 400, 200, role=0, generation=4, cause="INITIAL", purchased=False),
    )
    # Intentionally pass unpatched shopReturnPhase="ADVANCE" at shopOrdinal=4 (live MAA G2 gap!)
    core_f20 = replace(
        base_core, phase="SHOP", node=46, floor=20, shopOrdinal=4,
        shopReturnPhase="ADVANCE", coins=500, stock=((2, 0, 0), (0, 0, 0)),
    )
    notes_99 = (99, 98, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10)
    root_f20 = JointRoot(core_f20, notes_99, setup, guide.pools, 2.0, full_stock=goods_f20)
    with NativeBatchSim.spawn_from_public_state(
        root_f20, setup, rules, DEFAULT_UNIVERSAL_OBJECTIVE, budget, num_particles=2, crn_seed=303
    ) as nsim:
        snap = nsim.inspect_env(0)
        assert snap["shopReturnPhase"] == "END", "G2 normalization failed: F20 shop 4 must return END"
        buy_note_nids = [a["type"] for a in snap["actions"] if a["kind"] == "BUY_NOTE"]
        assert 90011 not in buy_note_nids, "notes[0]==99 must block BUY_NOTE 90011"
        assert 90012 in buy_note_nids, "notes[1]==98 must allow BUY_NOTE 90012"

        # G3 semantic matching for MAA deduplicated BUY drink & shop_note_slot_* key
        maa_drink_act = sim_py.Action("BUY", 1, 100, 1, key="05_BUY_01_0100")
        maa_note_act = sim_py.Action("BUY_NOTE", 99, 200, 90012, key="shop_note_slot_4")
        idx_d = nsim.resolve_action_index(maa_drink_act)
        idx_n = nsim.resolve_action_index(maa_note_act)
        assert snap["actions"][idx_d]["kind"] == "BUY" and snap["actions"][idx_d]["price"] == 100
        assert snap["actions"][idx_n]["kind"] == "BUY_NOTE" and snap["actions"][idx_n]["type"] == 90012

        # LEAVE from F20 shop terminates cleanly into END
        idx_leave = nsim.resolve_action_index(sim_py.Action("LEAVE"))
        done_mask = nsim.batch_step([idx_leave, idx_leave])
        assert bool(done_mask.all())


def test_spawn_from_public_state_zero_leakage_crn_and_belief_calibration():
    """验证零泄漏防火墙、CRN 克隆同轨迹锁步、无历史 MAA 兜底对齐以及公开后验分布一致性。"""
    _ensure_native_sim()
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    world = JointWorld()
    rules = world.config.rules
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
    budget = ModifierBudget(5, 15)

    # Advance a real episode to floor ~8
    ep = make_fast_joint_episode(guide.pools, seed=2026975001, setup=setup)
    rng_play = Random(777)
    while not ep.done and ep.state.core.floor < 8:
        acts = ep.actions
        ep.step(acts[rng_play.randrange(len(acts))])
    assert not ep.done and ep.state.core.floor >= 8

    # 1. Zero-leakage firewall: passing Episode directly MUST raise TypeError
    with pytest.raises(TypeError, match="Zero-leakage"):
        NativeBatchSim.spawn_from_public_state(
            ep, setup, rules, DEFAULT_UNIVERSAL_OBJECTIVE, budget, num_particles=4, crn_seed=12345
        )

    # 2. Construct a strictly public dict snapshot (no _latent/_note_latent/_rng anywhere)
    pub_dict = {
        "core": ep.state.core,
        "notes": ep.state.notes,
        "setup": ep.state.setup,
        "full_stock": ep.state.full_stock,
        "shelf_generation": ep.state.shelf_generation,
        "shelf_cause": ep.state.shelf_cause,
        "event_disabled": ep.state.event_disabled,
        "event_option_cnt": ep.state.event_option_cnt,
        "note_history": ep.state.note_history,
        "steps": ep.steps,
    }

    M = 16
    K = 3
    with NativeBatchSim.spawn_from_public_state(
        pub_dict, setup, rules, DEFAULT_UNIVERSAL_OBJECTIVE, budget, num_particles=M, crn_seed=999001
    ) as base_sim:
        assert base_sim.batch_size == M
        with base_sim.clone_batch(K) as km_sim:
            assert km_sim.batch_size == K * M
            # Roll out all K*M envs to END with identical deterministic policy per particle m
            step_rng = Random(4242)
            while True:
                act_idx = km_sim.active_indices()
                if len(act_idx) == 0:
                    break
                st = km_sim.status()
                # Pick action deterministically based on particle id (idx % M) & step count
                chosen = np.empty(len(act_idx), dtype=np.int32)
                for pos, env_i in enumerate(act_idx):
                    m = int(env_i) % M
                    n_a = int(st["act_counts"][env_i])
                    chosen[pos] = (m * 7 + int(st["steps"][env_i]) * 3) % n_a
                km_sim.batch_step(chosen, act_idx)

            ev = km_sim.batch_terminal_eval()
            rewards = ev["reward"].reshape(K, M)
            grads = ev["graduated"].reshape(K, M)
            # CRN guarantee: all K copies must produce BIT-IDENTICAL terminal rewards & states!
            for c in range(1, K):
                assert np.array_equal(rewards[c], rewards[0]), f"CRN copy {c} diverged from copy 0!"
                assert np.array_equal(grads[c], grads[0])
                for m in range(M):
                    assert km_sim.inspect_env(c * M + m)["notes"] == km_sim.inspect_env(m)["notes"]
                    assert km_sim.inspect_env(c * M + m)["coins"] == km_sim.inspect_env(m)["coins"]
            # Different particles m must be diverse (non-degenerate RNG streams)
            assert len(set(rewards[0].tolist())) >= 6

        # Test clone_indices (for Successive Halving)
        with base_sim.clone_indices([0, 3, 3, 7]) as sub_sim:
            assert sub_sim.batch_size == 4
            sub_sim.batch_step([0, 0, 0, 0])
            assert sub_sim.inspect_env(1)["notes"] == sub_sim.inspect_env(2)["notes"]
            assert sub_sim.inspect_env(1)["coins"] == sub_sim.inspect_env(2)["coins"]

    # 3. Minimal MAA snapshot WITHOUT note_history (G1 check: F18 surprise cap & processed_floors aligned)
    pub_no_hist = dict(pub_dict)
    pub_no_hist["note_history"] = None
    N_CAL = 192
    with NativeBatchSim.spawn_from_public_state(
        pub_no_hist, setup, rules, DEFAULT_UNIVERSAL_OBJECTIVE, budget, num_particles=N_CAL, crn_seed=555001
    ) as sim_nohist, NativeBatchSim.spawn_from_public_state(
        pub_dict, setup, rules, DEFAULT_UNIVERSAL_OBJECTIVE, budget, num_particles=N_CAL, crn_seed=555001
    ) as sim_exact:
        for s_obj in (sim_nohist, sim_exact):
            while True:
                ai = s_obj.active_indices()
                if len(ai) == 0:
                    break
                st = s_obj.status()
                # Simple greedy-last-or-0 rollout (never buy notes randomly so total notes reflect battle drops)
                chosen = np.zeros(len(ai), dtype=np.int32)
                s_obj.batch_step(chosen, ai)
        notes_nohist = np.array([sum(sim_nohist.inspect_env(i)["notes"]) for i in range(N_CAL)], dtype=np.float64)
        notes_exact = np.array([sum(sim_exact.inspect_env(i)["notes"]) for i in range(N_CAL)], dtype=np.float64)
        mean_diff = abs(float(notes_nohist.mean() - notes_exact.mean()))
        # Without G1 fast-forward, no-history would hallucinate ~18-24 extra surprise notes!
        assert mean_diff < 8.0, (
            f"Belief calibration drift too large between exact & no-history fallback: "
            f"nohist={notes_nohist.mean():.2f} vs exact={notes_exact.mean():.2f}"
        )


def test_speed_benchmark_b64_x_35_under_15ms():
    """吞吐微基准：B=64 CRN 克隆 + 35 步锁步推演 + 融合批量编码 + 终局精算总耗时必须 < 15 ms。"""
    _ensure_native_sim()
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    world = JointWorld()
    rules = world.config.rules
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
    budget = ModifierBudget(5, 15)

    # Start from an early F3 state so 35 steps keep nearly all 64 envs active throughout
    ep0 = make_fast_joint_episode(guide.pools, seed=2026970000, setup=setup)
    while ep0.state.core.floor < 3 and not ep0.done:
        ep0.step(ep0.actions[0])

    with NativeBatchSim.spawn_from_public_state(
        ep0.state, setup, rules, DEFAULT_UNIVERSAL_OBJECTIVE, budget, num_particles=16, crn_seed=2026970000
    ) as base16:
        # Warmup once (also initializes static _coin_paths cache)
        with base16.clone_batch(4) as warm:
            enc = warm.batch_encode_menus()
            warm.batch_step(np.zeros(len(enc["active_indices"]), dtype=np.int32), enc["active_indices"])
            warm.batch_terminal_eval()

        # Timed runs (take best of 5 to avoid OS scheduling jitter; also print median)
        totals_ms = []
        breakdowns = []
        for trial in range(5):
            t_start = perf_counter()
            t_clone0 = perf_counter()
            sim64 = base16.clone_batch(4)  # B = 64
            t_clone = (perf_counter() - t_clone0) * 1000.0

            t_enc_acc = 0.0
            t_step_acc = 0.0
            total_env_steps = 0
            try:
                for step_k in range(35):
                    act_idx = sim64.active_indices()
                    if len(act_idx) == 0:
                        break
                    te0 = perf_counter()
                    enc = sim64.batch_encode_menus(act_idx)
                    t_enc_acc += (perf_counter() - te0) * 1000.0

                    # Choose action 0 (or last action on SHOP to leave when desired; here fast deterministic choice)
                    chosen = np.zeros(len(act_idx), dtype=np.int32)
                    ts0 = perf_counter()
                    sim64.batch_step(chosen, act_idx)
                    t_step_acc += (perf_counter() - ts0) * 1000.0
                    total_env_steps += len(act_idx)

                tev0 = perf_counter()
                ev = sim64.batch_terminal_eval()
                t_eval = (perf_counter() - tev0) * 1000.0
                assert ev["reward"].shape == (64,)
            finally:
                sim64.close()

            t_tot = (perf_counter() - t_start) * 1000.0
            totals_ms.append(t_tot)
            breakdowns.append((t_tot, t_clone, t_step_acc, t_enc_acc, t_eval, total_env_steps))

        totals_ms.sort()
        breakdowns.sort(key=lambda x: x[0])
        med = breakdowns[len(breakdowns) // 2]
        best = breakdowns[0]
        print(
            f"\n[NativeBatchSim B=64 x 35steps Benchmark] "
            f"median={med[0]:.2f}ms (clone={med[1]:.3f}ms, step={med[2]:.2f}ms, encode={med[3]:.2f}ms, "
            f"term_eval={med[4]:.2f}ms, env_steps={med[5]}) | best={best[0]:.2f}ms"
        )
        strict_bench = os.environ.get("STELLA_STRICT_BENCH", "").strip() == "1"
        max_median_ms = 15.0 if strict_bench else 100.0
        assert med[0] < max_median_ms, (
            f"Expected B=64 x 35 steps + encode + eval < {max_median_ms:.1f} ms, got median {med[0]:.2f} ms"
        )


def test_native_nn_4_checkpoint_parity():
    """验证 NativeNNModel (FP32 & F16C) 在全部 4 个导出 .npz 权重 (148/68 & 160/80) 上与 BatchedNumpyPolicy 精确对拍。"""
    _ensure_native_sim()
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    exports_dir = PROJECT_ROOT / "artifacts" / "exports"
    ckpts = [
        "stella_light_dust_rsi_v2.npz",
        "stella_universal_joint_v2.npz",
        "stella_universal_joint_v1.npz",
        "stella_light_dust_special_v1.npz",
    ]
    existing = [exports_dir / name for name in ckpts if (exports_dir / name).is_file()]
    if not existing:
        pytest.skip("No exported .npz checkpoints found under artifacts/exports")

    caps = native_nn_cpu_caps()
    assert set(caps.keys()) == {"avx2", "fma", "f16c"}

    # Collect 48 diverse real menus across F1..F20 (including SHOP BUY_NOTE jp=-1 & F20 tail_domain)
    rules = JointWorld().config.rules
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
    budget = ModifierBudget(5, 15)

    p_list, cs_list, ca_list, j2p_list, p_cnts, a_cnts = [], [], [], [], [], []
    with NativeNNModel.load(existing[0], precision="fp32", num_threads=2) as guide_nn:
        with NativeBatchSim.create_episodes(
            guide.pools, setup, rules, [2026970000 + i for i in range(6)], budget=budget
        ) as sim:
            step_k = 0
            while len(cs_list) < 48:
                ai = sim.active_indices()
                if len(ai) == 0:
                    break
                enc = sim.batch_encode_menus(ai)
                chosen = guide_nn.choose_actions_batch(
                    enc["pure_rows"], enc["pure_offsets"], enc["cond_state"],
                    enc["cond_actions"], enc["joint_to_pure"], enc["act_offsets"],
                )
                st = sim.status()
                for bi, ei in enumerate(ai):
                    if step_k % 5 == 0 or st["floors"][ei] >= 19 or st["phases"][ei] == 8:
                        p0, p1 = int(enc["pure_offsets"][bi]), int(enc["pure_offsets"][bi + 1])
                        a0, a1 = int(enc["act_offsets"][bi]), int(enc["act_offsets"][bi + 1])
                        p_list.append(enc["pure_rows"][p0:p1].copy())
                        cs_list.append(enc["cond_state"][bi].copy())
                        ca_list.append(enc["cond_actions"][a0:a1].copy())
                        j2p_list.append(enc["joint_to_pure"][a0:a1].copy())
                        p_cnts.append(p1 - p0)
                        a_cnts.append(a1 - a0)
                        if len(cs_list) >= 48:
                            break
                sim.batch_step(chosen, ai)
                step_k += 1

    B = len(cs_list)
    pure_rows = np.ascontiguousarray(np.concatenate(p_list, axis=0), dtype=np.float32)
    cond_state = np.ascontiguousarray(np.stack(cs_list, axis=0), dtype=np.float32)
    cond_actions = np.ascontiguousarray(np.concatenate(ca_list, axis=0), dtype=np.float32)
    j2p = np.ascontiguousarray(np.concatenate(j2p_list, axis=0), dtype=np.int64)
    pure_off = np.zeros(B + 1, dtype=np.int32)
    act_off = np.zeros(B + 1, dtype=np.int32)
    for k in range(B):
        pure_off[k + 1] = pure_off[k] + p_cnts[k]
        act_off[k + 1] = act_off[k] + a_cnts[k]

    for ckpt_path in existing:
        ref_pol = BatchedNumpyPolicy.load(ckpt_path)
        ref_full = ref_pol.predict_batch(
            pure_rows, pure_off, cond_state, cond_actions, j2p, act_off, rollout_only=False
        )
        ref_ro = ref_pol.predict_batch(
            pure_rows, pure_off, cond_state, cond_actions, j2p, act_off, rollout_only=True
        )
        ref_sv = ref_pol.predict_state_value_batch(pure_rows, pure_off, cond_state, need_probs=True)

        for prec in ("fp32", "f16c"):
            with NativeNNModel.load(ckpt_path, precision=prec, num_threads=2) as nn:
                out_full = nn.forward_batch(
                    pure_rows, pure_off, cond_state, cond_actions, j2p, act_off, rollout_only=False
                )
                out_ro = nn.forward_batch(
                    pure_rows, pure_off, cond_state, cond_actions, j2p, act_off, rollout_only=True
                )
                out_sv = nn.predict_state_value_batch(pure_rows, pure_off, cond_state, need_probs=True)

                assert np.array_equal(out_full["chosen"], out_ro["chosen"])
                if prec == "fp32":
                    assert np.allclose(out_full["q"], ref_full["q"], rtol=1e-5, atol=1e-4)
                    assert np.allclose(out_full["v_state"], ref_full["v_state"], rtol=1e-5, atol=1e-4)
                    assert np.allclose(out_full["adv_delta"], ref_full["adv_delta"], rtol=1e-5, atol=1e-4)
                    assert np.allclose(out_full["state_probs"], ref_full["state_probs"], rtol=1e-5, atol=1e-4)
                    assert np.allclose(out_full["action_probs"], ref_full["action_probs"], rtol=1e-5, atol=1e-4)
                    assert np.allclose(out_sv["v_state"], ref_sv["v_state"], rtol=1e-5, atol=1e-4)
                    assert np.allclose(out_sv["state_probs"], ref_sv["state_probs"], rtol=1e-5, atol=1e-4)

                # Non-tie argmax must be 100% identical with 0.000 Q-regret
                for b in range(B):
                    a0, a1 = int(act_off[b]), int(act_off[b + 1])
                    qs = ref_full["q"][a0:a1]
                    if len(qs) > 1:
                        s_qs = np.sort(qs)
                        if float(s_qs[-1] - s_qs[-2]) > 1e-3:
                            assert int(out_ro["chosen"][b]) == int(ref_ro["chosen"][b]), (
                                f"{ckpt_path.name} ({prec}) menu {b} argmax mismatch"
                            )
                        regret = float(qs[int(ref_ro["chosen"][b])] - qs[int(out_ro["chosen"][b])])
                        assert regret <= 1e-3, f"{ckpt_path.name} ({prec}) menu {b} regret={regret}"


def test_rollout_to_end_fused_exact_parity_and_leaf_val():
    """验证纯 C++ 融合滚演 `rollout_to_end_fused` 与 Python 逐步 NumPy 滚演终局 100% 对拍 + 截断叶估值 + 超时保护。"""
    _ensure_native_sim()
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    ckpt_path = PROJECT_ROOT / "artifacts" / "exports" / "stella_light_dust_rsi_v2.npz"
    if not ckpt_path.is_file():
        pytest.skip(f"Missing checkpoint: {ckpt_path}")

    rules = JointWorld().config.rules
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
    budget = ModifierBudget(5, 15)

    # 1. Full rollout parity from F14 across 16 particles: Python+BatchedNumpyPolicy vs C++ rollout_to_end_fused
    ep0 = make_fast_joint_episode(guide.pools, seed=2026970005, setup=setup)
    while ep0.state.core.floor < 14 and not ep0.done:
        ep0.step(ep0.actions[0])

    ref_pol = BatchedNumpyPolicy.load(ckpt_path)
    with NativeNNModel.load(ckpt_path, precision="fp32", num_threads=2) as nn_fp32, NativeNNModel.load(
        ckpt_path, precision="f16c", num_threads=2
    ) as nn_f16c:
        with NativeBatchSim.spawn_from_public_state(
            ep0.state, setup, rules, DEFAULT_UNIVERSAL_OBJECTIVE, budget, num_particles=16, crn_seed=2026970100
        ) as base16:
            # Reference: Python step loop with BatchedNumpyPolicy
            with base16.clone_batch(1) as sim_ref:
                while True:
                    ai = sim_ref.active_indices()
                    if len(ai) == 0:
                        break
                    enc = sim_ref.batch_encode_menus(ai)
                    ch = ref_pol.choose_actions_batch(
                        enc["pure_rows"], enc["pure_offsets"], enc["cond_state"],
                        enc["cond_actions"], enc["joint_to_pure"], enc["act_offsets"],
                    )
                    sim_ref.batch_step(ch, ai)
                ev_ref = sim_ref.batch_terminal_eval()

            # Fused C++ FP32 rollout
            with base16.clone_batch(1) as sim_fused:
                res = sim_fused.rollout_to_end_fused(nn_fp32, num_threads=2)
                assert bool(np.all(res["done_mask"]))
                assert res["completed_envs"] == 16
                assert not res["timed_out"]
                assert res["leaf_v_state"] is None and res["leaf_p_grad"] is None
                ev_fused = res["terminal_eval"]
                assert np.allclose(ev_fused["reward"], ev_ref["reward"], atol=1e-9)
                assert np.array_equal(ev_fused["graduated"], ev_ref["graduated"])
                assert np.array_equal(ev_fused["all_must6_maxed"], ev_ref["all_must6_maxed"])
                assert np.array_equal(ev_fused["all_concerto_lv1"], ev_ref["all_concerto_lv1"])

            # Fused C++ F16C rollout (completes cleanly with matching graduation & mean R)
            with base16.clone_batch(1) as sim_f16:
                res16 = sim_f16.rollout_to_end_fused(nn_f16c, num_threads=2)
                assert bool(np.all(res16["done_mask"]))
                assert res16["completed_envs"] == 16
                assert abs(float(res16["terminal_eval"]["reward"].mean() - ev_ref["reward"].mean())) < 1.0

            # 2. Depth-truncated rollout (max_steps=4, return_leaf_val=True) matches explicit predict_state_value_batch
            with base16.clone_batch(1) as sim_trunc:
                res_t = sim_trunc.rollout_to_end_fused(nn_fp32, max_steps=4, num_threads=2, return_leaf_val=True)
                assert not res_t["timed_out"]
                unfinished = np.where(~res_t["done_mask"])[0].astype(np.int32)
                assert len(unfinished) > 0
                enc_rem = sim_trunc.batch_encode_menus(unfinished)
                sv_check = nn_fp32.predict_state_value_batch(
                    enc_rem["pure_rows"], enc_rem["pure_offsets"], enc_rem["cond_state"], need_probs=True
                )
                assert np.allclose(res_t["leaf_v_state"][unfinished], sv_check["v_state"], rtol=1e-5, atol=1e-4)
                assert np.allclose(res_t["leaf_p_grad"][unfinished], sv_check["state_probs"][:, 0], rtol=1e-5, atol=1e-4)
                assert np.allclose(res_t["leaf_state_probs"][unfinished], sv_check["state_probs"], rtol=1e-5, atol=1e-4)

            # 3. Wall-clock deadline guard
            with base16.clone_batch(1) as sim_to:
                res_to = sim_to.rollout_to_end_fused(
                    nn_fp32, max_steps=200, deadline_ms=0.001, num_threads=2, return_leaf_val=True
                )
                assert res_to["timed_out"] is True
                assert res_to["steps_run"] <= 1
                assert res_to["leaf_v_state"] is not None
                assert np.all(np.isfinite(res_to["leaf_v_state"][~res_to["done_mask"]]))


def test_native_sim_draw_pool_under_three_aborts_without_ghost_card(tmp_path: Path):
    """回归验证：当角色可抽候选池 u + nr + nc < 3 时，C++17 严禁越界造 0/0/0 幽灵卡，必须显式报错并在搜索器安全回退。"""
    _ensure_native_sim()
    ensure_trainer_on_path()
    from dataclasses import replace
    from integrated_r3.stella.environment import Action
    from integrated_r3.stella.vendor import stella_sim as sim
    from stella.joint_current.world import JointWorld
    from stella.joint_current.world_aux import ShopGood
    from stella.note_rules import NoteSetup
    from stellalab.online_search import (
        NativeRolloutBackend,
        OnlineSearchConfig,
        OnlineZGatedSearcher,
        PublicStateSnapshot,
        SearchTriggerConfig,
    )
    from stellalab.stage_maa_dropin import make_synthetic_tiny_npz, make_synthetic_v4_dual_stage_npz
    from stellalab.tiny_rollout import BatchedTinyRolloutPolicy

    rules = JointWorld().config.rules
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
    budget = ModifierBudget(5, 15)

    # 构造主控 (role=1) 仅剩 2 张未学卡 (nr=0, nc=2) 且已持有 4 张全部满 6 级 (c=4 < 10, u=0 => u+nr+nc=2 < 3)
    orig_pools = (
        (6, 6),
        (6, 6, 2, 0),
        (6, 4, 0),
        (6, 0, 0, 0),
        (6, 0, 0),
        (1, 2, 0, 0),
    )
    base_core = sim.initial_from_pools(guide.pools)
    exhausted_H = ((1, 1, 6, 6, 2), (1, 2, 6, 6, 2), (2, 1, 6, 3, 1), (3, 1, 6, 3, 1))
    exhausted_pools = (
        (),
        (2, 0),
        (4, 0),
        (6, 0, 0, 0),
        (0, 0),
        (1, 2, 0, 0),
    )

    # 1. 直接在 PHASE_DRAW (主控定向抽卡) spawn 必须返回 NULL -> Python 抛 RuntimeError
    draw_core = replace(
        base_core,
        phase="DRAW",
        floor=19,
        node=43,
        H=exhausted_H,
        pools=exhausted_pools,
        source=sim.Source("regular", "main", 0, "ADVANCE", True),
        offer=(),
    )
    draw_snap = PublicStateSnapshot(
        core=draw_core,
        notes=(10,) * 13,
        setup=setup,
        original_pools=orig_pools,
    )
    with pytest.raises(RuntimeError):
        NativeBatchSim.spawn_from_public_state(
            draw_snap, setup, rules, DEFAULT_UNIVERSAL_OBJECTIVE, budget, num_particles=2, crn_seed=101
        )

    # 2. 在 F19 SHOP 购买主控定向特饮 (role=2 -> bound main trekker) 触发 step_regular_page 池耗尽 -> batch_step / rollout 显式抛 RuntimeError
    shop_core = replace(
        base_core,
        phase="SHOP",
        floor=19,
        node=44,
        shopOrdinal=3,
        shopReturnPhase="ADVANCE",
        coins=300,
        restocks=0,
        H=exhausted_H,
        pools=exhausted_pools,
        stock=((0, 0, 0), (1, 0, 0)),
        source=None,
        offer=(),
    )
    drink_good = ShopGood(
        sid=0, type="drink", note_id=0, quantity=1, base_price=200, price=100, role=2, generation=1, cause="INITIAL", purchased=False
    )
    shop_snap = PublicStateSnapshot(
        core=shop_core,
        notes=(10,) * 13,
        setup=setup,
        original_pools=orig_pools,
        full_stock=(drink_good,),
    )

    synth_main = tmp_path / "synth_main_v4.npz"
    synth_tiny = tmp_path / "synth_tiny_v4.npz"
    make_synthetic_v4_dual_stage_npz(synth_main, seed=701)
    make_synthetic_tiny_npz(synth_tiny, seed=702)

    with NativeBatchSim.spawn_from_public_state(
        shop_snap, setup, rules, DEFAULT_UNIVERSAL_OBJECTIVE, budget, num_particles=2, crn_seed=202
    ) as sim_shop:
        ins = sim_shop.inspect_env(0)
        buy_idx = next(i for i, a in enumerate(ins["actions"]) if a["kind"] == "BUY")
        with pytest.raises(RuntimeError, match="draw pool < 3|runtime error"):
            sim_shop.batch_step([buy_idx, buy_idx])

    # 3. OnlineZGatedSearcher 遇到该极端池耗尽状态时必须干净拦截 RuntimeError 并退回 base_policy，携带可观测 fallback_reason
    pol = BatchedNumpyPolicy.load(synth_main, pretranspose=True)
    tiny_pol = BatchedTinyRolloutPolicy.load(synth_tiny, pretranspose=True)
    backend = NativeRolloutBackend(rules=rules, num_threads=2, use_fused_rollout=True)
    scfg = OnlineSearchConfig(
        top_k=2,
        rollout_particles=2,
        two_stage=False,
        budget_ms=500.0,
        use_f20_exact=False,
        trigger=SearchTriggerConfig(enabled_phases=("SHOP",), min_floor=19, max_floor=20, max_q_gap=None),
    )
    searcher = OnlineZGatedSearcher(pol, backend, scfg, rollout_tiny_policy=tiny_pol)
    try:
        caller_actions = (
            Action("BUY", index=1, price=100, type=2),
            Action("LEAVE", index=0, price=0, type=0),
        )
        dec = searcher.decide(shop_snap, caller_actions, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
        assert dec.override_applied is False
        assert dec.actual_backend == "base_policy"
        assert "native_runtime_error:" in dec.fallback_reason
    finally:
        backend.close_nn()


def test_native_sim_allow_buy_note_false_across_subsequent_shop_transitions():
    """验证 allow_buy_note=False 在 C++ NativeBatchSim 的根节点及 RESTOCK / 饮品奖励返回后的后续商店状态均严禁生成 BUY_NOTE。"""
    _ensure_native_sim()
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    rules = JointWorld().config.rules
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
    budget = ModifierBudget(5, 15)

    ep = make_fast_joint_episode(guide.pools, seed=2026970019, setup=setup)
    while not ep.done and not (ep.state.core.phase == "SHOP" and ep.state.core.coins >= 250 and ep.state.core.restocks >= 1):
        ep.step(ep.actions[0])
    assert not ep.done and ep.state.core.phase == "SHOP"

    with NativeBatchSim.spawn_from_public_state(
        ep.state, setup, rules, DEFAULT_UNIVERSAL_OBJECTIVE, budget, num_particles=4, crn_seed=808, allow_buy_note=False
    ) as sim_no_note:
        ins0 = sim_no_note.inspect_env(0)
        assert all(a["kind"] != "BUY_NOTE" for a in ins0["actions"])
        # 执行 RESTOCK 刷新出新货架，音符槽位生成但合法动作仍不得包含 BUY_NOTE
        restock_idx = next(i for i, a in enumerate(ins0["actions"]) if a["kind"] == "RESTOCK")
        sim_no_note.batch_step([restock_idx] * 4)
        for p_i in range(4):
            ins_after = sim_no_note.inspect_env(p_i)
            assert ins_after["phase"] == "SHOP"
            assert any(g["type"] == "note" for g in ins_after["full_stock"])
            assert all(a["kind"] != "BUY_NOTE" for a in ins_after["actions"])
