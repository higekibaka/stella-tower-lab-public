"""CN 2.0.0 实机事件 `SKIP_EVENT` 合法动作对齐与 Python / C++17 全塔逐比特对拍测试。"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from random import Random
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import ensure_trainer_on_path, maa_data_file, native_sim
from stellalab.env import make_joint_episode
from stellalab.event_parity import (
    ALL_EVENT_IDS,
    EVENTS_ALLOWING_SKIP,
    EVENTS_ALLOWING_SKIP_BITMASK,
    EVENTS_MANDATORY_CHOICE,
    LIVE_EVENT_SPECS,
    NOTE_MENU_EVENT_IDS,
    QUIZ_EVENT_IDS,
    align_joint_to_pure_indices,
    event_allows_skip,
    filter_live_event_actions,
)
from stellalab.fast_env import make_fast_joint_episode
from stellalab.features_joint import COND_ACTION_DIM, COND_STATE_DIM, encode_joint_menu
from stellalab.native_sim import NativeBatchSim, PURE_FEATURE_DIM
from stellalab.objectives import (
    DEFAULT_UNIVERSAL_OBJECTIVE,
    ModifierBudget,
    evaluate_terminal_state,
)
from stellalab.presets_full import draw_setup_for_element, load_meta_32_presets
from stellalab.teams import build_light_dust_guide_spec

DEV_SEED = 2026970000


def _ensure_native_sim() -> None:
    if not native_sim.is_native_sim_available():
        pytest.skip("stella_sim_native not built; run scripts/build_native.py first")


def test_authoritative_event_table_matches_live_maa_and_sim():
    """直接核对 MaaStellaSora `event_rules.json` 与 `stella_sim.EVENT_DATA`：覆盖全部 101..128 且 0 跳过按钮。"""
    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim

    rules_path = maa_data_file("event_rules.json")
    assert rules_path.is_file(), f"Missing {rules_path}"
    rules = json.loads(rules_path.read_text(encoding="utf-8"))

    menus = {int(k): v for k, v in rules["menus"].items()}
    note_menus = {int(m["event_id"]): m for m in rules["note_menus"]}
    quiz_rules = {int(q["event_id"]): q for q in rules["quiz_rules"]}

    assert ALL_EVENT_IDS == frozenset(range(101, 129))
    assert set(menus) | set(note_menus) | set(quiz_rules) == set(range(101, 129))
    assert set(sim.EVENT_DATA.keys()) == set(range(101, 129))
    assert EVENTS_ALLOWING_SKIP == frozenset()
    assert EVENTS_MANDATORY_CHOICE == frozenset(range(101, 129))
    assert EVENTS_ALLOWING_SKIP_BITMASK == 0
    assert QUIZ_EVENT_IDS == frozenset((114, 115, 116))
    assert NOTE_MENU_EVENT_IDS == frozenset((107, 108))

    for eid in range(101, 129):
        spec = LIVE_EVENT_SPECS[eid]
        assert not event_allows_skip(eid)
        assert not spec.allows_skip
        assert spec.has_free_option

        if eid in menus:
            rule_opts = tuple(sorted(int(x) for x in menus[eid]["options"]))
            assert spec.source == "menu"
            assert spec.visible_count == int(menus[eid]["visible_count"])
            assert spec.option_ids == rule_opts
            assert 0 not in rule_opts
        elif eid in note_menus:
            nm = note_menus[eid]
            rule_opts = tuple(
                sorted(
                    [int(o["option_id"]) for o in nm["options"].values()]
                    + [int(k) for k in nm.get("other_options", {})]
                )
            )
            assert spec.source == "note_menu"
            assert spec.visible_count == int(nm["visible_count"])
            assert spec.option_ids == rule_opts
            assert 0 not in rule_opts
        else:
            qr = quiz_rules[eid]
            assert spec.source == "quiz"
            assert spec.option_ids == (int(qr["correct_option_id"]),)
            assert int(qr["correct_option_id"]) != 0

        # Confirm every event in sim.EVENT_DATA has at least one 0-coin, 0-note-payment option
        sim_opts = sim.EVENT_DATA[eid][2]
        free_opts = [
            oid for oid, (cost, _outcomes) in sim_opts.items()
            if oid != 0 and cost == 0 and oid not in (10301, 10401)
        ]
        assert free_opts, f"Event {eid} unexpectedly has no 0-cost/0-note option!"

        dom_drops_0 = any(loser == 0 for _winner, loser in sim.DOMINANCE.get(eid, ()))
        assert spec.pure_dominance_drops_skip == dom_drops_0


def test_all_28_events_python_and_native_sim_parity():
    """逐一构造全部 28 个事件（101..128）公开态：核验 `eventOptions` 保留 0、过滤 `SKIP_EVENT`、特征零误差与 legacy 开关。"""
    _ensure_native_sim()
    ensure_trainer_on_path()
    from integrated_r3.stella.environment import legal_actions as pure_legal_fn
    from integrated_r3.stella.vendor import stella_sim as sim
    from stella.joint_current.world import JointRoot, JointWorld, legal_actions as world_legal_actions
    from stella.joint_current.world_aux import actual_event_menu
    from stella.note_rules import NoteSetup

    world = JointWorld()
    rules = world.config.rules
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
    base_core = sim.initial_from_pools(guide.pools)
    budget = ModifierBudget(5, 15)

    for eid in range(101, 129):
        menu_rng = Random(DEV_SEED + eid)
        options, ordered = actual_event_menu(eid, menu_rng)
        assert 0 in options, f"actual_event_menu({eid}) must include 0 for Cadenza-II pure_core parity"

        core = replace(
            base_core,
            phase="EVENT",
            node=5,
            floor=2,
            coins=400,
            eventId=eid,
            eventOptions=options,
            seen=() if eid == 121 else (eid,),
        )
        root = JointRoot(
            core,
            (12,) * 13,
            setup,
            guide.pools,
            2.0,
            event_display_order=ordered,
            event_menu_complete=eid not in (114, 115, 116),
        )
        raw_acts = world_legal_actions(root, world.config)
        assert any(a.kind == "SKIP_EVENT" for a in raw_acts)

        strict_acts = filter_live_event_actions(core, raw_acts, strict_live_events=True)
        legacy_acts = filter_live_event_actions(core, raw_acts, strict_live_events=False)
        assert legacy_acts == raw_acts
        assert len(strict_acts) == len(raw_acts) - 1
        assert all(a.kind != "SKIP_EVENT" for a in strict_acts)

        # Verify pure_actions & joint_to_pure helper consistency
        pure_acts = tuple(pure_legal_fn(core))
        j2p_expected = align_joint_to_pure_indices(strict_acts, pure_acts)

        # C++17 strict_live_events=True (default)
        with NativeBatchSim.spawn_from_public_state(
            root, setup, rules, DEFAULT_UNIVERSAL_OBJECTIVE, budget, num_particles=2, crn_seed=DEV_SEED + eid
        ) as nsim:
            snap = nsim.inspect_env(0)
            assert 0 in snap["eventOptions"], f"Event {eid}: C++ must keep 0 in ev_options!"
            assert snap["eventOptions"] == core.eventOptions
            assert len(snap["actions"]) == len(strict_acts)
            assert all(a["kind"] != "SKIP_EVENT" for a in snap["actions"])
            for ca, pa in zip(snap["actions"], strict_acts):
                assert (ca["kind"], ca["index"], ca["price"], ca["type"]) == (pa.kind, pa.index, pa.price, pa.type)
            assert snap["joint_to_pure"] == j2p_expected

            enc_c = nsim.batch_encode_menus([0])
            enc_py = encode_joint_menu(
                root, strict_acts, rules, budget, pure_legal_actions_fn=pure_legal_fn, use_fast_cpp=False
            )
            assert enc_c["cond_state"].shape == (1, COND_STATE_DIM)
            assert enc_c["cond_actions"].shape == (len(strict_acts), COND_ACTION_DIM)
            assert enc_c["pure_rows"].shape == enc_py["pure_rows"].shape
            assert enc_c["pure_rows"].shape[1] == PURE_FEATURE_DIM
            assert np.array_equal(enc_c["joint_to_pure"], enc_py["joint_to_pure"])
            assert float(np.max(np.abs(enc_c["cond_state"][0] - enc_py["cond_state"]))) == 0.0
            assert float(np.max(np.abs(enc_c["cond_actions"] - enc_py["cond_actions"]))) == 0.0
            assert float(np.max(np.abs(enc_c["pure_rows"] - enc_py["pure_rows"]))) <= float(np.ldexp(1.0, -24))

            # Specifically verify Event 107 retains non-zero Cadenza-II root state row
            if eid == 107:
                assert enc_c["pure_rows"].shape == (1, PURE_FEATURE_DIM)
                assert float(np.abs(enc_c["pure_rows"][0, :809]).sum()) > 10.0
                assert list(enc_c["joint_to_pure"]) == [-1, -1, -1]

            # Dynamic toggle + clone inheritance check (copy-on-write isolation)
            with nsim.clone_batch(1) as cloned_strict:
                nsim.set_strict_live_events(False)
                snap_leg = nsim.inspect_env(0)
                assert any(a["kind"] == "SKIP_EVENT" for a in snap_leg["actions"])
                assert len(snap_leg["actions"]) == len(raw_acts)
                # Cloned handle must remain isolated & strict!
                snap_clone = cloned_strict.inspect_env(0)
                assert all(a["kind"] != "SKIP_EVENT" for a in snap_clone["actions"])

        # C++17 strict_live_events=False explicit opt-out
        with NativeBatchSim.spawn_from_public_state(
            root,
            setup,
            rules,
            DEFAULT_UNIVERSAL_OBJECTIVE,
            budget,
            num_particles=1,
            crn_seed=DEV_SEED + eid,
            strict_live_events=False,
        ) as nsim_legacy:
            snap_l = nsim_legacy.inspect_env(0)
            assert len(snap_l["actions"]) == len(raw_acts)
            assert any(a["kind"] == "SKIP_EVENT" for a in snap_l["actions"])


def test_deadlock_safety_fallback_when_no_non_skip_legal():
    """防死锁安全兜底：合成状态下无任何可执行非跳过选项时，Python 与 C++17 均必须保留 `SKIP_EVENT` 且可正常推进。"""
    _ensure_native_sim()
    ensure_trainer_on_path()
    from integrated_r3.stella.environment import legal_actions as pure_legal_fn
    from integrated_r3.stella.vendor import stella_sim as sim
    from stella.joint_current.world import JointRoot, JointWorld, legal_actions as world_legal_actions
    from stella.note_rules import NoteSetup

    world = JointWorld()
    rules = world.config.rules
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
    base_core = sim.initial_from_pools(guide.pools)
    budget = ModifierBudget(5, 15)

    cases = [
        # (label, eventId, eventOptions, coins, notes, event_disabled)
        ("unaffordable_coin_option", 101, (10101, 0), 0, (10,) * 13, ()),
        ("unaffordable_note_payment", 104, (10401, 0), 0, (0,) * 13, ()),
        ("all_non_skip_disabled", 114, (11401, 11402, 0), 200, (10,) * 13, (11401, 11402)),
    ]
    for label, eid, ev_opts, coins, notes, ev_dis in cases:
        core = replace(
            base_core,
            phase="EVENT",
            node=5,
            floor=2,
            coins=coins,
            eventId=eid,
            eventOptions=ev_opts,
            seen=(eid,),
        )
        root = JointRoot(core, notes, setup, guide.pools, 2.0, event_disabled=ev_dis)
        raw_acts = world_legal_actions(root, world.config)
        filtered = filter_live_event_actions(core, raw_acts, strict_live_events=True)
        assert len(filtered) == 1 and filtered[0].kind == "SKIP_EVENT", f"{label}: Python fallback failed"

        with NativeBatchSim.spawn_from_public_state(
            root, setup, rules, DEFAULT_UNIVERSAL_OBJECTIVE, budget, num_particles=1, crn_seed=DEV_SEED + 999
        ) as nsim:
            snap = nsim.inspect_env(0)
            assert len(snap["actions"]) == 1, f"{label}: C++ fallback failed: {snap['actions']}"
            assert snap["actions"][0]["kind"] == "SKIP_EVENT"

            enc_c = nsim.batch_encode_menus([0])
            enc_py = encode_joint_menu(
                root, filtered, rules, budget, pure_legal_actions_fn=pure_legal_fn, use_fast_cpp=False
            )
            assert np.array_equal(enc_c["joint_to_pure"], enc_py["joint_to_pure"])
            assert float(np.max(np.abs(enc_c["cond_state"][0] - enc_py["cond_state"]))) == 0.0
            assert float(np.max(np.abs(enc_c["cond_actions"] - enc_py["cond_actions"]))) == 0.0
            assert float(np.max(np.abs(enc_c["pure_rows"] - enc_py["pure_rows"]))) <= float(np.ldexp(1.0, -24))

            # Stepping SKIP_EVENT must cleanly exit EVENT phase without deadlock
            nsim.batch_step([0], [0])
            snap_after = nsim.inspect_env(0)
            assert snap_after["phase"] != "EVENT"
            assert snap_after["eventId"] == 0


def test_32_multi_team_episodes_dev_seed_bit_exact_parity():
    """DEV_SEED=2026970000 上 36 局多队全塔对拍：make_joint_episode / FastJointEpisode / NativeBatchSim 100% 逐比特一致。"""
    _ensure_native_sim()
    ensure_trainer_on_path()
    from integrated_r3.stella.environment import legal_actions as pure_legal_fn
    from integrated_r3.stella.vendor import stella_sim as sim
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    world = JointWorld()
    rules = world.config.rules
    guide = build_light_dust_guide_spec()
    meta32 = load_meta_32_presets()

    # 36 局（>=32）：12 局光尘沙 + 24 局六属 Meta32，严格使用 DEV_SEED=2026970000
    tasks = []
    for i in range(12):
        main_d, aux_d = guide.loadout_variants[i % len(guide.loadout_variants)]
        setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
        budget = ModifierBudget(5, 15) if (i % 2 == 0) else ModifierBudget(0, 0)
        obj_cfg = guide.objective if (i % 3 == 0) else DEFAULT_UNIVERSAL_OBJECTIVE
        tasks.append((f"ld_{i}", guide.pools, setup, DEV_SEED + i, budget, obj_cfg))
    for i in range(24):
        m = meta32[(i * 5) % len(meta32)]
        setup = draw_setup_for_element(DEV_SEED + 100 + i, m.tower, m.lead_element, rules, disc_eet=m.element_eet)
        budget = ModifierBudget(5, 15) if (i % 2 == 0) else ModifierBudget(0, 0)
        tasks.append((m.team_id, m.pools, setup, DEV_SEED + 100 + i, budget, DEFAULT_UNIVERSAL_OBJECTIVE))

    total_steps = 0
    total_events = 0
    event_counts: dict[int, int] = {}
    max_err_state = 0.0
    max_err_act = 0.0
    max_err_pure = 0.0
    max_err_r = 0.0
    checked_skip_rejected = False

    for tid, pools, setup, seed, budget, obj_cfg in tasks:
        ep_py = make_joint_episode(pools, seed=seed, setup=setup, name=tid)
        ep_fast = make_fast_joint_episode(pools, seed=seed, setup=setup, name=tid)
        with NativeBatchSim.create_episodes(
            pools, setup, rules, [seed], objective_cfg=obj_cfg, budget=budget
        ) as nsim:
            act_rng = Random(seed ^ 0x5EED1234)
            step_i = 0
            while not ep_fast.done:
                assert not ep_py.done
                assert ep_py.state.core == ep_fast.state.core
                assert ep_py.state.notes == ep_fast.state.notes
                assert ep_py.actions == ep_fast.actions

                snap = nsim.inspect_env(0)
                acts = ep_fast.actions
                assert len(snap["actions"]) == len(acts)
                for ca, pa in zip(snap["actions"], acts):
                    assert (ca["kind"], ca["index"], ca["price"], ca["type"]) == (
                        pa.kind, pa.index, pa.price, pa.type
                    )

                if ep_fast.state.core.phase == "EVENT":
                    eid = ep_fast.state.core.eventId
                    total_events += 1
                    event_counts[eid] = event_counts.get(eid, 0) + 1
                    assert 0 in ep_fast.state.core.eventOptions
                    assert 0 in snap["eventOptions"]
                    assert all(a.kind != "SKIP_EVENT" for a in acts), f"Unexpected SKIP_EVENT on event {eid}"
                    assert all(a["kind"] != "SKIP_EVENT" for a in snap["actions"])

                    # Verify stepping illegal SKIP_EVENT raises ValueError on both Python episode wrappers
                    if not checked_skip_rejected:
                        bad_skip = sim.Action("SKIP_EVENT", 0, 0, eid)
                        with pytest.raises(ValueError):
                            ep_fast.clone().step(bad_skip)
                        with pytest.raises(ValueError):
                            ep_py.clone().step(bad_skip)
                        checked_skip_rejected = True

                enc_c = nsim.batch_encode_menus([0])
                enc_py = encode_joint_menu(
                    ep_fast.state, acts, rules, budget, pure_legal_actions_fn=pure_legal_fn, use_fast_cpp=False
                )
                assert np.array_equal(enc_c["joint_to_pure"], enc_py["joint_to_pure"])
                err_s = float(np.max(np.abs(enc_c["cond_state"][0] - enc_py["cond_state"])))
                err_a = float(np.max(np.abs(enc_c["cond_actions"] - enc_py["cond_actions"]))) if acts else 0.0
                err_p = float(np.max(np.abs(enc_c["pure_rows"] - enc_py["pure_rows"])))
                max_err_state = max(max_err_state, err_s)
                max_err_act = max(max_err_act, err_a)
                max_err_pure = max(max_err_pure, err_p)
                assert err_s == 0.0, f"{tid} step={step_i}: cond_state err={err_s}"
                assert err_a == 0.0, f"{tid} step={step_i}: cond_actions err={err_a}"
                assert err_p <= float(np.ldexp(1.0, -24)), f"{tid} step={step_i}: pure_rows err={err_p}"

                chosen_idx = act_rng.randrange(len(acts))
                chosen_act = acts[chosen_idx]
                ep_py.step(chosen_act)
                ep_fast.step(chosen_act)
                done_mask = nsim.batch_step([chosen_idx], [0])
                assert bool(done_mask[0]) == ep_fast.done
                step_i += 1
                total_steps += 1

            assert ep_py.done
            ev_py = evaluate_terminal_state(
                ep_fast.state.core.H,
                ep_fast.state.core.pools,
                ep_fast.state.notes,
                setup.main_disc_ids,
                rules,
                budget,
                obj_cfg,
            )
            ev_c = nsim.batch_terminal_eval()
            err_r = abs(float(ev_c["reward"][0]) - float(ev_py.tiered_reward))
            max_err_r = max(max_err_r, err_r)
            assert err_r == 0.0, f"{tid}: terminal reward err={err_r}"
            assert bool(ev_c["graduated"][0]) == ev_py.mod_graduated
            assert bool(ev_c["all_must6_maxed"][0]) == ev_py.mod_all_must6
            assert bool(ev_c["all_concerto_lv1"][0]) == ev_py.mod_all_concerto_lv1

    assert checked_skip_rejected
    assert total_steps >= 1600
    assert total_events >= 100
    for key_eid in (107, 114, 117, 120):
        assert event_counts.get(key_eid, 0) >= 1, (
            f"Expected event {key_eid} to appear in 36 DEV episodes, counts={sorted(event_counts.items())}"
        )
    print(
        f"\n[Event Parity 36 eps / {total_steps} steps / {total_events} events] "
        f"cond_state={max_err_state:.1e} cond_actions={max_err_act:.1e} "
        f"pure_rows={max_err_pure:.2e} R={max_err_r:.1e} "
        f"| key_events(107={event_counts[107]}, 114={event_counts[114]}, "
        f"117={event_counts[117]}, 120={event_counts[120]}) distinct={len(event_counts)}"
    )


def test_legacy_opt_out_parity_python_and_native():
    """验证 `strict_live_events=False` 保留历史行为，且三端（env / fast_env / NativeBatchSim）保持逐比特一致。"""
    _ensure_native_sim()
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    rules = JointWorld().config.rules
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
    budget = ModifierBudget(5, 15)

    ep_py = make_joint_episode(guide.pools, seed=DEV_SEED + 7, setup=setup, strict_live_events=False)
    ep_fast = make_fast_joint_episode(guide.pools, seed=DEV_SEED + 7, setup=setup, strict_live_events=False)
    saw_skip = False
    with NativeBatchSim.create_episodes(
        guide.pools, setup, rules, [DEV_SEED + 7], budget=budget, strict_live_events=False
    ) as nsim:
        while not ep_fast.done:
            assert ep_py.actions == ep_fast.actions
            snap = nsim.inspect_env(0)
            assert len(snap["actions"]) == len(ep_fast.actions)
            if ep_fast.state.core.phase == "EVENT":
                assert any(a.kind == "SKIP_EVENT" for a in ep_fast.actions)
                assert any(a["kind"] == "SKIP_EVENT" for a in snap["actions"])
                # Pick SKIP_EVENT to verify full transition parity
                skip_idx = next(i for i, a in enumerate(ep_fast.actions) if a.kind == "SKIP_EVENT")
                saw_skip = True
                ep_py.step(ep_fast.actions[skip_idx])
                ep_fast.step(ep_fast.actions[skip_idx])
                nsim.batch_step([skip_idx], [0])
            else:
                ep_py.step(ep_fast.actions[0])
                ep_fast.step(ep_fast.actions[0])
                nsim.batch_step([0], [0])
        assert ep_py.done and ep_fast.done
        assert ep_py.state.core == ep_fast.state.core
        assert ep_py.state.notes == ep_fast.state.notes
        assert nsim.inspect_env(0)["notes"] == ep_fast.state.notes
    assert saw_skip
