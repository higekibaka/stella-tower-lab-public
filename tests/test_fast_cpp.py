"""C++17 原生加速核 (`stella_fast`) 与 `FastJointEpisode` 逐比特对拍及加速比实测单测。"""
from __future__ import annotations

import os
from random import Random
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import ensure_trainer_on_path, fast_bridge
from stellalab.env import encode_pure_actions_flex, make_joint_episode
from stellalab.fast_env import make_fast_joint_episode
from stellalab.features_joint import COND_ACTION_DIM, COND_STATE_DIM, encode_joint_menu
from stellalab.modifiers import (
    PotentialItem,
    extract_concerto_tables,
    optimize_notes_with_melody,
    optimize_potentials_with_brew,
)
from stellalab.objectives import ModifierBudget
from stellalab.presets_full import draw_setup_for_element, load_meta_32_presets
from stellalab.teams import build_light_dust_guide_spec


def _ensure_native():
    if not fast_bridge.is_native_available():
        pytest.skip("stella_fast native library not built; run scripts/build_native.py first")


def test_cpp_brew_and_melody_500_random_zero_error():
    """对拍 500 组随机潜能修补与多溢出 (>99) 音符修补：C++17 vs 纯 Python 必须 0 误差！"""
    _ensure_native()
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld

    world = JointWorld()
    rules = world.config.rules
    guide = build_light_dust_guide_spec()
    all_groups = [extract_concerto_tables(rules, main_d) for main_d, _ in guide.loadout_variants]

    rng = Random(20261207)

    # 1. 500 组随机潜能修补 (brew) 对拍
    for case_i in range(500):
        n_items = 36
        items = []
        for s in range(n_items):
            role = (s // 12) + 1
            quality = 1 if (s % 12) < 3 else 2
            target = rng.choice([0, 0, 2, 4, 6, 6])
            actual = rng.randint(0, 6)
            pw = rng.choice([0.0, 0.0, 0.0, 3.5])
            items.append(
                PotentialItem(
                    slot_id=s,
                    role=role,
                    quality=quality,
                    target=target,
                    actual=actual,
                    priority_weight=pw,
                    must_max6=(target == 6),
                )
            )
        budget = rng.choice([0, 2, 5, 8])
        py_res = optimize_potentials_with_brew(items, budget=budget)
        cpp_res = fast_bridge.optimize_potentials_with_brew_fast(items, budget=budget)
        assert cpp_res == py_res, f"Brew mismatch at case {case_i}:\nPY={py_res}\nCPP={cpp_res}"

    # 2. 500 组随机音符修补 (melody)，刻意注入大量 >99 单/多溢出维度覆盖全部溢出子集分支！
    for case_i in range(500):
        groups = all_groups[case_i % len(all_groups)]
        notes = []
        for j in range(13):
            u = rng.random()
            if u < 0.18:
                notes.append(rng.randint(100, 118))  # 溢出 >99 维度
            elif u < 0.45:
                notes.append(0)
            else:
                notes.append(rng.randint(1, 32))
        budget = rng.choice([0, 5, 10, 15, 20])
        g_weights = None if (case_i % 3 != 0) else tuple(rng.uniform(0.5, 2.0) for _ in range(len(groups)))
        py_res = optimize_notes_with_melody(notes, groups, budget=budget, group_extra_weights=g_weights)
        cpp_res = fast_bridge.optimize_notes_with_melody_fast(notes, groups, budget=budget, group_extra_weights=g_weights)
        assert cpp_res == py_res, f"Melody mismatch at case {case_i} notes={notes} budget={budget}:\nPY={py_res}\nCPP={cpp_res}"


def test_cpp_20_full_episodes_feature_parity_fast_env_and_speedup():
    """对拍 20 局完整星塔对局 (>1,500 步)：pure_rows/cond_state/cond_actions <1e-5 + FastJointEpisode 逐比特一致 + 加速比实测。"""
    _ensure_native()
    ensure_trainer_on_path()
    from integrated_r3.stella.environment import legal_actions as pure_legal_fn
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    world = JointWorld()
    rules = world.config.rules
    guide = build_light_dust_guide_spec()
    meta32 = load_meta_32_presets()

    # 构造 24 局混合任务：12 局光尘沙 + 12 局六属 Meta32（覆盖 >1,500 步全阶段对拍）
    tasks = []
    for i in range(12):
        main_d, aux_d = guide.loadout_variants[i % len(guide.loadout_variants)]
        setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
        tasks.append((f"ld_{i}", guide.pools, setup, 2026993000 + i))
    for i in range(12):
        m = meta32[i % len(meta32)]
        setup = draw_setup_for_element(2026994000 + i, m.tower, m.lead_element, rules, disc_eet=m.element_eet)
        tasks.append((m.team_id, m.pools, setup, 2026994000 + i))

    total_steps = 0
    max_err_pure = 0.0
    max_err_state = 0.0
    max_err_act = 0.0
    saw_slot_warn = False

    # 1. 逐局逐步骤对拍（含 CRN clone 逐比特校验）
    for idx, (tid, pools, setup, seed) in enumerate(tasks):
        ep_py = make_joint_episode(pools, seed=seed, setup=setup, name=tid)
        ep_fast = make_fast_joint_episode(pools, seed=seed, setup=setup, name=tid)
        budget = ModifierBudget(5, 15) if (idx % 2 == 0) else ModifierBudget(0, 0)
        act_rng = Random(seed ^ 0x55AA55)

        cloned_checked = False
        while not ep_py.done:
            assert not ep_fast.done
            assert ep_fast.state.core == ep_py.state.core
            assert ep_fast.state.notes == ep_py.state.notes
            assert ep_fast.actions == ep_py.actions

            acts = ep_py.actions
            f_py = encode_joint_menu(ep_py.state, acts, rules, budget, pure_legal_actions_fn=pure_legal_fn, use_fast_cpp=False)
            f_cpp = encode_joint_menu(ep_fast.state, acts, rules, budget, pure_legal_actions_fn=pure_legal_fn, use_fast_cpp=True)

            assert f_cpp["cond_state"].shape == (COND_STATE_DIM,)
            assert f_cpp["cond_actions"].shape == (len(acts), COND_ACTION_DIM)
            assert np.array_equal(f_cpp["joint_to_pure"], f_py["joint_to_pure"])

            err_p = float(np.max(np.abs(f_cpp["pure_rows"] - f_py["pure_rows"])))
            err_s = float(np.max(np.abs(f_cpp["cond_state"] - f_py["cond_state"])))
            err_a = float(np.max(np.abs(f_cpp["cond_actions"] - f_py["cond_actions"])))
            if err_p > max_err_pure:
                max_err_pure = err_p
            if err_s > max_err_state:
                max_err_state = err_s
            if err_a > max_err_act:
                max_err_act = err_a
            assert err_p < 1e-5, f"pure_rows mismatch {err_p} at {tid} step={total_steps} phase={ep_py.state.core.phase}"
            assert err_s < 1e-5, f"cond_state mismatch {err_s} at {tid} step={total_steps} phase={ep_py.state.core.phase}"
            assert err_a < 1e-5, f"cond_actions mismatch {err_a} at {tid} step={total_steps} phase={ep_py.state.core.phase}"

            if len(acts) > 0 and (f_cpp["cond_actions"][:, 79] > 0.0).any():
                saw_slot_warn = True

            # 在中途对拍一次 CRN clone + RNG 覆写分叉一致性
            if not cloned_checked and ep_py.state.core.floor >= 10 and len(acts) > 1:
                c_py = ep_py.clone()
                c_fast = ep_fast.clone()
                c_py._rng = Random(1234567)
                c_py._note_rng = Random(7654321)
                c_fast._rng = Random(1234567)
                c_fast._note_rng = Random(7654321)
                c_py.step(acts[-1])
                c_fast.step(acts[-1])
                assert c_fast.state.core == c_py.state.core
                assert c_fast.state.notes == c_py.state.notes
                cloned_checked = True

            chosen = acts[act_rng.randrange(len(acts))]
            ep_py.step(chosen)
            ep_fast.step(chosen)
            total_steps += 1

        assert ep_fast.done
        assert ep_fast.state.core == ep_py.state.core
        assert ep_fast.state.notes == ep_py.state.notes
        assert ep_fast.steps == ep_py.steps

    assert total_steps >= 1500, f"Expected >=1500 steps across 20 games, got {total_steps}"
    assert saw_slot_warn

    # 2. 单独核验 encode_pure_actions_fast 接口
    ep0 = make_fast_joint_episode(tasks[0][1], seed=tasks[0][3], setup=tasks[0][2])
    pa0 = pure_legal_fn(ep0.state.core)
    p_py = encode_pure_actions_flex(ep0.state.core, pa0)
    p_cpp = fast_bridge.encode_pure_actions_fast(ep0.state.core, pa0)
    assert float(np.max(np.abs(p_cpp - p_py))) < 1e-5

    # 3. 单核实测总加速比（20 局完整编码+推演：纯 Python vs C++17 + FastJointEpisode）
    budget515 = ModifierBudget(5, 15)

    t0 = perf_counter()
    py_steps = 0
    for tid, pools, setup, seed in tasks:
        ep = make_joint_episode(pools, seed=seed, setup=setup, name=tid)
        r = Random(seed ^ 0x1122)
        while not ep.done:
            acts = ep.actions
            if len(acts) > 1:
                encode_joint_menu(ep.state, acts, rules, budget515, pure_legal_actions_fn=pure_legal_fn, use_fast_cpp=False)
            ep.step(acts[r.randrange(len(acts))])
            py_steps += 1
    t_py = perf_counter() - t0

    t1 = perf_counter()
    cpp_steps = 0
    for tid, pools, setup, seed in tasks:
        ep = make_fast_joint_episode(pools, seed=seed, setup=setup, name=tid)
        r = Random(seed ^ 0x1122)
        while not ep.done:
            acts = ep.actions
            if len(acts) > 1:
                encode_joint_menu(ep.state, acts, rules, budget515, pure_legal_actions_fn=pure_legal_fn, use_fast_cpp=True)
            ep.step(acts[r.randrange(len(acts))])
            cpp_steps += 1
    t_cpp = perf_counter() - t1

    assert py_steps == cpp_steps
    speedup = t_py / max(1e-9, t_cpp)
    n_games = len(tasks)
    print(
        f"\n[C++17+FastEnv Benchmark] {n_games} games ({py_steps} steps): "
        f"Py={t_py*1000:.1f}ms ({t_py*1000/n_games:.2f}ms/ep) vs "
        f"C++17={t_cpp*1000:.1f}ms ({t_cpp*1000/n_games:.2f}ms/ep) | "
        f"Speedup={speedup:.2f}x | "
        f"max_err(pure={max_err_pure:.2e}, state={max_err_state:.2e}, act={max_err_act:.2e})"
    )
    min_speedup = 3.0 if os.environ.get("STELLA_STRICT_BENCH", "").strip() == "1" else 1.5
    assert speedup >= min_speedup, f"Expected significant speedup (>={min_speedup:.1f}x) from C++17+FastEnv, got {speedup:.2f}x"
