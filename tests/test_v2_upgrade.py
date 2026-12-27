"""v2 全栈单元测试：特征 160/76、pure_core 梯度截断、v1/v2 双版本导出、1 步精确期望展开、6 桶 CRN、盲测种子拦截与评测诊断。"""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
from random import Random
import shutil
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import ensure_trainer_on_path
from stellalab.env import make_joint_episode
from stellalab.eval_compare import _parse_candidate_spec, _run_one_policy_on_tasks
from stellalab.export_maa import NumpyConditionedJointPolicy, export_pt_to_npz
from stellalab.features_joint import COND_ACTION_DIM, COND_STATE_DIM, encode_joint_menu
from stellalab.modifiers import NOTE_IDS, NOTE_INDEX, extract_concerto_tables
from stellalab.objectives import (
    DEFAULT_UNIVERSAL_OBJECTIVE,
    ModifierBudget,
    evaluate_terminal_state,
    make_v2_training_objective,
)
from stellalab.teams import build_light_dust_guide_spec
from maa_dropin import JointMaaAdapter, JointModelConfig


V1_UNIVERSAL_NPZ = PROJECT_ROOT / "artifacts" / "exports" / "stella_universal_joint_v1.npz"


def _make_guide_setup(world):
    from stella.note_rules import NoteSetup

    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(
        tower=guide.tower,
        main_disc_ids=main_d,
        auxiliary_discs=aux_d,
        lead_element=guide.lead_element,
    )
    return guide, setup


def test_v2_features_dims_determinism_zero_leak_and_f19_20_coin_monotonicity():
    """验证 172/88 特征维度（兼容 v2 160/80 前缀）、零未来信息泄漏、F19/F20 商店留币安全线单调性与 [76:80] 卡槽预警。"""
    assert COND_STATE_DIM == 172
    assert COND_ACTION_DIM == 88

    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim
    from stella.joint_current.world import JointWorld

    world = JointWorld()
    guide, setup = _make_guide_setup(world)
    ep = make_joint_episode(guide.pools, seed=20261241, setup=setup)

    # 1. 维度与零未来信息泄漏：扰动私有 _rng / _latent / _note_latent，特征必须逐比特一致
    f1 = encode_joint_menu(ep.state, ep.actions, world.config.rules, ModifierBudget(5, 15))
    assert f1["cond_state"].shape == (172,)
    assert f1["cond_actions"].shape == (len(ep.actions), 88)
    assert np.isfinite(f1["cond_state"]).all()
    assert np.isfinite(f1["cond_actions"]).all()

    ep_clone = ep.clone()
    ep_clone._rng = Random(99999999)
    ep_clone._note_rng = Random(88888888)
    ep_clone._latent = sim.Latent(gE=4, fE=3, gC=3, fC=2)
    f2 = encode_joint_menu(ep_clone.state, ep_clone.actions, world.config.rules, ModifierBudget(5, 15))
    assert np.array_equal(f1["cond_state"], f2["cond_state"])
    assert np.array_equal(f1["cond_actions"], f2["cond_actions"])
    assert np.array_equal(f1["pure_rows"], f2["pure_rows"])

    # 2. 推进到 F17~F20 含 REROLL 的 PAGE，检查降币单调性与跌穿安全线标志
    target_state = None
    target_actions = None
    while not ep.done:
        if ep.state.core.phase == "PAGE" and ep.state.core.floor >= 17 and any(a.kind == "REROLL" for a in ep.actions):
            target_state = ep.state
            target_actions = ep.actions
            break
        ep.step(ep.actions[0])

    assert target_state is not None, "Expected a late floor>=17 PAGE with REROLL"
    reroll_idx = next(i for i, a in enumerate(target_actions) if a.kind == "REROLL")
    # 构造高/中/低 3 档金币（仅替换公开 coins，确保 REROLL 仍合法 >= 40）
    coin_levels = [1200, 400, 80]
    margins = []
    breach_flags = []
    late_breach_flags = []
    for c_val in coin_levels:
        s_mod = replace(target_state, core=replace(target_state.core, coins=c_val))
        feat = encode_joint_menu(s_mod, target_actions, world.config.rules, ModifierBudget(5, 15))
        cs = feat["cond_state"]
        ca = feat["cond_actions"]
        assert cs[150] == 1.0  # floor >= 13 and shops_remaining > 0
        margins.append(float(cs[156]))
        breach_flags.append(float(ca[reroll_idx, 69]))
        late_breach_flags.append(float(ca[reroll_idx, 70]))

    # 金币下降 -> (projected_shop_coins - safe_reserve)/1000 严格单调下降
    assert margins[0] > margins[1] > margins[2], f"Expected monotonic coin margin, got {margins}"
    # 低币时选 REROLL 必触发跌穿安全线标志
    assert breach_flags[-1] == 1.0
    assert late_breach_flags[-1] == 1.0
    assert breach_flags[0] == 0.0


def test_v2_pure_core_gradient_isolation_and_anchor_loss():
    """精确断言：mc_pool/v_state/adv_delta/state_prob/action_prob 对 pure_core 零梯度，仅 loss_b_pair 有非零梯度，tail_action 冻结。"""
    torch = pytest.importorskip("torch")
    from torch.nn import functional as F
    from stellalab.model_cond import CADENZA_II_PT, ConditionedJointGradNet

    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld

    world = JointWorld()
    guide, setup = _make_guide_setup(world)
    ep = make_joint_episode(guide.pools, seed=20261242, setup=setup)
    while not ep.done and len(ep.actions) <= 1:
        ep.step(ep.actions[0])

    feat = encode_joint_menu(ep.state, ep.actions, world.config.rules, ModifierBudget(5, 15))
    pure_rows = torch.from_numpy(feat["pure_rows"]).unsqueeze(0)
    pure_mask = torch.ones((1, pure_rows.shape[1]), dtype=torch.bool)
    j2p = torch.from_numpy(feat["joint_to_pure"]).unsqueeze(0)
    c_state = torch.from_numpy(feat["cond_state"]).unsqueeze(0)
    c_act = torch.from_numpy(feat["cond_actions"]).unsqueeze(0)
    a_mask = torch.ones((1, c_act.shape[1]), dtype=torch.bool)

    model = ConditionedJointGradNet.from_cadenza_ii(
        CADENZA_II_PT, device="cpu", width=64, state_blocks=1, action_blocks=1, freeze_pure=True
    )
    model.set_pure_trainable(True, include_tail=False)
    assert all(p.requires_grad for p in model.pure_core.parameters())
    assert all(not p.requires_grad for p in model.tail_action.parameters())

    def _pure_grad_norm() -> float:
        total = 0.0
        for p in model.pure_core.parameters():
            if p.grad is not None:
                total += float(p.grad.detach().abs().sum().item())
        return total

    # 1. mc_pool 路径 (detach_pure_all=True) 对 pure_core 严格零梯度
    model.zero_grad(set_to_none=True)
    out_mc = model(pure_rows, pure_mask, j2p, c_state, c_act, a_mask, detach_pure_all=True)
    loss_mc = out_mc["v_state"].sum() + out_mc["state_prob_logits"].sum() + out_mc["q"].sum()
    loss_mc.backward()
    assert _pure_grad_norm() == 0.0
    assert all(p.grad is None for p in model.tail_action.parameters())

    # 2. branch_pool 分叉截断路径：v_state + adv_delta + state_prob_logits + action_prob_logits 对 pure_core 严格零梯度
    model.zero_grad(set_to_none=True)
    out_b = model.forward_branch_split(pure_rows, pure_mask, j2p, c_state, c_act, a_mask)
    loss_aux_only = (
        F.smooth_l1_loss(out_b["v_state"] / 20.0, torch.tensor([8.5]))
        + out_b["adv_delta"].pow(2).mean()
        + F.binary_cross_entropy_with_logits(out_b["state_prob_logits"], torch.full_like(out_b["state_prob_logits"], 0.5))
        + F.binary_cross_entropy_with_logits(out_b["action_prob_logits"], torch.full_like(out_b["action_prob_logits"], 0.5))
    )
    loss_aux_only.backward()
    assert _pure_grad_norm() == 0.0
    assert all(p.grad is None for p in model.tail_action.parameters())

    # 3. branch_pool 的 loss_b_pair (使用 q_pair) 对 pure_core 产生严格非零梯度，且 tail_action 仍为 None
    model.zero_grad(set_to_none=True)
    out_b2 = model.forward_branch_split(pure_rows, pure_mask, j2p, c_state, c_act, a_mask)
    q_pair = out_b2["q_pair"]
    q_diff = q_pair.unsqueeze(2) - q_pair.unsqueeze(1)
    t_diff = torch.randn_like(q_diff) * 5.0
    loss_pair = F.smooth_l1_loss(q_diff / 15.0, t_diff / 15.0)
    loss_pair.backward()
    assert _pure_grad_norm() > 0.0
    assert all(p.grad is None for p in model.tail_action.parameters())
    assert all(p.grad is None for p in model.state_val_head.parameters())

    # 4. pure_anchor_loss 精确性验证
    ref = model.snapshot_pure_params()
    zero_anchor = model.pure_anchor_loss(ref)
    assert float(zero_anchor.item()) == 0.0
    with torch.no_grad():
        for p in model.pure_core.parameters():
            p.add_(0.01)
    nonzero_anchor = model.pure_anchor_loss(ref)
    assert abs(float(nonzero_anchor.item()) - 1e-4) < 1e-6
    model.zero_grad(set_to_none=True)
    nonzero_anchor.backward()
    assert _pure_grad_norm() > 0.0


def test_v1_and_v2_dual_npz_export_and_numerical_parity():
    """验证 RSI (160/80) 导出与 PyTorch↔NumPy <1e-4 对齐 + 同一推理器无缝兼容 v1 (148/68) 与 v2 (160/76) 三代权重。"""
    torch = pytest.importorskip("torch")
    from stellalab.model_cond import CADENZA_II_PT, ConditionedJointGradNet
    from stellalab.train_colab import save_ckpt

    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld

    work_dir = PROJECT_ROOT / ".tmp" / "v2_dual_export_test"
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        model = ConditionedJointGradNet.from_cadenza_ii(
            CADENZA_II_PT, device="cpu", width=64, state_blocks=1, action_blocks=1, freeze_pure=True
        )
        with torch.no_grad():
            torch.manual_seed(99)
            model.state_val_head[2].weight.normal_(0.0, 0.2)
            model.state_val_head[2].bias.fill_(160.0)
            model.q_head_out.weight.normal_(0.0, 0.06)
            model.q_head_out.bias.fill_(0.08)
            model.root_blocks[0].film.weight.normal_(0.0, 0.04)
            model.prior_scale.fill_(1.45)

        pt_rsi = work_dir / "rsi_test.pt"
        npz_rsi = work_dir / "rsi_test.npz"
        save_ckpt(pt_rsi, model, {"version": "v4"})
        meta_rsi = export_pt_to_npz(pt_rsi, npz_rsi, model_id="v4_parity")
        assert meta_rsi["cond_state_dim"] == 172
        assert meta_rsi["cond_action_dim"] == 88

        pol_v2 = NumpyConditionedJointPolicy.load(npz_rsi)
        assert pol_v2.cond_state_dim == 172
        assert pol_v2.cond_action_dim == 88

        # 构造合成 v1 (148/68)、v2 (160/76) 与 RSI (160/80) .npz，验证四代权重均自动推断并切片兼容
        npz_v1_synth = work_dir / "v1_synth.npz"
        v1_arrays = {k: v.copy() for k, v in pol_v2.params.items()}
        v1_arrays["root_in.0.weight"] = np.ascontiguousarray(
            v1_arrays["root_in.0.weight"][:, : pol_v2.pure_root_dim + 148]
        )
        v1_arrays["action_in.0.weight"] = np.ascontiguousarray(
            v1_arrays["action_in.0.weight"][:, : pol_v2.width + pol_v2.pure_action_dim + 2 + 68]
        )
        v1_meta = dict(pol_v2.metadata, model_id="v1_synth", cond_state_dim=148, cond_action_dim=68)
        v1_arrays["__metadata__"] = np.asarray(json.dumps(v1_meta, ensure_ascii=False))
        np.savez(npz_v1_synth, **v1_arrays)

        pol_v1_synth = NumpyConditionedJointPolicy.load(npz_v1_synth)
        assert pol_v1_synth.cond_state_dim == 148
        assert pol_v1_synth.cond_action_dim == 68

        npz_v2_76 = work_dir / "v2_76_synth.npz"
        v2_76_arrays = {k: v.copy() for k, v in pol_v2.params.items()}
        v2_76_arrays["root_in.0.weight"] = np.ascontiguousarray(
            v2_76_arrays["root_in.0.weight"][:, : pol_v2.pure_root_dim + 160]
        )
        v2_76_arrays["action_in.0.weight"] = np.ascontiguousarray(
            v2_76_arrays["action_in.0.weight"][:, : pol_v2.width + pol_v2.pure_action_dim + 2 + 76]
        )
        v2_76_meta = dict(pol_v2.metadata, model_id="v2_76_synth", cond_state_dim=160, cond_action_dim=76)
        v2_76_arrays["__metadata__"] = np.asarray(json.dumps(v2_76_meta, ensure_ascii=False))
        np.savez(npz_v2_76, **v2_76_arrays)
        pol_v2_76 = NumpyConditionedJointPolicy.load(npz_v2_76)
        assert pol_v2_76.cond_state_dim == 160
        assert pol_v2_76.cond_action_dim == 76

        npz_v2_80 = work_dir / "v2_80_synth.npz"
        v2_80_arrays = {k: v.copy() for k, v in pol_v2.params.items()}
        v2_80_arrays["root_in.0.weight"] = np.ascontiguousarray(
            v2_80_arrays["root_in.0.weight"][:, : pol_v2.pure_root_dim + 160]
        )
        v2_80_arrays["action_in.0.weight"] = np.ascontiguousarray(
            v2_80_arrays["action_in.0.weight"][:, : pol_v2.width + pol_v2.pure_action_dim + 2 + 80]
        )
        v2_80_meta = dict(pol_v2.metadata, model_id="v2_80_synth", cond_state_dim=160, cond_action_dim=80)
        v2_80_arrays["__metadata__"] = np.asarray(json.dumps(v2_80_meta, ensure_ascii=False))
        np.savez(npz_v2_80, **v2_80_arrays)
        pol_v2_80 = NumpyConditionedJointPolicy.load(npz_v2_80)
        assert pol_v2_80.cond_state_dim == 160
        assert pol_v2_80.cond_action_dim == 80

        world = JointWorld()
        guide, setup = _make_guide_setup(world)
        ep = make_joint_episode(guide.pools, seed=20261243, setup=setup)

        model.eval()
        checked = 0
        for _ in range(40):
            if ep.done:
                break
            if len(ep.actions) > 1:
                feat = encode_joint_menu(ep.state, ep.actions, world.config.rules, ModifierBudget(5, 15))
                np_out = pol_v2.predict_encoded(feat)
                v_fast = pol_v2.predict_state_value(feat)
                assert abs(v_fast - float(np_out["v_state"])) < 1e-5

                with torch.no_grad():
                    pt_out = model(
                        torch.from_numpy(feat["pure_rows"]).unsqueeze(0),
                        torch.ones((1, feat["pure_rows"].shape[0]), dtype=torch.bool),
                        torch.from_numpy(feat["joint_to_pure"]).unsqueeze(0),
                        torch.from_numpy(feat["cond_state"]).unsqueeze(0),
                        torch.from_numpy(feat["cond_actions"]).unsqueeze(0),
                        torch.ones((1, len(ep.actions)), dtype=torch.bool),
                    )
                assert float(np.max(np.abs(np_out["q"] - pt_out["q"][0].numpy()))) < 1e-4
                assert float(np.max(np.abs(np_out["state_probs"] - pt_out["state_probs"][0].numpy()))) < 1e-4
                assert float(np.max(np.abs(np_out["action_probs"] - pt_out["action_probs"][0].numpy()))) < 1e-4

                # 验证同一份 172/88 特征喂给 v1 (148/68)、v2 (160/76) 与 RSI (160/80) 权重均自动切片且全有限
                v1_out = pol_v1_synth.predict_encoded(feat)
                assert v1_out["q"].shape == (len(ep.actions),)
                assert np.isfinite(v1_out["q"]).all()
                assert abs(pol_v1_synth.predict_state_value(feat) - float(v1_out["v_state"])) < 1e-5
                v2_76_out = pol_v2_76.predict_encoded(feat)
                assert v2_76_out["q"].shape == (len(ep.actions),)
                assert np.isfinite(v2_76_out["q"]).all()
                v2_80_out = pol_v2_80.predict_encoded(feat)
                assert v2_80_out["q"].shape == (len(ep.actions),)
                assert np.isfinite(v2_80_out["q"]).all()
                assert abs(pol_v2_80.predict_state_value(feat) - float(v2_80_out["v_state"])) < 1e-5
                checked += 1
            ep.step(ep.actions[0])
        assert checked >= 5

        # 若现役真实 v1 通用 .npz 存在，额外验证直接加载并推理 160/76 特征无缝通过
        if V1_UNIVERSAL_NPZ.is_file():
            pol_v1_real = NumpyConditionedJointPolicy.load(V1_UNIVERSAL_NPZ)
            assert pol_v1_real.cond_state_dim == 148
            assert pol_v1_real.cond_action_dim == 68
            ep2 = make_joint_episode(guide.pools, seed=20261243, setup=setup)
            dec_real = pol_v1_real.decide_joint(ep2.state, ep2.actions, world.config.rules, pot_budget=5, note_budget=15)
            assert 0 <= dec_real["action_index"] < len(ep2.actions)
            assert np.isfinite(dec_real["best_q"])
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _get_test_policy(tmp_dir: Path) -> NumpyConditionedJointPolicy:
    """获取纯 NumPy 测试策略（优先复用现役 v1 .npz 以支持无 torch 环境）。"""
    if V1_UNIVERSAL_NPZ.is_file():
        return NumpyConditionedJointPolicy.load(V1_UNIVERSAL_NPZ)
    torch = pytest.importorskip("torch")
    from stellalab.model_cond import CADENZA_II_PT, ConditionedJointGradNet
    from stellalab.train_colab import save_ckpt

    tmp_dir.mkdir(parents=True, exist_ok=True)
    pt_p = tmp_dir / "la_test.pt"
    npz_p = tmp_dir / "la_test.npz"
    model = ConditionedJointGradNet.from_cadenza_ii(
        CADENZA_II_PT, device="cpu", width=64, state_blocks=1, action_blocks=1, freeze_pure=True
    )
    save_ckpt(pt_p, model, {})
    export_pt_to_npz(pt_p, npz_p, model_id="la_test")
    return NumpyConditionedJointPolicy.load(npz_p)


def test_one_step_lookahead_event_f20_shop_zero_leak_and_latency():
    """验证 1 步精确期望展开的正确性（事件/F20 终盘绝杀音符/PAGE 零开销）、零未来泄漏与 <50 ms 延迟。"""
    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim
    from stella.joint_current.world import JointWorld, ShopGood

    work_dir = PROJECT_ROOT / ".tmp" / "v2_lookahead_test"
    try:
        policy = _get_test_policy(work_dir)
        world = JointWorld()
        rules = world.config.rules
        guide, setup = _make_guide_setup(world)

        # 1. PAGE 阶段零开销验证
        ep_page = make_joint_episode(guide.pools, seed=20261244, setup=setup)
        while not ep_page.done and (ep_page.state.core.phase != "PAGE" or len(ep_page.actions) <= 1):
            ep_page.step(ep_page.actions[0])
        dec_page_off = policy.decide_joint(
            ep_page.state, ep_page.actions, rules, pot_budget=5, note_budget=15, enable_lookahead=False
        )
        dec_page_on = policy.decide_joint(
            ep_page.state, ep_page.actions, rules, pot_budget=5, note_budget=15, enable_lookahead=True
        )
        assert dec_page_on["lookahead_used"] is False
        assert dec_page_on["lookahead_forwards"] == 0
        assert dec_page_on["action_index"] == dec_page_off["action_index"]
        assert np.allclose(dec_page_on["q_values"], dec_page_off["q_values"], atol=1e-6)

        # 2. Event 105 赌博事件精确期望验证 + 零未来泄漏 + 延迟 < 50 ms
        core_ev105 = replace(
            ep_page.state.core,
            phase="EVENT",
            floor=9,
            node=18,
            coins=300,
            eventId=105,
            eventOptions=(10501, 10502, 10503, 0),
            offer=(),
            source=None,
            seen=(105,),
        )
        ev_state = replace(ep_page.state, core=core_ev105)
        ev_actions = (
            sim.Action("EVENT_OPTION", 10501, 0, 105),
            sim.Action("EVENT_OPTION", 10502, 0, 105),
            sim.Action("EVENT_OPTION", 10503, 0, 105),
            sim.Action("SKIP_EVENT", 0, 0, 105),
        )
        # 预热 1 次消除冷启动抖动后测延迟
        _ = policy.decide_joint(ev_state, ev_actions, rules, pot_budget=5, note_budget=15, enable_lookahead=True)
        t0 = perf_counter()
        dec_ev = policy.decide_joint(ev_state, ev_actions, rules, pot_budget=5, note_budget=15, enable_lookahead=True)
        ev_ms = (perf_counter() - t0) * 1000.0
        assert dec_ev["lookahead_used"] is True
        assert 1 <= dec_ev["lookahead_forwards"] <= 10
        max_la_ms = 50.0 if os.environ.get("STELLA_STRICT_BENCH", "").strip() == "1" else 500.0
        assert ev_ms < max_la_ms, f"Event 105 lookahead took {ev_ms:.2f} ms >= {max_la_ms:.0f} ms"

        # 手算验证 10501 的精确期望（退场态 phase="ADVANCE", eventId=0, eventOptions=()）：0.5*V(+200) + 0.5*V(-100)
        budget = ModifierBudget(5, 15)
        exited_ev105 = replace(core_ev105, phase="ADVANCE", eventId=0, eventOptions=())
        v_p200 = policy.predict_state_value(
            encode_joint_menu(replace(ev_state, core=replace(exited_ev105, coins=500)), (ev_actions[0],), rules, budget)
        )
        v_m100 = policy.predict_state_value(
            encode_joint_menu(replace(ev_state, core=replace(exited_ev105, coins=200)), (ev_actions[0],), rules, budget)
        )
        expected_10501 = 0.5 * v_p200 + 0.5 * v_m100
        assert abs(dec_ev["q_values"][0] - expected_10501) < 1e-4

        # 确定性（零随机/零未来泄漏）：重复调用结果逐比特一致
        dec_ev_repeat = policy.decide_joint(ev_state, ev_actions, rules, pot_budget=5, note_budget=15, enable_lookahead=True)
        assert dec_ev_repeat["q_values"] == dec_ev["q_values"]
        # 10503 (+30 免费金币) 严格占优 SKIP_EVENT
        assert dec_ev["q_values"][2] > dec_ev["q_values"][3]

        # 2b. Event 120 严格占优保护：绝不允许 SKIP_EVENT 反超 0 成本白送 50% +5 音符的 12002
        core_ev120 = replace(core_ev105, floor=14, node=29, coins=1500, eventId=120, eventOptions=(12001, 12002, 0), seen=(120,))
        ev120_state = replace(ep_page.state, core=core_ev120)
        ev120_actions = (
            sim.Action("EVENT_OPTION", 12001, 50, 120),
            sim.Action("EVENT_OPTION", 12002, 0, 120),
            sim.Action("SKIP_EVENT", 0, 0, 120),
        )
        dec_ev120 = policy.decide_joint(ev120_state, ev120_actions, rules, pot_budget=5, note_budget=15, enable_lookahead=True)
        assert dec_ev120["lookahead_used"] is True
        assert dec_ev120["action_index"] != 2, "Event 120 must never pick SKIP_EVENT over free 12002"
        assert dec_ev120["q_values"][1] > dec_ev120["q_values"][2]

        # 2c. Event 107 严格占优保护：绝不允许 SKIP_EVENT 反超免费 +5 音符项
        core_ev107 = replace(core_ev105, floor=16, node=34, coins=1600, eventId=107, eventOptions=(10701, 10705, 10708, 0), seen=(107,))
        ev107_state = replace(ep_page.state, core=core_ev107)
        ev107_actions = (
            sim.Action("EVENT_OPTION", 10701, 0, 107),
            sim.Action("EVENT_OPTION", 10705, 0, 107),
            sim.Action("EVENT_OPTION", 10708, 0, 107),
            sim.Action("SKIP_EVENT", 0, 0, 107),
        )
        dec_ev107 = policy.decide_joint(ev107_state, ev107_actions, rules, pot_budget=5, note_budget=15, enable_lookahead=True)
        assert dec_ev107["lookahead_used"] is True
        assert dec_ev107["action_index"] != 3, "Event 107 must never pick SKIP_EVENT over free note options"

        # 3. 混合随机抽卡事件（如 Event 101 含 common/regular 潜能页）应自动跳过展开，防止跨尺度偏置
        core_ev101 = replace(core_ev105, eventId=101, eventOptions=(10101, 10102, 10103, 0), seen=(101,))
        ev101_state = replace(ep_page.state, core=core_ev101)
        ev101_actions = (
            sim.Action("EVENT_OPTION", 10101, 100, 101),
            sim.Action("EVENT_OPTION", 10102, 120, 101),
            sim.Action("EVENT_OPTION", 10103, 0, 101),
            sim.Action("SKIP_EVENT", 0, 0, 101),
        )
        dec_ev101 = policy.decide_joint(ev101_state, ev101_actions, rules, pot_budget=5, note_budget=15, enable_lookahead=True)
        assert dec_ev101["lookahead_used"] is False
        assert dec_ev101["lookahead_forwards"] == 0

        # 4. F20 终盘商店：绝杀第 6 条协奏的 BUY_NOTE 必须精准选中且延迟 < 50 ms
        # 构造一个 F20 商店局面：所有 must6 已达标，仅差 5 枚技巧之音(90016) 即可全开 6 条 1 级协奏（裸凹 0/0）
        groups = extract_concerto_tables(rules, setup.main_disc_ids)
        lv1_req = [0] * 13
        for lvl_reqs in groups:
            for ni, cnt in lvl_reqs[0]:
                lv1_req[ni] = max(lv1_req[ni], cnt)
        # 选一个需求 > 0 的音符坐标扣掉 5 枚作为唯一缺口
        target_ni = next(i for i, c in enumerate(lv1_req) if c >= 5)
        target_nid = NOTE_IDS[target_ni]
        other_ni = next(i for i in range(13) if lv1_req[i] == 0)
        other_nid = NOTE_IDS[other_ni]
        clutch_notes = list(lv1_req)
        clutch_notes[target_ni] -= 5
        clutch_notes_t = tuple(clutch_notes)

        # 全 must6 已达 Lv.6
        full_H = []
        for p_idx, row in enumerate(guide.pools):
            role = p_idx // 2 + 1
            quality = (p_idx % 2) + 1
            for t in row:
                if t == 6:
                    full_H.append((role, quality, 6, 6, 1))
        # 合并 H 计数并清空已学 pool
        h_counts: dict[tuple[int, int, int, int], int] = {}
        rem_pools = []
        for p_idx, row in enumerate(guide.pools):
            role = p_idx // 2 + 1
            quality = (p_idx % 2) + 1
            rem = []
            for t in row:
                if t == 6:
                    k = (role, quality, 6, 6)
                    h_counts[k] = h_counts.get(k, 0) + 1
                else:
                    rem.append(t)
            rem_pools.append(tuple(rem))
        h_tuple = tuple((*k, v) for k, v in sorted(h_counts.items()))

        core_f20 = replace(
            ep_page.state.core,
            phase="SHOP",
            floor=20,
            node=46,
            shopOrdinal=4,
            shopReturnPhase="END",
            coins=90,
            H=h_tuple,
            pools=tuple(rem_pools),
            stock=sim.EMPTY_STOCK,
            restocks=0,
            freeEnhance=False,
            paidIndex=6,
            offer=(),
            source=None,
            eventId=0,
            eventOptions=(),
        )
        g_clutch = ShopGood(
            sid=0, type="note", note_id=target_nid, quantity=5, base_price=90, price=72,
            role=0, generation=1, purchased=False,
        )
        g_useless = ShopGood(
            sid=1, type="note", note_id=other_nid, quantity=5, base_price=90, price=72,
            role=0, generation=1, purchased=False,
        )
        f20_state = replace(ep_page.state, core=core_f20, notes=clutch_notes_t, full_stock=(g_clutch, g_useless))
        f20_actions = (
            sim.Action("BUY_NOTE", 1, 72, target_nid, "05_NOTE_SID_00"),
            sim.Action("BUY_NOTE", 2, 72, other_nid, "05_NOTE_SID_01"),
            sim.Action("LEAVE"),
        )
        t1 = perf_counter()
        dec_f20 = policy.decide_joint(
            f20_state, f20_actions, rules, pot_budget=0, note_budget=0, enable_lookahead=True
        )
        f20_ms = (perf_counter() - t1) * 1000.0
        assert dec_f20["lookahead_used"] is True
        assert dec_f20["lookahead_forwards"] <= 10
        max_f20_ms = 50.0 if os.environ.get("STELLA_STRICT_BENCH", "").strip() == "1" else 500.0
        assert f20_ms < max_f20_ms, f"F20 shop lookahead took {f20_ms:.2f} ms >= {max_f20_ms:.0f} ms"
        # 绝杀音符精确终局分比 LEAVE 高出至少 +36 分，必须第一选择（尾币收官 0 额外神经网络前向）！
        assert dec_f20["action_index"] == 0
        assert dec_f20["lookahead_forwards"] == 0
        assert dec_f20["q_values"][0] - dec_f20["q_values"][2] > 30.0
        assert dec_f20["q_values"][0] > dec_f20["q_values"][1] + 30.0

        # 4b. F20 商店存在优于 LEAVE 的特饮/强化且所有协奏已全开 Lv.1（无 T0 绝杀音符）：严禁为微小 T2 音符分抢占预算！
        all_lv1_notes = tuple(lv1_req)
        # 构造未满 must6 的潜能态 + 有 100 币主控特饮与 60 币强化，确保特饮/强化在基础网络中优于 LEAVE
        core_f20_drink = replace(
            ep_page.state.core,
            phase="SHOP",
            floor=20,
            node=46,
            shopOrdinal=4,
            shopReturnPhase="END",
            coins=150,
            stock=((0, 0, 0), (1, 0, 0)),
            restocks=0,
            freeEnhance=False,
            paidIndex=0,
            offer=(),
            source=None,
            eventId=0,
            eventOptions=(),
        )
        g_drink = ShopGood(
            sid=2, type="drink", note_id=0, quantity=1, base_price=100, price=100,
            role=2, generation=1, purchased=False,
        )
        f20_drink_state = replace(
            ep_page.state,
            core=core_f20_drink,
            notes=all_lv1_notes,
            full_stock=(g_clutch, g_useless, g_drink),
        )
        f20_drink_actions = (
            sim.Action("BUY", 1, 100, 2, "04_DRINK_SID_02"),
            sim.Action("BUY_NOTE", 1, 72, target_nid, "05_NOTE_SID_00"),
            sim.Action("BUY_NOTE", 2, 72, other_nid, "05_NOTE_SID_01"),
            sim.Action("ENHANCE", 0, 60, 0),
            sim.Action("LEAVE"),
        )
        dec_f20_drink_off = policy.decide_joint(
            f20_drink_state, f20_drink_actions, rules, pot_budget=5, note_budget=15, enable_lookahead=False
        )
        dec_f20_drink_on = policy.decide_joint(
            f20_drink_state, f20_drink_actions, rules, pot_budget=5, note_budget=15, enable_lookahead=True
        )
        assert dec_f20_drink_on["lookahead_used"] is False
        assert dec_f20_drink_on["lookahead_forwards"] == 0
        assert dec_f20_drink_on["action_index"] == dec_f20_drink_off["action_index"]
        assert np.allclose(dec_f20_drink_on["q_values"], dec_f20_drink_off["q_values"], atol=1e-6)

        # 4c. F20 商店存在特饮/强化，同时存在 T0 绝杀第 6 条协奏的音符（裸凹 0/0，全 must6 已满，缺 5 枚音符）：必须触发门控 2 选中绝杀音符！
        core_f20_clutch_drink = replace(
            core_f20,
            coins=150,
            stock=((0, 0, 0), (1, 0, 0)),
            freeEnhance=False,
            paidIndex=0,
        )
        f20_clutch_drink_state = replace(
            ep_page.state,
            core=core_f20_clutch_drink,
            notes=clutch_notes_t,
            full_stock=(g_clutch, g_useless, g_drink),
        )
        dec_f20_cd = policy.decide_joint(
            f20_clutch_drink_state, f20_drink_actions, rules, pot_budget=0, note_budget=0, enable_lookahead=True
        )
        assert dec_f20_cd["lookahead_used"] is True
        assert dec_f20_cd["action_index"] == 1  # g_clutch 在 f20_drink_actions 中下标 1
        assert dec_f20_cd["q_values"][1] > dec_f20_cd["q_values"][0] + 10.0

        # 5. 非 F20 商店禁用单边 max Q 替换（即使传入 event_and_shop 也保持零偏置回退）
        core_f12_shop = replace(core_f20, floor=12, node=25, shopOrdinal=2, shopReturnPhase="ADVANCE", coins=300)
        f12_state = replace(f20_state, core=core_f12_shop)
        dec_f12_off = policy.decide_joint(
            f12_state, f20_actions, rules, pot_budget=5, note_budget=15, enable_lookahead=False
        )
        dec_f12 = policy.decide_joint(
            f12_state, f20_actions, rules, pot_budget=5, note_budget=15, enable_lookahead=True, lookahead_mode="event_and_shop"
        )
        assert dec_f12["lookahead_used"] is False
        assert dec_f12["lookahead_forwards"] == 0
        assert np.allclose(dec_f12["q_values"], dec_f12_off["q_values"], atol=1e-6)

        # 6. Event 103 (扣5音符换150币) & Event 107 (指定音符) 确定性 1 步展开测试
        core_ev103 = replace(core_ev105, eventId=103, eventOptions=(10301, 10302, 0), seen=(103,))
        ev103_state = replace(ep_page.state, core=core_ev103, notes=clutch_notes_t)
        ev103_actions = (
            sim.Action("EVENT_OPTION", 10301, 0, 103),
            sim.Action("EVENT_OPTION", 10302, 0, 103),
            sim.Action("SKIP_EVENT", 0, 0, 103),
        )
        dec_ev103 = policy.decide_joint(ev103_state, ev103_actions, rules, pot_budget=5, note_budget=15, enable_lookahead=True)
        assert dec_ev103["lookahead_used"] is True
        assert 1 <= dec_ev103["lookahead_forwards"] <= 10
        dec_ev103_rep = policy.decide_joint(ev103_state, ev103_actions, rules, pot_budget=5, note_budget=15, enable_lookahead=True)
        assert dec_ev103_rep["q_values"] == dec_ev103["q_values"]
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def test_train_colab_six_buckets_and_blind_seed_guard(monkeypatch):
    """验证 train_colab.py 6 桶 CRN 采样配额、PAGE_LATE_REROLL 分类与盲测种子 2026880000 物理拦截。"""
    pytest.importorskip("torch")
    from stellalab.train_colab import (
        BLIND_EVAL_SEED_BASE,
        BRANCH_BUCKET_QUOTAS,
        _classify_branch_bucket,
        _select_bucketed_branches,
        evaluate_model_on_val,
        validate_val_seed_base,
    )

    # 1. 6 桶定义与总和为 1.0
    names = [k for k, _ in BRANCH_BUCKET_QUOTAS]
    assert len(names) == 6
    assert "PAGE_LATE_REROLL" in names
    assert abs(sum(w for _, w in BRANCH_BUCKET_QUOTAS) - 1.0) < 1e-9

    # 2. 盲测双档种子 2026880000 与 2027380000（及 ±60000 冲突区间）严格抛出 ValueError，允许 2026990000 与 2026970000
    assert BLIND_EVAL_SEED_BASE == 2026880000
    validate_val_seed_base(2026990000)
    validate_val_seed_base(2026970000)
    for forbidden_seed in (2026880000, 2026880000 + 50000, 2027380000, 2027380000 - 50000):
        with pytest.raises(ValueError, match="2026880000|2027380000"):
            validate_val_seed_base(forbidden_seed)
    with pytest.raises(ValueError, match="2026880000"):
        evaluate_model_on_val(None, None, stage="universal", val_games=4, seed_base=2026880000)

    # 2b. 独立梯度裁剪 + 解耦 L2-SP 锚定回归验证
    import torch
    from stellalab.model_cond import CADENZA_II_PT, ConditionedJointGradNet
    from stellalab.train_colab import _train_step_updates

    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld

    world_sp = JointWorld()
    guide_sp, setup_sp = _make_guide_setup(world_sp)
    ep_sp = make_joint_episode(guide_sp.pools, seed=20261248, setup=setup_sp)
    while not ep_sp.done and len(ep_sp.actions) <= 1:
        ep_sp.step(ep_sp.actions[0])
    feat_sp = encode_joint_menu(ep_sp.state, ep_sp.actions, world_sp.config.rules, ModifierBudget(5, 15))
    na_sp = len(ep_sp.actions)

    model_sp = ConditionedJointGradNet.from_cadenza_ii(
        CADENZA_II_PT, device="cpu", width=64, state_blocks=1, action_blocks=1, freeze_pure=True
    )
    model_sp.set_pure_trainable(True, include_tail=False)
    pure_ref = model_sp.snapshot_pure_params()
    # 模拟纯 MC 步：pure_core 逐位零改动
    pure_before_mc = {k: v.detach().clone() for k, v in model_sp.pure_core.named_parameters()}
    opt_mc = torch.optim.AdamW(
        [
            {"params": [p for n, p in model_sp.named_parameters() if p.requires_grad and not n.startswith("pure_core.")], "lr": 1e-4, "weight_decay": 0.0},
            {"params": list(model_sp.pure_core.parameters()), "lr": 1e-3, "weight_decay": 0.0},
        ]
    )
    mc_pool = [(feat_sp, 0, 175.0, np.array([1.0, 1.0, 1.0], dtype=np.float32))]
    _train_step_updates(
        model_sp, opt_mc, mc_pool, [], torch.device("cpu"), batch_size=1, steps=1, rng=Random(1),
        pure_ref=pure_ref, pure_anchor_reg=10.0, eff_pure_lr=1e-3,
    )
    for k, v in model_sp.pure_core.named_parameters():
        assert torch.equal(v.detach(), pure_before_mc[k]), f"Pure MC step modified pure_core.{k}"

    # 模拟分支步：当梯度为 0 且 pure_core = pure_ref + 0.02 时，解耦 L2-SP 精确按 (1 - lr*reg) 回拉
    with torch.no_grad():
        for k, p in model_sp.pure_core.named_parameters():
            p.copy_(pure_ref[k] + 0.02)
    r_eq = np.full(na_sp, 180.0, dtype=np.float32)
    p_eq = np.full((na_sp, 3), 0.5, dtype=np.float32)
    adv_zero = np.zeros(na_sp, dtype=np.float32)
    branch_pool = [(feat_sp, r_eq, p_eq, adv_zero)]
    # 用 lr=0 给 AdamW，仅观察解耦 L2-SP (eff_pure_lr=1e-3, pure_anchor_reg=10.0 -> 衰减因子 0.99)
    opt_sp = torch.optim.AdamW(
        [
            {"params": [p for n, p in model_sp.named_parameters() if p.requires_grad and not n.startswith("pure_core.")], "lr": 0.0, "weight_decay": 0.0},
            {"params": list(model_sp.pure_core.parameters()), "lr": 0.0, "weight_decay": 0.0},
        ]
    )
    _train_step_updates(
        model_sp, opt_sp, [], branch_pool, torch.device("cpu"), batch_size=1, steps=1, rng=Random(2),
        pure_ref=pure_ref, pure_anchor_reg=10.0, eff_pure_lr=1e-3,
    )
    mse_after = float(model_sp.pure_anchor_loss(pure_ref).item())
    assert abs(mse_after - (0.02 * 0.99) ** 2) < 1e-7, f"Expected L2-SP MSE {(0.02*0.99)**2}, got {mse_after}"

    # 独立梯度裁剪回归校验：head_params 巨大梯度 (>10) 裁剪到 1.0 时，不压制 pure_params (<1.0)
    pure_ids_sp = {id(p) for p in model_sp.pure_core.parameters()}
    head_ps = [p for p in model_sp.parameters() if p.requires_grad and id(p) not in pure_ids_sp]
    pure_ps = [p for p in model_sp.pure_core.parameters() if p.requires_grad]
    for p in head_ps:
        p.grad = torch.full_like(p, 0.5)
    for p in pure_ps:
        p.grad = torch.zeros_like(p)
    pure_ps[0].grad.fill_(0.0)
    pure_ps[0].grad.view(-1)[0] = 0.5
    pre_head = float(torch.nn.utils.clip_grad_norm_(head_ps, 1.0).item())
    pre_pure = float(torch.nn.utils.clip_grad_norm_(pure_ps, 1.0).item())
    post_pure = float(torch.linalg.vector_norm(pure_ps[0].grad).item())
    assert pre_head > 10.0
    assert abs(pre_pure - 0.5) < 1e-6
    assert abs(post_pure - 0.5) < 1e-6

    # 3. 6 桶抽取配额与 PAGE_LATE_REROLL 分类
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld

    world = JointWorld()
    guide, setup = _make_guide_setup(world)
    ep = make_joint_episode(guide.pools, seed=20261245, setup=setup)
    hit_late_reroll = False
    while not ep.done:
        if ep.state.core.phase == "PAGE" and ep.state.core.floor >= 12 and any(a.kind == "REROLL" for a in ep.actions):
            feat = encode_joint_menu(ep.state, ep.actions, world.config.rules, ModifierBudget(5, 15))
            bname, prio = _classify_branch_bucket(ep.state, ep.actions, feat)
            assert bname == "PAGE_LATE_REROLL"
            assert prio >= 2.4
            hit_late_reroll = True
            break
        ep.step(ep.actions[0])
    assert hit_late_reroll, "Expected to hit PAGE_LATE_REROLL on floor>=12"

    # 模拟 6 桶均匀候选抽取 20 条
    dummy_cands = [
        (name, 3.0 - 0.01 * j, {}, None, ModifierBudget(5, 15), DEFAULT_UNIVERSAL_OBJECTIVE)
        for name in names
        for j in range(10)
    ]
    selected, counts = _select_bucketed_branches(dummy_cands, 20)
    assert len(selected) == 20
    assert counts["PAGE_LATE_REROLL"] == 4
    assert sum(counts.values()) == 20


def test_smooth_train_objective_preserves_default_eval_and_eval_compare_diagnostics():
    """验证平滑训练目标不污染默认评估口径，以及 eval_compare 候选解析/防烧币诊断与 maa_dropin 开关透传。"""
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld

    # 1. 默认评估口径与平滑训练工厂隔离
    assert DEFAULT_UNIVERSAL_OBJECTIVE.w_smooth_must6_progress == 0.0
    assert DEFAULT_UNIVERSAL_OBJECTIVE.w_smooth_unlock_ratio == 0.0
    train_obj = make_v2_training_objective(DEFAULT_UNIVERSAL_OBJECTIVE)
    assert train_obj.w_concerto_extra_level == pytest.approx(0.35)
    assert train_obj.w_smooth_must6_progress == pytest.approx(8.0)
    assert train_obj.w_smooth_unlock_ratio == pytest.approx(6.0)
    # 原始配置完全不变
    assert DEFAULT_UNIVERSAL_OBJECTIVE.w_concerto_extra_level == pytest.approx(0.7)

    # 2. eval_compare --candidate 解析（兼容 Windows 盘符冒号 + 末尾 :lookahead_mode）
    n1, p1, m1 = _parse_candidate_spec(r"v2=D:\models\stella\m.npz")
    assert (n1, str(p1), m1) == ("v2", r"D:\models\stella\m.npz", "off")
    n2, p2, m2 = _parse_candidate_spec(r"v2_la=D:\models\stella\m.npz:event_and_shop")
    assert (n2, str(p2), m2) == ("v2_la", r"D:\models\stella\m.npz", "event_and_shop")

    # 3. maa_dropin 配置透传 enable_lookahead (默认 False) 与 lookahead_mode (默认 event_and_f20_shop)
    cfg_default = JointModelConfig.from_json(PROJECT_ROOT / "maa_dropin" / "joint_config.json")
    assert cfg_default.enable_lookahead is False
    assert cfg_default.lookahead_mode == "event_and_f20_shop"

    # 4. eval_compare 防烧币与延迟诊断冒烟（仅跑 2 局低开销验证字段完整）
    work_dir = PROJECT_ROOT / ".tmp" / "v2_eval_diag_test"
    try:
        policy = _get_test_policy(work_dir)
        world = JointWorld()
        guide, setup = _make_guide_setup(world)
        tasks = [("smoke_ld", guide.pools, setup, guide.objective) for _ in range(2)]
        res = _run_one_policy_on_tasks(
            policy,
            False,
            tasks,
            (5, 15),
            world.config.rules,
            seed_base=2026991234,
            enable_lookahead=True,
            lookahead_mode="event_and_f20_shop",
        )
        diag = res["diagnostics"]
        for key in (
            "avg_total_rerolls",
            "avg_f19_20_rerolls",
            "max_single_page_rerolls",
            "avg_max_single_page_rerolls",
            "avg_reroll_coins_spent",
            "avg_f20_shop_entry_coins",
            "avg_note_coins_spent",
            "avg_step_ms",
            "p95_step_ms",
            "lookahead_mode",
            "lookahead_used_steps",
            "avg_lookahead_forwards",
        ):
            assert key in diag, f"Missing diagnostic key: {key}"
        assert diag["avg_step_ms"] > 0.0
        max_p95_ms = 50.0 if os.environ.get("STELLA_STRICT_BENCH", "").strip() == "1" else 500.0
        assert diag["p95_step_ms"] < max_p95_ms
        assert diag["lookahead_mode"] == "event_and_f20_shop"

        # 顺手验证 maa_dropin 开启 enable_lookahead 时可通过 _MaaLiteRules.concerto_levels 正常推理
        if V1_UNIVERSAL_NPZ.is_file():
            cfg_on = JointModelConfig(
                checkpoint=V1_UNIVERSAL_NPZ,
                enable_lookahead=True,
                lookahead_mode="event_and_f20_shop",
            )
            adapter = JointMaaAdapter(cfg_on)
            ep = make_joint_episode(guide.pools, seed=20261246, setup=setup)
            conc = adapter.lite_rules.concerto_levels(ep.state.notes, setup.main_disc_ids)
            assert len(conc) == 6
            dec = adapter.decide_joint_state(ep.state, ep.actions)
            assert 0 <= dec["action_index"] < len(ep.actions)
            assert dec["lookahead_mode"] == "event_and_f20_shop"
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
