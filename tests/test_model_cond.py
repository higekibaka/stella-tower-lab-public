"""单元测试：验证 ConditionedJointGradNet 零损耗热启动自 Cadenza-II.pt 及与 v2.npz 排序一致性。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

torch = pytest.importorskip("torch")

from stellalab import MAA_NEURAL_ROOT, ensure_trainer_on_path
from stellalab.env import make_joint_episode
from stellalab.features_joint import encode_joint_menu
from stellalab.model_cond import CADENZA_II_PT, ConditionedJointGradNet
from stellalab.objectives import ModifierBudget
from stellalab.teams import build_light_dust_843_spec, build_light_dust_guide_spec


def test_cadenza_ii_zero_degradation_init_and_grad_flow():
    assert CADENZA_II_PT.is_file(), f"Missing {CADENZA_II_PT}"
    model = ConditionedJointGradNet.from_cadenza_ii(CADENZA_II_PT, device="cpu", freeze_pure=True)
    summary = model.trainable_parameter_summary()
    assert summary["pure_backbone"] > 4_800_000
    assert summary["joint_head"] > 1_000_000
    assert summary["trainable"] == summary["joint_head"]

    # 同时加载 MaaStellaSora 现役 v2.npz，核对初始第 0 步纯动作打分完全对齐！
    maa_parent = str(MAA_NEURAL_ROOT.parent)
    if maa_parent not in sys.path:
        sys.path.insert(0, maa_parent)
    from climb_tower_neural.critic.policy import QPolicy

    v2 = QPolicy.load(MAA_NEURAL_ROOT / "models" / "v2.npz")

    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    world = JointWorld()
    spec = build_light_dust_843_spec()
    main_discs, aux_discs = spec.loadout_variants[0]
    setup = NoteSetup(tower=spec.tower, main_disc_ids=main_discs, auxiliary_discs=aux_discs, lead_element=spec.lead_element)

    ep = make_joint_episode(spec.pools, seed=20261209, setup=setup)
    # 推到第一个 PAGE 或 SHOP 菜单进行精确数值比对
    checked = 0
    for _ in range(12):
        if ep.done:
            break
        feat = encode_joint_menu(ep.state, ep.actions, world.config.rules, ModifierBudget(5, 15))
        pure_rows = torch.from_numpy(feat["pure_rows"]).unsqueeze(0)
        pure_mask = torch.ones((1, pure_rows.shape[1]), dtype=torch.bool)
        j2p = torch.from_numpy(feat["joint_to_pure"]).unsqueeze(0)
        c_state = torch.from_numpy(feat["cond_state"]).unsqueeze(0)
        c_act = torch.from_numpy(feat["cond_actions"]).unsqueeze(0)
        a_mask = torch.ones((1, c_act.shape[1]), dtype=torch.bool)

        out = model(pure_rows, pure_mask, j2p, c_state, c_act, a_mask)
        assert torch.allclose(out["v_state"], torch.zeros_like(out["v_state"]), atol=1e-6)
        assert torch.allclose(out["adv_delta"], torch.zeros_like(out["adv_delta"]), atol=1e-6)
        assert torch.allclose(out["delta_q"], torch.zeros_like(out["delta_q"]), atol=1e-6)
        assert torch.isfinite(out["q"]).all()
        assert ((out["state_probs"] > 0) & (out["state_probs"] < 1)).all()

        # Dueling 零退化校验：prior_scale 初始 2.0，与 MaaStellaSora v2.npz 比对纯潜能动作 q_diff/2.0 (< 1e-4) 且 argmax 100% 一致
        assert abs(float(model.prior_scale.item()) - 2.0) < 1e-6
        pure_indices = [(i, int(p_idx)) for i, p_idx in enumerate(feat["joint_to_pure"]) if p_idx >= 0]
        if len(pure_indices) >= 2:
            _, v2_actor_q = v2.model.predict_menu(feat["pure_rows"])
            model_pure_q = [float(out["q"][0, i].item()) for i, _ in pure_indices]
            v2_pure_q = [float(v2_actor_q[p_idx]) for _, p_idx in pure_indices]
            assert int(np.argmax(model_pure_q)) == int(np.argmax(v2_pure_q))
            for a_i in range(len(pure_indices)):
                for a_j in range(a_i + 1, len(pure_indices)):
                    rel_diff = abs((model_pure_q[a_i] - model_pure_q[a_j]) / 2.0 - (v2_pure_q[a_i] - v2_pure_q[a_j]))
                    assert rel_diff < 1e-4, f"Init relative Q/2.0 mismatch vs v2.npz: {rel_diff}"
            checked += len(pure_indices)

        # 测试梯度反传（只更新 joint_head，pure_backbone 与 tail_action 均无梯度）
        if checked >= 3:
            w = torch.arange(1, out["q"].shape[1] + 1, dtype=torch.float32).unsqueeze(0)
            loss = (
                out["v_state"].sum()
                + (out["q"] * w).sum()
                + out["state_prob_logits"].sum()
                + out["action_prob_logits"].sum()
            )
            loss.backward()
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.root_in.parameters())
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.state_val_head.parameters())
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.q_head_out.parameters())
            assert all(p.grad is None for p in model.pure_core.parameters())
            assert all(p.grad is None for p in model.tail_action.parameters())
            break
        ep.step(ep.actions[0])

    assert checked >= 3

    # 验证 adv_delta 严格零均值中心化 & prior_scale clamp 到 [0.8, 5.0]
    with torch.no_grad():
        torch.manual_seed(7)
        model.q_head_out.weight.normal_(0.0, 0.1)
        model.q_head_out.bias.fill_(3.5)
        model.prior_scale.fill_(0.1)  # 应被 clamp 至 0.8
        guide = build_light_dust_guide_spec()
        ep2 = make_joint_episode(guide.pools, seed=20261209, setup=setup)
        feat2 = encode_joint_menu(ep2.state, ep2.actions, world.config.rules, ModifierBudget(5, 15))
        out2 = model(
            torch.from_numpy(feat2["pure_rows"]).unsqueeze(0),
            torch.ones((1, feat2["pure_rows"].shape[0]), dtype=torch.bool),
            torch.from_numpy(feat2["joint_to_pure"]).unsqueeze(0),
            torch.from_numpy(feat2["cond_state"]).unsqueeze(0),
            torch.from_numpy(feat2["cond_actions"]).unsqueeze(0),
            torch.ones((1, len(ep2.actions)), dtype=torch.bool),
        )
        assert torch.isfinite(out2["q"]).all()
        assert abs(float(out2["adv_delta"].mean().item())) < 1e-5
        model.prior_scale.fill_(0.8)
        out2_clamped = model(
            torch.from_numpy(feat2["pure_rows"]).unsqueeze(0),
            torch.ones((1, feat2["pure_rows"].shape[0]), dtype=torch.bool),
            torch.from_numpy(feat2["joint_to_pure"]).unsqueeze(0),
            torch.from_numpy(feat2["cond_state"]).unsqueeze(0),
            torch.from_numpy(feat2["cond_actions"]).unsqueeze(0),
            torch.ones((1, len(ep2.actions)), dtype=torch.bool),
        )
        assert torch.allclose(out2["q"], out2_clamped["q"], atol=1e-6)
