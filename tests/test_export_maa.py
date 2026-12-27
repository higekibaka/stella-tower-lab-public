"""单元测试：验证 PyTorch -> 纯 NumPy (.npz) 零依赖导出模型的数值一致性 (<1e-4) 与早退决策接口。"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

torch = pytest.importorskip("torch")

from stellalab import ensure_trainer_on_path
from stellalab.env import make_joint_episode
from stellalab.export_maa import NumpyConditionedJointPolicy, export_pt_to_npz
from stellalab.features_joint import encode_joint_menu
from stellalab.model_cond import CADENZA_II_PT, ConditionedJointGradNet
from stellalab.objectives import ModifierBudget
from stellalab.teams import build_light_dust_guide_spec
from stellalab.train_colab import save_ckpt


def test_export_pt_to_numpy_numerical_parity():
    """验证导出的纯 NumPy .npz 推理结果与 PyTorch 模型在 Dueling Q 与早退概率上完全对齐 (<1e-4)，含终盘商店。"""
    work_dir = PROJECT_ROOT / ".tmp" / "export_parity_test"
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        model = ConditionedJointGradNet.from_cadenza_ii(CADENZA_II_PT, device="cpu", freeze_pure=True)
        # 故意给 Dueling state_val_head + q_head_out + FiLM + prior_scale 设非零权重，覆盖全部算子与 clamp！
        with torch.no_grad():
            torch.manual_seed(42)
            model.state_val_head[2].weight.normal_(0.0, 0.25)
            model.state_val_head[2].bias.fill_(165.0)
            model.q_head_out.weight.normal_(0.0, 0.05)
            model.q_head_out.bias.fill_(0.12)
            model.root_blocks[0].film.weight.normal_(0.0, 0.05)
            model.prior_scale.fill_(1.35)

        pt_file = work_dir / "test_model.pt"
        npz_file = work_dir / "test_model.npz"
        save_ckpt(pt_file, model, {"round": 1})
        meta = export_pt_to_npz(pt_file, npz_file, model_id="parity_test")
        assert npz_file.is_file()
        assert meta["npz_bytes"] > 15_000_000

        np_policy = NumpyConditionedJointPolicy.load(npz_file)

        ensure_trainer_on_path()
        from stella.joint_current.world import JointWorld
        from stella.note_rules import NoteSetup

        world = JointWorld()
        guide = build_light_dust_guide_spec()
        main_d, aux_d = guide.loadout_variants[0]
        setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
        ep = make_joint_episode(guide.pools, seed=20261210, setup=setup)

        model.eval()
        checked = 0
        checked_endgame_shop = 0
        step_idx = 0
        while not ep.done and step_idx < 300:
            is_endgame_shop = (ep.state.core.phase == "SHOP" and ep.state.core.floor >= 19)
            if len(ep.actions) > 1 and (step_idx < 15 or is_endgame_shop):
                for mode in ((0, 0), (5, 15)):
                    budget = ModifierBudget(*mode)
                    feat = encode_joint_menu(ep.state, ep.actions, world.config.rules, budget)
                    np_out = np_policy.predict_encoded(feat)
                    with torch.no_grad():
                        pt_out = model(
                            torch.from_numpy(feat["pure_rows"]).unsqueeze(0),
                            torch.ones((1, feat["pure_rows"].shape[0]), dtype=torch.bool),
                            torch.from_numpy(feat["joint_to_pure"]).unsqueeze(0),
                            torch.from_numpy(feat["cond_state"]).unsqueeze(0),
                            torch.from_numpy(feat["cond_actions"]).unsqueeze(0),
                            torch.ones((1, len(ep.actions)), dtype=torch.bool),
                        )
                    q_diff = float(np.max(np.abs(np_out["q"] - pt_out["q"][0].numpy())))
                    v_diff = abs(float(np_out["v_state"]) - float(pt_out["v_state"][0].item()))
                    adv_diff = float(np.max(np.abs(np_out["adv_delta"] - pt_out["adv_delta"][0].numpy())))
                    sp_diff = float(np.max(np.abs(np_out["state_probs"] - pt_out["state_probs"][0].numpy())))
                    ap_diff = float(np.max(np.abs(np_out["action_probs"] - pt_out["action_probs"][0].numpy())))
                    assert q_diff < 1e-4, f"Q parity diff={q_diff} at floor={ep.state.core.floor} phase={ep.state.core.phase}"
                    assert v_diff < 1e-4, f"v_state parity diff={v_diff}"
                    assert adv_diff < 1e-4, f"adv_delta parity diff={adv_diff}"
                    assert sp_diff < 1e-4, f"state_probs parity diff={sp_diff}"
                    assert ap_diff < 1e-4, f"action_probs parity diff={ap_diff}"
                    checked += 1
                    if is_endgame_shop:
                        checked_endgame_shop += 1
                dec = np_policy.decide_joint(ep.state, ep.actions, world.config.rules, pot_budget=5, note_budget=15)
                assert 0 <= dec["action_index"] < len(ep.actions)
                assert 0.0 <= dec["p_grad"] <= 1.0
            # 在商店优先消费动作，确保进入 19~20 层终盘低币商店触发 tail_action
            ep.step(ep.actions[0])
            step_idx += 1
        assert checked >= 10
        assert checked_endgame_shop >= 2, "Expected endgame floor>=19 SHOP parity verification"
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
