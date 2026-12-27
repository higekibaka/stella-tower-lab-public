"""v4 架构全栈验证单测：
1. 172/88 显式机制特征语义、零未来信息泄漏、与 fast_bridge 逐比特一致性；
2. DEV_SEED=2026970000 24 局多队全塔 Python vs C++17 NativeBatchSim 0.0e+00 零误差对拍；
3. 从现役 v2 .npz (stella_light_dust_rsi_v2.npz / stella_universal_joint_v2.npz) 与跨代 .pt 的零损耗热启动 (max|ΔQ| < 1e-4 & 100% argmax)；
4. 非零随机 dual_stage_head 权重下 5 路推理引擎 (PyTorch / NumpyConditionedJointPolicy / BatchedNumpyPolicy / BatchedTorchPolicy.from_model & .load / C++17 NativeNNModel FP32+F16C + rollout_to_end_fused) 全量 <1e-4 对拍；
5. 兼容零 torch 系统 Python 3.12 运行非 torch 用例。
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from random import Random
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import ensure_trainer_on_path, fast_bridge, native_sim
from stellalab.batch_policy import BatchedNumpyPolicy, collate_encoded_menus
from stellalab.env import make_joint_episode
from stellalab.export_maa import NumpyConditionedJointPolicy, export_pt_to_npz
from stellalab.fast_env import make_fast_joint_episode
from stellalab.features_joint import COND_ACTION_DIM, COND_STATE_DIM, encode_joint_menu
from stellalab.native_sim import NativeBatchSim, NativeNNModel
from stellalab.objectives import ModifierBudget
from stellalab.presets_full import draw_setup_for_element, load_meta_32_presets
from stellalab.teams import build_light_dust_guide_spec

DEV_SEED = 2026970000  # Strictly disjoint from BLIND_SEED=2026880000
EXPORTS_DIR = PROJECT_ROOT / "artifacts" / "exports"
V2_LD_NPZ = EXPORTS_DIR / "stella_light_dust_rsi_v2.npz"
V2_UNIV_NPZ = EXPORTS_DIR / "stella_universal_joint_v2.npz"


def _ensure_native_libs() -> None:
    if not native_sim.is_native_sim_available():
        pytest.skip("stella_sim_native not built; run scripts/build_native.py first")
    if not fast_bridge.is_native_available():
        pytest.skip("stella_fast not built; run scripts/build_native.py first")


def _get_rules():
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld

    return JointWorld().config.rules


def _make_guide_setup():
    ensure_trainer_on_path()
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


def test_v4_mechanism_features_semantics_and_zero_leak():
    """逐维验证 cond_state[160:172] 与 cond_actions[:, 80:88] 精确定义、MAA 货架兼容性与零泄漏。"""
    assert COND_STATE_DIM == 172
    assert COND_ACTION_DIM == 88
    assert native_sim.COND_STATE_DIM == 172
    assert native_sim.COND_ACTION_DIM == 88

    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim

    rules = _get_rules()
    guide, setup = _make_guide_setup()
    budget = ModifierBudget(5, 15)

    # 1) 零泄漏验证：扰动私有 RNG 与潜变量，172/88 特征逐比特一致
    ep = make_joint_episode(guide.pools, seed=DEV_SEED + 11, setup=setup)
    f_py = encode_joint_menu(ep.state, ep.actions, rules, budget, use_fast_cpp=False)
    f_fast = encode_joint_menu(ep.state, ep.actions, rules, budget, use_fast_cpp=True)
    assert f_py["cond_state"].shape == (172,)
    assert f_py["cond_actions"].shape == (len(ep.actions), 88)
    assert np.array_equal(f_py["cond_state"], f_fast["cond_state"])
    assert np.array_equal(f_py["cond_actions"], f_fast["cond_actions"])

    ep_clone = ep.clone()
    ep_clone._rng = Random(111111)
    ep_clone._note_rng = Random(222222)
    ep_clone._latent = sim.Latent(gE=4, fE=2, gC=3, fC=1)
    f_clone = encode_joint_menu(ep_clone.state, ep_clone.actions, rules, budget, use_fast_cpp=False)
    assert np.array_equal(f_py["cond_state"], f_clone["cond_state"])
    assert np.array_equal(f_py["cond_actions"], f_clone["cond_actions"])

    # 2) 合成 c1>=6 权重崩塌 + pre-F20 商店补货风险 + 货架特饮统计
    # Role 1: 6 ordinary learned (2 at lv6, 4 at 1<=lv<6 -> lead_unmaxed_u=4), pools have 2 unacq must6
    # Role 2: 4 learned, Role 3: 5 learned -> min(4, 5) <= 4 -> c1_weight_collapse_flag == 1.0
    synth_H = (
        (1, 1, 6, 6, 1),
        (1, 2, 6, 6, 1),
        (1, 2, 6, 4, 2),
        (1, 2, 0, 2, 2),
        (2, 1, 6, 3, 1),
        (2, 2, 6, 2, 3),
        (3, 1, 6, 5, 1),
        (3, 2, 0, 2, 4),
    )
    synth_pools = (
        (6, 0),            # role 1 rare: 1 unacq must6 (total role 1 = 6+2+4=12)
        (6, 2, 0, 0),      # role 1 common: 1 unacq must6, slot 2 has target=2 -> role_m6_unacq[0] == 2
        (0, 0),            # role 2 rare (total role 2 = 4+2+6=12)
        (0, 0, 0, 0, 0, 0),
        (0, 0),            # role 3 rare (total role 3 = 5+2+5=12)
        (0, 0, 0, 0, 0),
    )
    base_core = sim.initial_from_pools(guide.pools)
    shop_core = replace(
        base_core,
        phase="SHOP",
        floor=15,
        node=32,
        shopOrdinal=3,
        coins=450,
        restocks=1,
        H=synth_H,
        pools=synth_pools,
        cap=sum(r[2] * r[4] for r in synth_H) + sum(sum(p) for p in synth_pools),
        stock=((2, 0, 0), (1, 0, 0)),
        offer=(),
        source=None,
    )
    goods = (
        SimpleNamespace(sid=0, type="drink", role=1, note_id=0, quantity=1, price=100, base_price=200, purchased=False),
        SimpleNamespace(sid=1, type="drink", role=1, note_id=0, quantity=1, price=160, base_price=200, purchased=False),
        SimpleNamespace(sid=2, type="drink", role=2, note_id=0, quantity=1, price=100, base_price=200, purchased=False),
        SimpleNamespace(sid=3, type="note", role=0, note_id=90022, quantity=5, price=72, base_price=90, purchased=False),
    )
    shop_state = SimpleNamespace(core=shop_core, notes=(10,) * 13, setup=setup, goods=goods)
    shop_acts = (
        sim.Action("BUY", index=1, price=100, type=1),
        sim.Action("BUY", index=1, price=100, type=2),
        sim.Action("RESTOCK", index=0, price=100, type=0),
        sim.Action("LEAVE", index=0, price=0, type=0),
    )
    f_shop_py = encode_joint_menu(shop_state, shop_acts, rules, budget, use_fast_cpp=False)
    f_shop_fast = encode_joint_menu(shop_state, shop_acts, rules, budget, use_fast_cpp=True)
    assert np.array_equal(f_shop_py["cond_state"], f_shop_fast["cond_state"])
    assert np.array_equal(f_shop_py["cond_actions"], f_shop_fast["cond_actions"])

    cs = f_shop_py["cond_state"]
    ca = f_shop_py["cond_actions"]
    assert cs[160] == 1.0                                      # c1_weight_collapse_flag
    assert cs[161] == pytest.approx(2.0 / 4.0)                 # c1_collapse_severity
    assert cs[162] == pytest.approx(6.0 / 6.0)                 # lead_ordinary_slots_norm
    assert cs[163] == pytest.approx(1.0 / 2.0)                 # restocks_left_norm
    assert cs[164] == pytest.approx(0.5)                       # restock_preserve_f20_risk (ord<4, restocks==1, m6u0>0)
    assert cs[165] == 0.0                                      # not F20
    assert cs[166] == pytest.approx(1.0 / 3.0)                 # spec_drinks_on_shelf=1
    assert cs[167] == pytest.approx(2.0 / 4.0)                 # ord_drinks_on_shelf=2
    assert cs[168] == 0.0 and cs[169] == 0.0                   # not PAGE
    assert cs[170] == 0.0                                      # not F20
    assert cs[171] == pytest.approx(4.0 / 6.0)                 # lead_unmaxed_u=4

    assert ca[0, 85] == 1.0 and ca[0, 84] == 0.0               # BUY ord drink under collapse with spec>0
    assert ca[1, 84] == 1.0 and ca[1, 85] == 0.0               # BUY spec drink under c1>=6 & m6u0>0
    assert ca[2, 83] == 1.0                                    # RESTOCK burns last restock pre-F20
    assert float(ca[3, 80:88].sum()) == 0.0                    # LEAVE triggers none

    # 3) MAA 风格货架（type="specified_drink" 无 .role 属性）与 F20 spec=0 危机 + 低币 regime
    f20_core = replace(shop_core, floor=20, node=46, shopOrdinal=4, restocks=0, coins=500, stock=((1, 0, 0), (0, 0, 0)))
    maa_goods_spec = (
        SimpleNamespace(sid=0, type="specified_drink", note_id=0, quantity=1, price=100, base_price=200, bought=False),
        SimpleNamespace(sid=1, type="drink", note_id=0, quantity=1, price=100, base_price=200, bought=False),
    )
    f_maa = encode_joint_menu(
        SimpleNamespace(core=f20_core, notes=(10,) * 13, setup=setup, goods=maa_goods_spec),
        (sim.Action("LEAVE"),),
        rules,
        budget,
        use_fast_cpp=False,
    )
    assert f_maa["cond_state"][166] == pytest.approx(1.0 / 3.0)
    assert f_maa["cond_state"][167] == pytest.approx(1.0 / 4.0)
    assert f_maa["cond_state"][165] == 0.0
    assert f_maa["cond_state"][170] == 1.0

    f_f20_crisis = encode_joint_menu(
        SimpleNamespace(core=f20_core, notes=(10,) * 13, setup=setup, goods=(maa_goods_spec[1],)),
        (sim.Action("LEAVE"),),
        rules,
        budget,
        use_fast_cpp=False,
    )
    assert f_f20_crisis["cond_state"][165] == 1.0  # F20 SHOP, spec=0, m6u0>0
    assert f_f20_crisis["cond_state"][166] == 0.0

    # 4) PAGE 阶段：Lv0-must6 (含稀有) + 放弃标记 + 污染主控新卡 + 定向主控刷新寻 m6
    src_main = sim.Source(rarity="regular", roleMode="main", boundRole=1, returnPhase="SHOP", rerollAllowed=True)
    offer_lv0 = (
        (1, 1, 1, 6, 0, 1, 1),  # rare Lv0 must6
        (1, 1, 2, 2, 0, 1, 2),  # new lead filler (target < 6)
        (0, 1, 2, 6, 4, 5, 0),  # existing card upgrade
    )
    page_core = replace(
        shop_core,
        phase="PAGE",
        source=src_main,
        offer=offer_lv0,
    )
    page_acts = (
        sim.Action("SELECT", index=1),
        sim.Action("SELECT", index=2),
        sim.Action("SELECT", index=3),
        sim.Action("REROLL", price=40),
    )
    f_page = encode_joint_menu(
        SimpleNamespace(core=page_core, notes=(10,) * 13, setup=setup, goods=()),
        page_acts,
        rules,
        budget,
        use_fast_cpp=False,
    )
    f_page_fast = encode_joint_menu(
        SimpleNamespace(core=page_core, notes=(10,) * 13, setup=setup, goods=()),
        page_acts,
        rules,
        budget,
        use_fast_cpp=True,
    )
    assert np.array_equal(f_page["cond_state"], f_page_fast["cond_state"])
    assert np.array_equal(f_page["cond_actions"], f_page_fast["cond_actions"])
    assert f_page["cond_state"][168] == 1.0
    assert f_page["cond_state"][169] == 1.0
    assert f_page["cond_actions"][0, 80] == 1.0 and f_page["cond_actions"][0, 81] == 1.0 and f_page["cond_actions"][0, 82] == 0.0
    assert f_page["cond_actions"][1, 80] == 0.0 and f_page["cond_actions"][1, 82] == 1.0 and f_page["cond_actions"][1, 86] == 1.0
    assert f_page["cond_actions"][2, 82] == 1.0 and f_page["cond_actions"][2, 86] == 0.0
    assert f_page["cond_actions"][3, 82] == 1.0 and f_page["cond_actions"][3, 87] == 0.0  # page has Lv0-must6 -> [87] must be 0!

    # 无 Lv0-must6 的定向主控页 -> REROLL 触发 [87] == 1.0
    offer_no_lv0 = (
        (1, 1, 2, 2, 0, 1, 2),
        (0, 1, 2, 6, 4, 5, 0),
        (0, 1, 2, 0, 2, 3, 0),
    )
    f_page_reroll = encode_joint_menu(
        SimpleNamespace(core=replace(page_core, offer=offer_no_lv0), notes=(10,) * 13, setup=setup, goods=()),
        page_acts,
        rules,
        budget,
        use_fast_cpp=False,
    )
    assert f_page_reroll["cond_state"][168] == 0.0
    assert f_page_reroll["cond_state"][169] == 0.0
    assert f_page_reroll["cond_actions"][3, 87] == 1.0
    assert f_page_reroll["cond_actions"][0, 86] == 1.0


def test_v4_python_vs_native_cpp_24_episodes_exact_parity():
    """24 局多队全塔 (DEV_SEED=2026970000)：Python vs fast_bridge vs C++17 NativeBatchSim 0.0e+00 对拍。"""
    _ensure_native_libs()
    ensure_trainer_on_path()
    from integrated_r3.stella.environment import legal_actions as pure_legal_fn
    from stella.note_rules import NoteSetup

    rules = _get_rules()
    guide = build_light_dust_guide_spec()
    meta32 = load_meta_32_presets()

    # 8 局光尘沙 (4 秘纹套 x 2) + 16 局六属 Meta32 = 24 局多队全覆盖
    tasks = []
    for i in range(8):
        main_d, aux_d = guide.loadout_variants[i % len(guide.loadout_variants)]
        setup = NoteSetup(
            tower=guide.tower,
            main_disc_ids=main_d,
            auxiliary_discs=aux_d,
            lead_element=guide.lead_element,
        )
        tasks.append((f"ld_{i}", guide.pools, setup, DEV_SEED + 100 + i))
    for i in range(16):
        m = meta32[(i * 2) % len(meta32)]
        setup = draw_setup_for_element(DEV_SEED + 200 + i, m.tower, m.lead_element, rules, disc_eet=m.element_eet)
        tasks.append((m.team_id, m.pools, setup, DEV_SEED + 200 + i))

    max_err_cs = 0.0
    max_err_ca = 0.0
    max_err_pure = 0.0
    max_err_fast_cs = 0.0
    max_err_fast_ca = 0.0
    total_steps = 0
    fired_state_tail = np.zeros(12, dtype=bool)
    fired_act_tail = np.zeros(8, dtype=bool)

    for idx, (tid, pools, setup, seed) in enumerate(tasks):
        budget = ModifierBudget(5, 15) if (idx % 2 == 0) else ModifierBudget(0, 0)
        ep = make_fast_joint_episode(pools, seed=seed, setup=setup, name=tid, strict_live_events=True)
        act_rng = Random(seed ^ 0xA55A)

        with NativeBatchSim.create_episodes(pools, setup, rules, [seed], budget=budget, strict_live_events=True) as nsim:
            step_i = 0
            while not ep.done:
                acts = ep.actions
                enc_c = nsim.batch_encode_menus([0])
                enc_py = encode_joint_menu(
                    ep.state, acts, rules, budget, pure_legal_actions_fn=pure_legal_fn, use_fast_cpp=False
                )
                enc_fb = encode_joint_menu(
                    ep.state, acts, rules, budget, pure_legal_actions_fn=pure_legal_fn, use_fast_cpp=True
                )

                assert enc_c["cond_state"].shape == (1, 172)
                assert enc_c["cond_actions"].shape == (len(acts), 88)
                assert np.array_equal(enc_c["joint_to_pure"], enc_py["joint_to_pure"])

                err_cs = float(np.max(np.abs(enc_c["cond_state"][0] - enc_py["cond_state"])))
                err_ca = float(np.max(np.abs(enc_c["cond_actions"] - enc_py["cond_actions"]))) if len(acts) else 0.0
                err_p = float(np.max(np.abs(enc_c["pure_rows"] - enc_py["pure_rows"])))
                err_fcs = float(np.max(np.abs(enc_fb["cond_state"] - enc_py["cond_state"])))
                err_fca = float(np.max(np.abs(enc_fb["cond_actions"] - enc_py["cond_actions"]))) if len(acts) else 0.0

                max_err_cs = max(max_err_cs, err_cs)
                max_err_ca = max(max_err_ca, err_ca)
                max_err_pure = max(max_err_pure, err_p)
                max_err_fast_cs = max(max_err_fast_cs, err_fcs)
                max_err_fast_ca = max(max_err_fast_ca, err_fca)

                assert err_cs == 0.0, f"{tid} step={step_i} phase={ep.state.core.phase}: cond_state err={err_cs}"
                assert err_ca == 0.0, f"{tid} step={step_i} phase={ep.state.core.phase}: cond_actions err={err_ca}"
                assert err_p <= 6.0e-8, f"{tid} step={step_i}: pure_rows err={err_p}"
                assert err_fcs == 0.0, f"{tid} step={step_i}: fast_bridge cond_state err={err_fcs}"
                assert err_fca == 0.0, f"{tid} step={step_i}: fast_bridge cond_actions err={err_fca}"

                fired_state_tail |= (enc_c["cond_state"][0, 160:172] > 0.0)
                if len(acts) > 0:
                    fired_act_tail |= (enc_c["cond_actions"][:, 80:88] > 0.0).any(axis=0)

                chosen_i = act_rng.randrange(len(acts))
                ep.step(acts[chosen_i])
                nsim.batch_step([chosen_i], [0])
                step_i += 1
                total_steps += 1

            assert bool(nsim.done_mask()[0])

    print(
        f"\n[v4 24-ep Parity] steps={total_steps} | "
        f"cond_state={max_err_cs:.1e} cond_actions={max_err_ca:.1e} pure_rows={max_err_pure:.2e} | "
        f"fast_bridge=({max_err_fast_cs:.1e}, {max_err_fast_ca:.1e}) | "
        f"fired_cs={int(fired_state_tail.sum())}/12 fired_ca={int(fired_act_tail.sum())}/8"
    )
    assert total_steps >= 1600
    assert max_err_cs == 0.0
    assert max_err_ca == 0.0
    assert max_err_pure <= 6.0e-8
    assert int(fired_state_tail.sum()) == 12
    assert int(fired_act_tail.sum()) == 8


def _collect_diverse_menus(rules, guide, setup, *, n_menus: int = 36):
    """采集覆盖 PAGE / SHOP (含 BUY_NOTE) / EVENT / F20 tail_domain / 双档预算的真实菜单。"""
    menus = []
    for ep_i in range(6):
        ep = make_fast_joint_episode(guide.pools, seed=DEV_SEED + 500 + ep_i, setup=setup)
        rng = Random(DEV_SEED + 600 + ep_i)
        budget = ModifierBudget(5, 15) if (ep_i % 2 == 0) else ModifierBudget(0, 0)
        step = 0
        while not ep.done and len(menus) < n_menus:
            acts = ep.actions
            core = ep.state.core
            is_interesting = (
                len(acts) > 1
                and (step % 4 == 0 or core.phase in ("SHOP", "EVENT") or core.floor >= 19)
            )
            if is_interesting:
                menus.append(encode_joint_menu(ep.state, acts, rules, budget))
            ep.step(acts[rng.randrange(len(acts))])
            step += 1
        if len(menus) >= n_menus:
            break
    assert len(menus) >= 20
    return menus


def test_v4_lossless_warmstart_from_v2_npz_and_pt():
    """验证从现役 v2 .npz 与跨代 .pt 热启动至 v4 (172/88 + dual_stage_head) 达到 step-0 max|ΔQ|<1e-4 & 100% argmax。"""
    torch = pytest.importorskip("torch")
    from stellalab.model_cond import CADENZA_II_PT, ConditionedJointGradNet
    from stellalab.torch_batch_policy import BatchedTorchPolicy

    _ensure_native_libs()
    rules = _get_rules()
    guide, setup = _make_guide_setup()
    menus = _collect_diverse_menus(rules, guide, setup, n_menus=32)
    batch = collate_encoded_menus(menus)

    v2_paths = [p for p in (V2_LD_NPZ, V2_UNIV_NPZ) if p.is_file()]
    assert len(v2_paths) == 2, f"Expected both v2 .npz checkpoints under {EXPORTS_DIR}"

    for npz_path in v2_paths:
        v2_np = NumpyConditionedJointPolicy.load(npz_path)
        v2_bnp = BatchedNumpyPolicy.load(npz_path)
        assert v2_np.cond_state_dim == 160 and v2_np.cond_action_dim == 80
        assert v2_np.dual_stage_head is False

        model = ConditionedJointGradNet.from_cadenza_ii(
            CADENZA_II_PT, device="cpu", freeze_pure=True, dual_stage_head=True
        )
        info = model.load_warmstart_compatible(npz_path)
        model.eval()

        assert info["format"] == "npz"
        assert info["source_cond_state_dim"] == 160
        assert info["source_cond_action_dim"] == 80
        assert info["target_cond_state_dim"] == 172
        assert info["target_cond_action_dim"] == 88
        assert info["source_dual_stage_head"] is False
        assert info["target_dual_stage_head"] is True
        assert "root_in.0.weight" in info["expanded"]
        assert "action_in.0.weight" in info["expanded"]
        assert "early_head_out.weight" in info["initialized_new_keys"]
        assert "late_head_out.weight" in info["initialized_new_keys"]

        # 验证 PyTorch warmstart v4 vs 原版 v2 NumPy / BatchedNumpy / BatchedTorchPolicy.from_model / C++ NativeNN
        b_torch = BatchedTorchPolicy.from_model(model, device="cpu", compute_dtype="float32")
        assert b_torch.cond_state_dim == 172 and b_torch.cond_action_dim == 88 and b_torch.dual_stage_head is True

        ref_batch = v2_bnp.predict_batch(
            batch.pure_rows, batch.pure_offsets, batch.cond_state,
            batch.cond_actions, batch.joint_to_pure, batch.act_offsets,
            rollout_only=False,
        )
        v4_torch_batch = b_torch.predict_batch(
            batch.pure_rows, batch.pure_offsets, batch.cond_state,
            batch.cond_actions, batch.joint_to_pure, batch.act_offsets,
            rollout_only=False,
        )

        max_dq_pt = 0.0
        max_dv_pt = 0.0
        max_dp_pt = 0.0
        argmax_matches = 0
        for feat in menus:
            ref_one = v2_np.predict_encoded(feat)
            with torch.no_grad():
                pt_out = model(
                    torch.from_numpy(feat["pure_rows"]).unsqueeze(0),
                    torch.ones((1, feat["pure_rows"].shape[0]), dtype=torch.bool),
                    torch.from_numpy(feat["joint_to_pure"]).unsqueeze(0),
                    torch.from_numpy(feat["cond_state"]).unsqueeze(0),
                    torch.from_numpy(feat["cond_actions"]).unsqueeze(0),
                    torch.ones((1, feat["cond_actions"].shape[0]), dtype=torch.bool),
                )
            q_pt = pt_out["q"][0].numpy()
            v_pt = float(pt_out["v_state"][0].item())
            sp_pt = pt_out["state_probs"][0].numpy()
            max_dq_pt = max(max_dq_pt, float(np.max(np.abs(q_pt - ref_one["q"]))))
            max_dv_pt = max(max_dv_pt, abs(v_pt - float(ref_one["v_state"])))
            max_dp_pt = max(max_dp_pt, float(np.max(np.abs(sp_pt - ref_one["state_probs"]))))
            if int(np.argmax(q_pt)) == int(np.argmax(ref_one["q"])):
                argmax_matches += 1

        max_dq_bt = float(np.max(np.abs(v4_torch_batch["q"] - ref_batch["q"])))
        print(
            f"\n[Warmstart {npz_path.name}] menus={len(menus)} | "
            f"max|ΔQ|_pt={max_dq_pt:.2e} max|ΔV|={max_dv_pt:.2e} max|ΔP|={max_dp_pt:.2e} "
            f"max|ΔQ|_bt={max_dq_bt:.2e} argmax={argmax_matches}/{len(menus)}"
        )
        assert max_dq_pt < 1e-4
        assert max_dv_pt < 1e-4
        assert max_dp_pt < 1e-4
        assert max_dq_bt < 1e-4
        assert argmax_matches == len(menus)

        # 同时验证旧版 v2 .npz 直接在 C++17 NativeNNModel 上吃 172/88 特征零偏差！
        with NativeNNModel.load(npz_path, precision="fp32", num_threads=2) as nn_v2:
            assert nn_v2.cond_state_dim == 160 and nn_v2.cond_action_dim == 80 and nn_v2.dual_stage_head is False
            c_out = nn_v2.forward_batch(
                batch.pure_rows, batch.pure_offsets, batch.cond_state,
                batch.cond_actions, batch.joint_to_pure, batch.act_offsets,
                rollout_only=False,
            )
            assert float(np.max(np.abs(c_out["q"] - ref_batch["q"]))) < 1e-4
            assert np.array_equal(c_out["chosen"], v4_torch_batch["chosen"])

    # 额外验证：从合成 148/68 .pt 单头 checkpoint 热启动至 v4 172/88 双阶段头
    work_dir = PROJECT_ROOT / ".tmp" / "v4_warmstart_pt_test"
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        m_small = ConditionedJointGradNet.from_cadenza_ii(
            CADENZA_II_PT, device="cpu", width=64, state_blocks=1, action_blocks=1, freeze_pure=True, dual_stage_head=False
        )
        sd_148 = {k: v.clone() for k, v in m_small.state_dict().items()}
        sd_148["root_in.0.weight"] = sd_148["root_in.0.weight"][:, : m_small.pure_root_dim + 148].contiguous()
        sd_148["action_in.0.weight"] = sd_148["action_in.0.weight"][:, : 64 + m_small.pure_action_dim + 2 + 68].contiguous()
        pt_148 = work_dir / "synth_148_68.pt"
        torch.save({"state_dict": sd_148, "model_kwargs": {"width": 64, "state_blocks": 1, "action_blocks": 1}}, pt_148)

        m_v4 = ConditionedJointGradNet.from_cadenza_ii(
            CADENZA_II_PT, device="cpu", width=64, state_blocks=1, action_blocks=1, freeze_pure=True, dual_stage_head=True
        )
        info_148 = m_v4.load_warmstart_compatible(pt_148)
        assert info_148["format"] == "pt"
        assert info_148["source_cond_state_dim"] == 148
        assert info_148["source_cond_action_dim"] == 68
        assert info_148["target_cond_state_dim"] == 172
        assert info_148["target_cond_action_dim"] == 88
        assert float(m_v4.root_in[0].weight[:, m_v4.pure_root_dim + 148 :].abs().max().item()) == 0.0
        assert float(m_v4.action_in[0].weight[:, 64 + m_v4.pure_action_dim + 2 + 68 :].abs().max().item()) == 0.0
        assert float(m_v4.early_head_out.weight.abs().max().item()) == 0.0
        assert float(m_v4.late_head_out.weight.abs().max().item()) == 0.0
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def test_v4_five_way_runtime_parity_nonzero_dual_stage():
    """非零随机 dual_stage_head 权重：5 路推理 (PyTorch / Numpy / BatchedNumpy / BatchedTorch / C++17 NativeNN) <1e-4 对拍 + 融合滚演验证。"""
    torch = pytest.importorskip("torch")
    from stellalab.model_cond import CADENZA_II_PT, ConditionedJointGradNet
    from stellalab.torch_batch_policy import BatchedTorchPolicy

    _ensure_native_libs()
    rules = _get_rules()
    guide, setup = _make_guide_setup()
    menus = _collect_diverse_menus(rules, guide, setup, n_menus=36)
    batch = collate_encoded_menus(menus)

    work_dir = PROJECT_ROOT / ".tmp" / "v4_five_way_parity"
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        torch.manual_seed(20261209)
        model = ConditionedJointGradNet.from_cadenza_ii(
            CADENZA_II_PT,
            device="cpu",
            width=64,
            state_blocks=1,
            action_blocks=1,
            freeze_pure=True,
            dual_stage_head=True,
        )
        # 注入显著非零权重覆盖全部算子（含 stage_gate / early_head / late_head / FiLM / prior_scale）
        with torch.no_grad():
            model.state_val_head[2].weight.normal_(0.0, 0.25)
            model.state_val_head[2].bias.fill_(172.0)
            model.q_head_out.weight.normal_(0.0, 0.12)
            model.q_head_out.bias.fill_(0.15)
            model.stage_gate[0].weight.normal_(0.0, 0.15)
            model.stage_gate[0].bias.normal_(0.0, 0.20)
            model.stage_gate[2].weight.normal_(0.0, 0.45)
            model.stage_gate[2].bias.fill_(0.25)
            model.early_head_hidden.weight.normal_(0.0, 0.15)
            model.early_head_out.weight.normal_(0.0, 0.30)
            model.early_head_out.bias.fill_(0.30)
            model.late_head_hidden.weight.normal_(0.0, 0.15)
            model.late_head_out.weight.normal_(0.0, 0.30)
            model.late_head_out.bias.fill_(-0.20)
            model.root_blocks[0].film.weight.normal_(0.0, 0.06)
            model.action_blocks[0].film.weight.normal_(0.0, 0.06)
            model.prior_scale.fill_(1.65)
        model.eval()

        # 验证 dual_stage_head 确实产生非平凡贡献（避免假阳）
        pt_q_list, pt_v_list, pt_adv_list, pt_sp_list, pt_ap_list = [], [], [], [], []
        for feat in menus:
            with torch.no_grad():
                out = model(
                    torch.from_numpy(feat["pure_rows"]).unsqueeze(0),
                    torch.ones((1, feat["pure_rows"].shape[0]), dtype=torch.bool),
                    torch.from_numpy(feat["joint_to_pure"]).unsqueeze(0),
                    torch.from_numpy(feat["cond_state"]).unsqueeze(0),
                    torch.from_numpy(feat["cond_actions"]).unsqueeze(0),
                    torch.ones((1, feat["cond_actions"].shape[0]), dtype=torch.bool),
                )
            pt_q_list.append(out["q"][0].numpy())
            pt_v_list.append(float(out["v_state"][0].item()))
            pt_adv_list.append(out["adv_delta"][0].numpy())
            pt_sp_list.append(out["state_probs"][0].numpy())
            pt_ap_list.append(out["action_probs"][0].numpy())
        pt_q_all = np.concatenate(pt_q_list, axis=0)
        pt_v_all = np.asarray(pt_v_list, dtype=np.float32)
        pt_adv_all = np.concatenate(pt_adv_list, axis=0)
        pt_sp_all = np.stack(pt_sp_list, axis=0)
        pt_ap_all = np.concatenate(pt_ap_list, axis=0)
        assert float(np.max(np.abs(pt_adv_all))) > 0.15
        # 直接核验双阶段头本身贡献 > 0.1（清零 early/late 后对比）
        with torch.no_grad():
            eo_bak, eb_bak = model.early_head_out.weight.clone(), model.early_head_out.bias.clone()
            lo_bak, lb_bak = model.late_head_out.weight.clone(), model.late_head_out.bias.clone()
            model.early_head_out.weight.zero_()
            model.early_head_out.bias.zero_()
            model.late_head_out.weight.zero_()
            model.late_head_out.bias.zero_()
            pt_q_single = np.concatenate(
                [
                    model(
                        torch.from_numpy(f["pure_rows"]).unsqueeze(0),
                        torch.ones((1, f["pure_rows"].shape[0]), dtype=torch.bool),
                        torch.from_numpy(f["joint_to_pure"]).unsqueeze(0),
                        torch.from_numpy(f["cond_state"]).unsqueeze(0),
                        torch.from_numpy(f["cond_actions"]).unsqueeze(0),
                        torch.ones((1, f["cond_actions"].shape[0]), dtype=torch.bool),
                    )["q"][0].numpy()
                    for f in menus
                ],
                axis=0,
            )
            model.early_head_out.weight.copy_(eo_bak)
            model.early_head_out.bias.copy_(eb_bak)
            model.late_head_out.weight.copy_(lo_bak)
            model.late_head_out.bias.copy_(lb_bak)
        assert float(np.max(np.abs(pt_q_all - pt_q_single))) > 0.10

        # 保存 .pt & 导出 .npz
        pt_path = work_dir / "v4_dual.pt"
        npz_path = work_dir / "v4_dual.npz"
        torch.save(
            {
                "architecture": model.architecture,
                "model_kwargs": {
                    "width": model.width,
                    "state_blocks": model.state_blocks_count,
                    "action_blocks": model.action_blocks_count,
                    "dual_stage_head": True,
                },
                "cond_state_dim": COND_STATE_DIM,
                "cond_action_dim": COND_ACTION_DIM,
                "state_dict": model.state_dict(),
                "meta": {"test": "v4_five_way"},
            },
            pt_path,
        )
        export_meta = export_pt_to_npz(pt_path, npz_path, model_id="v4_dual_test")
        assert export_meta["cond_state_dim"] == 172
        assert export_meta["cond_action_dim"] == 88
        assert export_meta["dual_stage_head"] is True

        # 1) Pure NumPy single-menu engine
        np_pol = NumpyConditionedJointPolicy.load(npz_path)
        assert np_pol.cond_state_dim == 172 and np_pol.cond_action_dim == 88 and np_pol.dual_stage_head is True
        np_q_all = np.concatenate([np_pol.predict_encoded(f)["q"] for f in menus], axis=0)
        assert float(np.max(np.abs(np_q_all - pt_q_all))) < 1e-4

        # 2) BatchedNumpyPolicy (rollout_only=False & True)
        bnp = BatchedNumpyPolicy.load(npz_path)
        assert bnp.cond_state_dim == 172 and bnp.cond_action_dim == 88 and bnp.dual_stage_head is True
        bnp_full = bnp.predict_batch(
            batch.pure_rows, batch.pure_offsets, batch.cond_state,
            batch.cond_actions, batch.joint_to_pure, batch.act_offsets,
            rollout_only=False,
        )
        bnp_ro = bnp.predict_batch(
            batch.pure_rows, batch.pure_offsets, batch.cond_state,
            batch.cond_actions, batch.joint_to_pure, batch.act_offsets,
            rollout_only=True,
        )
        assert float(np.max(np.abs(bnp_full["q"] - pt_q_all))) < 1e-4
        assert float(np.max(np.abs(bnp_full["v_state"] - pt_v_all))) < 1e-4
        assert float(np.max(np.abs(bnp_full["adv_delta"] - pt_adv_all))) < 1e-4
        assert float(np.max(np.abs(bnp_full["state_probs"] - pt_sp_all))) < 1e-4
        assert float(np.max(np.abs(bnp_full["action_probs"] - pt_ap_all))) < 1e-4

        # 3) BatchedTorchPolicy.from_model (zero-disk-IO) & .load + snapshot isolation
        bt_live = BatchedTorchPolicy.from_model(model, device="cpu", compute_dtype="float32")
        bt_disk = BatchedTorchPolicy.load(npz_path, device="cpu", use_fp16_gemm=False)
        assert bt_live.dual_stage_head is True and bt_disk.dual_stage_head is True

        bt_full = bt_live.predict_batch(
            batch.pure_rows, batch.pure_offsets, batch.cond_state,
            batch.cond_actions, batch.joint_to_pure, batch.act_offsets,
            rollout_only=False,
        )
        bt_ro = bt_live.predict_batch(
            batch.pure_rows, batch.pure_offsets, batch.cond_state,
            batch.cond_actions, batch.joint_to_pure, batch.act_offsets,
            rollout_only=True,
        )
        bt_disk_full = bt_disk.predict_batch(
            batch.pure_rows, batch.pure_offsets, batch.cond_state,
            batch.cond_actions, batch.joint_to_pure, batch.act_offsets,
            rollout_only=False,
        )
        assert float(np.max(np.abs(bt_full["q"] - pt_q_all))) < 1e-4
        assert float(np.max(np.abs(bt_full["v_state"] - pt_v_all))) < 1e-4
        assert float(np.max(np.abs(bt_full["adv_delta"] - pt_adv_all))) < 1e-4
        assert float(np.max(np.abs(bt_full["state_probs"] - pt_sp_all))) < 1e-4
        assert float(np.max(np.abs(bt_full["action_probs"] - pt_ap_all))) < 1e-4
        assert float(np.max(np.abs(bt_full["q"] - bt_disk_full["q"]))) < 1e-5
        assert np.array_equal(bt_full["chosen"], bt_ro["chosen"])
        assert np.array_equal(bt_full["chosen"], bnp_ro["chosen"])

        # 验证 from_model 快照隔离：原地修改 model 参数不影响已构造的 bt_live
        with torch.no_grad():
            orig_eo = model.early_head_out.weight.clone()
            model.early_head_out.weight.zero_()
            bt_after_mut = bt_live.predict_batch(
                batch.pure_rows, batch.pure_offsets, batch.cond_state,
                batch.cond_actions, batch.joint_to_pure, batch.act_offsets,
                rollout_only=False,
            )
            assert np.array_equal(bt_after_mut["q"], bt_full["q"])
            model.early_head_out.weight.copy_(orig_eo)

        # 4) C++17 NativeNNModel (FP32 & F16C) + fused in-C++ rollout
        with NativeNNModel.load(npz_path, precision="fp32", num_threads=2) as nn_fp32:
            assert nn_fp32.cond_state_dim == 172 and nn_fp32.cond_action_dim == 88 and nn_fp32.dual_stage_head is True
            c_full = nn_fp32.forward_batch(
                batch.pure_rows, batch.pure_offsets, batch.cond_state,
                batch.cond_actions, batch.joint_to_pure, batch.act_offsets,
                rollout_only=False,
            )
            c_ro = nn_fp32.forward_batch(
                batch.pure_rows, batch.pure_offsets, batch.cond_state,
                batch.cond_actions, batch.joint_to_pure, batch.act_offsets,
                rollout_only=True,
            )
            dq_c = float(np.max(np.abs(c_full["q"] - pt_q_all)))
            dv_c = float(np.max(np.abs(c_full["v_state"] - pt_v_all)))
            da_c = float(np.max(np.abs(c_full["adv_delta"] - pt_adv_all)))
            dsp_c = float(np.max(np.abs(c_full["state_probs"] - pt_sp_all)))
            dap_c = float(np.max(np.abs(c_full["action_probs"] - pt_ap_all)))
            print(
                f"\n[v4 5-Way Parity] menus={len(menus)} | "
                f"C++_FP32 vs PyTorch: max|ΔQ|={dq_c:.2e} ΔV={dv_c:.2e} Δadv={da_c:.2e} Δsp={dsp_c:.2e} Δap={dap_c:.2e}"
            )
            assert dq_c < 1e-4
            assert dv_c < 1e-4
            assert da_c < 1e-4
            assert dsp_c < 1e-4
            assert dap_c < 1e-4
            assert np.array_equal(c_full["chosen"], c_ro["chosen"])
            assert np.array_equal(c_full["chosen"], bt_full["chosen"])

            # 融合 C++ 全塔滚演 vs Python 锁步滚演（确认 rollout_to_end_fused 使用 172/88 无越界且结果一致）
            seeds = [DEV_SEED + 900 + k for k in range(4)]
            with NativeBatchSim.create_episodes(guide.pools, setup, rules, seeds, budget=ModifierBudget(5, 15)) as s_fused:
                res_fused = s_fused.rollout_to_end_fused(nn_fp32, num_threads=2)
                assert res_fused["done_mask"].all()
                assert res_fused["completed_envs"] == 4
            with NativeBatchSim.create_episodes(guide.pools, setup, rules, seeds, budget=ModifierBudget(5, 15)) as s_lock:
                while True:
                    ai = s_lock.active_indices()
                    if len(ai) == 0:
                        break
                    enc = s_lock.batch_encode_menus(ai)
                    chosen = bnp.choose_actions_batch(
                        enc["pure_rows"], enc["pure_offsets"], enc["cond_state"],
                        enc["cond_actions"], enc["joint_to_pure"], enc["act_offsets"],
                    )
                    s_lock.batch_step(chosen, ai)
                eval_lock = s_lock.batch_terminal_eval()
            assert np.allclose(res_fused["terminal_eval"]["reward"], eval_lock["reward"], atol=1e-6)

        with NativeNNModel.load(npz_path, precision="f16c", num_threads=2) as nn_f16c:
            c16 = nn_f16c.forward_batch(
                batch.pure_rows, batch.pure_offsets, batch.cond_state,
                batch.cond_actions, batch.joint_to_pure, batch.act_offsets,
                rollout_only=False,
            )
            assert float(np.max(np.abs(c16["q"] - pt_q_all))) < 5e-2
            assert np.isfinite(c16["q"]).all()

        # 5) 再验一次 dual_stage_head .pt -> model.load_warmstart_compatible round-trip
        m_reload = ConditionedJointGradNet.from_cadenza_ii(
            CADENZA_II_PT, device="cpu", width=64, state_blocks=1, action_blocks=1, freeze_pure=True, dual_stage_head=True
        )
        info_rt = m_reload.load_warmstart_compatible(npz_path)
        assert info_rt["source_dual_stage_head"] is True
        assert info_rt["initialized_new_keys"] == []
        bt_rt = BatchedTorchPolicy.from_model(m_reload, device="cpu", compute_dtype="float32")
        rt_out = bt_rt.predict_batch(
            batch.pure_rows, batch.pure_offsets, batch.cond_state,
            batch.cond_actions, batch.joint_to_pure, batch.act_offsets,
            rollout_only=False,
        )
        assert np.array_equal(rt_out["q"], bt_full["q"])
        assert float(np.max(np.abs(rt_out["q"] - pt_q_all))) < 1e-4
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
