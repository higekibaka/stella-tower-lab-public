"""单元测试：MaaStellaSora 零 PyTorch 适配包 (maa_dropin) 兼容性、端到端推理与终局修补顾问。"""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap
from time import perf_counter

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import MAA_NEURAL_ROOT
from stellalab.stage_maa_dropin import make_synthetic_v4_dual_stage_npz

MAA_CUSTOM_ROOT = MAA_NEURAL_ROOT.parent
SYSTEM_PYTHON = Path(r"C:\Program Files\Python312\python.exe")

if str(MAA_CUSTOM_ROOT) not in sys.path:
    sys.path.insert(0, str(MAA_CUSTOM_ROOT))

from climb_tower_neural.critic.environment import Action, PublicState, legal_actions
from climb_tower_neural.critic.vendor import stella_sim as sim
from climb_tower_neural.potential_adapter import prepare_actions

from maa_dropin import (
    JointMaaAdapter,
    JointModelConfig,
    PostRunPlan,
    build_postrun_plan,
    format_postrun_plan,
)
from stellalab.teams import build_light_dust_guide_spec


LIGHT_DUST_DISCS = (214066, 214067, 214038)


def _export_small_cadenza_npz(work_dir: Path) -> Path:
    """纯 NumPy 零 torch 合成一个确定性的小型 v4 测试 .npz（无需 Cadenza-II.pt 或 torch）。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    npz_path = work_dir / "small_synth_joint.npz"
    if npz_path.is_file():
        return npz_path
    make_synthetic_v4_dual_stage_npz(npz_path, seed=1234)
    return npz_path


@pytest.fixture(scope="module")
def exported_npz(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """在 pytest 临时目录导出测试 .npz（绝不污染仓库根目录）。"""
    work_dir = tmp_path_factory.mktemp("maa_dropin_test")
    return _export_small_cadenza_npz(work_dir)


def _build_maa_shop_fixture():
    """构造与 MaaStellaSora shop.py + potential_adapter.py 对齐的实机商店状态与货架。"""
    spec = build_light_dust_guide_spec()
    base = sim.initial_from_pools(spec.pools)
    # 模拟进入第 10 层商店，持有 500 金币，且已有部分已学潜能
    shop_base = replace(
        base,
        phase="SHOP",
        floor=10,
        node=22,
        shopOrdinal=2,
        coins=500,
        restocks=1,
        freeEnhance=True,
        paidIndex=0,
        source=None,
        offer=(),
    )
    visible_items = [
        {
            "slot": 1,
            "internal_name": "potential_drink",
            "quantity": 1,
            "price": 100,
            "bought": False,
            "trekker_specified": False,
        },
        {
            "slot": 2,
            "internal_name": "potential_drink",
            "quantity": 1,
            "price": 150,
            "bought": False,
            "trekker_specified": True,
        },
        {
            "slot": 3,
            "internal_name": "melody_of_lux",
            "quantity": 5,
            "price": 72,  # 5 枚 8 折（原价 90）
            "bought": False,
            "trekker_specified": False,
        },
        {
            "slot": 4,
            "internal_name": "melody_of_pummel",
            "quantity": 5,
            "price": 90,  # 5 枚原价 90
            "bought": True,  # 已售罄，应被忽略
            "trekker_specified": False,
        },
        {
            "slot": 5,
            "internal_name": "melody_of_skill",
            "quantity": 15,
            "price": 320,  # 15 枚 8 折（原价 400）
            "bought": False,
            "trekker_specified": False,
        },
    ]
    raw_candidates = [
        Action("BUY", index=1, price=100, key="shop_slot_1"),
        Action("BUY", index=2, price=150, key="shop_slot_2"),
        Action("BUY", index=3, price=72, key="shop_slot_3"),
        Action("BUY", index=5, price=320, key="shop_slot_5"),
        Action("RESTOCK", price=60),
        Action("LEAVE"),
    ]
    decision_context = {
        "kind": "shop",
        "visible_items": visible_items,
        "stock_read_complete": True,
        "enhancement_cost": 0,
        "refresh_cost": 60,
        "refresh_remaining": 1,
    }
    prepared = prepare_actions(shop_base, raw_candidates, decision_context)
    note_inventory = {
        "counts": {
            "melody_of_pummel": 8,
            "melody_of_luck": 15,
            "melody_of_burst": 4,
            "melody_of_stamina": 12,
            "melody_of_focus": 5,
            "melody_of_skill": 8,
            "melody_of_ultimate": 2,
            "melody_of_lux": 9,
            "melody_of_terra": None,  # 模拟实机未读到的槽位
        },
        "complete": False,
    }
    return prepared.state, prepared.actions, visible_items, note_inventory


def test_decide_from_maa_shop_buy_note_and_slot_mapping(exported_npz: Path):
    """实机风格调用 decide_from_maa：验证 BUY_NOTE 构造、selected_note_slot 映射与中英文塔名一致性。"""
    cfg = JointModelConfig(checkpoint=exported_npz, model_profile="light_dust_special")
    adapter = JointMaaAdapter(cfg)

    core_state, pure_actions, visible_items, note_inventory = _build_maa_shop_fixture()
    assert isinstance(core_state, PublicState)
    assert core_state.phase == "SHOP"

    res_en = adapter.decide_from_maa(
        core_state,
        pure_actions,
        note_inventory=note_inventory,
        main_discs=LIGHT_DUST_DISCS,
        visible_items=visible_items,
        tower="light_earth",
    )
    # 兼容 MaaStellaSora NoteRuntime 的中文塔名与 dict 列表格式 main_discs
    maa_discs_dicts = [
        {"slot": 1, "id": 214066, "name_zh": "指引前路的启明星"},
        {"slot": 2, "id": 214067, "name_zh": "永恒的闪耀"},
        {"slot": 3, "id": 214038, "name_zh": "波光漫游"},
    ]
    res_zh = adapter.decide_from_maa(
        core_state,
        pure_actions,
        note_inventory=note_inventory,
        main_discs=maa_discs_dicts,
        visible_items=visible_items,
        tower="光土",
    )

    # 2 个未售罄音符商品 (slot 3 melody_of_lux=90022, slot 5 melody_of_skill=90016) 被追加为 BUY_NOTE
    joint_actions = res_en["joint_actions"]
    buy_note_entries = [
        (idx, act) for idx, act in enumerate(joint_actions) if act.kind == "BUY_NOTE"
    ]
    assert len(buy_note_entries) == 2
    assert buy_note_entries[0][1].type == 90022
    assert buy_note_entries[1][1].type == 90016
    assert len(res_en["q_values"]) == len(pure_actions) + 2
    assert all(np.isfinite(res_en["q_values"]))
    assert 0.0 <= res_en["p_grad"] <= 1.0
    assert 0.0 <= res_en["p_must6"] <= 1.0
    assert 0.0 <= res_en["p_conc1"] <= 1.0

    # 校验 BUY_NOTE 动作下标到商店 UI 槽位 (3 和 5) 的精确映射
    expected_slot_map = {buy_note_entries[0][0]: 3, buy_note_entries[1][0]: 5}
    assert res_en["note_action_slots"] == expected_slot_map
    assert res_en["selected_note_slot"] == expected_slot_map.get(res_en["action_index"])

    # 中英文塔名与 dict/int main_discs 推理输出逐位一致
    assert np.allclose(res_en["q_values"], res_zh["q_values"], atol=1e-6)
    assert res_en["action_index"] == res_zh["action_index"]

    # 验证当 BUY_NOTE 获得最高分时，selected_note_slot 准确返回对应 UI 槽位 (slot 5)
    target_idx = buy_note_entries[1][0]
    orig_predict = adapter.policy.predict_encoded

    def _force_pick_second_note(feat):
        out = orig_predict(feat)
        q = np.full_like(out["q"], -10.0)
        q[target_idx] = 99.0
        out["q"] = q
        return out

    adapter.policy.predict_encoded = _force_pick_second_note
    try:
        res_forced = adapter.decide_from_maa(
            core_state,
            pure_actions,
            note_inventory=note_inventory,
            main_discs=LIGHT_DUST_DISCS,
            visible_items=visible_items,
            tower="light_earth",
        )
        assert res_forced["action_index"] == target_idx
        assert res_forced["action"].kind == "BUY_NOTE"
        assert res_forced["selected_note_slot"] == 5
    finally:
        adapter.policy.predict_encoded = orig_predict

    # 关闭商店买音符开关时，不构造 BUY_NOTE
    adapter.config.enable_shop_note_buying = False
    res_no_note = adapter.decide_from_maa(
        core_state,
        pure_actions,
        note_inventory=note_inventory,
        main_discs=LIGHT_DUST_DISCS,
        visible_items=visible_items,
        tower="light_earth",
    )
    assert len(res_no_note["q_values"]) == len(pure_actions)
    assert res_no_note["note_action_slots"] == {}
    assert res_no_note["selected_note_slot"] is None


def test_shop_note_cap_99_gate_and_official_base_price(exported_npz: Path):
    """回归验证：单类音符库存 >= 99 时不生成 BUY_NOTE，且官方基价与非标价格永不产生负折扣 OOD。"""
    from maa_dropin.joint_adapter import DEFAULT_NOTE_BASE_PRICE_PER_QTY

    assert DEFAULT_NOTE_BASE_PRICE_PER_QTY == {5: 90, 15: 400}

    cfg = JointModelConfig(checkpoint=exported_npz, model_profile="light_dust_special")
    adapter = JointMaaAdapter(cfg)
    core_state, pure_actions, visible_items, note_inventory = _build_maa_shop_fixture()

    # 让 melody_of_lux 达到 99（禁购），melody_of_skill 仍在 8（可买）
    capped_inv = {"counts": dict(note_inventory["counts"], melody_of_lux=99)}
    res = adapter.decide_from_maa(
        core_state,
        pure_actions,
        note_inventory=capped_inv,
        main_discs=LIGHT_DUST_DISCS,
        visible_items=visible_items,
        tower="light_earth",
    )
    buy_notes = [act for act in res["joint_actions"] if act.kind == "BUY_NOTE"]
    assert len(buy_notes) == 1
    assert buy_notes[0].type == 90016  # 仅保留 melody_of_skill (slot 5)
    assert list(res["note_action_slots"].values()) == [5]

    # 溢出 >99（例如 105）同样禁购
    over_inv = {"counts": dict(note_inventory["counts"], melody_of_lux=105, melody_of_skill=99)}
    res_over = adapter.decide_from_maa(
        core_state,
        pure_actions,
        note_inventory=over_inv,
        main_discs=LIGHT_DUST_DISCS,
        visible_items=visible_items,
        tower="light_earth",
    )
    assert res_over["note_action_slots"] == {}
    assert res_over["selected_note_slot"] is None

    # 非标高价商品兜底 base_price >= price，不产生负折扣率
    captured_goods = []
    orig_decide = adapter.decide_joint_state

    def _capture_goods(joint_state, joint_actions, rules=None):
        captured_goods.extend(joint_state.goods)
        return orig_decide(joint_state, joint_actions, rules=rules)

    adapter.decide_joint_state = _capture_goods
    try:
        odd_items = [
            {"slot": 3, "internal_name": "melody_of_lux", "quantity": 5, "price": 90, "bought": False},
            {"slot": 5, "internal_name": "melody_of_skill", "quantity": 15, "price": 400, "bought": False},
            {"slot": 6, "internal_name": "melody_of_luck", "quantity": 5, "price": 120, "bought": False},
        ]
        adapter.decide_from_maa(
            core_state,
            pure_actions,
            note_inventory=note_inventory,
            main_discs=LIGHT_DUST_DISCS,
            visible_items=odd_items,
            tower="light_earth",
        )
    finally:
        adapter.decide_joint_state = orig_decide

    note_goods = [g for g in captured_goods if g.type == "note"]
    assert len(note_goods) == 3
    for g in note_goods:
        assert g.base_price >= g.price
    assert note_goods[0].base_price == 90
    assert note_goods[1].base_price == 400
    assert note_goods[2].base_price == 120


def test_dynamic_budgets_and_early_reset_logic(exported_npz: Path):
    """验证 4 档修改道具预算动态切换与早退止损 (early_reset_recommend) 触发边界。"""
    cfg = JointModelConfig(
        checkpoint=exported_npz,
        pot_budget=0,
        note_budget=0,
        early_reset_enabled=True,
        early_reset_floor=11,
        early_reset_threshold=0.25,
    )
    adapter = JointMaaAdapter(cfg)
    core_state, pure_actions, visible_items, note_inventory = _build_maa_shop_fixture()

    # 4 档预算组合切换均可稳定推理
    seen_q = {}
    for pb in (0, 5):
        for nb in (0, 15):
            adapter.set_budgets(pot_budget=pb, note_budget=nb)
            res = adapter.decide_from_maa(
                core_state,
                pure_actions,
                note_inventory=note_inventory,
                main_discs=LIGHT_DUST_DISCS,
                visible_items=visible_items,
            )
            assert res["budget"] == {"pot_budget": pb, "note_budget": nb}
            assert all(np.isfinite(res["q_values"]))
            seen_q[(pb, nb)] = np.asarray(res["q_values"], dtype=np.float32)

    # 非零随机初始化残差头下，(0,0) 与 (5,15) 的条件化推理输出应产生可观测差异
    assert not np.allclose(seen_q[(0, 0)], seen_q[(5, 15)], atol=1e-7)

    # 越界预算校验
    with pytest.raises(ValueError):
        adapter.set_budgets(pot_budget=6)
    with pytest.raises(ValueError):
        adapter.set_budgets(note_budget=-1)
    with pytest.raises(ValueError):
        adapter.set_budgets(note_budget=16)

    # 早退触发逻辑：floor=10 < early_reset_floor=11 时，即使阈值=1.0 也不早退
    adapter.config.early_reset_enabled = True
    adapter.config.early_reset_floor = 11
    adapter.config.early_reset_threshold = 1.0
    res_low_floor = adapter.decide_from_maa(
        replace(core_state, floor=10),
        pure_actions,
        note_inventory=note_inventory,
        main_discs=LIGHT_DUST_DISCS,
        visible_items=visible_items,
    )
    assert res_low_floor["early_reset_recommend"] is False

    # floor=11 >= 11 且 p_grad < 1.0 -> 必须触发早退
    res_trigger = adapter.decide_from_maa(
        replace(core_state, floor=11),
        pure_actions,
        note_inventory=note_inventory,
        main_discs=LIGHT_DUST_DISCS,
        visible_items=visible_items,
    )
    assert res_trigger["p_grad"] < 1.0
    assert res_trigger["early_reset_recommend"] is True

    # 阈值设为 0.0 -> p_grad >= 0.0，不触发早退
    adapter.config.early_reset_threshold = 0.0
    res_safe = adapter.decide_from_maa(
        replace(core_state, floor=15),
        pure_actions,
        note_inventory=note_inventory,
        main_discs=LIGHT_DUST_DISCS,
        visible_items=visible_items,
    )
    assert res_safe["early_reset_recommend"] is False

    # 关闭早退开关 -> 即使楼层=18 且阈值=1.0 也不触发
    adapter.config.early_reset_enabled = False
    adapter.config.early_reset_threshold = 1.0
    res_disabled = adapter.decide_from_maa(
        replace(core_state, floor=18),
        pure_actions,
        note_inventory=note_inventory,
        main_discs=LIGHT_DUST_DISCS,
        visible_items=visible_items,
    )
    assert res_disabled["early_reset_recommend"] is False


def test_advise_postrun_light_dust_endgame_checklist(exported_npz: Path):
    """验证光尘沙终局状态下 advise_postrun() 生成精确且可读的中文修补清单。"""
    cfg = JointModelConfig(checkpoint=exported_npz, pot_budget=5, note_budget=15)
    adapter = JointMaaAdapter(cfg)

    # 构造光尘沙终局状态：
    # - 10 张必满 6 级潜能全部已解锁：其中 8 张已满 6 级，2 张分别在 4 级和 5 级（总缺口 3 点 <= 5 点）
    # - 非目标废牌中有 Lv.4 与 Lv.3 血包（可拆 3+2=5 点，最低留 1 级）
    # - 音符库存：光之音差 8 枚才够 15（当前 7 枚），强攻/专注有充足盈余，万籁之音 (15 枚) 可补足全开 6 条 1 级协奏
    endgame_H = (
        # (role, quality, target, actual, count)
        (1, 1, 6, 6, 2),  # 尘沙稀有 2 张必满6已满
        (1, 2, 6, 6, 4),  # 尘沙普通 4 张必满6已满
        (1, 2, 6, 4, 1),  # 尘沙普通 1 张必满6在 Lv.4（缺 2）
        (1, 2, 2, 2, 1),  # 尘沙次要目标 Lv.2
        (2, 1, 6, 5, 1),  # 火垂稀有 纯洁领域 Lv.5（缺 1）
        (2, 1, 4, 4, 1),  # 火垂稀有 积光成刃 Lv.4
        (2, 2, 6, 6, 1),  # 火垂普通 星芒坠落 Lv.6
        (2, 2, 0, 4, 1),  # 火垂普通 非目标血包 Lv.4（最多可拆 3 点）
        (3, 1, 6, 6, 1),  # 缇莉亚稀有 顽敌克制 Lv.6
        (3, 2, 0, 3, 1),  # 缇莉亚普通 非目标血包 Lv.3（最多可拆 2 点）
    )
    endgame_pools = (
        (0,),
        (0, 0, 0),
        (0,),
        (0, 0, 0, 0, 0, 0, 0),
        (0, 0),
        (1, 2, 0, 0, 0, 0, 0, 0),
    )
    endgame_state = replace(
        sim.initial_from_pools(build_light_dust_guide_spec().pools),
        phase="END",
        floor=20,
        H=endgame_H,
        pools=endgame_pools,
    )
    # 光尘沙 3 秘纹 [214066, 214067, 214038] 的 1 级协奏需求：
    # 光(melody_of_lux)>=15, 技伤(melody_of_skill)>=15, 暴击(melody_of_luck)>=15, 体力(melody_of_stamina)>=15
    note_inv = {
        "counts": {
            "melody_of_pummel": 20,   # 盈余可拆
            "melody_of_luck": 15,     # 已达标
            "melody_of_burst": 10,    # 盈余可拆
            "melody_of_stamina": 15,  # 已达标
            "melody_of_focus": 8,     # 盈余可拆
            "melody_of_skill": 15,    # 已达标
            "melody_of_lux": 7,       # 差 8 枚！
        }
    }

    plan, text = adapter.advise_postrun(endgame_state, note_inv, LIGHT_DUST_DISCS)
    assert isinstance(plan, PostRunPlan)
    assert plan.graduated_before is False
    assert plan.graduated_after is True
    assert plan.brew.must6_total == 10
    assert plan.brew.must6_maxed_before == 8
    assert plan.brew.must6_maxed_after == 10
    assert plan.brew.points_moved == 3
    assert plan.melody.lv1_count_before == 0
    assert plan.melody.lv1_count_after == 6
    assert plan.melody.all_lv1_after is True
    assert 8 <= plan.melody.notes_moved <= 15

    # 校验中文修补清单内容清晰可读
    for token in (
        "星塔终局修补建议",
        "【T0 达标毕业】",
        "臻藏之酿",
        "万籁之音",
        "光之音",
        "指引前路的启明星",
        "永恒的闪耀",
        "波光漫游",
    ):
        assert token in text, f"Missing {token!r} in:\n{text}"

    # 额外验证：若存在 0 级未解锁必满 6 级潜能，清单给出明确告警
    unacq_state = replace(
        endgame_state,
        H=endgame_H[:-1],  # 仅调整 pools 增加一个 0 级必满6
        pools=(
            (6,),
            (0, 0, 0),
            (0,),
            (0, 0, 0, 0, 0, 0, 0),
            (0, 0),
            (1, 2, 0, 0, 0, 0, 0, 0),
        ),
    )
    plan_unacq, text_unacq = adapter.advise_postrun(unacq_state, note_inv, LIGHT_DUST_DISCS)
    assert plan_unacq.graduated_after is False
    assert len(plan_unacq.unacquired_must6) == 1
    assert "未解锁(0级)，臻藏之酿无法修补" in text_unacq


def test_zero_torch_system_python_end_to_end(exported_npz: Path):
    """在无 torch 解释器子进程中端到端验证导入、推理与终局修补顾问。"""
    py_exe = SYSTEM_PYTHON if SYSTEM_PYTHON.is_file() else Path(sys.executable)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    env["CUDA_VISIBLE_DEVICES"] = ""
    script = textwrap.dedent(
        f"""
        import sys
        from dataclasses import replace
        sys.path.insert(0, r"{PROJECT_ROOT}")
        sys.path.insert(0, r"{MAA_CUSTOM_ROOT}")

        from climb_tower_neural.critic.environment import Action
        from climb_tower_neural.critic.vendor import stella_sim as sim
        from climb_tower_neural.potential_adapter import prepare_actions
        from maa_dropin import JointMaaAdapter, JointModelConfig, format_postrun_plan
        from stellalab.teams import build_light_dust_guide_spec

        cfg = JointModelConfig(checkpoint=r"{exported_npz}", model_profile="light_dust_special")
        adapter = JointMaaAdapter(cfg)
        assert "torch" not in sys.modules

        spec = build_light_dust_guide_spec()
        base = sim.initial_from_pools(spec.pools)
        shop_state = replace(base, phase="SHOP", floor=12, node=26, shopOrdinal=2, coins=450, restocks=1)
        visible_items = [
            {{"slot": 1, "internal_name": "potential_drink", "quantity": 1, "price": 100, "bought": False, "trekker_specified": False}},
            {{"slot": 3, "internal_name": "melody_of_lux", "quantity": 5, "price": 72, "bought": False, "trekker_specified": False}},
            {{"slot": 5, "internal_name": "melody_of_skill", "quantity": 15, "price": 320, "bought": False, "trekker_specified": False}},
        ]
        prepared = prepare_actions(
            shop_state,
            [Action("BUY", index=1, price=100, key="shop_slot_1"), Action("LEAVE")],
            {{"kind": "shop", "visible_items": visible_items, "stock_read_complete": True, "enhancement_cost": 0, "refresh_cost": 60, "refresh_remaining": 1}},
        )
        inv = {{"counts": {{"melody_of_lux": 10, "melody_of_skill": 10, "melody_of_luck": 15, "melody_of_stamina": 15, "melody_of_pummel": 12}}}}
        res = adapter.decide_from_maa(
            prepared.state,
            prepared.actions,
            note_inventory=inv,
            main_discs=[214066, 214067, 214038],
            visible_items=visible_items,
            tower="光土",
        )
        assert "torch" not in sys.modules
        assert len(res["q_values"]) == len(prepared.actions) + 2
        assert res["note_action_slots"] == {{len(prepared.actions): 3, len(prepared.actions) + 1: 5}}

        plan, text = adapter.advise_postrun(prepared.state, inv, [214066, 214067, 214038])
        assert "星塔终局修补建议" in text
        assert "torch" not in sys.modules
        print("SYSTEM_PYTHON_ZERO_TORCH_OK", res["action_index"], round(res["p_grad"], 4))
        """
    )
    proc = subprocess.run(
        [str(py_exe), "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"System Python test failed:\n{proc.stdout}\n{proc.stderr}"
    assert "SYSTEM_PYTHON_ZERO_TORCH_OK" in proc.stdout


EXPORTED_UNIVERSAL_NPZ = PROJECT_ROOT / "artifacts" / "exports" / "stella_universal_joint_v1.npz"
EXPORTED_LIGHT_DUST_NPZ = PROJECT_ROOT / "artifacts" / "exports" / "stella_light_dust_special_v1.npz"


@pytest.mark.skipif(
    not (EXPORTED_UNIVERSAL_NPZ.is_file() and EXPORTED_LIGHT_DUST_NPZ.is_file()),
    reason="正式导出权重 artifacts/exports/stella_{universal_joint,light_dust_special}_v1.npz 不存在",
)
def test_real_exported_npz_end_to_end_zero_torch():
    """实权集成测试：通过 from_config_file() 加载两套 34 MB 正式 .npz，实测延迟、4 档切换与中文修补清单。"""
    core_state, pure_actions, visible_items, note_inventory = _build_maa_shop_fixture()
    endgame_state = replace(core_state, phase="END", floor=20)
    timing_summary = {}

    for profile in ("universal", "light_dust_special"):
        t_load0 = perf_counter()
        adapter = JointMaaAdapter.from_config_file(profile=profile)
        load_ms = (perf_counter() - t_load0) * 1000.0
        assert adapter.config.checkpoint.is_file()
        assert adapter.config.model_profile == profile

        # 预热 + 10 步实测单步推理延迟
        warm = adapter.decide_from_maa(
            core_state,
            pure_actions,
            note_inventory=note_inventory,
            main_discs=LIGHT_DUST_DISCS,
            visible_items=visible_items,
            tower="光土",
        )
        assert all(np.isfinite(warm["q_values"]))
        assert 0.0 <= warm["p_grad"] <= 1.0
        assert 0.0 <= warm["p_must6"] <= 1.0
        assert 0.0 <= warm["p_conc1"] <= 1.0

        n_iters = 10
        t0 = perf_counter()
        for _ in range(n_iters):
            adapter.decide_from_maa(
                core_state,
                pure_actions,
                note_inventory=note_inventory,
                main_discs=LIGHT_DUST_DISCS,
                visible_items=visible_items,
                tower="光土",
            )
        avg_ms = (perf_counter() - t0) * 1000.0 / n_iters

        # 4 档修改道具预算动态切换全校验
        for pb in (0, 5):
            for nb in (0, 15):
                adapter.set_budgets(pot_budget=pb, note_budget=nb)
                res = adapter.decide_from_maa(
                    core_state,
                    pure_actions,
                    note_inventory=note_inventory,
                    main_discs=LIGHT_DUST_DISCS,
                    visible_items=visible_items,
                    tower="光土",
                )
                assert res["budget"] == {"pot_budget": pb, "note_budget": nb}
                assert len(res["q_values"]) == len(pure_actions) + 2
                assert all(np.isfinite(res["q_values"]))
                assert 0.0 <= res["p_grad"] <= 1.0
                assert 0.0 <= res["p_must6"] <= 1.0
                assert 0.0 <= res["p_conc1"] <= 1.0
                assert res["note_action_slots"] == {len(pure_actions): 3, len(pure_actions) + 1: 5}

        # 终局中文修补清单校验
        adapter.set_budgets(pot_budget=5, note_budget=15)
        plan, text = adapter.advise_postrun(endgame_state, note_inventory, LIGHT_DUST_DISCS)
        assert isinstance(plan, PostRunPlan)
        assert "星塔终局修补建议" in text
        assert "臻藏之酿" in text
        assert "万籁之音" in text

        timing_summary[profile] = (load_ms, avg_ms, warm["p_grad"], warm["p_must6"], warm["p_conc1"])
        print(
            f"[REAL_NPZ {profile}] load={load_ms:.1f}ms step={avg_ms:.2f}ms/step "
            f"p_grad={warm['p_grad']:.4f} p_must6={warm['p_must6']:.4f} p_conc1={warm['p_conc1']:.4f}"
        )

    assert len(timing_summary) == 2


def _goods_to_visible_items(goods) -> list[dict]:
    from stellalab.modifiers import MELODY_TO_NOTE_ID

    nid_to_melody = {v: k for k, v in MELODY_TO_NOTE_ID.items()}
    rows = []
    for g in goods:
        slot = int(g.sid) + 1
        purchased = bool(getattr(g, "purchased", False))
        if g.type == "note":
            rows.append(
                {
                    "slot": slot,
                    "internal_name": nid_to_melody[int(g.note_id)],
                    "quantity": int(g.quantity),
                    "price": int(g.price),
                    "bought": purchased,
                    "trekker_specified": False,
                }
            )
        else:
            rows.append(
                {
                    "slot": slot,
                    "internal_name": "potential_drink",
                    "quantity": int(getattr(g, "quantity", 1)),
                    "price": int(g.price),
                    "bought": purchased,
                    "trekker_specified": int(getattr(g, "role", 1)) == 2,
                }
            )
    return rows


def test_shop_reward_page_shelf_retention_and_offline_joint_root_parity(exported_npz: Path):
    """回归验证：SHOP -> BUY -> PAGE -> SELECT -> SHOP 与 ENHANCE -> ENHANCE_PAGE -> SELECT -> SHOP
    保留同次访问剩余货架，已购槽位准确扣减、RESTOCK/离店/跨层失效，且与离线 from_joint_root 签名严格一致。
    """
    from stellalab import ensure_trainer_on_path

    ensure_trainer_on_path()
    from integrated_r3.stella.environment import legal_actions as pure_legal_actions
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup
    from stellalab.fast_env import make_fast_joint_episode
    from stellalab.online_search import PublicStateSnapshot
    from stellalab.teams import build_light_dust_guide_spec

    world = JointWorld()
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)

    # 找到既有特饮又有音符且可 ENHANCE 的真实 SHOP
    ep = None
    for seed_off in range(40):
        cand_ep = make_fast_joint_episode(guide.pools, seed=2026971100 + seed_off, setup=setup)
        while not cand_ep.done:
            c = cand_ep.state.core
            has_buy = any(a.kind == "BUY" for a in cand_ep.actions)
            has_note = any(g.type == "note" and not g.purchased for g in cand_ep.state.goods)
            has_enh = any(a.kind == "ENHANCE" for a in cand_ep.actions)
            if c.phase == "SHOP" and c.coins >= 260 and has_buy and has_note and has_enh:
                ep = cand_ep
                break
            cand_ep.step(cand_ep.actions[0])
        if ep is not None:
            break
    assert ep is not None

    ep_enh = ep.clone()
    vis_shop = _goods_to_visible_items(ep.state.full_stock)
    adapter = JointMaaAdapter(JointModelConfig(checkpoint=exported_npz, model_profile="universal"))

    # 1. SHOP 首步传入 visible_items，缓存同次商店货架
    pure_shop_acts = pure_legal_actions(ep.state.core)
    res_shop = adapter.decide_from_maa(
        ep.state.core,
        pure_shop_acts,
        note_inventory=list(ep.state.notes),
        main_discs=main_d,
        visible_items=vis_shop,
        tower=guide.tower,
        lead_element=guide.lead_element,
        original_pools=guide.pools,
    )
    assert any(a.kind == "BUY_NOTE" for a in res_shop["joint_actions"])

    # 2. 执行 BUY (特饮) -> 进入 PAGE (source.returnPhase == "SHOP")，模拟实机奖励页未传 visible_items=None
    buy_act = next(a for a in ep.actions if a.kind == "BUY")
    ep.step(buy_act)
    assert ep.state.core.phase == "PAGE" and ep.state.core.source.returnPhase == "SHOP"

    # 离线 JointRoot 快照 vs from_maa_state 快照货架签名逐项一致
    vis_after_buy = _goods_to_visible_items(ep.state.full_stock)
    snap_offline = PublicStateSnapshot.from_joint_root(ep.state)
    snap_maa = PublicStateSnapshot.from_maa_state(
        ep.state.core,
        original_pools=guide.pools,
        note_context={"counts": list(ep.state.notes), "main_discs": list(main_d), "tower": guide.tower},
        visible_items=vis_after_buy,
        lead_element=guide.lead_element,
    )
    offline_sig = [(g.type, int(g.note_id), int(g.quantity), int(g.price), int(g.role)) for g in snap_offline.goods]
    maa_sig = [(g.type, int(g.note_id), int(g.quantity), int(g.price), int(g.role)) for g in snap_maa.goods]
    assert maa_sig == offline_sig
    assert snap_maa.core.stock == snap_offline.core.stock

    # Adapter 在 visible_items=None 时自动从同访缓存恢复并按 core.stock 精确扣减已购特饮槽位，Q 值与显式传参及离线 JointRoot 一致
    res_page_cached = adapter.decide_from_maa(
        ep.state.core,
        ep.actions,
        note_inventory=list(ep.state.notes),
        main_discs=main_d,
        visible_items=None,
        tower=guide.tower,
        lead_element=guide.lead_element,
        original_pools=guide.pools,
    )
    res_page_offline = adapter.decide_joint_state(ep.state, ep.actions, rules=world.config.rules)
    assert np.allclose(res_page_cached["q_values"], res_page_offline["q_values"], atol=1e-4)

    # SELECT 选卡返回 SHOP 后，剩余未购商品集合（BUY + BUY_NOTE）与离线 JointRoot 完全一致
    sel_act = next(a for a in ep.actions if a.kind == "SELECT")
    ep.step(sel_act)
    assert ep.state.core.phase == "SHOP"
    res_back_shop = adapter.decide_from_maa(
        ep.state.core,
        pure_legal_actions(ep.state.core),
        note_inventory=list(ep.state.notes),
        main_discs=main_d,
        visible_items=None,
        tower=guide.tower,
        lead_element=guide.lead_element,
        original_pools=guide.pools,
    )
    # 1) 同访缓存恢复出的全部剩余未购槽位（全部档位特饮 + 全部音符）与离线 JointRoot.goods 逐项完全一致；
    # 2) sim.legal_actions 对同角色特饮做最低价归约，BUY_NOTE 逐槽位保留，两者均严格一致！
    recovered_unbought = [
        (r["internal_name"], int(r["quantity"]), int(r["price"]), bool(r["trekker_specified"]))
        for r in (adapter._resolve_effective_visible_items(ep.state.core, None) or ())
        if not r.get("bought", False)
    ]
    offline_unbought = [
        (r["internal_name"], int(r["quantity"]), int(r["price"]), bool(r["trekker_specified"]))
        for r in _goods_to_visible_items(ep.state.full_stock)
        if not r.get("bought", False)
    ]
    assert recovered_unbought == offline_unbought

    maa_buy_set = {
        (a.kind, int(a.price), int(a.type))
        for a in res_back_shop["joint_actions"]
        if a.kind == "BUY"
    }
    cheapest_by_role: dict[int, int] = {}
    for a in ep.actions:
        if a.kind == "BUY":
            rt = int(a.type)
            cheapest_by_role[rt] = min(cheapest_by_role.get(rt, 999999), int(a.price))
    expected_reduced_buy_set = {("BUY", p, rt) for rt, p in cheapest_by_role.items()}
    maa_buy_notes = sorted(
        (a.kind, int(a.price), int(a.type))
        for a in res_back_shop["joint_actions"]
        if a.kind == "BUY_NOTE"
    )
    offline_buy_notes = sorted(
        (a.kind, int(a.price), int(a.type))
        for a in ep.actions
        if a.kind == "BUY_NOTE"
    )
    assert maa_buy_set == expected_reduced_buy_set
    assert maa_buy_notes == offline_buy_notes

    # 3. ENHANCE -> ENHANCE_PAGE -> SELECT -> SHOP 同样完整保留货架（零误扣）
    adapter.reset_episode_stats()
    adapter.decide_from_maa(
        ep_enh.state.core,
        pure_legal_actions(ep_enh.state.core),
        note_inventory=list(ep_enh.state.notes),
        main_discs=main_d,
        visible_items=vis_shop,
        tower=guide.tower,
        lead_element=guide.lead_element,
    )
    enh_act = next(a for a in ep_enh.actions if a.kind == "ENHANCE")
    ep_enh.step(enh_act)
    assert ep_enh.state.core.phase == "ENHANCE_PAGE" and ep_enh.state.core.source.returnPhase == "SHOP"
    res_enh_page = adapter.decide_from_maa(
        ep_enh.state.core,
        ep_enh.actions,
        note_inventory=list(ep_enh.state.notes),
        main_discs=main_d,
        visible_items=None,
        tower=guide.tower,
        lead_element=guide.lead_element,
    )
    res_enh_offline = adapter.decide_joint_state(ep_enh.state, ep_enh.actions, rules=world.config.rules)
    assert np.allclose(res_enh_page["q_values"], res_enh_offline["q_values"], atol=1e-4)

    # 4. RESTOCK 或跨层 (floor/node/restocks 变化) 必须立即使旧货架缓存失效
    restocked_core = replace(ep.state.core, restocks=max(0, int(ep.state.core.restocks) - 1) if ep.state.core.restocks > 0 else 99)
    res_invalidated = adapter.decide_from_maa(
        restocked_core,
        pure_legal_actions(restocked_core),
        note_inventory=list(ep.state.notes),
        main_discs=main_d,
        visible_items=None,
        tower=guide.tower,
    )
    assert all(a.kind != "BUY_NOTE" for a in res_invalidated["joint_actions"])


def test_incomplete_discs_observability_profile_pairing_and_utf8_bom(tmp_path: Path, monkeypatch):
    """回归验证：
    1) <3 张或未知主秘纹标 unknown、禁用毕业推断/买音符/终局假毕业并安全回退纯潜能；
    2) JointModelConfig.from_json 的 profile_override 主网+小网+搜索 preset 联动；
    3) 缺 DLL、缺小网、搜索异常的可观测性字段与 episode_stats 累计；
    4) maa_hook.py 以 utf-8-sig 读取带 UTF-8 BOM (\\ufeff) 的 agent_bindings.json / config.json。
    """
    import ast
    import json
    from stellalab.native_sim import is_native_sim_available
    from stellalab.stage_maa_dropin import make_synthetic_tiny_npz, make_synthetic_v4_dual_stage_npz

    synth_main = tmp_path / "models" / "stella_universal_joint_v4.npz"
    synth_ld = tmp_path / "models" / "stella_light_dust_rsi_v4.npz"
    synth_v2 = tmp_path / "models" / "stella_universal_joint_v2.npz"
    synth_tiny_u = tmp_path / "models" / "stella_rollout_tiny_univ_v4.npz"
    synth_tiny_ld = tmp_path / "models" / "stella_rollout_tiny_ld_v4.npz"
    synth_main.parent.mkdir(parents=True, exist_ok=True)
    make_synthetic_v4_dual_stage_npz(synth_main, seed=301)
    make_synthetic_v4_dual_stage_npz(synth_ld, seed=302)
    make_synthetic_v4_dual_stage_npz(synth_v2, seed=303)
    make_synthetic_tiny_npz(synth_tiny_u, seed=304)
    make_synthetic_tiny_npz(synth_tiny_ld, seed=305)

    # 1. profile_override 联动校验（复制真实 maa_dropin/joint_config.json 到 tmp_path/joint_engine/）
    cfg_dir = tmp_path / "joint_engine"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = cfg_dir / "joint_config.json"
    cfg_file.write_text((PROJECT_ROOT / "maa_dropin" / "joint_config.json").read_text(encoding="utf-8"), encoding="utf-8")

    c_univ = JointModelConfig.from_json(cfg_file, profile_override="universal")
    assert c_univ.checkpoint.name == "stella_universal_joint_v4.npz"
    assert c_univ.tiny_rollout_npz is not None and c_univ.tiny_rollout_npz.name == "stella_rollout_tiny_univ_v4.npz"
    assert c_univ.online_search_preset == "v4_tiny_500ms"
    assert c_univ.online_search_use_f20_exact is True

    c_ld_afk = JointModelConfig.from_json(cfg_file, profile_override="light_dust_afk")
    assert c_ld_afk.checkpoint.name == "stella_light_dust_rsi_v4.npz"
    assert c_ld_afk.tiny_rollout_npz is not None and c_ld_afk.tiny_rollout_npz.name == "stella_rollout_tiny_ld_v4.npz"
    assert c_ld_afk.online_search_preset == "v4_tiny_2ply_afk_2000ms"
    assert c_ld_afk.online_search_budget_ms == 2000.0

    c_v2 = JointModelConfig.from_json(cfg_file, profile_override="universal_v2")
    assert c_v2.checkpoint.name == "stella_universal_joint_v2.npz"
    assert c_v2.tiny_rollout_npz is None
    assert c_v2.online_search_preset == "f19_20_hybrid_500ms"
    assert c_v2.online_search_use_f20_exact is False

    # 2. 主秘纹缺失 (<3 张或未知 ID) 防伪毕业校验
    core_state, pure_actions, visible_items, note_inventory = _build_maa_shop_fixture()
    f19_shop = replace(core_state, floor=19, node=44, shopOrdinal=3)
    with JointMaaAdapter(c_univ) as adapter:
        for incomplete_discs in ((), [214066, 214067], [214066, 214067, 999999]):
            res_unk = adapter.decide_from_maa(
                f19_shop,
                pure_actions,
                note_inventory=note_inventory,
                main_discs=incomplete_discs,
                visible_items=visible_items,
            )
            assert res_unk["concerto_status"] == "unknown"
            assert res_unk["p_grad"] is None
            assert res_unk["p_must6"] is None
            assert res_unk["p_conc1"] is None
            assert res_unk["early_reset_recommend"] is False
            assert res_unk["actual_backend"] == "pure_potential_fallback"
            assert res_unk["fallback_reason"] == "incomplete_main_discs"
            assert all(a.kind != "BUY_NOTE" for a in res_unk["joint_actions"])

            plan, txt = adapter.advise_postrun(f19_shop, note_inventory, incomplete_discs)
            assert plan.concerto_status == "unknown"
            assert plan.graduated_before is False
            assert plan.graduated_after is False
            assert plan.melody.all_lv1_after is False
            assert plan.melody.notes_moved == 0
            assert "unknown" in txt and "主秘纹识别不全" in txt

        assert adapter.get_episode_stats()["incomplete_disc_fallbacks"] == 3

    # 3. 缺 DLL / 缺小网 / 搜索异常回退可观测性校验
    monkeypatch.setattr(JointMaaAdapter, "_probe_dll_loaded", staticmethod(lambda: False))
    with JointMaaAdapter(c_univ) as ad_nodll:
        assert ad_nodll.search_configured is True
        assert ad_nodll.search_ready is False
        assert ad_nodll.dll_loaded is False
        res_nodll = ad_nodll.decide_from_maa(
            f19_shop, pure_actions, note_inventory=note_inventory, main_discs=LIGHT_DUST_DISCS, visible_items=visible_items
        )
        assert res_nodll["dll_loaded"] is False
        assert res_nodll["search_configured"] is True
        assert res_nodll["search_ready"] is False
        assert res_nodll["actual_backend"] == "direct_joint"
        assert res_nodll["fallback_reason"] == "native_dll_unavailable"
        assert ad_nodll.get_episode_stats()["fallback_counts"]["native_dll_unavailable"] == 1
    monkeypatch.undo()

    if is_native_sim_available():
        c_missing_tiny = replace(
            c_univ,
            tiny_rollout_npz=tmp_path / "models" / "missing_tiny_v4.npz",
            online_search_use_f20_exact=False,
        )
        with JointMaaAdapter(c_missing_tiny) as ad_notiny:
            assert ad_notiny.tiny_loaded is False
            assert ad_notiny.dll_loaded is True
            assert ad_notiny.search_ready is True
            assert ad_notiny._search_config is not None
            ad_notiny._search_config = replace(
                ad_notiny._search_config,
                trigger=replace(ad_notiny._search_config.trigger, max_q_gap=None, max_q_gap_by_phase=None),
            )
            res_notiny = ad_notiny.decide_from_maa(
                f19_shop, pure_actions, note_inventory=note_inventory, main_discs=LIGHT_DUST_DISCS, visible_items=visible_items
            )
            assert res_notiny["tiny_loaded"] is False
            assert res_notiny["actual_backend"] == "native_fused"
            assert res_notiny["fallback_reason"] == "tiny_missing:missing_tiny_v4.npz"

            # 注入搜索异常 -> 验证安全退回 direct_joint_fallback 并记录 search_error
            def _boom(*_a, **_kw):
                raise RuntimeError("injected_search_boom")

            assert ad_notiny._searcher is not None
            ad_notiny._searcher.decide = _boom  # type: ignore[method-assign]
            res_err = ad_notiny.decide_from_maa(
                f19_shop, pure_actions, note_inventory=note_inventory, main_discs=LIGHT_DUST_DISCS, visible_items=visible_items
            )
            assert res_err["actual_backend"] == "direct_joint_fallback"
            assert "search_error:RuntimeError:injected_search_boom" in res_err["fallback_reason"]
            st = ad_notiny.get_episode_stats()
            assert st["backend_counts"]["direct_joint_fallback"] == 1

    # 4. 验证 maa_hook.py 全量 JSON 读取均使用 utf-8-sig 并能解析带 UTF-8 BOM (\ufeff) 的 agent_bindings.json
    hook_path = PROJECT_ROOT / "maa_dropin" / "host_overlay" / "maa_hook.py"
    hook_src = hook_path.read_text(encoding="utf-8")
    tree = ast.parse(hook_src, filename=str(hook_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "read_text":
            enc_kws = [kw.value for kw in node.keywords if kw.arg == "encoding"]
            assert len(enc_kws) == 1 and isinstance(enc_kws[0], ast.Constant) and enc_kws[0].value == "utf-8-sig"

    bom_bindings = tmp_path / "agent_bindings.json"
    bom_payload = {"preset_source": "bom_test", "presets": [{"name": "光尘沙BOM测试", "tower": "光土"}]}
    bom_bindings.write_bytes(b"\xef\xbb\xbf" + json.dumps(bom_payload, ensure_ascii=False).encode("utf-8"))
    parsed_bom = json.loads(bom_bindings.read_text(encoding="utf-8-sig"))
    assert parsed_bom["preset_source"] == "bom_test"
