"""单元测试：分层毕业奖励、4 档道具开关单调性、官方预设码解码及联合环境对接。"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import ensure_trainer_on_path
from stellalab.modifiers import NOTE_INDEX
from stellalab.objectives import (
    BUDGET_MODES,
    ModifierBudget,
    evaluate_terminal_state,
)
from stellalab.teams import (
    LIGHT_DUST_GUIDE_PRESET_CODE,
    build_light_dust_843_spec,
    build_light_dust_guide_spec,
    decode_preset_code,
)


def test_decode_light_dust_preset_code():
    dec = decode_preset_code(LIGHT_DUST_GUIDE_PRESET_CODE)
    assert dec.character_ids == (162, 115, 107)
    # 尘沙核心 1,2; 火垂核心 1,2; 缇莉亚核心 2,3
    assert dec.core_masks == ((1, 1, 0, 0), (1, 1, 0, 0), (0, 1, 1, 0))
    # 尘沙含 7 个 6 级 + 1 个 2 级
    assert dec.normal_targets[0].count(6) == 7
    assert dec.normal_targets[0].count(2) == 1
    # 火垂含 2 个 6 级 + 1 个 4 级
    assert dec.normal_targets[1].count(6) == 2
    assert dec.normal_targets[1].count(4) == 1
    # 缇莉亚含 1 个 6 级
    assert dec.normal_targets[2].count(6) == 1


def test_budget_modes_monotonic_reward():
    """同一终局局面下，开启更多修改道具预算（0/0 <= 5/0, 0/15 <= 5/15）奖励必须单调不降。"""
    ensure_trainer_on_path()
    from stella.note_rules import load_rules

    rules = load_rules()
    # 构造一局差一点毕业的终局：2 个 must6 分别 4 级和 5 级，援护有 1 个 5 级废牌当血包
    H = (
        (1, 1, 6, 4, 1),
        (1, 2, 6, 5, 1),
        (2, 2, 0, 5, 1),
        (3, 2, 0, 2, 1),
    )
    pools = ((), (), (), (), (), ())
    notes = [0] * 13
    notes[NOTE_INDEX[90022]] = 15
    notes[NOTE_INDEX[90016]] = 15
    notes[NOTE_INDEX[90012]] = 15
    notes[NOTE_INDEX[90014]] = 10   # 差 5 枚全 1 级协奏
    notes[NOTE_INDEX[90011]] = 12   # 垃圾 12 枚

    evals = {
        mode: evaluate_terminal_state(
            H, pools, notes, (214066, 214067, 214038), rules, ModifierBudget(*mode)
        )
        for mode in BUDGET_MODES
    }
    assert evals[(0, 0)].mod_graduated is False
    assert evals[(5, 0)].mod_all_must6 is True and evals[(5, 0)].mod_all_concerto_lv1 is False
    assert evals[(0, 15)].mod_all_must6 is False and evals[(0, 15)].mod_all_concerto_lv1 is True
    assert evals[(5, 15)].mod_graduated is True

    assert evals[(0, 0)].tiered_reward < evals[(5, 0)].tiered_reward
    assert evals[(0, 0)].tiered_reward < evals[(0, 15)].tiered_reward
    assert evals[(5, 0)].tiered_reward < evals[(5, 15)].tiered_reward
    assert evals[(0, 15)].tiered_reward < evals[(5, 15)].tiered_reward


def test_end_to_end_joint_world_episode():
    """验证 JointWorld 跑完一局完整星塔后，可无缝送入 evaluate_terminal_state。"""
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup
    from stella.presets import Preset

    world = JointWorld()
    spec = build_light_dust_843_spec()
    preset = Preset(spec.name, spec.pools, spec.team_id)
    main_discs, aux_discs = spec.loadout_variants[0]
    setup = NoteSetup(
        tower=spec.tower,
        main_disc_ids=main_discs,
        auxiliary_discs=aux_discs,
        lead_element=spec.lead_element,
    )
    ep = world.new_episode(preset, seed=20261207, setup=setup, concerto_weight=2.0)
    steps = 0
    while not ep.done:
        actions = ep.actions
        ep.step(actions[0])
        steps += 1
        assert steps < 400

    res00 = evaluate_terminal_state(
        ep.state.core.H,
        ep.state.core.pools,
        ep.state.notes,
        ep.state.setup.main_disc_ids,
        world.config.rules,
        ModifierBudget(0, 0),
        spec.objective,
    )
    res515 = evaluate_terminal_state(
        ep.state.core.H,
        ep.state.core.pools,
        ep.state.notes,
        ep.state.setup.main_disc_ids,
        world.config.rules,
        ModifierBudget(5, 15),
        spec.objective,
    )
    assert res515.tiered_reward >= res00.tiered_reward
    assert res00.raw_must6_total == 15

    # 同时验证光尘沙一图流分层版（69 级低目标+援护血包，突破 4,960 目录限制）也能被柔性联合环境完美模拟
    from stellalab.env import make_joint_episode

    # 验证柔性环境在标准 8+4+3 预设上与原版 JointEpisode 逐比特完全一致
    ep_flex_843 = make_joint_episode(spec.pools, seed=20261207, setup=setup, name=spec.name, group=spec.team_id)
    while not ep_flex_843.done:
        ep_flex_843.step(ep_flex_843.actions[0])
    assert ep_flex_843.state.core.H == ep.state.core.H
    assert ep_flex_843.state.notes == ep.state.notes
    assert ep_flex_843.state.core.coins == ep.state.core.coins

    guide_spec = build_light_dust_guide_spec()
    ep2 = make_joint_episode(
        guide_spec.pools, seed=20261207, setup=setup, name=guide_spec.name, group=guide_spec.team_id
    )
    while not ep2.done:
        ep2.step(ep2.actions[0])
    res_g = evaluate_terminal_state(
        ep2.state.core.H,
        ep2.state.core.pools,
        ep2.state.notes,
        ep2.state.setup.main_disc_ids,
        world.config.rules,
        ModifierBudget(5, 15),
        guide_spec.objective,
    )
    assert res_g.raw_must6_total == 10


def test_flex_encoder_bit_exact_and_joint_features():
    """验证柔性特征编码器与上游 encode_actions 逐字节等价，且联合特征提取无 NaN。"""
    import numpy as np
    from stellalab.env import encode_pure_actions_flex, make_joint_episode
    from stellalab.features_joint import COND_ACTION_DIM, COND_STATE_DIM, encode_joint_menu

    ensure_trainer_on_path()
    from integrated_r3.stella.environment import legal_actions as pure_legal_actions
    from integrated_r3.stella.features import encode_actions as upstream_encode_actions
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    world = JointWorld()
    spec = build_light_dust_843_spec()
    main_discs, aux_discs = spec.loadout_variants[0]
    setup = NoteSetup(tower=spec.tower, main_disc_ids=main_discs, auxiliary_discs=aux_discs, lead_element=spec.lead_element)
    ep = make_joint_episode(spec.pools, seed=20261208, setup=setup)
    checked = 0
    while not ep.done and checked < 15:
        pure_acts = pure_legal_actions(ep.state.core)
        if pure_acts:
            a_up = upstream_encode_actions(ep.state.core, pure_acts)
            a_fl = encode_pure_actions_flex(ep.state.core, pure_acts, force_flex=True)
            assert np.array_equal(a_up, a_fl), f"Mismatch at floor={ep.state.core.floor} phase={ep.state.core.phase}"
            checked += 1
        feat = encode_joint_menu(ep.state, ep.actions, world.config.rules, ModifierBudget(5, 15))
        assert feat["cond_state"].shape == (COND_STATE_DIM,)
        assert feat["cond_actions"].shape == (len(ep.actions), COND_ACTION_DIM)
        assert np.isfinite(feat["cond_state"]).all()
        assert np.isfinite(feat["cond_actions"]).all()
        ep.step(ep.actions[0])
    assert checked >= 10

    # 同样验证 68 级低目标光尘沙一图流预设编码零报错、全有限
    guide = build_light_dust_guide_spec()
    ep2 = make_joint_episode(guide.pools, seed=20261208, setup=setup)
    for _ in range(10):
        if ep2.done:
            break
        feat2 = encode_joint_menu(ep2.state, ep2.actions, world.config.rules, ModifierBudget(5, 15))
        assert np.isfinite(feat2["pure_rows"]).all()
        assert np.isfinite(feat2["cond_state"]).all()
        assert np.isfinite(feat2["cond_actions"]).all()
        ep2.step(ep2.actions[0])


def test_meta32_cross_element_leads_and_light_dust_cap_unified():
    """验证光尘沙一图流唯一数据源 cap=68，且 32 队跨属主控（160 薇洛水、156 小禾土）lead_element 精确。"""
    from stellalab.presets_full import (
        CHARACTER_ELEMENT_NOTE,
        load_meta_32_presets,
        preset_code_to_six_pools,
    )

    guide = build_light_dust_guide_spec()
    cids, decoded_pools = preset_code_to_six_pools(LIGHT_DUST_GUIDE_PRESET_CODE)
    assert guide.character_ids == cids == (162, 115, 107)
    assert guide.pools == decoded_pools
    assert sum(sum(r) for r in guide.pools) == 68

    meta32 = load_meta_32_presets()
    by_id = {m.team_id: m for m in meta32}
    assert by_id["light_dust_guide"].pools == guide.pools
    assert sum(sum(r) for r in by_id["light_dust_guide"].pools) == 68

    # 跨属主控精准校验：160 薇洛（盛夏）= 水(90018)，156 小禾 = 土(90021)
    willow = by_id["wind_willow_xiahua_elino"]
    assert willow.character_ids[0] == 160
    assert willow.tower == "water_wind"
    assert willow.lead_element == 90018

    for tid in ("wind_xiaohe_elino_xiahua", "wind_xiaohe_elino_xingzi"):
        xiaohe = by_id[tid]
        assert xiaohe.character_ids[0] == 156
        assert xiaohe.tower == "water_wind"
        assert xiaohe.lead_element == 90021

    # 全部 32 队主控均与真实角色属性表严格一致
    for m in meta32:
        assert m.lead_element == CHARACTER_ELEMENT_NOTE[m.character_ids[0]], (
            f"{m.team_id}: lead cid={m.character_ids[0]} got {m.lead_element}"
        )


def test_shop_buy_drink_type_encoding():
    """验证商店 BUY 饮料特征：row[65]=(type==2 主控定向特饮), row[66]=(type==1 通用特饮)。"""
    from dataclasses import replace
    from stellalab.env import make_joint_episode
    from stellalab.features_joint import encode_joint_menu

    ensure_trainer_on_path()
    from integrated_r3.stella.environment import Action
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    world = JointWorld()
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
    ep = make_joint_episode(guide.pools, seed=20261211, setup=setup)
    shop_core = replace(ep.state.core, phase="SHOP", floor=5, coins=500, offer=())
    shop_state = replace(ep.state, core=shop_core)
    acts = (
        Action("BUY", index=1, price=100, type=1),  # 通用特饮
        Action("BUY", index=2, price=160, type=2),  # 主控定向特饮
        Action("LEAVE"),
    )
    feat = encode_joint_menu(shop_state, acts, world.config.rules, ModifierBudget(5, 15))
    ca = feat["cond_actions"]
    # 动作 0: 通用特饮 (type == 1) -> row[65]=0, row[66]=1
    assert ca[0, 65] == 0.0 and ca[0, 66] == 1.0
    # 动作 1: 主控定向特饮 (type == 2) -> row[65]=1, row[66]=0
    assert ca[1, 65] == 1.0 and ca[1, 66] == 0.0


def test_modifier_budget_post_init_bounds_and_bool_rejection():
    """验证 ModifierBudget.__post_init__ 严格拦截越界预算与 bool/float 非法类型。"""
    import pytest

    assert ModifierBudget(0, 0) == ModifierBudget(pot_budget=0, note_budget=0)
    assert ModifierBudget(5, 15) == ModifierBudget(pot_budget=5, note_budget=15)

    for bad_pb, bad_nb in ((True, 0), (0, False), (1.5, 0), (0, "15")):
        with pytest.raises(TypeError):
            ModifierBudget(bad_pb, bad_nb)  # type: ignore[arg-type]

    for out_pb, out_nb in ((-1, 0), (6, 0), (0, -1), (0, 16)):
        with pytest.raises(ValueError):
            ModifierBudget(out_pb, out_nb)


def test_evaluate_terminal_state_incomplete_discs_never_graduates():
    """回归验证：主秘纹缺失 (<3 张) 或含未知 ID 时，即便必满 6 全满且音符极多也严禁判定协奏满 1 级或整局毕业。"""
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld

    world = JointWorld()
    guide = build_light_dust_guide_spec()
    perfect_H = []
    empty_pools = []
    for pi, p in enumerate(guide.pools):
        role = pi // 2 + 1
        qual = pi % 2 + 1
        must6_cnt = sum(1 for t in p if t == 6)
        if must6_cnt > 0:
            perfect_H.append((role, qual, 6, 6, must6_cnt))
        rem = tuple(t for t in p if t != 6)
        empty_pools.append(rem)
    abundant_notes = (50,) * 13

    valid_discs = guide.loadout_variants[0][0]
    ev_ok = evaluate_terminal_state(
        tuple(perfect_H),
        tuple(empty_pools),
        abundant_notes,
        valid_discs,
        world.config.rules,
        ModifierBudget(5, 15),
        guide.objective,
    )
    assert ev_ok.mod_all_must6 is True
    assert ev_ok.mod_all_concerto_lv1 is True
    assert ev_ok.mod_graduated is True

    for incomplete in ((), (214066,), (214066, 214067), (214066, 214067, 999999)):
        ev_bad = evaluate_terminal_state(
            tuple(perfect_H),
            tuple(empty_pools),
            abundant_notes,
            incomplete,
            world.config.rules,
            ModifierBudget(5, 15),
            guide.objective,
        )
        assert ev_bad.mod_all_must6 is True
        assert ev_bad.raw_all_concerto_lv1 is False
        assert ev_bad.mod_all_concerto_lv1 is False
        assert ev_bad.raw_graduated is False
        assert ev_bad.mod_graduated is False
        min_missing_bonus = guide.objective.bonus_all_concerto_lv1 + guide.objective.bonus_graduated
        assert ev_ok.tiered_reward - ev_bad.tiered_reward >= min_missing_bonus

