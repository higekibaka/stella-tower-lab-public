"""严格单元测试：臻藏之酿(5点跨角色潜能)与万籁之音(15枚音符)精确求解器。"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import ensure_trainer_on_path
from stellalab.modifiers import (
    NOTE_INDEX,
    PotentialItem,
    extract_concerto_tables,
    optimize_notes_with_melody,
    optimize_potentials_with_brew,
)


def test_brew_cross_role_bloodbag_completes_must6():
    """援护角色的非目标废牌(>=2级)应跨角色拆出自由潜能，将主控差5级的必满核心奶满6级。"""
    items = [
        # 主控 2 项必满 6 级，分别差 3 级和 2 级（总缺口 5）
        PotentialItem(0, role=1, quality=1, target=6, actual=3, must_max6=True),
        PotentialItem(1, role=1, quality=2, target=6, actual=4, must_max6=True),
        # 援护 1 的废牌：5 级（最多拆 4 级留 1 级）
        PotentialItem(2, role=2, quality=2, target=0, actual=5, must_max6=False),
        # 援护 2 的废牌：3 级（最多拆 2 级留 1 级）
        PotentialItem(3, role=3, quality=2, target=0, actual=3, must_max6=False),
    ]
    res = optimize_potentials_with_brew(items, budget=5)
    assert res.all_must6_maxed_before is False
    assert res.all_must6_maxed_after is True
    assert res.modified_levels[0] == 6
    assert res.modified_levels[1] == 6
    assert res.points_moved == 5
    # 废牌最低保留 1 级
    assert res.modified_levels[2] >= 1
    assert res.modified_levels[3] >= 1
    assert sum(res.modified_levels) == sum(res.original_levels)


def test_brew_cannot_modify_unacquired_zero_level():
    """未获取（actual=0）的必满 6 级潜能绝对不可被臻藏之酿调高。"""
    items = [
        PotentialItem(0, role=1, quality=1, target=6, actual=0, must_max6=True),
        PotentialItem(1, role=1, quality=2, target=6, actual=4, must_max6=True),
        PotentialItem(2, role=2, quality=2, target=0, actual=6, must_max6=False),
    ]
    res = optimize_potentials_with_brew(items, budget=5)
    assert res.modified_levels[0] == 0
    assert res.modified_levels[1] == 6
    assert res.points_moved == 2
    assert res.all_must6_maxed_after is False
    assert res.must6_unlocked == 1
    assert res.must6_total == 2


def test_brew_minimum_level_one_floor():
    """所有废牌均为 1 级时，无血包可拆，移动点数必须为 0。"""
    items = [
        PotentialItem(0, role=1, quality=1, target=6, actual=4, must_max6=True),
        PotentialItem(1, role=2, quality=2, target=0, actual=1, must_max6=False),
        PotentialItem(2, role=3, quality=2, target=0, actual=1, must_max6=False),
    ]
    res = optimize_potentials_with_brew(items, budget=5)
    assert res.points_moved == 0
    assert res.modified_levels == (4, 1, 1)


def test_brew_budget_zero_noop():
    items = [
        PotentialItem(0, role=1, quality=1, target=6, actual=3, must_max6=True),
        PotentialItem(1, role=2, quality=2, target=0, actual=6, must_max6=False),
    ]
    res = optimize_potentials_with_brew(items, budget=0)
    assert res.points_moved == 0
    assert res.modified_levels == (3, 6)


def test_melody_shared_notes_unlock_multiple_concertos_from_zero():
    """万籁之音支持从未获取(0枚)起调，且共享音符（光/技伤）应被联合求解同时点亮多条 1 级协奏。"""
    ensure_trainer_on_path()
    from stella.note_rules import load_rules

    rules = load_rules()
    # 光尘沙 4 音符套: 214066 / 214067 / 214038，需求仅涉及 光(90022), 技伤(90016), 暴击(90012), 生命(90014)
    groups = extract_concerto_tables(rules, (214066, 214067, 214038))
    assert len(groups) == 6

    notes = [0] * 13
    notes[NOTE_INDEX[90022]] = 12  # 光 12 (差3到15)
    notes[NOTE_INDEX[90016]] = 12  # 技伤 12 (差3到15)
    notes[NOTE_INDEX[90012]] = 15  # 暴击 15 (够)
    notes[NOTE_INDEX[90014]] = 6   # 生命 6 (差9到15，原本甚至不够10!)
    # 垃圾音符供给 20 枚：强攻 20
    notes[NOTE_INDEX[90011]] = 20

    # 补 光+3, 技伤+3, 生命+9 = 正好 15 枚 -> 全部 6 条协奏一次性从不全开变为全 1 级！
    res = optimize_notes_with_melody(notes, groups, budget=15)
    assert res.all_lv1_before is False
    assert res.all_lv1_after is True
    assert res.lv1_count_after == 6
    assert res.notes_moved == 15
    assert res.modified_notes[NOTE_INDEX[90022]] == 15
    assert res.modified_notes[NOTE_INDEX[90016]] == 15
    assert res.modified_notes[NOTE_INDEX[90014]] == 15
    assert res.modified_notes[NOTE_INDEX[90011]] == 5


def test_melody_from_zero_note_allowed():
    """原本 0 枚的音符可以通过万籁之音补至 10 枚以激活 1 级协奏。"""
    ensure_trainer_on_path()
    from stella.note_rules import load_rules

    rules = load_rules()
    groups = extract_concerto_tables(rules, (214066, 214067, 214038))
    notes = [0] * 13
    notes[NOTE_INDEX[90022]] = 15
    notes[NOTE_INDEX[90016]] = 15
    notes[NOTE_INDEX[90012]] = 15
    notes[NOTE_INDEX[90014]] = 0   # 生命为 0 枚！
    notes[NOTE_INDEX[90011]] = 15  # 垃圾音符 15 枚
    res = optimize_notes_with_melody(notes, groups, budget=15)
    assert res.lv1_count_before == 4
    assert res.lv1_count_after == 6
    assert res.all_lv1_after is True
    assert res.modified_notes[NOTE_INDEX[90014]] == 15


def test_melody_over_99_overflow_handled_safely():
    """战斗掉落导致某类库存 >99 时，未动维度保持原值，变动维度严守 [0, 99]。"""
    ensure_trainer_on_path()
    from stella.note_rules import load_rules

    rules = load_rules()
    groups = extract_concerto_tables(rules, (214066, 214067, 214038))
    notes = [0] * 13
    notes[NOTE_INDEX[90022]] = 105  # >99 溢出！
    notes[NOTE_INDEX[90016]] = 15
    notes[NOTE_INDEX[90012]] = 15
    notes[NOTE_INDEX[90014]] = 10   # 差 5 枚满全 1 级
    notes[NOTE_INDEX[90011]] = 8    # 垃圾 8 枚
    res = optimize_notes_with_melody(notes, groups, budget=15)
    assert res.all_lv1_after is True
    # 未触碰 105 或若触碰则降至 <=99
    if res.deltas[NOTE_INDEX[90022]] == 0:
        assert res.modified_notes[NOTE_INDEX[90022]] == 105
    else:
        assert 0 <= res.modified_notes[NOTE_INDEX[90022]] <= 99


def test_melody_over_99_light_dust_exact_optimal_moved_8():
    """回归测试(a)：光=104 溢出且普通盈余不足时，应直接从光拆 8 枚补给体力 -> 全开 6 条 1 级协奏且 moved=8。"""
    ensure_trainer_on_path()
    from stella.note_rules import load_rules

    rules = load_rules()
    groups = extract_concerto_tables(rules, (214066, 214067, 214038))
    notes = [0] * 13
    notes[NOTE_INDEX[90022]] = 104  # 光 >99 (min_take=5)
    notes[NOTE_INDEX[90016]] = 15   # 技伤
    notes[NOTE_INDEX[90012]] = 15   # 暴击
    notes[NOTE_INDEX[90014]] = 7    # 体力 (差 8 到 15)
    notes[NOTE_INDEX[90011]] = 4    # 强攻 (普通盈余仅 4 < 8)

    res = optimize_notes_with_melody(notes, groups, budget=15)
    assert res.all_lv1_after is True
    assert res.lv1_count_after == 6
    assert res.notes_moved == 8
    assert 0 <= res.modified_notes[NOTE_INDEX[90022]] <= 99
    assert res.modified_notes[NOTE_INDEX[90014]] >= 15


def test_melody_over_99_excess_outflow_redistributed_to_under_99():
    """回归测试(b)：当 total_need < min_take <= budget 时，多余拆出量应合法补给 <99 维度并达到最优解。"""
    ensure_trainer_on_path()
    from stella.note_rules import load_rules

    rules = load_rules()
    groups = extract_concerto_tables(rules, (214066, 214067, 214038))
    notes = [0] * 13
    notes[NOTE_INDEX[90022]] = 107  # 光 >99 (min_take = 8)
    notes[NOTE_INDEX[90016]] = 15   # 技伤
    notes[NOTE_INDEX[90012]] = 15   # 暴击
    notes[NOTE_INDEX[90014]] = 12   # 体力 (total_need = 3 < min_take = 8 <= budget = 10)
    # 其余全为 0（普通盈余为 0，必须从光拆至少 8 枚，其中 3 枚补体力，多余 5 枚补给 <99 维度）

    res = optimize_notes_with_melody(notes, groups, budget=10)
    assert res.all_lv1_after is True
    assert res.lv1_count_after == 6
    assert res.notes_moved == 8
    assert res.modified_notes[NOTE_INDEX[90022]] == 99
    assert res.modified_notes[NOTE_INDEX[90014]] >= 15
    assert sum(res.modified_notes) == sum(res.original_notes)
    for orig_v, mod_v, d in zip(res.original_notes, res.modified_notes, res.deltas):
        if d != 0:
            assert 0 <= mod_v <= 99
        else:
            assert mod_v == orig_v


def test_astra_a4_melody_lexicographic_order_and_cpp_parity():
    """回归验证 Astra A4 反例：万籁之音严格遵守 (lv1_count, weighted_extra, -moved) 字典序，且 Python/C++ 双后端一致。"""
    from stellalab import fast_bridge
    from stellalab.modifiers import optimize_notes_with_melody

    # 5 个协奏组共享音符 A (idx=0): Lv1=10, Lv2=20, Lv3=30；第 6 个协奏组需要音符 B (idx=1): Lv1=15。
    # 初始库存: A=15, B=0, C(idx=2)=15，budget=15。
    # 方案 1（错误线性加权偏好）：把 C 的 15 枚挪给 A -> A=30, B=0 => 5 组达 Lv3 (lv1=5, extra=10)
    # 方案 2（正确字典序优先 1 级条数）：把 C 的 15 枚挪给 B -> A=15, B=15 => 6 组全达 Lv1 (lv1=6, extra=0)
    grp_a = (((0, 10),), ((0, 20),), ((0, 30),))
    grp_b = (((1, 15),), ((1, 25),), ((1, 35),))
    groups = (grp_a, grp_a, grp_a, grp_a, grp_a, grp_b)
    notes = (15, 0, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    res = optimize_notes_with_melody(
        notes,
        groups,
        budget=15,
        group_extra_weights=(5.0, 5.0, 5.0, 5.0, 5.0, 1.0),
        w_lv1=10.0,
        w_extra_lv=50.0,
    )
    assert res.lv1_count_after == 6
    assert res.all_lv1_after is True
    assert res.modified_notes[0] == 15
    assert res.modified_notes[1] == 15
    assert res.notes_moved == 15

    if fast_bridge.is_native_available():
        res_fast = fast_bridge.optimize_notes_with_melody_fast(
            notes,
            groups,
            budget=15,
            group_extra_weights=(5.0, 5.0, 5.0, 5.0, 5.0, 1.0),
        )
        assert res_fast.lv1_count_after == 6
        assert res_fast.all_lv1_after is True
        assert res_fast.notes_moved == 15
        assert res_fast.modified_notes == res.modified_notes


def test_astra_a5_brew_unadjusted_and_locked_must6_zero_deficit_cpp_parity():
    """回归验证 Astra A5 反例：臻藏之酿始终保留原始不调基准与 total_deficit==0 锁死 must6 候选，且 Python/C++ 一致。"""
    from stellalab import fast_bridge
    from stellalab.modifiers import PotentialItem, optimize_potentials_with_brew

    # 反例 1：must6 已满 6/6，副目标 1/5 但单级权重 3.0 > w_must6=2.0，all_must6_bonus=16.0。
    # 纯贪心会把 must6 拆到 2 级换副目标到 5 级（总分 4 + 15 = 19 < 原始不调 12 + 16 + 3 = 31）。
    items_keep_orig = (
        PotentialItem(slot_id=0, role=1, quality=1, target=6, actual=6, priority_weight=2.0, must_max6=True),
        PotentialItem(slot_id=1, role=2, quality=2, target=5, actual=1, priority_weight=3.0, must_max6=False),
    )
    r1 = optimize_potentials_with_brew(
        items_keep_orig,
        budget=5,
        w_must6=2.0,
        w_secondary=1.5,
        w_extra=0.05,
        all_must6_bonus=16.0,
    )
    assert r1.modified_levels == (6, 1)
    assert r1.points_moved == 0
    assert r1.all_must6_maxed_after is True

    # 反例 2 (total_deficit == 0)：额外有一张非目标废卡 actual=3 (w_extra=0.05)。
    # 纯贪心仍会继续拆 must6 丢掉 +16 满级奖励；仅原始不调得 31.15；
    # 锁死已满 must6 的候选 (total_deficit==0) 只拆废卡 2 级补给副目标 -> (6, 3, 1)，得 12+16+9+0.05 = 37.05！
    items_zero_deficit = (
        PotentialItem(slot_id=0, role=1, quality=1, target=6, actual=6, priority_weight=2.0, must_max6=True),
        PotentialItem(slot_id=1, role=2, quality=2, target=5, actual=1, priority_weight=3.0, must_max6=False),
        PotentialItem(slot_id=2, role=3, quality=2, target=0, actual=3, priority_weight=0.0, must_max6=False),
    )
    r2 = optimize_potentials_with_brew(
        items_zero_deficit,
        budget=5,
        w_must6=2.0,
        w_secondary=1.5,
        w_extra=0.05,
        all_must6_bonus=16.0,
    )
    assert r2.modified_levels == (6, 3, 1)
    assert r2.points_moved == 2
    assert r2.all_must6_maxed_after is True

    if fast_bridge.is_native_available():
        f1 = fast_bridge.optimize_potentials_with_brew_fast(
            items_keep_orig, budget=5, w_must6=2.0, w_secondary=1.5, w_extra=0.05, all_must6_bonus=16.0
        )
        f2 = fast_bridge.optimize_potentials_with_brew_fast(
            items_zero_deficit, budget=5, w_must6=2.0, w_secondary=1.5, w_extra=0.05, all_must6_bonus=16.0
        )
        assert f1.modified_levels == r1.modified_levels == (6, 1)
        assert f2.modified_levels == r2.modified_levels == (6, 3, 1)


def test_parse_maa_note_counts_unified_formats_and_strict_validation():
    """验证统一音符解析器兼容 counts/inventory 的 list 与 dict，且对非法类型/长度/未知键/负数/bool 显式报错。"""
    import numpy as np
    import pytest
    from stellalab.modifiers import parse_maa_note_counts

    assert parse_maa_note_counts(None) == (0,) * 13
    seq13 = list(range(13))
    assert parse_maa_note_counts(seq13) == tuple(seq13)
    assert parse_maa_note_counts(np.arange(13, dtype=np.int32)) == tuple(seq13)
    assert parse_maa_note_counts({"counts": seq13, "main_discs": [214066, 214067, 214038]}) == tuple(seq13)
    assert parse_maa_note_counts({"inventory": tuple(seq13)}) == tuple(seq13)
    assert parse_maa_note_counts({"counts": {"melody_of_pummel": 4, "90022": 9, 90023: 2}}) == (
        4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 2
    )
    assert parse_maa_note_counts({"melody_of_lux": 6, "main_discs": [214066], "tower": "光土"}) == (
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 0
    )

    for bad_val in (
        [1, 2, 3],
        {"counts": [1, 2]},
        {"counts": {"melody_of_unknown": 3}},
        {"counts": {99999: 1}},
        {"counts": {"melody_of_lux": -1}},
    ):
        with pytest.raises(ValueError):
            parse_maa_note_counts(bad_val)

    for bad_type in (
        "1234567890123",
        {"counts": [True] + [0] * 12},
        {"counts": {"melody_of_lux": False}},
        {"counts": {"melody_of_lux": 1.5}},
        {"counts": {True: 1}},
    ):
        with pytest.raises(TypeError):
            parse_maa_note_counts(bad_type)


def test_incomplete_or_unknown_main_discs_never_fake_graduate():
    """回归验证：主秘纹不足 3 张或含未知 ID 时 extract_concerto_tables 返回空，绝不因 0==0 误判协奏毕业。"""
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stellalab.modifiers import extract_concerto_tables, optimize_notes_with_melody

    note_rules = JointWorld().config.rules
    notes = (30,) * 13
    for bad_discs in ((), (214066,), (214066, 214067), (214066, 214067, 999999)):
        groups = extract_concerto_tables(note_rules, bad_discs)
        assert groups == ()
        res = optimize_notes_with_melody(notes, groups, budget=15)
        assert res.total_groups == 0
        assert res.all_lv1_before is False
        assert res.all_lv1_after is False
        assert res.concerto_status == "unknown"
