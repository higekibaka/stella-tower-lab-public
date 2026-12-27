"""单元测试：零 PyTorch 批推理等价性、零泄漏公共快照防火墙、G1-G4 实机契约、配对 Z-Gating 与硬截止守卫。"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from random import Random
import subprocess
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import ensure_trainer_on_path
from stellalab.batch_policy import BatchedNumpyPolicy, collate_encoded_menus
from stellalab.eval_online_search import (
    BLIND_SEED,
    DEV_SEED,
    extract_win_flips,
    format_unified_eval_table,
    guard_seed_base,
    resolve_backend,
)
from stellalab.export_maa import NumpyConditionedJointPolicy
from stellalab.fast_env import make_fast_joint_episode
from stellalab.features_joint import encode_joint_menu
from stellalab.objectives import DEFAULT_UNIVERSAL_OBJECTIVE, ModifierBudget
from stellalab.online_search import (
    BatchRolloutBackend,
    NativeRolloutBackend,
    OnlineSearchConfig,
    OnlineZGatedSearcher,
    PublicStateSnapshot,
    PythonPublicRolloutBackend,
    SEARCH_PRESETS,
    SearchTriggerConfig,
    ZGateConfig,
    evaluate_paired_candidates,
    make_search_preset,
    match_action_semantically,
)
from stellalab.teams import build_light_dust_guide_spec

EXPORTS_DIR = PROJECT_ROOT / "artifacts" / "exports"
RSI_V2_NPZ = EXPORTS_DIR / "stella_light_dust_rsi_v2.npz"
UNIV_V2_NPZ = EXPORTS_DIR / "stella_universal_joint_v2.npz"
UNIV_V1_NPZ = EXPORTS_DIR / "stella_universal_joint_v1.npz"


@pytest.fixture(scope="module")
def world_and_guide():
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    world = JointWorld()
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(
        tower=guide.tower,
        main_disc_ids=main_d,
        auxiliary_discs=aux_d,
        lead_element=guide.lead_element,
    )
    return world, guide, setup


def test_zero_torch_import_in_subprocess():
    """验证导入 batch_policy、online_search 与 native_sim 绝不会引入 torch。"""
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
        "import stellalab.batch_policy; "
        "import stellalab.online_search; "
        "import stellalab.native_sim; "
        "assert 'torch' not in sys.modules, f'torch leaked: {list(sys.modules)}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


@pytest.mark.skipif(not RSI_V2_NPZ.is_file(), reason="Exported RSI v2 npz not present")
def test_batched_policy_parity_over_200_real_menus(world_and_guide):
    """在 >=200 个真实菜单（含混合预算、SHOP 音符与 F20 tail_domain）上验证批推理误差 <1e-4 且 argmax>=99.9%。"""
    world, guide, setup = world_and_guide
    rules = world.config.rules

    feats = []
    tail_hits = 0
    budgets = (ModifierBudget(5, 15), ModifierBudget(0, 0), ModifierBudget(5, 0), ModifierBudget(0, 15))
    ep_i = 0
    while len(feats) < 210 or tail_hits < 6:
        ep = make_fast_joint_episode(guide.pools, seed=2026970600 + ep_i, setup=setup)
        budget = budgets[ep_i % len(budgets)]
        while not ep.done:
            if len(ep.actions) > 1:
                f = encode_joint_menu(ep.state, ep.actions, rules, budget)
                core = ep.state.core
                is_tail = core.floor == 20 and core.phase in ("SHOP", "PAGE", "ENHANCE_PAGE") and core.coins <= 280
                if is_tail:
                    tail_hits += 1
                if len(feats) < 210 or is_tail:
                    feats.append(f)
            if ep.state.core.phase == "SHOP" and len(ep.actions) > 1:
                non_leave = [a for a in ep.actions if a.kind != "LEAVE"]
                ep.step(non_leave[0] if non_leave else ep.actions[0])
            else:
                ep.step(ep.actions[0])
        ep_i += 1
        assert ep_i <= 20

    assert len(feats) >= 200
    batch = collate_encoded_menus(feats)

    ckpts_to_check = [p for p in (RSI_V2_NPZ, UNIV_V2_NPZ, UNIV_V1_NPZ) if p.is_file()]
    for ckpt in ckpts_to_check:
        ref = NumpyConditionedJointPolicy.load(ckpt)
        bat = BatchedNumpyPolicy.load(ckpt, pretranspose=True)

        out_full = bat.predict_batch(
            batch.pure_rows,
            batch.pure_offsets,
            batch.cond_state,
            batch.cond_actions,
            batch.joint_to_pure,
            batch.act_offsets,
            rollout_only=False,
        )
        out_roll = bat.predict_batch(
            batch.pure_rows,
            batch.pure_offsets,
            batch.cond_state,
            batch.cond_actions,
            batch.joint_to_pure,
            batch.act_offsets,
            rollout_only=True,
        )
        out_sv = bat.predict_state_value_batch(
            batch.pure_rows, batch.pure_offsets, batch.cond_state, need_probs=True
        )

        max_q = 0.0
        max_v = 0.0
        max_sp = 0.0
        max_ap = 0.0
        agree_full = 0
        agree_roll = 0
        tail_verified = 0

        for i, f in enumerate(feats):
            r = ref.predict_encoded(f)
            a0, a1 = int(batch.act_offsets[i]), int(batch.act_offsets[i + 1])
            q_b = out_full["q"][a0:a1]
            ap_b = out_full["action_probs"][a0:a1]
            qd = float(np.max(np.abs(q_b - r["q"])))
            max_q = max(max_q, qd)
            max_v = max(max_v, abs(float(out_full["v_state"][i]) - float(r["v_state"])))
            max_v = max(max_v, abs(float(out_sv["v_state"][i]) - float(r["v_state"])))
            max_sp = max(max_sp, float(np.max(np.abs(out_full["state_probs"][i] - r["state_probs"]))))
            max_sp = max(max_sp, float(np.max(np.abs(out_sv["state_probs"][i] - r["state_probs"]))))
            max_ap = max(max_ap, float(np.max(np.abs(ap_b - r["action_probs"]))))

            p0 = int(batch.pure_offsets[i])
            if bat.tail_domain(batch.pure_rows[p0], bat.max_coins):
                tail_verified += 1
                assert qd < 1e-4, f"tail_domain Q diff={qd} on {ckpt.name}"

            ref_arg = int(np.argmax(r["q"]))
            if int(np.argmax(q_b)) == ref_arg:
                agree_full += 1
            if int(out_roll["chosen"][i]) == ref_arg:
                agree_roll += 1

        assert tail_verified >= 4, f"Expected >=4 verified tail_domain menus, got {tail_verified}"
        assert max_q < 1e-4, f"{ckpt.name}: max_q={max_q}"
        assert max_v < 1e-4, f"{ckpt.name}: max_v={max_v}"
        assert max_sp < 1e-4, f"{ckpt.name}: max_sp={max_sp}"
        assert max_ap < 1e-4, f"{ckpt.name}: max_ap={max_ap}"
        assert agree_full / len(feats) >= 0.999, f"{ckpt.name}: agree_full={agree_full}/{len(feats)}"
        assert agree_roll / len(feats) >= 0.999, f"{ckpt.name}: agree_roll={agree_roll}/{len(feats)}"


@pytest.mark.skipif(not RSI_V2_NPZ.is_file(), reason="Exported RSI v2 npz not present")
def test_zero_leakage_firewall_and_crn_determinism(world_and_guide):
    """验证零泄漏防火墙（拒绝 Episode、篡改私有隐状态/RNG 结果零变化）与 CRN 克隆一致性。"""
    world, guide, setup = world_and_guide
    rules = world.config.rules
    policy = BatchedNumpyPolicy.load(RSI_V2_NPZ)
    backend = PythonPublicRolloutBackend(config=world.config)
    budget = ModifierBudget(5, 15)

    ep = make_fast_joint_episode(guide.pools, seed=2026970701, setup=setup)
    # 推到中盘决策点（含已有 note_history）
    for _ in range(12):
        if ep.done:
            break
        ep.step(ep.actions[0])
    while not ep.done and len(ep.actions) < 2:
        ep.step(ep.actions[0])

    # 1. 严禁直接把带私有状态的 Episode 传入 PublicStateSnapshot.from_joint_root
    with pytest.raises(TypeError):
        PublicStateSnapshot.from_joint_root(ep)

    snap1 = PublicStateSnapshot.from_joint_root(ep.state)

    # 2. 彻底破坏 ep 的所有私有隐状态与 RNG，公开快照与搜索决策必须逐比特一致！
    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim

    ep._latent = sim.Latent(gE=5, fE=3, gC=5, fC=3)
    ep._note_latent = replace(
        ep._note_latent,
        surprise_used=4,
        surprise_failures=0,
        boss_need_recovery=not ep._note_latent.boss_need_recovery,
    )
    ep._rng = Random(99999999)
    ep._note_rng = Random(88888888)

    snap2 = PublicStateSnapshot.from_joint_root(ep.state)
    assert snap1.public_fingerprint_seed(42) == snap2.public_fingerprint_seed(42)

    cfg = OnlineSearchConfig(
        top_k=2,
        rollout_particles=4,
        two_stage=False,
        max_rollout_steps=3,
        budget_ms=5000.0,
        trigger=SearchTriggerConfig(min_floor=1, max_floor=20, max_q_gap=None),
    )
    searcher = OnlineZGatedSearcher(policy, backend, cfg)
    dec1 = searcher.decide(snap1, ep.actions, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
    dec2 = searcher.decide(snap2, ep.actions, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
    assert dec1.search_triggered and dec2.search_triggered
    assert dec1.action_index == dec2.action_index
    assert dec1.challenger_stats == dec2.challenger_stats

    # 3. CRN clone_batch 必须使两份克隆在执行相同动作时轨迹 100% 一致
    src = backend.spawn_from_public_state(snap1, budget, DEFAULT_UNIVERSAL_OBJECTIVE, num_particles=4, crn_seed=12345)
    cloned = backend.clone_batch(src, 2)
    backend.close(src)
    idx_all = np.arange(8, dtype=np.int64)
    for _ in range(5):
        done = backend.batch_done_mask(cloned)
        active = np.flatnonzero(~done)
        if active.size == 0:
            break
        backend.batch_step(cloned, active, np.zeros(active.size, dtype=np.int64))
    for m in range(4):
        e_a = cloned.episodes[m]
        e_b = cloned.episodes[4 + m]
        assert e_a.state.core.H == e_b.state.core.H
        assert e_a.state.notes == e_b.state.notes
        assert e_a.state.core.coins == e_b.state.core.coins
    backend.close(cloned)


def test_g1_empty_note_history_fast_forward_and_f18_cap(world_and_guide):
    """验证 G1：实机无 note_history 时按 ROUTE[:core.node-1] 快进先验，F19/F20 正确触发 F18 surprise=4 吸收。"""
    world, guide, setup = world_and_guide
    backend = PythonPublicRolloutBackend(config=world.config)
    budget = ModifierBudget(5, 15)

    ep = make_fast_joint_episode(guide.pools, seed=2026970702, setup=setup)
    while not ep.done and ep.state.core.floor < 19:
        ep.step(ep.actions[0])
    assert not ep.done and ep.state.core.floor >= 19

    # 清空 note_history 模拟 Maa 实机未提供完整历史账本
    snap_no_hist = replace(PublicStateSnapshot.from_joint_root(ep.state), note_history=())
    h = backend.spawn_from_public_state(snap_no_hist, budget, DEFAULT_UNIVERSAL_OBJECTIVE, num_particles=6, crn_seed=77)
    try:
        for sim_ep in h.episodes:
            lat = sim_ep._note_latent
            assert 18 in lat.processed_floors
            assert lat.opening_issued is True
            assert lat.surprise_used == 4
            assert lat.surprise_failures == 0
    finally:
        backend.close(h)


@pytest.mark.skipif(not RSI_V2_NPZ.is_file(), reason="Exported RSI v2 npz not present")
def test_g2_g3_g4_maa_snapshot_and_semantic_action_matching(world_and_guide):
    """验证 G2 (F20 shopReturnPhase=END)、G3 (MAA 商店动作乱序/去重语义匹配) 与 G4 (EET lead_element)。"""
    world, guide, setup = world_and_guide
    rules = world.config.rules
    policy = BatchedNumpyPolicy.load(RSI_V2_NPZ)
    backend = PythonPublicRolloutBackend(config=world.config)
    budget = ModifierBudget(5, 15)

    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim

    # 推到 F20 终盘商店
    ep = make_fast_joint_episode(guide.pools, seed=2026970703, setup=setup)
    while not ep.done and not (ep.state.core.phase == "SHOP" and ep.state.core.shopOrdinal == 4):
        if ep.state.core.phase == "SHOP":
            leave = next(a for a in ep.actions if a.kind == "LEAVE")
            ep.step(leave)
        else:
            ep.step(ep.actions[0])
    assert ep.state.core.phase == "SHOP" and ep.state.core.shopOrdinal == 4

    # 模拟 MAA：故意把 shopReturnPhase 设为 "ADVANCE"、lead_element 传 EET=5 (光)、货架用 visible_items
    maa_core = replace(ep.state.core, shopReturnPhase="ADVANCE")
    note_id_to_melody = {
        90011: "melody_of_pummel", 90012: "melody_of_luck", 90013: "melody_of_burst",
        90014: "melody_of_stamina", 90015: "melody_of_focus", 90016: "melody_of_skill",
        90017: "melody_of_ultimate", 90018: "melody_of_aqua", 90019: "melody_of_ignis",
        90020: "melody_of_ventus", 90021: "melody_of_terra", 90022: "melody_of_lux",
        90023: "melody_of_umbra",
    }
    visible_items = []
    for g in ep.state.full_stock:
        if g.type == "note":
            visible_items.append(
                {
                    "slot": g.sid + 1,
                    "internal_name": note_id_to_melody[g.note_id],
                    "quantity": g.quantity,
                    "price": g.price,
                    "bought": g.purchased,
                    "trekker_specified": False,
                }
            )
        else:
            visible_items.append(
                {
                    "slot": g.sid + 1,
                    "internal_name": "potential_drink",
                    "quantity": 1,
                    "price": g.price,
                    "bought": g.purchased,
                    "trekker_specified": g.role == 2,
                }
            )

    snap = PublicStateSnapshot.from_maa_state(
        maa_core,
        original_pools=guide.pools,
        note_context={
            "counts": list(ep.state.notes),
            "main_discs": list(setup.main_disc_ids),
            "tower": "光土",
            "lead_element": 5,  # EET 5 -> 90022 (光之音)
        },
        visible_items=visible_items,
    )
    # G2: F20 商店自动归一化 shopReturnPhase="END"
    assert snap.core.shopReturnPhase == "END"
    # G4: EET 5 正确归一化为 90022
    assert snap.setup.lead_element == 90022
    assert snap.setup.tower == "light_earth"

    # G3: 构造 MAA 风格乱序动作列表（LEAVE 在前，去重 BUY 与 shop_note_slot_x 在后）
    sim_acts = ep.actions
    maa_acts = []
    leave_act = next(a for a in sim_acts if a.kind == "LEAVE")
    maa_acts.append(leave_act)
    seen_drinks = set()
    for a in sim_acts:
        if a.kind == "BUY" and (a.price, a.type) not in seen_drinks:
            seen_drinks.add((a.price, a.type))
            maa_acts.append(sim.Action("BUY", a.index, a.price, a.type, key=""))
        elif a.kind in ("ENHANCE", "RESTOCK"):
            maa_acts.append(a)
    for a in sim_acts:
        if a.kind == "BUY_NOTE":
            maa_acts.append(sim.Action("BUY_NOTE", a.index, a.price, a.type, key=f"shop_note_slot_{a.index}"))

    for ma in maa_acts:
        mapped = match_action_semantically(ma, sim_acts)
        assert mapped >= 0, f"Failed to semantically match MAA action {ma}"
        assert sim_acts[mapped].kind == ma.kind
        assert sim_acts[mapped].price == ma.price

    # 端到端跑一次搜索，确认返回的是 maa_acts 的合法下标且 LEAVE 确实直达 END
    cfg = OnlineSearchConfig(
        top_k=3,
        rollout_particles=4,
        two_stage=False,
        max_rollout_steps=None,
        budget_ms=5000.0,
        trigger=SearchTriggerConfig(min_floor=1, max_floor=20, max_q_gap=None),
    )
    searcher = OnlineZGatedSearcher(policy, backend, cfg)
    dec = searcher.decide(snap, maa_acts, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
    assert dec.search_triggered
    assert 0 <= dec.action_index < len(maa_acts)


def test_paired_z_gating_rules():
    """验证配对 Z-Gating 统计判据：毕业率胜出、0/0 奖励胜出、负毕业率拦截、高方差拦截。"""
    cfg = ZGateConfig(z_g_thresh=1.5, min_dg=0.06, z_r_thresh=2.0, min_dr=2.5)
    m = 32

    # Case 1: 挑战者 1 毕业率显著 +25%
    g_mat = np.zeros((2, m), dtype=np.float64)
    g_mat[1, :8] = 1.0
    r_mat = np.zeros((2, m), dtype=np.float64)
    r_mat[1, :8] = 20.0
    ovr, k, z, stats = evaluate_paired_candidates(g_mat, r_mat, [0, 1], cfg)
    assert ovr is True and k == 1 and z >= 1.5 and stats[0].passes_override

    # Case 2: 0/0 模式毕业率全 0，但挑战者奖励稳定 +6.0
    g_zero = np.zeros((2, m), dtype=np.float64)
    r_gain = np.zeros((2, m), dtype=np.float64)
    r_gain[1, :] = 6.0
    ovr2, k2, z2, _ = evaluate_paired_candidates(g_zero, r_gain, [0, 1], cfg)
    assert ovr2 is True and k2 == 1 and z2 > 0.0

    # Case 3: 挑战者奖励更高但毕业率更低 (-1/32)，必须拦截！
    g_worse = np.zeros((2, m), dtype=np.float64)
    g_worse[0, 0] = 1.0
    ovr3, k3, _, _ = evaluate_paired_candidates(g_worse, r_gain, [0, 1], cfg)
    assert ovr3 is False and k3 == 0

    # Case 4: 高方差噪声（一半 +10 一半 -8，均值 +1.0 < min_dr 且 z 低），必须拦截！
    r_noisy = np.zeros((2, m), dtype=np.float64)
    r_noisy[1, : m // 2] = 10.0
    r_noisy[1, m // 2 :] = -8.0
    ovr4, k4, _, _ = evaluate_paired_candidates(g_zero, r_noisy, [0, 1], cfg)
    assert ovr4 is False and k4 == 0


@pytest.mark.skipif(not RSI_V2_NPZ.is_file(), reason="Exported RSI v2 npz not present")
def test_online_search_modes_trigger_and_deadline_guard(world_and_guide):
    """验证触发过滤、两阶段 CRN、深度截断自举、pure_core 模式与硬截止墙钟守卫。"""
    world, guide, setup = world_and_guide
    rules = world.config.rules
    policy = BatchedNumpyPolicy.load(RSI_V2_NPZ)
    backend = PythonPublicRolloutBackend(config=world.config)
    budget = ModifierBudget(5, 15)

    ep = make_fast_joint_episode(guide.pools, seed=2026970705, setup=setup)
    while not ep.done and ep.state.core.floor < 18:
        ep.step(ep.actions[0])
    while not ep.done and len(ep.actions) < 2:
        ep.step(ep.actions[0])
    snap = PublicStateSnapshot.from_joint_root(ep.state)

    # 1. 触发过滤关闭（楼层范围不匹配）-> 不触发搜索，nn_forwards==1
    cfg_skip = OnlineSearchConfig(
        trigger=SearchTriggerConfig(min_floor=1, max_floor=5, max_q_gap=None),
    )
    dec_skip = OnlineZGatedSearcher(policy, backend, cfg_skip).decide(
        snap, ep.actions, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE
    )
    assert not dec_skip.search_triggered
    assert dec_skip.nn_forwards == 1
    assert dec_skip.action_index == dec_skip.base_action_index

    # 2. 两阶段 CRN + 完整打到 F20 END（F18+ 仅剩少数几步）
    cfg_2s = OnlineSearchConfig(
        top_k=2,
        rollout_particles=4,
        two_stage=True,
        confirm_particles=4,
        max_rollout_steps=None,
        budget_ms=5000.0,
        trigger=SearchTriggerConfig(min_floor=1, max_floor=20, max_q_gap=None),
    )
    dec_2s = OnlineZGatedSearcher(policy, backend, cfg_2s).decide(
        snap, ep.actions, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE
    )
    assert dec_2s.search_triggered
    assert dec_2s.stage1_particles == 4
    assert dec_2s.rollout_steps >= 1
    assert 0 <= dec_2s.action_index < len(ep.actions)

    # 3. 深度 H=2 截断 + 叶节点 V(s)/P_grad(s) 自举 + pure_core 滚演模式
    cfg_trunc = OnlineSearchConfig(
        top_k=2,
        rollout_particles=4,
        two_stage=False,
        max_rollout_steps=2,
        rollout_policy_mode="pure_core",
        budget_ms=5000.0,
        trigger=SearchTriggerConfig(min_floor=1, max_floor=20, max_q_gap=None),
    )
    dec_trunc = OnlineZGatedSearcher(policy, backend, cfg_trunc).decide(
        snap, ep.actions, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE
    )
    assert dec_trunc.search_triggered
    assert dec_trunc.rollout_steps <= 2
    assert 0 <= dec_trunc.action_index < len(ep.actions)

    # 4. 极端紧预算硬截止守卫（budget_ms=1.0, safety_margin_ms=0.5）-> 必须立刻超时安全回退基础策略！
    cfg_tight = OnlineSearchConfig(
        top_k=2,
        rollout_particles=16,
        two_stage=False,
        max_rollout_steps=None,
        budget_ms=1.0,
        safety_margin_ms=0.5,
        deadline_partial_mode="fallback_base",
        trigger=SearchTriggerConfig(min_floor=1, max_floor=20, max_q_gap=None),
    )
    dec_tight = OnlineZGatedSearcher(policy, backend, cfg_tight).decide(
        snap, ep.actions, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE
    )
    assert dec_tight.search_triggered
    assert dec_tight.deadline_hit is True
    assert dec_tight.override_applied is False
    assert dec_tight.action_index == dec_tight.base_action_index
    assert dec_tight.elapsed_ms < 200.0


def test_shop_duplicate_drink_dedup(world_and_guide):
    """验证商店对称重复饮品（同 price & role）在候选去重中被合并，绝不拿同款饮品与自己比对。"""
    world, guide, setup = world_and_guide
    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim

    ep = make_fast_joint_episode(guide.pools, seed=2026970709, setup=setup)
    snap = PublicStateSnapshot.from_joint_root(ep.state)
    fake_acts = (
        sim.Action("BUY", 1, 100, 1, "04_DRINK_SID_00"),
        sim.Action("BUY", 1, 100, 1, "04_DRINK_SID_01"),
        sim.Action("ENHANCE", 0, 60, 0, ""),
        sim.Action("LEAVE", 0, 0, 0, ""),
    )
    q = np.array([10.0, 10.0, 9.8, 8.0], dtype=np.float32)
    distinct = OnlineZGatedSearcher._distinct_ordered_indices(snap, fake_acts, q, 0)
    assert distinct == [0, 2, 3], f"Expected duplicate BUY sid 1 removed, got {distinct}"


def test_eval_online_search_blind_seed_lock():
    """验证 eval_online_search.py 的冻结留出评测种子物理锁定守卫（含 0/0 +500000 偏移防绕过）。"""
    guard_seed_base(DEV_SEED, unlock_blind=False)
    with pytest.raises(ValueError):
        guard_seed_base(BLIND_SEED, unlock_blind=False)
    with pytest.raises(ValueError):
        guard_seed_base(BLIND_SEED + 500000, unlock_blind=False)
    with pytest.raises(ValueError):
        guard_seed_base(BLIND_SEED + 1000, unlock_blind=False)
    with pytest.raises(ValueError):
        # Note A: mode_seed = (BLIND_SEED - 500000) + 500000 == BLIND_SEED 必须被二次拦截
        guard_seed_base((BLIND_SEED - 500000) + 500000, unlock_blind=False)
    guard_seed_base(BLIND_SEED, unlock_blind=True)


@pytest.mark.skipif(not RSI_V2_NPZ.is_file(), reason="Exported RSI v2 npz not present")
def test_native_rollout_backend_integration_parity_and_crn(world_and_guide):
    """端到端集成测试：NativeRolloutBackend vs PythonPublicRolloutBackend 零泄漏、编码一致、CRN 与 G2/G3/G4 对齐。"""
    from stellalab.native_sim import is_native_sim_available

    if not is_native_sim_available():
        pytest.skip("stella_sim_native shared library not built")

    world, guide, setup = world_and_guide
    rules = world.config.rules
    policy = BatchedNumpyPolicy.load(RSI_V2_NPZ)
    budget = ModifierBudget(5, 15)

    kind, native_backend = resolve_backend("native", world.config)
    assert kind == "native"
    assert isinstance(native_backend, NativeRolloutBackend)
    assert isinstance(native_backend, BatchRolloutBackend)
    py_backend = PythonPublicRolloutBackend(config=world.config)

    # 收集 DEV_SEED 的 PAGE、F19 SHOP、F20 SHOP 状态
    ep = make_fast_joint_episode(guide.pools, seed=DEV_SEED + 7, setup=setup)
    states_by_tag = {}
    while not ep.done:
        core = ep.state.core
        if len(ep.actions) >= 2:
            if "f15_page" not in states_by_tag and core.phase == "PAGE" and core.floor >= 15:
                states_by_tag["f15_page"] = (PublicStateSnapshot.from_joint_root(ep.state), ep.actions)
            if "f19_shop" not in states_by_tag and core.phase == "SHOP" and core.shopOrdinal == 3:
                states_by_tag["f19_shop"] = (PublicStateSnapshot.from_joint_root(ep.state), ep.actions)
            if "f20_shop" not in states_by_tag and core.phase == "SHOP" and core.shopOrdinal == 4:
                states_by_tag["f20_shop"] = (PublicStateSnapshot.from_joint_root(ep.state), ep.actions)
        feat = encode_joint_menu(ep.state, ep.actions, rules, budget)
        pred = policy.predict_encoded(feat)
        ep.step(ep.actions[int(np.argmax(pred["q"]))])

    assert {"f15_page", "f19_shop", "f20_shop"} <= set(states_by_tag)

    # 1. 逐特征核对 NativeRolloutBackend vs PythonPublicRolloutBackend 的 batch_encode_menus & joint_to_pure
    for tag, (snap, acts) in states_by_tag.items():
        h_nat = native_backend.spawn_from_public_state(snap, budget, DEFAULT_UNIVERSAL_OBJECTIVE, 4, crn_seed=1001)
        h_py = py_backend.spawn_from_public_state(snap, budget, DEFAULT_UNIVERSAL_OBJECTIVE, 4, crn_seed=1001)
        try:
            idx = np.arange(4, dtype=np.int64)
            assert np.array_equal(native_backend.batch_num_actions(h_nat, idx), py_backend.batch_num_actions(h_py, idx))
            b_nat = native_backend.batch_encode_menus(h_nat, idx)
            b_py = py_backend.batch_encode_menus(h_py, idx)

            assert np.array_equal(b_nat.act_offsets.astype(np.int64), b_py.act_offsets.astype(np.int64))
            assert np.array_equal(b_nat.pure_offsets.astype(np.int64), b_py.pure_offsets.astype(np.int64))
            assert np.array_equal(b_nat.joint_to_pure, b_py.joint_to_pure), f"{tag}: joint_to_pure mismatch"
            assert float(np.max(np.abs(b_nat.pure_rows - b_py.pure_rows))) < 1e-4
            assert float(np.max(np.abs(b_nat.cond_state - b_py.cond_state))) < 1e-5
            assert float(np.max(np.abs(b_nat.cond_actions - b_py.cond_actions))) < 1e-5

            # 喂给 BatchedNumpyPolicy，确认菜单局部 joint_to_pure 推理 100% 数值等价
            o_nat = policy.predict_batch(
                b_nat.pure_rows, b_nat.pure_offsets, b_nat.cond_state, b_nat.cond_actions, b_nat.joint_to_pure, b_nat.act_offsets
            )
            o_py = policy.predict_batch(
                b_py.pure_rows, b_py.pure_offsets, b_py.cond_state, b_py.cond_actions, b_py.joint_to_pure, b_py.act_offsets
            )
            assert float(np.max(np.abs(o_nat["q"] - o_py["q"]))) < 1e-4

            # 验证语义动作对齐
            nat_map = native_backend.resolve_root_action_indices(h_nat, acts)
            py_map = py_backend.resolve_root_action_indices(h_py, acts)
            assert np.array_equal(nat_map, py_map)
            assert bool(np.all(nat_map >= 0))
        finally:
            native_backend.close(h_nat)
            py_backend.close(h_py)

    # 2. F20 终盘商店 LEAVE 精确终局得分逐比特一致 (diff == 0.0) + CRN 克隆完全一致
    snap_f20, acts_f20 = states_by_tag["f20_shop"]
    leave_idx = next(i for i, a in enumerate(acts_f20) if a.kind == "LEAVE")
    h_nat = native_backend.spawn_from_public_state(snap_f20, budget, DEFAULT_UNIVERSAL_OBJECTIVE, 4, crn_seed=2026)
    h_py = py_backend.spawn_from_public_state(snap_f20, budget, DEFAULT_UNIVERSAL_OBJECTIVE, 4, crn_seed=2026)
    try:
        c_nat = native_backend.clone_batch(h_nat, 2)
        c_py = py_backend.clone_batch(h_py, 2)
        idx8 = np.arange(8, dtype=np.int64)
        leave_arr = np.full(8, leave_idx, dtype=np.int64)
        d_nat = native_backend.batch_step(c_nat, idx8, leave_arr)
        d_py = py_backend.batch_step(c_py, idx8, leave_arr)
        assert bool(np.all(d_nat)) and bool(np.all(d_py))
        ev_nat = native_backend.batch_terminal_eval(c_nat)
        ev_py = py_backend.batch_terminal_eval(c_py)
        assert float(np.max(np.abs(ev_nat.tiered_reward - ev_py.tiered_reward))) < 1e-9
        assert np.array_equal(ev_nat.graduated, ev_py.graduated)
        assert np.array_equal(ev_nat.all_must6, ev_py.all_must6)
        assert np.array_equal(ev_nat.all_concerto_lv1, ev_py.all_concerto_lv1)
        # 两份 CRN 克隆完全相等
        assert np.array_equal(ev_nat.tiered_reward[:4], ev_nat.tiered_reward[4:])
        native_backend.close(c_nat)
        py_backend.close(c_py)
    finally:
        native_backend.close(h_nat)
        py_backend.close(h_py)

    # 3. 零泄漏与端到端 NativeRolloutBackend 在线搜索（F19 & F20 完整打到 END）
    cfg = OnlineSearchConfig(
        top_k=2,
        rollout_particles=12,
        two_stage=True,
        confirm_particles=12,
        max_rollout_steps=None,
        budget_ms=500.0,
        safety_margin_ms=20.0,
        trigger=SearchTriggerConfig(min_floor=1, max_floor=20, max_q_gap=None),
    )
    searcher_nat = OnlineZGatedSearcher(policy, native_backend, cfg)
    dec_f19 = searcher_nat.decide(states_by_tag["f19_shop"][0], states_by_tag["f19_shop"][1], rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
    dec_f20 = searcher_nat.decide(snap_f20, acts_f20, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
    assert dec_f19.search_triggered and 0 <= dec_f19.action_index < len(states_by_tag["f19_shop"][1])
    assert dec_f20.search_triggered and 0 <= dec_f20.action_index < len(acts_f20)
    # 同一公开快照二次调用必须完全确定性复现
    dec_f20_repeat = searcher_nat.decide(snap_f20, acts_f20, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
    assert dec_f20_repeat.action_index == dec_f20.action_index
    assert dec_f20_repeat.challenger_stats == dec_f20.challenger_stats

    # 4. 验证 MAA F20 商店含已购槽位 + 乱序动作时的 NativeRolloutBackend 语义对齐
    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim

    note_id_to_melody = {
        90011: "melody_of_pummel", 90012: "melody_of_luck", 90013: "melody_of_burst",
        90014: "melody_of_stamina", 90015: "melody_of_focus", 90016: "melody_of_skill",
        90017: "melody_of_ultimate", 90018: "melody_of_aqua", 90019: "melody_of_ignis",
        90020: "melody_of_ventus", 90021: "melody_of_terra", 90022: "melody_of_lux",
        90023: "melody_of_umbra",
    }
    vis = [
        # 故意在最前面插入一个已购槽位，检验 sid 偏移防护
        {"slot": 1, "internal_name": "potential_drink", "quantity": 1, "price": 100, "bought": True, "trekker_specified": False},
    ]
    for g in snap_f20.goods:
        if g.type == "note":
            vis.append({"slot": len(vis) + 1, "internal_name": note_id_to_melody[g.note_id], "quantity": g.quantity, "price": g.price, "bought": False, "trekker_specified": False})
        else:
            vis.append({"slot": len(vis) + 1, "internal_name": "potential_drink", "quantity": 1, "price": g.price, "bought": False, "trekker_specified": g.role == 2})
    maa_snap = PublicStateSnapshot.from_maa_state(
        replace(snap_f20.core, shopReturnPhase="ADVANCE"),
        original_pools=guide.pools,
        note_context={"counts": list(snap_f20.notes), "main_discs": list(setup.main_disc_ids), "tower": "光土", "lead_element": 5},
        visible_items=vis,
    )
    h_maa = native_backend.spawn_from_public_state(maa_snap, budget, DEFAULT_UNIVERSAL_OBJECTIVE, 2, crn_seed=777)
    try:
        reordered = [acts_f20[leave_idx]] + [
            sim.Action("BUY", a.index, a.price, a.type, "") if a.kind == "BUY"
            else (sim.Action("BUY_NOTE", 99, a.price, a.type, "shop_note_slot_99") if a.kind == "BUY_NOTE" else a)
            for i, a in enumerate(acts_f20) if i != leave_idx
        ]
        resolved = native_backend.resolve_root_action_indices(h_maa, reordered)
        assert bool(np.all(resolved >= 0)), f"Failed MAA native action resolution: {resolved}"
    finally:
        native_backend.close(h_maa)


@pytest.mark.skipif(not RSI_V2_NPZ.is_file(), reason="Exported RSI v2 npz not present")
def test_fused_cpp_rollout_parity_timeout_guard_and_floor_schedule(world_and_guide):
    """验证 C++17 融合滚演与 Python 步进对拍一致、allow_timeout_override=False 兜底拦截与 floor_schedule 自适应。"""
    from stellalab.native_sim import is_native_sim_available

    if not is_native_sim_available():
        pytest.skip("stella_sim_native shared library not built")

    world, guide, setup = world_and_guide
    rules = world.config.rules
    policy = BatchedNumpyPolicy.load(RSI_V2_NPZ)
    budget = ModifierBudget(5, 15)

    backend_fused = NativeRolloutBackend(rules=rules, nn_precision="fp32", num_threads=2, use_fused_rollout=True)
    backend_pyloop = NativeRolloutBackend(rules=rules, nn_precision="fp32", num_threads=2, use_fused_rollout=False)
    try:
        # 收集早/中/晚真实菜单
        ep = make_fast_joint_episode(guide.pools, seed=DEV_SEED + 11, setup=setup)
        snaps: dict[str, tuple[PublicStateSnapshot, tuple]] = {}
        while not ep.done:
            core = ep.state.core
            if len(ep.actions) >= 2:
                if "early" not in snaps and core.floor <= 8 and core.phase == "PAGE":
                    snaps["early"] = (PublicStateSnapshot.from_joint_root(ep.state), ep.actions)
                if "mid" not in snaps and 15 <= core.floor <= 17 and core.phase in ("PAGE", "SHOP"):
                    snaps["mid"] = (PublicStateSnapshot.from_joint_root(ep.state), ep.actions)
                if "late" not in snaps and core.floor >= 19 and core.phase in ("PAGE", "SHOP"):
                    snaps["late"] = (PublicStateSnapshot.from_joint_root(ep.state), ep.actions)
            feat = encode_joint_menu(ep.state, ep.actions, rules, budget)
            pred = policy.predict_encoded(feat)
            ep.step(ep.actions[int(np.argmax(pred["q"]))])
        assert {"early", "mid", "late"} <= set(snaps)

        # 1. F19/F20 完整到 END：fused C++17 与 un-fused Python-loop 完全一致
        cfg_end = OnlineSearchConfig(
            top_k=2,
            rollout_particles=12,
            two_stage=True,
            confirm_particles=12,
            max_rollout_steps=None,
            budget_ms=5000.0,
            num_threads=2,
            trigger=SearchTriggerConfig(min_floor=1, max_floor=20, max_q_gap=None),
        )
        snap_late, acts_late = snaps["late"]
        dec_fused = OnlineZGatedSearcher(policy, backend_fused, cfg_end).decide(
            snap_late, acts_late, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE
        )
        dec_pyloop = OnlineZGatedSearcher(policy, backend_pyloop, cfg_end).decide(
            snap_late, acts_late, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE
        )
        assert dec_fused.search_triggered and dec_pyloop.search_triggered
        assert dec_fused.deadline_hit is False and dec_pyloop.deadline_hit is False
        assert dec_fused.action_index == dec_pyloop.action_index
        assert dec_fused.override_applied == dec_pyloop.override_applied
        assert len(dec_fused.challenger_stats) == len(dec_pyloop.challenger_stats)
        for sf, sp in zip(dec_fused.challenger_stats, dec_pyloop.challenger_stats):
            assert abs(sf.mean_g - sp.mean_g) < 1e-6
            assert abs(sf.mean_r - sp.mean_r) < 1e-4
            assert abs(sf.mean_dg - sp.mean_dg) < 1e-6
            assert abs(sf.mean_dr - sp.mean_dr) < 1e-4

        # 2. 中盘截断 H=3 叶估值：fused C++17 与 un-fused Python-loop 高度一致
        cfg_trunc = OnlineSearchConfig(
            top_k=2,
            rollout_particles=8,
            two_stage=False,
            max_rollout_steps=3,
            budget_ms=5000.0,
            num_threads=2,
            trigger=SearchTriggerConfig(min_floor=1, max_floor=20, max_q_gap=None),
        )
        snap_mid, acts_mid = snaps["mid"]
        dt_f = OnlineZGatedSearcher(policy, backend_fused, cfg_trunc).decide(
            snap_mid, acts_mid, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE
        )
        dt_p = OnlineZGatedSearcher(policy, backend_pyloop, cfg_trunc).decide(
            snap_mid, acts_mid, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE
        )
        assert dt_f.search_triggered and dt_p.search_triggered
        assert dt_f.action_index == dt_p.action_index
        for sf, sp in zip(dt_f.challenger_stats, dt_p.challenger_stats):
            assert abs(sf.mean_g - sp.mean_g) < 1e-4
            assert abs(sf.mean_r - sp.mean_r) < 5e-3

        # 3. allow_timeout_override=False（默认）在极短预算下绝不允许超时叶估值覆写基础策略
        cfg_timeout_guard = OnlineSearchConfig(
            top_k=2,
            rollout_particles=16,
            two_stage=False,
            max_rollout_steps=None,
            budget_ms=1.0,
            safety_margin_ms=0.5,
            deadline_partial_mode="bootstrap_leaf",
            allow_timeout_override=False,
            num_threads=2,
            trigger=SearchTriggerConfig(min_floor=1, max_floor=20, max_q_gap=None),
        )
        snap_early, acts_early = snaps["early"]
        dec_to = OnlineZGatedSearcher(policy, backend_fused, cfg_timeout_guard).decide(
            snap_early, acts_early, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE
        )
        assert dec_to.search_triggered
        assert dec_to.deadline_hit is True
        assert dec_to.override_applied is False
        assert dec_to.action_index == dec_to.base_action_index

        # 4. floor_schedule 按楼层自适应 (K, M1, M2)
        sched = ((1, 14, 2, 6, 6), (15, 18, 2, 8, 8), (19, 20, 3, 10, 12))
        cfg_sched = OnlineSearchConfig(
            top_k=2,
            rollout_particles=4,
            two_stage=False,
            max_rollout_steps=2,
            budget_ms=5000.0,
            floor_schedule=sched,
            num_threads=2,
            trigger=SearchTriggerConfig(min_floor=1, max_floor=20, max_q_gap=None),
        )
        s_sched = OnlineZGatedSearcher(policy, backend_fused, cfg_sched)
        assert s_sched._resolve_floor_budget(5) == (2, 6, 6)
        assert s_sched._resolve_floor_budget(16) == (2, 8, 8)
        assert s_sched._resolve_floor_budget(20) == (3, 10, 12)
        d_early = s_sched.decide(snap_early, acts_early, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
        d_late = s_sched.decide(snap_late, acts_late, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
        assert d_early.stage1_particles == 6
        assert d_late.stage1_particles == 10
    finally:
        backend_fused.close_nn()
        backend_pyloop.close_nn()


def test_named_search_presets_and_unified_table():
    """验证命名预设 f18_20_hybrid_500ms / f19_20_hybrid_500ms 契约与全指标统一报表格式。"""
    assert "f18_20_hybrid_500ms" in SEARCH_PRESETS
    assert "f19_20_hybrid_500ms" in SEARCH_PRESETS
    assert OnlineSearchConfig().safety_margin_ms == 30.0
    assert OnlineSearchConfig().allow_timeout_override is False

    c18 = make_search_preset("f18_20_hybrid_500ms")
    assert c18.budget_ms == 500.0
    assert c18.safety_margin_ms == 30.0
    assert c18.allow_timeout_override is False
    assert c18.max_rollout_steps is None
    assert c18.num_threads == 4
    assert c18.trigger.min_floor == 18 and c18.trigger.max_floor == 20
    assert c18.floor_schedule == ((18, 19, 2, 16, 16), (20, 20, 3, 16, 32))
    assert c18.trigger.max_q_gap_by_phase == {
        "PAGE": 0.40,
        "SHOP": 0.18,
        "EVENT": 0.35,
        "ENHANCE_PAGE": 0.80,
    }
    assert c18.trigger.trigger_on_fatal_slot is True
    assert c18.zgate.z_g_thresh == 1.65 and c18.zgate.require_stage2_nonneg is True

    c19 = make_search_preset("f19_20_hybrid_500ms")
    assert c19.trigger.min_floor == 19 and c19.trigger.max_floor == 20
    assert c19.floor_schedule == ((19, 19, 2, 16, 16), (20, 20, 3, 16, 32))
    assert c19.safety_margin_ms == 30.0

    with pytest.raises(ValueError):
        make_search_preset("unknown_preset")

    flips = extract_win_flips(
        [
            {"game_idx": 0, "seed": DEV_SEED, "base_grad": False, "search_grad": True, "base_R": 150.0, "search_R": 210.0, "dR": 60.0, "overrides": [{"floor": 19, "phase": "PAGE"}]},
            {"game_idx": 1, "seed": DEV_SEED + 1, "base_grad": True, "search_grad": True, "base_R": 210.0, "search_R": 210.0, "dR": 0.0, "overrides": []},
        ]
    )
    assert flips["L_to_W_count"] == 1 and flips["W_to_L_count"] == 0
    assert flips["by_first_override_floor"] == {"F19": {"L_to_W": 1, "W_to_L": 0}}

    fake_res = {
        "games": 64,
        "mode": "pot5_note15",
        "audit": {"zero_leakage": True, "seed_base": DEV_SEED + 48},
        "graduated": {"base_mean": 0.45, "cand_mean": 0.55, "delta": 0.10, "se": 0.04, "ci95_low": 0.02, "ci95_high": 0.18, "wins": 6, "losses": 0},
        "all_must6": {"delta": 0.10},
        "must6_all_unlocked": {"delta": 0.08},
        "all_concerto_lv1": {"delta": 0.00},
        "tiered_reward": {"base_mean": 190.0, "cand_mean": 196.0, "delta": 6.0, "se": 2.1},
        "telemetry": {
            "triggered_per_game": 22.0,
            "override_steps": 30,
            "override_rate_of_triggered": 0.021,
            "deadline_hits": 120,
            "deadline_hit_rate": 0.085,
            "avg_triggered_ms": 210.0,
            "p95_triggered_ms": 450.0,
            "max_triggered_ms": 489.0,
        },
        "win_flips": flips,
    }
    tbl = format_unified_eval_table([("light_dust_guide", "f18_20_hybrid_500ms", fake_res)])
    assert "f18_20_hybrid_500ms" in tbl
    assert "True" in tbl
    assert "F19:1/0" in tbl
    assert "489.0" in tbl
