"""单元测试：v3.1 在线搜索增强（Lv0 Must6 强保、移除默认 EVENT、afk_f19_20_2000ms 预设与 must6 分桶报表）。"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import ensure_trainer_on_path
from stellalab.batch_policy import BatchedNumpyPolicy
from stellalab.eval_online_search import (
    DEV_SEED,
    build_arg_parser,
    build_eval_suites,
    evaluate_paired_search_vs_base,
    format_must6_bucket_table,
    resolve_backend,
    summarize_must6_buckets,
)
from stellalab.fast_env import make_fast_joint_episode
from stellalab.objectives import DEFAULT_UNIVERSAL_OBJECTIVE, ModifierBudget
from stellalab.online_search import (
    OnlineSearchConfig,
    OnlineZGatedSearcher,
    PublicStateSnapshot,
    PythonPublicRolloutBackend,
    SEARCH_PRESETS,
    SearchTriggerConfig,
    _find_lv0_must6_action_indices,
    make_search_preset,
)
from stellalab.teams import build_light_dust_guide_spec

EXPORTS_DIR = PROJECT_ROOT / "artifacts" / "exports"
RSI_V2_NPZ = EXPORTS_DIR / "stella_light_dust_rsi_v2.npz"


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


def test_zero_torch_import_v31_modules():
    """验证导入 online_search、eval_online_search 与 f20_exact 绝不会引入 torch。"""
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
        "import stellalab.online_search; "
        "import stellalab.eval_online_search; "
        "import stellalab.f20_exact; "
        "assert 'torch' not in sys.modules, f'torch leaked: {list(sys.modules)}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


class _MockPolicy:
    """可控固定 Q 向量桩策略，用于精确复现 Run #5 F19 大 Q 差场景并驱动后续滚演。"""

    def __init__(self, root_q: np.ndarray, rollout_policy: BatchedNumpyPolicy | None = None) -> None:
        self.root_q = np.asarray(root_q, dtype=np.float32)
        self.rollout_policy = rollout_policy

    def predict_encoded(self, feat):
        return {
            "q": self.root_q.copy(),
            "v_state": float(np.max(self.root_q)),
            "state_probs": np.array([0.45, 0.50, 0.90], dtype=np.float32),
            "action_probs": np.full((len(self.root_q), 3), 0.5, dtype=np.float32),
        }

    def choose_actions_batch(self, *args, **kwargs):
        if self.rollout_policy is not None:
            return self.rollout_policy.choose_actions_batch(*args, **kwargs)
        act_offsets = args[5]
        return np.zeros(len(act_offsets) - 1, dtype=np.int64)

    def predict_state_value_batch(self, *args, **kwargs):
        if self.rollout_policy is not None:
            return self.rollout_policy.predict_state_value_batch(*args, **kwargs)
        cond_state = args[2]
        n = cond_state.shape[0]
        return {
            "v_state": np.zeros(n, dtype=np.float32),
            "state_probs": np.full((n, 3), 0.5, dtype=np.float32),
        }


def _build_synthetic_run5_f19_page(world, guide, setup):
    """构造 F19 Run #5 (coins=1685) 合法 PAGE 快照：

    - 动作 0: SELECT `5->6` (已有 must6 升级 5->6)
    - 动作 1: SELECT `0->1` (未解锁 Lv0 must6，如 裁光折跃 0->1!)
    - 动作 2: SELECT `2->3` (已有次要/废牌)
    - 动作 3: REROLL (cost=40, coins=1685)
    """
    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim

    # 以 guide 真实 36 张池构造一个严格通过 sim.validate_state 的 F19 PAGE 状态
    # 先走一条真实对局到 F19 附近获取干净的基础字段，再构造合法 H / pools / offer
    ep = make_fast_joint_episode(guide.pools, seed=DEV_SEED + 5, setup=setup)
    while not ep.done and ep.state.core.floor < 19:
        ep.step(ep.actions[0])

    # 在 F19 (node=41: SHOP 19,3 -> 用 node=40/floor=18 或手动对齐 ROUTE 中 floor=19?
    # 检查 ROUTE：floor=19 在 ROUTE[40]=("SHOP", 19, 3)，F19 商店买饮品后的 PAGE 的 floor 就是 19!)
    base_core = ep.state.core
    # 找到 role=1 的 common 池 (pool_idx=1) 里一个 target=6 的新卡，同时在 H 中放一个 5->6 与一个 2->3
    # 从 guide.pools 构造完全自洽的 H 和 pools（满足 role×quality 总数 3/9 与 cap 一致）
    p0 = list(guide.pools[0])  # role 1 rare (3)
    p1 = list(guide.pools[1])  # role 1 common (9)
    p2 = list(guide.pools[2])  # role 2 rare (3)
    p3 = list(guide.pools[3])  # role 2 common (9)
    p4 = list(guide.pools[4])  # role 3 rare (3)
    p5 = list(guide.pools[5])  # role 3 common (9)

    H_list = []

    def _learn_from(pool: list[int], role: int, qual: int, target_val: int, lv: int) -> None:
        idx = pool.index(target_val)
        pool.pop(idx)
        H_list.append((role, qual, target_val, lv))

    # 让 role 1 已学 7 张（含一张 5 级 must6 与一张 2 级普通牌），未学池保留 1 张 target=6 (裁光折跃 Lv0!)
    assert p1.count(6) >= 2
    _learn_from(p1, 1, 2, 6, 5)  # 5->6 候选
    # 再学 1 张非 6 级牌作为 lv=2 候选
    other_t = next(t for t in p1 if t != 6)
    _learn_from(p1, 1, 2, other_t, 2)
    # 再学若干张让总构筑真实
    for _ in range(4):
        if p1 and p1.count(6) > 1:
            t = p1.pop(0)
            H_list.append((1, 2, t, 4))
    if p0:
        t = p0.pop(0)
        H_list.append((1, 1, t, 5))
    # role 2 / role 3 各学 5 张
    for r, pr, pc in ((2, p2, p3), (3, p4, p5)):
        for _ in range(2):
            H_list.append((r, 1, pr.pop(0), 5))
        for _ in range(3):
            H_list.append((r, 2, pc.pop(0), 4))

    # 聚合为规范 H
    from collections import Counter

    hc = Counter(H_list)
    H = tuple((*k, v) for k, v in sorted(hc.items()))
    pools = tuple(tuple(p) for p in (p0, p1, p2, p3, p4, p5))

    # 找到 p1 里保留的 Lv0 must6 下标 (1-based)
    lv0_m6_pos = pools[1].index(6) + 1
    # offer: 3 张卡（1 张 5->6，1 张 Lv0 must6 0->1，1 张 other_t 2->3）
    offer = (
        (0, 1, 2, 6, 5, 6, 0),
        (1, 1, 2, 6, 0, 1, lv0_m6_pos),
        (0, 1, 2, other_t, 2, 3, 0),
    )
    # node=42 对应 ROUTE[40]=("SHOP", 19, 3) -> floor=19（F19 商店买饮品进入 PAGE！）
    core = replace(
        base_core,
        phase="PAGE",
        node=42,
        floor=19,
        coins=1685,
        H=H,
        pools=pools,
        offer=offer,
        source=sim.Source("regular", "main", 0, "SHOP", True),
        shopOrdinal=3,
        shopReturnPhase="ADVANCE",
        eventId=0,
        eventOptions=(),
    )
    sim.validate_state(core)
    acts = sim.legal_actions(core)
    snap = PublicStateSnapshot(
        core=core,
        notes=ep.state.notes,
        setup=setup,
        original_pools=guide.pools,
        note_history=ep.state.note_history,
    )
    return snap, acts


def test_lv0_must6_run5_f19_force_include_and_trigger(world_and_guide):
    """验证 F19 Run #5 场景：greedy 选 5->6 (Q=-1.24) 且 Lv0 must6 0->1 (Q=-2.39, gap=1.15, rank 3 > top_k=2) 必被强制触发并保送进候选！"""
    world, guide, setup = world_and_guide
    rules = world.config.rules
    budget = ModifierBudget(5, 15)

    snap, acts = _build_synthetic_run5_f19_page(world, guide, setup)
    # 找出各动作下标
    idx_5to6 = next(
        i for i, a in enumerate(acts)
        if a.kind == "SELECT" and snap.core.offer[a.index - 1][0] == 0 and snap.core.offer[a.index - 1][4] == 5
    )
    idx_lv0_m6 = next(
        i for i, a in enumerate(acts)
        if a.kind == "SELECT" and snap.core.offer[a.index - 1][0] == 1 and snap.core.offer[a.index - 1][3] == 6
    )
    idx_other = next(
        i for i, a in enumerate(acts)
        if a.kind == "SELECT" and i not in (idx_5to6, idx_lv0_m6)
    )
    idx_reroll = next(i for i, a in enumerate(acts) if a.kind == "REROLL")

    # 1. _find_lv0_must6_action_indices 精确识别且只命中 Lv0 must6
    found = _find_lv0_must6_action_indices(snap, acts)
    assert found == (idx_lv0_m6,), f"Expected {(idx_lv0_m6,)}, got {found}"

    # 非 PAGE 阶段（如 ENHANCE_PAGE）不触发 Lv0 must6 识别
    snap_enh = replace(snap, core=replace(snap.core, phase="ENHANCE_PAGE"))
    assert _find_lv0_must6_action_indices(snap_enh, acts) == ()

    # 构造 Run #5 大 Q 差：5->6 (-1.24) > REROLL (-1.75, gap=0.51 > 0.40) > Lv0 must6 (-2.39, gap=1.15 > 0.50) > other (-3.10)
    q = np.zeros(len(acts), dtype=np.float32)
    q[idx_5to6] = -1.24
    q[idx_reroll] = -1.75
    q[idx_lv0_m6] = -2.39
    q[idx_other] = -3.10

    preset_19 = make_search_preset("f19_20_hybrid_500ms")
    assert preset_19.force_include_lv0_must6 is True
    assert preset_19.trigger.force_include_lv0_must6 is True
    assert preset_19.max_candidate_q_gap == 0.5
    assert preset_19.trigger.max_q_gap_by_phase["PAGE"] == 0.40

    mock_pol = _MockPolicy(q)
    backend = PythonPublicRolloutBackend(config=world.config)
    # 缩短步数和粒子数用于快速端到端验证，同时保留预设全部触发/剪枝参数
    cfg_fast = replace(
        preset_19,
        rollout_particles=4,
        two_stage=False,
        max_rollout_steps=2,
        floor_schedule=((19, 19, 2, 4, 0), (20, 20, 3, 4, 0)),
        budget_ms=5000.0,
    )
    searcher = OnlineZGatedSearcher(mock_pol, backend, cfg_fast)
    distinct = searcher._distinct_ordered_indices(snap, acts, q, idx_5to6)
    assert distinct == [idx_5to6, idx_reroll, idx_lv0_m6, idx_other]

    # 2. _check_trigger 必须绕过 q_gap=0.51 > 0.40，返回 "lv0_must6_offer"
    fake_feat = {"cond_actions": np.zeros((len(acts), 80), dtype=np.float32)}
    trig, reason = searcher._check_trigger(snap, acts, fake_feat, q, 0.45, distinct)
    assert trig is True and reason == "lv0_must6_offer"

    # 3. _select_candidates 必须保送 idx_lv0_m6，即使 gap=1.15 > max_candidate_q_gap=0.5 且 rank=3 > top_k=2
    cands = searcher._select_candidates(q, distinct, top_k=2, forced_indices=found)
    assert idx_5to6 == cands[0]
    assert idx_lv0_m6 in cands, f"Lv0 must6 idx={idx_lv0_m6} missing from candidates {cands}"

    # 4. 完整 decide() 端到端验证
    dec = searcher.decide(snap, acts, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE)
    assert dec.search_triggered is True
    assert dec.trigger_reason == "lv0_must6_offer"
    assert idx_lv0_m6 in dec.candidate_indices
    assert dec.base_action_index == idx_5to6

    # 5. 仍严格遵守 min_floor..max_floor（F18 在 f19_20 预设下不得触发）
    snap_f18 = replace(snap, core=replace(snap.core, floor=18))
    trig_18, reason_18 = searcher._check_trigger(snap_f18, acts, fake_feat, q, 0.45, distinct)
    assert trig_18 is False and reason_18 == "floor_filtered:18"

    # 6. 关闭 force_include_lv0_must6 后，大 Q 差 (0.51 > 0.40) 不触发，且 _select_candidates 剪掉 idx_lv0_m6
    cfg_off = replace(cfg_fast, force_include_lv0_must6=False)
    s_off = OnlineZGatedSearcher(mock_pol, backend, cfg_off)
    trig_off, reason_off = s_off._check_trigger(snap, acts, fake_feat, q, 0.45, distinct)
    assert trig_off is False and reason_off.startswith("q_gap_wide:")
    cands_off = s_off._select_candidates(q, distinct, top_k=2)
    assert idx_lv0_m6 not in cands_off

    # 通过 SearchTriggerConfig(force_include_lv0_must6=False) 关闭同样生效
    cfg_off2 = replace(cfg_fast, trigger=replace(cfg_fast.trigger, force_include_lv0_must6=False))
    s_off2 = OnlineZGatedSearcher(mock_pol, backend, cfg_off2)
    trig_off2, _ = s_off2._check_trigger(snap, acts, fake_feat, q, 0.45, distinct)
    assert trig_off2 is False


def test_event_removed_from_default_phases_and_explicit_override_allowed(world_and_guide):
    """验证 EVENT 已从默认配置与全部预设中移除，但显式覆盖传入 EVENT 仍允许触发。"""
    world, guide, setup = world_and_guide
    rules = world.config.rules
    budget = ModifierBudget(5, 15)

    assert SearchTriggerConfig().enabled_phases == ("PAGE", "ENHANCE_PAGE", "SHOP")
    assert "EVENT" not in SearchTriggerConfig().enabled_phases
    for pname in SEARCH_PRESETS:
        cfg = make_search_preset(pname)
        assert cfg.trigger.enabled_phases == ("PAGE", "ENHANCE_PAGE", "SHOP")
        assert "EVENT" not in cfg.trigger.enabled_phases

    # 从真实对局推进到一个 EVENT 状态
    ep = None
    for s in range(20):
        cand_ep = make_fast_joint_episode(guide.pools, seed=DEV_SEED + 300 + s, setup=setup)
        while not cand_ep.done:
            if cand_ep.state.core.phase == "EVENT" and len(cand_ep.actions) >= 2:
                ep = cand_ep
                break
            cand_ep.step(cand_ep.actions[0])
        if ep is not None:
            break
    assert ep is not None, "Expected to encounter an EVENT state"

    snap = PublicStateSnapshot.from_joint_root(ep.state)
    q = np.zeros(len(ep.actions), dtype=np.float32)  # q_gap = 0
    mock_pol = _MockPolicy(q)
    backend = PythonPublicRolloutBackend(config=world.config)

    # 默认配置不搜 EVENT
    cfg_def = OnlineSearchConfig(
        rollout_particles=2,
        two_stage=False,
        max_rollout_steps=1,
        budget_ms=5000.0,
        trigger=SearchTriggerConfig(min_floor=1, max_floor=20, max_q_gap=None),
    )
    dec_def = OnlineZGatedSearcher(mock_pol, backend, cfg_def).decide(
        snap, ep.actions, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE
    )
    assert dec_def.search_triggered is False
    assert dec_def.trigger_reason == "phase_filtered:EVENT"

    # 显式传入 EVENT 仍可触发
    cfg_ev = replace(
        cfg_def,
        trigger=replace(cfg_def.trigger, enabled_phases=("PAGE", "ENHANCE_PAGE", "SHOP", "EVENT")),
    )
    dec_ev = OnlineZGatedSearcher(mock_pol, backend, cfg_ev).decide(
        snap, ep.actions, rules, budget, DEFAULT_UNIVERSAL_OBJECTIVE
    )
    assert dec_ev.search_triggered is True


def test_afk_f19_20_2000ms_preset_cli_and_must6_bucket_summary():
    """验证 afk_f19_20_2000ms 预设全参数、eval CLI 自动读取 SEARCH_PRESETS 与 must6 分桶报表。"""
    assert SEARCH_PRESETS == (
        "f18_20_hybrid_500ms",
        "f19_20_hybrid_500ms",
        "afk_f19_20_2000ms",
        "v4_tiny_500ms",
        "v4_tiny_2ply_500ms",
        "v4_tiny_2ply_afk_2000ms",
    )

    afk = make_search_preset("afk_f19_20_2000ms")
    assert afk.budget_ms == 2000.0
    assert afk.safety_margin_ms == 40.0
    assert afk.allow_timeout_override is False
    assert afk.force_include_lv0_must6 is True
    assert afk.trigger.force_include_lv0_must6 is True
    assert afk.trigger.min_floor == 19 and afk.trigger.max_floor == 20
    assert afk.trigger.enabled_phases == ("PAGE", "ENHANCE_PAGE", "SHOP")
    assert afk.floor_schedule == ((19, 19, 3, 32, 32), (20, 20, 3, 32, 64))
    assert afk.trigger.max_q_gap_by_phase == {
        "PAGE": 0.45,
        "SHOP": 0.22,
        "ENHANCE_PAGE": 0.85,
    }
    assert afk.trigger.trigger_on_fatal_slot is True
    assert afk.zgate.z_g_thresh == 1.65
    assert afk.zgate.min_dg == 0.06
    assert afk.zgate.z_r_thresh == 2.0
    assert afk.zgate.min_dr == 2.5
    assert afk.zgate.se_g_floor == 0.04
    assert afk.zgate.se_r_floor == 1.0
    assert afk.zgate.require_stage2_nonneg is True

    # 校验 CLI parser 自动承接 SEARCH_PRESETS，且不覆盖 preset 默认 budget_ms/safety_margin_ms
    parser = build_arg_parser()
    ns = parser.parse_args(["--preset", "afk_f19_20_2000ms"])
    assert ns.preset == "afk_f19_20_2000ms"
    assert ns.budget_ms is None and ns.safety_margin_ms is None
    assert ns.phases == ["PAGE", "ENHANCE_PAGE", "SHOP"]

    # 校验 must6 分桶统计与 Markdown 表格
    def _ev(all_m6: bool, unlocked: int, total: int = 8):
        return SimpleNamespace(
            mod_all_must6=all_m6,
            mod_must6_unlocked=unlocked,
            raw_must6_total=total,
        )

    base_evs = [_ev(True, 8), _ev(False, 8), _ev(False, 7), _ev(False, 6)]
    search_evs = [_ev(True, 8), _ev(True, 8), _ev(True, 8), _ev(False, 7)]
    mb = summarize_must6_buckets(base_evs, search_evs)
    assert mb["games"] == 4
    assert mb["buckets"]["all_maxed"]["base_count"] == 1
    assert mb["buckets"]["all_maxed"]["search_count"] == 3
    assert mb["buckets"]["all_maxed"]["delta_count"] == 2
    assert mb["buckets"]["missing_1_unlock"]["base_count"] == 1
    assert mb["buckets"]["missing_1_unlock"]["search_count"] == 1
    assert mb["buckets"]["missing_2plus_unlock"]["base_count"] == 1
    assert mb["buckets"]["missing_2plus_unlock"]["search_count"] == 0
    assert mb["must6_flips"] == {"L_to_W": 2, "W_to_L": 0}
    assert mb["unlock_flips"] == {"L_to_W": 1, "W_to_L": 0}
    assert mb["transitions"]["missing_1_unlock->all_maxed"] == 1
    assert mb["transitions"]["missing_2plus_unlock->missing_1_unlock"] == 1
    assert mb["by_must6_total"]["8"]["games"] == 4
    assert mb["by_must6_total"]["8"]["delta_all_must6_rate"] == 0.5

    tbl = format_must6_bucket_table(
        [("light_dust_guide", "afk_f19_20_2000ms", {"mode": "pot5_note15", "games": 4, "must6_buckets": mb})]
    )
    assert "afk_f19_20_2000ms" in tbl
    assert "AllMax6" in tbl
    assert "2/0" in tbl


@pytest.mark.skipif(not RSI_V2_NPZ.is_file(), reason="Exported RSI v2 npz not present")
def test_eval_paired_v31_reports_must6_buckets_and_zero_event_triggers(world_and_guide):
    """端到端 2 局 DEV 种子配对测试：确认 eval_online_search 报告 must6_buckets 且 EVENT 触发为 0。"""
    world, _guide, _setup = world_and_guide
    rules = world.config.rules
    policy = BatchedNumpyPolicy.load(RSI_V2_NPZ, pretranspose=True)
    _kind, backend = resolve_backend("auto", world.config, num_threads=2)
    try:
        tasks = build_eval_suites(2, DEV_SEED + 100, rules)["light_dust_guide"]
        cfg = make_search_preset("f19_20_hybrid_500ms", num_threads=2)
        res = evaluate_paired_search_vs_base(
            policy, backend, cfg, tasks, (5, 15), rules, DEV_SEED + 100
        )
        assert "must6_buckets" in res
        assert sum(b["search_count"] for b in res["must6_buckets"]["buckets"].values()) == 2
        assert res["audit"]["enabled_phases"] == ["PAGE", "ENHANCE_PAGE", "SHOP"]
        assert res["audit"]["force_include_lv0_must6"] is True
        ev_stats = res["telemetry"]["by_phase"].get("EVENT", {"triggered": 0})
        assert ev_stats["triggered"] == 0
    finally:
        if hasattr(backend, "close_nn"):
            backend.close_nn()
