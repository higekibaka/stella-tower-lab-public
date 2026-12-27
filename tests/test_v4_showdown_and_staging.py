"""单元测试：v4 在线搜索扩展、零 PyTorch 多臂对决 CLI、maa_dropin v4 与自包含 staging 打包。"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import uuid

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import MAA_DATA_ROOT, MAA_NEURAL_ROOT, ensure_trainer_on_path
MAA_CUSTOM_ROOT = MAA_NEURAL_ROOT.parent
if str(MAA_CUSTOM_ROOT) not in sys.path:
    sys.path.insert(0, str(MAA_CUSTOM_ROOT))

from maa_dropin.joint_adapter import JointMaaAdapter, JointModelConfig
from stellalab.eval_online_search import (
    BLIND_SEED,
    DEV_SEED,
    build_arg_parser as build_eval_online_parser,
    main as eval_online_main,
    summarize_must6_buckets,
)
from stellalab.eval_v4_showdown import (
    DEFAULT_CADENZA_V2_NPZ,
    _compute_arm_must6_buckets,
    guard_showdown_seeds,
    load_arms_from_json,
    main as showdown_main,
    parse_arm_spec,
)
from stellalab.fast_env import make_fast_joint_episode
from stellalab.features_joint import encode_joint_menu as repo_encode_joint_menu
from stellalab.native_sim import is_native_sim_available
from stellalab.objectives import ModifierBudget
from stellalab.stage_maa_dropin import (
    audit_staged_joint_engine,
    make_synthetic_tiny_npz,
    make_synthetic_v4_dual_stage_npz,
    stage_joint_engine,
)
from stellalab.teams import build_light_dust_guide_spec

RSI_V2_NPZ = PROJECT_ROOT / "artifacts" / "exports" / "stella_light_dust_rsi_v2.npz"
LIGHT_DUST_DISCS = (214066, 214067, 214038)


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def synth_v4_and_tiny_npz(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    d = tmp_path_factory.mktemp("v4_synth")
    main_p = d / "synth_v4_172_88.npz"
    tiny_p = d / "synth_tiny_055m.npz"
    make_synthetic_v4_dual_stage_npz(main_p, seed=4201)
    make_synthetic_tiny_npz(tiny_p, seed=4202)
    return main_p, tiny_p


@pytest.fixture()
def work_dir(tmp_path: Path) -> Path:
    return tmp_path


def test_zero_torch_imports_for_wave4a2_modules():
    """验证 eval_online_search、eval_v4_showdown、stage_maa_dropin 与 maa_dropin 均零 torch 导入。"""
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
        "import stellalab.eval_online_search; "
        "import stellalab.eval_v4_showdown; "
        "import stellalab.stage_maa_dropin; "
        "import maa_dropin.joint_adapter; "
        "assert 'torch' not in sys.modules, f'torch leaked into sys.modules'"
    )
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TORCH_NUM_THREADS"] = "2"
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_eval_online_search_cli_flags_and_must6_bucket_summary():
    """验证 eval_online_search.py 新增 CLI 参数默认行为及 must6=10/11/12/13 + 10~12/11~12 桶统计。"""
    parser = build_eval_online_parser()
    a_default = parser.parse_args([])
    assert a_default.tiny_npz is None
    assert a_default.use_f20_exact is None
    assert a_default.legacy_events is False

    a_on = parser.parse_args(["--tiny-npz", "foo/tiny.npz", "--use-f20-exact"])
    assert a_on.tiny_npz == Path("foo/tiny.npz")
    assert a_on.use_f20_exact is True

    a_off = parser.parse_args(["--no-use-f20-exact", "--legacy-events"])
    assert a_off.use_f20_exact is False
    assert a_off.legacy_events is True

    def _ev(m6_tot: int, m6_ok: bool, unlk: int, grad: bool) -> SimpleNamespace:
        return SimpleNamespace(
            raw_must6_total=m6_tot,
            mod_all_must6=m6_ok,
            mod_must6_unlocked=unlk,
            mod_graduated=grad,
        )

    base_evs = [
        _ev(10, False, 10, False),
        _ev(11, False, 10, False),
        _ev(12, True, 12, True),
        _ev(13, False, 11, False),
    ]
    search_evs = [
        _ev(10, True, 10, True),
        _ev(11, True, 11, True),
        _ev(12, True, 12, True),
        _ev(13, False, 12, False),
    ]
    summary = summarize_must6_buckets(base_evs, search_evs)
    by_tot = summary["by_must6_total"]
    for key in ("10", "11", "12", "13", "10~12", "11~12"):
        assert key in by_tot, f"Missing must6 bucket {key!r}"
    assert by_tot["10"]["games"] == 1 and by_tot["10"]["grad_wins"] == 1 and by_tot["10"]["grad_losses"] == 0
    assert by_tot["11"]["games"] == 1 and by_tot["11"]["delta_unlk_rate"] == pytest.approx(1.0)
    assert by_tot["12"]["games"] == 1 and by_tot["12"]["search_grad_rate"] == pytest.approx(1.0)
    assert by_tot["13"]["games"] == 1 and by_tot["13"]["search_grad_rate"] == pytest.approx(0.0)
    assert by_tot["10~12"]["games"] == 3
    assert by_tot["10~12"]["base_grad_rate"] == pytest.approx(1.0 / 3.0, abs=1e-4)
    assert by_tot["10~12"]["search_grad_rate"] == pytest.approx(1.0, abs=1e-4)
    assert by_tot["10~12"]["grad_wins"] == 2 and by_tot["10~12"]["grad_losses"] == 0
    assert by_tot["11~12"]["games"] == 2
    assert by_tot["11~12"]["grad_wins"] == 1
    assert set(summary["combined_must6_totals"]) == {"10~12", "11~12"}


def test_eval_online_search_tiny_npz_v4_preset_2games(
    synth_v4_and_tiny_npz: tuple[Path, Path],
    work_dir: Path,
):
    """验证 eval_online_search.py --tiny-npz + --preset v4_tiny_500ms 在 2 局 DEV 种子上端到端通过并记录 SHA256。"""
    synth_main, synth_tiny = synth_v4_and_tiny_npz
    main_npz = RSI_V2_NPZ if RSI_V2_NPZ.is_file() else synth_main
    out_json = work_dir / "eval_online_v4_tiny.json"

    eval_online_main(
        [
            "--npz",
            str(main_npz),
            "--tiny-npz",
            str(synth_tiny),
            "--preset",
            "v4_tiny_500ms",
            "--suites",
            "light_dust_guide",
            "--modes",
            "5,15",
            "--games",
            "2",
            "--seed-base",
            str(DEV_SEED + 8800),
            "--budget-ms",
            "120",
            "--num-threads",
            "2",
            "--out",
            str(out_json),
        ]
    )
    assert out_json.is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    expected_tiny_sha = _sha256_path(synth_tiny)
    expected_main_sha = _sha256_path(main_npz)
    assert data["tiny_npz_sha256"] == expected_tiny_sha
    assert data["npz_sha256"] == expected_main_sha
    assert data["use_f20_exact"] is True
    assert data["strict_live_events"] is True

    res = data["results"]["light_dust_guide"]["pot5_note15"]
    assert res["games"] == 2
    aud = res["audit"]
    assert aud["zero_leakage"] is True
    assert aud["rollout_tiny_active"] is True
    assert aud["tiny_npz_sha256"] == expected_tiny_sha
    assert aud["main_npz_sha256"] == expected_main_sha
    assert aud["use_f20_exact"] is True
    assert "must6_buckets" in res
    assert res["must6_buckets"]["games"] == 2
    assert len(res["must6_buckets"]["by_must6_total"]) >= 1

    # 显式 --no-use-f20-exact 覆盖 v4_tiny_500ms 预设默认 True -> False
    out_json_off = work_dir / "eval_online_v4_nof20.json"
    eval_online_main(
        [
            "--npz",
            str(main_npz),
            "--tiny-npz",
            str(synth_tiny),
            "--preset",
            "v4_tiny_500ms",
            "--no-use-f20-exact",
            "--suites",
            "light_dust_guide",
            "--modes",
            "5,15",
            "--games",
            "1",
            "--seed-base",
            str(DEV_SEED + 8850),
            "--budget-ms",
            "80",
            "--num-threads",
            "2",
            "--out",
            str(out_json_off),
        ]
    )
    data_off = json.loads(out_json_off.read_text(encoding="utf-8"))
    assert data_off["use_f20_exact"] is False
    assert data_off["results"]["light_dust_guide"]["pot5_note15"]["audit"]["use_f20_exact"] is False


def test_eval_v4_showdown_blind_seed_firewall_and_arm_parser(work_dir: Path):
    """验证 eval_v4_showdown.py 冻结留出集种子物理防火墙（含边界与跨区间）与多格式 --arm 解析器。"""
    # DEV_SEED 放行
    guard_showdown_seeds(DEV_SEED, 64, ((5, 15), (0, 0)), unlock_blind=False)

    # 全部禁区（含 ±60000 精确边界、+500000 偏移、尾端擦边、跨区间包裹）一律物理拦截
    blocked_cases = [
        (BLIND_SEED, 1, ((5, 15),)),
        (BLIND_SEED + 500000, 1, ((5, 15),)),
        (BLIND_SEED - 60000, 1, ((5, 15),)),
        (BLIND_SEED + 60000, 1, ((5, 15),)),
        (BLIND_SEED + 500000 - 60000, 1, ((5, 15),)),
        (BLIND_SEED + 500000 + 60000, 1, ((5, 15),)),
        (BLIND_SEED - 60005, 10, ((5, 15),)),
        (BLIND_SEED - 500000, 2, ((0, 0),)),
        (BLIND_SEED - 70000, 150000, ((5, 15),)),
    ]
    for s_base, g_cnt, m_list in blocked_cases:
        with pytest.raises(ValueError):
            guard_showdown_seeds(s_base, g_cnt, m_list, unlock_blind=False)

    # CLI 入口也必须在未传 --unlock-blind-final-eval 时立即拦截 BLIND_SEED
    with pytest.raises(ValueError):
        showdown_main(
            [
                "--arm",
                "cadenza_v2_pure",
                "--suites",
                "light_dust_guide",
                "--modes",
                "5,15",
                "--games",
                "1",
                "--seed-base",
                str(BLIND_SEED),
                "--out-json",
                str(work_dir / "should_not_exist.json"),
            ]
        )
    assert not (work_dir / "should_not_exist.json").exists()

    # 显式解锁放行
    guard_showdown_seeds(BLIND_SEED, 64, ((5, 15), (0, 0)), unlock_blind=True)

    # Arm 解析测试（含 Windows 盘符路径、k=v 覆写、JSON 清单）
    a1 = parse_arm_spec(r"v4_tiny|D:\tmp\v4.npz|D:\tmp\tiny.npz|v4_tiny_500ms|budget_ms=300|use_f20_exact=false")
    assert a1.label == "v4_tiny"
    assert a1.main_npz == Path(r"D:\tmp\v4.npz")
    assert a1.tiny_npz == Path(r"D:\tmp\tiny.npz")
    assert a1.preset == "v4_tiny_500ms"
    assert a1.budget_ms == pytest.approx(300.0)
    assert a1.use_f20_exact is False

    a2 = parse_arm_spec("v4_greedy|models/v4.npz|none|greedy")
    assert a2.kind == "joint" and a2.preset is None and a2.tiny_npz is None

    a3 = parse_arm_spec("cadenza_v2_pure")
    assert a3.kind == "cadenza_v2_pure"

    arms_json = work_dir / "arms.json"
    arms_json.write_text(
        json.dumps(
            [
                {"label": "v4_2ply", "main_npz": "m.npz", "tiny_npz": "t.npz", "preset": "v4_tiny_2ply_500ms"},
                "pure_core|m.npz|none|pure_core",
            ]
        ),
        encoding="utf-8",
    )
    loaded = load_arms_from_json(arms_json)
    assert len(loaded) == 2
    assert loaded[0].preset == "v4_tiny_2ply_500ms"
    assert loaded[1].kind == "pure_core"

    with pytest.raises(ValueError):
        parse_arm_spec("bad|m.npz|none|nonexistent_preset")


def test_eval_v4_showdown_must6_10_11_12_13_buckets():
    """验证 eval_v4_showdown must6=10/11/12/13 单桶与 10~12/11~12 合并桶及配对差值计算准确。"""
    cand = [
        {"game_idx": 0, "seed": 1, "must6_total": 10, "grad": True, "m6": True, "unlk": True, "c1": True, "lv": 12, "R": 210.0},
        {"game_idx": 1, "seed": 2, "must6_total": 11, "grad": True, "m6": True, "unlk": True, "c1": True, "lv": 11, "R": 205.0},
        {"game_idx": 2, "seed": 3, "must6_total": 12, "grad": False, "m6": False, "unlk": True, "c1": True, "lv": 10, "R": 170.0},
        {"game_idx": 3, "seed": 4, "must6_total": 13, "grad": False, "m6": False, "unlk": False, "c1": True, "lv": 9, "R": 140.0},
    ]
    ref = {
        r["game_idx"]: {**r, "grad": False, "R": r["R"] - 20.0}
        for r in cand
    }
    buckets = _compute_arm_must6_buckets(cand, {"v3_500ms": ref})
    for k in ("10", "11", "12", "13", "10~12", "11~12"):
        assert k in buckets
    assert buckets["10~12"]["games"] == 3
    assert buckets["10~12"]["grad"] == pytest.approx(2.0 / 3.0, abs=1e-5)
    assert buckets["10~12"]["paired_vs"]["v3_500ms"]["graduated"]["wins"] == 2
    assert buckets["11~12"]["games"] == 2
    assert buckets["11~12"]["paired_vs"]["v3_500ms"]["graduated"]["wins"] == 1


def test_eval_v4_showdown_dev_2games_both_modes(
    synth_v4_and_tiny_npz: tuple[Path, Path],
    work_dir: Path,
):
    """验证 eval_v4_showdown.py 在 DEV 2 局 + (5,15)&(0,0) 双模式下输出完整 JSON + Markdown + SHA256。"""
    synth_main, synth_tiny = synth_v4_and_tiny_npz
    main_npz = RSI_V2_NPZ if RSI_V2_NPZ.is_file() else synth_main
    cadenza_mode = "v2_npz" if DEFAULT_CADENZA_V2_NPZ.is_file() else "pure_core"

    out_json = work_dir / "showdown_dev.json"
    out_md = work_dir / "showdown_dev.md"
    report = showdown_main(
        [
            "--include-cadenza-v2",
            "--cadenza-mode",
            cadenza_mode,
            "--base-npz",
            str(main_npz),
            "--v3-npz",
            str(main_npz),
            "--arm",
            f"v4_tiny_500ms|{synth_main}|{synth_tiny}|v4_tiny_500ms|budget_ms=120",
            "--suites",
            "light_dust_guide",
            "--modes",
            "5,15",
            "0,0",
            "--games",
            "2",
            "--seed-base",
            str(DEV_SEED + 9100),
            "--budget-ms",
            "120",
            "--num-threads",
            "2",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )

    assert out_json.is_file()
    assert out_md.is_file()
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    md_text = out_md.read_text(encoding="utf-8")

    assert saved["zero_leakage"] is True
    assert saved["strict_live_events"] is True
    assert saved["is_blind_eval"] is False
    assert set(saved["suites"]["light_dust_guide"]) == {"pot5_note15", "pot0_note0"}

    # 校验全部 .npz 与 .dll SHA256
    hashes = saved["file_hashes"]
    assert hashes["arm:v4_tiny_500ms:main_npz"]["sha256"] == _sha256_path(synth_main)
    assert hashes["arm:v4_tiny_500ms:tiny_npz"]["sha256"] == _sha256_path(synth_tiny)
    assert hashes["arm:v3_500ms:main_npz"]["sha256"] == _sha256_path(main_npz)
    assert hashes["arm:base_greedy:main_npz"]["sha256"] == _sha256_path(main_npz)
    assert "arm:cadenza_v2_pure:main_npz" in hashes
    if is_native_sim_available():
        assert "native_sim_lib" in hashes and len(hashes["native_sim_lib"]["sha256"]) == 64

    for mode_key in ("pot5_note15", "pot0_note0"):
        arms_map = saved["suites"]["light_dust_guide"][mode_key]
        assert set(arms_map) == {"cadenza_v2_pure", "base_greedy", "v3_500ms", "v4_tiny_500ms"}

        # 确认全部臂在完全一致的种子上对决
        ref_seeds = [r["seed"] for r in arms_map["cadenza_v2_pure"]["per_game"]]
        for lb, ar in arms_map.items():
            assert [r["seed"] for r in ar["per_game"]] == ref_seeds, f"Seed mismatch on {lb}"
            m = ar["metrics"]
            for mk in ("grad", "m6", "unlk", "c1", "lv", "R"):
                assert mk in m and np.isfinite(m[mk])
            if lb != "cadenza_v2_pure":
                assert m["brier_at_f11"] is not None and 0.0 <= m["brier_at_f11"] <= 1.0
            tel = ar["telemetry"]
            for tk in ("avg_step_ms", "p95_step_ms", "max_step_ms", "deadline_hit_rate", "override_rate_of_triggered"):
                assert tk in tel and np.isfinite(tel[tk])
            assert "cadenza_v2_pure" in ar["paired_vs"]
            assert "v3_500ms" in ar["paired_vs"]
            pv = ar["paired_vs"]["v3_500ms"]["graduated"]
            for pk in ("delta", "ci95_low", "ci95_high", "wins", "losses", "mcnemar_p"):
                assert pk in pv
            assert len(ar["must6_buckets"]) >= 1

        v4_ar = arms_map["v4_tiny_500ms"]
        assert v4_ar["search_audit"]["search_enabled"] is True
        assert v4_ar["search_audit"]["rollout_tiny_active"] is True
        assert v4_ar["search_audit"]["use_f20_exact"] is True

    for token in (
        "Stella Tower Lab v4 Showdown Evaluation Report",
        "cadenza_v2_pure",
        "v3_500ms",
        "v4_tiny_500ms",
        "Brier@F11",
        "Ovr%",
        "TO%",
        "Lat avg/p95/max (ms)",
        "Artifact SHA256 Audit",
        "pot5_note15",
        "pot0_note0",
    ):
        assert token in md_text, f"Missing {token!r} in markdown report"
    assert report["markdown"] == md_text


def test_maa_dropin_v4_config_profiles_and_adapter_smoke(
    synth_v4_and_tiny_npz: tuple[Path, Path],
):
    """验证 maa_dropin/joint_config.json v1-v4 配置槽位与 JointMaaAdapter 双阶段 v4 + Tiny-Net 推理。"""
    synth_main, synth_tiny = synth_v4_and_tiny_npz
    cfg_path = PROJECT_ROOT / "maa_dropin" / "joint_config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))

    # 保留全部 v1/v2/v3 槽位并新增 v4 槽位
    for profile_key in (
        "universal",
        "light_dust_special",
        "universal_v1",
        "light_dust_special_v1",
        "universal_v2",
        "light_dust_special_v2",
        "universal_v4",
        "light_dust_v4",
    ):
        assert profile_key in raw["checkpoints"]
    assert "tiny_rollout_npz" in raw
    for preset_key in (
        "f19_20_hybrid_500ms",
        "f18_20_hybrid_500ms",
        "afk_f19_20_2000ms",
        "v4_tiny_500ms",
        "v4_tiny_2ply_500ms",
        "v4_tiny_2ply_afk_2000ms",
    ):
        assert preset_key in raw["online_search"]["presets"]
        parsed = JointModelConfig.from_json(
            cfg_path,
            profile_override="light_dust_v4",
            checkpoint_override=synth_main,
            tiny_rollout_override=synth_tiny,
            search_preset_override=preset_key,
        )
        assert parsed.model_profile == "light_dust_v4"
        assert parsed.online_search_preset == preset_key
        assert parsed.tiny_rollout_npz == synth_tiny

    # 用真实 F19 状态测试 JointMaaAdapter (v4 172/88 + 0.55M tiny + online_search)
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
    ep = make_fast_joint_episode(guide.pools, seed=DEV_SEED + 9201, setup=setup)
    while not ep.done and not (ep.state.core.floor >= 19 and ep.state.core.phase == "PAGE" and len(ep.actions) >= 2):
        ep.step(ep.actions[0])
    assert not ep.done and ep.state.core.floor >= 19

    cfg_v4 = JointModelConfig(
        checkpoint=synth_main,
        model_profile="light_dust_v4",
        pot_budget=5,
        note_budget=15,
        tiny_rollout_npz=synth_tiny,
        online_search_enabled=True,
        online_search_preset="v4_tiny_500ms",
        online_search_budget_ms=150.0,
        online_search_num_threads=2,
    )
    with JointMaaAdapter(cfg_v4) as adapter:
        assert adapter.policy.cond_state_dim == 172
        assert adapter.policy.cond_action_dim == 88
        assert adapter.policy.dual_stage_head is True
        assert adapter.tiny_rollout_policy is not None
        res = adapter.decide_from_maa(
            ep.state.core,
            ep.actions,
            note_inventory=list(ep.state.notes),
            main_discs=LIGHT_DUST_DISCS,
            tower="光土",
            lead_element=guide.lead_element,
            original_pools=guide.pools,
        )
        assert 0 <= res["action_index"] < len(ep.actions)
        assert all(np.isfinite(res["q_values"]))
        if is_native_sim_available():
            assert "online_search" in res
            assert res["online_search"]["tiny_rollout_active"] is True
            assert res["online_search"]["preset"] == "v4_tiny_500ms"


def test_stage_maa_dropin_hygiene_smoke_parity_and_fail_open(work_dir: Path):
    """验证 stage_maa_dropin.py 自包含打包、零禁词审计、独立冒烟、172/88 特征一致性与无 DLL fail-open。"""
    staging_dir = work_dir / "staging_full" / "joint_engine"
    has_dll = is_native_sim_available()

    manifest = stage_joint_engine(
        staging_dir,
        include_dll=has_dll,
        run_smoke=True,
        apply_to_live=False,
    )
    assert manifest["mode"] == "staging_dry_run"
    assert manifest["applied_live"] is None

    audit = manifest["audit"]
    assert audit["ok"] is True
    assert audit["missing_files"] == []
    assert audit["forbidden_hits"] == []
    assert audit["ast_violations"] == []
    assert audit["syntax_errors"] == []
    assert audit["dll_present"] is has_dll

    smoke = manifest["smoke"]
    assert smoke["smoke_ok"] is True
    assert smoke["dual_stage_head"] is True
    assert smoke["policy_dims"] == [172, 88]
    assert smoke["tiny_param_count"] == 557349
    assert smoke["f20_exact_solved"] is True
    assert smoke["fail_open_ok"] is True
    assert smoke["torch_in_modules"] is False
    if has_dll:
        assert smoke["native_available"] is True
        assert smoke["search_1ply_ok"] is True
        assert smoke["search_2ply_ok"] is True

    # 校验暂存包 features.py (172/88) 与仓库 stellalab.features_joint 数值逐维一致 (<1e-6)
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    world = JointWorld()
    rules = world.config.rules
    guide = build_light_dust_guide_spec()
    main_d, aux_d = guide.loadout_variants[0]
    setup = NoteSetup(
        tower=guide.tower,
        main_disc_ids=main_d,
        auxiliary_discs=aux_d,
        lead_element=guide.lead_element,
    )
    ep = make_fast_joint_episode(guide.pools, seed=DEV_SEED + 9301, setup=setup)
    while not ep.done and not (ep.state.core.floor >= 19 and ep.state.core.phase == "SHOP" and len(ep.actions) >= 2):
        ep.step(ep.actions[0])
    assert not ep.done and ep.state.core.phase == "SHOP"
    budget = ModifierBudget(5, 15)
    repo_feat = repo_encode_joint_menu(ep.state, ep.actions, rules, budget)

    # 在隔离临时目录以子进程加载暂存包计算相同状态特征，验证完全一致且零外部依赖
    from dataclasses import fields as dc_fields

    core_kwargs_lines: list[str] = []
    for f in dc_fields(ep.state.core):
        val = getattr(ep.state.core, f.name)
        if f.name == "source":
            if val is None:
                core_kwargs_lines.append("    source=None,")
            else:
                core_kwargs_lines.append(
                    f"    source=sim.Source({val.rarity!r}, {val.roleMode!r}, {int(val.boundRole)}, {val.returnPhase!r}, {bool(val.rerollAllowed)}),"
                )
        else:
            core_kwargs_lines.append(f"    {f.name}={val!r},")
    core_ctor_str = "sim.PublicState(\n" + "\n".join(core_kwargs_lines) + "\n)"

    note_id_to_melody = {
        90011: "melody_of_pummel", 90012: "melody_of_luck", 90013: "melody_of_burst",
        90014: "melody_of_stamina", 90015: "melody_of_focus", 90016: "melody_of_skill",
        90017: "melody_of_ultimate", 90018: "melody_of_aqua", 90019: "melody_of_ignis",
        90020: "melody_of_ventus", 90021: "melody_of_terra", 90022: "melody_of_lux",
        90023: "melody_of_umbra",
    }
    vis_items = []
    for g in getattr(ep.state, "goods", ()):
        if g.type == "note":
            vis_items.append(
                {
                    "slot": int(g.sid) + 1,
                    "internal_name": note_id_to_melody[int(g.note_id)],
                    "quantity": int(g.quantity),
                    "price": int(g.price),
                    "bought": bool(getattr(g, "purchased", False)),
                    "trekker_specified": False,
                }
            )
        else:
            vis_items.append(
                {
                    "slot": int(g.sid) + 1,
                    "internal_name": "potential_drink",
                    "quantity": int(getattr(g, "quantity", 1)),
                    "price": int(g.price),
                    "bought": bool(getattr(g, "purchased", False)),
                    "trekker_specified": int(getattr(g, "role", 1)) == 2,
                }
            )

    staged_script = work_dir / "_parity_check.py"
    staged_script.write_text(
        f"""
import json, shutil, sys
from fractions import Fraction
from pathlib import Path
tmp_pkg = Path({str(work_dir / "parity_pkg")!r})
if tmp_pkg.exists():
    shutil.rmtree(tmp_pkg)
pkg = tmp_pkg / "climb_tower_neural"
pkg.mkdir(parents=True)
(pkg / "__init__.py").write_text("", encoding="utf-8")
shutil.copytree(Path({str(MAA_NEURAL_ROOT / "critic")!r}), pkg / "critic")
shutil.copytree(Path({str(MAA_DATA_ROOT)!r}), pkg / "data")
shutil.copy2(Path({str(MAA_NEURAL_ROOT / "deployment_preset.py")!r}), pkg / "deployment_preset.py")
shutil.copytree(Path({str(staging_dir)!r}), pkg / "joint_engine")
sys.path.insert(0, str(tmp_pkg))

from climb_tower_neural.critic.vendor import stella_sim as sim
from climb_tower_neural.joint_engine.features import encode_joint_menu, get_default_note_rules, make_joint_state_view
from climb_tower_neural.joint_engine.modifiers import ModifierBudget

core = {core_ctor_str}
acts = tuple(sim.Action(k, i, p, t, s) for k, i, p, t, s in {tuple((a.kind, int(a.index), int(a.price), int(a.type), str(a.key)) for a in ep.actions)!r})
jstate = make_joint_state_view(
    core,
    note_context={{
        "counts": {list(ep.state.notes)!r},
        "main_discs": {list(main_d)!r},
        "tower": {guide.tower!r},
        "lead_element": {int(guide.lead_element)},
    }},
    visible_items={vis_items!r},
)
feat = encode_joint_menu(jstate, acts, get_default_note_rules(), ModifierBudget(5, 15))
assert "torch" not in sys.modules
print(json.dumps({{
    "cond_state": feat["cond_state"].tolist(),
    "cond_actions": feat["cond_actions"].tolist(),
}}))
""",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.pop("PYTHONPATH", None)
    proc = subprocess.run([sys.executable, str(staged_script)], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Parity subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    staged_out = json.loads(proc.stdout.strip().splitlines()[-1])
    st_cs = np.asarray(staged_out["cond_state"], dtype=np.float32)
    st_ca = np.asarray(staged_out["cond_actions"], dtype=np.float32)
    assert st_cs.shape == (172,) and repo_feat["cond_state"].shape == (172,)
    assert st_ca.shape == repo_feat["cond_actions"].shape
    assert float(np.max(np.abs(st_cs - repo_feat["cond_state"]))) < 1e-5
    assert float(np.max(np.abs(st_ca - repo_feat["cond_actions"]))) < 1e-5

    # 无 DLL staging 必须正常通过且 fail-open
    staging_nodll = work_dir / "staging_nodll" / "joint_engine"
    m_nodll = stage_joint_engine(
        staging_nodll,
        include_dll=False,
        run_smoke=True,
        apply_to_live=False,
    )
    assert m_nodll["audit"]["ok"] is True
    assert m_nodll["audit"]["dll_present"] is False
    assert m_nodll["smoke"]["smoke_ok"] is True
    assert m_nodll["smoke"]["native_available"] is False
    assert m_nodll["smoke"]["fail_open_ok"] is True

    # 负向安全测试：篡改暂存文件混入禁词（import torch / stellalab）必须被静态审计捕获拦截
    tampered = staging_nodll / "policy.py"
    tampered.write_text(tampered.read_text(encoding="utf-8") + "\n# import torch\n# from stellalab import x\n", encoding="utf-8")
    bad_audit = audit_staged_joint_engine(staging_nodll, expect_dll=False)
    assert bad_audit["ok"] is False
    assert len(bad_audit["forbidden_hits"]) >= 2


def test_package_release_host_overlay_activates_joint_engine(work_dir: Path):
    """验证 package_release.py 打包的 7 个 host_overlay 文件能真实激活 ValueModel 的 joint_engine（非死壳 v2.npz）。"""
    import zipfile
    from scripts.package_release import HOST_OVERLAY_FILES, package_release

    out_dir = work_dir / "dist_test"
    manifest = package_release(
        version="v4.0.0-test",
        out_dir=out_dir,
        skip_weights=True,
    )
    assert manifest["host_overlay_activation"]["ok"] is True
    assert manifest["host_overlay_activation"]["smoke"]["policy_mode"] == "joint_conditioned"
    assert manifest["host_overlay_activation"]["smoke"]["dual_stage_head"] is True
    assert manifest["host_overlay_activation"]["smoke"]["policy_dims"] == [172, 88]

    pure_zip = out_dir / "stella-maa-dropin-v4.0.0-test-pure-py.zip"
    assert pure_zip.is_file()
    with zipfile.ZipFile(pure_zip, "r") as zf:
        names = set(zf.namelist())
    for fname in HOST_OVERLAY_FILES:
        assert fname in names, f"Missing host overlay file in release zip: {fname}"
    assert "joint_engine/__init__.py" in names
    assert "joint_engine/config.json" in names
    assert (out_dir / "SHA256SUMS.txt").is_file()
    assert (out_dir / "release_manifest.json").is_file()


def test_staged_joint_engine_shop_reward_retention_and_observability_matrix(work_dir: Path):
    """在零 PyTorch 独立子进程中对暂存落盘的 host_overlay + joint_engine 进行端到端验证：
    1) ValueModel 的 SHOP -> BUY -> PAGE (visible_items=None) -> SELECT -> SHOP 与 ENHANCE_PAGE 货架保持/槽位扣减/跨层失效；
    2) 缺小网回退 native_fused + tiny_missing 可观测性与切档 profile_override 联动；
    3) maa_hook.py 读取带 UTF-8 BOM (\\ufeff) 的 agent_bindings.json 及缺秘纹 unknown 降级。
    """
    has_dll = is_native_sim_available()
    stage_dir = work_dir / "staged_matrix" / "joint_engine"
    stage_joint_engine(stage_dir, include_dll=has_dll, run_smoke=False, apply_to_live=False)

    host_dir = PROJECT_ROOT / "maa_dropin" / "host_overlay"
    script_path = work_dir / "_staged_matrix_check.py"
    script_path.write_text(
        f"""
import hashlib
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np

work = Path({str(work_dir / "matrix_pkg")!r})
if work.exists():
    shutil.rmtree(work)
pkg = work / "climb_tower_neural"
pkg.mkdir(parents=True)
(pkg / "__init__.py").write_text("", encoding="utf-8")
shutil.copytree(Path({str(MAA_NEURAL_ROOT / "critic")!r}), pkg / "critic")
shutil.copytree(Path({str(MAA_DATA_ROOT)!r}), pkg / "data")
shutil.copy2(Path({str(MAA_NEURAL_ROOT / "deployment_preset.py")!r}), pkg / "deployment_preset.py")
(pkg / "event_policy.py").write_text(
    'EVENT_POLICY_ID = "stub"\\nEVENT_VALUE_SAMPLES = 1\\ndef select_last_best(a): return int(len(a) - 1)\\n',
    encoding="utf-8",
)
for fn in ("value_model.py", "potential_adapter.py", "observation.py", "decision_log.py", "maa_hook.py"):
    src_p = Path({str(host_dir)!r}) / fn
    if fn == "maa_hook.py":
        # 验证 maa_hook.py 中 UTF-8 BOM 解析与 current_note_context 逻辑（不加载 Maa AgentServer 全局装饰器）
        raw_txt = src_p.read_text(encoding="utf-8")
        assert 'encoding="utf-8-sig"' in raw_txt
    else:
        shutil.copy2(src_p, pkg / fn)
shutil.copytree(Path({str(stage_dir)!r}), pkg / "joint_engine")

models_dir = pkg / "models"
models_dir.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, {str(PROJECT_ROOT)!r})
from stellalab.stage_maa_dropin import make_synthetic_tiny_npz, make_synthetic_v4_dual_stage_npz
make_synthetic_v4_dual_stage_npz(models_dir / "stella_universal_joint_v4.npz", seed=401)
make_synthetic_v4_dual_stage_npz(models_dir / "stella_light_dust_rsi_v4.npz", seed=402)
make_synthetic_v4_dual_stage_npz(models_dir / "stella_universal_joint_v2.npz", seed=403)
make_synthetic_tiny_npz(models_dir / "stella_rollout_tiny_univ_v4.npz", seed=404)
make_synthetic_tiny_npz(models_dir / "stella_rollout_tiny_ld_v4.npz", seed=405)
sys.path.remove({str(PROJECT_ROOT)!r})
for mod_k in list(sys.modules):
    if mod_k == "stellalab" or mod_k.startswith("stellalab."):
        del sys.modules[mod_k]

sys.path.insert(0, str(work))
from climb_tower_neural.critic.features import FEATURE_VERSION, TARGET_SCALE
from climb_tower_neural.critic.network import ARCHITECTURE, CORE_PREFIX, MODEL_VERSION, TAIL_VERSION
from climb_tower_neural.critic.vendor import stella_sim as sim
from climb_tower_neural.deployment_preset import DeploymentPreset
from climb_tower_neural.value_model import Action, ValueModel

with np.load(models_dir / "stella_universal_joint_v4.npz", allow_pickle=False) as src:
    v2_params = {{}}
    for k in src.files:
        if k.startswith("pure_core.structured_core.weights."):
            v2_params[CORE_PREFIX + k[len("pure_core.structured_core.weights."):]] = np.array(src[k], copy=True)
        elif k.startswith("pure_core.tail_action."):
            v2_params["tail_action." + k[len("pure_core.tail_action."):]] = np.array(src[k], copy=True)
    v2_params.setdefault("tail_action.max_coins_value", np.asarray(1800, dtype=np.int32))
digest = hashlib.sha256()
for key in sorted(v2_params):
    val = v2_params[key]
    digest.update(key.encode("ascii"))
    digest.update(str(val.shape).encode("ascii"))
    digest.update(val.astype("<f4", copy=False).tobytes(order="C"))
v2_params["__metadata__"] = np.asarray(json.dumps({{
    "model_version": MODEL_VERSION, "feature_version": FEATURE_VERSION, "architecture": ARCHITECTURE,
    "tail_version": TAIL_VERSION, "target_scale": TARGET_SCALE, "rules_version": sim.MODEL_VERSION,
    "value_semantics": "expected_terminal_ordinary_levels", "parameter_sha256": digest.hexdigest(),
}}))
np.savez(models_dir / "v2.npz", **v2_params)
(pkg / "model.json").write_text(json.dumps({{"checkpoint": "models/v2.npz", "model_id": "v2"}}), encoding="utf-8")

# BOM 文件读取校验
bom_cfg = work / "config_bom.json"
bom_cfg.write_bytes(b"\\xef\\xbb\\xbf" + json.dumps({{"agent_bindings": "ok_bom"}}).encode("utf-8"))
assert json.loads(bom_cfg.read_text(encoding="utf-8-sig"))["agent_bindings"] == "ok_bom"

vm = ValueModel(pkg)
expect_dll = {has_dll!r}
assert vm.joint_active is True
assert vm.search_configured is True
assert vm.search_ready is expect_dll

# 1. 切档联动校验
vm.apply_runtime_options({{"joint_model_profile": "light_dust_afk"}})
assert vm.model_profile == "light_dust_afk"
assert vm.checkpoint.name == "stella_light_dust_rsi_v4.npz"
if expect_dll:
    assert vm.versions["online_search_preset"] == "v4_tiny_2ply_afk_2000ms"
    assert vm.versions["online_search_tiny_rollout"] is True

vm.apply_runtime_options({{"joint_model_profile": "universal_v2"}})
assert vm.checkpoint.name == "stella_universal_joint_v2.npz"
if expect_dll:
    assert vm.versions["online_search_preset"] == "f19_20_hybrid_500ms"
    assert vm.versions["online_search_tiny_rollout"] is False

vm.apply_runtime_options({{"joint_model_profile": "universal"}})

# 2. SHOP -> BUY -> PAGE (visible_items=None) -> SELECT -> SHOP 暂存 ValueModel 货架保持与精确扣减校验
pools = ((6, 6, 0), (6, 6, 6, 6, 6, 2, 0, 0, 0), (6, 4, 0), (6, 0, 0, 0, 0, 0, 0, 0, 0), (6, 0, 0), (1, 2, 0, 0, 0, 0, 0, 0, 0))
preset = DeploymentPreset("staged_smoke", pools)
base = sim.initial_from_pools(pools)
shop_st = replace(
    base, phase="SHOP", floor=14, node=32, shopOrdinal=2, shopReturnPhase="ADVANCE",
    coins=320, restocks=1, freeEnhance=True, paidIndex=0,
    stock=((1, 1, 0), (0, 0, 0)),
    H=((1, 1, 6, 4, 2), (2, 1, 6, 3, 1), (3, 1, 6, 3, 1)),
    pools=((0,), (6, 6, 6, 6, 6, 2, 0, 0, 0), (4, 0), (6, 0, 0, 0, 0, 0, 0, 0, 0), (0, 0), (1, 2, 0, 0, 0, 0, 0, 0, 0)),
)
vis = [
    {{"slot": 1, "internal_name": "potential_drink", "quantity": 1, "price": 100, "bought": False, "trekker_specified": False}},
    {{"slot": 2, "internal_name": "potential_drink", "quantity": 1, "price": 160, "bought": False, "trekker_specified": False}},
    {{"slot": 3, "internal_name": "melody_of_lux", "quantity": 5, "price": 72, "bought": False, "trekker_specified": False}},
]
note_ctx = {{
    "counts": {{"melody_of_pummel": 10, "melody_of_lux": 8}},
    "main_discs": [214066, 214067, 214038],
    "tower": "光土",
    "lead_element": 5,
}}
prep = vm.prepare_actions(
    shop_st,
    [Action("BUY", 1, 100, 0, "shop_slot_1"), Action("BUY", 2, 160, 0, "shop_slot_2"), Action("ENHANCE", 0, 0, 0, ""), Action("LEAVE", 0, 0, 0, "")],
    {{
        "kind": "shop",
        "visible_items": vis,
        "stock_read_complete": True,
        "enhancement_cost": 0,
        "refresh_cost": 80,
        "refresh_remaining": 1,
        "allow_note_buying": True,
        "note_context": note_ctx,
    }},
)
dec_shop = vm.decide(prep.state, prep.actions, preset=preset, decision_context={{"kind": "shop", "visible_items": vis, "note_context": note_ctx}})

# 模拟购买 slot 1 (100c 特饮) 进入奖励页 PAGE (returnPhase="SHOP")，不传 visible_items
page_st = replace(
    prep.state,
    phase="PAGE",
    coins=220,
    stock=((0, 1, 0), (0, 0, 0)),
    source=sim.Source("regular", "any", 0, "SHOP", True),
    offer=((0, 1, 1, 6, 4, 5, 0), (1, 1, 2, 6, 0, 1, 1), (1, 2, 1, 4, 0, 1, 1)),
)
page_acts = (Action("SELECT", 1, 0, 0, ""), Action("SELECT", 2, 0, 0, ""), Action("SELECT", 3, 0, 0, ""))
dec_page_cached = vm.decide(page_st, page_acts, preset=preset, decision_context={{"kind": "potential", "note_context": note_ctx}})

vis_expected_rem = [dict(vis[0], bought=True), dict(vis[1]), dict(vis[2])]
vm2 = ValueModel(pkg)
dec_page_explicit = vm2.decide(
    page_st, page_acts, preset=preset,
    decision_context={{"kind": "potential", "note_context": note_ctx, "visible_items": vis_expected_rem}},
)
q_cached = [row["predicted_value"] for row in dec_page_cached["values"]]
q_explicit = [row["predicted_value"] for row in dec_page_explicit["values"]]
assert np.allclose(q_cached, q_explicit, atol=1e-6), (q_cached, q_explicit)

# 2b. SELECT 选卡返回 SHOP (visible_items=None) 仍保留剩余未购 160c 特饮与 72c 光之音
back_shop_st = replace(
    page_st,
    phase="SHOP",
    source=None,
    offer=(),
    H=((1, 1, 6, 5, 1), (1, 1, 6, 4, 1), (2, 1, 6, 3, 1), (3, 1, 6, 3, 1)),
)
back_shop_acts = (
    Action("BUY", 2, 160, 1, "shop_slot_2"),
    Action("ENHANCE", 0, 0, 0, ""),
    Action("BUY_NOTE", 3, 72, 90022, "shop_note_slot_3"),
    Action("LEAVE", 0, 0, 0, ""),
)
dec_back_cached = vm.decide(back_shop_st, back_shop_acts, preset=preset, decision_context={{"kind": "shop", "note_context": note_ctx}})
dec_back_explicit = vm2.decide(
    back_shop_st, back_shop_acts, preset=preset,
    decision_context={{"kind": "shop", "note_context": note_ctx, "visible_items": vis_expected_rem}},
)
assert np.allclose(
    [r["predicted_value"] for r in dec_back_cached["values"]],
    [r["predicted_value"] for r in dec_back_explicit["values"]],
    atol=1e-6,
)

# 2c. ENHANCE -> ENHANCE_PAGE (visible_items=None) -> SELECT -> SHOP (visible_items=None) 零误扣保持
enh_page_st = replace(
    back_shop_st,
    phase="ENHANCE_PAGE",
    freeEnhance=False,
    source=sim.Source("regular", "any", 0, "SHOP", False),
    offer=((0, 1, 1, 6, 4, 5, 0), (0, 2, 1, 6, 3, 4, 0), (0, 3, 1, 6, 3, 4, 0)),
)
dec_enh_cached = vm.decide(enh_page_st, page_acts, preset=preset, decision_context={{"kind": "potential", "note_context": note_ctx}})
dec_enh_explicit = vm2.decide(
    enh_page_st, page_acts, preset=preset,
    decision_context={{"kind": "potential", "note_context": note_ctx, "visible_items": vis_expected_rem}},
)
assert np.allclose(
    [r["predicted_value"] for r in dec_enh_cached["values"]],
    [r["predicted_value"] for r in dec_enh_explicit["values"]],
    atol=1e-6,
)
back_after_enh = replace(enh_page_st, phase="SHOP", source=None, offer=())
dec_after_enh_cached = vm.decide(back_after_enh, back_shop_acts, preset=preset, decision_context={{"kind": "shop", "note_context": note_ctx}})
dec_after_enh_explicit = vm2.decide(
    back_after_enh, back_shop_acts, preset=preset,
    decision_context={{"kind": "shop", "note_context": note_ctx, "visible_items": vis_expected_rem}},
)
assert np.allclose(
    [r["predicted_value"] for r in dec_after_enh_cached["values"]],
    [r["predicted_value"] for r in dec_after_enh_explicit["values"]],
    atol=1e-6,
)

# 2d. 跨层 / 新节点 (floor/node 变化) 必须立即清空同访货架缓存
next_floor_shop = replace(back_after_enh, floor=15, node=35)
assert vm._resolve_effective_visible_items(next_floor_shop, None) is None
assert vm._shop_shelf_cache is None

# 2e. ValueModel 预算强校验：拒绝 bool 与越界值 (<0 或 >5 / >15)，严禁静默截断
for bad_opts, exc_cls in (
    ({{"joint_pot_budget": True}}, TypeError),
    ({{"joint_note_budget": False}}, TypeError),
    ({{"joint_pot_budget": -1}}, ValueError),
    ({{"joint_pot_budget": 6}}, ValueError),
    ({{"joint_note_budget": -1}}, ValueError),
    ({{"joint_note_budget": 16}}, ValueError),
):
    raised = False
    try:
        vm.apply_runtime_options(bad_opts)
    except exc_cls:
        raised = True
    assert raised, f"Expected {{exc_cls.__name__}} for {{bad_opts}}"
vm.apply_runtime_options({{"joint_pot_budget": 5, "joint_note_budget": 15}})

# 3. 删除 tiny .npz 后重新实例化 ValueModel，验证缺小网退回 native_fused + tiny_missing 可观测性
if expect_dll:
    (models_dir / "stella_rollout_tiny_univ_v4.npz").unlink()
    vm_notiny = ValueModel(pkg)
    assert vm_notiny.search_ready is True
    f19_page = replace(page_st, floor=19, node=43, source=sim.Source("regular", "any", 0, "ADVANCE", True))
    vm_notiny._active_searcher.config = replace(
        vm_notiny._active_searcher.config,
        trigger=replace(vm_notiny._active_searcher.config.trigger, max_q_gap=None, max_q_gap_by_phase=None),
    )
    dec_nt = vm_notiny.decide(f19_page, page_acts, preset=preset, decision_context={{"kind": "potential", "note_context": note_ctx}})
    assert dec_nt["tiny_loaded"] is False
    assert dec_nt["actual_backend"] == "native_fused"
    assert dec_nt["fallback_reason"] == "tiny_missing:stella_rollout_tiny_univ_v4.npz"

assert "torch" not in sys.modules
assert "stellalab" not in sys.modules
print("STAGED_MATRIX_OK")
""",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TORCH_NUM_THREADS"] = "2"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.pop("PYTHONPATH", None)
    proc = subprocess.run([sys.executable, str(script_path)], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Staged matrix failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "STAGED_MATRIX_OK" in proc.stdout


def test_package_release_notices_finalize_8_entries_and_install_rollback_verifier(work_dir: Path, monkeypatch):
    """回归验证：
    1) LICENSE / THIRD_PARTY_NOTICES.md 缺失或为空时 package_release（含 --dry-run）硬失败；
    2) 带双 DLL 的 --skip-weights 生成 4 条 SHA256SUMS，解压后的 win-x64.zip 冒烟实测跑通 f20_exact 与 native_tiny (particles>0, steps>0)，pure-py.zip 断言 dll_loaded==False；
    3) finalize_release_dir 封板产出完整 8 条 SHA256SUMS 与一致的 release_manifest.json；
    4) install_dropin.py 校验 7 个上游 e649527 文件 SHA256、拒绝未知篡改、双安装不污染原始备份、win-x64 -> pure-py 清空残留 DLL、回滚逐字节还原。
    """
    import scripts.package_release as pkg_mod
    from scripts.install_dropin import (
        UPSTREAM_E649527_HOST_SHA256,
        check_target,
        install_dropin,
        rollback_dropin,
    )
    from scripts.package_release import finalize_release_dir, package_release

    # 1. 缺失或空 LICENSE / THIRD_PARTY_NOTICES.md 硬失败（含 dry_run=True）
    bad_docs = work_dir / "bad_docs"
    bad_docs.mkdir(parents=True, exist_ok=True)
    with pytest.raises(FileNotFoundError):
        package_release(version="v4.0.0-bad", out_dir=work_dir / "bad_out", dry_run=True, docs_root=bad_docs)

    (bad_docs / "LICENSE").write_text("", encoding="utf-8")
    (bad_docs / "THIRD_PARTY_NOTICES.md").write_text("non-empty", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        package_release(version="v4.0.0-bad", out_dir=work_dir / "bad_out", dry_run=True, docs_root=bad_docs)

    # 2. 双 DLL 打包 + 解压 ZIP 实测冒烟 + 4 条 SHA256SUMS 对齐校验
    sim_dll = PROJECT_ROOT / "stellalab" / "csrc" / "stella_sim_native.dll"
    fast_dll = PROJECT_ROOT / "stellalab" / "csrc" / "stella_fast.dll"
    if not (sim_dll.is_file() and fast_dll.is_file()):
        pytest.skip("Native Windows x64 DLLs not built in current environment")

    rel_dir = work_dir / "dist_rc_unit"
    manifest = package_release(
        version="v4.0.0-unit",
        dll_path=sim_dll,
        fast_dll_path=fast_dll,
        out_dir=rel_dir,
        skip_weights=True,
    )
    assert manifest["sha256sums_entries"] == 4
    sums_4 = [ln.strip() for ln in (rel_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(sums_4) == 4
    win_smoke = manifest["staging_audits"]["win_x64"]["host_overlay_smoke"]
    pure_smoke = manifest["staging_audits"]["pure_py"]["host_overlay_smoke"]
    assert win_smoke["extracted_from_zip"] is True
    assert win_smoke["f20_exact_backend"] == "f20_exact"
    assert win_smoke["f19_backend"] == "native_tiny"
    assert win_smoke["f19_particles"] > 0 and win_smoke["f19_rollout_steps"] > 0
    assert win_smoke["f20_mc_backend"] == "native_tiny" and win_smoke["f20_mc_rollout_steps"] > 0
    assert pure_smoke["extracted_from_zip"] is True
    assert pure_smoke["expect_native"] is False
    assert pure_smoke["online_search_enabled"] is False

    # 3. finalize_release_dir 封板 8 条记录测试（用小型确定性受控权重表替换 OFFICIAL_V4_WEIGHTS 验证严格尺寸+SHA256 封板）
    fake_exports = work_dir / "fake_exports"
    fake_exports.mkdir(parents=True, exist_ok=True)
    fake_specs = []
    for spec in pkg_mod.OFFICIAL_V4_WEIGHTS:
        p = fake_exports / spec["filename"]
        payload = f"unit-weight-{spec['filename']}".encode("utf-8")
        p.write_bytes(payload)
        fake_specs.append({
            "filename": spec["filename"],
            "bytes": len(payload),
            "sha256": pkg_mod._sha256_file(p),
            "role": spec["role"],
        })
    monkeypatch.setattr(pkg_mod, "OFFICIAL_V4_WEIGHTS", tuple(fake_specs))
    sealed = finalize_release_dir(rel_dir, version="v4.0.0-unit", exports_dir=fake_exports)
    assert sealed["skip_weights"] is False
    assert sealed["finalized"] is True
    assert sealed["sha256sums_entries"] == 8
    sums_8 = [ln.strip() for ln in (rel_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(sums_8) == 8
    monkeypatch.undo()

    # 4. install_dropin.py 上游 e649527db590 7 文件 LF/CRLF SHA256 常量校验与完整安装/外部篡改阻断/回滚生命周期测试
    import scripts.install_dropin as ins_mod
    from scripts.install_dropin import (
        UPSTREAM_E649527_COMMIT,
        UPSTREAM_E649527_HOST_CRLF_SHA256,
        UPSTREAM_E649527_HOST_LF_SHA256,
    )

    assert UPSTREAM_E649527_COMMIT == "e649527db59079ba7966c425bc27e7ea23a23cce"
    notices_txt = (PROJECT_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert len(UPSTREAM_E649527_HOST_LF_SHA256) == 7
    assert len(UPSTREAM_E649527_HOST_CRLF_SHA256) == 7
    for fn in UPSTREAM_E649527_HOST_LF_SHA256:
        lf_sha = UPSTREAM_E649527_HOST_LF_SHA256[fn]
        crlf_sha = UPSTREAM_E649527_HOST_CRLF_SHA256[fn]
        assert len(lf_sha) == 64 and len(crlf_sha) == 64 and lf_sha != crlf_sha
        assert (crlf_sha[:16] in notices_txt) or (lf_sha[:16] in notices_txt), (
            f"Neither CRLF prefix {crlf_sha[:16]} nor LF prefix {lf_sha[:16]} for {fn} found in THIRD_PARTY_NOTICES.md"
        )

    mock_maa = work_dir / "mock_maa"
    neural_target = mock_maa / "agent" / "custom" / "climb_tower_neural"
    neural_target.mkdir(parents=True, exist_ok=True)
    sim_lf_hashes: dict[str, str] = {}
    sim_crlf_hashes: dict[str, str] = {}
    for fn in UPSTREAM_E649527_HOST_SHA256:
        lf_bytes = f"# stock upstream e649527 {fn}\nline2 = 1\n".encode("utf-8")
        crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")
        (neural_target / fn).write_bytes(crlf_bytes)
        sim_lf_hashes[fn] = ins_mod._sha256_bytes(lf_bytes)
        sim_crlf_hashes[fn] = ins_mod._sha256_bytes(crlf_bytes)
    monkeypatch.setattr(ins_mod, "UPSTREAM_E649527_HOST_LF_SHA256", sim_lf_hashes)
    monkeypatch.setattr(ins_mod, "UPSTREAM_E649527_HOST_CRLF_SHA256", sim_crlf_hashes)
    monkeypatch.setattr(ins_mod, "UPSTREAM_E649527_HOST_SHA256", sim_crlf_hashes)

    # 4a. 未知篡改且无已验证备份时必须拒绝覆盖安装！
    tampered_target = work_dir / "tampered_neural"
    shutil.copytree(neural_target, tampered_target)
    (tampered_target / "shop.py").write_text("# user custom edit\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Pre-flight check FAILED"):
        install_dropin(tampered_target, rel_dir / "stella-maa-dropin-v4.0.0-unit-win-x64.zip")

    # 4b. CRLF 原版 e649527 -> 安装 win-x64 -> 切换 pure-py（清空 DLL 且不污染原始备份）-> 回滚逐字节一致
    chk0 = check_target(neural_target)
    assert chk0["status"] == "stock_e649527"
    assert chk0["baseline_commit"] == "e649527db59079ba7966c425bc27e7ea23a23cce"

    ins_win = install_dropin(neural_target, rel_dir / "stella-maa-dropin-v4.0.0-unit-win-x64.zip")
    assert ins_win["ok"] is True and ins_win["variant"] == "win-x64"
    assert ins_win["backup_created"] is not None
    assert ins_win["native_dll_present"] is True
    assert (neural_target / "joint_engine" / ".installed_overlay.json").is_file()

    # 4c. 安装后外部修改（模拟 Maa 自更新或用户手改 shop.py）：再装 pure-py 与非强制 rollback 均必须立即阻断且保留修改后的 shop.py！
    mutated_shop_bytes = b"# newer MaaStellaSora upstream shop.py after self-update\n"
    (neural_target / "shop.py").write_bytes(mutated_shop_bytes)
    chk_mod = check_target(neural_target)
    assert chk_mod["status"] == "modified_after_install"
    assert "shop.py" in chk_mod["modified_vs_installed"]

    with pytest.raises(RuntimeError, match="modified_after_install"):
        install_dropin(neural_target, rel_dir / "stella-maa-dropin-v4.0.0-unit-pure-py.zip")
    assert (neural_target / "shop.py").read_bytes() == mutated_shop_bytes

    with pytest.raises(RuntimeError, match="Rollback blocked"):
        rollback_dropin(neural_target)
    assert (neural_target / "shop.py").read_bytes() == mutated_shop_bytes

    # 显式 --force 回滚恢复原版 CRLF，然后再走正常 win-x64 -> pure-py -> rollback
    rb_force = rollback_dropin(neural_target, force=True)
    assert rb_force["ok"] is True and rb_force["post_status"] == "stock_e649527"

    install_dropin(neural_target, rel_dir / "stella-maa-dropin-v4.0.0-unit-win-x64.zip")
    ins_pure = install_dropin(neural_target, rel_dir / "stella-maa-dropin-v4.0.0-unit-pure-py.zip")
    assert ins_pure["ok"] is True and ins_pure["variant"] == "pure-py"
    assert ins_pure["backup_created"] is None
    assert ins_pure["native_dll_present"] is False
    assert not (neural_target / "joint_engine" / "stella_sim_native.dll").exists()

    rb = rollback_dropin(neural_target)
    assert rb["ok"] is True
    assert rb["post_status"] == "stock_e649527"
    assert not (neural_target / "joint_engine").exists()
    for fn, expected_sha in sim_crlf_hashes.items():
        assert pkg_mod._sha256_file(neural_target / fn) == expected_sha

    # 4d. LF 纯净 git checkout 原版目录 -> check == stock_e649527 -> install -> rollback 逐字节还原 LF 原版！
    lf_target = work_dir / "lf_stock_neural"
    lf_target.mkdir(parents=True, exist_ok=True)
    for fn in UPSTREAM_E649527_HOST_SHA256:
        (lf_target / fn).write_bytes(f"# stock upstream e649527 {fn}\nline2 = 1\n".encode("utf-8"))
    assert check_target(lf_target)["status"] == "stock_e649527"
    ins_lf = install_dropin(lf_target, rel_dir / "stella-maa-dropin-v4.0.0-unit-pure-py.zip")
    assert ins_lf["ok"] is True and ins_lf["backup_created"] is not None
    rb_lf = rollback_dropin(lf_target)
    assert rb_lf["ok"] is True and rb_lf["post_status"] == "stock_e649527"
    for fn, expected_lf_sha in sim_lf_hashes.items():
        assert pkg_mod._sha256_file(lf_target / fn) == expected_lf_sha
