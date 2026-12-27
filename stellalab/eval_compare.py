"""独立未见种子配对对比评测器（纯 NumPy 推理，验证 Cadenza-II vs 通用联合底座 vs 光尘沙特化 + 早退止损提效）。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import ensure_trainer_on_path
from stellalab.env import make_joint_episode
from stellalab.eval_baseline import CadenzaV2PurePolicy
from stellalab.export_maa import VALID_LOOKAHEAD_MODES, NumpyConditionedJointPolicy
from stellalab.objectives import (
    DEFAULT_UNIVERSAL_OBJECTIVE,
    ModifierBudget,
    evaluate_terminal_state,
)
from stellalab.presets_full import (
    draw_setup_for_element,
    load_meta_32_presets,
    preset_code_to_six_pools,
)
from stellalab.teams import build_light_dust_843_spec, build_light_dust_guide_spec


def _paired_summary(cand_vals: list[float], base_vals: list[float]) -> dict[str, float]:
    c = np.asarray(cand_vals, dtype=np.float64)
    b = np.asarray(base_vals, dtype=np.float64)
    d = c - b
    mean_d = float(d.mean())
    se_d = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
    return {
        "cand_mean": float(c.mean()),
        "base_mean": float(b.mean()),
        "delta": mean_d,
        "se": se_d,
        "ci95_low": mean_d - 1.96 * se_d,
        "ci95_high": mean_d + 1.96 * se_d,
    }


def _parse_candidate_spec(spec: str) -> tuple[str, Path, str]:
    """解析 --candidate 参数：支持 'name=path.npz' 或 'name=path.npz:lookahead_mode'。"""
    if "=" not in spec:
        raise ValueError(f"Invalid --candidate {spec!r}; expected 'name=path.npz[:lookahead_mode]'")
    name, rhs = spec.split("=", 1)
    name = name.strip()
    rhs = rhs.strip()
    if not name or not rhs:
        raise ValueError(f"Invalid --candidate {spec!r}; empty name or path")
    # 注意 Windows 盘符如 D:\... 含冒号，仅当末尾 :suffix 命中合法 lookahead_mode 时拆分
    la_mode = "off"
    if ":" in rhs:
        maybe_path, maybe_mode = rhs.rsplit(":", 1)
        if maybe_mode in VALID_LOOKAHEAD_MODES and maybe_path:
            rhs = maybe_path
            la_mode = maybe_mode
    return name, Path(rhs), la_mode


def _run_one_policy_on_tasks(
    policy,
    is_cadenza: bool,
    tasks: list[tuple[str, tuple, Any, Any]],
    mode: tuple[int, int],
    rules,
    seed_base: int,
    *,
    prefer_grad_prob_weight: float = 0.0,
    enable_lookahead: bool = False,
    lookahead_mode: str = "off",
) -> dict[str, Any]:
    budget = ModifierBudget(*mode)
    evs = []
    # 记录每局在 floor >= 11 与 floor >= 13 首次决策点的预测 p_grad，用于精确离线模拟早退止损收益！
    p_at_f11 = []
    p_at_f13 = []

    # 防烧币 / 留币 / 延迟诊断指标
    ep_total_rerolls: list[int] = []
    ep_f19_20_rerolls: list[int] = []
    ep_max_single_page_rerolls: list[int] = []
    ep_reroll_coins_spent: list[int] = []
    ep_note_coins_spent: list[int] = []
    ep_f20_shop_entry_coins: list[int] = []
    step_latencies_ms: list[float] = []
    la_used_steps = 0
    la_total_forwards = 0

    for i, (tid, pools, setup, obj_cfg) in enumerate(tasks):
        ep = make_joint_episode(pools, seed=seed_base + i, setup=setup, name=tid, group="eval")
        pf11 = None
        pf13 = None
        total_rerolls = 0
        f19_20_rerolls = 0
        cur_page_rerolls = 0
        max_page_rerolls = 0
        reroll_coins = 0
        note_coins = 0
        f20_entry_coins: int | None = None

        while not ep.done:
            core = ep.state.core
            if (
                f20_entry_coins is None
                and core.phase == "SHOP"
                and (int(core.floor) == 20 and int(core.shopOrdinal) >= 4)
            ):
                f20_entry_coins = int(core.coins)

            if len(ep.actions) == 1:
                act = ep.actions[0]
                if act.kind == "REROLL":
                    total_rerolls += 1
                    reroll_coins += int(act.price)
                    if int(core.floor) >= 19:
                        f19_20_rerolls += 1
                    cur_page_rerolls += 1
                    if cur_page_rerolls > max_page_rerolls:
                        max_page_rerolls = cur_page_rerolls
                else:
                    cur_page_rerolls = 0
                    if act.kind == "BUY_NOTE":
                        note_coins += int(act.price)
                ep.step(act)
                continue

            t_dec0 = time.perf_counter()
            if is_cadenza:
                act = policy.select_action(ep, budget=budget)
            else:
                dec = policy.decide_joint(
                    ep.state,
                    ep.actions,
                    rules,
                    pot_budget=mode[0],
                    note_budget=mode[1],
                    prefer_grad_prob_weight=prefer_grad_prob_weight,
                    enable_lookahead=enable_lookahead,
                    lookahead_mode=lookahead_mode if enable_lookahead else "off",
                    objective_cfg=obj_cfg,
                )
                act = dec["action"]
                if dec.get("lookahead_used"):
                    la_used_steps += 1
                    la_total_forwards += int(dec.get("lookahead_forwards", 0))
                fl = core.floor
                if pf11 is None and fl >= 11:
                    pf11 = dec["p_grad"]
                if pf13 is None and fl >= 13:
                    pf13 = dec["p_grad"]
            step_latencies_ms.append((time.perf_counter() - t_dec0) * 1000.0)

            if act.kind == "REROLL":
                total_rerolls += 1
                reroll_coins += int(act.price)
                if int(core.floor) >= 19:
                    f19_20_rerolls += 1
                cur_page_rerolls += 1
                if cur_page_rerolls > max_page_rerolls:
                    max_page_rerolls = cur_page_rerolls
            else:
                cur_page_rerolls = 0
                if act.kind == "BUY_NOTE":
                    note_coins += int(act.price)

            ep.step(act)

        ev = evaluate_terminal_state(
            ep.state.core.H,
            ep.state.core.pools,
            ep.state.notes,
            ep.state.setup.main_disc_ids,
            rules,
            budget,
            obj_cfg,
        )
        evs.append(ev)
        p_at_f11.append(pf11)
        p_at_f13.append(pf13)
        ep_total_rerolls.append(total_rerolls)
        ep_f19_20_rerolls.append(f19_20_rerolls)
        ep_max_single_page_rerolls.append(max_page_rerolls)
        ep_reroll_coins_spent.append(reroll_coins)
        ep_note_coins_spent.append(note_coins)
        if f20_entry_coins is not None:
            ep_f20_shop_entry_coins.append(f20_entry_coins)

    # 离线计算早退止损最优收益（假设打到 11 层耗 55% 时间，打满 20 层耗 100% 时间）
    early_reset_stats = None
    if not is_cadenza and any(x is not None for x in p_at_f11):
        grads = np.array([float(e.mod_graduated) for e in evs], dtype=np.float64)
        probs = np.array([0.5 if x is None else float(x) for x in p_at_f11], dtype=np.float64)
        base_rate = float(grads.mean())
        brier = float(np.mean((probs - grads) ** 2))
        best_thr = 0.0
        best_eff = base_rate
        best_keep = 1.0
        for thr in np.linspace(0.05, 0.70, 27):
            keep = probs >= thr
            if keep.sum() < max(5, int(0.05 * len(grads))):
                continue
            # 单位时间成本：未放弃的局耗 1.0 单位时间，11 层早退的局耗 0.55 单位时间
            avg_time = float(np.mean(np.where(keep, 1.0, 0.55)))
            grads_per_unit_time = float(grads[keep].sum() / (len(grads) * avg_time))
            if grads_per_unit_time > best_eff:
                best_eff = grads_per_unit_time
                best_thr = float(thr)
                best_keep = float(keep.mean())
        early_reset_stats = {
            "brier_at_f11": round(brier, 4),
            "no_reset_grads_per_full_run": round(base_rate, 4),
            "best_f11_threshold": round(best_thr, 3),
            "keep_ratio": round(best_keep, 4),
            "grads_per_full_run_time": round(best_eff, 4),
            "efficiency_gain_pct": round(((best_eff / max(1e-9, base_rate)) - 1.0) * 100.0, 2) if base_rate > 0 else 0.0,
        }

    lat_arr = np.asarray(step_latencies_ms, dtype=np.float64)
    diagnostics = {
        "avg_total_rerolls": round(float(np.mean(ep_total_rerolls)), 3) if ep_total_rerolls else 0.0,
        "avg_f19_20_rerolls": round(float(np.mean(ep_f19_20_rerolls)), 3) if ep_f19_20_rerolls else 0.0,
        "max_single_page_rerolls": int(max(ep_max_single_page_rerolls)) if ep_max_single_page_rerolls else 0,
        "avg_max_single_page_rerolls": (
            round(float(np.mean(ep_max_single_page_rerolls)), 3) if ep_max_single_page_rerolls else 0.0
        ),
        "avg_reroll_coins_spent": round(float(np.mean(ep_reroll_coins_spent)), 2) if ep_reroll_coins_spent else 0.0,
        "avg_f20_shop_entry_coins": (
            round(float(np.mean(ep_f20_shop_entry_coins)), 2) if ep_f20_shop_entry_coins else 0.0
        ),
        "avg_note_coins_spent": round(float(np.mean(ep_note_coins_spent)), 2) if ep_note_coins_spent else 0.0,
        "avg_step_ms": round(float(lat_arr.mean()), 3) if len(lat_arr) > 0 else 0.0,
        "p95_step_ms": round(float(np.percentile(lat_arr, 95)), 3) if len(lat_arr) > 0 else 0.0,
        "lookahead_mode": lookahead_mode if enable_lookahead else "off",
        "lookahead_used_steps": int(la_used_steps),
        "avg_lookahead_forwards": (
            round(float(la_total_forwards) / max(1, la_used_steps), 3) if la_used_steps > 0 else 0.0
        ),
    }

    return {
        "evs": evs,
        "early_reset": early_reset_stats,
        "diagnostics": diagnostics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="多模型独立同种子配对评测器（支持 v1/v2 多候选 + 1 步展开消融 + 防烧币诊断）")
    parser.add_argument("--universal-npz", type=Path, default=None, help="v1 通用联合底座 .npz")
    parser.add_argument("--special-npz", type=Path, default=None, help="v1 光尘沙特化 .npz")
    parser.add_argument("--v2-universal-npz", type=Path, default=None, help="v2 通用联合底座 .npz")
    parser.add_argument("--v2-special-npz", type=Path, default=None, help="v2 光尘沙特化 .npz")
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        help="自定义候选模型，格式 'name=path.npz' 或 'name=path.npz:lookahead_mode'，可重复传入",
    )
    parser.add_argument(
        "--ablate-lookahead",
        action="store_true",
        help="自动为 v2/自定义候选模型成对追加 1 步精确期望展开消融臂 (<name>_la)",
    )
    parser.add_argument(
        "--lookahead-mode",
        type=str,
        default="event_and_f20_shop",
        choices=sorted(VALID_LOOKAHEAD_MODES),
        help="配合 --ablate-lookahead 使用的 1 步展开模式（默认 event_and_f20_shop）",
    )
    parser.add_argument("--skip-note-heur", action="store_true", help="跳过 cadenza_v2_note_heur 以加快评测")
    parser.add_argument("--suites", nargs="*", default=None, help="可选：只运行指定测试集名称")
    parser.add_argument("--modes", nargs="*", default=None, help="可选：指定道具档位，如 '5,15' '0,0'")
    parser.add_argument("--games", type=int, default=256)
    parser.add_argument("--seed-base", type=int, default=2026880000, help="完全未见独立测试种子")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "artifacts" / "final_comparison.json")
    args = parser.parse_args()

    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    world = JointWorld()
    rules = world.config.rules
    meta32 = load_meta_32_presets()
    guide = build_light_dust_guide_spec()
    _, ym_pools = preset_code_to_six_pools("AAAAogAAAHMAAABrzbADbYbFkAgMAGyQACQA")

    # 3 个独立未见测试集
    suite_defs = {
        "meta32_all_elements": [
            (
                meta32[i % len(meta32)].team_id,
                meta32[i % len(meta32)].pools,
                draw_setup_for_element(
                    args.seed_base + 70000 + i,
                    meta32[i % len(meta32)].tower,
                    meta32[i % len(meta32)].lead_element,
                    rules,
                    disc_eet=meta32[i % len(meta32)].element_eet,
                ),
                DEFAULT_UNIVERSAL_OBJECTIVE,
            )
            for i in range(args.games)
        ],
        "light_dust_guide": [
            (
                guide.team_id,
                guide.pools,
                NoteSetup(
                    tower=guide.tower,
                    main_disc_ids=guide.loadout_variants[i % len(guide.loadout_variants)][0],
                    auxiliary_discs=guide.loadout_variants[i % len(guide.loadout_variants)][1],
                    lead_element=guide.lead_element,
                ),
                guide.objective,
            )
            for i in range(args.games)
        ],
        "light_dust_yemao_50": [
            (
                "light_dust_yemao",
                ym_pools,
                NoteSetup(
                    tower=guide.tower,
                    main_disc_ids=guide.loadout_variants[i % len(guide.loadout_variants)][0],
                    auxiliary_discs=guide.loadout_variants[i % len(guide.loadout_variants)][1],
                    lead_element=guide.lead_element,
                ),
                guide.objective,
            )
            for i in range(args.games)
        ],
    }
    if args.suites:
        selected_suites = {k: suite_defs[k] for k in args.suites if k in suite_defs}
        if not selected_suites:
            raise ValueError(f"Unknown suites={args.suites!r}; valid={list(suite_defs)}")
        suite_defs = selected_suites

    eval_modes: list[tuple[int, int]] = [(5, 15), (0, 0)]
    if args.modes:
        parsed_modes = []
        for m in args.modes:
            p_str, n_str = m.split(",", 1)
            parsed_modes.append((int(p_str.strip()), int(n_str.strip())))
        eval_modes = parsed_modes

    # 共享已加载权重缓存，避免 --ablate-lookahead 重复加载同一 .npz
    loaded_cache: dict[Path, NumpyConditionedJointPolicy] = {}

    def _load_policy(path: Path) -> NumpyConditionedJointPolicy:
        resolved = path.resolve()
        if resolved not in loaded_cache:
            loaded_cache[resolved] = NumpyConditionedJointPolicy.load(resolved)
        return loaded_cache[resolved]

    # (name, policy_obj, is_cadenza, prefer_grad_prob_weight, enable_lookahead, lookahead_mode)
    policies: list[tuple[str, Any, bool, float, bool, str]] = [
        ("cadenza_v2_pure", CadenzaV2PurePolicy(greedy_note_heuristic=False), True, 0.0, False, "off"),
    ]
    if not args.skip_note_heur:
        policies.append(
            ("cadenza_v2_note_heur", CadenzaV2PurePolicy(greedy_note_heuristic=True), True, 0.0, False, "off")
        )

    named_npz_args = [
        ("universal_joint_v1", args.universal_npz, False),
        ("light_dust_special_v1", args.special_npz, False),
        ("universal_joint_v2", args.v2_universal_npz, True),
        ("light_dust_special_v2", args.v2_special_npz, True),
    ]
    for pname, npz_path, allow_auto_ablate in named_npz_args:
        if npz_path is not None and npz_path.is_file():
            pol = _load_policy(npz_path)
            policies.append((pname, pol, False, 0.0, False, "off"))
            if args.ablate_lookahead and allow_auto_ablate and args.lookahead_mode != "off":
                policies.append((f"{pname}_la", pol, False, 0.0, True, args.lookahead_mode))

    for raw_spec in args.candidate:
        cname, cpath, cla_mode = _parse_candidate_spec(raw_spec)
        if not cpath.is_file():
            raise FileNotFoundError(f"Candidate checkpoint not found: {cpath}")
        pol = _load_policy(cpath)
        en_la = cla_mode != "off"
        policies.append((cname, pol, False, 0.0, en_la, cla_mode))
        if args.ablate_lookahead and not en_la and args.lookahead_mode != "off":
            policies.append((f"{cname}_la", pol, False, 0.0, True, args.lookahead_mode))

    if len(policies) <= (1 if args.skip_note_heur else 2):
        raise ValueError("请至少传入一个模型权重（--universal-npz / --v2-universal-npz / --candidate）")

    report: dict[str, Any] = {
        "games_per_suite": args.games,
        "seed_base": args.seed_base,
        "policies": [
            {
                "name": pname,
                "is_cadenza": is_cad,
                "enable_lookahead": en_la,
                "lookahead_mode": la_mode,
            }
            for pname, _, is_cad, _, en_la, la_mode in policies
        ],
        "suites": {},
    }
    t0 = time.perf_counter()

    for sname, tasks in suite_defs.items():
        report["suites"][sname] = {}
        for mode in eval_modes:
            mkey = f"pot{mode[0]}_note{mode[1]}"
            raw_runs = {}
            for pname, pol, is_cad, pw, en_la, la_mode in policies:
                raw_runs[pname] = _run_one_policy_on_tasks(
                    pol,
                    is_cad,
                    tasks,
                    mode,
                    rules,
                    args.seed_base + (0 if mode == (5, 15) else 500000),
                    prefer_grad_prob_weight=pw,
                    enable_lookahead=en_la,
                    lookahead_mode=la_mode,
                )
            base_evs = raw_runs["cadenza_v2_pure"]["evs"]
            entry = {}
            print(f"\n=== [{sname}] {mkey} (N={args.games}) ===")
            for pname, _, _, _, _, _ in policies:
                evs = raw_runs[pname]["evs"]
                diag = raw_runs[pname]["diagnostics"]
                g_pair = _paired_summary([float(e.mod_graduated) for e in evs], [float(e.mod_graduated) for e in base_evs])
                m6_pair = _paired_summary([float(e.mod_all_must6) for e in evs], [float(e.mod_all_must6) for e in base_evs])
                c1_pair = _paired_summary([float(e.mod_all_concerto_lv1) for e in evs], [float(e.mod_all_concerto_lv1) for e in base_evs])
                r_pair = _paired_summary([float(e.tiered_reward) for e in evs], [float(e.tiered_reward) for e in base_evs])
                unlk = float(np.mean([e.mod_must6_unlocked == e.raw_must6_total for e in evs]))
                potu = float(np.mean([e.mod_potential_effective for e in evs]))
                csum = float(np.mean([e.mod_concerto_level_sum for e in evs]))
                entry[pname] = {
                    "graduated": g_pair,
                    "all_must6": m6_pair,
                    "must6_all_unlocked_rate": unlk,
                    "all_concerto_lv1": c1_pair,
                    "tiered_reward": r_pair,
                    "avg_pot_effective": potu,
                    "avg_concerto_level_sum": csum,
                    "early_reset": raw_runs[pname]["early_reset"],
                    "diagnostics": diag,
                }
                print(
                    f"  {pname:26s} | grad={g_pair['cand_mean']*100:5.1f}% ({g_pair['delta']*100:+5.1f}% ±{g_pair['se']*100:4.1f}%) "
                    f"| m6={m6_pair['cand_mean']*100:5.1f}% (unlk={unlk*100:5.1f}%) "
                    f"| c1={c1_pair['cand_mean']*100:5.1f}% (lv={csum:4.2f}) "
                    f"| potU={potu:5.2f} | R={r_pair['cand_mean']:6.2f} ({r_pair['delta']:+5.2f} ±{r_pair['se']:4.2f})"
                )
                print(
                    f"     └─ Diag: reroll={diag['avg_total_rerolls']:.2f} (F19-20={diag['avg_f19_20_rerolls']:.2f}, "
                    f"maxPage={diag['max_single_page_rerolls']}/avg={diag['avg_max_single_page_rerolls']:.2f}, "
                    f"burn={diag['avg_reroll_coins_spent']:.0f}c) | F20ShopIn={diag['avg_f20_shop_entry_coins']:.0f}c "
                    f"| noteSpend={diag['avg_note_coins_spent']:.0f}c "
                    f"| lat={diag['avg_step_ms']:.2f}ms (p95={diag['p95_step_ms']:.2f}ms)"
                    + (
                        f" | LA[{diag['lookahead_mode']}]: {diag['lookahead_used_steps']} steps "
                        f"(avg {diag['avg_lookahead_forwards']:.1f} fwd)"
                        if diag["lookahead_mode"] != "off"
                        else ""
                    )
                )
                if raw_runs[pname]["early_reset"]:
                    er = raw_runs[pname]["early_reset"]
                    print(
                        f"     └─ Early-Reset@F11: Brier={er['brier_at_f11']:.3f} | thr={er['best_f11_threshold']:.2f} "
                        f"| keep={er['keep_ratio']*100:.1f}% | 单位时间毕业产出 {er['no_reset_grads_per_full_run']*100:.1f}% -> {er['grads_per_full_run_time']*100:.1f}% ({er['efficiency_gain_pct']:+.1f}%)"
                    )
            report["suites"][sname][mkey] = entry

    report["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved comparison report -> {args.out}")


if __name__ == "__main__":
    main()
