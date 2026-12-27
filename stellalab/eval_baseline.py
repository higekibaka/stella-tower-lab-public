"""阶段 0 Baseline 评测：在潜能+音符联合环境下量化原版 Cadenza-II (v2.npz) 的真实毕业率。

支持：
1. 通用 4,960 预设抽样评测（全 6 属性秘纹组合）
2. 光尘沙（源初）一图流实战分层版（light_dust_guide, 69 级含援护血包）
3. 光尘沙（源初）8+4+3 全 6 极限版（light_dust_843, 90 级）
同步输出 4 档修改道具模式 (0/0, 5/0, 0/15, 5/15) 下的真实毕业率、潜能满 6 率、协奏全 1 级率与分层总分。
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time
from typing import Callable, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import MAA_NEURAL_ROOT, ensure_trainer_on_path
from stellalab.env import make_joint_episode
from stellalab.modifiers import NOTE_INDEX, extract_concerto_tables, optimize_notes_with_melody
from stellalab.objectives import (
    BUDGET_MODES,
    DEFAULT_UNIVERSAL_OBJECTIVE,
    ModifierBudget,
    TieredObjectiveConfig,
    evaluate_terminal_state,
)
from stellalab.teams import build_light_dust_843_spec, build_light_dust_guide_spec


class CadenzaV2PurePolicy:
    """加载 MaaStellaSora 现役纯潜能权重 v2.npz，在联合环境中复现原版决策行为。"""

    def __init__(self, checkpoint_path: Path | None = None, *, greedy_note_heuristic: bool = False):
        # 导入 MaaStellaSora 自带纯 NumPy QPolicy（零 PyTorch 依赖）
        maa_parent = str(MAA_NEURAL_ROOT.parent)
        if maa_parent not in sys.path:
            sys.path.insert(0, maa_parent)
        ensure_trainer_on_path()
        from integrated_r3.stella.environment import legal_actions as pure_legal_actions
        from climb_tower_neural.critic.policy import QPolicy
        from stellalab.env import encode_pure_actions_flex

        self.pure_legal_actions = pure_legal_actions
        self.pure_encode_actions = encode_pure_actions_flex
        ckpt = checkpoint_path or Path(
            os.environ.get("STELLA_CADENZA_V2_NPZ", str(MAA_NEURAL_ROOT / "models" / "v2.npz"))
        )
        self.q_policy = QPolicy.load(ckpt)
        self.greedy_note_heuristic = greedy_note_heuristic
        self._last_rules = None

    def select_action(self, ep, budget: ModifierBudget | None = None):
        state = ep.state
        actions = ep.actions
        if len(actions) == 1:
            return actions[0]

        core = state.core
        # 1. 商店阶段：可选启用“差1级协奏时启发式补买音符”作为对照组
        if self.greedy_note_heuristic and core.phase == "SHOP" and core.floor >= 19:
            note_budget = 0 if budget is None else budget.note_budget
            groups = extract_concerto_tables(ep.config.rules, state.setup.main_disc_ids)
            cur_res = optimize_notes_with_melody(state.notes, groups, budget=note_budget)
            if not cur_res.all_lv1_after:
                # 仅在缺口音符打折/买得起且真能提高 1 级激活数时出手
                best_buy = None
                best_gain = (0, 0)
                goods_by_sid = {g.sid: g for g in state.goods}
                for act in actions:
                    if act.kind != "BUY_NOTE":
                        continue
                    good = goods_by_sid.get(act.index - 1)
                    if good is None:
                        continue
                    n2 = list(state.notes)
                    n2[NOTE_INDEX[good.note_id]] += good.quantity
                    res2 = optimize_notes_with_melody(n2, groups, budget=note_budget)
                    gain = (res2.lv1_count_after - cur_res.lv1_count_after, -act.price)
                    if gain[0] > 0 and gain > best_gain:
                        best_gain = gain
                        best_buy = act
                if best_buy is not None:
                    return best_buy

        # 2. 提取所有原版纯潜能模型认识的动作并打分
        pure_acts = self.pure_legal_actions(core)
        pure_by_sig = {(a.kind, a.index, a.price, a.type): a for a in pure_acts}
        matched_joint = []
        matched_pure = []
        for a in actions:
            sig = (a.kind, a.index, a.price, a.type)
            if sig in pure_by_sig:
                matched_joint.append(a)
                matched_pure.append(pure_by_sig[sig])

        if matched_pure:
            # 对纯潜能动作，直接调用 v2.npz 的完整合法菜单预测（带末商店 tail 残差头）
            rows = self.pure_encode_actions(core, tuple(pure_acts))
            _, actor_q = self.q_policy.model.predict_menu(rows)
            score_map = {
                (a.kind, a.index, a.price, a.type): float(q)
                for a, q in zip(pure_acts, actor_q)
            }
            best_idx = max(
                range(len(matched_joint)),
                key=lambda i: score_map[(matched_pure[i].kind, matched_pure[i].index, matched_pure[i].price, matched_pure[i].type)],
            )
            return matched_joint[best_idx]

        # 3. 纯音符事件兜底（如 107/108/114/120/127）：优先免费拿需求音符，否则免费随机，否则跳过
        if core.phase == "EVENT":
            preferred = set(ep.config.rules.preferred_pool(state.setup))
            # 优先不花钱且拿需求音符或 114 答对
            for a in actions:
                if a.kind == "EVENT_OPTION" and a.price == 0:
                    opt = a.index
                    if opt == 11403:
                        return a
                    if 10701 <= opt <= 10707 and (90010 + opt % 100) in preferred:
                        return a
            for a in actions:
                if a.kind == "EVENT_OPTION" and a.price == 0 and a.index not in (10301, 10401):
                    return a
            for a in actions:
                if a.kind == "SKIP_EVENT":
                    return a
        return actions[0]


def aggregate_metrics(evals_by_mode: dict[tuple[int, int], list]) -> dict:
    out = {}
    for mode, rows in evals_by_mode.items():
        n = max(1, len(rows))
        key = f"pot{mode[0]}_note{mode[1]}"
        out[key] = {
            "games": len(rows),
            "graduated_rate": sum(r.mod_graduated for r in rows) / n,
            "all_must6_rate": sum(r.mod_all_must6 for r in rows) / n,
            "must6_all_unlocked_rate": sum(
                (r.mod_must6_unlocked == r.raw_must6_total) for r in rows
            ) / n,
            "all_concerto_lv1_rate": sum(r.mod_all_concerto_lv1 for r in rows) / n,
            "avg_must6_maxed": sum(r.mod_must6_maxed for r in rows) / n,
            "avg_must6_total": sum(r.raw_must6_total for r in rows) / n,
            "avg_pot_effective": sum(r.mod_potential_effective for r in rows) / n,
            "avg_raw_pot_effective": sum(r.raw_potential_effective for r in rows) / n,
            "avg_concerto_lv1_count": sum(r.mod_concerto_lv1_count for r in rows) / n,
            "avg_concerto_level_sum": sum(r.mod_concerto_level_sum for r in rows) / n,
            "avg_tiered_reward": sum(r.tiered_reward for r in rows) / n,
            "avg_pot_points_moved": sum(r.pot_modify.points_moved for r in rows) / n,
            "avg_notes_moved": sum(r.note_modify.notes_moved for r in rows) / n,
            "avg_build_score": sum(r.build_score_estimate for r in rows) / n,
        }
    return out


def run_benchmark_suite(
    policy: CadenzaV2PurePolicy,
    *,
    universal_games: int = 128,
    team_games: int = 128,
    seed_base: int = 2026120700,
) -> dict:
    ensure_trainer_on_path()
    from stella.joint_current.loadouts import draw_setup
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup
    from stella.preset_catalogue import catalogue_presets

    world = JointWorld()
    rules = world.config.rules
    catalogue = catalogue_presets()

    t0 = time.perf_counter()
    results = {}

    # Suite 1: 通用 4,960 预设等间距抽样
    univ_rows = {m: [] for m in BUDGET_MODES}
    step_stride = max(1, len(catalogue) // max(1, universal_games))
    for i in range(universal_games):
        preset = catalogue[(i * step_stride) % len(catalogue)]
        seed = seed_base + i
        setup = draw_setup(seed + 99991, rules=rules)
        ep = make_joint_episode(preset.pools, seed=seed, setup=setup, name=preset.name, group=preset.group)
        while not ep.done:
            ep.step(policy.select_action(ep, budget=ModifierBudget(5, 15)))
        for m in BUDGET_MODES:
            univ_rows[m].append(
                evaluate_terminal_state(
                    ep.state.core.H,
                    ep.state.core.pools,
                    ep.state.notes,
                    ep.state.setup.main_disc_ids,
                    rules,
                    ModifierBudget(*m),
                    DEFAULT_UNIVERSAL_OBJECTIVE,
                )
            )
    results["universal_4960_sample"] = aggregate_metrics(univ_rows)

    # Suite 2 & 3: 光尘沙一图流实战版 + 8+4+3 全 6 版
    for spec in (build_light_dust_guide_spec(), build_light_dust_843_spec()):
        rows = {m: [] for m in BUDGET_MODES}
        n_var = len(spec.loadout_variants)
        for i in range(team_games):
            seed = seed_base + 100000 + i
            main_discs, aux_discs = spec.loadout_variants[i % n_var]
            setup = NoteSetup(
                tower=spec.tower,
                main_disc_ids=main_discs,
                auxiliary_discs=aux_discs,
                lead_element=spec.lead_element,
            )
            ep = make_joint_episode(spec.pools, seed=seed, setup=setup, name=spec.name, group=spec.team_id)
            while not ep.done:
                ep.step(policy.select_action(ep, budget=ModifierBudget(5, 15)))
            for m in BUDGET_MODES:
                rows[m].append(
                    evaluate_terminal_state(
                        ep.state.core.H,
                        ep.state.core.pools,
                        ep.state.notes,
                        ep.state.setup.main_disc_ids,
                        rules,
                        ModifierBudget(*m),
                        spec.objective,
                    )
                )
        results[spec.team_id] = aggregate_metrics(rows)

    elapsed = time.perf_counter() - t0
    return {
        "policy": "cadenza_v2_plus_note_heuristic" if policy.greedy_note_heuristic else "cadenza_v2_pure",
        "universal_games": universal_games,
        "team_games": team_games,
        "seed_base": seed_base,
        "elapsed_seconds": round(elapsed, 2),
        "suites": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--universal-games", type=int, default=128)
    parser.add_argument("--team-games", type=int, default=128)
    parser.add_argument("--seed-base", type=int, default=2026120700)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "artifacts" / "baseline_cadenza_v2.json")
    args = parser.parse_args()

    out_payload = {"runs": []}
    for heur in (False, True):
        pol = CadenzaV2PurePolicy(greedy_note_heuristic=heur)
        res = run_benchmark_suite(
            pol,
            universal_games=args.universal_games,
            team_games=args.team_games,
            seed_base=args.seed_base,
        )
        out_payload["runs"].append(res)
        print(f"\n=== Policy: {res['policy']} ({res['elapsed_seconds']}s) ===")
        for suite_name, modes in res["suites"].items():
            print(f"  [{suite_name}]")
            for mk in ("pot0_note0", "pot5_note0", "pot0_note15", "pot5_note15"):
                m = modes[mk]
                print(
                    f"    {mk:11s} | grad={m['graduated_rate']*100:5.1f}% "
                    f"| must6={m['all_must6_rate']*100:5.1f}% (unlk={m['must6_all_unlocked_rate']*100:5.1f}%) "
                    f"| conc1={m['all_concerto_lv1_rate']*100:5.1f}% (lvSum={m['avg_concerto_level_sum']:4.2f}) "
                    f"| potU={m['avg_pot_effective']:5.2f} | R={m['avg_tiered_reward']:6.2f}"
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved baseline report -> {args.out}")


if __name__ == "__main__":
    main()
