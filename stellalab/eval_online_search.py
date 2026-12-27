"""零泄漏 Z-Gated 在线搜索配对消融与冻结留出集终评 CLI。

默认运行于开发消融种子 `DEV_SEED = 2026970000`；触碰冻结留出评测种子
`BLIND_SEED = 2026880000`（及其 0/0 档偏移 `+500000` ± 60000 禁区）时默认物理拦截，
仅在明确传入 `--unlock-blind-final-eval` 时放行，严防调参阶段污染冻结留出集。

严格遵守零泄漏契约与评估口径：
1. 每步决策仅经 `PublicStateSnapshot.from_joint_root(ep.state)` 传入公开状态，绝不触碰私有 `_latent`/`_rng`；
2. 终局评分一律使用真实评估目标（`DEFAULT_UNIVERSAL_OBJECTIVE` / `guide.objective`），严禁混入训练塑形目标；
3. 支持 `--backend auto|native|python`，可对接 C++17 `NativeBatchSim` 或纯 Python 参考后端。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import ensure_trainer_on_path
from stellalab.batch_policy import BatchedNumpyPolicy
from stellalab.fast_env import make_fast_joint_episode
from stellalab.features_joint import encode_joint_menu
from stellalab.objectives import (
    DEFAULT_UNIVERSAL_OBJECTIVE,
    ModifierBudget,
    evaluate_terminal_state,
)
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
    make_search_preset,
)
from stellalab.presets_full import (
    draw_setup_for_element,
    load_meta_32_presets,
    preset_code_to_six_pools,
)
from stellalab.teams import build_light_dust_guide_spec
from stellalab.tiny_rollout import BatchedTinyRolloutPolicy

DEV_SEED = 2026970000
BLIND_SEED = 2026880000
BLIND_SEED_BASES = (BLIND_SEED, BLIND_SEED + 500000)
BLIND_SEED_MARGIN = 60000


def _sha256_file(path: str | Path | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def guard_seed_base(seed_base: int, *, unlock_blind: bool = False) -> None:
    """默认拦截冻结留出评测种子区间，防止消融阶段误触 `BLIND_SEED`。"""
    if unlock_blind:
        return
    s = int(seed_base)
    for forbidden in BLIND_SEED_BASES:
        if s == forbidden or abs(s - forbidden) < BLIND_SEED_MARGIN:
            raise ValueError(
                f"Locked blind seed range ({forbidden} ± {BLIND_SEED_MARGIN}) blocked for seed_base={s}. "
                f"Use DEV_SEED={DEV_SEED} for ablations, or pass --unlock-blind-final-eval for final blind eval."
            )


def paired_summary(cand_vals: list[float], base_vals: list[float]) -> dict[str, Any]:
    c = np.asarray(cand_vals, dtype=np.float64)
    b = np.asarray(base_vals, dtype=np.float64)
    d = c - b
    mean_d = float(d.mean()) if len(d) > 0 else 0.0
    se_d = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
    return {
        "cand_mean": float(c.mean()) if len(c) > 0 else 0.0,
        "base_mean": float(b.mean()) if len(b) > 0 else 0.0,
        "delta": mean_d,
        "se": se_d,
        "ci95_low": mean_d - 1.96 * se_d,
        "ci95_high": mean_d + 1.96 * se_d,
        "wins": int(np.sum(d > 1e-12)),
        "losses": int(np.sum(d < -1e-12)),
        "ties": int(np.sum(np.abs(d) <= 1e-12)),
    }


def extract_win_flips(per_game: list[dict[str, Any]]) -> dict[str, Any]:
    """按首覆写楼层统计配对胜负翻转（L->W / W->L）与具体对局记录。"""
    l_to_w: list[dict[str, Any]] = []
    w_to_l: list[dict[str, Any]] = []
    by_floor_bucket: dict[str, dict[str, int]] = {}

    def _bucket(fl: int) -> str:
        if fl <= 11:
            return "F01-11"
        if fl <= 16:
            return "F12-16"
        if fl <= 17:
            return "F17"
        return f"F{fl:02d}"

    for rec in per_game:
        bg = bool(rec["base_grad"])
        sg = bool(rec["search_grad"])
        if bg == sg:
            continue
        ovrs = rec.get("overrides", [])
        first_fl = int(ovrs[0]["floor"]) if ovrs else -1
        last_fl = int(ovrs[-1]["floor"]) if ovrs else -1
        bkey = _bucket(first_fl) if first_fl > 0 else "NONE"
        fb = by_floor_bucket.setdefault(bkey, {"L_to_W": 0, "W_to_L": 0})
        entry = {
            "game_idx": int(rec["game_idx"]),
            "seed": int(rec["seed"]),
            "base_R": rec["base_R"],
            "search_R": rec["search_R"],
            "dR": rec["dR"],
            "first_ovr_floor": first_fl,
            "last_ovr_floor": last_fl,
            "num_overrides": len(ovrs),
            "overrides": ovrs,
        }
        if (not bg) and sg:
            l_to_w.append(entry)
            fb["L_to_W"] += 1
        elif bg and (not sg):
            w_to_l.append(entry)
            fb["W_to_L"] += 1

    return {
        "L_to_W_count": len(l_to_w),
        "W_to_L_count": len(w_to_l),
        "by_first_override_floor": by_floor_bucket,
        "L_to_W": l_to_w,
        "W_to_L": w_to_l,
    }


def summarize_must6_buckets(base_evs: list[Any], search_evs: list[Any]) -> dict[str, Any]:
    """按必满 6 级（must6）终局达成桶统计配对分布与翻转明细。

    互斥四桶：
    - `all_maxed`: 全部 must6 经道具修补后满 6 级；
    - `all_unlocked_not_maxed`: 全部 must6 均已解锁 (>=1 级)，但仍有等级缺口超预算；
    - `missing_1_unlock`: 恰好差 1 张 Lv0 未解锁 must6（如 F19 漏抓 0->1）；
    - `missing_2plus_unlock`: 差 >=2 张 Lv0 未解锁 must6。
    """
    bucket_names = (
        "all_maxed",
        "all_unlocked_not_maxed",
        "missing_1_unlock",
        "missing_2plus_unlock",
    )

    def _classify(ev: Any) -> str:
        if bool(ev.mod_all_must6):
            return "all_maxed"
        missing = max(0, int(ev.raw_must6_total) - int(ev.mod_must6_unlocked))
        if missing == 0:
            return "all_unlocked_not_maxed"
        if missing == 1:
            return "missing_1_unlock"
        return "missing_2plus_unlock"

    n = len(search_evs)
    base_counts = {k: 0 for k in bucket_names}
    search_counts = {k: 0 for k in bucket_names}
    must6_l_to_w = 0
    must6_w_to_l = 0
    unlk_l_to_w = 0
    unlk_w_to_l = 0
    transitions: dict[str, int] = {}

    by_total_acc: dict[int, list[int]] = {}
    for b_ev, s_ev in zip(base_evs, search_evs):
        bk = _classify(b_ev)
        sk = _classify(s_ev)
        base_counts[bk] += 1
        search_counts[sk] += 1
        if bk != sk:
            tkey = f"{bk}->{sk}"
            transitions[tkey] = transitions.get(tkey, 0) + 1

        bm = bool(b_ev.mod_all_must6)
        sm = bool(s_ev.mod_all_must6)
        if (not bm) and sm:
            must6_l_to_w += 1
        elif bm and (not sm):
            must6_w_to_l += 1

        bu = int(b_ev.mod_must6_unlocked) == int(b_ev.raw_must6_total)
        su = int(s_ev.mod_must6_unlocked) == int(s_ev.raw_must6_total)
        if (not bu) and su:
            unlk_l_to_w += 1
        elif bu and (not su):
            unlk_w_to_l += 1

        bg = bool(getattr(b_ev, "mod_graduated", False))
        sg = bool(getattr(s_ev, "mod_graduated", False))

        m6_tot = int(s_ev.raw_must6_total)
        # [games, base_grad, search_grad, base_m6, search_m6, base_unlk, search_unlk, grad_l2w, grad_w2l]
        acc = by_total_acc.setdefault(m6_tot, [0, 0, 0, 0, 0, 0, 0, 0, 0])
        acc[0] += 1
        acc[1] += int(bg)
        acc[2] += int(sg)
        acc[3] += int(bm)
        acc[4] += int(sm)
        acc[5] += int(bu)
        acc[6] += int(su)
        if (not bg) and sg:
            acc[7] += 1
        elif bg and (not sg):
            acc[8] += 1

    def _fmt_acc(acc: list[int]) -> dict[str, Any]:
        g_n = float(max(1, acc[0]))
        return {
            "games": acc[0],
            "base_grad_rate": round(acc[1] / g_n, 4),
            "search_grad_rate": round(acc[2] / g_n, 4),
            "delta_grad_rate": round((acc[2] - acc[1]) / g_n, 4),
            "grad_wins": acc[7],
            "grad_losses": acc[8],
            "base_all_must6_rate": round(acc[3] / g_n, 4),
            "search_all_must6_rate": round(acc[4] / g_n, 4),
            "delta_all_must6_rate": round((acc[4] - acc[3]) / g_n, 4),
            "base_unlk_rate": round(acc[5] / g_n, 4),
            "search_unlk_rate": round(acc[6] / g_n, 4),
            "delta_unlk_rate": round((acc[6] - acc[5]) / g_n, 4),
        }

    denom = float(max(1, n))
    buckets = {
        k: {
            "base_count": base_counts[k],
            "search_count": search_counts[k],
            "delta_count": search_counts[k] - base_counts[k],
            "base_rate": round(base_counts[k] / denom, 4),
            "search_rate": round(search_counts[k] / denom, 4),
            "delta_rate": round((search_counts[k] - base_counts[k]) / denom, 4),
        }
        for k in bucket_names
    }
    by_must6_total: dict[str, dict[str, Any]] = {
        str(k): _fmt_acc(acc) for k, acc in sorted(by_total_acc.items())
    }
    combined_must6_totals: dict[str, dict[str, Any]] = {}
    for cname, lo, hi in (("10~12", 10, 12), ("11~12", 11, 12)):
        comb_acc = [0, 0, 0, 0, 0, 0, 0, 0, 0]
        for k, acc in by_total_acc.items():
            if lo <= k <= hi:
                for j in range(9):
                    comb_acc[j] += acc[j]
        if comb_acc[0] > 0:
            formatted = _fmt_acc(comb_acc)
            combined_must6_totals[cname] = formatted
            by_must6_total[cname] = formatted
    return {
        "games": n,
        "buckets": buckets,
        "by_must6_total": by_must6_total,
        "combined_must6_totals": combined_must6_totals,
        "must6_flips": {"L_to_W": must6_l_to_w, "W_to_L": must6_w_to_l},
        "unlock_flips": {"L_to_W": unlk_l_to_w, "W_to_L": unlk_w_to_l},
        "transitions": dict(sorted(transitions.items())),
    }


def format_must6_bucket_table(entries: list[tuple[str, str, dict[str, Any]]]) -> str:
    """渲染 must6 分桶统计 Markdown 表格（Base -> Cand 占比与差值）。"""
    header = (
        "| Suite | Mode | Arm | N | AllMax6 (Base->Cand) | AllUnlk-NotMax6 | Miss1Unlk | Miss2+Unlk "
        "| Must6 W/L | Unlk W/L |"
    )
    sep = "|---|---|---|---:|---|---|---|---|---:|---:|"
    lines = [header, sep]
    for suite_name, arm_label, res in entries:
        mb = res.get("must6_buckets")
        if not mb:
            continue
        bs = mb["buckets"]

        def _fmt(k: str) -> str:
            b = bs[k]
            return f"{b['base_rate']*100:.1f}%->{b['search_rate']*100:.1f}% ({b['delta_count']:+d})"

        mf = mb["must6_flips"]
        uf = mb["unlock_flips"]
        lines.append(
            f"| {suite_name} | {res['mode']} | {arm_label} | {res['games']} "
            f"| {_fmt('all_maxed')} | {_fmt('all_unlocked_not_maxed')} "
            f"| {_fmt('missing_1_unlock')} | {_fmt('missing_2plus_unlock')} "
            f"| {mf['L_to_W']}/{mf['W_to_L']} | {uf['L_to_W']}/{uf['W_to_L']} |"
        )
    return "\n".join(lines)


def format_unified_eval_table(entries: list[tuple[str, str, dict[str, Any]]]) -> str:
    """渲染单表全指标（精度 + 95% CI + 延迟 + 超时 + 翻转 + 零泄漏审计）Markdown 表格。

    `entries`: 列表项为 `(suite_name, arm_label, result_dict)`。
    """
    header = (
        "| Suite | Mode | Arm | N | SeedBase | ZeroLeak | Grad Base->Cand (Δ ± SE, 95% CI) | W/L "
        "| Must6 Δ | Unlk Δ | C1 Δ | R Base->Cand (Δ ± SE) | Trig/g | Ovr (%) | TO (%) "
        "| Lat avg/p95/max (ms) | Flips by Floor |"
    )
    sep = (
        "|---|---|---|---:|---:|:---:|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|"
    )
    lines = [header, sep]
    for suite_name, arm_label, res in entries:
        g = res["graduated"]
        m6 = res["all_must6"]
        unlk = res["must6_all_unlocked"]
        c1 = res["all_concerto_lv1"]
        r = res["tiered_reward"]
        tel = res["telemetry"]
        aud = res.get("audit", {})
        flips = res.get("win_flips", {}).get("by_first_override_floor", {})
        fl_str = (
            ", ".join(f"{k}:{v['L_to_W']}/{v['W_to_L']}" for k, v in sorted(flips.items()))
            if flips
            else "none"
        )
        grad_str = (
            f"{g['base_mean']*100:.2f}%->{g['cand_mean']*100:.2f}% "
            f"({g['delta']*100:+.2f}% ±{g['se']*100:.2f}%, [{g['ci95_low']*100:+.2f}%, {g['ci95_high']*100:+.2f}%])"
        )
        r_str = (
            f"{r['base_mean']:.2f}->{r['cand_mean']:.2f} "
            f"({r['delta']:+.2f} ±{r['se']:.2f})"
        )
        lines.append(
            f"| {suite_name} | {res['mode']} | {arm_label} | {res['games']} "
            f"| {aud.get('seed_base', '-')} | {aud.get('zero_leakage', True)} "
            f"| {grad_str} | {g['wins']}/{g['losses']} "
            f"| {m6['delta']*100:+.2f}% | {unlk['delta']*100:+.2f}% | {c1['delta']*100:+.2f}% "
            f"| {r_str} | {tel['triggered_per_game']:.1f} "
            f"| {tel['override_steps']} ({tel['override_rate_of_triggered']*100:.2f}%) "
            f"| {tel['deadline_hits']} ({tel['deadline_hit_rate']*100:.1f}%) "
            f"| {tel['avg_triggered_ms']:.1f} / {tel['p95_triggered_ms']:.1f} / {tel['max_triggered_ms']:.1f} "
            f"| {fl_str} |"
        )
    return "\n".join(lines)


def resolve_backend(
    backend_name: str,
    rules_config: Any = None,
    *,
    nn_precision: str = "fp32",
    num_threads: int = 2,
    use_fused_rollout: bool = True,
    strict_live_events: bool = True,
) -> tuple[str, BatchRolloutBackend]:
    """解析批滚演后端（`native` 对接 `NativeRolloutBackend(NativeBatchSim)`，`python` 使用参考后端）。"""
    if backend_name in ("native", "auto"):
        try:
            from stellalab.native_sim import build_native_sim_lib, is_native_sim_available

            if not is_native_sim_available():
                if os.environ.get("STELLA_NO_AUTO_BUILD", "").strip().lower() not in ("1", "true", "yes"):
                    build_native_sim_lib(force=False)
            if is_native_sim_available():
                rules = rules_config.rules if rules_config is not None else None
                return "native", NativeRolloutBackend(
                    rules=rules,
                    nn_precision=nn_precision,
                    num_threads=num_threads,
                    use_fused_rollout=use_fused_rollout,
                    strict_live_events=strict_live_events,
                )
        except Exception:
            if backend_name == "native":
                raise
    return "python", PythonPublicRolloutBackend(
        config=rules_config,
        strict_live_events=strict_live_events,
    )


def build_eval_suites(games: int, seed_base: int, rules: Any) -> dict[str, list[tuple[str, tuple, Any, Any]]]:
    ensure_trainer_on_path()
    from stella.note_rules import NoteSetup

    meta32 = load_meta_32_presets()
    guide = build_light_dust_guide_spec()
    _, ym_pools = preset_code_to_six_pools("AAAAogAAAHMAAABrzbADbYbFkAgMAGyQACQA")

    return {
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
            for i in range(games)
        ],
        "meta32_all_elements": [
            (
                meta32[i % len(meta32)].team_id,
                meta32[i % len(meta32)].pools,
                draw_setup_for_element(
                    seed_base + 70000 + i,
                    meta32[i % len(meta32)].tower,
                    meta32[i % len(meta32)].lead_element,
                    rules,
                    disc_eet=meta32[i % len(meta32)].element_eet,
                ),
                DEFAULT_UNIVERSAL_OBJECTIVE,
            )
            for i in range(games)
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
            for i in range(games)
        ],
    }


def evaluate_paired_search_vs_base(
    policy: BatchedNumpyPolicy,
    backend: BatchRolloutBackend,
    search_cfg: OnlineSearchConfig,
    tasks: list[tuple[str, tuple, Any, Any]],
    mode: tuple[int, int],
    rules: Any,
    seed_base: int,
    *,
    unlock_blind: bool = False,
    precomputed_base_evs: list[Any] | None = None,
    rollout_tiny_policy: Any | None = None,
    tiny_npz_path: str | Path | None = None,
    tiny_npz_sha256: str | None = None,
    main_npz_sha256: str | None = None,
    strict_live_events: bool = True,
) -> dict[str, Any]:
    """在同一组 `(tasks, seed_base)` 上严格配对评测：直接基础策略 vs 零泄漏在线 Z-Gated 搜索。"""
    guard_seed_base(seed_base, unlock_blind=unlock_blind)
    budget = ModifierBudget(*mode)
    searcher = OnlineZGatedSearcher(
        policy,
        backend,
        search_cfg,
        rollout_tiny_policy=rollout_tiny_policy,
    )
    eff_tiny_sha = tiny_npz_sha256
    if eff_tiny_sha is None and tiny_npz_path is not None:
        eff_tiny_sha = _sha256_file(tiny_npz_path)
    if eff_tiny_sha is None and rollout_tiny_policy is not None:
        meta = getattr(rollout_tiny_policy, "metadata", None)
        if isinstance(meta, dict):
            eff_tiny_sha = meta.get("npz_sha256")

    base_evs = list(precomputed_base_evs) if precomputed_base_evs is not None else []
    search_evs = []

    all_step_ms: list[float] = []
    trig_step_ms: list[float] = []
    decision_steps = 0
    triggered_steps = 0
    override_steps = 0
    deadline_hits = 0
    stage2_steps = 0
    rollout_steps_sum = 0
    nn_forwards_sum = 0
    phase_stats: dict[str, dict[str, int]] = {}
    floor_stats: dict[str, dict[str, int]] = {}
    trigger_reason_stats: dict[str, int] = {}
    per_game_records: list[dict[str, Any]] = []

    for i, (tid, pools, setup, obj_cfg) in enumerate(tasks):
        ep_seed = int(seed_base) + i

        # 1. 基线臂：直接贪心策略（若外部传入同一组种子的预计算基线则直接复用）
        if precomputed_base_evs is None:
            ep_base = make_fast_joint_episode(
                pools,
                seed=ep_seed,
                setup=setup,
                name=tid,
                group="eval_base",
                strict_live_events=strict_live_events,
            )
            while not ep_base.done:
                if len(ep_base.actions) == 1:
                    ep_base.step(ep_base.actions[0])
                    continue
                feat = encode_joint_menu(ep_base.state, ep_base.actions, rules, budget)
                pred = policy.predict_encoded(feat)
                ep_base.step(ep_base.actions[int(np.argmax(pred["q"]))])
            base_ev = evaluate_terminal_state(
                ep_base.state.core.H,
                ep_base.state.core.pools,
                ep_base.state.notes,
                ep_base.state.setup.main_disc_ids,
                rules,
                budget,
                obj_cfg,
            )
            base_evs.append(base_ev)
        else:
            base_ev = base_evs[i]

        # 2. 搜索臂：严格仅传递 PublicStateSnapshot.from_joint_root(ep.state)
        ep_s = make_fast_joint_episode(
            pools,
            seed=ep_seed,
            setup=setup,
            name=tid,
            group="eval_search",
            strict_live_events=strict_live_events,
        )
        game_overrides: list[dict[str, Any]] = []
        game_trigs = 0
        while not ep_s.done:
            if len(ep_s.actions) == 1:
                ep_s.step(ep_s.actions[0])
                continue
            core = ep_s.state.core
            ph = str(core.phase)
            fl = int(core.floor)
            snap = PublicStateSnapshot.from_joint_root(ep_s.state)
            dec = searcher.decide(snap, ep_s.actions, rules, budget, obj_cfg)
            decision_steps += 1
            all_step_ms.append(dec.elapsed_ms)

            ps = phase_stats.setdefault(ph, {"decisions": 0, "triggered": 0, "overrides": 0, "timeouts": 0})
            ps["decisions"] += 1
            fl_key = str(fl)
            fs = floor_stats.setdefault(fl_key, {"decisions": 0, "triggered": 0, "overrides": 0, "timeouts": 0})
            fs["decisions"] += 1

            if dec.search_triggered:
                triggered_steps += 1
                game_trigs += 1
                ps["triggered"] += 1
                fs["triggered"] += 1
                rkey = dec.trigger_reason.split(":", 1)[0]
                trigger_reason_stats[rkey] = trigger_reason_stats.get(rkey, 0) + 1
                trig_step_ms.append(dec.elapsed_ms)
                rollout_steps_sum += dec.rollout_steps
                nn_forwards_sum += dec.nn_forwards
                if dec.stage2_particles > 0:
                    stage2_steps += 1
                if dec.deadline_hit:
                    deadline_hits += 1
                    ps["timeouts"] += 1
                    fs["timeouts"] += 1
                if dec.override_applied:
                    override_steps += 1
                    ps["overrides"] += 1
                    fs["overrides"] += 1
                    game_overrides.append(
                        {
                            "floor": fl,
                            "phase": ph,
                            "base_kind": str(ep_s.actions[dec.base_action_index].kind),
                            "chosen_kind": str(ep_s.actions[dec.action_index].kind),
                            "z": round(float(dec.chosen_z), 3),
                            "elapsed_ms": round(float(dec.elapsed_ms), 2),
                        }
                    )
            ep_s.step(ep_s.actions[dec.action_index])
        s_ev = evaluate_terminal_state(
            ep_s.state.core.H,
            ep_s.state.core.pools,
            ep_s.state.notes,
            ep_s.state.setup.main_disc_ids,
            rules,
            budget,
            obj_cfg,
        )
        search_evs.append(s_ev)
        per_game_records.append(
            {
                "game_idx": i,
                "seed": ep_seed,
                "must6_total": int(s_ev.raw_must6_total),
                "base_grad": bool(base_ev.mod_graduated),
                "search_grad": bool(s_ev.mod_graduated),
                "base_all_must6": bool(base_ev.mod_all_must6),
                "search_all_must6": bool(s_ev.mod_all_must6),
                "base_must6_missing_unlock": max(0, int(base_ev.raw_must6_total) - int(base_ev.mod_must6_unlocked)),
                "search_must6_missing_unlock": max(0, int(s_ev.raw_must6_total) - int(s_ev.mod_must6_unlocked)),
                "base_R": round(float(base_ev.tiered_reward), 3),
                "search_R": round(float(s_ev.tiered_reward), 3),
                "dR": round(float(s_ev.tiered_reward - base_ev.tiered_reward), 3),
                "triggered": game_trigs,
                "overrides": game_overrides,
            }
        )

    all_ms = np.asarray(all_step_ms, dtype=np.float64)
    tr_ms = np.asarray(trig_step_ms, dtype=np.float64)
    win_flips = extract_win_flips(per_game_records)
    must6_buckets = summarize_must6_buckets(base_evs, search_evs)

    return {
        "games": len(tasks),
        "mode": f"pot{mode[0]}_note{mode[1]}",
        "audit": {
            "zero_leakage": True,
            "public_state_only": True,
            "seed_base": int(seed_base),
            "games": len(tasks),
            "mode": f"pot{mode[0]}_note{mode[1]}",
            "is_blind_eval": bool(unlock_blind),
            "strict_live_events": bool(strict_live_events),
            "budget_ms": float(search_cfg.budget_ms),
            "safety_margin_ms": float(search_cfg.safety_margin_ms),
            "allow_timeout_override": bool(search_cfg.allow_timeout_override),
            "max_rollout_steps": search_cfg.max_rollout_steps,
            "num_threads": search_cfg.num_threads,
            "enabled_phases": list(search_cfg.trigger.enabled_phases),
            "force_include_lv0_must6": bool(
                search_cfg.force_include_lv0_must6 and search_cfg.trigger.force_include_lv0_must6
            ),
            "use_f20_exact": bool(search_cfg.use_f20_exact),
            "two_ply_enabled": bool(getattr(search_cfg, "two_ply_enabled", False)),
            "rollout_tiny_active": bool(rollout_tiny_policy is not None),
            "tiny_npz": str(tiny_npz_path) if tiny_npz_path is not None else None,
            "tiny_npz_sha256": eff_tiny_sha,
            "main_npz_sha256": main_npz_sha256,
            "min_floor": int(search_cfg.trigger.min_floor),
            "max_floor": int(search_cfg.trigger.max_floor),
            "floor_schedule": [list(x) for x in search_cfg.floor_schedule] if search_cfg.floor_schedule else None,
        },
        "graduated": paired_summary(
            [float(e.mod_graduated) for e in search_evs],
            [float(e.mod_graduated) for e in base_evs],
        ),
        "all_must6": paired_summary(
            [float(e.mod_all_must6) for e in search_evs],
            [float(e.mod_all_must6) for e in base_evs],
        ),
        "must6_all_unlocked": paired_summary(
            [float(e.mod_must6_unlocked == e.raw_must6_total) for e in search_evs],
            [float(e.mod_must6_unlocked == e.raw_must6_total) for e in base_evs],
        ),
        "all_concerto_lv1": paired_summary(
            [float(e.mod_all_concerto_lv1) for e in search_evs],
            [float(e.mod_all_concerto_lv1) for e in base_evs],
        ),
        "tiered_reward": paired_summary(
            [float(e.tiered_reward) for e in search_evs],
            [float(e.tiered_reward) for e in base_evs],
        ),
        "must6_buckets": must6_buckets,
        "avg_pot_effective": round(float(np.mean([e.mod_potential_effective for e in search_evs])), 3),
        "avg_concerto_level_sum": round(float(np.mean([e.mod_concerto_level_sum for e in search_evs])), 3),
        "telemetry": {
            "decision_steps": decision_steps,
            "triggered_steps": triggered_steps,
            "triggered_per_game": round(triggered_steps / max(1, len(tasks)), 2),
            "trigger_rate": round(triggered_steps / max(1, decision_steps), 4),
            "stage2_steps": stage2_steps,
            "override_steps": override_steps,
            "override_rate_of_triggered": round(override_steps / max(1, triggered_steps), 4),
            "deadline_hits": deadline_hits,
            "deadline_hit_rate": round(deadline_hits / max(1, triggered_steps), 4),
            "avg_step_ms": round(float(all_ms.mean()), 3) if all_ms.size else 0.0,
            "p95_step_ms": round(float(np.percentile(all_ms, 95)), 3) if all_ms.size else 0.0,
            "max_step_ms": round(float(all_ms.max()), 3) if all_ms.size else 0.0,
            "avg_triggered_ms": round(float(tr_ms.mean()), 3) if tr_ms.size else 0.0,
            "p95_triggered_ms": round(float(np.percentile(tr_ms, 95)), 3) if tr_ms.size else 0.0,
            "max_triggered_ms": round(float(tr_ms.max()), 3) if tr_ms.size else 0.0,
            "avg_rollout_steps": round(rollout_steps_sum / max(1, triggered_steps), 2),
            "avg_nn_forwards": round(nn_forwards_sum / max(1, triggered_steps), 1),
            "by_phase": phase_stats,
            "by_floor": floor_stats,
            "by_trigger_reason": dict(sorted(trigger_reason_stats.items())),
        },
        "win_flips": win_flips,
        "per_game": per_game_records,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="零泄漏 Z-Gated 在线搜索配对消融与终评 CLI")
    p.add_argument(
        "--npz",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "exports" / "stella_light_dust_rsi_v2.npz",
        help="基础联合策略权重 .npz 路径",
    )
    p.add_argument(
        "--tiny-npz",
        type=Path,
        default=None,
        help="可选：0.55M Rollout Tiny-Net 权重 .npz 路径（仅用于滚演，根节点始终用完整 --npz）",
    )
    p.add_argument("--backend", choices=("auto", "native", "python"), default="auto")
    p.add_argument("--nn-precision", choices=("fp32", "f16c", "w8a32"), default="fp32")
    p.add_argument("--num-threads", type=int, default=2, help="C++17 融合滚演 OpenMP 线程数（默认 2，实机基准可设 4）")
    p.add_argument("--no-fused-rollout", action="store_true", help="关闭 C++17 融合滚演，回退 Python 步进 + BatchedNumpyPolicy")
    p.add_argument("--legacy-events", action="store_true", help="关闭 CN 2.0.0 实机事件 SKIP_EVENT 过滤（回退旧仿真口径）")
    p.add_argument("--suites", nargs="*", default=["light_dust_guide"])
    p.add_argument("--modes", nargs="*", default=["5,15"])
    p.add_argument("--games", type=int, default=64)
    p.add_argument("--seed-base", type=int, default=DEV_SEED, help=f"默认 DEV_SEED={DEV_SEED}；盲测需加解锁开关")
    p.add_argument("--unlock-blind-final-eval", action="store_true", help="显式解锁 BLIND_SEED=2026880000 终评")

    # 命名预设（覆盖默认搜索超参，仍允许显式调节 budget-ms/safety-margin-ms/num-threads）
    p.add_argument(
        "--preset",
        choices=SEARCH_PRESETS,
        default=None,
        help=f"使用已标定命名预设 ({' / '.join(SEARCH_PRESETS)})",
    )

    # 搜索超参
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--max-cand-gap", type=float, default=8.0)
    p.add_argument("--particles", type=int, default=16, help="Stage 1（或固定模式）CRN 粒子数 M1")
    p.add_argument("--confirm-particles", type=int, default=16, help="Stage 2 额外 CRN 粒子数 M2")
    p.add_argument("--fixed-stage", action="store_true", help="关闭两阶段筛选，改用固定 M1 粒子")
    p.add_argument("--max-rollout-steps", type=int, default=None, help="截断深度 H（留空=完整打到 F20 END）")
    p.add_argument("--rollout-policy", choices=("joint_fast", "pure_core"), default="joint_fast")
    p.add_argument("--budget-ms", type=float, default=None, help="单步预算 ms（留空按 preset 默认，custom 默认 500）")
    p.add_argument("--safety-margin-ms", type=float, default=None, help="截止余量 ms（留空按 preset 默认，custom 默认 30）")
    p.add_argument("--deadline-mode", choices=("fallback_base", "bootstrap_leaf"), default="fallback_base")
    p.add_argument("--allow-timeout-override", action="store_true", help="允许超时未终局时使用叶估值覆写基础策略（默认禁用）")
    p.add_argument(
        "--use-f20-exact",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="在 F20 低币无补货商店启用/禁用零泄漏精确 Expectimax（默认 None 保留 preset 默认值）",
    )

    # 触发过滤
    p.add_argument("--phases", nargs="*", default=["PAGE", "ENHANCE_PAGE", "SHOP"])
    p.add_argument("--min-floor", type=int, default=10)
    p.add_argument("--max-floor", type=int, default=20)
    p.add_argument("--max-q-gap", type=float, default=0.5)
    p.add_argument("--no-q-gap-filter", action="store_true")
    p.add_argument("--no-force-lv0-must6", action="store_true", help="关闭 PAGE Lv0 必满 6 级强制触发与候选保送（消融用）")
    p.add_argument("--p-grad-min", type=float, default=None)
    p.add_argument("--p-grad-max", type=float, default=None)

    # 配对 Z-gate
    p.add_argument("--z-g", type=float, default=1.5)
    p.add_argument("--min-dg", type=float, default=0.06)
    p.add_argument("--z-r", type=float, default=2.0)
    p.add_argument("--min-dr", type=float, default=2.5)
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / ".tmp" / "v3-search" / "ablation_dev.json")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    guard_seed_base(args.seed_base, unlock_blind=args.unlock_blind_final_eval)
    strict_live_events = not bool(args.legacy_events)

    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld

    world = JointWorld()
    rules = world.config.rules
    main_npz_sha256 = _sha256_file(args.npz)
    policy = BatchedNumpyPolicy.load(args.npz, pretranspose=True)

    rollout_tiny_policy = None
    tiny_npz_sha256 = None
    if args.tiny_npz is not None:
        if not Path(args.tiny_npz).is_file():
            raise FileNotFoundError(f"Tiny rollout .npz not found: {args.tiny_npz}")
        tiny_npz_sha256 = _sha256_file(args.tiny_npz)
        rollout_tiny_policy = BatchedTinyRolloutPolicy.load(args.tiny_npz, pretranspose=True)

    backend_kind, backend = resolve_backend(
        args.backend,
        world.config,
        nn_precision=args.nn_precision,
        num_threads=args.num_threads,
        use_fused_rollout=not args.no_fused_rollout,
        strict_live_events=strict_live_events,
    )

    if args.preset is not None:
        search_cfg = make_search_preset(
            args.preset,
            budget_ms=args.budget_ms,
            safety_margin_ms=args.safety_margin_ms,
            num_threads=args.num_threads,
            max_rollout_steps=args.max_rollout_steps,
            use_f20_exact=args.use_f20_exact,
        )
        arm_label = str(args.preset)
    else:
        force_lv0 = not args.no_force_lv0_must6
        trigger = SearchTriggerConfig(
            enabled_phases=tuple(args.phases),
            min_floor=args.min_floor,
            max_floor=args.max_floor,
            max_q_gap=None if args.no_q_gap_filter else args.max_q_gap,
            p_grad_min=args.p_grad_min,
            p_grad_max=args.p_grad_max,
            force_include_lv0_must6=force_lv0,
        )
        zgate = ZGateConfig(
            z_g_thresh=args.z_g,
            min_dg=args.min_dg,
            z_r_thresh=args.z_r,
            min_dr=args.min_dr,
        )
        search_cfg = OnlineSearchConfig(
            top_k=args.top_k,
            max_candidate_q_gap=args.max_cand_gap,
            rollout_particles=args.particles,
            two_stage=not args.fixed_stage,
            confirm_particles=0 if args.fixed_stage else args.confirm_particles,
            max_rollout_steps=args.max_rollout_steps,
            rollout_policy_mode=args.rollout_policy,
            budget_ms=500.0 if args.budget_ms is None else float(args.budget_ms),
            safety_margin_ms=30.0 if args.safety_margin_ms is None else float(args.safety_margin_ms),
            deadline_partial_mode=args.deadline_mode,
            allow_timeout_override=args.allow_timeout_override,
            num_threads=args.num_threads,
            force_include_lv0_must6=force_lv0,
            use_f20_exact=bool(args.use_f20_exact),
            trigger=trigger,
            zgate=zgate,
        )
        arm_label = "custom"

    all_suites = build_eval_suites(args.games, args.seed_base, rules)
    modes = []
    for m_str in args.modes:
        ps, ns = m_str.split(",", 1)
        modes.append((int(ps.strip()), int(ns.strip())))

    t0 = time.perf_counter()
    report: dict[str, Any] = {
        "npz": str(args.npz),
        "npz_sha256": main_npz_sha256,
        "tiny_npz": str(args.tiny_npz) if args.tiny_npz is not None else None,
        "tiny_npz_sha256": tiny_npz_sha256,
        "preset": args.preset,
        "use_f20_exact": bool(search_cfg.use_f20_exact),
        "strict_live_events": strict_live_events,
        "backend": backend_kind,
        "nn_precision": args.nn_precision,
        "num_threads": args.num_threads,
        "seed_base": args.seed_base,
        "games": args.games,
        "zero_leakage": True,
        "is_blind_eval": bool(args.unlock_blind_final_eval),
        "results": {},
    }
    table_entries: list[tuple[str, str, dict[str, Any]]] = []

    try:
        for sname in args.suites:
            if sname not in all_suites:
                raise ValueError(f"Unknown suite={sname!r}; valid={list(all_suites)}")
            tasks = all_suites[sname]
            report["results"][sname] = {}
            for mode in modes:
                mode_seed = args.seed_base + (0 if mode == (5, 15) else 500000)
                guard_seed_base(mode_seed, unlock_blind=args.unlock_blind_final_eval)
                res = evaluate_paired_search_vs_base(
                    policy,
                    backend,
                    search_cfg,
                    tasks,
                    mode,
                    rules,
                    mode_seed,
                    unlock_blind=args.unlock_blind_final_eval,
                    rollout_tiny_policy=rollout_tiny_policy,
                    tiny_npz_path=args.tiny_npz,
                    tiny_npz_sha256=tiny_npz_sha256,
                    main_npz_sha256=main_npz_sha256,
                    strict_live_events=strict_live_events,
                )
                report["results"][sname][res["mode"]] = res
                table_entries.append((sname, arm_label, res))
    finally:
        if hasattr(backend, "close_nn"):
            backend.close_nn()

    unified_table = format_unified_eval_table(table_entries)
    must6_table = format_must6_bucket_table(table_entries)
    report["unified_table"] = unified_table
    report["must6_bucket_table"] = must6_table
    report["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(unified_table)
    if must6_table:
        print("\n" + must6_table)
    print(f"\nElapsed: {report['elapsed_seconds']}s | Saved report -> {args.out}")


if __name__ == "__main__":
    main()
