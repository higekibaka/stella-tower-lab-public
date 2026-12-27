"""Remote/Local GPU Zero-Leakage Probe & Paired (N=192) Evaluation Driver.

Features:
- Zero-GPU-sync BatchedTorchPolicy CUDA FP16 GEMM (FP32 LayerNorm/reductions/prior_scale/Q accum).
- Clean search arms (no-EVENT permanently enforced, Lv0-must6 force-include enabled by default):
  * base                (BatchedNumpyPolicy FP32 exact greedy)
  * v31_f19_20_500ms    (min_floor=19, F19 K=2 M=16+16, F20 K<=3 M=16+32, lockstep GPU)
  * v31_afk_2000ms      (min_floor=19, F19 K<=3 M=32+32, F20 K<=3 M=32+64, lockstep GPU)
  * full_m128_no_event  (F1~20, M=32+96=128, segmented Z-gate + p_grad guard + optional d_c1 guard)
  * 2ply_f19_20         (zero-clairvoyance 2-ply, default min_floor=19, optional --two-ply-min-floor 17)
- Built-in rich JSON & Markdown reporting:
  * Overall paired vs Base AND H2H vs v31_f19_20_500ms (95% CI, W/L, exact McNemar p);
  * must6=10/11/12/13 single buckets AND combined must6=10~12 & must6=11~12 buckets;
  * Floor-bucket (F01-11, F12-14, F15-18, F19, F20) AND override_floor_set (ONLY_F19_20, ONLY_F01_18, BOTH, NO_OVR) H2H tables.
- Physical BLIND_SEED firewall (blocks 2026880000 +/- 60000 & +500000 unless --unlock-blind-final-eval is explicitly passed).
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stellalab import ensure_trainer_on_path
from stellalab.batch_policy import BatchedNumpyPolicy, collate_encoded_menus
from stellalab.eval_online_search import build_eval_suites, paired_summary
from stellalab.fast_env import make_fast_joint_episode
from stellalab.features_joint import encode_joint_menu
from stellalab.gpu_search import (
    DEV_SEED,
    FullM128Config,
    TorchFullTowerSearcher,
    TwoPlyMCTSConfig,
    TwoPlyZeroClairvoyanceSearcher,
    WAVE2_ARM_PRESETS,
    guard_seed_base,
    make_gpu_arm_config,
    run_full_m128_lockstep_shard,
)
from stellalab.native_sim import build_native_sim_lib, is_native_sim_available
from stellalab.objectives import ModifierBudget, evaluate_terminal_state
from stellalab.online_search import PublicStateSnapshot

FLOOR_BUCKET_ORDER: tuple[str, ...] = ("F01-11", "F12-14", "F15-18", "F19", "F20", "NONE")
FLOOR_SET_ORDER: tuple[str, ...] = ("ONLY_F19_20", "ONLY_F01_18", "BOTH", "NO_OVR")
REF_H2H_ARM = "v31_f19_20_500ms"


# ============================================================================
# Statistical & Attribution Reporting Helpers
# ============================================================================

def mcnemar_exact_p(wins: int, losses: int) -> float:
    """Exact two-sided McNemar binomial p-value for discordant pair counts (wins, losses)."""
    w = max(0, int(wins))
    l = max(0, int(losses))
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return float(min(1.0, 2.0 * math.ldexp(float(tail), -n)))


def paired_summary_with_mcnemar(
    cand_vals: Sequence[float],
    base_vals: Sequence[float],
    *,
    binary: bool = False,
) -> dict[str, Any]:
    out = paired_summary(list(cand_vals), list(base_vals))
    if binary:
        out["mcnemar_p"] = round(mcnemar_exact_p(int(out["wins"]), int(out["losses"])), 6)
    return out


def _floor_bucket(fl: int) -> str:
    if fl <= 0:
        return "NONE"
    if fl <= 11:
        return "F01-11"
    if fl <= 14:
        return "F12-14"
    if fl <= 18:
        return "F15-18"
    return f"F{fl:02d}"


def classify_override_floor_set(overrides: Sequence[Mapping[str, Any]]) -> str:
    """Classify a game's override floor set into NO_OVR / ONLY_F19_20 / ONLY_F01_18 / BOTH."""
    if not overrides:
        return "NO_OVR"
    floors = {int(o["floor"]) for o in overrides}
    has_early = any(fl <= 18 for fl in floors)
    has_late = any(fl >= 19 for fl in floors)
    if has_early and has_late:
        return "BOTH"
    if has_late:
        return "ONLY_F19_20"
    return "ONLY_F01_18"


def extract_win_flips(per_game: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    l_to_w: list[dict[str, Any]] = []
    w_to_l: list[dict[str, Any]] = []
    by_floor_bucket: dict[str, dict[str, int]] = {}

    for rec in per_game:
        bg = bool(rec["base_grad"])
        cg = bool(rec["cand_grad"])
        if bg == cg:
            continue
        ovrs = list(rec.get("overrides", []))
        first_fl = int(ovrs[0]["floor"]) if ovrs else -1
        last_fl = int(ovrs[-1]["floor"]) if ovrs else -1
        bkey = _floor_bucket(first_fl)
        fb = by_floor_bucket.setdefault(bkey, {"L_to_W": 0, "W_to_L": 0})
        entry = {
            "game_idx": int(rec["game_idx"]),
            "seed": int(rec["seed"]),
            "team_id": rec["team_id"],
            "must6_total": int(rec["must6_total"]),
            "base_R": rec["base_R"],
            "cand_R": rec["cand_R"],
            "dR": rec["dR"],
            "first_ovr_floor": first_fl,
            "last_ovr_floor": last_fl,
            "override_floor_set": classify_override_floor_set(ovrs),
            "num_overrides": len(ovrs),
            "overrides": ovrs,
        }
        if (not bg) and cg:
            l_to_w.append(entry)
            fb["L_to_W"] += 1
        elif bg and (not cg):
            w_to_l.append(entry)
            fb["W_to_L"] += 1

    return {
        "L_to_W_count": len(l_to_w),
        "W_to_L_count": len(w_to_l),
        "by_first_override_floor": by_floor_bucket,
        "L_to_W": l_to_w,
        "W_to_L": w_to_l,
    }


def compute_h2h_summary(
    cand_per_game: Sequence[Mapping[str, Any]],
    ref_per_game: Sequence[Mapping[str, Any]],
    *,
    ref_name: str = REF_H2H_ARM,
) -> dict[str, Any]:
    """Compute paired Head-to-Head summary between two arms aligned by game_idx."""
    ref_by_idx = {int(r["game_idx"]): r for r in ref_per_game}
    pairs: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    for c in sorted(cand_per_game, key=lambda x: int(x["game_idx"])):
        gi = int(c["game_idx"])
        if gi in ref_by_idx:
            r = ref_by_idx[gi]
            if int(c["seed"]) != int(r["seed"]):
                raise ValueError(f"H2H seed mismatch at game_idx={gi}: {c['seed']} vs {r['seed']}")
            pairs.append((c, r))
    if not pairs:
        return {"ref_arm": ref_name, "games": 0}
    return {
        "ref_arm": ref_name,
        "games": len(pairs),
        "graduated": paired_summary_with_mcnemar(
            [float(c["cand_grad"]) for c, _ in pairs],
            [float(r["cand_grad"]) for _, r in pairs],
            binary=True,
        ),
        "all_must6": paired_summary_with_mcnemar(
            [float(c["cand_m6"]) for c, _ in pairs],
            [float(r["cand_m6"]) for _, r in pairs],
            binary=True,
        ),
        "must6_all_unlocked": paired_summary_with_mcnemar(
            [float(c["cand_unlk"]) for c, _ in pairs],
            [float(r["cand_unlk"]) for _, r in pairs],
            binary=True,
        ),
        "all_concerto_lv1": paired_summary_with_mcnemar(
            [float(c["cand_c1"]) for c, _ in pairs],
            [float(r["cand_c1"]) for _, r in pairs],
            binary=True,
        ),
        "tiered_reward": paired_summary_with_mcnemar(
            [float(c["cand_R"]) for c, _ in pairs],
            [float(r["cand_R"]) for _, r in pairs],
            binary=False,
        ),
    }


def _summarize_bucket_records(
    label: str,
    recs: Sequence[Mapping[str, Any]],
    *,
    must6_val: int | str,
    ref_by_idx: Mapping[int, Mapping[str, Any]] | None = None,
    ref_name: str = REF_H2H_ARM,
) -> dict[str, Any]:
    l2w = sum(1 for r in recs if (not r["base_grad"]) and r["cand_grad"])
    w2l = sum(1 for r in recs if r["base_grad"] and (not r["cand_grad"]))
    entry: dict[str, Any] = {
        "bucket": label,
        "must6": must6_val,
        "games": len(recs),
        "graduated": paired_summary_with_mcnemar(
            [float(r["cand_grad"]) for r in recs],
            [float(r["base_grad"]) for r in recs],
            binary=True,
        ),
        "all_must6": paired_summary_with_mcnemar(
            [float(r["cand_m6"]) for r in recs],
            [float(r["base_m6"]) for r in recs],
            binary=True,
        ),
        "must6_all_unlocked": paired_summary_with_mcnemar(
            [float(r["cand_unlk"]) for r in recs],
            [float(r["base_unlk"]) for r in recs],
            binary=True,
        ),
        "all_concerto_lv1": paired_summary_with_mcnemar(
            [float(r["cand_c1"]) for r in recs],
            [float(r["base_c1"]) for r in recs],
            binary=True,
        ),
        "tiered_reward": paired_summary_with_mcnemar(
            [float(r["cand_R"]) for r in recs],
            [float(r["base_R"]) for r in recs],
            binary=False,
        ),
        "L_to_W": l2w,
        "W_to_L": w2l,
    }
    if ref_by_idx is not None:
        ref_recs = [ref_by_idx[int(r["game_idx"])] for r in recs if int(r["game_idx"]) in ref_by_idx]
        if len(ref_recs) == len(recs):
            entry["h2h_vs_ref"] = compute_h2h_summary(recs, ref_recs, ref_name=ref_name)
    return entry


def compute_must6_buckets(
    per_game: Sequence[Mapping[str, Any]],
    *,
    ref_by_idx: Mapping[int, Mapping[str, Any]] | None = None,
    ref_name: str = REF_H2H_ARM,
) -> dict[str, dict[str, Any]]:
    """Compute single must6 buckets (e.g. 10/11/12/13) AND combined 10~12 & 11~12 buckets."""
    by_m6: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in per_game:
        by_m6[int(rec["must6_total"])].append(rec)

    out: dict[str, dict[str, Any]] = {}
    for m6_k in sorted(by_m6):
        out[str(m6_k)] = _summarize_bucket_records(
            str(m6_k), by_m6[m6_k], must6_val=m6_k, ref_by_idx=ref_by_idx, ref_name=ref_name
        )

    for cname, lo, hi in (("10~12", 10, 12), ("11~12", 11, 12)):
        comb = [r for r in per_game if lo <= int(r["must6_total"]) <= hi]
        if comb:
            out[cname] = _summarize_bucket_records(
                cname, comb, must6_val=cname, ref_by_idx=ref_by_idx, ref_name=ref_name
            )
    return out


def _group_h2h_metrics(
    recs: Sequence[Mapping[str, Any]],
    ref_by_idx: Mapping[int, Mapping[str, Any]] | None,
) -> dict[str, Any]:
    g_base = paired_summary_with_mcnemar(
        [float(r["cand_grad"]) for r in recs],
        [float(r["base_grad"]) for r in recs],
        binary=True,
    )
    r_base_diffs = [float(r["cand_R"]) - float(r["base_R"]) for r in recs]
    entry: dict[str, Any] = {
        "games": len(recs),
        "vs_base": {
            "wins": int(g_base["wins"]),
            "losses": int(g_base["losses"]),
            "delta_grad": round(float(g_base["delta"]), 6),
            "ci95_low": round(float(g_base["ci95_low"]), 6),
            "ci95_high": round(float(g_base["ci95_high"]), 6),
            "mcnemar_p": float(g_base["mcnemar_p"]),
            "sum_dR": round(float(sum(r_base_diffs)), 3),
            "mean_dR": round(float(np.mean(r_base_diffs)), 3) if r_base_diffs else 0.0,
        },
    }
    if ref_by_idx is not None:
        pairs = [(r, ref_by_idx[int(r["game_idx"])]) for r in recs if int(r["game_idx"]) in ref_by_idx]
        if pairs:
            g_ref = paired_summary_with_mcnemar(
                [float(c["cand_grad"]) for c, _ in pairs],
                [float(rf["cand_grad"]) for _, rf in pairs],
                binary=True,
            )
            r_ref_diffs = [float(c["cand_R"]) - float(rf["cand_R"]) for c, rf in pairs]
            entry["vs_ref"] = {
                "wins": int(g_ref["wins"]),
                "losses": int(g_ref["losses"]),
                "delta_grad": round(float(g_ref["delta"]), 6),
                "ci95_low": round(float(g_ref["ci95_low"]), 6),
                "ci95_high": round(float(g_ref["ci95_high"]), 6),
                "mcnemar_p": float(g_ref["mcnemar_p"]),
                "sum_dR": round(float(sum(r_ref_diffs)), 3),
                "mean_dR": round(float(np.mean(r_ref_diffs)), 3),
            }
    return entry


def compute_floor_and_set_attribution(
    per_game: Sequence[Mapping[str, Any]],
    *,
    ref_by_idx: Mapping[int, Mapping[str, Any]] | None = None,
    ref_name: str = REF_H2H_ARM,
) -> dict[str, Any]:
    """Compute Floor-bucket (F01-11..F20, NONE) & override_floor_set (ONLY_F19_20/ONLY_F01_18/BOTH/NO_OVR) H2H tables."""
    by_first: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_set: dict[str, list[Mapping[str, Any]]] = defaultdict(list)

    for rec in per_game:
        ovrs = rec.get("overrides", [])
        first_fl = int(ovrs[0]["floor"]) if ovrs else -1
        by_first[_floor_bucket(first_fl)].append(rec)
        by_set[classify_override_floor_set(ovrs)].append(rec)

    first_out: dict[str, Any] = {}
    for bk in FLOOR_BUCKET_ORDER:
        if bk in by_first:
            first_out[bk] = _group_h2h_metrics(by_first[bk], ref_by_idx)
    for bk in sorted(by_first):
        if bk not in first_out:
            first_out[bk] = _group_h2h_metrics(by_first[bk], ref_by_idx)

    set_out: dict[str, Any] = {}
    for sk in FLOOR_SET_ORDER:
        if sk in by_set:
            set_out[sk] = _group_h2h_metrics(by_set[sk], ref_by_idx)

    return {
        "ref_arm": ref_name if ref_by_idx is not None else None,
        "by_first_override_floor": first_out,
        "by_override_floor_set": set_out,
    }


def enrich_suite_h2h_reports(suite_res: dict[str, Any], *, ref_arm: str = REF_H2H_ARM) -> dict[str, Any]:
    """Attach H2H vs ref_arm, combined must6 buckets, and floor/set attribution to every arm in suite_res."""
    arms = suite_res.get("arms", {})
    ref_data = arms.get(ref_arm)
    ref_per_game = ref_data["per_game"] if ref_data is not None else None
    ref_by_idx = {int(r["game_idx"]): r for r in ref_per_game} if ref_per_game is not None else None

    for arm_name, arm_data in arms.items():
        pg = arm_data["per_game"]
        if ref_per_game is not None:
            arm_data["h2h_vs_ref"] = compute_h2h_summary(pg, ref_per_game, ref_name=ref_arm)
        arm_data["must6_buckets"] = compute_must6_buckets(pg, ref_by_idx=ref_by_idx, ref_name=ref_arm)
        arm_data["floor_attribution"] = compute_floor_and_set_attribution(pg, ref_by_idx=ref_by_idx, ref_name=ref_arm)
        event_ovrs = sum(
            1 for r in pg for o in r.get("overrides", []) if str(o.get("phase", "")).upper() == "EVENT"
        )
        arm_data.setdefault("telemetry", {})["event_overrides"] = event_ovrs

    suite_res["ref_h2h_arm"] = ref_arm if ref_per_game is not None else None
    return suite_res


def _fmt_pp_ci(m: Mapping[str, Any]) -> str:
    d = float(m["delta"]) * 100.0
    lo = float(m["ci95_low"]) * 100.0
    hi = float(m["ci95_high"]) * 100.0
    wl = f"{int(m['wins'])}/{int(m['losses'])}"
    p = float(m.get("mcnemar_p", 1.0))
    return f"{d:+.2f}pp [{lo:+.2f},{hi:+.2f}] ({wl}, p={p:.3f})"


def render_probe_markdown(
    suite_results: Sequence[Mapping[str, Any]],
    *,
    ref_arm: str = REF_H2H_ARM,
) -> str:
    """Render comprehensive GPU Probe Markdown report with overall, H2H, must6, floor-bucket & floor-set tables."""
    lines: list[str] = ["# GPU Zero-Leakage Probe Report", ""]
    for sr in suite_results:
        arms = sr["arms"]
        eff_ref = sr.get("ref_h2h_arm") or (ref_arm if ref_arm in arms else None)
        aud = sr.get("audit", {})
        lines.append(
            f"## {sr['probe']} (`{sr['suite']}`, N={sr['games']}, seed_base={sr['seed_base']}, npz=`{sr['npz']}`)"
        )
        lines.append(
            f"- Audit: `zero_leakage={aud.get('zero_leakage', True)}`, `zero_clairvoyance_2ply={aud.get('zero_clairvoyance_2ply', True)}`, "
            f"`blind_seed_blocked={aud.get('blind_seed_blocked', True)}`, `gpu={aud.get('gpu_name', 'CPU')}`, `elapsed={sr.get('elapsed_seconds', 0)}s`"
        )
        lines.append("")

        # 1. Overall table (paired vs Base + H2H vs ref_arm)
        h2h_col = f"H2H vs `{eff_ref}` (95% CI, W/L, p)" if eff_ref else "H2H vs Ref"
        lines.append(
            f"| Arm | grad | Δgrad vs Base (95% CI, W/L, p) | {h2h_col} | m6 | unlk | c1 | R (ΔR) | s/g | trig/g | ovr (EVENT) |"
        )
        lines.append("|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for arm_name, ad in arms.items():
            g = ad["graduated"]
            m6 = ad["all_must6"]
            unlk = ad["must6_all_unlocked"]
            c1 = ad["all_concerto_lv1"]
            r = ad["tiered_reward"]
            tel = ad["telemetry"]
            vs_base = "+0.00pp (0/0)" if arm_name == "base" else _fmt_pp_ci(g)
            if eff_ref and "h2h_vs_ref" in ad and ad["h2h_vs_ref"].get("games", 0) > 0:
                vs_ref = "+0.00pp (0/0)" if arm_name == eff_ref else _fmt_pp_ci(ad["h2h_vs_ref"]["graduated"])
            else:
                vs_ref = "-"
            lines.append(
                f"| `{arm_name}` | {g['cand_mean']*100:.2f}% | {vs_base} | {vs_ref} "
                f"| {m6['cand_mean']*100:.2f}% | {unlk['cand_mean']*100:.2f}% | {c1['cand_mean']*100:.2f}% "
                f"| {r['cand_mean']:.2f} ({r['delta']:+.2f}) | {ad['sec_per_game']:.3f} "
                f"| {tel['triggered_per_game']:.2f} | {tel['override_steps']} ({tel.get('event_overrides', 0)}) |"
            )
        lines.append("")

        # 2. must6 single (10/11/12/13) & combined (10~12, 11~12) bucket table
        first_arm = next(iter(arms.values()))
        all_buckets = list(first_arm.get("must6_buckets", {}).keys())
        if len(all_buckets) > 1 or any(b in ("10~12", "11~12") for b in all_buckets):
            ordered_b = [b for b in sorted(all_buckets, key=lambda x: (1 if "~" in x else 0, x))]
            lines.append(f"### `must6` Single & Combined Buckets (`{sr['suite']}`)")
            lines.append(
                f"| Bucket | N | Arm | grad | Δgrad vs Base (95% CI, W/L, p) | {h2h_col} | m6 | unlk | c1 | R (ΔR) |"
            )
            lines.append("|---|---:|---|---:|---|---|---:|---:|---:|---:|")
            for bk in ordered_b:
                for arm_name, ad in arms.items():
                    bd = ad.get("must6_buckets", {}).get(bk)
                    if not bd:
                        continue
                    bg = bd["graduated"]
                    vs_base = "+0.00pp (0/0)" if arm_name == "base" else _fmt_pp_ci(bg)
                    h2h = bd.get("h2h_vs_ref")
                    if eff_ref and h2h and h2h.get("games", 0) > 0:
                        vs_ref = "+0.00pp (0/0)" if arm_name == eff_ref else _fmt_pp_ci(h2h["graduated"])
                    else:
                        vs_ref = "-"
                    lines.append(
                        f"| `{bk}` | {bd['games']} | `{arm_name}` | {bg['cand_mean']*100:.2f}% | {vs_base} | {vs_ref} "
                        f"| {bd['all_must6']['cand_mean']*100:.2f}% | {bd['must6_all_unlocked']['cand_mean']*100:.2f}% "
                        f"| {bd['all_concerto_lv1']['cand_mean']*100:.2f}% "
                        f"| {bd['tiered_reward']['cand_mean']:.2f} ({bd['tiered_reward']['delta']:+.2f}) |"
                    )
            lines.append("")

        # 3. Floor-bucket & override_floor_set H2H tables for each non-base search arm
        search_arms = [a for a in arms if a != "base"]
        if search_arms:
            lines.append(f"### Floor-Bucket & `override_floor_set` H2H Attribution (`{sr['suite']}`)")
            for arm_name in search_arms:
                fa = arms[arm_name].get("floor_attribution", {})
                by_first = fa.get("by_first_override_floor", {})
                by_set = fa.get("by_override_floor_set", {})
                lines.append(f"#### Arm `{arm_name}`")
                lines.append("| Dimension | Bucket | N | vs Base W/L (p, sum_dR) | vs Ref W/L (p, sum_dR) |")
                lines.append("|---|---|---:|---|---|")
                for bk in FLOOR_BUCKET_ORDER:
                    if bk not in by_first:
                        continue
                    d = by_first[bk]
                    vb = d["vs_base"]
                    vr = d.get("vs_ref")
                    vb_s = f"{vb['wins']}/{vb['losses']} (p={vb['mcnemar_p']:.3f}, {vb['sum_dR']:+.1f})"
                    vr_s = (
                        f"{vr['wins']}/{vr['losses']} (p={vr['mcnemar_p']:.3f}, {vr['sum_dR']:+.1f})"
                        if vr is not None
                        else "-"
                    )
                    lines.append(f"| `first_ovr_floor` | `{bk}` | {d['games']} | {vb_s} | {vr_s} |")
                for sk in FLOOR_SET_ORDER:
                    if sk not in by_set:
                        continue
                    d = by_set[sk]
                    vb = d["vs_base"]
                    vr = d.get("vs_ref")
                    vb_s = f"{vb['wins']}/{vb['losses']} (p={vb['mcnemar_p']:.3f}, {vb['sum_dR']:+.1f})"
                    vr_s = (
                        f"{vr['wins']}/{vr['losses']} (p={vr['mcnemar_p']:.3f}, {vr['sum_dR']:+.1f})"
                        if vr is not None
                        else "-"
                    )
                    lines.append(f"| `override_floor_set` | `{sk}` | {d['games']} | {vb_s} | {vr_s} |")
                lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ============================================================================
# Shard Merging & Parallel Worker Helpers
# ============================================================================

def _merge_nested_counts(dst: dict[str, dict[str, int]], src: dict[str, dict[str, int]]) -> None:
    for k, d in src.items():
        cur = dst.setdefault(k, {"decisions": 0, "triggered": 0, "overrides": 0, "timeouts": 0})
        for f, v in d.items():
            cur[f] = cur.get(f, 0) + int(v)


def _assemble_arm_result(
    arm_name: str,
    config_summary: dict[str, Any],
    shards: list[dict[str, Any]],
    elapsed: float,
) -> dict[str, Any]:
    per_game: list[dict[str, Any]] = []
    cand_pot_eff: list[int] = []
    cand_conc_sum: list[int] = []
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
    inner_searches_total = 0
    inner_overrides_total = 0
    inner_max_batch = 0
    max_batch_seen = 0
    has_inner = False

    for sh in shards:
        per_game.extend(sh["per_game"])
        cand_pot_eff.extend(sh["cand_pot_eff"])
        cand_conc_sum.extend(sh["cand_conc_sum"])
        all_step_ms.extend(sh["all_step_ms"])
        trig_step_ms.extend(sh["trig_step_ms"])
        decision_steps += int(sh["decision_steps"])
        triggered_steps += int(sh["triggered_steps"])
        override_steps += int(sh["override_steps"])
        deadline_hits += int(sh["deadline_hits"])
        stage2_steps += int(sh["stage2_steps"])
        rollout_steps_sum += int(sh["rollout_steps_sum"])
        nn_forwards_sum += int(sh["nn_forwards_sum"])
        _merge_nested_counts(phase_stats, sh["phase_stats"])
        _merge_nested_counts(floor_stats, sh["floor_stats"])
        if "max_batch_seen" in sh:
            max_batch_seen = max(max_batch_seen, int(sh["max_batch_seen"]))
        if "inner_searches_total" in sh:
            has_inner = True
            inner_searches_total += int(sh["inner_searches_total"])
            inner_overrides_total += int(sh["inner_overrides_total"])
            inner_max_batch = max(inner_max_batch, int(sh["inner_max_batch"]))

    per_game.sort(key=lambda r: int(r["game_idx"]))
    n = len(per_game)
    all_ms = np.asarray(all_step_ms, dtype=np.float64)
    tr_ms = np.asarray(trig_step_ms, dtype=np.float64)
    event_ovrs = sum(
        1 for r in per_game for o in r.get("overrides", []) if str(o.get("phase", "")).upper() == "EVENT"
    )

    telemetry: dict[str, Any] = {
        "decision_steps": decision_steps,
        "triggered_steps": triggered_steps,
        "triggered_per_game": round(triggered_steps / max(1, n), 2),
        "trigger_rate": round(triggered_steps / max(1, decision_steps), 4),
        "stage2_steps": stage2_steps,
        "override_steps": override_steps,
        "event_overrides": event_ovrs,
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
    }
    if max_batch_seen > 0:
        telemetry["max_gpu_batch_seen"] = max_batch_seen
    if has_inner:
        telemetry["inner_searches_total"] = inner_searches_total
        telemetry["inner_overrides_total"] = inner_overrides_total
        telemetry["inner_max_batch"] = inner_max_batch

    return {
        "arm_name": arm_name,
        "config": config_summary,
        "games": n,
        "elapsed_seconds": round(elapsed, 3),
        "sec_per_game": round(elapsed / max(1, n), 4),
        "graduated": paired_summary_with_mcnemar(
            [float(r["cand_grad"]) for r in per_game], [float(r["base_grad"]) for r in per_game], binary=True
        ),
        "all_must6": paired_summary_with_mcnemar(
            [float(r["cand_m6"]) for r in per_game], [float(r["base_m6"]) for r in per_game], binary=True
        ),
        "must6_all_unlocked": paired_summary_with_mcnemar(
            [float(r["cand_unlk"]) for r in per_game], [float(r["base_unlk"]) for r in per_game], binary=True
        ),
        "all_concerto_lv1": paired_summary_with_mcnemar(
            [float(r["cand_c1"]) for r in per_game], [float(r["base_c1"]) for r in per_game], binary=True
        ),
        "tiered_reward": paired_summary_with_mcnemar(
            [float(r["cand_R"]) for r in per_game], [float(r["base_R"]) for r in per_game], binary=False
        ),
        "avg_pot_effective": round(float(np.mean(cand_pot_eff)), 3) if cand_pot_eff else 0.0,
        "avg_concerto_level_sum": round(float(np.mean(cand_conc_sum)), 3) if cand_conc_sum else 0.0,
        "telemetry": telemetry,
        "win_flips": extract_win_flips(per_game),
        "must6_buckets": compute_must6_buckets(per_game),
        "per_game": per_game,
    }


def _shard_indices(n: int, num_workers: int) -> list[list[int]]:
    w = max(1, min(num_workers, n))
    buckets: list[list[int]] = [[] for _ in range(w)]
    for i in range(n):
        buckets[i % w].append(i)
    return [b for b in buckets if b]


# ============================================================================
# Spawn-safe Worker Functions
# ============================================================================

def _worker_run_base(args: dict[str, Any]) -> dict[str, Any]:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld

    rules = JointWorld().config.rules
    suite_tasks = build_eval_suites(args["total_games"], args["seed_base"], rules)[args["suite_name"]]
    np_pol = BatchedNumpyPolicy.load(args["npz_path"], pretranspose=True, compute_dtype="float32")
    budget = ModifierBudget(5, 15)

    per_game: list[dict[str, Any]] = []
    cand_pot_eff: list[int] = []
    cand_conc_sum: list[int] = []
    step_ms: list[float] = []
    decision_steps = 0

    for i in args["indices"]:
        tid, pools, setup, obj_cfg = suite_tasks[i]
        ep_seed = int(args["seed_base"]) + i
        m6_total = sum(1 for row in pools for v in row if int(v) == 6)
        ep = make_fast_joint_episode(pools, seed=ep_seed, setup=setup, name=tid, group="eval_base")
        while not ep.done:
            if len(ep.actions) == 1:
                ep.step(ep.actions[0])
                continue
            ts = time.perf_counter()
            feat = encode_joint_menu(ep.state, ep.actions, rules, budget, use_fast_cpp=True)
            pred = np_pol.predict_encoded(feat)
            act_i = int(np.argmax(pred["q"]))
            step_ms.append((time.perf_counter() - ts) * 1000.0)
            decision_steps += 1
            ep.step(ep.actions[act_i])
        ev = evaluate_terminal_state(
            ep.state.core.H, ep.state.core.pools, ep.state.notes,
            ep.state.setup.main_disc_ids, rules, budget, obj_cfg,
        )
        cand_pot_eff.append(int(ev.mod_potential_effective))
        cand_conc_sum.append(int(ev.mod_concerto_level_sum))
        unlk = bool(ev.mod_must6_unlocked == ev.raw_must6_total)
        per_game.append({
            "game_idx": i,
            "seed": ep_seed,
            "team_id": tid,
            "must6_total": m6_total,
            "base_grad": bool(ev.mod_graduated),
            "cand_grad": bool(ev.mod_graduated),
            "base_m6": bool(ev.mod_all_must6),
            "cand_m6": bool(ev.mod_all_must6),
            "base_unlk": unlk,
            "cand_unlk": unlk,
            "base_c1": bool(ev.mod_all_concerto_lv1),
            "cand_c1": bool(ev.mod_all_concerto_lv1),
            "base_R": round(float(ev.tiered_reward), 3),
            "cand_R": round(float(ev.tiered_reward), 3),
            "dR": 0.0,
            "triggered": 0,
            "overrides": [],
        })

    return {
        "per_game": per_game,
        "cand_pot_eff": cand_pot_eff,
        "cand_conc_sum": cand_conc_sum,
        "all_step_ms": step_ms,
        "trig_step_ms": [],
        "decision_steps": decision_steps,
        "triggered_steps": 0,
        "override_steps": 0,
        "deadline_hits": 0,
        "stage2_steps": 0,
        "rollout_steps_sum": 0,
        "nn_forwards_sum": 0,
        "phase_stats": {},
        "floor_stats": {},
    }


_2PLY_WORKER_CTX: dict[str, Any] = {}


def _init_2ply_worker(args: dict[str, Any]) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch
    from stellalab.torch_batch_policy import BatchedTorchPolicy

    torch.set_num_threads(1)
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld

    rules = JointWorld().config.rules
    suite_tasks = build_eval_suites(args["total_games"], args["seed_base"], rules)[args["suite_name"]]
    np_pol = BatchedNumpyPolicy.load(args["npz_path"], pretranspose=True, compute_dtype="float32")
    pt_pol = BatchedTorchPolicy.load(args["npz_path"], device=args["device"], use_fp16_gemm=args["use_fp16"])

    cfg = make_gpu_arm_config(
        "2ply_f19_20",
        two_ply_min_floor=int(args["two_ply_min_floor"]),
        force_include_lv0_must6=bool(args["force_include_lv0_must6"]),
        m_outer=int(args["m_outer"]),
        k2=int(args["k2"]),
        m_inner=int(args["m_inner"]),
        inner_q_gap=float(args["inner_q_gap"]),
        max_gpu_batch=2048,
    )
    assert isinstance(cfg, TwoPlyMCTSConfig)
    searcher = TwoPlyZeroClairvoyanceSearcher(np_pol, pt_pol, rules, cfg)
    _2PLY_WORKER_CTX.clear()
    _2PLY_WORKER_CTX.update({
        "rules": rules,
        "suite_tasks": suite_tasks,
        "searcher": searcher,
        "budget": ModifierBudget(5, 15),
        "seed_base": int(args["seed_base"]),
        "base_by_idx": args["base_by_idx"],
    })


def _run_2ply_indices(
    indices: Sequence[int],
    rules: Any,
    suite_tasks: Sequence[Any],
    searcher: TwoPlyZeroClairvoyanceSearcher,
    budget: ModifierBudget,
    seed_base: int,
    base_by_idx: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    searcher.reset_telemetry()
    per_game: list[dict[str, Any]] = []
    cand_pot_eff: list[int] = []
    cand_conc_sum: list[int] = []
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

    for i in indices:
        tid, pools, setup, obj_cfg = suite_tasks[i]
        ep_seed = int(seed_base) + i
        m6_total = sum(1 for row in pools for v in row if int(v) == 6)
        br = base_by_idx[i]

        ep_s = make_fast_joint_episode(pools, seed=ep_seed, setup=setup, name=tid, group="eval_2ply_f19_20")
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
            fs = floor_stats.setdefault(str(fl), {"decisions": 0, "triggered": 0, "overrides": 0, "timeouts": 0})
            fs["decisions"] += 1

            if dec.search_triggered:
                triggered_steps += 1
                game_trigs += 1
                ps["triggered"] += 1
                fs["triggered"] += 1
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
                    game_overrides.append({
                        "floor": fl,
                        "phase": ph,
                        "trigger_reason": dec.trigger_reason,
                        "base_kind": str(ep_s.actions[dec.base_action_index].kind),
                        "chosen_kind": str(ep_s.actions[dec.action_index].kind),
                        "z": round(float(dec.chosen_z), 3),
                        "elapsed_ms": round(float(dec.elapsed_ms), 2),
                    })
            ep_s.step(ep_s.actions[dec.action_index])

        c_ev = evaluate_terminal_state(
            ep_s.state.core.H, ep_s.state.core.pools, ep_s.state.notes,
            ep_s.state.setup.main_disc_ids, rules, budget, obj_cfg,
        )
        cand_pot_eff.append(int(c_ev.mod_potential_effective))
        cand_conc_sum.append(int(c_ev.mod_concerto_level_sum))
        per_game.append({
            "game_idx": i,
            "seed": ep_seed,
            "team_id": tid,
            "must6_total": m6_total,
            "base_grad": bool(br["base_grad"]),
            "cand_grad": bool(c_ev.mod_graduated),
            "base_m6": bool(br["base_m6"]),
            "cand_m6": bool(c_ev.mod_all_must6),
            "base_unlk": bool(br["base_unlk"]),
            "cand_unlk": bool(c_ev.mod_must6_unlocked == c_ev.raw_must6_total),
            "base_c1": bool(br["base_c1"]),
            "cand_c1": bool(c_ev.mod_all_concerto_lv1),
            "base_R": float(br["base_R"]),
            "cand_R": round(float(c_ev.tiered_reward), 3),
            "dR": round(float(c_ev.tiered_reward) - float(br["base_R"]), 3),
            "triggered": game_trigs,
            "overrides": game_overrides,
        })

    return {
        "per_game": per_game,
        "cand_pot_eff": cand_pot_eff,
        "cand_conc_sum": cand_conc_sum,
        "all_step_ms": all_step_ms,
        "trig_step_ms": trig_step_ms,
        "decision_steps": decision_steps,
        "triggered_steps": triggered_steps,
        "override_steps": override_steps,
        "deadline_hits": deadline_hits,
        "stage2_steps": stage2_steps,
        "rollout_steps_sum": rollout_steps_sum,
        "nn_forwards_sum": nn_forwards_sum,
        "phase_stats": phase_stats,
        "floor_stats": floor_stats,
        "inner_searches_total": int(searcher.inner_searches_total),
        "inner_overrides_total": int(searcher.inner_overrides_total),
        "inner_max_batch": int(searcher.inner_max_batch),
    }


def _run_2ply_chunk(indices: list[int]) -> dict[str, Any]:
    ctx = _2PLY_WORKER_CTX
    return _run_2ply_indices(
        indices,
        ctx["rules"],
        ctx["suite_tasks"],
        ctx["searcher"],
        ctx["budget"],
        ctx["seed_base"],
        ctx["base_by_idx"],
    )


def _worker_run_2ply(args: dict[str, Any]) -> dict[str, Any]:
    _init_2ply_worker(args)
    return _run_2ply_chunk(list(args["indices"]))


def _execute_2ply_dynamic(
    init_payload: dict[str, Any],
    total_games: int,
    num_workers: int,
    chunk_size: int,
    label: str,
) -> list[dict[str, Any]]:
    w = max(1, min(int(num_workers), int(total_games)))
    csize = max(1, int(chunk_size))
    chunks = [list(range(start, min(total_games, start + csize))) for start in range(0, total_games, csize)]
    if w == 1 or len(chunks) <= 1:
        p = dict(init_payload)
        p["indices"] = list(range(total_games))
        return [_worker_run_2ply(p)]

    ctx = mp.get_context("spawn")
    results: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    games_done = 0
    report_every = max(1, len(chunks) // 8)
    with ProcessPoolExecutor(
        max_workers=w,
        mp_context=ctx,
        initializer=_init_2ply_worker,
        initargs=(init_payload,),
    ) as ex:
        futs = [ex.submit(_run_2ply_chunk, ch) for ch in chunks]
        for idx_done, f in enumerate(as_completed(futs), start=1):
            sh = f.result()
            results.append(sh)
            games_done += len(sh["per_game"])
            if idx_done % report_every == 0 or idx_done == len(chunks):
                dt = time.perf_counter() - t0
                eta = (dt / max(1, games_done)) * (total_games - games_done)
                print(
                    f"    [{label}] {games_done}/{total_games} games done ({dt:.1f}s, ~{eta:.0f}s ETA, {w}W)",
                    flush=True,
                )
    return results


def _worker_run_lockstep_arm(args: dict[str, Any]) -> dict[str, Any]:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch
    from stellalab.torch_batch_policy import BatchedTorchPolicy

    torch.set_num_threads(1)
    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld

    rules = JointWorld().config.rules
    suite_tasks = build_eval_suites(args["total_games"], args["seed_base"], rules)[args["suite_name"]]
    np_pol = BatchedNumpyPolicy.load(args["npz_path"], pretranspose=True, compute_dtype="float32")
    pt_pol = BatchedTorchPolicy.load(args["npz_path"], device=args["device"], use_fp16_gemm=args["use_fp16"])

    arm_name = str(args["arm_name"])
    cfg = make_gpu_arm_config(
        arm_name,
        force_include_lv0_must6=bool(args["force_include_lv0_must6"]),
        min_dc1_guard=args.get("min_dc1_guard"),
    )
    assert isinstance(cfg, FullM128Config)
    searcher = TorchFullTowerSearcher(np_pol, pt_pol, rules, cfg)
    base_by_idx = args["base_by_idx"]

    shard_items = []
    for i in args["indices"]:
        tid, pools, setup, obj_cfg = suite_tasks[i]
        shard_items.append((i, int(args["seed_base"]) + i, tid, pools, setup, obj_cfg, base_by_idx[i]))

    return run_full_m128_lockstep_shard(
        searcher, shard_items, (5, 15), rules,
        lockstep_games=int(args["lockstep_games"]),
        max_gpu_batch=2048,
        arm_tag=arm_name,
    )


def _execute_pool(fn, payloads: list[dict[str, Any]], label: str) -> list[dict[str, Any]]:
    if len(payloads) == 1:
        return [fn(payloads[0])]
    ctx = mp.get_context("spawn")
    results: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=len(payloads), mp_context=ctx) as ex:
        futs = [ex.submit(fn, p) for p in payloads]
        done_n = 0
        for f in as_completed(futs):
            results.append(f.result())
            done_n += 1
            print(f"    [{label}] worker {done_n}/{len(payloads)} done ({time.perf_counter()-t0:.1f}s)", flush=True)
    return results


# ============================================================================
# Parity & Throughput Micro-Benchmark
# ============================================================================

def collect_real_menus(
    rules: Any,
    np_policy: BatchedNumpyPolicy,
    n_games: int = 4,
    seed_base: int = DEV_SEED,
    *,
    unlock_blind: bool = False,
) -> tuple[list[dict], list[bool]]:
    guard_seed_base(seed_base, unlock_blind=unlock_blind)
    suites = build_eval_suites(n_games, seed_base, rules)
    tasks = suites["light_dust_guide"]
    budget = ModifierBudget(5, 15)
    menus: list[dict] = []
    is_tail: list[bool] = []
    for i, (tid, pools, setup, _obj) in enumerate(tasks):
        ep = make_fast_joint_episode(pools, seed=seed_base + i, setup=setup, name=tid, group="parity")
        while not ep.done:
            if len(ep.actions) == 1:
                ep.step(ep.actions[0])
                continue
            feat = encode_joint_menu(ep.state, ep.actions, rules, budget, use_fast_cpp=True)
            menus.append(feat)
            core = ep.state.core
            tail_hit = bool(
                int(core.floor) == 20
                and int(core.coins) <= np_policy.max_coins
                and str(core.phase) in ("SHOP", "PAGE", "ENHANCE_PAGE")
            )
            is_tail.append(tail_hit)
            pred = np_policy.predict_encoded(feat)
            ep.step(ep.actions[int(np.argmax(pred["q"]))])
    return menus, is_tail


def run_parity_and_throughput(
    rules: Any,
    npz_ld: Path,
    npz_univ: Path,
    device: str,
    use_fp16: bool,
) -> dict[str, Any]:
    import torch
    from stellalab.torch_batch_policy import BatchedTorchPolicy

    results: dict[str, Any] = {"device": device, "use_fp16_gemm": use_fp16, "models": {}, "throughput": {}}
    for label, npz_path in (("light_dust_rsi_v2", npz_ld), ("universal_joint_v2", npz_univ)):
        np_pol = BatchedNumpyPolicy.load(npz_path, pretranspose=True, compute_dtype="float32")
        pt_pol = BatchedTorchPolicy.load(npz_path, device=device, use_fp16_gemm=use_fp16)

        menus, is_tail = collect_real_menus(rules, np_pol, n_games=4, seed_base=DEV_SEED)
        tail_idx = [i for i, f in enumerate(is_tail) if f]
        non_tail_idx = [i for i, f in enumerate(is_tail) if not f]
        step = max(1, len(non_tail_idx) // 120)
        sel_idx = sorted(set(tail_idx + non_tail_idx[::step]))
        sel_menus = [menus[i] for i in sel_idx]
        sel_tail = [is_tail[i] for i in sel_idx]

        batch = collate_encoded_menus(sel_menus)
        ref = np_pol.predict_batch(
            batch.pure_rows, batch.pure_offsets, batch.cond_state,
            batch.cond_actions, batch.joint_to_pure, batch.act_offsets,
            rollout_only=False,
        )
        got = pt_pol.predict_batch(
            batch.pure_rows, batch.pure_offsets, batch.cond_state,
            batch.cond_actions, batch.joint_to_pure, batch.act_offsets,
            rollout_only=False,
        )
        got_ro = pt_pol.predict_batch(
            batch.pure_rows, batch.pure_offsets, batch.cond_state,
            batch.cond_actions, batch.joint_to_pure, batch.act_offsets,
            rollout_only=True,
        )

        dq = np.abs(got["q"] - ref["q"])
        dv = np.abs(got["v_state"] - ref["v_state"])
        dp = np.abs(got["state_probs"][:, 0] - ref["state_probs"][:, 0])

        b = len(sel_menus)
        agree_full = 0
        agree_ro = 0
        tail_dq_list = []
        for bi in range(b):
            a0, a1 = int(batch.act_offsets[bi]), int(batch.act_offsets[bi + 1])
            ref_a = int(np.argmax(ref["q"][a0:a1]))
            got_a = int(np.argmax(got["q"][a0:a1]))
            ro_a = int(got_ro["chosen"][bi])
            if got_a == ref_a:
                agree_full += 1
            if ro_a == ref_a:
                agree_ro += 1
            if sel_tail[bi]:
                tail_dq_list.append(float(dq[a0:a1].max()))

        results["models"][label] = {
            "num_menus": b,
            "num_actions": int(batch.act_offsets[-1]),
            "tail_domain_menus": len(tail_dq_list),
            "max_abs_dQ": round(float(dq.max()), 6),
            "mean_abs_dQ": round(float(dq.mean()), 6),
            "p99_abs_dQ": round(float(np.percentile(dq, 99)), 6),
            "tail_max_abs_dQ": round(float(max(tail_dq_list)), 6) if tail_dq_list else 0.0,
            "max_abs_dV": round(float(dv.max()), 6),
            "max_abs_dP_grad": round(float(dp.max()), 6),
            "argmax_agree_pct": round(100.0 * agree_full / max(1, b), 3),
            "rollout_only_argmax_agree_pct": round(100.0 * agree_ro / max(1, b), 3),
        }
        print(f"[PARITY {label}] {json.dumps(results['models'][label])}", flush=True)

        if label == "light_dust_rsi_v2":
            for bs in (64, 256, 512, 1024, 2048):
                reps = [sel_menus[i % len(sel_menus)] for i in range(bs)]
                b_enc = collate_encoded_menus(reps)
                for _ in range(3):
                    pt_pol.choose_actions_batch(
                        b_enc.pure_rows, b_enc.pure_offsets, b_enc.cond_state,
                        b_enc.cond_actions, b_enc.joint_to_pure, b_enc.act_offsets,
                    )
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                n_iters = 20
                t0 = time.perf_counter()
                for _ in range(n_iters):
                    pt_pol.choose_actions_batch(
                        b_enc.pure_rows, b_enc.pure_offsets, b_enc.cond_state,
                        b_enc.cond_actions, b_enc.joint_to_pure, b_enc.act_offsets,
                    )
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
                results["throughput"][f"B={bs}"] = {
                    "ms_per_batch": round(dt_ms, 3),
                    "menus_per_sec": round(bs * 1000.0 / dt_ms, 1),
                }
            print(f"[THROUGHPUT] {json.dumps(results['throughput'])}", flush=True)
    return results


def _choose_worker_counts(
    cpus: int,
    vram_gb: float,
    lockstep_override: int | None = None,
    lockstep_workers_override: int | None = None,
    two_ply_workers_override: int | None = None,
) -> dict[str, int]:
    w_base = min(6, max(1, cpus // 2))
    if vram_gb >= 40.0:
        w_lock = min(6, max(1, cpus // 2))
        w_2ply = min(8, max(1, cpus // 2))
        lockstep_g = 32
    elif vram_gb >= 20.0:
        w_lock = 3
        w_2ply = 4
        lockstep_g = 32
    else:
        w_lock = 1
        w_2ply = 2
        lockstep_g = 16
    if lockstep_override is not None and lockstep_override > 0:
        lockstep_g = int(lockstep_override)
    if lockstep_workers_override is not None and lockstep_workers_override > 0:
        w_lock = int(lockstep_workers_override)
    if two_ply_workers_override is not None and two_ply_workers_override > 0:
        w_2ply = int(two_ply_workers_override)
    return {"base": w_base, "lockstep": w_lock, "2ply": w_2ply, "lockstep_g": lockstep_g}


def _config_summary_for_arm(
    arm_name: str,
    cfg: FullM128Config | TwoPlyMCTSConfig | None,
    device: str,
    use_fp16: bool,
    n_workers: int,
    lockstep_g: int,
) -> dict[str, Any]:
    if cfg is None:
        return {"policy": "BatchedNumpyPolicy_FP32_greedy"}
    if isinstance(cfg, TwoPlyMCTSConfig):
        return {
            "preset": arm_name,
            "floors": f"F{cfg.min_floor}~{cfg.max_floor}",
            "phases": list(cfg.enabled_phases),
            "force_include_lv0_must6": cfg.force_include_lv0_must6,
            "k1": cfg.k1,
            "m_outer": cfg.m_outer,
            "k2": cfg.k2,
            "m_inner": cfg.m_inner,
            "inner_q_gap": cfg.inner_q_gap,
            "max_q_gap_by_phase": dict(cfg.max_q_gap_by_phase),
            "max_gpu_batch": cfg.max_gpu_batch,
            "zero_clairvoyance": True,
            "budget_ms": cfg.budget_ms,
            "backend": f"BatchedTorchPolicy_{device}_fp16={use_fp16}_x{n_workers}W",
        }
    return {
        "preset": arm_name,
        "floors": f"F{cfg.min_floor}~{cfg.max_floor}",
        "phases": list(cfg.enabled_phases),
        "force_include_lv0_must6": cfg.force_include_lv0_must6,
        "top_k": cfg.top_k,
        "max_candidate_q_gap": cfg.max_candidate_q_gap,
        "m1": cfg.m1,
        "m2": cfg.m2,
        "floor_schedule": [list(x) for x in cfg.floor_schedule] if cfg.floor_schedule else None,
        "max_q_gap_by_phase": dict(cfg.max_q_gap_by_phase),
        "zgate": "fixed_v31" if cfg.fixed_zgate is not None else "segmented_strict_p_grad",
        "min_dc1_guard": cfg.min_dc1_guard,
        "budget_ms": cfg.budget_ms,
        "backend": f"BatchedTorchPolicy_{device}_fp16={use_fp16}_x{n_workers}W_lockstep{lockstep_g}",
    }


def run_probe_suite_parallel(
    probe_name: str,
    suite_name: str,
    npz_path: Path,
    games: int,
    seed_base: int,
    device: str,
    use_fp16: bool,
    w_cfg: dict[str, int],
    *,
    arms: Sequence[str] = WAVE2_ARM_PRESETS,
    two_ply_min_floor: int = 19,
    force_include_lv0_must6: bool = True,
    min_dc1_guard: float | None = -0.02,
    m_outer: int = 32,
    k2: int = 2,
    m_inner: int = 16,
    inner_q_gap: float = 0.22,
    two_ply_chunk_size: int = 4,
    unlock_blind: bool = False,
) -> dict[str, Any]:
    import torch

    guard_seed_base(seed_base, unlock_blind=unlock_blind)
    requested_arms = [a.strip().lower() for a in arms if a.strip()]
    for a in requested_arms:
        if a not in WAVE2_ARM_PRESETS:
            raise ValueError(f"Unknown arm={a!r}; expected subset of {WAVE2_ARM_PRESETS}")
    if "base" not in requested_arms:
        requested_arms = ["base"] + requested_arms

    t_suite = time.perf_counter()
    print(
        f"\n=== {probe_name} | suite={suite_name} | N={games} | arms={requested_arms} | npz={npz_path.name} | workers={w_cfg} ===",
        flush=True,
    )

    arm_results: dict[str, dict[str, Any]] = {}

    # 1. Always run Base first so every search arm is paired against identical seeds
    t0 = time.perf_counter()
    eff_w_base = 1 if games <= 16 else w_cfg["base"]
    sh_base_idx = _shard_indices(games, eff_w_base)
    base_payloads = [
        {"total_games": games, "seed_base": seed_base, "suite_name": suite_name, "npz_path": str(npz_path), "indices": idxs}
        for idxs in sh_base_idx
    ]
    sh_base = _execute_pool(_worker_run_base, base_payloads, "base")
    arm0_res = _assemble_arm_result("base", {"policy": "BatchedNumpyPolicy_FP32_greedy"}, sh_base, time.perf_counter() - t0)
    arm_results["base"] = arm0_res
    base_by_idx = {int(r["game_idx"]): r for r in arm0_res["per_game"]}
    print(
        f"  [base] {arm0_res['elapsed_seconds']:.2f}s ({arm0_res['sec_per_game']:.3f}s/g) | "
        f"grad={arm0_res['graduated']['base_mean']*100:.2f}% | m6={arm0_res['all_must6']['base_mean']*100:.2f}% | "
        f"unlk={arm0_res['must6_all_unlocked']['base_mean']*100:.2f}% | c1={arm0_res['all_concerto_lv1']['base_mean']*100:.2f}% | "
        f"R={arm0_res['tiered_reward']['base_mean']:.2f}",
        flush=True,
    )

    # 2. Run all requested GPU search arms
    for arm_name in requested_arms:
        if arm_name == "base":
            continue
        t_arm = time.perf_counter()
        if arm_name == "2ply_f19_20":
            eff_w2 = max(1, min(w_cfg["2ply"], games))
            init_payload = {
                "total_games": games,
                "seed_base": seed_base,
                "suite_name": suite_name,
                "npz_path": str(npz_path),
                "base_by_idx": base_by_idx,
                "device": device,
                "use_fp16": use_fp16,
                "two_ply_min_floor": two_ply_min_floor,
                "force_include_lv0_must6": force_include_lv0_must6,
                "m_outer": m_outer,
                "k2": k2,
                "m_inner": m_inner,
                "inner_q_gap": inner_q_gap,
            }
            shards = _execute_2ply_dynamic(
                init_payload,
                games,
                eff_w2,
                two_ply_chunk_size,
                arm_name,
            )
            cfg_obj = make_gpu_arm_config(
                arm_name,
                two_ply_min_floor=two_ply_min_floor,
                force_include_lv0_must6=force_include_lv0_must6,
                m_outer=m_outer,
                k2=k2,
                m_inner=m_inner,
                inner_q_gap=inner_q_gap,
            )
            res = _assemble_arm_result(
                arm_name,
                _config_summary_for_arm(arm_name, cfg_obj, device, use_fp16, eff_w2, w_cfg["lockstep_g"]),
                shards,
                time.perf_counter() - t_arm,
            )
        else:
            min_games_per_w = 8 if arm_name == "full_m128_no_event" else 16
            eff_w = min(w_cfg["lockstep"], max(1, games // min_games_per_w))
            sh_idx = _shard_indices(games, eff_w)
            eff_dc1 = min_dc1_guard if arm_name == "full_m128_no_event" else None
            payloads = [
                {
                    "arm_name": arm_name,
                    "total_games": games,
                    "seed_base": seed_base,
                    "suite_name": suite_name,
                    "npz_path": str(npz_path),
                    "indices": idxs,
                    "base_by_idx": base_by_idx,
                    "device": device,
                    "use_fp16": use_fp16,
                    "lockstep_games": w_cfg["lockstep_g"],
                    "force_include_lv0_must6": force_include_lv0_must6,
                    "min_dc1_guard": eff_dc1,
                }
                for idxs in sh_idx
            ]
            shards = _execute_pool(_worker_run_lockstep_arm, payloads, arm_name)
            cfg_obj = make_gpu_arm_config(
                arm_name,
                force_include_lv0_must6=force_include_lv0_must6,
                min_dc1_guard=eff_dc1,
            )
            res = _assemble_arm_result(
                arm_name,
                _config_summary_for_arm(arm_name, cfg_obj, device, use_fp16, len(sh_idx), w_cfg["lockstep_g"]),
                shards,
                time.perf_counter() - t_arm,
            )

        arm_results[arm_name] = res
        g = res["graduated"]
        tel = res["telemetry"]
        extra = ""
        if "inner_searches_total" in tel:
            extra = (
                f" in_srch={tel['inner_searches_total']} in_ovr={tel['inner_overrides_total']} "
                f"in_maxB={tel['inner_max_batch']}"
            )
        elif "max_gpu_batch_seen" in tel:
            extra = f" maxB={tel['max_gpu_batch_seen']}"
        print(
            f"  [{arm_name}] {res['elapsed_seconds']:.1f}s ({res['sec_per_game']:.3f}s/g) | "
            f"grad {g['base_mean']*100:.2f}%->{g['cand_mean']*100:.2f}% ({g['delta']*100:+.2f}pp, "
            f"W/L={g['wins']}/{g['losses']}, p={g['mcnemar_p']:.3f}) | "
            f"R {res['tiered_reward']['base_mean']:.2f}->{res['tiered_reward']['cand_mean']:.2f} | "
            f"trig/g={tel['triggered_per_game']} ovr={tel['override_steps']} ev_ovr={tel['event_overrides']}{extra}",
            flush=True,
        )

    suite_out = {
        "probe": probe_name,
        "suite": suite_name,
        "npz": npz_path.name,
        "mode": "pot5_note15",
        "seed_base": int(seed_base),
        "games": int(games),
        "audit": {
            "zero_leakage": True,
            "public_state_only": True,
            "zero_clairvoyance_2ply": True,
            "strict_live_events": True,
            "event_overrides_disabled": True,
            "force_include_lv0_must6": bool(force_include_lv0_must6),
            "blind_seed_blocked": not bool(unlock_blind),
            "is_blind_eval": bool(unlock_blind),
            "device": device,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "use_fp16_gemm": use_fp16,
            "workers": w_cfg,
        },
        "elapsed_seconds": round(time.perf_counter() - t_suite, 2),
        "arms": arm_results,
    }
    return enrich_suite_h2h_reports(suite_out, ref_arm=REF_H2H_ARM)


# ============================================================================
# CLI Entrypoint
# ============================================================================

def _parse_csv_or_list(items: Sequence[str]) -> list[str]:
    out: list[str] = []
    for it in items:
        for tok in str(it).split(","):
            t = tok.strip()
            if t:
                out.append(t)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GPU Zero-Leakage Lockstep Probe & Evaluation Driver")
    p.add_argument("--mode", choices=("parity_bench", "full_probe"), default="full_probe")
    p.add_argument("--out-dir", type=Path, default=Path("/content/wave2_out"))
    p.add_argument("--npz-ld", type=Path, default=REPO_ROOT / "artifacts" / "exports" / "stella_light_dust_rsi_v2.npz")
    p.add_argument("--npz-univ", type=Path, default=REPO_ROOT / "artifacts" / "exports" / "stella_universal_joint_v2.npz")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--no-fp16", action="store_true")
    p.add_argument("--seed-base", type=int, default=DEV_SEED)
    p.add_argument("--unlock-blind-final-eval", action="store_true", help="Explicitly unlock BLIND_SEED=2026880000 for final blind eval")
    p.add_argument("--suites", nargs="+", default=["light_dust_guide", "meta32_all_elements"])
    p.add_argument("--arms", nargs="+", default=list(WAVE2_ARM_PRESETS))
    p.add_argument("--games", type=int, default=192, help="Games per suite (overridden per-suite by --games-a / --games-b if set)")
    p.add_argument("--games-a", type=int, default=None, help="Optional override for light_dust_guide games")
    p.add_argument("--games-b", type=int, default=None, help="Optional override for meta32_all_elements games")
    p.add_argument("--bench-games", type=int, default=4)
    p.add_argument("--lockstep-games", type=int, default=None, help="Override lockstep simultaneous games per GPU worker")
    p.add_argument("--lockstep-workers", type=int, default=None, help="Override parallel GPU workers for 1-ply lockstep arms")
    p.add_argument("--workers", type=int, default=None, help="Override parallel GPU workers for 2ply_f19_20")
    p.add_argument("--two-ply-chunk-size", type=int, default=4, help="Dynamic work-stealing chunk size (games) for 2ply_f19_20")
    p.add_argument("--two-ply-min-floor", type=int, default=19, help="Min floor for 2ply_f19_20 (default 19; set 17 for Probe A comparison)")
    p.add_argument("--m-outer", type=int, default=32)
    p.add_argument("--k2", type=int, default=2)
    p.add_argument("--m-inner", type=int, default=16)
    p.add_argument("--inner-q-gap", type=float, default=0.22)
    p.add_argument("--min-dc1-guard", type=float, default=-0.02, help="Optional d_c1 guard for full_m128_no_event")
    p.add_argument("--no-dc1-guard", action="store_true", help="Disable d_c1 guard on full_m128_no_event")
    p.add_argument("--no-lv0-must6-force", action="store_true", help="Disable Lv0-must6 force-include (for ablation only)")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    guard_seed_base(args.seed_base, unlock_blind=args.unlock_blind_final_eval)

    import torch

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    use_fp16 = (not args.no_fp16) and device.startswith("cuda")
    suites = _parse_csv_or_list(args.suites)
    arms = _parse_csv_or_list(args.arms)
    force_lv0 = not bool(args.no_lv0_must6_force)
    dc1_guard = None if args.no_dc1_guard else args.min_dc1_guard

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not is_native_sim_available():
        built = build_native_sim_lib(force=False)
        print(f"[NATIVE] Built native sim lib -> {built}", flush=True)
    assert is_native_sim_available(), "NativeBatchSim shared library unavailable!"

    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld

    rules = JointWorld().config.rules
    cpus = os.cpu_count() or 2
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1024**3) if torch.cuda.is_available() else 0.0
    w_cfg = _choose_worker_counts(
        cpus,
        vram_gb,
        lockstep_override=args.lockstep_games,
        lockstep_workers_override=args.lockstep_workers,
        two_ply_workers_override=args.workers,
    )
    print(
        f"[HW] device={device} gpu={gpu_name} vram={vram_gb:.1f}GB cpus={cpus} fp16={use_fp16} "
        f"workers={w_cfg} suites={suites} arms={arms} two_ply_min_floor={args.two_ply_min_floor}",
        flush=True,
    )

    suite_meta = {
        "light_dust_guide": ("Probe_A_light_dust", args.npz_ld, args.games_a if args.games_a is not None else args.games),
        "meta32_all_elements": ("Probe_B_meta32", args.npz_univ, args.games_b if args.games_b is not None else args.games),
        "light_dust_yemao_50": ("Probe_C_light_dust_yemao", args.npz_ld, args.games),
    }

    if args.mode == "parity_bench":
        parity = run_parity_and_throughput(rules, args.npz_ld, args.npz_univ, device, use_fp16)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        bench_results: dict[str, dict[str, Any]] = {}
        raw_spg: dict[str, dict[str, float]] = {}
        for sname in suites:
            if sname not in suite_meta:
                raise ValueError(f"Unknown suite={sname!r}; valid={list(suite_meta)}")
            p_label, npz_p, _ = suite_meta[sname]
            br = run_probe_suite_parallel(
                f"MicroBench_{p_label}",
                sname,
                npz_p,
                args.bench_games,
                args.seed_base,
                device,
                use_fp16,
                w_cfg,
                arms=arms,
                two_ply_min_floor=args.two_ply_min_floor,
                force_include_lv0_must6=force_lv0,
                min_dc1_guard=dc1_guard,
                m_outer=args.m_outer,
                k2=args.k2,
                m_inner=args.m_inner,
                inner_q_gap=args.inner_q_gap,
                two_ply_chunk_size=args.two_ply_chunk_size,
                unlock_blind=args.unlock_blind_final_eval,
            )
            bench_results[sname] = br
            raw_spg[sname] = {k: v["sec_per_game"] for k, v in br["arms"].items()}

        out_obj = {
            "hw": {"device": device, "gpu_name": gpu_name, "vram_gb": round(vram_gb, 1), "cpus": cpus, "use_fp16": use_fp16, "workers": w_cfg},
            "parity_and_throughput": parity,
            "micro_bench_params": {
                "bench_games": args.bench_games,
                "arms": arms,
                "two_ply_min_floor": args.two_ply_min_floor,
                "m_outer": args.m_outer,
                "k2": args.k2,
                "m_inner": args.m_inner,
                "inner_q_gap": args.inner_q_gap,
                "l4_observed_ccu_hr": 2.73,
                "l4_nominal_ccu_hr": 1.71,
            },
            "raw_sec_per_game": raw_spg,
            "bench_telemetry": {s: {k: v["telemetry"] for k, v in r["arms"].items()} for s, r in bench_results.items()},
        }
        out_path = args.out_dir / "parity_and_bench.json"
        out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[SAVED] {out_path}", flush=True)
        return

    all_results: list[dict[str, Any]] = []
    for sname in suites:
        if sname not in suite_meta:
            raise ValueError(f"Unknown suite={sname!r}; valid={list(suite_meta)}")
        p_label, npz_p, n_games = suite_meta[sname]
        res = run_probe_suite_parallel(
            p_label,
            sname,
            npz_p,
            int(n_games),
            args.seed_base,
            device,
            use_fp16,
            w_cfg,
            arms=arms,
            two_ply_min_floor=args.two_ply_min_floor,
            force_include_lv0_must6=force_lv0,
            min_dc1_guard=dc1_guard,
            m_outer=args.m_outer,
            k2=args.k2,
            m_inner=args.m_inner,
            inner_q_gap=args.inner_q_gap,
            two_ply_chunk_size=args.two_ply_chunk_size,
            unlock_blind=args.unlock_blind_final_eval,
        )
        all_results.append(res)
        suite_json_names = {
            "light_dust_guide": f"probe_a_light_dust_n{int(n_games)}.json",
            "meta32_all_elements": f"probe_b_meta32_n{int(n_games)}.json",
            "light_dust_yemao_50": f"probe_c_light_dust_yemao_n{int(n_games)}.json",
        }
        out_json = args.out_dir / suite_json_names.get(sname, f"probe_{sname}_n{int(n_games)}.json")
        out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[SAVED] {out_json}", flush=True)
        md_text = render_probe_markdown(all_results, ref_arm=REF_H2H_ARM)
        md_path = args.out_dir / "summary.md"
        md_path.write_text(md_text, encoding="utf-8")

    md_text = render_probe_markdown(all_results, ref_arm=REF_H2H_ARM)
    md_path = args.out_dir / "summary.md"
    md_path.write_text(md_text, encoding="utf-8")
    print(f"[SAVED] {md_path}", flush=True)
    print("\n" + md_text, flush=True)


if __name__ == "__main__":
    main()
