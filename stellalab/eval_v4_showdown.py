"""v4 零 PyTorch 多臂终极配对对决 CLI（Pure NumPy + C++17 Native）。

设计目标与契约：
1. 严格零 `torch` 依赖（纯标准库 + NumPy + C++17 `stella_sim_native`），在系统 Python 3.12 与 `.venv-win` 均直接运行；
2. 冻结留出集种子物理防火墙：默认拦截 `BLIND_SEED = 2026880000 ± 60000` 及 `+500000 ± 60000`（覆盖 `seed_base`、
   各 `mode_seed` 与整段 `[mode_seed, mode_seed + games - 1]`），仅显式传入 `--unlock-blind-final-eval` 才放行；
3. 支持任意列表评估臂 `(label, main_npz, tiny_npz_or_none, preset_or_greedy)`、可选 `--base-npz` 贪心参考臂、
   以及 `cadenza_v2_pure`（`v2.npz` 或 `pure_core`）基线，在三大套件（`light_dust_guide` /
   `meta32_all_elements` / `light_dust_yemao_50`）与两档道具模式（`5,15` 与 `0,0`）的完全同种子对局上严格配对评测；
4. 默认 `strict_live_events=True`（CN 2.0.0 实机事件对齐，可选 `--legacy-events` 回退旧口径）；
5. 产出统一 JSON + Markdown 战报，含：`grad`、`Δgrad (95% CI vs cadenza_v2_pure & vs v3_500ms)`、`W/L`、
   `m6`、`unlk`、`c1`、`lv`、`R`、`Brier@F11`、`must6=10/11/12/13` 单桶及 `10~12`/`11~12` 合并桶、
   单步延迟 `avg/p95/max`、超时率 `TO%`、覆写率 `Ovr%`，以及全部 `.npz` 与 `.dll` 的 SHA256 审计哈希。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import MAA_NEURAL_ROOT, ensure_trainer_on_path
from stellalab.batch_policy import BatchedNumpyPolicy, collate_encoded_menus
from stellalab.eval_baseline import CadenzaV2PurePolicy
from stellalab.eval_online_search import (
    BLIND_SEED,
    BLIND_SEED_BASES,
    BLIND_SEED_MARGIN,
    DEV_SEED,
    build_eval_suites,
    guard_seed_base,
    resolve_backend,
)
from stellalab.fast_env import make_fast_joint_episode
from stellalab.features_joint import encode_joint_menu
from stellalab.native_sim import is_native_sim_available, native_sim_lib_path
from stellalab.objectives import ModifierBudget, evaluate_terminal_state
from stellalab.online_search import (
    OnlineZGatedSearcher,
    PublicStateSnapshot,
    SEARCH_PRESETS,
    make_search_preset,
)
from stellalab.tiny_rollout import BatchedTinyRolloutPolicy

DEFAULT_SUITES: tuple[str, ...] = (
    "light_dust_guide",
    "meta32_all_elements",
    "light_dust_yemao_50",
)
DEFAULT_MODES: tuple[tuple[int, int], ...] = ((5, 15), (0, 0))
DEFAULT_CADENZA_V2_NPZ = Path(
    os.environ.get("STELLA_CADENZA_V2_NPZ", str(PROJECT_ROOT / "models" / "v2.npz"))
)
_NONE_TOKENS = frozenset(("", "none", "null", "-", "off"))
_GREEDY_TOKENS = frozenset(("", "greedy", "none", "null", "-", "off", "direct"))


def sha256_file(path: str | Path | None) -> dict[str, Any] | None:
    """计算文件 SHA256 与字节大小（不存在时返回 None）。"""
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {
        "path": str(p.resolve()),
        "name": p.name,
        "bytes": int(p.stat().st_size),
        "sha256": h.hexdigest(),
    }


def guard_showdown_seeds(
    seed_base: int,
    games: int,
    modes: Sequence[tuple[int, int]],
    *,
    unlock_blind: bool = False,
) -> None:
    """物理拦截任何触碰 `BLIND_SEED ± 60000` 或 `+500000 ± 60000`（含边界与跨区间）的对局种子范围。"""
    if unlock_blind:
        return
    span = max(0, int(games) - 1)
    intervals: list[tuple[str, int, int]] = [("seed_base", int(seed_base), int(seed_base) + span)]
    for mode in modes:
        mode_seed = int(seed_base) + (0 if tuple(mode) == (5, 15) else 500000)
        intervals.append((f"mode{tuple(mode)}", mode_seed, mode_seed + span))
    for tag, lo, hi in intervals:
        guard_seed_base(lo, unlock_blind=False)
        guard_seed_base(hi, unlock_blind=False)
        for forbidden in BLIND_SEED_BASES:
            f_lo = int(forbidden) - int(BLIND_SEED_MARGIN)
            f_hi = int(forbidden) + int(BLIND_SEED_MARGIN)
            if lo <= f_hi and hi >= f_lo:
                raise ValueError(
                    f"Locked blind seed range [{f_lo}, {f_hi}] ({forbidden} ± {BLIND_SEED_MARGIN}) "
                    f"blocked for {tag} range [{lo}, {hi}]. "
                    f"Use DEV_SEED={DEV_SEED} for ablations, or pass --unlock-blind-final-eval for final blind eval."
                )


def exact_mcnemar_p(wins: int, losses: int) -> float:
    """精确双尾 McNemar 二项检验 p 值（零 scipy 依赖）。"""
    n = int(wins) + int(losses)
    if n <= 0:
        return 1.0
    k = min(int(wins), int(losses))
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


def paired_metric_summary(
    cand_vals: Sequence[float],
    ref_vals: Sequence[float],
    *,
    binary: bool = False,
) -> dict[str, Any]:
    """计算配对差值均值、SE、95% CI、胜负平及（可选）精确 McNemar p 值。"""
    c = np.asarray(cand_vals, dtype=np.float64)
    r = np.asarray(ref_vals, dtype=np.float64)
    if c.size != r.size:
        raise ValueError(f"Mismatched paired lengths: {c.size} vs {r.size}")
    d = c - r
    n = int(d.size)
    mean_d = float(d.mean()) if n > 0 else 0.0
    se_d = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    wins = int(np.sum(d > 1e-12))
    losses = int(np.sum(d < -1e-12))
    ties = int(np.sum(np.abs(d) <= 1e-12))
    out: dict[str, Any] = {
        "n": n,
        "cand_mean": float(c.mean()) if n > 0 else 0.0,
        "ref_mean": float(r.mean()) if n > 0 else 0.0,
        "delta": mean_d,
        "se": se_d,
        "ci95_low": mean_d - 1.96 * se_d,
        "ci95_high": mean_d + 1.96 * se_d,
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }
    if binary:
        out["mcnemar_p"] = exact_mcnemar_p(wins, losses)
    return out


@dataclass(frozen=True)
class ShowdownArmSpec:
    """单个对决评测臂规格。

    `kind`:
    - `"joint"`: 联合策略（`preset is None` 走贪心直出；否则走 `OnlineZGatedSearcher` + 可选 `tiny_npz`）；
    - `"cadenza_v2_pure"`: 原版纯潜能 `CadenzaV2PurePolicy`（加载 `v2.npz`）；
    - `"pure_core"`: 直接抽取联合 `.npz` 中纯潜能主干做极速纯潜能基线。
    """

    label: str
    main_npz: Path | None = None
    tiny_npz: Path | None = None
    preset: str | None = None
    kind: str = "joint"
    use_f20_exact: bool | None = None
    budget_ms: float | None = None
    safety_margin_ms: float | None = None

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "kind": self.kind,
            "main_npz": str(self.main_npz) if self.main_npz is not None else None,
            "tiny_npz": str(self.tiny_npz) if self.tiny_npz is not None else None,
            "preset": self.preset or ("greedy" if self.kind == "joint" else self.kind),
            "use_f20_exact": self.use_f20_exact,
            "budget_ms": self.budget_ms,
            "safety_margin_ms": self.safety_margin_ms,
        }


def _parse_optional_bool(val: str) -> bool:
    s = val.strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean token: {val!r}")


def _resolve_optional_path(raw: str | None, *, default_base_npz: Path | None = None) -> Path | None:
    if raw is None:
        return None
    s = raw.strip()
    if s.lower() in _NONE_TOKENS:
        return None
    if s.lower() == "base":
        if default_base_npz is None:
            raise ValueError("Arm referenced 'base' checkpoint, but --base-npz was not provided")
        return Path(default_base_npz)
    return Path(s)


def parse_arm_spec(raw: str, *, default_base_npz: Path | None = None) -> ShowdownArmSpec:
    """解析单条 `--arm` 参数（Windows 盘符安全）。

    支持格式：
    1. 管道分隔 4 元组（推荐）：`label|main_npz|tiny_npz_or_none|preset_or_greedy[|k=v...]`
       - 示例：`v4_tiny_500ms|artifacts/exports/v4.npz|artifacts/exports/tiny.npz|v4_tiny_500ms`
       - 示例：`v4_greedy|artifacts/exports/v4.npz|none|greedy`
       - 示例：`v3_500ms|artifacts/exports/stella_light_dust_rsi_v2.npz|-|f19_20_hybrid_500ms`
       - 示例：`cadenza_v2_pure|cadenza_v2_pure` 或 `cadenza_v2_pure|v2.npz|none|cadenza_v2_pure`
       - 示例：`pure_core|artifacts/exports/stella_light_dust_rsi_v2.npz|none|pure_core`
    2. 简写：`label|main_npz`（默认 greedy）或 `label=main_npz`（默认 greedy）或 `cadenza_v2_pure`。
    """
    text = raw.strip()
    if not text:
        raise ValueError("Empty --arm specification")

    if "|" not in text and "=" not in text:
        if text.lower() == "cadenza_v2_pure":
            return ShowdownArmSpec(
                label="cadenza_v2_pure",
                main_npz=DEFAULT_CADENZA_V2_NPZ if DEFAULT_CADENZA_V2_NPZ.is_file() else None,
                kind="cadenza_v2_pure",
            )
        if text.lower() == "pure_core":
            return ShowdownArmSpec(
                label="pure_core",
                main_npz=default_base_npz,
                kind="pure_core",
            )
        raise ValueError(
            f"Invalid --arm {raw!r}; expected 'label|main_npz|tiny_npz_or_none|preset_or_greedy'"
        )

    if "|" not in text and "=" in text:
        label, rhs = text.split("=", 1)
        label = label.strip()
        main_p = _resolve_optional_path(rhs, default_base_npz=default_base_npz)
        if not label or main_p is None:
            raise ValueError(f"Invalid --arm {raw!r}")
        return ShowdownArmSpec(label=label, main_npz=main_p, tiny_npz=None, preset=None, kind="joint")

    parts = [p.strip() for p in text.split("|")]
    label = parts[0]
    if not label:
        raise ValueError(f"Empty arm label in {raw!r}")

    # 分离尾部 k=v 可选覆盖项
    core_parts: list[str] = [label]
    kv_overrides: dict[str, str] = {}
    for tok in parts[1:]:
        if "=" in tok and not Path(tok).exists():
            k, v = tok.split("=", 1)
            k_low = k.strip().lower()
            if k_low in ("use_f20_exact", "f20_exact", "budget_ms", "safety_margin_ms"):
                kv_overrides[k_low] = v.strip()
                continue
        core_parts.append(tok)

    use_f20: bool | None = None
    if "use_f20_exact" in kv_overrides:
        use_f20 = _parse_optional_bool(kv_overrides["use_f20_exact"])
    elif "f20_exact" in kv_overrides:
        use_f20 = _parse_optional_bool(kv_overrides["f20_exact"])
    budget_ms = float(kv_overrides["budget_ms"]) if "budget_ms" in kv_overrides else None
    margin_ms = float(kv_overrides["safety_margin_ms"]) if "safety_margin_ms" in kv_overrides else None

    if len(core_parts) == 2:
        p1 = core_parts[1]
        if p1.lower() == "cadenza_v2_pure":
            return ShowdownArmSpec(
                label=label,
                main_npz=DEFAULT_CADENZA_V2_NPZ if DEFAULT_CADENZA_V2_NPZ.is_file() else None,
                kind="cadenza_v2_pure",
            )
        if p1.lower() == "pure_core":
            return ShowdownArmSpec(label=label, main_npz=default_base_npz, kind="pure_core")
        main_p = _resolve_optional_path(p1, default_base_npz=default_base_npz)
        return ShowdownArmSpec(
            label=label,
            main_npz=main_p,
            tiny_npz=None,
            preset=None,
            kind="joint",
            use_f20_exact=use_f20,
            budget_ms=budget_ms,
            safety_margin_ms=margin_ms,
        )

    if len(core_parts) == 3:
        main_p = _resolve_optional_path(core_parts[1], default_base_npz=default_base_npz)
        p2 = core_parts[2]
        p2_low = p2.lower()
        if p2_low == "cadenza_v2_pure":
            return ShowdownArmSpec(label=label, main_npz=main_p or DEFAULT_CADENZA_V2_NPZ, kind="cadenza_v2_pure")
        if p2_low == "pure_core":
            return ShowdownArmSpec(label=label, main_npz=main_p or default_base_npz, kind="pure_core")
        if p2_low in _GREEDY_TOKENS:
            return ShowdownArmSpec(
                label=label, main_npz=main_p, tiny_npz=None, preset=None, kind="joint",
                use_f20_exact=use_f20, budget_ms=budget_ms, safety_margin_ms=margin_ms,
            )
        if p2_low in SEARCH_PRESETS:
            return ShowdownArmSpec(
                label=label, main_npz=main_p, tiny_npz=None, preset=p2_low, kind="joint",
                use_f20_exact=use_f20, budget_ms=budget_ms, safety_margin_ms=margin_ms,
            )
        tiny_p = _resolve_optional_path(p2)
        return ShowdownArmSpec(
            label=label, main_npz=main_p, tiny_npz=tiny_p, preset=None, kind="joint",
            use_f20_exact=use_f20, budget_ms=budget_ms, safety_margin_ms=margin_ms,
        )

    if len(core_parts) >= 4:
        main_p = _resolve_optional_path(core_parts[1], default_base_npz=default_base_npz)
        tiny_p = _resolve_optional_path(core_parts[2])
        mode_tok = core_parts[3].strip().lower()
        if mode_tok == "cadenza_v2_pure":
            return ShowdownArmSpec(
                label=label,
                main_npz=main_p or (DEFAULT_CADENZA_V2_NPZ if DEFAULT_CADENZA_V2_NPZ.is_file() else None),
                kind="cadenza_v2_pure",
            )
        if mode_tok == "pure_core":
            return ShowdownArmSpec(label=label, main_npz=main_p or default_base_npz, kind="pure_core")
        if mode_tok in _GREEDY_TOKENS:
            preset_val = None
        elif mode_tok in SEARCH_PRESETS:
            preset_val = mode_tok
        else:
            raise ValueError(
                f"Unknown preset/mode {core_parts[3]!r} in --arm {raw!r}; "
                f"expected greedy, cadenza_v2_pure, pure_core, or one of {SEARCH_PRESETS}"
            )
        return ShowdownArmSpec(
            label=label,
            main_npz=main_p,
            tiny_npz=tiny_p,
            preset=preset_val,
            kind="joint",
            use_f20_exact=use_f20,
            budget_ms=budget_ms,
            safety_margin_ms=margin_ms,
        )

    raise ValueError(f"Unable to parse --arm {raw!r}")


def load_arms_from_json(path: str | Path, *, default_base_npz: Path | None = None) -> list[ShowdownArmSpec]:
    raw_list = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(raw_list, list):
        raise ValueError(f"Expected JSON list of arms in {path}")
    arms: list[ShowdownArmSpec] = []
    for item in raw_list:
        if isinstance(item, str):
            arms.append(parse_arm_spec(item, default_base_npz=default_base_npz))
            continue
        if not isinstance(item, Mapping):
            raise ValueError(f"Invalid arm entry in {path}: {item!r}")
        label = str(item["label"]).strip()
        kind = str(item.get("kind", "joint")).strip().lower()
        preset_raw = item.get("preset")
        preset_str = None if preset_raw is None else str(preset_raw).strip().lower()
        if preset_str in ("cadenza_v2_pure", "pure_core"):
            kind = preset_str
            preset_str = None
        elif preset_str in _GREEDY_TOKENS:
            preset_str = None
        elif preset_str is not None and preset_str not in SEARCH_PRESETS:
            raise ValueError(f"Unknown preset {preset_raw!r} for arm {label!r}")
        main_p = _resolve_optional_path(
            str(item["main_npz"]) if item.get("main_npz") is not None else None,
            default_base_npz=default_base_npz,
        )
        tiny_p = _resolve_optional_path(
            str(item["tiny_npz"]) if item.get("tiny_npz") is not None else None
        )
        arms.append(
            ShowdownArmSpec(
                label=label,
                main_npz=main_p,
                tiny_npz=tiny_p,
                preset=preset_str,
                kind=kind,
                use_f20_exact=item.get("use_f20_exact"),
                budget_ms=float(item["budget_ms"]) if item.get("budget_ms") is not None else None,
                safety_margin_ms=(
                    float(item["safety_margin_ms"]) if item.get("safety_margin_ms") is not None else None
                ),
            )
        )
    return arms


def _select_pure_core_action(ep: Any, policy: BatchedNumpyPolicy, rules: Any, budget: ModifierBudget):
    """快速 pure_core 基线选动作：仅运行联合权重中的 Cadenza-II 纯潜能核。"""
    actions = ep.actions
    feat = encode_joint_menu(ep.state, actions, rules, budget)
    j2p = feat["joint_to_pure"]
    if np.any(j2p >= 0):
        batch = collate_encoded_menus((feat,))
        chosen, _ = policy.choose_actions_pure_core_batch(
            batch.pure_rows,
            batch.pure_offsets,
            batch.joint_to_pure,
            batch.act_offsets,
        )
        return actions[int(chosen[0])]
    # 纯音符事件兜底（与 CadenzaV2PurePolicy 完全一致）
    core = ep.state.core
    if core.phase == "EVENT":
        preferred = set(ep.config.rules.preferred_pool(ep.state.setup))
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


def _classify_must6_status(ev: Any) -> str:
    if bool(ev.mod_all_must6):
        return "all_maxed"
    missing = max(0, int(ev.raw_must6_total) - int(ev.mod_must6_unlocked))
    if missing == 0:
        return "all_unlocked_not_maxed"
    if missing == 1:
        return "missing_1_unlock"
    return "missing_2plus_unlock"


def _compute_brier_and_early_reset(per_game: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    p_vals = [rec.get("p_f11") for rec in per_game]
    if not any(v is not None for v in p_vals):
        return None
    grads = np.asarray([float(rec["grad"]) for rec in per_game], dtype=np.float64)
    probs = np.asarray([0.5 if v is None else float(v) for v in p_vals], dtype=np.float64)
    brier = float(np.mean((probs - grads) ** 2))
    base_rate = float(grads.mean()) if grads.size else 0.0
    best_thr = 0.0
    best_eff = base_rate
    best_keep = 1.0
    for thr in np.linspace(0.05, 0.70, 27):
        keep = probs >= thr
        if int(keep.sum()) < max(1, min(5, int(0.05 * len(grads)))):
            continue
        avg_time = float(np.mean(np.where(keep, 1.0, 0.55)))
        eff = float(grads[keep].sum() / (len(grads) * avg_time))
        if eff > best_eff:
            best_eff = eff
            best_thr = float(thr)
            best_keep = float(keep.mean())
    return {
        "brier_at_f11": round(brier, 4),
        "no_reset_grads_per_full_run": round(base_rate, 4),
        "best_f11_threshold": round(best_thr, 3),
        "keep_ratio": round(best_keep, 4),
        "grads_per_full_run_time": round(best_eff, 4),
        "efficiency_gain_pct": (
            round(((best_eff / max(1e-9, base_rate)) - 1.0) * 100.0, 2) if base_rate > 0 else 0.0
        ),
    }


def run_showdown_arm(
    arm: ShowdownArmSpec,
    *,
    tasks: Sequence[tuple[str, tuple, Any, Any]],
    mode: tuple[int, int],
    rules: Any,
    seed_base: int,
    backend: Any,
    policy_cache: dict[Path, BatchedNumpyPolicy],
    tiny_cache: dict[Path, BatchedTinyRolloutPolicy],
    cadenza_cache: dict[Path, CadenzaV2PurePolicy],
    num_threads: int = 2,
    global_use_f20_exact: bool | None = None,
    global_budget_ms: float | None = None,
    global_safety_margin_ms: float | None = None,
    strict_live_events: bool = True,
    unlock_blind: bool = False,
) -> dict[str, Any]:
    """在指定 `(tasks, mode, seed_base)` 上运行单个评测臂并返回完整原始战绩与遥测。"""
    guard_seed_base(seed_base, unlock_blind=unlock_blind)
    guard_seed_base(seed_base + max(0, len(tasks) - 1), unlock_blind=unlock_blind)
    budget = ModifierBudget(*mode)

    main_policy: BatchedNumpyPolicy | None = None
    tiny_policy: BatchedTinyRolloutPolicy | None = None
    cadenza_policy: CadenzaV2PurePolicy | None = None
    searcher: OnlineZGatedSearcher | None = None
    eff_search_cfg = None

    if arm.kind == "cadenza_v2_pure":
        ckpt = (arm.main_npz or DEFAULT_CADENZA_V2_NPZ).resolve()
        if not ckpt.is_file():
            raise FileNotFoundError(f"Cadenza-II v2.npz not found for arm {arm.label!r}: {ckpt}")
        if ckpt not in cadenza_cache:
            cadenza_cache[ckpt] = CadenzaV2PurePolicy(checkpoint_path=ckpt, greedy_note_heuristic=False)
        cadenza_policy = cadenza_cache[ckpt]
    elif arm.kind == "pure_core":
        if arm.main_npz is None or not Path(arm.main_npz).is_file():
            raise FileNotFoundError(f"Missing main_npz for pure_core arm {arm.label!r}: {arm.main_npz}")
        r_main = Path(arm.main_npz).resolve()
        if r_main not in policy_cache:
            policy_cache[r_main] = BatchedNumpyPolicy.load(r_main, pretranspose=True)
        main_policy = policy_cache[r_main]
    elif arm.kind == "joint":
        if arm.main_npz is None or not Path(arm.main_npz).is_file():
            raise FileNotFoundError(f"Missing main_npz for arm {arm.label!r}: {arm.main_npz}")
        r_main = Path(arm.main_npz).resolve()
        if r_main not in policy_cache:
            policy_cache[r_main] = BatchedNumpyPolicy.load(r_main, pretranspose=True)
        main_policy = policy_cache[r_main]

        if arm.tiny_npz is not None:
            r_tiny = Path(arm.tiny_npz).resolve()
            if not r_tiny.is_file():
                raise FileNotFoundError(f"Missing tiny_npz for arm {arm.label!r}: {r_tiny}")
            if r_tiny not in tiny_cache:
                tiny_cache[r_tiny] = BatchedTinyRolloutPolicy.load(r_tiny, pretranspose=True)
            tiny_policy = tiny_cache[r_tiny]

        if arm.preset is not None:
            eff_f20 = arm.use_f20_exact if arm.use_f20_exact is not None else global_use_f20_exact
            eff_budget = arm.budget_ms if arm.budget_ms is not None else global_budget_ms
            eff_margin = arm.safety_margin_ms if arm.safety_margin_ms is not None else global_safety_margin_ms
            eff_search_cfg = make_search_preset(
                arm.preset,
                budget_ms=eff_budget,
                safety_margin_ms=eff_margin,
                num_threads=num_threads,
                use_f20_exact=eff_f20,
            )
            searcher = OnlineZGatedSearcher(
                main_policy,
                backend,
                eff_search_cfg,
                rollout_tiny_policy=tiny_policy,
            )
    else:
        raise ValueError(f"Unsupported arm kind={arm.kind!r}")

    t_arm0 = time.perf_counter()
    all_step_ms: list[float] = []
    trig_step_ms: list[float] = []
    decision_steps = 0
    triggered_steps = 0
    override_steps = 0
    deadline_hits = 0
    rollout_steps_sum = 0
    nn_forwards_sum = 0
    phase_stats: dict[str, dict[str, int]] = {}
    trigger_reason_stats: dict[str, int] = {}
    status_counts = {
        "all_maxed": 0,
        "all_unlocked_not_maxed": 0,
        "missing_1_unlock": 0,
        "missing_2plus_unlock": 0,
    }
    per_game: list[dict[str, Any]] = []

    for i, (tid, pools, setup, obj_cfg) in enumerate(tasks):
        ep_seed = int(seed_base) + i
        ep = make_fast_joint_episode(
            pools,
            seed=ep_seed,
            setup=setup,
            name=tid,
            group=f"showdown_{arm.label}",
            strict_live_events=strict_live_events,
        )
        p_f11: float | None = None
        game_trigs = 0
        game_ovrs = 0
        game_tos = 0

        while not ep.done:
            if len(ep.actions) == 1:
                ep.step(ep.actions[0])
                continue
            core = ep.state.core
            ph = str(core.phase)
            fl = int(core.floor)
            ps = phase_stats.setdefault(ph, {"decisions": 0, "triggered": 0, "overrides": 0, "timeouts": 0})
            ps["decisions"] += 1
            decision_steps += 1

            t_s0 = time.perf_counter()
            if arm.kind == "cadenza_v2_pure":
                assert cadenza_policy is not None
                act = cadenza_policy.select_action(ep, budget=budget)
                step_ms = (time.perf_counter() - t_s0) * 1000.0
                all_step_ms.append(step_ms)
            elif arm.kind == "pure_core":
                assert main_policy is not None
                act = _select_pure_core_action(ep, main_policy, rules, budget)
                step_ms = (time.perf_counter() - t_s0) * 1000.0
                all_step_ms.append(step_ms)
            elif searcher is not None:
                snap = PublicStateSnapshot.from_joint_root(ep.state)
                dec = searcher.decide(snap, ep.actions, rules, budget, obj_cfg)
                step_ms = float(dec.elapsed_ms)
                all_step_ms.append(step_ms)
                if p_f11 is None and fl >= 11:
                    p_f11 = float(dec.state_probs[0])
                if dec.search_triggered:
                    triggered_steps += 1
                    game_trigs += 1
                    ps["triggered"] += 1
                    rkey = dec.trigger_reason.split(":", 1)[0]
                    trigger_reason_stats[rkey] = trigger_reason_stats.get(rkey, 0) + 1
                    trig_step_ms.append(step_ms)
                    rollout_steps_sum += int(dec.rollout_steps)
                    nn_forwards_sum += int(dec.nn_forwards)
                    if dec.deadline_hit:
                        deadline_hits += 1
                        game_tos += 1
                        ps["timeouts"] += 1
                    if dec.override_applied:
                        override_steps += 1
                        game_ovrs += 1
                        ps["overrides"] += 1
                act = ep.actions[dec.action_index]
            else:
                assert main_policy is not None
                feat = encode_joint_menu(ep.state, ep.actions, rules, budget)
                pred = main_policy.predict_encoded(feat)
                step_ms = (time.perf_counter() - t_s0) * 1000.0
                all_step_ms.append(step_ms)
                if p_f11 is None and fl >= 11:
                    p_f11 = float(pred["state_probs"][0])
                act = ep.actions[int(np.argmax(pred["q"]))]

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
        sb = _classify_must6_status(ev)
        status_counts[sb] += 1
        per_game.append(
            {
                "game_idx": i,
                "seed": ep_seed,
                "must6_total": int(ev.raw_must6_total),
                "grad": bool(ev.mod_graduated),
                "m6": bool(ev.mod_all_must6),
                "unlk": bool(int(ev.mod_must6_unlocked) == int(ev.raw_must6_total)),
                "c1": bool(ev.mod_all_concerto_lv1),
                "lv": int(ev.mod_concerto_level_sum),
                "pot_eff": int(ev.mod_potential_effective),
                "R": float(ev.tiered_reward),
                "p_f11": round(p_f11, 5) if p_f11 is not None else None,
                "triggered": game_trigs,
                "overrides": game_ovrs,
                "timeouts": game_tos,
                "status_bucket": sb,
            }
        )

    n = max(1, len(per_game))
    all_ms = np.asarray(all_step_ms, dtype=np.float64)
    tr_ms = np.asarray(trig_step_ms, dtype=np.float64)
    early_reset = _compute_brier_and_early_reset(per_game)

    return {
        "label": arm.label,
        "spec": arm.to_audit_dict(),
        "games": len(per_game),
        "mode": f"pot{mode[0]}_note{mode[1]}",
        "elapsed_seconds": round(time.perf_counter() - t_arm0, 3),
        "metrics": {
            "grad": round(float(np.mean([float(r["grad"]) for r in per_game])), 6),
            "m6": round(float(np.mean([float(r["m6"]) for r in per_game])), 6),
            "unlk": round(float(np.mean([float(r["unlk"]) for r in per_game])), 6),
            "c1": round(float(np.mean([float(r["c1"]) for r in per_game])), 6),
            "lv": round(float(np.mean([float(r["lv"]) for r in per_game])), 4),
            "pot_eff": round(float(np.mean([float(r["pot_eff"]) for r in per_game])), 4),
            "R": round(float(np.mean([float(r["R"]) for r in per_game])), 4),
            "brier_at_f11": early_reset["brier_at_f11"] if early_reset is not None else None,
        },
        "early_reset": early_reset,
        "must6_status_buckets": {
            k: {"count": v, "rate": round(v / float(n), 4)} for k, v in status_counts.items()
        },
        "search_audit": {
            "search_enabled": searcher is not None,
            "use_f20_exact": bool(eff_search_cfg.use_f20_exact) if eff_search_cfg is not None else False,
            "two_ply_enabled": bool(eff_search_cfg.two_ply_enabled) if eff_search_cfg is not None else False,
            "rollout_tiny_active": bool(searcher is not None and tiny_policy is not None),
            "strict_live_events": bool(strict_live_events),
        },
        "telemetry": {
            "decision_steps": decision_steps,
            "triggered_steps": triggered_steps,
            "triggered_per_game": round(triggered_steps / float(n), 2),
            "trigger_rate": round(triggered_steps / float(max(1, decision_steps)), 4),
            "override_steps": override_steps,
            "override_rate_of_triggered": round(override_steps / float(max(1, triggered_steps)), 4),
            "override_rate_of_decisions": round(override_steps / float(max(1, decision_steps)), 4),
            "deadline_hits": deadline_hits,
            "deadline_hit_rate": round(deadline_hits / float(max(1, triggered_steps)), 4),
            "avg_step_ms": round(float(all_ms.mean()), 3) if all_ms.size else 0.0,
            "p95_step_ms": round(float(np.percentile(all_ms, 95)), 3) if all_ms.size else 0.0,
            "max_step_ms": round(float(all_ms.max()), 3) if all_ms.size else 0.0,
            "avg_triggered_ms": round(float(tr_ms.mean()), 3) if tr_ms.size else 0.0,
            "p95_triggered_ms": round(float(np.percentile(tr_ms, 95)), 3) if tr_ms.size else 0.0,
            "max_triggered_ms": round(float(tr_ms.max()), 3) if tr_ms.size else 0.0,
            "avg_rollout_steps": round(rollout_steps_sum / float(max(1, triggered_steps)), 2),
            "avg_nn_forwards": round(nn_forwards_sum / float(max(1, triggered_steps)), 1),
            "by_phase": phase_stats,
            "by_trigger_reason": dict(sorted(trigger_reason_stats.items())),
        },
        "per_game": per_game,
    }


def _compute_arm_must6_buckets(
    per_game: Sequence[Mapping[str, Any]],
    ref_arms_by_idx: Mapping[str, Mapping[int, Mapping[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """计算单个臂在 must6=10/11/12/13（及全部观测值）与合并桶 `10~12`/`11~12` 的分桶统计与配对差值。"""
    by_m6: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in per_game:
        by_m6[int(rec["must6_total"])].append(rec)

    def _summarize(label: str, recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "bucket": label,
            "games": len(recs),
            "grad": round(float(np.mean([float(r["grad"]) for r in recs])), 6),
            "m6": round(float(np.mean([float(r["m6"]) for r in recs])), 6),
            "unlk": round(float(np.mean([float(r["unlk"]) for r in recs])), 6),
            "c1": round(float(np.mean([float(r["c1"]) for r in recs])), 6),
            "lv": round(float(np.mean([float(r["lv"]) for r in recs])), 4),
            "R": round(float(np.mean([float(r["R"]) for r in recs])), 4),
            "paired_vs": {},
        }
        for ref_name, ref_map in ref_arms_by_idx.items():
            ref_recs = [ref_map[int(r["game_idx"])] for r in recs if int(r["game_idx"]) in ref_map]
            if len(ref_recs) == len(recs):
                entry["paired_vs"][ref_name] = {
                    "graduated": paired_metric_summary(
                        [float(r["grad"]) for r in recs],
                        [float(rr["grad"]) for rr in ref_recs],
                        binary=True,
                    ),
                    "tiered_reward": paired_metric_summary(
                        [float(r["R"]) for r in recs],
                        [float(rr["R"]) for rr in ref_recs],
                        binary=False,
                    ),
                }
        return entry

    out: dict[str, dict[str, Any]] = {}
    for m6_val in sorted(by_m6):
        out[str(m6_val)] = _summarize(str(m6_val), by_m6[m6_val])
    for cname, lo, hi in (("10~12", 10, 12), ("11~12", 11, 12)):
        comb = [r for r in per_game if lo <= int(r["must6_total"]) <= hi]
        if comb:
            out[cname] = _summarize(cname, comb)
    return out


def attach_paired_comparisons(
    arms_map: dict[str, dict[str, Any]],
    *,
    ref_labels: Sequence[str],
) -> None:
    """为 `(suite, mode)` 内全部臂挂载对指定参考臂（如 `cadenza_v2_pure`、`v3_500ms`、`base_greedy`）的配对 95% CI 与 must6 分桶。"""
    ref_by_idx: dict[str, dict[int, Mapping[str, Any]]] = {}
    for rl in ref_labels:
        if rl in arms_map:
            ref_by_idx[rl] = {int(r["game_idx"]): r for r in arms_map[rl]["per_game"]}

    for arm_label, arm_res in arms_map.items():
        pg = arm_res["per_game"]
        paired_vs: dict[str, Any] = {}
        for rl, rmap in ref_by_idx.items():
            ref_pg = [rmap[int(r["game_idx"])] for r in pg]
            for c_rec, r_rec in zip(pg, ref_pg):
                if int(c_rec["seed"]) != int(r_rec["seed"]):
                    raise ValueError(
                        f"Seed mismatch between {arm_label} and {rl} at game_idx={c_rec['game_idx']}"
                    )
            paired_vs[rl] = {
                "graduated": paired_metric_summary(
                    [float(r["grad"]) for r in pg],
                    [float(rr["grad"]) for rr in ref_pg],
                    binary=True,
                ),
                "all_must6": paired_metric_summary(
                    [float(r["m6"]) for r in pg],
                    [float(rr["m6"]) for rr in ref_pg],
                    binary=True,
                ),
                "must6_all_unlocked": paired_metric_summary(
                    [float(r["unlk"]) for r in pg],
                    [float(rr["unlk"]) for rr in ref_pg],
                    binary=True,
                ),
                "all_concerto_lv1": paired_metric_summary(
                    [float(r["c1"]) for r in pg],
                    [float(rr["c1"]) for rr in ref_pg],
                    binary=True,
                ),
                "tiered_reward": paired_metric_summary(
                    [float(r["R"]) for r in pg],
                    [float(rr["R"]) for rr in ref_pg],
                    binary=False,
                ),
            }
        arm_res["paired_vs"] = paired_vs
        arm_res["must6_buckets"] = _compute_arm_must6_buckets(pg, ref_by_idx)


def _fmt_delta_cell(paired_block: Mapping[str, Any] | None, *, is_self: bool = False) -> str:
    if is_self:
        return "REF"
    if not paired_block or "graduated" not in paired_block:
        return "—"
    g = paired_block["graduated"]
    return (
        f"{g['delta']*100:+.2f}% "
        f"[{g['ci95_low']*100:+.2f}%, {g['ci95_high']*100:+.2f}%] "
        f"({g['wins']}/{g['losses']})"
    )


def format_showdown_markdown(
    report: Mapping[str, Any],
    *,
    cadenza_ref: str = "cadenza_v2_pure",
    v3_ref: str = "v3_500ms",
) -> str:
    """渲染 v4 多臂对决统一 Markdown 战报（主表 + must6 单/合并桶 + SHA256 审计表）。"""
    lines: list[str] = [
        "# Stella Tower Lab v4 Showdown Evaluation Report",
        "",
        (
            f"- **SeedBase**: `{report['seed_base']}` | **Games**: `{report['games']}` "
            f"| **BlindEval**: `{report['is_blind_eval']}` | **StrictLiveEvents**: `{report['strict_live_events']}` "
            f"| **Backend**: `{report['backend']}` (`{report['nn_precision']}`, `{report['num_threads']}T`) "
            f"| **ZeroLeakage**: `{report['zero_leakage']}`"
        ),
        "",
    ]

    arm_order = [a["label"] for a in report.get("arms", [])]

    for suite_name, mode_map in report.get("suites", {}).items():
        for mode_key, arms_map in mode_map.items():
            lines.append(f"## `{suite_name}` — `{mode_key}`")
            lines.append("")
            lines.append(
                f"| Arm | Grad | ΔGrad vs `{cadenza_ref}` (95% CI, W/L) | ΔGrad vs `{v3_ref}` (95% CI, W/L) "
                "| m6 | unlk | c1 | lv | R | Brier@F11 | Ovr% | TO% | Lat avg/p95/max (ms) |"
            )
            lines.append("|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            ordered_labels = [lb for lb in arm_order if lb in arms_map] + [
                lb for lb in arms_map if lb not in arm_order
            ]
            for lb in ordered_labels:
                ar = arms_map[lb]
                m = ar["metrics"]
                tel = ar["telemetry"]
                pvs = ar.get("paired_vs", {})
                d_cad = _fmt_delta_cell(pvs.get(cadenza_ref), is_self=(lb == cadenza_ref))
                d_v3 = _fmt_delta_cell(pvs.get(v3_ref), is_self=(lb == v3_ref))
                brier_str = f"{m['brier_at_f11']:.4f}" if m["brier_at_f11"] is not None else "—"
                if ar["search_audit"]["search_enabled"]:
                    ovr_str = f"{tel['override_rate_of_triggered']*100:.2f}% ({tel['override_steps']})"
                    to_str = f"{tel['deadline_hit_rate']*100:.2f}% ({tel['deadline_hits']})"
                    lat_str = (
                        f"{tel['avg_triggered_ms']:.1f} / {tel['p95_triggered_ms']:.1f} / {tel['max_triggered_ms']:.1f} "
                        f"(all {tel['avg_step_ms']:.2f})"
                    )
                else:
                    ovr_str = "0.00% (0)"
                    to_str = "0.00% (0)"
                    lat_str = f"{tel['avg_step_ms']:.2f} / {tel['p95_step_ms']:.2f} / {tel['max_step_ms']:.2f}"
                lines.append(
                    f"| `{lb}` | {m['grad']*100:.2f}% | {d_cad} | {d_v3} "
                    f"| {m['m6']*100:.2f}% | {m['unlk']*100:.2f}% | {m['c1']*100:.2f}% "
                    f"| {m['lv']:.2f} | {m['R']:.2f} | {brier_str} | {ovr_str} | {to_str} | {lat_str} |"
                )
            lines.append("")

            # must6 单桶 (10/11/12/13 等) + 合并桶 (`10~12` / `11~12`)
            sample_arm = arms_map[ordered_labels[0]] if ordered_labels else None
            b_keys = list(sample_arm.get("must6_buckets", {}).keys()) if sample_arm else []
            if b_keys:
                ordered_bk = sorted(b_keys, key=lambda x: (1 if "~" in x else 0, int(x.split("~")[0]), x))
                lines.append(f"### `must6` Buckets (`{suite_name}` / `{mode_key}`)")
                lines.append("")
                lines.append(
                    f"| Bucket | N | Arm | Grad | ΔGrad vs `{cadenza_ref}` (W/L) | ΔGrad vs `{v3_ref}` (W/L) "
                    "| m6 | unlk | c1 | R |"
                )
                lines.append("|---|---:|---|---:|---|---|---:|---:|---:|---:|")
                for bk in ordered_bk:
                    for lb in ordered_labels:
                        mb = arms_map[lb].get("must6_buckets", {}).get(bk)
                        if not mb:
                            continue
                        pvs = mb.get("paired_vs", {})
                        dc = _fmt_delta_cell(pvs.get(cadenza_ref), is_self=(lb == cadenza_ref))
                        dv = _fmt_delta_cell(pvs.get(v3_ref), is_self=(lb == v3_ref))
                        lines.append(
                            f"| `{bk}` | {mb['games']} | `{lb}` | {mb['grad']*100:.2f}% | {dc} | {dv} "
                            f"| {mb['m6']*100:.2f}% | {mb['unlk']*100:.2f}% | {mb['c1']*100:.2f}% | {mb['R']:.2f} |"
                        )
                lines.append("")

    # SHA256 产物审计表
    hashes = report.get("file_hashes", {})
    if hashes:
        lines.append("## Artifact SHA256 Audit")
        lines.append("")
        lines.append("| Key | File | Bytes | SHA256 |")
        lines.append("|---|---|---:|---|")
        for k, info in sorted(hashes.items()):
            lines.append(f"| `{k}` | `{info['name']}` | {info['bytes']} | `{info['sha256']}` |")
        lines.append("")

    return "\n".join(lines)


def run_showdown(
    arms: Sequence[ShowdownArmSpec],
    *,
    suites: Sequence[str] = DEFAULT_SUITES,
    modes: Sequence[tuple[int, int]] = DEFAULT_MODES,
    games: int = 64,
    seed_base: int = DEV_SEED,
    unlock_blind: bool = False,
    strict_live_events: bool = True,
    backend_name: str = "auto",
    nn_precision: str = "fp32",
    num_threads: int = 2,
    use_fused_rollout: bool = True,
    global_use_f20_exact: bool | None = None,
    global_budget_ms: float | None = None,
    global_safety_margin_ms: float | None = None,
    cadenza_ref: str = "cadenza_v2_pure",
    v3_ref: str = "v3_500ms",
    extra_ref_labels: Sequence[str] = ("base_greedy",),
) -> dict[str, Any]:
    """执行多臂同种子配对对决并返回完整结构化报告（含 Markdown）。"""
    if not arms:
        raise ValueError("At least one arm is required for showdown evaluation")
    seen_labels: set[str] = set()
    for a in arms:
        if a.label in seen_labels:
            raise ValueError(f"Duplicate arm label: {a.label!r}")
        seen_labels.add(a.label)

    guard_showdown_seeds(seed_base, games, modes, unlock_blind=unlock_blind)

    ensure_trainer_on_path()
    from stella.joint_current.world import JointWorld

    world = JointWorld()
    rules = world.config.rules
    all_suites = build_eval_suites(games, seed_base, rules)
    for sname in suites:
        if sname not in all_suites:
            raise ValueError(f"Unknown suite={sname!r}; valid={list(all_suites)}")

    backend_kind, backend = resolve_backend(
        backend_name,
        world.config,
        nn_precision=nn_precision,
        num_threads=num_threads,
        use_fused_rollout=use_fused_rollout,
        strict_live_events=strict_live_events,
    )

    # 采集全部 .npz 与 .dll 哈希审计
    file_hashes: dict[str, dict[str, Any]] = {}
    for arm in arms:
        eff_main = arm.main_npz or (DEFAULT_CADENZA_V2_NPZ if arm.kind == "cadenza_v2_pure" else None)
        if eff_main is not None:
            h = sha256_file(eff_main)
            if h is not None:
                file_hashes[f"arm:{arm.label}:main_npz"] = h
        if arm.tiny_npz is not None:
            h = sha256_file(arm.tiny_npz)
            if h is not None:
                file_hashes[f"arm:{arm.label}:tiny_npz"] = h
    if is_native_sim_available():
        dll_h = sha256_file(native_sim_lib_path())
        if dll_h is not None:
            file_hashes["native_sim_lib"] = dll_h

    policy_cache: dict[Path, BatchedNumpyPolicy] = {}
    tiny_cache: dict[Path, BatchedTinyRolloutPolicy] = {}
    cadenza_cache: dict[Path, CadenzaV2PurePolicy] = {}

    ref_labels = tuple(dict.fromkeys([cadenza_ref, v3_ref, *extra_ref_labels]))
    t0 = time.perf_counter()
    suites_out: dict[str, dict[str, dict[str, Any]]] = {}

    try:
        for sname in suites:
            tasks = all_suites[sname]
            suites_out[sname] = {}
            for mode in modes:
                mkey = f"pot{mode[0]}_note{mode[1]}"
                mode_seed = int(seed_base) + (0 if tuple(mode) == (5, 15) else 500000)
                guard_seed_base(mode_seed, unlock_blind=unlock_blind)
                guard_seed_base(mode_seed + max(0, games - 1), unlock_blind=unlock_blind)
                arms_res: dict[str, dict[str, Any]] = {}
                for arm in arms:
                    arms_res[arm.label] = run_showdown_arm(
                        arm,
                        tasks=tasks,
                        mode=mode,
                        rules=rules,
                        seed_base=mode_seed,
                        backend=backend,
                        policy_cache=policy_cache,
                        tiny_cache=tiny_cache,
                        cadenza_cache=cadenza_cache,
                        num_threads=num_threads,
                        global_use_f20_exact=global_use_f20_exact,
                        global_budget_ms=global_budget_ms,
                        global_safety_margin_ms=global_safety_margin_ms,
                        strict_live_events=strict_live_events,
                        unlock_blind=unlock_blind,
                    )
                attach_paired_comparisons(arms_res, ref_labels=ref_labels)
                suites_out[sname][mkey] = arms_res
    finally:
        if hasattr(backend, "close_nn"):
            backend.close_nn()

    report: dict[str, Any] = {
        "zero_leakage": True,
        "public_state_only": True,
        "seed_base": int(seed_base),
        "games": int(games),
        "suites_list": list(suites),
        "modes": [f"pot{m[0]}_note{m[1]}" for m in modes],
        "is_blind_eval": bool(unlock_blind),
        "strict_live_events": bool(strict_live_events),
        "backend": backend_kind,
        "nn_precision": nn_precision,
        "num_threads": int(num_threads),
        "cadenza_ref_label": cadenza_ref,
        "v3_ref_label": v3_ref,
        "arms": [a.to_audit_dict() for a in arms],
        "file_hashes": file_hashes,
        "suites": suites_out,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    report["markdown"] = format_showdown_markdown(report, cadenza_ref=cadenza_ref, v3_ref=v3_ref)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="v4 零 PyTorch 多臂终极配对对决 CLI（Pure NumPy + C++17 Native）"
    )
    p.add_argument(
        "--arm",
        action="append",
        default=[],
        help=(
            "评测臂规格，格式 'label|main_npz|tiny_npz_or_none|preset_or_greedy'，可重复传入；"
            "亦支持 'cadenza_v2_pure' / 'pure_core' 或尾部追加 '|use_f20_exact=true|budget_ms=500'"
        ),
    )
    p.add_argument(
        "--arms-json",
        type=Path,
        default=None,
        help="可选：从 JSON 文件批量读取评测臂列表",
    )
    p.add_argument(
        "--base-npz",
        type=Path,
        default=None,
        help="可选：基础联合策略贪心参考臂 .npz（自动追加 base_greedy 臂，并作为 pure_core 默认来源）",
    )
    p.add_argument(
        "--v3-npz",
        type=Path,
        default=None,
        help="可选：快捷追加 v3_500ms 参考臂（运行 f19_20_hybrid_500ms）",
    )
    p.add_argument(
        "--include-cadenza-v2",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="自动追加 cadenza_v2_pure 基线臂（使用 --cadenza-v2-npz 或 --cadenza-mode pure_core）",
    )
    p.add_argument(
        "--cadenza-mode",
        choices=("v2_npz", "pure_core"),
        default="v2_npz",
        help="cadenza_v2_pure 基线实现方式（v2_npz=原版 v2.npz；pure_core=联合权重纯潜能核）",
    )
    p.add_argument(
        "--cadenza-v2-npz",
        type=Path,
        default=DEFAULT_CADENZA_V2_NPZ,
        help="原版 Cadenza-II v2.npz 权重路径",
    )
    p.add_argument("--cadenza-ref-label", type=str, default="cadenza_v2_pure")
    p.add_argument("--v3-ref-label", type=str, default="v3_500ms")

    p.add_argument("--suites", nargs="*", default=list(DEFAULT_SUITES))
    p.add_argument("--modes", nargs="*", default=["5,15", "0,0"])
    p.add_argument("--games", type=int, default=64)
    p.add_argument("--seed-base", type=int, default=DEV_SEED, help=f"默认 DEV_SEED={DEV_SEED}；盲测需加解锁开关")
    p.add_argument("--unlock-blind-final-eval", action="store_true", help="显式解锁 BLIND_SEED=2026880000 终评")
    p.add_argument("--legacy-events", action="store_true", help="关闭 CN 2.0.0 实机事件 SKIP_EVENT 过滤（回退旧口径）")

    p.add_argument("--backend", choices=("auto", "native", "python"), default="auto")
    p.add_argument("--nn-precision", choices=("fp32", "f16c", "w8a32"), default="fp32")
    p.add_argument("--num-threads", type=int, default=2)
    p.add_argument("--no-fused-rollout", action="store_true")
    p.add_argument(
        "--use-f20-exact",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="全局覆盖 F20 精确 Expectimax 开关（默认 None 保留各 preset 默认值）",
    )
    p.add_argument("--budget-ms", type=float, default=None)
    p.add_argument("--safety-margin-ms", type=float, default=None)

    p.add_argument(
        "--out-json",
        type=Path,
        default=PROJECT_ROOT / ".tmp" / "v4-showdown" / "showdown.json",
        help="输出结构化 JSON 战报路径",
    )
    p.add_argument(
        "--out-md",
        type=Path,
        default=None,
        help="输出 Markdown 战报路径（默认与 --out-json 同名 .md）",
    )
    return p


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    modes: list[tuple[int, int]] = []
    for m_str in args.modes:
        ps, ns = m_str.split(",", 1)
        modes.append((int(ps.strip()), int(ns.strip())))

    guard_showdown_seeds(args.seed_base, args.games, modes, unlock_blind=args.unlock_blind_final_eval)

    arms: list[ShowdownArmSpec] = []
    if args.arms_json is not None:
        arms.extend(load_arms_from_json(args.arms_json, default_base_npz=args.base_npz))
    for raw in args.arm:
        arms.append(parse_arm_spec(raw, default_base_npz=args.base_npz))

    existing_labels = {a.label for a in arms}
    if args.include_cadenza_v2 and args.cadenza_ref_label not in existing_labels:
        if args.cadenza_mode == "pure_core":
            fallback_npz = args.base_npz or next((a.main_npz for a in arms if a.main_npz is not None), None)
            arms.insert(
                0,
                ShowdownArmSpec(label=args.cadenza_ref_label, main_npz=fallback_npz, kind="pure_core"),
            )
        else:
            arms.insert(
                0,
                ShowdownArmSpec(label=args.cadenza_ref_label, main_npz=args.cadenza_v2_npz, kind="cadenza_v2_pure"),
            )
        existing_labels.add(args.cadenza_ref_label)

    if args.base_npz is not None and "base_greedy" not in existing_labels:
        arms.append(ShowdownArmSpec(label="base_greedy", main_npz=args.base_npz, kind="joint", preset=None))
        existing_labels.add("base_greedy")

    if args.v3_npz is not None and args.v3_ref_label not in existing_labels:
        arms.append(
            ShowdownArmSpec(
                label=args.v3_ref_label,
                main_npz=args.v3_npz,
                kind="joint",
                preset="f19_20_hybrid_500ms",
            )
        )
        existing_labels.add(args.v3_ref_label)

    if not arms:
        raise ValueError("No arms specified; pass --arm, --arms-json, --base-npz, or --include-cadenza-v2")

    report = run_showdown(
        arms,
        suites=args.suites,
        modes=modes,
        games=args.games,
        seed_base=args.seed_base,
        unlock_blind=args.unlock_blind_final_eval,
        strict_live_events=not bool(args.legacy_events),
        backend_name=args.backend,
        nn_precision=args.nn_precision,
        num_threads=args.num_threads,
        use_fused_rollout=not bool(args.no_fused_rollout),
        global_use_f20_exact=args.use_f20_exact,
        global_budget_ms=args.budget_ms,
        global_safety_margin_ms=args.safety_margin_ms,
        cadenza_ref=args.cadenza_ref_label,
        v3_ref=args.v3_ref_label,
    )

    out_json = Path(args.out_json)
    out_md = Path(args.out_md) if args.out_md is not None else out_json.with_suffix(".md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    json_payload = {k: v for k, v in report.items() if k != "markdown"}
    out_json.write_text(json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(report["markdown"], encoding="utf-8")
    print(report["markdown"])
    print(f"Elapsed: {report['elapsed_seconds']}s | JSON -> {out_json} | MD -> {out_md}")
    return report


if __name__ == "__main__":
    main()
