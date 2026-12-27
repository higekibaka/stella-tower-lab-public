"""MaaStellaSora 零 PyTorch 联合抓牌适配器（直接对接 climb_tower_neural 与 NoteRuntime）。

支持两种无缝工作模式：
1. 实机 MaaStellaSora 模式 (`decide_from_maa`):
   - 直接接收 MaaStellaSora 的 `PublicState`、`NoteRuntime` 音符库存/主位秘纹、`shop.py` 的 `visible_items` 货架；
   - 自动识别货架上的 `melody_of_*` 音符商品并纳入联合动作菜单（当 `enable_shop_note_buying=True`）；
   - 按 `joint_config.json` 的 `pot_budget` (0/5) 与 `note_budget` (0/15) 动态条件化推理；
   - 返回与 `ValueModel.decide()` 兼容的决策字典，同时附带 `p_grad` / `p_must6` / `p_conc1` 与 `early_reset_recommend`；
2. 仿真回放模式 (`decide_joint_state`):
   - 直接接收联合仿真器 `JointRoot` + `legal_actions` + `rules` 完成零 PyTorch 纯 NumPy 回放。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

_LOGGER = logging.getLogger(__name__)

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from stellalab import MAA_NEURAL_ROOT, ensure_trainer_on_path
from stellalab.batch_policy import BatchedNumpyPolicy
from stellalab.export_maa import NumpyConditionedJointPolicy
from stellalab.modifiers import (
    MELODY_TO_NOTE_ID,
    NOTE_IDS,
    NOTE_INDEX,
    extract_concerto_tables,
    parse_maa_note_counts,
)
from stellalab.objectives import DEFAULT_UNIVERSAL_OBJECTIVE, ModifierBudget, items_from_state
from stellalab.online_search import (
    NativeRolloutBackend,
    OnlineSearchConfig,
    OnlineZGatedSearcher,
    PublicStateSnapshot,
    SEARCH_PRESETS,
    make_search_preset,
)
from stellalab.tiny_rollout import BatchedTinyRolloutPolicy

from .postrun_advisor import (
    PostRunPlan,
    build_postrun_plan,
    concerto_tables_from_maa_discs,
    format_postrun_plan,
    load_maa_note_rules,
)

# 与 NoteStateSpace.md §7.1 一致的官方商店音符原价表（8折 72/320，5折 45/200）
DEFAULT_NOTE_BASE_PRICE_PER_QTY = {
    5: 90,
    15: 400,
}

# 同时兼容 Cadenza-II 英文塔名与 MaaStellaSora 中文塔名
TOWER_ELEMENT_NOTE_IDS: dict[str, tuple[int, ...]] = {
    "light_earth": (90021, 90022),
    "光土": (90021, 90022),
    "water_wind": (90018, 90020),
    "水风": (90018, 90020),
    "fire_dark": (90019, 90023),
    "火暗": (90019, 90023),
}


@dataclass
class JointModelConfig:
    checkpoint: Path
    model_profile: str = "universal"
    pot_budget: int = 5
    note_budget: int = 15
    prefer_grad_prob_weight: float = 0.0
    enable_shop_note_buying: bool = True
    enable_lookahead: bool = False
    lookahead_mode: str = "event_and_f20_shop"
    early_reset_enabled: bool = True
    early_reset_floor: int = 11
    early_reset_threshold: float = 0.25
    print_postrun_plan: bool = True
    tiny_rollout_npz: Path | None = None
    online_search_enabled: bool = False
    online_search_preset: str = "f19_20_hybrid_500ms"
    online_search_budget_ms: float | None = None
    online_search_safety_margin_ms: float | None = None
    online_search_num_threads: int = 4
    online_search_precision: str = "fp32"
    online_search_min_floor: int | None = None
    online_search_use_f20_exact: bool | None = None
    online_search_allow_timeout_override: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.checkpoint = Path(self.checkpoint)
        if self.tiny_rollout_npz is not None:
            self.tiny_rollout_npz = Path(self.tiny_rollout_npz)
        ModifierBudget(pot_budget=self.pot_budget, note_budget=self.note_budget)

    @staticmethod
    def supported_presets() -> tuple[str, ...]:
        return SEARCH_PRESETS

    @classmethod
    def from_json(
        cls,
        config_path: str | Path,
        *,
        profile_override: str | None = None,
        checkpoint_override: str | Path | None = None,
        tiny_rollout_override: str | Path | None = None,
        search_preset_override: str | None = None,
        online_search_enabled_override: bool | None = None,
    ) -> "JointModelConfig":
        cfg_path = Path(config_path)
        raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        profile = profile_override or str(raw.get("model_profile", "universal"))
        if checkpoint_override is not None:
            ckpt = Path(checkpoint_override)
        else:
            ckpts = raw.get("checkpoints", {})
            rel = ckpts.get(profile) or raw.get("checkpoint")
            if not rel:
                raise ValueError(f"Config missing checkpoint for profile={profile!r}")
            ckpt = Path(rel)
            if not ckpt.is_absolute():
                ckpt = (cfg_path.parent / ckpt).resolve()

        os_cfg = raw.get("online_search") if isinstance(raw.get("online_search"), Mapping) else {}
        prof_map = os_cfg.get("profile_overrides") if isinstance(os_cfg.get("profile_overrides"), Mapping) else {}
        prof_ovr = prof_map.get(profile) if isinstance(prof_map.get(profile), Mapping) else {}
        tiny_ckpts = (
            raw.get("tiny_rollout_checkpoints")
            if isinstance(raw.get("tiny_rollout_checkpoints"), Mapping)
            else {}
        )

        if tiny_rollout_override is not None:
            tiny_path: Path | None = Path(tiny_rollout_override)
        else:
            if "tiny_rollout_npz" in prof_ovr:
                raw_tiny = prof_ovr.get("tiny_rollout_npz")
            elif profile in tiny_ckpts:
                raw_tiny = tiny_ckpts.get(profile)
            else:
                raw_tiny = os_cfg.get("tiny_rollout_npz") or raw.get("tiny_rollout_npz")
            if raw_tiny:
                tiny_path = Path(str(raw_tiny))
                if not tiny_path.is_absolute():
                    tiny_path = (cfg_path.parent / tiny_path).resolve()
            else:
                tiny_path = None

        preset_name = str(
            search_preset_override
            or prof_ovr.get("preset")
            or os_cfg.get("preset", "f19_20_hybrid_500ms")
        )
        if preset_name not in SEARCH_PRESETS:
            raise ValueError(f"Unknown online_search preset={preset_name!r}; expected one of {SEARCH_PRESETS}")

        if online_search_enabled_override is not None:
            os_enabled = bool(online_search_enabled_override)
        elif "enabled" in prof_ovr and prof_ovr.get("enabled") is not None:
            os_enabled = bool(prof_ovr.get("enabled"))
        else:
            os_enabled = bool(os_cfg.get("enabled", False))

        preset_meta = (os_cfg.get("presets") or {}).get(preset_name, {}) if isinstance(os_cfg, Mapping) else {}

        def _pick_os_param(key: str) -> Any:
            if search_preset_override is not None:
                if key in preset_meta and preset_meta[key] is not None:
                    return preset_meta[key]
            if key in prof_ovr and prof_ovr[key] is not None:
                return prof_ovr[key]
            if key in os_cfg and os_cfg[key] is not None:
                return os_cfg[key]
            return preset_meta.get(key)

        raw_budget = _pick_os_param("budget_ms")
        raw_margin = _pick_os_param("safety_margin_ms")
        raw_min_floor = _pick_os_param("min_floor")
        raw_f20 = _pick_os_param("use_f20_exact")

        er = raw.get("early_reset", {})
        return cls(
            checkpoint=ckpt,
            model_profile=profile,
            pot_budget=int(raw.get("pot_budget", 5)),
            note_budget=int(raw.get("note_budget", 15)),
            prefer_grad_prob_weight=float(raw.get("prefer_grad_prob_weight", 0.0)),
            enable_shop_note_buying=bool(raw.get("enable_shop_note_buying", True)),
            enable_lookahead=bool(raw.get("enable_lookahead", False)),
            lookahead_mode=str(raw.get("lookahead_mode", "event_and_f20_shop")),
            early_reset_enabled=bool(er.get("enabled", True)),
            early_reset_floor=int(er.get("floor", 11)),
            early_reset_threshold=float(er.get("threshold", 0.25)),
            print_postrun_plan=bool(raw.get("print_postrun_plan", True)),
            tiny_rollout_npz=tiny_path,
            online_search_enabled=os_enabled,
            online_search_preset=preset_name,
            online_search_budget_ms=float(raw_budget) if raw_budget is not None else None,
            online_search_safety_margin_ms=float(raw_margin) if raw_margin is not None else None,
            online_search_num_threads=int(os_cfg.get("num_threads", 4)),
            online_search_precision=str(os_cfg.get("precision", "fp32")),
            online_search_min_floor=int(raw_min_floor) if raw_min_floor is not None else None,
            online_search_use_f20_exact=bool(raw_f20) if raw_f20 is not None else None,
            online_search_allow_timeout_override=bool(os_cfg.get("allow_timeout_override", False)),
            extra=raw,
        )


class _MaaLiteRules:
    """用 MaaStellaSora 自带 data/note_rules.json 构造的轻量规则对象，接口对齐 NoteRules。"""

    def __init__(self, rules_path: str | None = None) -> None:
        self.rules_path = rules_path
        db = load_maa_note_rules(rules_path)
        self.discs: dict[int, dict[str, Any]] = {
            int(did): dict(disc) for did, disc in db["discs"].items()
        }
        secondary_by_group: dict[int, tuple[dict[str, Any], ...]] = {}
        for gid_str, tiers in db["concerto_groups"].items():
            gid = int(gid_str)
            rows = []
            for t in tiers:
                lv = int(t.get("level", 0))
                if lv <= 0:
                    continue
                need_ids = {
                    MELODY_TO_NOTE_ID[m]: int(cnt)
                    for m, cnt in t.get("need", {}).items()
                    if m in MELODY_TO_NOTE_ID and int(cnt) > 0
                }
                rows.append({"level": lv, "need": need_ids, "score": int(t.get("score", 0))})
            secondary_by_group[gid] = tuple(sorted(rows, key=lambda r: r["level"]))
        self.secondary_by_group = secondary_by_group
        self._table_cache: dict[tuple[int, ...], tuple] = {}

    def drop_pool(self, setup: Any) -> tuple[int, ...]:
        tower = getattr(setup, "tower", "light_earth")
        elements = TOWER_ELEMENT_NOTE_IDS.get(str(tower), ())
        lead_el = getattr(setup, "lead_element", None)
        if lead_el is not None:
            eet_to_nid = {1: 90018, 2: 90019, 3: 90021, 4: 90020, 5: 90022, 6: 90023}
            el_nid = eet_to_nid.get(int(lead_el), int(lead_el))
            if el_nid in elements:
                elements = (el_nid,)
        return tuple(range(90011, 90018)) + elements

    def disc_groups(self, disc_id: int) -> tuple:
        key = (int(disc_id),)
        if key not in self._table_cache:
            groups, _ = concerto_tables_from_maa_discs(key, rules_path=self.rules_path)
            converted = []
            for lv_reqs in groups:
                tiers = []
                for reqs in lv_reqs:
                    tiers.append(SimpleNamespace(requirements=tuple((NOTE_IDS[ni], cnt) for ni, cnt in reqs)))
                converted.append(SimpleNamespace(tiers=tuple(tiers)))
            self._table_cache[key] = tuple(converted)
        return self._table_cache[key]

    def concerto_levels(
        self, notes: Sequence[int], main_disc_ids: Sequence[int]
    ) -> tuple[dict[str, Any], ...]:
        """对齐 NoteRules.concerto_levels，支持终盘商店 1 步精确终局评估。"""
        levels: list[dict[str, Any]] = []
        for disc_id in main_disc_ids:
            disc = self.discs.get(int(disc_id))
            if disc is None:
                continue
            for group_id in disc.get("secondary_group_ids", ()):
                gid = int(group_id)
                eligible = [
                    row
                    for row in self.secondary_by_group.get(gid, ())
                    if all(notes[NOTE_INDEX[int(n)]] >= cnt for n, cnt in row["need"].items())
                ]
                best = max(eligible, key=lambda item: item["level"], default=None)
                levels.append(
                    {
                        "disc_id": int(disc_id),
                        "group_id": gid,
                        "secondary_id": None if best is None else best.get("id"),
                        "level": 0 if best is None else int(best["level"]),
                        "score": 0 if best is None else int(best["score"]),
                    }
                )
        return tuple(levels)


def _parse_maa_note_counts(note_inventory: Mapping[str, Any] | Sequence[int] | None) -> tuple[int, ...]:
    """把 MaaStellaSora NoteRuntime.current_inventory() 或 13 元整数数组统一为 13 维音符计数。"""
    return parse_maa_note_counts(note_inventory)


def _extract_disc_ids(main_discs: Sequence[Any] | None) -> tuple[int, ...]:
    """从 NoteRuntime.setup['main_discs'] 或纯整数列表提取最多 3 张主位秘纹 ID。"""
    if not main_discs:
        return ()
    ids: list[int] = []
    for d in main_discs:
        if isinstance(d, (int, np.integer)) and not isinstance(d, bool):
            ids.append(int(d))
        elif isinstance(d, Mapping):
            did = d.get("id")
            if did is None:
                did = d.get("disc_id")
            if did is not None:
                ids.append(int(did))
    return tuple(ids[:3])


class JointMaaAdapter:
    """零 PyTorch 条件化联合抓牌适配器，可直接替代/包装 MaaStellaSora ValueModel（兼容 v1/v2/v3/v4）。"""

    def __init__(
        self,
        config: JointModelConfig,
        *,
        rules_path: str | None = None,
    ) -> None:
        ensure_trainer_on_path()
        self.config = config
        self.policy = NumpyConditionedJointPolicy.load(config.checkpoint)
        self.lite_rules = _MaaLiteRules(rules_path=rules_path)
        self.rules_path = rules_path
        self.tiny_rollout_policy: BatchedTinyRolloutPolicy | None = None
        self.tiny_load_error: str = ""
        if config.tiny_rollout_npz is not None:
            tp = Path(config.tiny_rollout_npz)
            if tp.is_file():
                try:
                    self.tiny_rollout_policy = BatchedTinyRolloutPolicy.load(tp, pretranspose=True)
                except Exception as exc:
                    self.tiny_rollout_policy = None
                    self.tiny_load_error = f"tiny_load_failed:{type(exc).__name__}:{exc}"
            else:
                self.tiny_load_error = f"tiny_missing:{tp.name}"
        self._search_config: OnlineSearchConfig | None = None
        self._batched_policy: BatchedNumpyPolicy | None = None
        self._search_backend: NativeRolloutBackend | None = None
        self._searcher: OnlineZGatedSearcher | None = None
        self._search_init_failed: bool = False
        self._search_init_error: str = ""
        self._dll_loaded: bool = self._probe_dll_loaded()
        self._shop_shelf_cache: dict[str, Any] | None = None
        self._logged_fallbacks: set[str] = set()
        self.reset_episode_stats()
        if config.online_search_enabled:
            self._init_search_config()
            self._ensure_searcher(self.lite_rules)

    @staticmethod
    def _probe_dll_loaded() -> bool:
        try:
            from stellalab.native_sim import is_native_sim_available

            return bool(is_native_sim_available())
        except Exception:
            return False

    def reset_episode_stats(self) -> None:
        self._shop_shelf_cache = None
        self._logged_fallbacks = set()
        self._episode_stats: dict[str, Any] = {
            "decisions_total": 0,
            "backend_counts": {},
            "fallback_counts": {},
            "last_backend": "",
            "last_fallback_reason": "",
            "incomplete_disc_fallbacks": 0,
        }

    def _record_episode_obs(
        self,
        actual_backend: str,
        fallback_reason: str,
        *,
        incomplete_discs: bool = False,
    ) -> dict[str, Any]:
        stats = self._episode_stats
        stats["decisions_total"] += 1
        bc = stats["backend_counts"]
        bc[actual_backend] = int(bc.get(actual_backend, 0)) + 1
        stats["last_backend"] = actual_backend
        stats["last_fallback_reason"] = fallback_reason
        if fallback_reason:
            fc = stats["fallback_counts"]
            fc[fallback_reason] = int(fc.get(fallback_reason, 0)) + 1
            if (
                fallback_reason not in self._logged_fallbacks
                and not fallback_reason.startswith(("outside_search_trigger_window", "below_min_floor", "phase_disabled", "q_gap_clear", "f20_exact:"))
            ):
                self._logged_fallbacks.add(fallback_reason)
                _LOGGER.warning(
                    "[JointMaaAdapter] backend=%s fallback_reason=%s",
                    actual_backend,
                    fallback_reason,
                )
        if incomplete_discs:
            stats["incomplete_disc_fallbacks"] += 1
        return self.get_episode_stats()

    def _resolve_effective_visible_items(
        self,
        core_state: Any,
        visible_items: Sequence[Mapping[str, Any]] | None,
    ) -> list[dict[str, Any]] | None:
        phase = str(getattr(core_state, "phase", ""))
        src = getattr(core_state, "source", None)
        is_shop_reward = bool(
            phase in ("PAGE", "ENHANCE_PAGE")
            and src is not None
            and str(getattr(src, "returnPhase", "")) == "SHOP"
        )
        if phase != "SHOP" and not is_shop_reward:
            self._shop_shelf_cache = None
            return None

        visit_key = (
            int(getattr(core_state, "floor", 0)),
            int(getattr(core_state, "node", 0)),
            int(getattr(core_state, "shopOrdinal", 0)),
            int(getattr(core_state, "restocks", 0)),
        )
        cur_stock = getattr(core_state, "stock", ((0, 0, 0), (0, 0, 0)))

        if visible_items is not None:
            items_copy = [dict(it) for it in visible_items]
            self._shop_shelf_cache = {
                "visit_key": visit_key,
                "items": [dict(it) for it in items_copy],
                "shop_stock": cur_stock,
                "pending_action": None,
            }
            return items_copy

        cache = self._shop_shelf_cache
        if cache is None or cache.get("visit_key") != visit_key:
            self._shop_shelf_cache = None
            return None

        cached_items = [dict(it) for it in cache.get("items", ())]
        shop_stock = cache.get("shop_stock", ((0, 0, 0), (0, 0, 0)))
        pending = cache.get("pending_action")

        has_tracked_stock = any(int(c) > 0 for row in shop_stock for c in row)
        if has_tracked_stock and cur_stock != shop_stock:
            for role_idx, spec in ((0, False), (1, True)):
                for p_idx, price in enumerate((100, 160, 200)):
                    target_rem = max(0, int(cur_stock[role_idx][p_idx]))
                    matching = [
                        it
                        for it in cached_items
                        if not bool(it.get("bought", False))
                        and MELODY_TO_NOTE_ID.get(str(it.get("internal_name", ""))) is None
                        and bool(it.get("trekker_specified", False)) == spec
                        and int(it.get("price", 0)) == price
                    ]
                    excess = len(matching) - target_rem
                    for k in range(max(0, excess)):
                        matching[k]["bought"] = True
        elif pending is not None:
            p_kind = str(getattr(pending, "kind", ""))
            p_key = str(getattr(pending, "key", "") or "")
            p_idx = int(getattr(pending, "index", -1))
            p_price = int(getattr(pending, "price", 0))
            p_type = int(getattr(pending, "type", 0))
            if p_kind == "BUY":
                marked = False
                if p_key.startswith("shop_slot_"):
                    try:
                        slot_num = int(p_key.split("_")[-1])
                    except ValueError:
                        slot_num = p_idx
                    for it in cached_items:
                        if not bool(it.get("bought", False)) and int(it.get("slot", -999)) == slot_num:
                            it["bought"] = True
                            marked = True
                            break
                if not marked:
                    want_spec = p_type == 2
                    for it in cached_items:
                        if (
                            not bool(it.get("bought", False))
                            and MELODY_TO_NOTE_ID.get(str(it.get("internal_name", ""))) is None
                            and int(it.get("price", 0)) == p_price
                            and (p_type == 0 or bool(it.get("trekker_specified", False)) == want_spec)
                        ):
                            it["bought"] = True
                            break
            elif p_kind == "BUY_NOTE":
                marked = False
                if p_key.startswith("shop_note_slot_"):
                    try:
                        slot_num = int(p_key.split("_")[-1])
                    except ValueError:
                        slot_num = -1
                    for it in cached_items:
                        if not bool(it.get("bought", False)) and int(it.get("slot", -999)) == slot_num:
                            it["bought"] = True
                            marked = True
                            break
                if not marked:
                    for it in cached_items:
                        nid = MELODY_TO_NOTE_ID.get(str(it.get("internal_name", "")))
                        if (
                            not bool(it.get("bought", False))
                            and nid == p_type
                            and int(it.get("price", 0)) == p_price
                        ):
                            it["bought"] = True
                            break

        self._shop_shelf_cache = {
            "visit_key": visit_key,
            "items": [dict(it) for it in cached_items],
            "shop_stock": cur_stock,
            "pending_action": None,
        }
        return cached_items

    def _update_shop_shelf_after_decision(self, phase: str, selected_action: Any) -> None:
        if phase != "SHOP" or self._shop_shelf_cache is None or selected_action is None:
            return
        ak = str(getattr(selected_action, "kind", ""))
        if ak in ("BUY", "BUY_NOTE"):
            self._shop_shelf_cache["pending_action"] = selected_action
        else:
            self._shop_shelf_cache["pending_action"] = None

    def get_episode_stats(self) -> dict[str, Any]:
        self._dll_loaded = self._probe_dll_loaded()
        return {
            "decisions_total": int(self._episode_stats["decisions_total"]),
            "backend_counts": dict(self._episode_stats["backend_counts"]),
            "fallback_counts": dict(self._episode_stats["fallback_counts"]),
            "last_backend": str(self._episode_stats["last_backend"]),
            "last_fallback_reason": str(self._episode_stats["last_fallback_reason"]),
            "incomplete_disc_fallbacks": int(self._episode_stats["incomplete_disc_fallbacks"]),
            "tiny_loaded": self.tiny_loaded,
            "dll_loaded": self.dll_loaded,
            "search_configured": self.search_configured,
            "search_ready": self.search_ready,
        }

    def _init_search_config(self) -> None:
        try:
            cfg = make_search_preset(
                self.config.online_search_preset,
                budget_ms=self.config.online_search_budget_ms,
                safety_margin_ms=self.config.online_search_safety_margin_ms,
                num_threads=self.config.online_search_num_threads,
                use_f20_exact=self.config.online_search_use_f20_exact,
                allow_buy_note=self.config.enable_shop_note_buying,
            )
            if self.config.online_search_min_floor is not None:
                cfg = replace(cfg, trigger=replace(cfg.trigger, min_floor=int(self.config.online_search_min_floor)))
            if self.config.online_search_allow_timeout_override:
                cfg = replace(cfg, allow_timeout_override=True)
            self._search_config = cfg
            self._search_init_failed = False
            self._search_init_error = ""
        except Exception as exc:
            self._search_config = None
            self._search_init_failed = True
            self._search_init_error = f"search_config_failed:{type(exc).__name__}:{exc}"

    def _ensure_searcher(self, use_rules: Any) -> OnlineZGatedSearcher | None:
        if not self.config.online_search_enabled or self._search_init_failed:
            return None
        if self._search_config is None:
            self._init_search_config()
            if self._search_config is None:
                return None
        self._dll_loaded = self._probe_dll_loaded()
        if self._searcher is not None:
            if self._dll_loaded:
                return self._searcher
            self._search_init_error = "native_dll_unavailable"
            return None
        try:
            if not self._dll_loaded:
                self._search_init_error = "native_dll_unavailable"
                return None
            if self._batched_policy is None:
                self._batched_policy = BatchedNumpyPolicy.load(self.config.checkpoint, pretranspose=True)
            backend = NativeRolloutBackend(
                rules=use_rules,
                nn_precision=self.config.online_search_precision,
                num_threads=self.config.online_search_num_threads,
                use_fused_rollout=True,
                strict_live_events=True,
            )
            if backend.ensure_nn_model(self._batched_policy) is None:
                backend.close_nn()
                self._search_init_failed = True
                self._search_init_error = "native_nn_probe_failed"
                return None
            if self.tiny_rollout_policy is not None:
                if backend.ensure_tiny_nn_model(self.tiny_rollout_policy) is None:
                    self.tiny_rollout_policy = None
                    if not self.tiny_load_error:
                        self.tiny_load_error = "tiny_native_probe_failed"
            self._search_backend = backend
            self._searcher = OnlineZGatedSearcher(
                self._batched_policy,
                backend,
                self._search_config,
                rollout_tiny_policy=self.tiny_rollout_policy,
            )
            self._search_init_error = ""
            return self._searcher
        except Exception as exc:
            self._search_init_failed = True
            self._search_init_error = f"searcher_init_failed:{type(exc).__name__}:{exc}"
            return None

    @property
    def tiny_loaded(self) -> bool:
        return self.tiny_rollout_policy is not None

    @property
    def dll_loaded(self) -> bool:
        self._dll_loaded = self._probe_dll_loaded()
        return self._dll_loaded

    @property
    def search_configured(self) -> bool:
        return bool(self.config.online_search_enabled)

    @property
    def search_ready(self) -> bool:
        return bool(
            self.config.online_search_enabled
            and self._search_config is not None
            and self._searcher is not None
            and not self._search_init_failed
            and self.dll_loaded
        )

    @property
    def online_search_active(self) -> bool:
        return self.search_ready

    def close(self) -> None:
        if self._search_backend is not None:
            try:
                self._search_backend.close_nn()
            except Exception:
                pass
            self._search_backend = None
        self._searcher = None

    def __enter__(self) -> "JointMaaAdapter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @classmethod
    def from_config_file(
        cls,
        config_path: str | Path | None = None,
        *,
        profile: str | None = None,
        checkpoint: str | Path | None = None,
        tiny_rollout_npz: str | Path | None = None,
        search_preset: str | None = None,
        online_search_enabled: bool | None = None,
        rules_path: str | None = None,
    ) -> "JointMaaAdapter":
        cfg_path = Path(config_path) if config_path is not None else (_THIS_DIR / "joint_config.json")
        cfg = JointModelConfig.from_json(
            cfg_path,
            profile_override=profile,
            checkpoint_override=checkpoint,
            tiny_rollout_override=tiny_rollout_npz,
            search_preset_override=search_preset,
            online_search_enabled_override=online_search_enabled,
        )
        return cls(cfg, rules_path=rules_path)

    def set_budgets(self, *, pot_budget: int | None = None, note_budget: int | None = None) -> None:
        """运行时动态切换臻藏之酿 (0/5) 与万籁之音 (0/15) 预算。"""
        next_pb = self.config.pot_budget if pot_budget is None else int(pot_budget)
        next_nb = self.config.note_budget if note_budget is None else int(note_budget)
        ModifierBudget(pot_budget=next_pb, note_budget=next_nb)
        self.config.pot_budget = next_pb
        self.config.note_budget = next_nb

    def decide_joint_state(self, state, actions: Sequence, rules=None) -> dict[str, Any]:
        """直接对联合仿真器 JointRoot 做零 PyTorch 推理决策。"""
        use_rules = rules if rules is not None else self.lite_rules
        res = self.policy.decide_joint(
            state,
            actions,
            use_rules,
            pot_budget=self.config.pot_budget,
            note_budget=self.config.note_budget,
            early_reset_floor=self.config.early_reset_floor if self.config.early_reset_enabled else 99,
            early_reset_threshold=self.config.early_reset_threshold,
            prefer_grad_prob_weight=self.config.prefer_grad_prob_weight,
            enable_lookahead=self.config.enable_lookahead,
            lookahead_mode=self.config.lookahead_mode,
        )
        return res

    def decide_from_maa(
        self,
        core_state,
        actions: Sequence,
        *,
        note_inventory: Mapping[str, Any] | Sequence[int] | None = None,
        main_discs: Sequence[Any] | None = None,
        visible_items: Sequence[Mapping[str, Any]] | None = None,
        tower: str = "light_earth",
        lead_element: int | None = None,
        original_pools: Sequence[Sequence[int]] | None = None,
        event_disabled: Sequence[int] = (),
        rules=None,
    ) -> dict[str, Any]:
        """直接对接 MaaStellaSora 实机对象 (PublicState + NoteRuntime + shop visible_items)。"""
        notes = _parse_maa_note_counts(note_inventory)
        raw_disc_ids = _extract_disc_ids(main_discs)
        use_rules = rules if rules is not None else self.lite_rules
        known_discs = getattr(use_rules, "discs", None)
        if known_discs is not None:
            disc_ids = tuple(d for d in raw_disc_ids if d in known_discs)
        else:
            disc_ids = raw_disc_ids

        concerto_groups = extract_concerto_tables(use_rules, disc_ids) if len(disc_ids) == 3 else ()
        discs_complete = len(disc_ids) == 3 and len(concerto_groups) == 6
        concerto_status = "known" if discs_complete else "unknown"

        # 构造货架上的商品列表 (goods) 与可买音符动作 (BUY_NOTE)；SHOP 与商店触发的 PAGE/ENHANCE_PAGE 奖励页保留剩余货架
        phase = str(getattr(core_state, "phase", ""))
        src = getattr(core_state, "source", None)
        keep_shop_shelf = bool(
            phase == "SHOP"
            or (
                phase in ("PAGE", "ENHANCE_PAGE")
                and src is not None
                and str(getattr(src, "returnPhase", "")) == "SHOP"
            )
        )
        eff_visible_items = self._resolve_effective_visible_items(core_state, visible_items)
        joint_actions = list(actions)
        shop_goods = []
        note_action_to_ui_slot: dict[int, int] = {}

        if keep_shop_shelf and eff_visible_items:
            coins = int(getattr(core_state, "coins", 0))
            sid = 0
            for item in eff_visible_items:
                if item.get("bought", False):
                    continue
                iname = str(item.get("internal_name", ""))
                price = int(item.get("price", 0))
                qty = int(item.get("quantity", 5 if iname in MELODY_TO_NOTE_ID else 1))
                ui_slot = int(item.get("slot", sid + 1))
                nid = MELODY_TO_NOTE_ID.get(iname)
                if nid is not None:
                    if price <= 0:
                        continue
                    base_price = max(
                        price,
                        DEFAULT_NOTE_BASE_PRICE_PER_QTY.get(qty, max(price, int(qty * 18))),
                    )
                    shop_goods.append(
                        SimpleNamespace(
                            sid=sid,
                            slot_id=sid,
                            type="note",
                            note_id=nid,
                            quantity=qty,
                            price=price,
                            base_price=base_price,
                            bought=False,
                        )
                    )
                    if (
                        phase == "SHOP"
                        and discs_complete
                        and self.config.enable_shop_note_buying
                        and price <= coins
                        and notes[NOTE_INDEX[nid]] < 99
                    ):
                        act_idx = len(joint_actions)
                        joint_actions.append(
                            SimpleNamespace(
                                kind="BUY_NOTE",
                                index=sid + 1,
                                price=price,
                                type=nid,
                                key=f"shop_note_slot_{ui_slot}",
                            )
                        )
                        note_action_to_ui_slot[act_idx] = ui_slot
                    sid += 1
                else:
                    drink_kind = "specified_drink" if item.get("trekker_specified", False) else "drink"
                    shop_goods.append(
                        SimpleNamespace(
                            sid=sid,
                            slot_id=sid,
                            type=drink_kind,
                            note_id=0,
                            quantity=qty,
                            price=price,
                            base_price=price,
                            bought=False,
                        )
                    )
                    sid += 1

        if not joint_actions:
            obs = self._record_episode_obs("terminal", "", incomplete_discs=not discs_complete)
            return {
                "action_index": -1,
                "action": None,
                "q_values": [],
                "best_q": 0.0,
                "p_grad": 0.0 if discs_complete else None,
                "p_must6": 0.0 if discs_complete else None,
                "p_conc1": 0.0 if discs_complete else None,
                "best_action_p_grad": 0.0 if discs_complete else None,
                "early_reset_recommend": False,
                "concerto_status": concerto_status,
                "actual_backend": "terminal",
                "fallback_reason": "",
                "tiny_loaded": obs["tiny_loaded"],
                "dll_loaded": obs["dll_loaded"],
                "search_configured": obs["search_configured"],
                "search_ready": obs["search_ready"],
                "episode_stats": obs,
                "floor": int(getattr(core_state, "floor", 0)),
                "budget": {
                    "pot_budget": self.config.pot_budget,
                    "note_budget": self.config.note_budget,
                },
                "selected_note_slot": None,
                "note_action_slots": {},
                "joint_actions": [],
                "model_profile": self.config.model_profile,
                "checkpoint": self.config.checkpoint.name,
                "terminal": True,
            }

        # 构造与 encode_joint_menu 兼容的轻量 JointState 视图
        setup = SimpleNamespace(
            tower=tower,
            main_disc_ids=disc_ids,
            main_discs=disc_ids,
            lead_element=lead_element,
        )
        joint_state = SimpleNamespace(
            core=core_state,
            notes=notes,
            setup=setup,
            goods=tuple(shop_goods),
            shop_note_goods=tuple(g for g in shop_goods if g.type == "note"),
        )

        # 若主位秘纹识别不全 (<3 张)，标为 unknown、禁用联合毕业推断与在线搜索并安全退回纯潜能分数
        if not discs_complete:
            from stellalab.features_joint import encode_joint_menu

            pure_feat = encode_joint_menu(joint_state, joint_actions, use_rules, ModifierBudget(0, 0))
            _, _, pure_actor_q = self.policy._run_pure_numpy(pure_feat["pure_rows"])
            j2p = pure_feat["joint_to_pure"]
            has_pure = j2p >= 0
            safe_idx = np.maximum(j2p, 0)
            q_pure = np.where(has_pure, pure_actor_q[safe_idx], np.float32(-1e9)).astype(np.float32)
            best_idx = int(np.argmax(q_pure))
            self._update_shop_shelf_after_decision(phase, joint_actions[best_idx])
            obs = self._record_episode_obs(
                "pure_potential_fallback",
                "incomplete_main_discs",
                incomplete_discs=True,
            )
            return {
                "action_index": best_idx,
                "action": joint_actions[best_idx],
                "q_values": q_pure.tolist(),
                "best_q": float(q_pure[best_idx]),
                "p_grad": None,
                "p_must6": None,
                "p_conc1": None,
                "best_action_p_grad": None,
                "early_reset_recommend": False,
                "concerto_status": "unknown",
                "actual_backend": "pure_potential_fallback",
                "fallback_reason": "incomplete_main_discs",
                "tiny_loaded": obs["tiny_loaded"],
                "dll_loaded": obs["dll_loaded"],
                "search_configured": obs["search_configured"],
                "search_ready": obs["search_ready"],
                "episode_stats": obs,
                "floor": int(getattr(core_state, "floor", 0)),
                "budget": {
                    "pot_budget": int(self.config.pot_budget),
                    "note_budget": int(self.config.note_budget),
                },
                "selected_note_slot": None,
                "note_action_slots": {},
                "joint_actions": joint_actions,
                "model_profile": self.config.model_profile,
                "checkpoint": self.config.checkpoint.name,
            }

        res: dict[str, Any] | None = None
        search_configured = self.search_configured
        search_ready = self.search_ready
        actual_backend = "direct_joint"
        fallback_reason = ""

        if search_configured:
            if not self.dll_loaded:
                fallback_reason = self._search_init_error or "native_dll_unavailable"
            elif self._search_init_failed or self._search_config is None:
                fallback_reason = self._search_init_error or "search_init_failed"
            else:
                fl = int(getattr(core_state, "floor", 0))
                trig = self._search_config.trigger
                if (
                    len(joint_actions) >= max(2, int(trig.min_actions))
                    and phase in trig.enabled_phases
                    and int(trig.min_floor) <= fl <= int(trig.max_floor)
                ):
                    searcher = self._ensure_searcher(use_rules)
                    if searcher is None:
                        fallback_reason = self._search_init_error or "searcher_unavailable"
                    else:
                        try:
                            if original_pools is not None:
                                orig_p = original_pools
                            else:
                                buckets = [list(p) for p in core_state.pools]
                                for role, quality, target, _level, count in core_state.H:
                                    pi = 2 * (int(role) - 1) + int(quality) - 1
                                    buckets[pi].extend([int(target)] * int(count))
                                orig_p = tuple(tuple(b) for b in buckets)
                            snap = PublicStateSnapshot.from_maa_state(
                                core_state,
                                original_pools=orig_p,
                                note_context={
                                    "counts": list(notes),
                                    "main_discs": list(disc_ids),
                                    "tower": tower,
                                    "lead_element": lead_element,
                                },
                                visible_items=eff_visible_items,
                                event_disabled=event_disabled,
                                lead_element=lead_element,
                            )
                            budget = ModifierBudget(self.config.pot_budget, self.config.note_budget)
                            dec = searcher.decide(
                                snap,
                                joint_actions,
                                use_rules,
                                budget,
                                DEFAULT_UNIVERSAL_OBJECTIVE,
                                allow_buy_note=self.config.enable_shop_note_buying,
                            )
                            q = np.asarray(dec.q_values, dtype=np.float32)
                            sp = np.asarray(dec.state_probs, dtype=np.float32)
                            best_idx = int(dec.action_index)
                            er_floor = self.config.early_reset_floor if self.config.early_reset_enabled else 99
                            actual_backend = dec.actual_backend or (
                                "native_tiny" if self.tiny_loaded else "native_fused"
                            )
                            fallback_reason = dec.fallback_reason
                            if (
                                not fallback_reason
                                and self.tiny_load_error
                                and actual_backend in ("native_fused", "native_2ply")
                            ):
                                fallback_reason = self.tiny_load_error
                            obs = self._record_episode_obs(actual_backend, fallback_reason)
                            res = {
                                "action_index": best_idx,
                                "action": joint_actions[best_idx],
                                "q_values": q.tolist(),
                                "best_q": float(q[best_idx]),
                                "p_grad": float(sp[0]),
                                "p_must6": float(sp[1]),
                                "p_conc1": float(sp[2]),
                                "best_action_p_grad": float(sp[0]),
                                "early_reset_recommend": bool(fl >= er_floor and float(sp[0]) < self.config.early_reset_threshold),
                                "concerto_status": "known",
                                "actual_backend": actual_backend,
                                "fallback_reason": fallback_reason,
                                "tiny_loaded": obs["tiny_loaded"],
                                "dll_loaded": obs["dll_loaded"],
                                "search_configured": obs["search_configured"],
                                "search_ready": obs["search_ready"],
                                "episode_stats": obs,
                                "floor": fl,
                                "budget": {
                                    "pot_budget": int(self.config.pot_budget),
                                    "note_budget": int(self.config.note_budget),
                                },
                                "lookahead_used": False,
                                "lookahead_mode": "off",
                                "online_search": {
                                    "triggered": bool(dec.search_triggered),
                                    "override_applied": bool(dec.override_applied),
                                    "trigger_reason": str(dec.trigger_reason),
                                    "base_action_index": int(dec.base_action_index),
                                    "chosen_action_index": best_idx,
                                    "chosen_z": round(float(dec.chosen_z), 3) if np.isfinite(dec.chosen_z) else float("inf"),
                                    "deadline_hit": bool(dec.deadline_hit),
                                    "elapsed_ms": round(float(dec.elapsed_ms), 2),
                                    "stage1_particles": int(dec.stage1_particles),
                                    "stage2_particles": int(dec.stage2_particles),
                                    "rollout_steps": int(dec.rollout_steps),
                                    "preset": self.config.online_search_preset,
                                    "tiny_rollout_active": self.tiny_loaded,
                                    "tiny_loaded": obs["tiny_loaded"],
                                    "dll_loaded": obs["dll_loaded"],
                                    "search_configured": obs["search_configured"],
                                    "search_ready": obs["search_ready"],
                                    "actual_backend": actual_backend,
                                    "fallback_reason": fallback_reason,
                                },
                            }
                        except Exception as exc:
                            res = None
                            actual_backend = "direct_joint_fallback"
                            fallback_reason = f"search_error:{type(exc).__name__}:{exc}"
                else:
                    fallback_reason = "outside_search_trigger_window"

        if res is None:
            res = self.decide_joint_state(joint_state, joint_actions, rules=use_rules)
            obs = self._record_episode_obs(actual_backend, fallback_reason)
            res["concerto_status"] = "known"
            res["actual_backend"] = actual_backend
            res["fallback_reason"] = fallback_reason
            res["tiny_loaded"] = obs["tiny_loaded"]
            res["dll_loaded"] = obs["dll_loaded"]
            res["search_configured"] = obs["search_configured"]
            res["search_ready"] = obs["search_ready"]
            res["episode_stats"] = obs
        best_idx = res["action_index"]
        self._update_shop_shelf_after_decision(phase, joint_actions[best_idx])
        res["selected_note_slot"] = note_action_to_ui_slot.get(best_idx)
        res["note_action_slots"] = dict(note_action_to_ui_slot)
        res["joint_actions"] = joint_actions
        res["model_profile"] = self.config.model_profile
        res["checkpoint"] = self.config.checkpoint.name
        return res

    def advise_postrun(
        self,
        core_state,
        note_inventory: Mapping[str, Any] | Sequence[int],
        main_discs: Sequence[Any],
        *,
        slot_labels: Mapping[int, str] | None = None,
    ) -> tuple[PostRunPlan, str]:
        """在结算界面生成精确「臻藏之酿 + 万籁之音」操作清单（含结构化对象与中文文本）。"""
        items = items_from_state(core_state.H, core_state.pools)
        notes = _parse_maa_note_counts(note_inventory)
        disc_ids = _extract_disc_ids(main_discs)
        plan = build_postrun_plan(
            items,
            notes,
            disc_ids,
            pot_budget=self.config.pot_budget,
            note_budget=self.config.note_budget,
            slot_labels=slot_labels,
            rules_path=self.rules_path,
        )
        return plan, format_postrun_plan(plan)
