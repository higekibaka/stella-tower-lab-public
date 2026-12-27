"""Portable NumPy action critic used by the Maa integration.

The fixed distribution checkpoint is loaded once per agent process.
"""
from __future__ import annotations

import json
import hashlib
import logging
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

_LOGGER = logging.getLogger(__name__)

from .critic.environment import PublicState, Action, legal_actions, sim
from .critic.features import FEATURE_VERSION
from .critic.network import MODEL_VERSION
from .critic.policy import QPolicy
from .critic.presets import Preset, canonical_seed
from .deployment_preset import DeploymentPreset
from .event_policy import EVENT_POLICY_ID, EVENT_VALUE_SAMPLES, select_last_best
from .joint_engine import (
    MaaNativeSearcher,
    NumpyConditionedJointPolicy,
    get_default_note_rules,
    is_native_sim_available,
    load_joint_config,
    resolve_checkpoint_path,
    resolve_online_search_config,
)
from .joint_engine.modifiers import MELODY_TO_NOTE_ID, ModifierBudget, extract_concerto_tables


EVENT_VALUE_METHOD = "exact_outcomes_next_policy_value_v1"
# Keep identical future draws across checkpoint upgrades for the same public menu.
EVENT_SEED_DOMAIN = "tower_event_public_outcomes_v1"


def _action_key(action: Action) -> str:
    if action.kind == "BUY_NOTE":
        return action.key or f"05_BUY_NOTE_{action.type}_{action.price:04d}_{action.index:02d}"
    return sim.action_key(action)


class ValueModel:
    def __init__(self, plugin_dir=None):
        self.root = Path(plugin_dir or Path(__file__).resolve().parent)
        self._joint_cache: dict[str, tuple[NumpyConditionedJointPolicy, Path, str]] = {}
        self._searcher_cache: dict[str, tuple[MaaNativeSearcher | None, str, object]] = {}
        self._joint_rules = None
        self._active_joint_policy: NumpyConditionedJointPolicy | None = None
        self._active_searcher: MaaNativeSearcher | None = None
        self._online_search_enabled: bool = False
        self._online_search_preset: str = "v4_tiny_500ms"
        self._online_search_config = None
        self._search_init_error: str = ""
        self._shop_shelf_cache: dict | None = None
        self._logged_fallbacks: set[str] = set()
        self.reset_episode_stats()
        self._load()
        self._init_joint_config()

    def reset_episode_stats(self):
        self._shop_shelf_cache = None
        self._logged_fallbacks = set()
        self._episode_stats = {
            "decisions_total": 0,
            "backend_counts": {},
            "fallback_counts": {},
            "last_backend": "",
            "last_fallback_reason": "",
            "incomplete_disc_fallbacks": 0,
        }

    def get_episode_stats(self):
        dll_loaded = bool(is_native_sim_available())
        tiny_loaded = bool(
            self._active_searcher is not None and getattr(self._active_searcher, "has_tiny_rollout", False)
        )
        return {
            "decisions_total": int(self._episode_stats["decisions_total"]),
            "backend_counts": dict(self._episode_stats["backend_counts"]),
            "fallback_counts": dict(self._episode_stats["fallback_counts"]),
            "last_backend": str(self._episode_stats["last_backend"]),
            "last_fallback_reason": str(self._episode_stats["last_fallback_reason"]),
            "incomplete_disc_fallbacks": int(self._episode_stats["incomplete_disc_fallbacks"]),
            "dll_loaded": dll_loaded,
            "tiny_loaded": tiny_loaded,
            "search_configured": self.search_configured,
            "search_ready": self.search_ready,
        }

    def _record_episode_obs(self, actual_backend: str, fallback_reason: str = "", *, incomplete_discs: bool = False):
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
                    "[ValueModel] backend=%s fallback_reason=%s",
                    actual_backend,
                    fallback_reason,
                )
        if incomplete_discs:
            stats["incomplete_disc_fallbacks"] += 1
        return self.get_episode_stats()

    def _resolve_effective_visible_items(self, core_state, visible_items):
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

    def _update_shop_shelf_after_decision(self, phase: str, selected_action) -> None:
        if phase != "SHOP" or self._shop_shelf_cache is None or selected_action is None:
            return
        ak = str(getattr(selected_action, "kind", ""))
        if ak in ("BUY", "BUY_NOTE"):
            self._shop_shelf_cache["pending_action"] = selected_action
        else:
            self._shop_shelf_cache["pending_action"] = None

    def _load(self):
        selection = json.loads((self.root / "model.json").read_text(encoding="utf-8-sig"))
        checkpoint = Path(selection["checkpoint"])
        if not checkpoint.is_absolute():
            checkpoint = self.root / checkpoint
        model_id = selection.get("model_id", checkpoint.stem)
        actor = QPolicy.load(checkpoint)
        checkpoint_rules = actor.model.metadata.get("rules_version")
        if checkpoint_rules and checkpoint_rules != sim.MODEL_VERSION:
            raise ValueError(f"模型规则 {checkpoint_rules} 与模块规则 {sim.MODEL_VERSION} 不一致。")
        self.base_actor = actor
        self.base_model_id = model_id
        self.base_checkpoint = checkpoint
        self.base_versions = {
            "policy_mode": "potential_only", "model_id": model_id,
            "event_policy_id": EVENT_POLICY_ID,
            "event_evaluation_method": EVENT_VALUE_METHOD,
            "state_schema_version": sim.MODEL_VERSION,
            "observation_adapter_version": "identity_ordered_pools_r4_v1",
            "action_schema_version": "potential_actions_v1",
            "objective": {"id": "terminal_ordinary_potential_score_v1",
                          "direction": "maximize", "aggregation": "weighted_sum",
                          "weights": {"ordinary_potential_score": 1}},
            "value_semantics": actor.model.metadata.get("value_semantics"),
            "feature_version": FEATURE_VERSION, "network_version": MODEL_VERSION,
            "rules_version": sim.MODEL_VERSION, "policy": "direct_argmax",
            "checkpoint_rules_version": checkpoint_rules,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        }
        self.actor = actor
        self.model_id = model_id
        self.checkpoint = checkpoint
        self.versions = dict(self.base_versions)

    def _init_joint_config(self):
        cfg = load_joint_config(self.root)
        self._joint_config = cfg
        self._joint_enabled = bool(cfg.get("enabled", False))
        env_profile = os.environ.get("STELLA_JOINT_PROFILE")
        cfg_profile = str(cfg.get("model_profile") or cfg.get("default_profile") or "universal")
        default_profile = cfg_profile if self._joint_enabled else "cadenza_v2"
        self.model_profile = str(env_profile) if env_profile else default_profile
        validated_budget = ModifierBudget(
            pot_budget=cfg.get("pot_budget", 5),
            note_budget=cfg.get("note_budget", 15),
        )
        self.pot_budget = validated_budget.pot_budget
        self.note_budget = validated_budget.note_budget
        self.enable_shop_note_buying = bool(cfg.get("enable_shop_note_buying", True))
        er = cfg.get("early_reset") or {}
        self.early_reset_enabled = bool(er.get("enabled", False))
        self.early_reset_floor = int(er.get("floor", 11))
        self.early_reset_threshold = float(er.get("threshold", 0.25))
        self.print_postrun_plan = bool(cfg.get("print_postrun_plan", True))
        self._init_online_search_config(cfg)
        self._sync_active_profile()

    def _init_online_search_config(self, cfg: Mapping) -> None:
        os_cfg = cfg.get("online_search") if isinstance(cfg, Mapping) else None
        os_cfg = os_cfg if isinstance(os_cfg, Mapping) else {}
        enabled = bool(os_cfg.get("enabled", False))
        env_flag = os.environ.get("STELLA_ONLINE_SEARCH")
        if env_flag is not None and env_flag.strip() != "":
            enabled = env_flag.strip().lower() not in ("0", "false", "off", "no")
        self._online_search_enabled = enabled
        self._online_search_preset = str(os_cfg.get("preset", "v4_tiny_500ms"))
        self._online_search_config = None

    @property
    def joint_active(self) -> bool:
        return (
            self._joint_enabled
            and self.model_profile != "cadenza_v2"
            and self._active_joint_policy is not None
        )

    @property
    def search_configured(self) -> bool:
        return bool(self.joint_active and self._online_search_enabled)

    @property
    def search_ready(self) -> bool:
        return bool(
            self.search_configured
            and self._active_searcher is not None
            and getattr(self._active_searcher, "is_ready", True)
            and is_native_sim_available()
        )

    @property
    def online_search_active(self) -> bool:
        return self.search_ready

    def _get_joint_rules(self):
        if self._joint_rules is None:
            self._joint_rules = get_default_note_rules(str(self.root / "data" / "note_rules.json"))
        return self._joint_rules

    def _has_complete_main_discs(self, note_ctx) -> bool:
        if not isinstance(note_ctx, Mapping):
            return False
        if note_ctx.get("concerto_status") == "unknown":
            return False
        raw_discs = note_ctx.get("main_discs") or ()
        try:
            rules = self._get_joint_rules()
            known_discs = getattr(rules, "discs", None)
        except Exception:
            rules = None
            known_discs = None
        valid: list[int] = []
        for d in raw_discs:
            if isinstance(d, bool):
                continue
            did = d.get("id", d.get("disc_id")) if isinstance(d, Mapping) else d
            if isinstance(did, bool):
                continue
            try:
                did_i = int(did)
            except (TypeError, ValueError):
                continue
            if known_discs is None or did_i in known_discs:
                valid.append(did_i)
        top3 = valid[:3]
        if len(top3) != 3:
            return False
        if rules is not None:
            return len(extract_concerto_tables(rules, top3)) == 6
        return True

    def _get_searcher(
        self, profile: str, policy: NumpyConditionedJointPolicy
    ) -> tuple[MaaNativeSearcher | None, str, object]:
        if not self._online_search_enabled:
            return None, "off", None
        if profile in self._searcher_cache:
            return self._searcher_cache[profile]
        try:
            preset_name, search_cfg = resolve_online_search_config(profile, self._joint_config, self.root)
            searcher = MaaNativeSearcher(policy, search_cfg)
            self._search_init_error = ""
            entry = (searcher, preset_name, search_cfg)
        except Exception as exc:
            self._search_init_error = f"searcher_init_failed:{type(exc).__name__}:{exc}"
            entry = (None, "off", None)
        self._searcher_cache[profile] = entry
        return entry

    @property
    def note_buying_enabled(self) -> bool:
        return self.joint_active and bool(self.enable_shop_note_buying)

    def _get_joint_policy(self, profile: str) -> tuple[NumpyConditionedJointPolicy, Path, str] | None:
        if profile in self._joint_cache:
            return self._joint_cache[profile]
        ckpt = resolve_checkpoint_path(profile, self._joint_config, self.root)
        if ckpt is None or not ckpt.is_file():
            return None
        policy = NumpyConditionedJointPolicy.load(ckpt)
        sha256 = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        entry = (policy, ckpt, sha256)
        self._joint_cache[profile] = entry
        return entry

    def _sync_active_profile(self):
        if self._joint_enabled and self.model_profile != "cadenza_v2":
            loaded = self._get_joint_policy(self.model_profile)
            if loaded is not None:
                policy, ckpt, sha256 = loaded
                self._active_joint_policy = policy
                searcher, preset_name, search_cfg = self._get_searcher(self.model_profile, policy)
                self._active_searcher = searcher
                self._online_search_preset = preset_name
                self._online_search_config = search_cfg
                self.actor = self.base_actor
                self.checkpoint = ckpt
                self.model_id = str(policy.metadata.get("model_id") or ckpt.stem)
                search_ready = bool(
                    self._online_search_enabled
                    and self._active_searcher is not None
                    and getattr(self._active_searcher, "is_ready", True)
                )
                self.versions = dict(
                    self.base_versions,
                    policy_mode="joint_conditioned",
                    model_id=self.model_id,
                    model_profile=self.model_profile,
                    policy_dims=[int(policy.cond_state_dim), int(policy.cond_action_dim)],
                    dual_stage_head=bool(getattr(policy, "dual_stage_head", False)),
                    pot_budget=self.pot_budget,
                    note_budget=self.note_budget,
                    enable_shop_note_buying=self.enable_shop_note_buying,
                    online_search_enabled=search_ready,
                    online_search_preset=preset_name if search_ready else "off",
                    online_search_use_f20_exact=bool(getattr(search_cfg, "use_f20_exact", False)) if search_ready else False,
                    online_search_tiny_rollout=bool(getattr(searcher, "has_tiny_rollout", False)) if search_ready else False,
                    checkpoint_sha256=sha256,
                )
                return
        self._active_joint_policy = None
        self._active_searcher = None
        self._online_search_preset = "off"
        self._online_search_config = None
        self.actor = self.base_actor
        self.model_id = self.base_model_id
        self.checkpoint = self.base_checkpoint
        self.versions = dict(self.base_versions)

    def apply_runtime_options(self, options: dict | None = None):
        """按 UI / 运行环境 attach 选项动态切换模型档位与修改道具预算。"""
        opts = options if isinstance(options, Mapping) else {}
        cfg = self._joint_config
        if "joint_model_profile" in opts and opts["joint_model_profile"]:
            self.model_profile = str(opts["joint_model_profile"])
        else:
            env_profile = os.environ.get("STELLA_JOINT_PROFILE")
            cfg_profile = str(cfg.get("model_profile") or cfg.get("default_profile") or "universal")
            default_profile = cfg_profile if self._joint_enabled else "cadenza_v2"
            self.model_profile = str(env_profile) if env_profile else default_profile
        raw_pb = (
            opts["joint_pot_budget"]
            if ("joint_pot_budget" in opts and opts["joint_pot_budget"] is not None)
            else cfg.get("pot_budget", 5)
        )
        raw_nb = (
            opts["joint_note_budget"]
            if ("joint_note_budget" in opts and opts["joint_note_budget"] is not None)
            else cfg.get("note_budget", 15)
        )
        validated_budget = ModifierBudget(pot_budget=raw_pb, note_budget=raw_nb)
        self.pot_budget = validated_budget.pot_budget
        self.note_budget = validated_budget.note_budget
        if "joint_buy_notes" in opts and opts["joint_buy_notes"] is not None:
            self.enable_shop_note_buying = bool(opts["joint_buy_notes"])
        else:
            self.enable_shop_note_buying = bool(cfg.get("enable_shop_note_buying", True))
        if "joint_online_search" in opts and opts["joint_online_search"] is not None:
            self._online_search_enabled = bool(opts["joint_online_search"])
        else:
            self._init_online_search_config(cfg)
        self._sync_active_profile()

    def _score_joint(self, state, actions, preset, *, note_context=None, visible_items=None):
        if self._joint_rules is None:
            self._joint_rules = get_default_note_rules(str(self.root / "data" / "note_rules.json"))
        return self._active_joint_policy.score_maa(
            state,
            actions,
            preset=preset,
            note_context=note_context,
            visible_items=visible_items,
            pot_budget=self.pot_budget,
            note_budget=self.note_budget,
            rules=self._joint_rules,
        )

    @staticmethod
    def preset(value):
        if value is None or isinstance(value, Preset):
            return value
        if not isinstance(value, dict):
            value = {"name": "Maa preset", "pools": value}
        preset_type = DeploymentPreset if value.get("deployment_only", False) else Preset
        return preset_type.from_dict(value)

    @classmethod
    def initial(cls, preset):
        return sim.initial_from_pools(cls.preset(preset).pools)

    @staticmethod
    def state(value):
        return value if isinstance(value, PublicState) else sim.state_from_dict(value)

    @staticmethod
    def actions(state):
        return legal_actions(ValueModel.state(state))

    @staticmethod
    def prepare_actions(state, candidates, decision_context):
        """Return the prepared state, legal candidates, and visible shop slots."""
        from .potential_adapter import prepare_actions
        return prepare_actions(state, candidates, decision_context)

    @staticmethod
    def prepare_core(candidates, decision_context):
        from .potential_adapter import prepare_core
        return prepare_core(candidates, decision_context)

    def values(self, state, actions=None, preset=None, *, decision_context=None):
        state = self.state(state)
        actions = legal_actions(state) if actions is None else tuple(actions)
        if not actions:
            return np.empty(0, dtype=np.float32)
        preset = self.preset(preset)
        if self.joint_active:
            ctx = decision_context if isinstance(decision_context, Mapping) else {}
            if self._has_complete_main_discs(ctx.get("note_context")):
                eff_vis = self._resolve_effective_visible_items(state, ctx.get("visible_items"))
                pred = self._score_joint(
                    state,
                    actions,
                    preset,
                    note_context=ctx.get("note_context"),
                    visible_items=eff_vis,
                )
                return np.asarray(pred["q"], dtype=np.float64)
        pure_acts = tuple(a for a in actions if getattr(a, "kind", None) != "BUY_NOTE") or tuple(actions)
        return self.actor.values(state, pure_acts, preset)

    @staticmethod
    def objective_current_value(state):
        return 6 + sim.score(state)

    def event_values(self, state, actions, preset=None, *, decision_context=None, routes=None):
        """Enumerate event effects, then value the next trained decision roots.

        Event candidate IDs never enter the frozen direct-Q network. Identical
        projected afterstates share one estimate. Outcome probabilities and the
        two possible bound support roles are exact; only forced future draws
        use the recorded common random samples.
        """
        started = perf_counter()
        context = decision_context or {}
        samples = int(context.get("samples", EVENT_VALUE_SAMPLES))
        routes = routes or ((state, Fraction(1)),)
        # A hidden floor is a distribution, not the representative route used by the tracker.
        if len(routes) == 1:
            seed_state = sim.to_jsonable(replace(routes[0][0], eventOptions=()))
        else:
            seed_state = sorted((canonical_seed(sim.to_jsonable(replace(route, eventOptions=()))),
                                 str(probability)) for route, probability in routes)
        seed = canonical_seed(EVENT_SEED_DOMAIN, seed_state)
        seeds = [canonical_seed(EVENT_SEED_DOMAIN, seed, index) for index in range(samples)]
        distributions = []
        afterstates = {}
        for action in actions:
            distribution = {}
            if action.kind == "SKIP_EVENT":
                outcomes = ((1, 1, 0, "none", "none"),)
            else:
                outcomes = sim.EVENT_DATA[state.eventId][2][action.index][1]
            for n, d, delta, rarity, scope in outcomes:
                if not n:
                    continue
                for route, route_probability in routes:
                    base = replace(route, phase="ADVANCE", eventId=0, eventOptions=(), coins=route.coins + delta)
                    probability = Fraction(n, d) * route_probability
                    if rarity == "none":
                        branches = ((base, probability),)
                    else:
                        roles = (2, 3) if scope == "support_random" else (0,)
                        branches = tuple((replace(base, phase="DRAW",
                            source=sim.Source(rarity, "bound" if role else "main" if scope == "main" else "any", role)),
                            probability / len(roles)) for role in roles)
                    for after, mass in branches:
                        distribution[after] = distribution.get(after, Fraction()) + mass
                        afterstates.setdefault(after, [])
            distributions.append(distribution)

        roots = {}
        for after, observations in afterstates.items():
            for sample_seed in seeds:
                next_state = sim.advance_to_decision(after, Random(sample_seed)).state
                if next_state.phase == "END":
                    observations.append((None, sim.score(next_state) - sim.score(state)))
                else:
                    roots.setdefault(next_state, legal_actions(next_state))
                    observations.append((next_state, sim.score(next_state) - sim.score(state)))

        root_values = {}
        preset = self.preset(preset)
        for root, root_actions in roots.items():
            # Forecast the action the actor would take at this root. The
            # final-shop preference adjustment is not an extra level of reward.
            forecasts, preferences = self.actor.scores(root, root_actions, preset)
            root_values[root] = float(forecasts[np.argmax(preferences)])
        continuation = {after: sum(reward + (root_values[root] if root is not None else 0.0)
                                    for root, reward in observations) / samples
                        for after, observations in afterstates.items()}
        values = np.asarray([sum(float(mass) * continuation[after] for after, mass in distribution.items())
                             for distribution in distributions], dtype=np.float64)
        return values, dict(evaluation_method=EVENT_VALUE_METHOD, evaluation_samples=samples,
                            evaluation_seed=f"{seed:016x}",
                            evaluation_sample_seeds=[f"{value:016x}" for value in seeds],
                            evaluation_outcomes="exact_probability_enumeration", evaluation_route_count=len(routes),
                            evaluation_afterstates=len(afterstates), evaluation_next_roots=len(roots),
                            evaluation_elapsed_ms=round((perf_counter() - started) * 1000, 3))

    def decide(self, state, actions=None, preset=None, *, decision_context=None, routes=None):
        state = self.state(state)
        actions = legal_actions(state) if actions is None else tuple(actions)
        if not actions:
            return {"action": None, "action_record": None, "terminal": True,
                    "ordinary_score": sim.score(state), "model_id": self.model_id,
                    "objective_current_value": self.objective_current_value(state),
                    "expected_total": self.objective_current_value(state), "values": []}
        event = decision_context is not None and decision_context.get("kind") == "event"
        preset = self.preset(preset)
        ctx = decision_context if isinstance(decision_context, Mapping) else {}
        note_ctx = ctx.get("note_context")
        visible_items = self._resolve_effective_visible_items(state, ctx.get("visible_items"))
        phase_str = str(getattr(state, "phase", ""))
        discs_complete = self._has_complete_main_discs(note_ctx)
        if self.joint_active and discs_complete:
            if routes and len(routes) > 1:
                weights = [float(p) for _, p in routes]
                preds = [
                    self._score_joint(
                        route,
                        actions,
                        preset,
                        note_context=note_ctx,
                        visible_items=visible_items,
                    )
                    for route, _ in routes
                ]
                forecasts = np.average([p["q"] for p in preds], axis=0, weights=weights)
                state_probs = np.average([p["state_probs"] for p in preds], axis=0, weights=weights)
                actual_backend = "direct_joint_multi_route"
                fallback_reason = ""
                obs = self._record_episode_obs(actual_backend, fallback_reason)
                evaluation = {
                    "evaluation_method": "joint_conditioned_direct_v1",
                    "evaluation_route_count": len(routes),
                    "actual_backend": actual_backend,
                    "fallback_reason": fallback_reason,
                    "dll_loaded": obs["dll_loaded"],
                    "tiny_loaded": obs["tiny_loaded"],
                    "search_configured": obs["search_configured"],
                    "search_ready": obs["search_ready"],
                    "concerto_status": "known",
                    "episode_stats": obs,
                }
            else:
                route_state = routes[0][0] if routes else state
                search_dec = None
                search_err = ""
                if self.search_ready:
                    try:
                        use_rules = self._get_joint_rules()
                        search_dec = self._active_searcher.decide_maa(
                            route_state,
                            actions,
                            preset=preset,
                            note_context=note_ctx,
                            visible_items=visible_items,
                            pot_budget=self.pot_budget,
                            note_budget=self.note_budget,
                            rules=use_rules,
                            event_tie_break_last=event,
                            allow_buy_note=self.enable_shop_note_buying,
                        )
                    except Exception as exc:
                        search_dec = None
                        search_err = f"search_error:{type(exc).__name__}:{exc}"
                elif self.search_configured:
                    search_err = self._search_init_error or ("native_dll_unavailable" if not is_native_sim_available() else "search_not_ready")

                if search_dec is not None:
                    forecasts = np.asarray(search_dec.q_values, dtype=np.float64)
                    state_probs = np.asarray(search_dec.state_probs, dtype=np.float64)
                    raw_z = float(search_dec.chosen_z)
                    safe_z = round(raw_z, 3) if math.isfinite(raw_z) else None
                    actual_backend = getattr(search_dec, "actual_backend", "") or (
                        "native_tiny" if getattr(self._active_searcher, "tiny_rollout_active", False) else "native_fused"
                    )
                    fallback_reason = getattr(search_dec, "fallback_reason", "")
                    tiny_err = getattr(self._active_searcher, "tiny_load_error", "")
                    if (
                        not fallback_reason
                        and tiny_err
                        and actual_backend in ("native_fused", "native_2ply")
                    ):
                        fallback_reason = str(tiny_err)
                    obs = self._record_episode_obs(actual_backend, fallback_reason)
                    evaluation = {
                        "evaluation_method": (
                            "joint_conditioned_online_search_v4"
                            if search_dec.search_triggered
                            else "joint_conditioned_direct_v1"
                        ),
                        "actual_backend": actual_backend,
                        "fallback_reason": fallback_reason,
                        "dll_loaded": obs["dll_loaded"],
                        "tiny_loaded": obs["tiny_loaded"],
                        "search_configured": obs["search_configured"],
                        "search_ready": obs["search_ready"],
                        "concerto_status": "known",
                        "episode_stats": obs,
                        "online_search": {
                            "triggered": bool(search_dec.search_triggered),
                            "override_applied": bool(search_dec.override_applied),
                            "trigger_reason": str(search_dec.trigger_reason),
                            "base_action_index": int(search_dec.base_action_index),
                            "chosen_action_index": int(search_dec.action_index),
                            "chosen_z": safe_z,
                            "exact_solver": bool(str(search_dec.trigger_reason).startswith("f20_exact:")),
                            "use_f20_exact": bool(getattr(self._online_search_config, "use_f20_exact", False)),
                            "tiny_rollout": bool(
                                self._active_searcher is not None and self._active_searcher.tiny_rollout_active
                            ),
                            "actual_backend": actual_backend,
                            "fallback_reason": fallback_reason,
                            "dll_loaded": obs["dll_loaded"],
                            "tiny_loaded": obs["tiny_loaded"],
                            "search_configured": obs["search_configured"],
                            "search_ready": obs["search_ready"],
                            "deadline_hit": bool(search_dec.deadline_hit),
                            "elapsed_ms": round(float(search_dec.elapsed_ms), 2),
                            "stage1_particles": int(search_dec.stage1_particles),
                            "stage2_particles": int(search_dec.stage2_particles),
                            "rollout_steps": int(search_dec.rollout_steps),
                            "preset": self._online_search_preset,
                        },
                    }
                    if routes:
                        evaluation["evaluation_route_count"] = len(routes)
                    preferences = forecasts
                    if search_dec.override_applied:
                        index = int(search_dec.action_index)
                    else:
                        index = select_last_best(preferences) if event else int(np.argmax(preferences))
                else:
                    pred = self._score_joint(
                        route_state,
                        actions,
                        preset,
                        note_context=note_ctx,
                        visible_items=visible_items,
                    )
                    forecasts = np.asarray(pred["q"], dtype=np.float64)
                    state_probs = np.asarray(pred["state_probs"], dtype=np.float64)
                    actual_backend = "direct_joint_fallback" if search_err else "direct_joint"
                    fallback_reason = search_err
                    obs = self._record_episode_obs(actual_backend, fallback_reason)
                    evaluation = {
                        "evaluation_method": "joint_conditioned_direct_v1",
                        "actual_backend": actual_backend,
                        "fallback_reason": fallback_reason,
                        "dll_loaded": obs["dll_loaded"],
                        "tiny_loaded": obs["tiny_loaded"],
                        "search_configured": obs["search_configured"],
                        "search_ready": obs["search_ready"],
                        "concerto_status": "known",
                        "episode_stats": obs,
                    }
                    if routes:
                        evaluation["evaluation_route_count"] = len(routes)
                    preferences = forecasts
                    index = select_last_best(preferences) if event else int(np.argmax(preferences))
            if routes and len(routes) > 1:
                preferences = forecasts
                index = select_last_best(preferences) if event else int(np.argmax(preferences))
            selected = actions[index]
            self._update_shop_shelf_after_decision(phase_str, selected)
            current_value = self.objective_current_value(state)
            p_grad = float(state_probs[0])
            p_must6 = float(state_probs[1])
            p_conc1 = float(state_probs[2])
            early_reset = bool(
                self.early_reset_enabled
                and int(state.floor) >= self.early_reset_floor
                and p_grad < self.early_reset_threshold
            )
            selected_note_slot = None
            if selected.kind == "BUY_NOTE":
                key = getattr(selected, "key", "") or ""
                if key.startswith("shop_note_slot_"):
                    try:
                        selected_note_slot = int(key.split("_")[-1])
                    except ValueError:
                        selected_note_slot = int(selected.index)
                else:
                    selected_note_slot = int(selected.index)
            return {
                "action": _action_key(selected),
                "action_record": sim.to_jsonable(selected),
                "q": float(forecasts[index]),
                "policy_score": float(preferences[index]),
                "model_id": self.model_id,
                "model_profile": self.model_profile,
                "checkpoint": self.checkpoint.name,
                "ordinary_score": sim.score(state),
                "objective_current_value": current_value,
                "expected_total": current_value + float(forecasts[index]),
                "terminal": False,
                "decision_context": decision_context,
                "tie_break": "last_ui_index" if event else "first_action_index",
                "p_grad": p_grad,
                "p_must6": p_must6,
                "p_conc1": p_conc1,
                "early_reset_recommend": early_reset,
                "selected_note_slot": selected_note_slot,
                "budget": {"pot_budget": self.pot_budget, "note_budget": self.note_budget},
                **evaluation,
                "values": [
                    {
                        "action": _action_key(action),
                        "action_record": sim.to_jsonable(action),
                        "predicted_value": float(value),
                        "policy_score": float(preference),
                        "expected_total": current_value + float(value),
                        "expected_remaining_ordinary_return": float(value),
                    }
                    for action, value, preference in zip(actions, forecasts, preferences)
                ],
            }
        incomplete_fallback = self.joint_active and not discs_complete
        pure_actions = tuple(a for a in actions if getattr(a, "kind", None) != "BUY_NOTE") or actions
        if event:
            forecasts, evaluation = self.event_values(state, pure_actions, preset, decision_context=decision_context, routes=routes)
            preferences = forecasts
        elif routes:
            forecasts, preferences = np.average([self.actor.scores(route, pure_actions, preset) for route, _ in routes],
                                                axis=0, weights=[float(p) for _, p in routes])
            evaluation = dict(evaluation_route_count=len(routes))
        else:
            forecasts, preferences = self.actor.scores(state, pure_actions, preset)
            evaluation = {}
        index = select_last_best(preferences) if event else int(np.argmax(preferences))
        selected = pure_actions[index]
        self._update_shop_shelf_after_decision(phase_str, selected)
        current_value = self.objective_current_value(state)
        pure_backend = "pure_potential_fallback" if incomplete_fallback else "pure_potential"
        pure_reason = "incomplete_main_discs" if incomplete_fallback else ""
        obs = self._record_episode_obs(pure_backend, pure_reason, incomplete_discs=incomplete_fallback)
        extra_incomplete = (
            {
                "concerto_status": "unknown",
                "p_grad": None,
                "p_must6": None,
                "p_conc1": None,
                "early_reset_recommend": False,
            }
            if incomplete_fallback
            else {}
        )
        return {
            "action": sim.action_key(selected),
            "action_record": sim.to_jsonable(selected),
            "q": float(forecasts[index]),
            "policy_score": float(preferences[index]),
            "model_id": self.base_model_id if incomplete_fallback else self.model_id,
            "checkpoint": self.base_checkpoint.name if incomplete_fallback else self.checkpoint.name,
            "ordinary_score": sim.score(state),
            "objective_current_value": current_value,
            "expected_total": current_value + float(forecasts[index]),
            "terminal": False,
            "decision_context": decision_context,
            "tie_break": "last_ui_index" if event else "first_action_index",
            "actual_backend": pure_backend,
            "fallback_reason": pure_reason,
            "dll_loaded": obs["dll_loaded"],
            "tiny_loaded": obs["tiny_loaded"],
            "search_configured": obs["search_configured"],
            "search_ready": obs["search_ready"],
            "episode_stats": obs,
            **extra_incomplete,
            **evaluation,
            "values": [
                {"action": sim.action_key(action), "action_record": sim.to_jsonable(action),
                 "predicted_value": float(value), "policy_score": float(preference), "expected_total": current_value + float(value),
                 "expected_remaining_ordinary_return": float(value)}
                for action, value, preference in zip(pure_actions, forecasts, preferences)
            ],
        }


__all__ = ["ValueModel", "PublicState", "Action", "Preset", "sim", "replace", "legal_actions"]
