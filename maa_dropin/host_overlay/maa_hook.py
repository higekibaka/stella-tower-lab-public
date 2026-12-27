"""Agent runtime. Register callbacks without modifying official classes."""
from copy import deepcopy
from pathlib import Path
import json

from maa.agent.agent_server import AgentServer
from utils.logger import get_logger

from .log_filter import ModelLogFilter
from .language import catalog_name_field, normalize_language
from .observation import ObservationTracker
from .sampling_data import SamplingCollector
from .session import RunSession
from .paths import data_path
from .value_model import ValueModel
from .note_runtime import NoteRuntime
from .pages import classify
from .ui_flow import wait_for
from .event_policy import EventPolicy
from .sample_upload import SampleUpload


_STOP_MESSAGES = {
    "model_disabled": "$agent.custom.action.climb_tower_neural.model_disabled",
    "bag_not_opened": "$agent.custom.action.climb_tower_neural.bag_open_failed",
    "bag_preset_unconfirmed": "$agent.custom.action.climb_tower_neural.preset_read_failed",
    "bag_preset_empty": "$agent.custom.action.climb_tower_neural.preset_empty",
    "bag_return_unconfirmed": "$agent.custom.action.climb_tower_neural.potential_return_failed",
    "model_start_unavailable": "$agent.custom.action.climb_tower_neural.run_start_unconfirmed",
    "potential_return_unconfirmed": "$agent.custom.action.climb_tower_neural.potential_return_failed",
    "potential_observation_incomplete": "$agent.custom.action.climb_tower_neural.potential_observation_incomplete",
    "route_position_unconfirmed": "$agent.custom.action.climb_tower_neural.route_position_unconfirmed",
    "pool_catalogue_incomplete": "$agent.custom.action.climb_tower_neural.pool_catalogue_incomplete",
    "potential_refresh_unconfirmed": "$agent.custom.action.climb_tower_neural.potential_refresh_failed",
    "potential_take_unconfirmed": "$agent.custom.action.climb_tower_neural.potential_take_failed",
    "shop_navigation_unconfirmed": "$agent.custom.action.climb_tower_neural.shop_navigation_failed",
    "shop_observation_incomplete": "$agent.custom.action.climb_tower_neural.shop_observation_incomplete",
    "shop_route_unresolved": "$agent.custom.action.climb_tower_neural.route_position_unconfirmed",
    "shop_model_inputs_unconfirmed": "$agent.custom.action.climb_tower_neural.route_position_unconfirmed",
    "shop_action_unconfirmed": "$agent.custom.action.climb_tower_neural.shop_action_failed",
    "event_transition_unconfirmed": "$agent.custom.action.climb_tower_neural.event_transition_failed",
    "event_observation_incomplete": "$agent.custom.action.climb_tower_neural.event_observation_incomplete",
    "quiz_answer_unmatched": "$agent.custom.action.climb_tower_neural.quiz_answer_unmatched",
    "event_mapping_unavailable": "$agent.custom.action.climb_tower_neural.event_mapping_unavailable",
    "event_model_inputs_unconfirmed": "$agent.custom.action.climb_tower_neural.event_state_unconfirmed",
}
_SHOP_ACTION_MESSAGES = {
    "open_shop_confirmation": "$agent.custom.action.climb_tower_neural.shop_navigation_failed",
    "restock_confirmation": "$agent.custom.action.climb_tower_neural.shop_refresh_failed",
    "enhance_navigation_confirmation": "$agent.custom.action.climb_tower_neural.shop_navigation_failed",
    "enhance_confirmation": "$agent.custom.action.climb_tower_neural.shop_enhance_failed",
    "purchase_confirmation": "$agent.custom.action.climb_tower_neural.shop_purchase_failed",
}


class ValueModelRuntime:
    def __init__(self, root, app_dir):
        self.root = Path(root)
        self.app_dir = Path(app_dir).resolve()
        self.settings = json.loads(data_path("config.json", module_root=self.root).read_text(encoding="utf-8-sig"))
        self.logger = get_logger(__name__)
        self.ui_logs = ModelLogFilter()
        self.session = RunSession()
        self.collector = SamplingCollector(
            self.app_dir, get_logger(f"{__package__}.sampling"),
            session=self.session,
        )
        self.task_open = False
        self.collection_enabled = self.collector.enabled
        self.collector.enabled = False
        self._collector_loaded = False
        self.model = None
        self.event_policy = EventPolicy()
        self.tracker = None
        self.confirmed_preset = None
        self.pending_take = None
        self.pending_potential_refresh = None
        self.pending_start = None
        self.fresh_entry = False
        self.bag_returned = True
        self.notes = NoteRuntime(self)
        self.runtime_options = {}
        self._shop_bought_notes = {}
        self._shop_bought_notes_revision = None
        self._current_tower = None

    def observe_wallet(self, reading):
        """Publish the UI's final wallet result before optional research storage."""
        values = dict(reading)
        native_reco_id = values.pop("native_reco_id", None)
        observation = self.session.observe_wallet(values)
        self.collector.record_wallet(observation, native_reco_id=native_reco_id)
        return observation

    def requested(self, context):
        node = context.get_node_data("星塔_节点_选择潜能_agent") or {}
        return node.get("attach", {}).get("handler") == "value_model"

    def model_ready(self, context):
        return self.requested(context) and self.tracker is not None and self.confirmed_preset is not None

    @property
    def policy_mode(self):
        return "model" if self.tracker is not None and self.confirmed_preset is not None else "awaiting_preset"

    def stop_model(self, context, reason, *, phase, missing=(), **observed):
        """Leave the current page in place when its model input cannot be confirmed."""
        message = _STOP_MESSAGES.get(reason, "$agent.custom.action.climb_tower_neural.model_observation_failed")
        variables = {}
        if reason == "potential_take_unconfirmed":
            variables["name"] = self.pending_take.potential.name
        elif reason == "model_start_unavailable" and "first_potential" in missing:
            message = "$agent.custom.action.climb_tower_neural.preset_not_read"
        elif reason in ("shop_model_inputs_unconfirmed", "event_model_inputs_unconfirmed"):
            if "complete_pool_catalogue" in missing:
                message = "$agent.custom.action.climb_tower_neural.pool_catalogue_incomplete"
        elif reason == "shop_observation_incomplete" and "model_state" in missing:
            message = "$agent.custom.action.climb_tower_neural.model_observation_failed"
        elif reason == "shop_action_unconfirmed":
            message = _SHOP_ACTION_MESSAGES.get(missing[0], "$agent.custom.action.climb_tower_neural.shop_action_failed")
        self.pending_take = None
        self.pending_potential_refresh = None
        self.logger.debug("Model stopped: phase=%s reason=%s missing=%s observed=%r",
            phase, reason, list(missing), observed)
        self.collector.emit("runtime_recovery", reason=reason, missing=list(missing),
            recovery_action="stop_task", continuation_basis=phase, policy_mode=self.policy_mode,
            model_decision_recorded=False, continued=False, **observed)
        self.logger.error(message, variables)
        self.notes.finish(reason)
        self.collector.finish_run(reason, completion_observed=False)
        context.tasker.post_stop()

    def begin_task(self, context):
        self.task_open = self.requested(context)
        self.confirmed_preset = None
        if self.collector.upload is not None:
            self.collector.upload.set_consent(False)
        self.notes.reset()
        self.session.reset()
        node = context.get_node_data("星塔_节点_选择潜能_agent") or {}
        options = (context.get_node_data("星塔_神经网络_运行环境") or {}).get("attach", {})
        self.runtime_options = {
            k: options[k]
            for k in ("joint_model_profile", "joint_pot_budget", "joint_note_budget", "joint_buy_notes")
            if k in options
        }
        self._current_tower = self._resolve_tower(context)
        self._shop_bought_notes = {}
        self._shop_bought_notes_revision = None
        if self.model is not None and hasattr(self.model, "apply_runtime_options"):
            self.model.apply_runtime_options(self.runtime_options)
        upload_requested = options.get("research_upload") is True
        self.collector.finish_at_boundary("task_restarted")
        self.collector.enabled = (self.collection_enabled and self.requested(context)
                                  and (upload_requested or options.get("research_recording", True)))
        if self.collector.enabled and not self._collector_loaded:
            self.collector.loaded()
            self._collector_loaded = self.collector.enabled
        self.collector.begin_task(self.language(context), node.get("attach", {}).get("handler"))
        if self.collector.enabled and upload_requested:
            try:
                if self.collector.upload is None:
                    self.collector.upload = SampleUpload(self.app_dir, self.root, self.collector.directory,
                                                         self.collector.logger)
                self.collector.upload.set_consent(True)
                self.collector.upload.start()
            except (OSError, ValueError, TypeError, KeyError) as error:
                self.collector.upload = None
                # Private settings may contain credentials; the reason is enough for diagnostics.
                self.logger.debug("Research uploader configuration unavailable (%s)", type(error).__name__)
        self.tracker = None
        self.pending_take = None
        self.pending_potential_refresh = None
        self.pending_start = None
        self.fresh_entry = False
        self.bag_returned = True

    @staticmethod
    def language(context):
        node = context.get_node_data("星塔_节点_进行对话选择_agent") or {}
        language = node.get("attach", {}).get("lang_type", "cn")
        return normalize_language(language)

    @staticmethod
    def _bag_task(context, node):
        result = context.run_task(node, {node: {"timeout": 3500}})
        return bool(result and result.status.succeeded)

    def _returned_from_bag(self, context, page, *, returned_frame=None):
        """A closing animation or a generic back button is not the original offer."""
        result = wait_for(context,
            lambda image: (image,) if classify(context, image, candidates={page}) == page else None,
            timeout=3.0)
        if result is not None and returned_frame is not None:
            returned_frame[:] = result
        return bool(result)

    def initialize_from_bag(self, context, *, returned_frame=None):
        """Initialize this fresh sweep at its blocking offer; only targets last across loops."""
        from .bag_preset_reader import read_bag_party
        from .preset_tool import compile_bag_preset, read

        page = "potential"
        language = self.language(context)
        preset = self.confirmed_preset
        self.bag_returned = True
        if preset is None or self.notes.observing:
            self.bag_returned = False
            if returned_frame is not None:
                returned_frame[:] = [None]
            if not self._bag_task(context, "星塔_打开背包界面_agent"):
                self.bag_returned = self._returned_from_bag(context, page, returned_frame=returned_frame)
                if context.tasker.stopping:
                    return False
                if preset is None:
                    self.stop_model(context, "bag_not_opened", phase=page, missing=("confirmed_bag_preset",))
                    return False
                self.collector.emit("note_bag_setup_observed", complete=False, reason="bag_not_opened")
            else:
                if preset is None:
                    try:
                        party = read_bag_party(context, language)
                        if context.tasker.stopping:
                            return False
                        preset = compile_bag_preset(party, language,
                            read(data_path("potential_name_catalog.json", module_root=self.root)))
                        if not any(card["target_level"] for member in preset["party"] for card in member["targets"]):
                            self.stop_model(context, "bag_preset_empty", phase="bag", missing=("recommended_targets",))
                            return False
                    except (ValueError, RuntimeError, OSError) as exc:
                        if not context.tasker.stopping:
                            self.stop_model(context, "bag_preset_unconfirmed", phase="bag",
                                missing=("confirmed_bag_preset",), observation_error=str(exc))
                        return False
                try:
                    if not context.tasker.stopping and self.notes.observing:
                        self.notes.read_bag_setup(context)
                except (ValueError, RuntimeError, OSError) as exc:
                    self.collector.emit("note_bag_setup_observed", complete=False, reason=str(exc))
                finally:
                    if not context.tasker.stopping and self._bag_task(context, "星塔_关闭背包界面_agent"):
                        self.bag_returned = self._returned_from_bag(context, page, returned_frame=returned_frame)
            if not self.bag_returned:
                if not context.tasker.stopping:
                    self.stop_model(context, "bag_return_unconfirmed", phase=page,
                        missing=("original_potential_page",))
                return False
        try:
            if self.model is None:
                self.model = ValueModel(self.root)
            if hasattr(self.model, "apply_runtime_options"):
                self.model.apply_runtime_options(getattr(self, "runtime_options", {}))
            tower = self._resolve_tower(context)
            if tower:
                self._current_tower = tower
            tracker = ObservationTracker(preset, self.logger, self.model, self.collector,
                                         session=self.session)
            tracker.initialize_bag_inventory()
            self.tracker, self.confirmed_preset = tracker, preset
            self.collector.bind_preset(preset, tracker)
            self.collector.initialize_bag_inventory(preset)
            field = catalog_name_field(language)
            targets = [sum(card["target_level"] for card in member["targets"]) for member in preset["party"]]
            self.logger.info("$agent.custom.action.climb_tower_neural.preset_loaded", {
                "party": " / ".join(member[field] for member in preset["party"]),
                "total": sum(targets), "potential_targets": " + ".join(map(str, targets)),
            })
        except (ValueError, RuntimeError, OSError) as exc:
            self.stop_model(context, "bag_preset_unconfirmed", phase=page,
                missing=("confirmed_bag_preset",), observation_error=str(exc))
            return False
        self.fresh_entry = False
        return True

    def start_clicked(self, node, setup_image, *, setup):
        self.collector.start_intent(node)
        self.pending_start = (setup_image, setup)

    def confirm_start(self, context, evidence):
        """Commit the saved setup only once a real tower screen confirms entry."""
        if self.pending_start is None:
            return
        image, setup = self.pending_start
        self.pending_start = None
        self.fresh_entry = True
        self.session.begin_run()
        self.collector.confirm_start(evidence)
        self.notes.start(context, image, setup=setup)

    def ensure_tracker(self, context, page="tower", *, returned_frame=None):
        """Keep the callback frame, replacing it only after first-offer bag navigation."""
        if not self.requested(context):
            return False
        if self.fresh_entry and page == "potential":
            return self.initialize_from_bag(context, returned_frame=returned_frame)
        if self.model_ready(context):
            return True
        if not context.tasker.stopping:
            missing = "first_potential" if self.fresh_entry else "confirmed_run_start"
            self.stop_model(context, "model_start_unavailable", phase=page, missing=(missing,))
        return False

    def require_tracker(self):
        if self.tracker is None:
            raise ValueError("本局尚未确认潜能预设。")
        return self.tracker

    def _resolve_tower(self, context):
        if context is None:
            return None
        notes = getattr(self, "notes", None)
        if notes is None or not hasattr(notes, "_tower"):
            return None
        try:
            return notes._tower(context)
        except (StopIteration, KeyError, AttributeError, TypeError, ValueError):
            return None

    def record_shop_note_purchase(self, internal_name, quantity=5):
        """实时累加本局商店购买音符缓存，待账本更新 revision 后自动失效。"""
        notes = getattr(self, "notes", None)
        ledger = getattr(notes, "ledger", None) if notes is not None else None
        rev = getattr(ledger, "revision", None)
        if rev != getattr(self, "_shop_bought_notes_revision", None):
            self._shop_bought_notes = {}
            self._shop_bought_notes_revision = rev
        bought = getattr(self, "_shop_bought_notes", None)
        if bought is None:
            bought = self._shop_bought_notes = {}
        bought[internal_name] = bought.get(internal_name, 0) + max(0, int(quantity))

    def current_note_context(self, context=None):
        """汇总当前音符库存 + 商店增量缓存 + 主位秘纹 + 属性塔，供联合模型使用。"""
        notes = getattr(self, "notes", None)
        ledger = getattr(notes, "ledger", None) if notes is not None else None
        rev = getattr(ledger, "revision", None)
        if rev is not None and rev != getattr(self, "_shop_bought_notes_revision", None):
            self._shop_bought_notes = {}
            self._shop_bought_notes_revision = rev
        inv = notes.current_inventory() if notes is not None and hasattr(notes, "current_inventory") else None
        counts = {}
        if isinstance(inv, dict) and isinstance(inv.get("counts"), dict):
            for k, v in inv["counts"].items():
                if v is not None:
                    counts[k] = int(v)
        if ledger is not None and hasattr(ledger, "known_spend_extras"):
            for k, v in ledger.known_spend_extras().items():
                if k not in counts and v is not None:
                    counts[k] = int(v)
        for k, delta in (getattr(self, "_shop_bought_notes", None) or {}).items():
            counts[k] = counts.get(k, 0) + int(delta)
        notes = getattr(self, "notes", None)
        setup = (getattr(notes, "setup", None) or {}) if notes is not None else {}
        main_discs = list(setup.get("main_discs") or [])
        valid_discs = []
        known_discs = None
        joint_rules = None
        model = getattr(self, "model", None)
        if model is not None and hasattr(model, "_get_joint_rules"):
            try:
                joint_rules = model._get_joint_rules()
                known_discs = getattr(joint_rules, "discs", None)
            except Exception:
                joint_rules = None
                known_discs = None
        for d in main_discs:
            if isinstance(d, bool):
                continue
            did = d.get("id", d.get("disc_id")) if isinstance(d, dict) else d
            if isinstance(did, bool):
                continue
            try:
                did_i = int(did)
            except (TypeError, ValueError):
                continue
            if known_discs is None or did_i in known_discs:
                valid_discs.append(did_i)
        top3 = valid_discs[:3]
        groups_ok = True
        if len(top3) == 3 and joint_rules is not None:
            try:
                from .joint_engine.modifiers import extract_concerto_tables

                groups_ok = len(extract_concerto_tables(joint_rules, top3)) == 6
            except Exception:
                groups_ok = False
        main_discs_complete = len(top3) == 3 and groups_ok
        concerto_status = "known" if main_discs_complete else "unknown"
        tower = (
            self._resolve_tower(context)
            or getattr(ledger, "tower", None)
            or getattr(self, "_current_tower", None)
            or "光土"
        )
        return {
            "counts": counts,
            "main_discs": main_discs,
            "valid_disc_ids": valid_discs[:3],
            "main_discs_complete": main_discs_complete,
            "concerto_status": concerto_status,
            "tower": tower,
        }

    def decision_context(self, kind, payload):
        """Keep the visible decision inputs isolated from later UI updates."""
        ctx = deepcopy(dict(payload, kind=kind))
        if "note_context" not in ctx:
            ctx["note_context"] = deepcopy(self.current_note_context())
        if kind != "shop" and "visible_items" not in ctx:
            tracker = getattr(self, "tracker", None)
            cached_shop = getattr(tracker, "_cached_shop_visible_items", None) if tracker is not None else None
            st = getattr(tracker, "state", None) if tracker is not None else None
            src = getattr(st, "source", None) if st is not None else None
            if (
                cached_shop
                and st is not None
                and str(getattr(st, "phase", "")) in ("PAGE", "ENHANCE_PAGE")
                and src is not None
                and str(getattr(src, "returnPhase", "")) == "SHOP"
            ):
                ctx["visible_items"] = deepcopy(cached_shop)
        return ctx

    def reset_run(self):
        self.pending_take = None
        self.pending_potential_refresh = None
        self.pending_start = None
        self.fresh_entry = False
        self.bag_returned = True
        self._shop_bought_notes = {}
        self._shop_bought_notes_revision = None
        if self.model is not None and hasattr(self.model, "reset_episode_stats"):
            self.model.reset_episode_stats()
        self.notes.reset()
        self.session.reset()
        self.tracker = None
        self.collector.tracker = None

    def finish_task(self):
        """Keep only the loaded model and the recorder service between tasks."""
        if not self.task_open:
            return
        self.task_open = False
        self.reset_run()
        self.confirmed_preset = None

    def register(self):
        from . import _lazy_callbacks, _register_task_sink
        from . import agent_callbacks
        from .sampling_events import TowerContextSink, TowerTaskSink

        self.ui_logs.attach(get_logger("custom"))
        bindings = json.loads((self.root / "agent_bindings.json").read_text(encoding="utf-8-sig"))
        self.callbacks = {}
        for kind, register in (
            ("actions", AgentServer.register_custom_action),
            ("recognitions", AgentServer.register_custom_recognition),
        ):
            for binding in bindings[kind].values():
                callback = getattr(agent_callbacks, binding["handler"])(self)
                self.callbacks[binding["name"]] = callback
                if binding["name"] not in _lazy_callbacks and not register(binding["name"], callback):
                    raise RuntimeError(f"无法注册神经网络节点：{binding['name']}")
        AgentServer.add_context_sink(TowerContextSink(self.collector))
        _register_task_sink(TowerTaskSink(self.collector, self.notes, self))
        self.logger.debug("[神经网络] 独立 Agent 节点已注册；每次任务读取一次游戏当前预设。")
