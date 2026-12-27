"""零泄漏 Z-Gated 多步在线搜索引擎与仿真器无关批滚演后端协议。

核心设计原则：
1. **严格零未来信息泄漏（Zero-Leakage Public-State Contract）**：
   - 搜索引擎仅接收不可变公开快照 `PublicStateSnapshot`，物理上不可访问真实对局的
     `_latent`、`_note_latent`、`_rng` 或 `_note_rng`；
   - 全部蒙特卡洛粒子均由公开状态 + 公开历史后验（`PublicNoteBelief` + `sim.sample_latent`）
     独立采样生成，对 `K` 个候选动作执行严格配对的 CRN（Common Random Numbers）克隆展开。
2. **仿真器无关 `BatchRolloutBackend` 协议**：
   - 内置纯 Python + `FastJointEpisode` 参考后端 `PythonPublicRolloutBackend`，开箱可用于单测与离线对照；
   - 与 C++17 `NativeBatchSim` 完全对齐内存布局（扁平 `BatchEncodedMenus`、
     candidate-major `[c * M + m]` 粒子排列、`batch_step` / `batch_terminal_eval`），可无缝切换。
3. **500 ms 硬截止墙钟守卫与两阶段 CRN 配对 Z-Gating**：
   - 触发过滤（阶段/楼层/Top-2 Q 差距/致命 8-7-7 卡槽/毕业率区间），仅在高杠杆决策点触发搜索；
   - 支持固定粒子数 CRN 与两阶段筛选（Stage 1 `K × M1` 快筛 -> Stage 2 `2 × M2` 精确认证）；
   - 支持完整打到 F20 终局（精确臻藏之酿+万籁之音修补评测）与深度 `H` 截断叶节点估值
     （`BatchedNumpyPolicy.predict_state_value_batch`）；
   - 每步滚演前严格检查 `perf_counter()` 截止线，超时安全降级（回退基础策略或叶节点自举），绝不超时。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import ctypes
import hashlib
import inspect
import json
import math
from random import Random
import struct
import time
from types import SimpleNamespace
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from . import ensure_trainer_on_path
from .batch_policy import BatchEncodedMenus, BatchedNumpyPolicy, collate_encoded_menus
from .features_joint import encode_joint_menu
from .modifiers import MELODY_TO_NOTE_ID, NOTE_INDEX, parse_maa_note_counts
from .objectives import (
    DEFAULT_UNIVERSAL_OBJECTIVE,
    ModifierBudget,
    TieredObjectiveConfig,
    evaluate_terminal_state,
)


# ============================================================================
# 1. 严格公开状态快照（物理隔离私有 _latent / _rng）
# ============================================================================

@dataclass(frozen=True)
class PublicStateSnapshot:
    """严格仅含公开可观测字段的状态快照（供离线与 MaaStellaSora 实机共用）。

    严禁包含任何 `_latent`、`_note_latent`、`_rng`、`_note_rng` 或未来轨迹字段。
    """

    core: Any                                       # sim.PublicState
    notes: tuple[int, ...]                          # 13 维音符计数
    setup: Any                                      # NoteSetup 或含 tower/main_disc_ids/auxiliary_discs/lead_element 的对象
    original_pools: tuple[tuple[int, ...], ...]     # 6 池初始目标等级 (3,9,3,9,3,9)
    full_stock: tuple[Any, ...] = ()                # 当前商店货架 ShopGood 元组（SHOP 及 returnPhase=='SHOP' 奖励页有效）
    event_disabled: tuple[int, ...] = ()            # 事件 114/115/116 已禁选选项 ID
    event_option_cnt: int | None = None             # 事件 10502 可见计数器（实机为 None -> 使用官方边际）
    note_history: tuple[Any, ...] = ()              # 公开 NoteHistory 序列（空时走楼层先验回退）
    concerto_weight: float = 2.0
    shelf_generation: int = 0
    shelf_cause: str = ""

    @property
    def goods(self) -> tuple[Any, ...]:
        return tuple(g for g in self.full_stock if not getattr(g, "purchased", False))

    def public_fingerprint_seed(self, base_seed: int = 0) -> int:
        """仅基于公开状态字段生成确定性 64-bit CRN 种子（零真值种子泄漏）。"""
        c = self.core
        payload = {
            "base": int(base_seed),
            "phase": str(c.phase),
            "node": int(c.node),
            "floor": int(c.floor),
            "coins": int(c.coins),
            "shop": int(c.shopOrdinal),
            "restocks": int(c.restocks),
            "paid": int(c.paidIndex),
            "free": bool(c.freeEnhance),
            "event": int(c.eventId),
            "ev_opts": [int(x) for x in c.eventOptions],
            "ev_dis": [int(x) for x in self.event_disabled],
            "offer": [[int(v) for v in row] for row in c.offer],
            "H": [[int(v) for v in row] for row in c.H],
            "notes": [int(x) for x in self.notes],
            "goods": [
                (int(g.sid), str(g.type), int(g.note_id), int(g.quantity), int(g.price), bool(getattr(g, "purchased", False)))
                for g in self.full_stock
            ],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")

    @classmethod
    def from_joint_root(cls, state: Any) -> "PublicStateSnapshot":
        """从不可变公开 `JointRoot` 构造快照（拒绝直接传入带私有状态的 Episode 对象）。"""
        if hasattr(state, "_latent") or hasattr(state, "_note_latent") or hasattr(state, "_rng"):
            raise TypeError("Pass public state (ep.state / JointRoot), NEVER a private Episode object!")
        return cls(
            core=state.core,
            notes=tuple(int(x) for x in state.notes),
            setup=state.setup,
            original_pools=tuple(tuple(int(v) for v in p) for p in state.original_pools),
            full_stock=tuple(getattr(state, "full_stock", ())),
            event_disabled=tuple(int(x) for x in getattr(state, "event_disabled", ())),
            event_option_cnt=getattr(state, "event_option_cnt", None),
            note_history=tuple(getattr(state, "note_history", ())),
            concerto_weight=float(getattr(state, "concerto_weight", 2.0)),
            shelf_generation=int(getattr(state, "shelf_generation", 0)),
            shelf_cause=str(getattr(state, "shelf_cause", "")),
        )

    @classmethod
    def from_maa_state(
        cls,
        core_state: Any,
        *,
        original_pools: Sequence[Sequence[int]],
        note_context: Mapping[str, Any] | None = None,
        visible_items: Sequence[Mapping[str, Any]] | None = None,
        event_disabled: Sequence[int] = (),
        note_history: Sequence[Any] = (),
        lead_element: int | None = None,
    ) -> "PublicStateSnapshot":
        """从 MaaStellaSora 实机可观测字段重建标准 `PublicStateSnapshot`。"""
        ensure_trainer_on_path()
        from integrated_r3.stella.vendor import stella_sim as sim
        from stella.joint_current.world_aux import ShopGood
        from stella.note_rules import NoteSetup

        # 重建商店货架 ShopGood（仅保留未购槽位，在 SHOP 及商店跳转的 PAGE/ENHANCE_PAGE 奖励页保留）
        core = core_state
        src_obj = getattr(core, "source", None)
        in_shop_or_shop_page = bool(
            str(core.phase) == "SHOP"
            or (
                str(core.phase) in ("PAGE", "ENHANCE_PAGE")
                and src_obj is not None
                and str(getattr(src_obj, "returnPhase", "")) == "SHOP"
            )
        )
        # 修正 Maa observation.py 在 F20 商店及其奖励页留下的 shopReturnPhase="ADVANCE" 差异
        if (int(core.shopOrdinal) >= 4 or int(core.node) > len(sim.ROUTE)) and in_shop_or_shop_page:
            if core.shopReturnPhase != "END":
                core = replace(core, shopReturnPhase="END")

        nc = note_context if isinstance(note_context, Mapping) else {}
        notes_arr = parse_maa_note_counts(nc)

        raw_discs = nc.get("main_discs") or ()
        disc_ids: list[int] = []
        for d in raw_discs:
            if isinstance(d, (int, np.integer)) and not isinstance(d, bool):
                disc_ids.append(int(d))
            elif isinstance(d, Mapping):
                did = d.get("id", d.get("disc_id"))
                if did is not None:
                    disc_ids.append(int(did))
        tower_raw = str(nc.get("tower") or "light_earth")
        tower_alias = {"光土": "light_earth", "水风": "water_wind", "火暗": "fire_dark"}
        tower = tower_alias.get(tower_raw, tower_raw)
        eff_lead = lead_element if lead_element is not None else nc.get("lead_element")
        if eff_lead is not None:
            el_i = int(eff_lead)
            # 兼容 EET 1..6（note_kernel.ELEMENT_TO_NOTE）与标准音符协议 ID 90018..90023
            eet_to_nid = {1: 90018, 2: 90019, 3: 90021, 4: 90020, 5: 90022, 6: 90023}
            eff_lead = eet_to_nid.get(el_i, el_i)
        setup = NoteSetup(
            tower=tower,
            main_disc_ids=tuple(disc_ids[:3]),
            auxiliary_discs=(),
            lead_element=int(eff_lead) if eff_lead is not None else None,
        )

        full_stock: list[ShopGood] = []
        if in_shop_or_shop_page and visible_items:
            drink_price_idx = {100: 0, 160: 1, 200: 2}
            drink_counts = [[0, 0, 0], [0, 0, 0]]
            sid = 0
            for item in visible_items:
                if bool(item.get("bought", False)):
                    continue
                iname = str(item.get("internal_name", ""))
                price = int(item.get("price", 0))
                qty = int(item.get("quantity", 5 if iname in MELODY_TO_NOTE_ID else 1))
                nid = MELODY_TO_NOTE_ID.get(iname)
                if nid is not None:
                    if price <= 0:
                        continue
                    base_p = max(price, 400 if qty >= 15 else 90)
                    full_stock.append(
                        ShopGood(
                            sid=sid,
                            type="note",
                            note_id=nid,
                            quantity=qty,
                            base_price=base_p,
                            price=price,
                            role=0,
                            generation=1,
                            cause="INITIAL",
                            purchased=False,
                        )
                    )
                    sid += 1
                elif price in drink_price_idx:
                    spec = bool(item.get("trekker_specified", False))
                    role = 2 if spec else 1
                    drink_counts[1 if spec else 0][drink_price_idx[price]] += 1
                    full_stock.append(
                        ShopGood(
                            sid=sid,
                            type="drink",
                            note_id=0,
                            quantity=1,
                            base_price=200,
                            price=price,
                            role=role,
                            generation=1,
                            cause="INITIAL",
                            purchased=False,
                        )
                    )
                    sid += 1
            reconstructed_stock = (tuple(drink_counts[0]), tuple(drink_counts[1]))
            if core.stock != reconstructed_stock:
                core = replace(core, stock=reconstructed_stock)

        return cls(
            core=core,
            notes=tuple(notes_arr),
            setup=setup,
            original_pools=tuple(tuple(int(v) for v in p) for p in original_pools),
            full_stock=tuple(full_stock),
            event_disabled=tuple(int(x) for x in event_disabled),
            event_option_cnt=None,
            note_history=tuple(note_history),
        )


# ============================================================================
# 2. 仿真器无关批滚演后端协议（兼容 Python 参考实现与 C++17 NativeBatchSim）
# ============================================================================

@dataclass(frozen=True)
class TerminalBatchEval:
    """批量终局精算结果（长度 N = 批次轨迹数）。"""

    tiered_reward: np.ndarray     # float64 [N]
    graduated: np.ndarray         # float64 [N], 0.0 / 1.0
    all_must6: np.ndarray         # float64 [N], 0.0 / 1.0
    all_concerto_lv1: np.ndarray  # float64 [N], 0.0 / 1.0


@runtime_checkable
class BatchRolloutBackend(Protocol):
    """仿真器无关批滚演后端契约。

    C++17 `NativeBatchSim` 只需实现（或通过薄适配器提供）以下 9 个方法，
    即可直接驱动 `OnlineZGatedSearcher`：
    - `spawn_from_public_state`: 仅由公开快照采样 `M` 条独立隐状态粒子；
    - `clone_batch`: 将 `M` 条粒子复制 `K` 份（candidate-major `[c * M + m]`），严格共享 CRN 隐状态与 RNG；
    - `batch_size`, `batch_done_mask`, `batch_num_actions`, `batch_step`, `batch_encode_menus`,
      `batch_terminal_eval`, `close`。
    """

    def spawn_from_public_state(
        self,
        snapshot: PublicStateSnapshot,
        budget: ModifierBudget,
        objective_cfg: TieredObjectiveConfig,
        num_particles: int,
        crn_seed: int,
    ) -> Any:
        ...

    def clone_batch(self, src_handle: Any, k_copies: int) -> Any:
        ...

    def resolve_root_action_indices(self, handle: Any, caller_actions: Sequence[Any]) -> np.ndarray:
        """按语义 (kind, index/type, price) 将调用方动作映射为仿真器合法动作索引（未匹配返回 -1）。"""
        ...

    def batch_size(self, handle: Any) -> int:
        ...

    def batch_done_mask(self, handle: Any) -> np.ndarray:
        ...

    def batch_num_actions(self, handle: Any, active_indices: np.ndarray) -> np.ndarray:
        ...

    def batch_step(
        self,
        handle: Any,
        active_indices: np.ndarray,
        chosen_action_indices: np.ndarray,
    ) -> np.ndarray:
        ...

    def batch_encode_menus(self, handle: Any, active_indices: np.ndarray) -> BatchEncodedMenus:
        ...

    def batch_terminal_eval(self, handle: Any) -> TerminalBatchEval:
        ...

    def close(self, handle: Any) -> None:
        ...


def match_action_semantically(caller_action: Any, sim_actions: Sequence[Any]) -> int:
    """按语义把调用方动作（兼容 MAA potential_adapter 与 world.legal_actions 差异）映射到仿真器合法动作索引。

    解决 G3 根动作索引差异：
    - `MAA` 商店将同价同角色饮品去重为 `05_BUY_*` 并把 `BUY_NOTE` 追加在 `LEAVE` 之后；
    - 仿真器 `world.legal_actions` 按 `04_DRINK_SID_xx` / `05_NOTE_SID_xx` 排序。
    严禁裸传数组下标，一律按 `(kind, key/index/type/price)` 语义对齐。
    """
    ck = str(caller_action.kind)
    ckey = str(getattr(caller_action, "key", "") or "")
    cidx = int(getattr(caller_action, "index", 0))
    cprice = int(getattr(caller_action, "price", 0))
    ctype = int(getattr(caller_action, "type", 0))

    # 1. 精确完整签名优先（离线 JointRoot 直接 100% 命中）
    for i, sa in enumerate(sim_actions):
        if (
            str(sa.kind) == ck
            and int(sa.index) == cidx
            and int(sa.price) == cprice
            and int(sa.type) == ctype
            and (not ckey or str(getattr(sa, "key", "") or "") == ckey)
        ):
            return i

    # 2. 按动作类型语义回退匹配（兼容 MAA 商店去重与 key 命名差异）
    if ck in ("REROLL", "ENHANCE", "RESTOCK", "LEAVE", "SKIP_EVENT"):
        for i, sa in enumerate(sim_actions):
            if str(sa.kind) == ck:
                return i
        return -1

    if ck in ("SELECT", "EVENT_OPTION"):
        for i, sa in enumerate(sim_actions):
            if str(sa.kind) == ck and int(sa.index) == cidx:
                return i
        return -1

    if ck == "BUY":
        # 商店饮品：同 price & role(type) 在仿真器中对称，直接匹配首个对应未购槽位
        for i, sa in enumerate(sim_actions):
            if str(sa.kind) == "BUY" and int(sa.price) == cprice and int(sa.type) == ctype:
                return i
        return -1

    if ck == "BUY_NOTE":
        # 优先匹配 (sid=index-1, note_id=type, price)，否则匹配同 (note_id, price)
        for i, sa in enumerate(sim_actions):
            if (
                str(sa.kind) == "BUY_NOTE"
                and int(sa.index) == cidx
                and int(sa.type) == ctype
                and int(sa.price) == cprice
            ):
                return i
        for i, sa in enumerate(sim_actions):
            if str(sa.kind) == "BUY_NOTE" and int(sa.type) == ctype and int(sa.price) == cprice:
                return i
        return -1

    return -1


# ============================================================================
# 3. 纯 Python + FastJointEpisode 零泄漏公开后验参考后端（单测 & 对照基准）
# ============================================================================

@dataclass
class _PythonBatchHandle:
    episodes: list[Any]
    budget: ModifierBudget
    objective_cfg: TieredObjectiveConfig
    allow_buy_note: bool = True


def _sample_note_latent_from_public(
    snapshot: PublicStateSnapshot,
    config: Any,
    rng: Random,
    posterior_cache: Any | None = None,
) -> tuple[Any, Any | None]:
    """严格仅从公开快照采样一致的 `NoteLatent`（支持完整 note_history 后验与无历史按层快进先验）。"""
    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim
    from stella.joint_current import note_kernel as nk
    from stella.joint_current.note_belief import PublicNoteBelief

    if snapshot.note_history:
        if posterior_cache is None:
            pools = nk.pools_for(snapshot.setup, config.note_config)
            posterior_cache = PublicNoteBelief.from_history(pools.D, pools.C, snapshot.note_history)
        return posterior_cache.sample_hidden(rng), posterior_cache

    # G1 零泄漏实机回退：无 note_history 时，从官方先验采样并沿公开 ROUTE[:core.node-1] 逐战斗层快进，
    # 保证 processed_floors / boss_need_recovery / surprise_used / surprise_failures / type_counts_B
    # 与 F18 吸收门槛完全符合规则，杜绝“倒回 F0 凭空多送 4 次惊喜 (+24 音符)”的幻觉！
    dummy_notes, lat = nk.initial(snapshot.setup, config.note_config, rng, notes=(0,) * 13)
    node_idx = max(0, int(snapshot.core.node) - 1)
    done_battles = tuple(fl for kind, fl, _arg in sim.ROUTE[:node_idx] if kind == "BATTLE")
    cur_notes = dummy_notes
    for fl in done_battles:
        cur_notes, lat, _ = nk.battle(cur_notes, lat, fl, snapshot.setup, config.note_config, rng)
    return lat, posterior_cache


class PythonPublicRolloutBackend:
    """基于 `FastJointEpisode` + `PublicNoteBelief` 的严格零泄漏参考批滚演后端。"""

    def __init__(
        self,
        *,
        config: Any | None = None,
        use_fast_cpp_encode: bool = True,
        strict_live_events: bool = True,
        enforce_score_gate: bool = False,
    ) -> None:
        ensure_trainer_on_path()
        from integrated_r3.stella.environment import legal_actions as pure_legal_fn
        from stella.joint_current.world import resolve_config

        self.config = resolve_config(config)
        self.rules = self.config.rules
        self._pure_legal_fn = pure_legal_fn
        self._use_fast_cpp_encode = bool(use_fast_cpp_encode)
        self.strict_live_events = bool(strict_live_events)
        self.enforce_score_gate = bool(enforce_score_gate)

    def spawn_from_public_state(
        self,
        snapshot: PublicStateSnapshot,
        budget: ModifierBudget,
        objective_cfg: TieredObjectiveConfig,
        num_particles: int,
        crn_seed: int,
        allow_buy_note: bool = True,
    ) -> _PythonBatchHandle:
        ensure_trainer_on_path()
        from integrated_r3.stella.vendor import stella_sim as sim
        from stella.joint_current import note_kernel as nk
        from stella.joint_current.world import JointRoot
        from stella.presets import canonical_seed
        from .env import FlexPreset
        from .fast_env import FastJointEpisode

        preset = FlexPreset("online_public", snapshot.original_pools, "online_search")
        # G2 兜底修正：确保 F20 终盘商店离开后正确进入 END
        core = snapshot.core
        if core.phase == "SHOP" and (int(core.shopOrdinal) >= 4 or int(core.node) > len(sim.ROUTE)):
            if core.shopReturnPhase != "END":
                core = replace(core, shopReturnPhase="END")
        root = JointRoot(
            core=core,
            notes=snapshot.notes,
            setup=snapshot.setup,
            original_pools=snapshot.original_pools,
            concerto_weight=snapshot.concerto_weight,
            full_stock=snapshot.full_stock,
            shelf_generation=snapshot.shelf_generation,
            shelf_cause=snapshot.shelf_cause,
            event_disabled=snapshot.event_disabled,
            event_option_cnt=snapshot.event_option_cnt,
            note_history=snapshot.note_history,
        )
        note_pools = nk.pools_for(snapshot.setup, self.config.note_config)
        drop_nids = tuple(nk.NOTE_IDS[i] for i in note_pools.D)

        episodes: list[FastJointEpisode] = []
        posterior_cache = None
        for m in range(int(num_particles)):
            p_seed = int(crn_seed) + m
            post_rng = Random(canonical_seed("online_public_posterior", p_seed))
            note_latent, posterior_cache = _sample_note_latent_from_public(
                snapshot, self.config, post_rng, posterior_cache=posterior_cache
            )
            core_latent = sim.sample_latent(snapshot.core, post_rng)

            ep = object.__new__(FastJointEpisode)
            ep.preset = preset
            ep.config = self.config
            ep.steps = 0
            ep.state = root
            ep._latent = core_latent
            ep._note_latent = note_latent
            ep._opening_observation_pending = None
            ep._belief_cache = None
            ep._actions_cache = None
            ep._note_pools = note_pools
            ep._drop_pool_nids = drop_nids
            ep.strict_live_events = self.strict_live_events
            ep._rng = Random(canonical_seed("online_public_cont_core", p_seed))
            ep._note_rng = Random(canonical_seed("online_public_cont_notes", p_seed))
            episodes.append(ep)

        return _PythonBatchHandle(
            episodes=episodes,
            budget=budget,
            objective_cfg=objective_cfg,
            allow_buy_note=bool(allow_buy_note),
        )

    @staticmethod
    def _ep_actions(handle: _PythonBatchHandle, ep: Any) -> Sequence[Any]:
        acts = ep.actions
        if getattr(handle, "allow_buy_note", True):
            return acts
        return tuple(a for a in acts if str(getattr(a, "kind", "")) != "BUY_NOTE")

    def clone_batch(self, src_handle: _PythonBatchHandle, k_copies: int) -> _PythonBatchHandle:
        clones: list[Any] = []
        for _ in range(int(k_copies)):
            for ep in src_handle.episodes:
                clones.append(ep.clone())
        return _PythonBatchHandle(
            episodes=clones,
            budget=src_handle.budget,
            objective_cfg=src_handle.objective_cfg,
            allow_buy_note=getattr(src_handle, "allow_buy_note", True),
        )

    def resolve_root_action_indices(self, handle: _PythonBatchHandle, caller_actions: Sequence[Any]) -> np.ndarray:
        if not handle.episodes:
            return np.full(len(caller_actions), -1, dtype=np.int64)
        sim_actions = self._ep_actions(handle, handle.episodes[0])
        return np.array(
            [match_action_semantically(act, sim_actions) for act in caller_actions],
            dtype=np.int64,
        )

    def batch_size(self, handle: _PythonBatchHandle) -> int:
        return len(handle.episodes)

    def batch_done_mask(self, handle: _PythonBatchHandle) -> np.ndarray:
        return np.array([ep.done for ep in handle.episodes], dtype=np.bool_)

    def batch_num_actions(self, handle: _PythonBatchHandle, active_indices: np.ndarray) -> np.ndarray:
        return np.array([len(self._ep_actions(handle, handle.episodes[int(i)])) for i in active_indices], dtype=np.int32)

    def batch_step(
        self,
        handle: _PythonBatchHandle,
        active_indices: np.ndarray,
        chosen_action_indices: np.ndarray,
    ) -> np.ndarray:
        done = np.empty(len(active_indices), dtype=np.bool_)
        for pos, (ep_idx, act_idx) in enumerate(zip(active_indices, chosen_action_indices)):
            ep = handle.episodes[int(ep_idx)]
            if not ep.done:
                acts = self._ep_actions(handle, ep)
                ep.step(acts[int(act_idx)])
            done[pos] = ep.done
        return done

    def batch_encode_menus(self, handle: _PythonBatchHandle, active_indices: np.ndarray) -> BatchEncodedMenus:
        feats = [
            encode_joint_menu(
                handle.episodes[int(i)].state,
                self._ep_actions(handle, handle.episodes[int(i)]),
                self.rules,
                handle.budget,
                pure_legal_actions_fn=self._pure_legal_fn,
                use_fast_cpp=self._use_fast_cpp_encode,
            )
            for i in active_indices
        ]
        return collate_encoded_menus(feats)

    def batch_terminal_eval(self, handle: _PythonBatchHandle) -> TerminalBatchEval:
        n = len(handle.episodes)
        r_arr = np.empty(n, dtype=np.float64)
        g_arr = np.empty(n, dtype=np.float64)
        m6_arr = np.empty(n, dtype=np.float64)
        c1_arr = np.empty(n, dtype=np.float64)
        for i, ep in enumerate(handle.episodes):
            ev = evaluate_terminal_state(
                ep.state.core.H,
                ep.state.core.pools,
                ep.state.notes,
                ep.state.setup.main_disc_ids,
                self.rules,
                handle.budget,
                handle.objective_cfg,
                enforce_score_gate=self.enforce_score_gate,
            )
            r_arr[i] = float(ev.tiered_reward)
            g_arr[i] = 1.0 if ev.mod_graduated else 0.0
            m6_arr[i] = 1.0 if ev.mod_all_must6 else 0.0
            c1_arr[i] = 1.0 if ev.mod_all_concerto_lv1 else 0.0
        return TerminalBatchEval(
            tiered_reward=r_arr,
            graduated=g_arr,
            all_must6=m6_arr,
            all_concerto_lv1=c1_arr,
        )

    def close(self, handle: _PythonBatchHandle) -> None:
        handle.episodes.clear()


class NativeRolloutBackend:
    """`BatchRolloutBackend` 原生适配器：零拷贝对接 C++17 `stellalab.native_sim.NativeBatchSim` 与 `NativeNNModel`。

    设计要点：
    - `rollout_fused` 默认走 C++17 融合滚演闭环（`NativeNNModel(precision="fp32")` + `rollout_to_end_fused`，
      零 Python/ctypes 跨步开销）；当 `use_fused_rollout=False` 或 DLL 不支持融合推理时自动无缝回退到 `BatchedNumpyPolicy`；
    - `batch_encode_menus` 透传 C++ 融合张量（`joint_to_pure` 已确认菜单局部索引 `0..P_b-1` 或 `-1`）；
    - `batch_step` 适配 `(chosen, active_indices)` 参数序并切片返回 `full_done[active_indices]`；
    - `resolve_root_action_indices` 单次 `inspect_env(0)` 执行 G3 语义动作对齐（对 `BUY_NOTE` 校验 `(sid, type, price)` 后再回退 `(type, price)`，防止已购槽位偏移误配）；
    - `batch_terminal_eval` 将 C++ `reward`/`graduated`/`all_must6_maxed`/`all_concerto_lv1` 精确映射为 `TerminalBatchEval`。
    """

    def __init__(
        self,
        *,
        rules: Any = None,
        enforce_score_gate: bool = False,
        nn_model: Any | None = None,
        tiny_nn_model: Any | None = None,
        nn_precision: str = "fp32",
        num_threads: int = 2,
        use_fused_rollout: bool = True,
        strict_live_events: bool = True,
    ) -> None:
        if rules is None:
            ensure_trainer_on_path()
            from stella.joint_current.world import JointWorld

            rules = JointWorld().config.rules
        self.rules = rules
        self.enforce_score_gate = bool(enforce_score_gate)
        self._external_nn_model = nn_model
        self._external_tiny_nn_model = tiny_nn_model
        self.nn_precision = str(nn_precision)
        self.num_threads = int(num_threads)
        self.use_fused_rollout = bool(use_fused_rollout)
        self.strict_live_events = bool(strict_live_events)
        self._owned_nn_model: Any | None = None
        self._cached_policy_id: int | None = None
        self._owned_tiny_nn_model: Any | None = None
        self._cached_tiny_policy_id: int | None = None

    def ensure_nn_model(self, policy: BatchedNumpyPolicy) -> Any | None:
        """按需构造并缓存与 `policy` 对应的 C++17 `NativeNNModel`；不可用时安全返回 `None`。"""
        if not self.use_fused_rollout:
            return None
        if self._external_nn_model is not None:
            return self._external_nn_model
        pid = id(policy)
        if self._owned_nn_model is not None and self._cached_policy_id == pid:
            return self._owned_nn_model
        self._close_full_nn()
        try:
            from .native_sim import NativeNNModel
        except ImportError:
            return None
        try:
            model = NativeNNModel.from_params(
                policy.params,
                policy.metadata,
                precision=self.nn_precision,
                num_threads=self.num_threads,
            )
        except (AttributeError, NotImplementedError):
            return None
        self._owned_nn_model = model
        self._cached_policy_id = pid
        return model

    def ensure_tiny_nn_model(self, tiny_policy: Any) -> Any | None:
        """按需构造并缓存与 `tiny_policy` 对应的 C++17 `NativeTinyNNModel`；不可用时安全返回 `None`。"""
        if not self.use_fused_rollout:
            return None
        if self._external_tiny_nn_model is not None:
            return self._external_tiny_nn_model
        from .native_sim import NativeTinyNNModel

        if isinstance(tiny_policy, NativeTinyNNModel):
            return tiny_policy
        pid = id(tiny_policy)
        if self._owned_tiny_nn_model is not None and self._cached_tiny_policy_id == pid:
            return self._owned_tiny_nn_model
        self.close_tiny_nn()
        try:
            model = NativeTinyNNModel.from_params(
                tiny_policy.params,
                tiny_policy.metadata,
                precision=self.nn_precision,
                num_threads=self.num_threads,
            )
        except (AttributeError, NotImplementedError):
            return None
        self._owned_tiny_nn_model = model
        self._cached_tiny_policy_id = pid
        return model

    def rollout_tiny_fused(
        self,
        handle: Any,
        tiny_policy: Any,
        *,
        max_steps: int = 0,
        deadline_ms: float = 0.0,
        num_threads: int | None = None,
        return_leaf_val: bool = False,
    ) -> dict[str, Any] | None:
        """调用 C++17 `NativeBatchSim.rollout_to_end_tiny_fused` 执行 0.55M Tiny-Net 融合滚演。"""
        if not self.use_fused_rollout or not hasattr(handle, "rollout_to_end_tiny_fused"):
            return None
        tiny_nn = self.ensure_tiny_nn_model(tiny_policy)
        if tiny_nn is None:
            return None
        nt = self.num_threads if num_threads is None else int(num_threads)
        return handle.rollout_to_end_tiny_fused(
            tiny_nn,
            max_steps=int(max_steps),
            deadline_ms=float(deadline_ms),
            num_threads=nt,
            return_leaf_val=bool(return_leaf_val),
        )

    def rollout_fused(
        self,
        handle: Any,
        policy: Any,
        *,
        max_steps: int = 0,
        deadline_ms: float = 0.0,
        num_threads: int | None = None,
        return_leaf_val: bool = False,
    ) -> dict[str, Any] | None:
        """调用 C++17 融合滚演闭环（自动分发 0.55M Tiny-Net 或完整 8.9M 模型）；不可用返回 `None`。"""
        if getattr(policy, "is_tiny_rollout", False):
            return self.rollout_tiny_fused(
                handle,
                policy,
                max_steps=max_steps,
                deadline_ms=deadline_ms,
                num_threads=num_threads,
                return_leaf_val=return_leaf_val,
            )
        if not self.use_fused_rollout or not hasattr(handle, "rollout_to_end_fused"):
            return None
        nn_model = self.ensure_nn_model(policy)
        if nn_model is None:
            return None
        nt = self.num_threads if num_threads is None else int(num_threads)
        return handle.rollout_to_end_fused(
            nn_model,
            max_steps=int(max_steps),
            deadline_ms=float(deadline_ms),
            num_threads=nt,
            return_leaf_val=bool(return_leaf_val),
        )

    def score_menus_batch(
        self,
        policy: Any,
        enc: Mapping[str, np.ndarray],
        *,
        rollout_only: bool = False,
        num_threads: int | None = None,
    ) -> dict[str, np.ndarray]:
        """批量评估菜单 Q/scores（优先走 C++17 AVX2+FMA `NativeTinyNNModel`/`NativeNNModel`，回退纯 NumPy）。"""
        nt = self.num_threads if num_threads is None else int(num_threads)
        if getattr(policy, "is_tiny_rollout", False):
            tiny_nn = self.ensure_tiny_nn_model(policy)
            if tiny_nn is not None:
                return tiny_nn.predict_batch(
                    enc["pure_rows"],
                    enc["pure_offsets"],
                    enc["cond_state"],
                    enc["cond_actions"],
                    enc["joint_to_pure"],
                    enc["act_offsets"],
                    rollout_only=rollout_only,
                    num_threads=nt,
                )
        else:
            nn = self.ensure_nn_model(policy)
            if nn is not None:
                return nn.predict_batch(
                    enc["pure_rows"],
                    enc["pure_offsets"],
                    enc["cond_state"],
                    enc["cond_actions"],
                    enc["joint_to_pure"],
                    enc["act_offsets"],
                    rollout_only=rollout_only,
                    num_threads=nt,
                )
        return policy.predict_batch(
            enc["pure_rows"],
            enc["pure_offsets"],
            enc["cond_state"],
            enc["cond_actions"],
            enc["joint_to_pure"],
            enc["act_offsets"],
            rollout_only=rollout_only,
        )

    def _close_full_nn(self) -> None:
        if self._owned_nn_model is not None:
            try:
                self._owned_nn_model.close()
            except Exception:
                pass
            self._owned_nn_model = None
            self._cached_policy_id = None

    def close_tiny_nn(self) -> None:
        if self._owned_tiny_nn_model is not None:
            try:
                self._owned_tiny_nn_model.close()
            except Exception:
                pass
            self._owned_tiny_nn_model = None
            self._cached_tiny_policy_id = None

    def close_nn(self) -> None:
        self._close_full_nn()
        self.close_tiny_nn()

    def __del__(self) -> None:
        self.close_nn()

    def spawn_from_public_state(
        self,
        snapshot: PublicStateSnapshot,
        budget: ModifierBudget,
        objective_cfg: TieredObjectiveConfig,
        num_particles: int,
        crn_seed: int,
        allow_buy_note: bool = True,
    ) -> Any:
        from .native_sim import NativeBatchSim

        return NativeBatchSim.spawn_from_public_state(
            public_state_snapshot=snapshot,
            preset_spec=snapshot.setup,
            rules_table=self.rules,
            objective_cfg=objective_cfg,
            budget=budget,
            num_particles=int(num_particles),
            crn_seed=int(crn_seed),
            enforce_score_gate=self.enforce_score_gate,
            strict_live_events=self.strict_live_events,
            allow_buy_note=bool(allow_buy_note),
        )

    def clone_batch(self, src_handle: Any, k_copies: int) -> Any:
        return src_handle.clone_batch(int(k_copies))

    def resolve_root_action_indices(self, handle: Any, caller_actions: Sequence[Any]) -> np.ndarray:
        if handle.batch_size <= 0 or not caller_actions:
            return np.full(len(caller_actions), -1, dtype=np.int64)
        native_acts = handle.inspect_env(0)["actions"]
        out = np.full(len(caller_actions), -1, dtype=np.int64)
        for ci, act in enumerate(caller_actions):
            a_kind = str(act.kind)
            a_index = int(getattr(act, "index", 0))
            a_price = int(getattr(act, "price", 0))
            a_type = int(getattr(act, "type", 0))
            a_key = str(getattr(act, "key", "") or "")

            found = -1
            # 1. SHOP 饮品精确 sid 匹配
            if a_kind == "BUY" and a_key.startswith("04_DRINK_SID_"):
                target_sid = int(a_key.rsplit("_", 1)[-1])
                for i, na in enumerate(native_acts):
                    if na["kind"] == "BUY" and na["sid"] == target_sid and na["type"] == a_type and na["price"] == a_price:
                        found = i
                        break
            # 2. SHOP 音符：先精确校验 (sid, type, price)，再语义回退 (type, price)
            if found < 0 and a_kind == "BUY_NOTE":
                target_sid = a_index - 1
                for i, na in enumerate(native_acts):
                    if na["kind"] == "BUY_NOTE" and na["sid"] == target_sid and na["type"] == a_type and na["price"] == a_price:
                        found = i
                        break
                if found < 0:
                    for i, na in enumerate(native_acts):
                        if na["kind"] == "BUY_NOTE" and na["type"] == a_type and na["price"] == a_price:
                            found = i
                            break
            # 3. 精确 (kind, index, price, type)
            if found < 0:
                for i, na in enumerate(native_acts):
                    if (
                        na["kind"] == a_kind
                        and na["index"] == a_index
                        and na["price"] == a_price
                        and na["type"] == a_type
                    ):
                        found = i
                        break
            # 4. 语义回退（MAA 去重 BUY / 唯一动作类）
            if found < 0 and a_kind == "BUY":
                for i, na in enumerate(native_acts):
                    if na["kind"] == "BUY" and na["type"] == a_type and na["price"] == a_price:
                        found = i
                        break
            if found < 0 and a_kind in ("REROLL", "ENHANCE", "RESTOCK", "LEAVE", "SKIP_EVENT"):
                for i, na in enumerate(native_acts):
                    if na["kind"] == a_kind:
                        found = i
                        break
            if found < 0 and a_kind in ("SELECT", "EVENT_OPTION"):
                for i, na in enumerate(native_acts):
                    if na["kind"] == a_kind and na["index"] == a_index:
                        found = i
                        break
            out[ci] = found
        return out

    def batch_size(self, handle: Any) -> int:
        return int(handle.batch_size)

    def batch_done_mask(self, handle: Any) -> np.ndarray:
        return handle.done_mask()

    def batch_num_actions(self, handle: Any, active_indices: np.ndarray) -> np.ndarray:
        return handle.status()["act_counts"][active_indices]

    def batch_step(
        self,
        handle: Any,
        active_indices: np.ndarray,
        chosen_action_indices: np.ndarray,
    ) -> np.ndarray:
        full_done = handle.batch_step(chosen_action_indices, active_indices=active_indices)
        return full_done[active_indices]

    def batch_encode_menus(self, handle: Any, active_indices: np.ndarray) -> BatchEncodedMenus:
        raw = handle.batch_encode_menus(active_indices=active_indices)
        return BatchEncodedMenus(
            pure_rows=raw["pure_rows"],
            pure_offsets=raw["pure_offsets"],
            cond_state=raw["cond_state"],
            cond_actions=raw["cond_actions"],
            joint_to_pure=raw["joint_to_pure"],
            act_offsets=raw["act_offsets"],
        )

    def batch_terminal_eval(self, handle: Any) -> TerminalBatchEval:
        raw = handle.batch_terminal_eval()
        return TerminalBatchEval(
            tiered_reward=np.asarray(raw["reward"], dtype=np.float64),
            graduated=np.asarray(raw["graduated"], dtype=np.float64),
            all_must6=np.asarray(raw["all_must6_maxed"], dtype=np.float64),
            all_concerto_lv1=np.asarray(raw["all_concerto_lv1"], dtype=np.float64),
        )

    def close(self, handle: Any) -> None:
        handle.close()


# ============================================================================
# 4. 在线搜索配置、配对 Z-Gating 统计与核心引擎
# ============================================================================

@dataclass(frozen=True)
class SearchTriggerConfig:
    """触发过滤配置：仅在高杠杆/高不确定性菜单上启动在线搜索。"""

    enabled_phases: tuple[str, ...] = ("PAGE", "ENHANCE_PAGE", "SHOP")
    min_floor: int = 1
    max_floor: int = 20
    min_actions: int = 2
    max_q_gap: float | None = 0.5            # 语义去重后 top1_q - top2_q <= delta 时触发（None 表示不按 gap 过滤）
    max_q_gap_by_phase: Mapping[str, float] | None = None  # 可选按阶段覆盖 Q-gap 阈值（如 SHOP:0.18, PAGE:0.40）
    p_grad_min: float | None = None          # 若设置，仅当 p_grad >= p_grad_min 时触发
    p_grad_max: float | None = None          # 若设置，仅当 p_grad <= p_grad_max 时触发
    force_include_lv0_must6: bool = True     # PAGE 出现 Lv0 未解锁必满 6 级潜能时强制触发并纳入候选
    trigger_on_fatal_slot: bool = True       # 存在 8/7/7 致命卡槽预警 (cond_actions[:, 77] > 0.5) 时强制触发
    trigger_on_late_reroll: bool = False     # F12+ 含 REROLL 时强制触发
    trigger_on_shop_buy_note: bool = False   # SHOP 含 BUY_NOTE 时强制触发


@dataclass(frozen=True)
class ZGateConfig:
    """配对 CRN 显著性门控参数（复刻并泛化 train_colab.py 的 ExIt 精标门控）。"""

    # Stage 1 快筛阈值（仅 two_stage=True 时生效）
    stage1_z_g: float = 1.0
    stage1_min_dg: float = 0.06
    stage1_z_r: float = 1.5
    stage1_min_dr: float = 2.0

    # 终判覆写门控阈值
    z_g_thresh: float = 1.5
    min_dg: float = 0.06
    z_r_thresh: float = 2.0
    min_dr: float = 2.5
    min_dg_for_r_override: float = -1e-6

    # 标准误下限（防止小样本方差退化导致虚高 z 值）
    se_g_floor: float = 0.04
    se_r_floor: float = 1.0

    # 两阶段防赢家诅咒保护：要求 Stage 2 独立样本本身也不劣于基础动作
    require_stage2_nonneg: bool = True


@dataclass(frozen=True)
class OnlineSearchConfig:
    """在线 Z-Gated 多步搜索总配置。"""

    top_k: int = 2                                  # 候选动作数 (2..4)
    max_candidate_q_gap: float | None = 8.0         # 相对 greedy 差距超过该阈值的弱候选自动剪枝
    rollout_particles: int = 16                     # Stage 1（或固定模式）CRN 粒子数 M1
    two_stage: bool = True                          # True: Stage 1 快筛 -> Stage 2 2×M2 精确认证
    confirm_particles: int = 16                     # Stage 2 额外独立粒子数 M2（总计 M1+M2）
    allow_stage1_override_on_timeout: bool = False  # 若 Stage 2 超时跳过，是否允许用 Stage 1 判据覆写
    max_rollout_steps: int | None = None            # None = 完整推演至 F20 END；正整数 H = 深度 H 截断并叶节点自举
    rollout_policy_mode: str = "joint_fast"         # "joint_fast" | "pure_core"
    budget_ms: float = 500.0                        # 单步决策硬墙钟预算 (ms)
    safety_margin_ms: float = 30.0                  # 为尾步/叶估值/清理预留的硬截止安全余量 (ms)，确保 max_trig_ms <= 500ms
    deadline_partial_mode: str = "fallback_base"    # "fallback_base" | "bootstrap_leaf"
    allow_timeout_override: bool = False            # 默认 False：触及 budget_ms 未达精确终局时绝不用噪声叶估值覆写基础策略
    min_bootstrap_steps: int = 2
    floor_schedule: tuple[tuple[int, int, int, int, int], ...] | None = None  # 可选按楼层自适应 (min_f, max_f, top_k, m1, m2)
    num_threads: int | None = None                  # 可选透传给融合 C++ 滚演的线程数（None 则沿用 backend 默认）
    base_seed: int = 20261208
    event_tie_break_last: bool = False              # 与 MAA 一致时可在 EVENT 启用末位平局打破
    force_include_lv0_must6: bool = True            # 硬规则：PAGE 出现 Lv0 必满 6 级时强制触发且无视 Q-gap/top_k 纳入候选
    use_f20_exact: bool = False                     # 可选：在 F20 低币无补货商店优先走零泄漏精确 Expectimax（默认关闭保向后兼容）
    allow_buy_note: bool = True                     # 是否允许商店内购买音符（False 时同步透传至 f20_exact 与 C++/Python 滚演）
    two_ply_enabled: bool = False                   # 可选：选择性 F19-20 零透视 2-Ply 搜索（默认关闭保向后兼容）
    two_ply_min_floor: int = 19
    two_ply_m_outer: int = 24
    two_ply_k2: int = 2
    two_ply_m_inner: int = 12
    two_ply_inner_q_gap: float = 0.22
    trigger: SearchTriggerConfig = field(default_factory=SearchTriggerConfig)
    zgate: ZGateConfig = field(default_factory=ZGateConfig)


@dataclass(frozen=True)
class ChallengerStats:
    action_index: int
    mean_g: float
    mean_r: float
    mean_dg: float
    mean_dr: float
    se_g: float
    se_r: float
    z_g: float
    z_r: float
    passes_screen: bool
    passes_override: bool


@dataclass(frozen=True)
class SearchDecision:
    action_index: int
    base_action_index: int
    override_applied: bool
    search_triggered: bool
    trigger_reason: str
    q_values: np.ndarray
    v_state: float
    state_probs: np.ndarray
    candidate_indices: tuple[int, ...]
    stage1_particles: int
    stage2_particles: int
    rollout_steps: int
    nn_forwards: int
    deadline_hit: bool
    elapsed_ms: float
    challenger_stats: tuple[ChallengerStats, ...] = ()
    chosen_z: float = 0.0
    actual_backend: str = ""
    fallback_reason: str = ""


def evaluate_paired_candidates(
    g_mat: np.ndarray,
    r_mat: np.ndarray,
    candidate_indices: Sequence[int],
    cfg: ZGateConfig,
) -> tuple[bool, int, float, tuple[ChallengerStats, ...]]:
    """对 `g_mat [K, M]`、`r_mat [K, M]`（第 0 行为 greedy 基础动作）做配对 CRN 显著性检验。

    返回: `(override_applied, chosen_local_k, chosen_z, challenger_stats)`。
    """
    k, m = g_mat.shape
    if k <= 1 or m <= 1:
        return False, 0, 0.0, ()

    sqrt_m = math.sqrt(float(m))
    stats: list[ChallengerStats] = []
    best_k = 0
    best_key = (0.0, 0.0)
    best_z = 0.0

    for ci in range(1, k):
        dg = g_mat[ci] - g_mat[0]
        dr = r_mat[ci] - r_mat[0]
        mean_dg = float(dg.mean())
        mean_dr = float(dr.mean())
        se_g = float(dg.std(ddof=1) / sqrt_m)
        se_r = float(dr.std(ddof=1) / sqrt_m)
        z_g = mean_dg / max(se_g, cfg.se_g_floor)
        z_r = mean_dr / max(se_r, cfg.se_r_floor)

        pass_screen = bool(
            (z_g >= cfg.stage1_z_g)
            or (mean_dg >= cfg.stage1_min_dg)
            or (mean_dg >= cfg.min_dg_for_r_override and z_r >= cfg.stage1_z_r and mean_dr >= cfg.stage1_min_dr)
        )
        pass_g = bool(z_g >= cfg.z_g_thresh and mean_dg >= cfg.min_dg)
        pass_r = bool(mean_dg >= cfg.min_dg_for_r_override and z_r >= cfg.z_r_thresh and mean_dr >= cfg.min_dr)
        pass_ovr = pass_g or pass_r

        stats.append(
            ChallengerStats(
                action_index=int(candidate_indices[ci]),
                mean_g=float(g_mat[ci].mean()),
                mean_r=float(r_mat[ci].mean()),
                mean_dg=mean_dg,
                mean_dr=mean_dr,
                se_g=se_g,
                se_r=se_r,
                z_g=z_g,
                z_r=z_r,
                passes_screen=pass_screen,
                passes_override=pass_ovr,
            )
        )
        if pass_ovr:
            z_eff = max(z_g if pass_g else 0.0, 0.75 * z_r if pass_r else 0.0)
            cand_key = (mean_dg, mean_dr)
            if cand_key > best_key:
                best_key = cand_key
                best_k = ci
                best_z = float(z_eff)

    return (best_k != 0), best_k, best_z, tuple(stats)


def _find_lv0_must6_action_indices(
    snapshot: PublicStateSnapshot,
    actions: Sequence[Any],
) -> tuple[int, ...]:
    """在 PAGE 阶段识别所有提供未解锁（Lv0, is_new=1 且 old_lv=0）必满 6 级潜能（target==6）的 SELECT 动作下标。

    `stella_sim.PublicState.offer` 每张卡 7 元组布局：
    `(is_new, role, quality, target, old_lv, new_lv, pool_idx)`。
    """
    core = snapshot.core
    if str(getattr(core, "phase", "")) != "PAGE":
        return ()
    offer = getattr(core, "offer", ()) or ()
    if not offer:
        return ()

    indices: list[int] = []
    for idx, act in enumerate(actions):
        if str(getattr(act, "kind", "")) != "SELECT":
            continue
        slot = int(getattr(act, "index", 0))
        if not (1 <= slot <= len(offer)):
            continue
        card = offer[slot - 1]
        if len(card) < 6:
            continue
        is_new = int(card[0])
        target = int(card[3])
        old_lv = int(card[4])
        if is_new == 1 and old_lv == 0 and target == 6:
            indices.append(idx)
    return tuple(indices)


_ALLOWED_INNER_PHASE_IDS: frozenset[int] = frozenset((5, 6, 8))  # PHASE_PAGE, PHASE_ENHANCE_PAGE, PHASE_SHOP
_BATTLE_PREFIX_CACHE: list[int] | None = None


def _count_battles_before_node(node: int) -> int:
    global _BATTLE_PREFIX_CACHE
    if _BATTLE_PREFIX_CACHE is None:
        ensure_trainer_on_path()
        from integrated_r3.stella.vendor import stella_sim as sim

        pref = [0]
        cnt = 0
        for kind, _fl, _arg in sim.ROUTE:
            if kind == "BATTLE":
                cnt += 1
            pref.append(cnt)
        _BATTLE_PREFIX_CACHE = pref
    idx = max(0, min(int(node) - 1, len(_BATTLE_PREFIX_CACHE) - 1))
    return _BATTLE_PREFIX_CACHE[idx]


def _distinct_order_from_inspect(ins: Any, q: np.ndarray) -> list[int]:
    """基于 C++ `EnvInspectC` 公开字段对同价饮品/同规格音符去重并返回降序动作索引。"""
    n_act = int(ins.act_count)
    if n_act <= 0:
        return []
    qty_by_sid: dict[int, int] = {}
    for gi in range(int(ins.pub.goods_count)):
        off = gi * 10
        if ins.pub.goods_rows[off + 9] == 0:
            qty_by_sid[int(ins.pub.goods_rows[off + 0])] = int(ins.pub.goods_rows[off + 3])

    def _key(i: int) -> tuple:
        off = i * 5
        k = int(ins.actions[off + 0])
        idx = int(ins.actions[off + 1])
        price = int(ins.actions[off + 2])
        atype = int(ins.actions[off + 3])
        if k == 2:  # JK_BUY
            return (2, price, atype)
        if k == 3:  # JK_BUY_NOTE
            sid = int(ins.actions[off + 4])
            return (3, atype, price, qty_by_sid.get(sid, 0))
        return (k, idx, price, atype)

    base_idx = int(np.argmax(q[:n_act]))
    order = sorted(range(n_act), key=lambda i: (-float(q[i]), i))
    out = [base_idx]
    seen = {_key(base_idx)}
    for idx in order:
        if idx == base_idx:
            continue
        ek = _key(idx)
        if ek in seen:
            continue
        seen.add(ek)
        out.append(int(idx))
    return out


def _find_lv0_must6_from_inspect(ins: Any, original_pools: Sequence[Sequence[int]] = ()) -> tuple[int, ...]:
    """在 C++ `EnvInspectC` 的公开 offer 中识别 Lv0 未解锁必满 6 级 SELECT 动作下标。"""
    if int(ins.pub.phase) != 5:  # PHASE_PAGE
        return ()
    n_act = int(ins.act_count)
    n_off = int(ins.pub.offer_count)
    if n_act <= 0 or n_off <= 0:
        return ()
    out: list[int] = []
    for ai in range(n_act):
        a_off = ai * 5
        if int(ins.actions[a_off + 0]) != 0:  # JK_SELECT
            continue
        slot = int(ins.actions[a_off + 1]) - 1
        if not (0 <= slot < n_off):
            continue
        o_off = slot * 7
        role = int(ins.pub.offer_rows[o_off + 1])
        quality = int(ins.pub.offer_rows[o_off + 2])
        target = int(ins.pub.offer_rows[o_off + 3])
        old_lv = int(ins.pub.offer_rows[o_off + 4])
        if old_lv != 0 or target != 6:
            continue
        if original_pools:
            p_slot = 2 * (role - 1) + (quality - 1)
            if 0 <= p_slot < len(original_pools) and 6 not in original_pools[p_slot]:
                continue
        out.append(int(ai))
    return tuple(out)


def _independent_inner_seed(root_crn_seed: int, env_idx: int, pub_snap: Any) -> int:
    """与 `gpu_search.py` 逐比特对齐的正交 BLAKE2b 2-Ply 内层种子（零透视）。"""
    raw = struct.pack(
        "<QQiiiiiii",
        int(root_crn_seed) & 0xFFFFFFFFFFFFFFFF,
        0x5A172B17C3D4E5F6,
        int(env_idx),
        int(pub_snap.node),
        int(pub_snap.floor),
        int(pub_snap.phase),
        int(pub_snap.coins),
        int(pub_snap.steps),
        int(pub_snap.restocks),
    )
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")


class OnlineZGatedSearcher:
    """零泄漏 Z-Gated 多步在线搜索引擎（支持可选 0.55M Tiny-Net 融合滚演与选择性 F19-20 零透视 2-Ply）。"""

    def __init__(
        self,
        policy: BatchedNumpyPolicy,
        backend: BatchRolloutBackend,
        config: OnlineSearchConfig = OnlineSearchConfig(),
        rollout_tiny_policy: Any | None = None,
    ) -> None:
        if config.rollout_policy_mode not in ("joint_fast", "pure_core"):
            raise ValueError(f"Unsupported rollout_policy_mode={config.rollout_policy_mode!r}")
        if config.deadline_partial_mode not in ("fallback_base", "bootstrap_leaf"):
            raise ValueError(f"Unsupported deadline_partial_mode={config.deadline_partial_mode!r}")
        self.policy = policy
        self.backend = backend
        self.config = config
        self.rollout_tiny_policy = rollout_tiny_policy

    def _base_pick(self, q: np.ndarray, phase: str) -> int:
        if self.config.event_tie_break_last and phase == "EVENT":
            return max(range(len(q)), key=lambda i: (float(q[i]), i))
        return int(np.argmax(q))

    @staticmethod
    def _distinct_ordered_indices(
        snapshot: PublicStateSnapshot,
        actions: Sequence[Any],
        q: np.ndarray,
        base_idx: int,
    ) -> list[int]:
        """按降序 Q 返回语义互异的动作下标（首元素恒为 base_idx），消除同价同角色商店饮品/同规格音符对称重复。"""
        goods_by_sid = {int(g.sid): g for g in snapshot.goods}

        def _equiv_key(a: Any) -> tuple:
            k = str(a.kind)
            if k == "BUY":
                return ("BUY", int(a.price), int(a.type))
            if k == "BUY_NOTE":
                g = goods_by_sid.get(int(a.index) - 1)
                qty = int(g.quantity) if g is not None else 0
                return ("BUY_NOTE", int(a.type), int(a.price), qty)
            return (k, int(a.index), int(a.price), int(a.type))

        order = sorted(range(len(q)), key=lambda i: (-float(q[i]), i))
        out = [base_idx]
        seen = {_equiv_key(actions[base_idx])}
        for idx in order:
            if idx == base_idx:
                continue
            ek = _equiv_key(actions[idx])
            if ek in seen:
                continue
            seen.add(ek)
            out.append(int(idx))
        return out

    def _force_include_lv0_must6_enabled(self) -> bool:
        return bool(self.config.force_include_lv0_must6 and self.config.trigger.force_include_lv0_must6)

    def _check_trigger(
        self,
        snapshot: PublicStateSnapshot,
        actions: Sequence[Any],
        feat: Mapping[str, np.ndarray],
        q: np.ndarray,
        p_grad: float,
        distinct_order: Sequence[int],
        *,
        lv0_must6_indices: Sequence[int] | None = None,
    ) -> tuple[bool, str]:
        trig = self.config.trigger
        if len(distinct_order) < max(2, int(trig.min_actions)):
            return False, "few_distinct_actions"

        core = snapshot.core
        phase = str(core.phase)
        floor = int(core.floor)
        if phase not in trig.enabled_phases:
            return False, f"phase_filtered:{phase}"
        if not (int(trig.min_floor) <= floor <= int(trig.max_floor)):
            return False, f"floor_filtered:{floor}"

        if trig.p_grad_min is not None and p_grad < float(trig.p_grad_min):
            return False, f"p_grad_low:{p_grad:.3f}"
        if trig.p_grad_max is not None and p_grad > float(trig.p_grad_max):
            return False, f"p_grad_high:{p_grad:.3f}"

        if self._force_include_lv0_must6_enabled():
            eff_lv0 = (
                _find_lv0_must6_action_indices(snapshot, actions)
                if lv0_must6_indices is None
                else tuple(lv0_must6_indices)
            )
            if eff_lv0:
                return True, "lv0_must6_offer"

        ca = feat["cond_actions"]
        if trig.trigger_on_fatal_slot and ca.shape[1] > 77 and bool((ca[:, 77] > 0.5).any()):
            return True, "fatal_slot_877"
        if trig.trigger_on_late_reroll and phase == "PAGE" and floor >= 12 and any(a.kind == "REROLL" for a in actions):
            return True, "late_reroll"
        if trig.trigger_on_shop_buy_note and phase == "SHOP" and any(a.kind == "BUY_NOTE" for a in actions):
            return True, "shop_buy_note"

        gap_thr = (
            trig.max_q_gap_by_phase.get(phase, trig.max_q_gap)
            if trig.max_q_gap_by_phase is not None
            else trig.max_q_gap
        )
        if gap_thr is not None:
            q_gap = float(q[distinct_order[0]] - q[distinct_order[1]])
            if q_gap <= float(gap_thr):
                return True, f"q_gap:{q_gap:.3f}"
            return False, f"q_gap_wide:{q_gap:.3f}"

        return True, "always"

    def _resolve_floor_budget(self, floor: int) -> tuple[int, int, int]:
        """按可选 `floor_schedule` 解析当前楼层的 `(top_k, m1, m2)` 预算。"""
        if self.config.floor_schedule:
            fl = int(floor)
            for f_lo, f_hi, k, m1, m2 in self.config.floor_schedule:
                if int(f_lo) <= fl <= int(f_hi):
                    return int(k), int(m1), int(m2)
        return (
            int(self.config.top_k),
            int(self.config.rollout_particles),
            int(self.config.confirm_particles),
        )

    def _select_candidates(
        self,
        q: np.ndarray,
        distinct_order: Sequence[int],
        *,
        top_k: int | None = None,
        forced_indices: Sequence[int] = (),
    ) -> tuple[int, ...]:
        eff_k = int(self.config.top_k) if top_k is None else int(top_k)
        k = max(2, min(eff_k, len(distinct_order)))
        base_idx = int(distinct_order[0])
        cands = [base_idx]
        max_gap = self.config.max_candidate_q_gap
        base_q = float(q[base_idx])
        for idx in distinct_order[1:]:
            if max_gap is not None and (base_q - float(q[idx])) > float(max_gap):
                continue
            cands.append(int(idx))
            if len(cands) >= k:
                break
        if forced_indices:
            cand_set = set(cands)
            forced_set = {int(i) for i in forced_indices}
            for idx in distinct_order:
                i_int = int(idx)
                if i_int in forced_set and i_int not in cand_set:
                    cands.append(i_int)
                    cand_set.add(i_int)
        return tuple(cands)

    def _spawn_backend_batch(
        self,
        snapshot: PublicStateSnapshot,
        budget: ModifierBudget,
        objective_cfg: TieredObjectiveConfig,
        num_particles: int,
        crn_seed: int,
        allow_buy_note: bool,
    ) -> Any:
        fn = self.backend.spawn_from_public_state
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            params = {}
        if "allow_buy_note" in params:
            return fn(
                snapshot=snapshot,
                budget=budget,
                objective_cfg=objective_cfg,
                num_particles=int(num_particles),
                crn_seed=int(crn_seed),
                allow_buy_note=bool(allow_buy_note),
            )
        return fn(
            snapshot=snapshot,
            budget=budget,
            objective_cfg=objective_cfg,
            num_particles=int(num_particles),
            crn_seed=int(crn_seed),
        )

    def _resolve_rollout_backend_tag(self, eff_roll_pol: Any, *, two_ply: bool = False) -> str:
        if isinstance(self.backend, NativeRolloutBackend):
            is_tiny = bool(getattr(eff_roll_pol, "is_tiny_rollout", False))
            if two_ply:
                return "native_tiny_2ply" if is_tiny else "native_2ply"
            if self.backend.use_fused_rollout:
                if is_tiny and self.backend.ensure_tiny_nn_model(eff_roll_pol) is not None:
                    return "native_tiny"
                if (not is_tiny) and self.backend.ensure_nn_model(eff_roll_pol) is not None:
                    return "native_fused"
            return "native_step"
        return "python_public"

    def _rollout_candidates(
        self,
        snapshot: PublicStateSnapshot,
        actions: Sequence[Any],
        budget: ModifierBudget,
        objective_cfg: TieredObjectiveConfig,
        candidate_indices: Sequence[int],
        num_particles: int,
        crn_seed: int,
        deadline: float,
        *,
        allow_buy_note: bool = True,
    ) -> tuple[np.ndarray | None, np.ndarray | None, tuple[int, ...], int, int, bool]:
        """执行 `K × M` CRN 批滚演（按语义映射根动作以兼容 MAA 菜单顺序）。

        返回: `(g_mat [K_eff,M], r_mat [K_eff,M], matched_cands, steps, nn_forwards, deadline_hit)`。
        """
        if len(candidate_indices) <= 1 or int(num_particles) <= 0:
            return None, None, tuple(candidate_indices), 0, 0, False

        if time.perf_counter() >= deadline:
            return None, None, tuple(candidate_indices), 0, 0, True

        m = int(num_particles)
        src_handle = self._spawn_backend_batch(
            snapshot=snapshot,
            budget=budget,
            objective_cfg=objective_cfg,
            num_particles=m,
            crn_seed=crn_seed,
            allow_buy_note=bool(allow_buy_note),
        )
        roll_handle = None
        steps_done = 0
        nn_forwards = 0
        deadline_hit = False
        try:
            caller_cands = [actions[idx] for idx in candidate_indices]
            sim_idx_arr = np.asarray(
                self.backend.resolve_root_action_indices(src_handle, caller_cands),
                dtype=np.int64,
            )
            # 必须至少匹配到 base_idx (slot 0) 及 1 个挑战者，否则安全回退
            if sim_idx_arr.size < 2 or int(sim_idx_arr[0]) < 0:
                return None, None, tuple(candidate_indices), 0, 0, False
            valid_pairs = [
                (int(c_idx), int(s_idx))
                for c_idx, s_idx in zip(candidate_indices, sim_idx_arr)
                if int(s_idx) >= 0
            ]
            if len(valid_pairs) < 2:
                return None, None, tuple(candidate_indices), 0, 0, False
            matched_cands = tuple(c for c, _ in valid_pairs)
            sim_cands = np.asarray([s for _, s in valid_pairs], dtype=np.int64)
            k = len(matched_cands)

            roll_handle = self.backend.clone_batch(src_handle, k)
            self.backend.close(src_handle)
            src_handle = None

            total_n = k * m
            all_idx = np.arange(total_n, dtype=np.int64)
            init_acts = np.repeat(sim_cands, m)
            done_mask = np.asarray(self.backend.batch_step(roll_handle, all_idx, init_acts), dtype=np.bool_)
            steps_done = 1

            max_h = self.config.max_rollout_steps
            use_pure_core = self.config.rollout_policy_mode == "pure_core"
            eff_roll_policy = self.rollout_tiny_policy if self.rollout_tiny_policy is not None else self.policy

            # 优先走 C++17 零跨步融合滚演闭环（自动分发 0.55M Tiny-Net 或完整 8.9M 模型）
            used_fused = False
            if (
                not use_pure_core
                and not bool(np.all(done_mask))
                and (max_h is None or steps_done < int(max_h))
                and hasattr(self.backend, "rollout_fused")
            ):
                rem_ms = (deadline - time.perf_counter()) * 1000.0
                if rem_ms <= 0.0:
                    deadline_hit = True
                    used_fused = True
                    fused_res = None
                else:
                    fused_max_steps = 0 if max_h is None else max(1, int(max_h) - steps_done)
                    want_leaf = (max_h is not None) or (
                        self.config.allow_timeout_override
                        and self.config.deadline_partial_mode == "bootstrap_leaf"
                    )
                    fused_res = self.backend.rollout_fused(
                        roll_handle,
                        eff_roll_policy,
                        max_steps=fused_max_steps,
                        deadline_ms=rem_ms,
                        num_threads=self.config.num_threads,
                        return_leaf_val=want_leaf,
                    )
                    if fused_res is not None:
                        used_fused = True
                        done_mask = np.asarray(fused_res["done_mask"], dtype=np.bool_)
                        steps_done += int(fused_res["steps_run"])
                        nn_forwards += int(fused_res["nn_forwards"])
                        deadline_hit = bool(fused_res["timed_out"])

                if used_fused:
                    unfinished = np.flatnonzero(~done_mask)
                    if unfinished.size == 0 and fused_res is not None:
                        te = fused_res["terminal_eval"]
                        g_flat = np.asarray(te["graduated"], dtype=np.float64)
                        r_flat = np.asarray(te["reward"], dtype=np.float64)
                        return (
                            g_flat.reshape(k, m),
                            r_flat.reshape(k, m),
                            matched_cands,
                            steps_done,
                            nn_forwards,
                            deadline_hit,
                        )
                    if deadline_hit and (
                        (not self.config.allow_timeout_override)
                        or self.config.deadline_partial_mode == "fallback_base"
                        or steps_done < int(self.config.min_bootstrap_steps)
                    ):
                        return None, None, matched_cands, steps_done, nn_forwards, True

                    # 截断深度 H 或显式允许超时自举：合并已终局精确值 + 未终局叶节点 V(s)/P_grad(s)
                    g_flat = np.empty(total_n, dtype=np.float64)
                    r_flat = np.empty(total_n, dtype=np.float64)
                    if unfinished.size < total_n:
                        finished = np.flatnonzero(done_mask)
                        if fused_res is not None:
                            te = fused_res["terminal_eval"]
                            g_flat[finished] = np.asarray(te["graduated"], dtype=np.float64)[finished]
                            r_flat[finished] = np.asarray(te["reward"], dtype=np.float64)[finished]
                        else:
                            term = self.backend.batch_terminal_eval(roll_handle)
                            g_flat[finished] = term.graduated[finished]
                            r_flat[finished] = term.tiered_reward[finished]

                    if (
                        fused_res is not None
                        and fused_res.get("leaf_v_state") is not None
                        and fused_res.get("leaf_p_grad") is not None
                    ):
                        r_flat[unfinished] = np.asarray(fused_res["leaf_v_state"], dtype=np.float64)[unfinished]
                        g_flat[unfinished] = np.asarray(fused_res["leaf_p_grad"], dtype=np.float64)[unfinished]
                    else:
                        leaf_batch = self.backend.batch_encode_menus(roll_handle, unfinished)
                        leaf_val = self.policy.predict_state_value_batch(
                            leaf_batch.pure_rows,
                            leaf_batch.pure_offsets,
                            leaf_batch.cond_state,
                            need_probs=True,
                        )
                        nn_forwards += int(unfinished.size)
                        r_flat[unfinished] = leaf_val["v_state"].astype(np.float64)
                        g_flat[unfinished] = leaf_val["state_probs"][:, 0].astype(np.float64)

                    return (
                        g_flat.reshape(k, m),
                        r_flat.reshape(k, m),
                        matched_cands,
                        steps_done,
                        nn_forwards,
                        deadline_hit,
                    )

            step_s_est = 0.0
            while True:
                if max_h is not None and steps_done >= int(max_h):
                    break
                active = np.flatnonzero(~done_mask)
                if active.size == 0:
                    break
                if time.perf_counter() + step_s_est >= deadline:
                    deadline_hit = True
                    break

                t_step0 = time.perf_counter()
                # 先快速推过只有 1 个合法动作的局面，省去冗余编码与神经网络前向
                while active.size > 0:
                    na = self.backend.batch_num_actions(roll_handle, active)
                    trivial_mask = na <= 1
                    if not np.any(trivial_mask):
                        break
                    trivial_idx = active[trivial_mask]
                    zeros = np.zeros(trivial_idx.size, dtype=np.int64)
                    t_done = np.asarray(self.backend.batch_step(roll_handle, trivial_idx, zeros), dtype=np.bool_)
                    done_mask[trivial_idx] = t_done
                    active = np.flatnonzero(~done_mask)

                if active.size == 0:
                    break
                if time.perf_counter() + step_s_est >= deadline:
                    deadline_hit = True
                    break

                batch = self.backend.batch_encode_menus(roll_handle, active)
                if use_pure_core:
                    chosen, _ = self.policy.choose_actions_pure_core_batch(
                        batch.pure_rows,
                        batch.pure_offsets,
                        batch.joint_to_pure,
                        batch.act_offsets,
                    )
                else:
                    chosen = eff_roll_policy.choose_actions_batch(
                        batch.pure_rows,
                        batch.pure_offsets,
                        batch.cond_state,
                        batch.cond_actions,
                        batch.joint_to_pure,
                        batch.act_offsets,
                    )
                nn_forwards += int(active.size)
                step_done = np.asarray(self.backend.batch_step(roll_handle, active, chosen), dtype=np.bool_)
                done_mask[active] = step_done
                steps_done += 1
                dt_step = time.perf_counter() - t_step0
                step_s_est = dt_step if step_s_est == 0.0 else (0.5 * step_s_est + 0.5 * dt_step)

            # 终局精算或深度截断 / 截止叶节点估值
            unfinished = np.flatnonzero(~done_mask)
            if unfinished.size == 0:
                term = self.backend.batch_terminal_eval(roll_handle)
                g_flat = term.graduated
                r_flat = term.tiered_reward
            else:
                if deadline_hit and (
                    (not self.config.allow_timeout_override)
                    or self.config.deadline_partial_mode == "fallback_base"
                ):
                    return None, None, matched_cands, steps_done, nn_forwards, True
                if deadline_hit and steps_done < int(self.config.min_bootstrap_steps):
                    return None, None, matched_cands, steps_done, nn_forwards, True

                # 混合轨迹：已到 END 的取精确终局指标，未到 END 的用 V(s)/P_grad(s) 叶节点自举
                g_flat = np.empty(total_n, dtype=np.float64)
                r_flat = np.empty(total_n, dtype=np.float64)
                if unfinished.size < total_n:
                    term = self.backend.batch_terminal_eval(roll_handle)
                    finished = np.flatnonzero(done_mask)
                    g_flat[finished] = term.graduated[finished]
                    r_flat[finished] = term.tiered_reward[finished]

                leaf_batch = self.backend.batch_encode_menus(roll_handle, unfinished)
                leaf_val = self.policy.predict_state_value_batch(
                    leaf_batch.pure_rows,
                    leaf_batch.pure_offsets,
                    leaf_batch.cond_state,
                    need_probs=True,
                )
                nn_forwards += int(unfinished.size)
                r_flat[unfinished] = leaf_val["v_state"].astype(np.float64)
                g_flat[unfinished] = leaf_val["state_probs"][:, 0].astype(np.float64)

            return (
                g_flat.reshape(k, m),
                r_flat.reshape(k, m),
                matched_cands,
                steps_done,
                nn_forwards,
                deadline_hit,
            )
        finally:
            if src_handle is not None:
                self.backend.close(src_handle)
            if roll_handle is not None:
                self.backend.close(roll_handle)

    def _rollout_native_handle_to_end(
        self,
        handle: Any,
        roll_policy: Any,
        deadline: float,
    ) -> tuple[dict[str, np.ndarray] | None, int, int, bool]:
        """将单个 `NativeBatchSim` 句柄滚演至终局（优先走 C++17 融合闭环，严格受墙钟截止线约束）。"""
        rem_ms = (deadline - time.perf_counter()) * 1000.0
        if rem_ms <= 0.0:
            return None, 0, 0, True

        if hasattr(self.backend, "rollout_fused"):
            fused = self.backend.rollout_fused(
                handle,
                roll_policy,
                max_steps=0,
                deadline_ms=rem_ms,
                num_threads=self.config.num_threads,
                return_leaf_val=False,
            )
            if fused is not None:
                timed_out = bool(fused["timed_out"]) or not bool(np.all(fused["done_mask"]))
                return (
                    None if timed_out else fused["terminal_eval"],
                    int(fused["steps_run"]),
                    int(fused["nn_forwards"]),
                    timed_out,
                )

        # Fallback: Python step loop (e.g. use_fused_rollout=False)
        steps_done = 0
        nn_fwd = 0
        while True:
            if time.perf_counter() >= deadline:
                return None, steps_done, nn_fwd, True
            act = handle.active_indices()
            if act.size == 0:
                return handle.batch_terminal_eval(), steps_done, nn_fwd, False
            ac = handle.status()["act_counts"][act]
            triv = ac <= 1
            if bool(np.any(triv)):
                ti = act[triv]
                handle.batch_step(np.zeros(ti.size, dtype=np.int32), active_indices=ti)
                continue
            enc = handle.batch_encode_menus(active_indices=act)
            chosen = roll_policy.choose_actions_batch(
                enc["pure_rows"],
                enc["pure_offsets"],
                enc["cond_state"],
                enc["cond_actions"],
                enc["joint_to_pure"],
                enc["act_offsets"],
            )
            nn_fwd += int(act.size)
            handle.batch_step(chosen, active_indices=act)
            steps_done += 1

    def _decide_two_ply(
        self,
        snapshot: PublicStateSnapshot,
        actions: Sequence[Any],
        rules: Any,
        budget: ModifierBudget,
        objective_cfg: TieredObjectiveConfig,
        *,
        q: np.ndarray,
        v_state: float,
        sp: np.ndarray,
        base_idx: int,
        cands: tuple[int, ...],
        reason: str,
        t0: float,
        deadline: float,
        allow_buy_note: bool = True,
    ) -> SearchDecision:
        """选择性 F19-20 严格零透视 2-Ply CPU 搜索（与 `gpu_search.py` 数学一致 + 硬墙钟守卫）。"""
        from .native_sim import (
            EnvInspectC,
            NativeBatchSim,
            PublicSnapshotC,
            _C_DOUBLE_P,
            _C_INT32_P,
            _extract_setup_pools_and_concerto,
            _pack_belief_candidates,
            _pack_objective_config,
            _require_lib,
            _resolve_public_note_belief,
        )

        lib = _require_lib()
        cfg = self.config
        m_out = max(2, int(cfg.two_ply_m_outer))
        k2_cap = max(2, int(cfg.two_ply_k2))
        m_in = max(2, int(cfg.two_ply_m_inner))
        inner_q_gap = float(cfg.two_ply_inner_q_gap)
        crn_seed = snapshot.public_fingerprint_seed(cfg.base_seed)
        eff_roll_pol = self.rollout_tiny_policy if self.rollout_tiny_policy is not None else self.policy

        inner_zgate = ZGateConfig(
            z_g_thresh=1.5,
            min_dg=0.06,
            z_r_thresh=2.0,
            min_dr=2.5,
            min_dg_for_r_override=-1e-6,
            se_g_floor=0.04,
            se_r_floor=1.0,
            require_stage2_nonneg=False,
        )

        packed_setup = _extract_setup_pools_and_concerto(snapshot.setup, rules)
        obj_c = _pack_objective_config(
            objective_cfg,
            enforce_score_gate=bool(getattr(self.backend, "enforce_score_gate", False)),
        )
        strict_live = bool(getattr(self.backend, "strict_live_events", True))
        root_cand_arr = None
        root_w_arr = None
        root_proc_arr = None
        if snapshot.note_history:
            rb = _resolve_public_note_belief(
                packed_setup["drop_ids"], packed_setup["preferred_ids"], tuple(snapshot.note_history)
            )
            root_cand_arr, root_w_arr, root_proc_arr = _pack_belief_candidates(rb)
        root_battles = _count_battles_before_node(int(snapshot.core.node))

        def _spawn_inner_from_pub(pub_snap: PublicSnapshotC, use_root_bel: bool, in_seed: int) -> NativeBatchSim:
            p_D = packed_setup["pool_D"]
            p_C = packed_setup["pool_C"]
            p_N = packed_setup["pool_N"]
            c_arr = root_cand_arr if use_root_bel else None
            w_arr = root_w_arr if use_root_bel else None
            pr_arr = root_proc_arr if use_root_bel else None
            n_cand = 0 if (w_arr is None or c_arr is None) else len(w_arr)
            h_ptr = lib.stella_sim_spawn_from_public(
                ctypes.byref(pub_snap),
                len(p_D), p_D.ctypes.data_as(_C_INT32_P) if len(p_D) else None,
                len(p_C), p_C.ctypes.data_as(_C_INT32_P) if len(p_C) else None,
                len(p_N), p_N.ctypes.data_as(_C_INT32_P) if len(p_N) else None,
                packed_setup["g_count"],
                packed_setup["group_tier_offsets"].ctypes.data_as(_C_INT32_P),
                packed_setup["tier_req_offsets"].ctypes.data_as(_C_INT32_P),
                packed_setup["req_note_idx"].ctypes.data_as(_C_INT32_P),
                packed_setup["req_cnt"].ctypes.data_as(_C_INT32_P),
                packed_setup["tier_scores"].ctypes.data_as(_C_INT32_P),
                ctypes.byref(obj_c),
                int(budget.pot_budget),
                int(budget.note_budget),
                n_cand,
                c_arr.ctypes.data_as(_C_INT32_P) if n_cand > 0 else None,
                w_arr.ctypes.data_as(_C_DOUBLE_P) if n_cand > 0 else None,
                len(pr_arr) if (n_cand > 0 and pr_arr is not None) else 0,
                pr_arr.ctypes.data_as(_C_INT32_P) if (n_cand > 0 and pr_arr is not None and len(pr_arr) > 0) else None,
                int(m_in),
                ctypes.c_uint64(int(in_seed) & 0xFFFFFFFFFFFFFFFF),
            )
            if not h_ptr:
                raise RuntimeError("stella_sim_spawn_from_public returned NULL for inner 2-ply child")
            if not strict_live:
                lib.stella_sim_set_strict_live_events(ctypes.c_void_p(h_ptr), 0)
            if not allow_buy_note:
                lib.stella_sim_set_allow_buy_note(ctypes.c_void_p(h_ptr), 0)
            return NativeBatchSim(h_ptr, lib, int(m_in))

        if time.perf_counter() >= deadline:
            return SearchDecision(
                action_index=base_idx, base_action_index=base_idx,
                override_applied=False, search_triggered=True, trigger_reason=reason,
                q_values=q, v_state=v_state, state_probs=sp, candidate_indices=cands,
                stage1_particles=0, stage2_particles=0, rollout_steps=0, nn_forwards=1,
                deadline_hit=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                actual_backend="base_policy", fallback_reason="deadline_before_two_ply",
            )

        src_handle = self._spawn_backend_batch(snapshot, budget, objective_cfg, m_out, crn_seed, allow_buy_note)
        backend_tag = self._resolve_rollout_backend_tag(eff_roll_pol, two_ply=True)
        roll_outer = None
        total_steps = 0
        total_fwd = 1
        deadline_hit = False
        try:
            caller_cands = [actions[idx] for idx in cands]
            sim_idx_arr = np.asarray(self.backend.resolve_root_action_indices(src_handle, caller_cands), dtype=np.int64)
            if sim_idx_arr.size < 2 or int(sim_idx_arr[0]) < 0:
                return SearchDecision(
                    action_index=base_idx, base_action_index=base_idx,
                    override_applied=False, search_triggered=True, trigger_reason=reason,
                    q_values=q, v_state=v_state, state_probs=sp, candidate_indices=cands,
                    stage1_particles=0, stage2_particles=0, rollout_steps=0, nn_forwards=1,
                    deadline_hit=False, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    actual_backend="base_policy", fallback_reason="two_ply_action_mismatch",
                )
            valid_pairs = [(int(c), int(s)) for c, s in zip(cands, sim_idx_arr) if int(s) >= 0]
            if len(valid_pairs) < 2:
                return SearchDecision(
                    action_index=base_idx, base_action_index=base_idx,
                    override_applied=False, search_triggered=True, trigger_reason=reason,
                    q_values=q, v_state=v_state, state_probs=sp, candidate_indices=cands,
                    stage1_particles=0, stage2_particles=0, rollout_steps=0, nn_forwards=1,
                    deadline_hit=False, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            matched_cands = tuple(c for c, _ in valid_pairs)
            sim_cands = np.asarray([s for _, s in valid_pairs], dtype=np.int32)
            k1 = len(matched_cands)

            # Ply 1: CRN clone K1 x M_outer and step root candidates
            roll_outer = src_handle.clone_batch(k1)
            src_handle.close()
            src_handle = None

            roll_outer.batch_step(
                np.repeat(sim_cands, m_out),
                active_indices=np.arange(k1 * m_out, dtype=np.int32),
            )
            total_steps += 1

            # Drain trivial 1-action children before Ply 2
            while True:
                active_outer = roll_outer.active_indices()
                if active_outer.size == 0:
                    break
                ac = roll_outer.status()["act_counts"][active_outer]
                triv_mask = ac <= 1
                if not bool(np.any(triv_mask)):
                    break
                ti = active_outer[triv_mask]
                roll_outer.batch_step(np.zeros(ti.size, dtype=np.int32), active_indices=ti)

            # Ply 2: Score active children -> prioritized zero-clairvoyance inner searches
            if active_outer.size > 0:
                if time.perf_counter() >= deadline:
                    deadline_hit = True
                else:
                    enc_c = roll_outer.batch_encode_menus(active_indices=active_outer)
                    pred_c = self.backend.score_menus_batch(
                        eff_roll_pol,
                        enc_c,
                        rollout_only=False,
                        num_threads=cfg.num_threads,
                    )
                    total_fwd += int(active_outer.size)
                    q_c_all = pred_c["q"]
                    ao_c = enc_c["act_offsets"]
                    ca_c_all = enc_c["cond_actions"]

                    chosen_a2 = np.empty(active_outer.size, dtype=np.int32)
                    # Prioritized inner jobs: (prio_key, pos, env_idx, pub_copy, c_cands)
                    inner_queue: list[tuple[tuple[int, float], int, int, PublicSnapshotC, tuple[int, ...]]] = []
                    ins = EnvInspectC()
                    for pos, env_idx in enumerate(active_outer):
                        a0 = int(ao_c[pos])
                        a1 = int(ao_c[pos + 1])
                        q_j = q_c_all[a0:a1]
                        ca_j = ca_c_all[a0:a1]

                        rc = lib.stella_sim_inspect_env(
                            ctypes.c_void_p(roll_outer._handle), int(env_idx), ctypes.byref(ins)
                        )
                        if rc != 0:
                            chosen_a2[pos] = int(np.argmax(q_j))
                            continue

                        dist_j = _distinct_order_from_inspect(ins, q_j)
                        a2_base = dist_j[0] if dist_j else int(np.argmax(q_j))
                        chosen_a2[pos] = a2_base

                        # Strictly NO-EVENT at inner ply-2 nodes!
                        if len(dist_j) < 2 or int(ins.pub.phase) not in _ALLOWED_INNER_PHASE_IDS:
                            continue

                        lv0_in_non_base: list[int] = []
                        if self._force_include_lv0_must6_enabled():
                            lv0_set = set(_find_lv0_must6_from_inspect(ins, snapshot.original_pools))
                            lv0_in_non_base = [int(i) for i in dist_j[1:] if i in lv0_set]

                        q_gap_j = float(q_j[dist_j[0]] - q_j[dist_j[1]])
                        fatal_j = ca_j.shape[1] > 77 and bool((ca_j[:, 77] > 0.5).any())
                        reroll_close_j = False
                        if int(ins.pub.phase) == 5:  # PHASE_PAGE
                            for cand_i in dist_j[1:]:
                                if int(ins.actions[cand_i * 5 + 0]) == 1 and (float(q_j[a2_base]) - float(q_j[cand_i])) <= 0.35:
                                    reroll_close_j = True
                                    break

                        if not (lv0_in_non_base or q_gap_j <= inner_q_gap or fatal_j or reroll_close_j):
                            continue

                        c_cands = [a2_base]
                        base_qj = float(q_j[a2_base])
                        for cand_i in dist_j[1:]:
                            if (base_qj - float(q_j[cand_i])) > 0.80:
                                continue
                            c_cands.append(int(cand_i))
                            if len(c_cands) >= k2_cap:
                                break
                        for lv0_i in lv0_in_non_base:
                            if lv0_i not in c_cands:
                                c_cands.append(int(lv0_i))
                        if len(c_cands) < 2:
                            continue

                        pub_copy = PublicSnapshotC()
                        ctypes.memmove(ctypes.byref(pub_copy), ctypes.byref(ins.pub), ctypes.sizeof(PublicSnapshotC))
                        prio = (0 if lv0_in_non_base else (1 if fatal_j else 2), q_gap_j)
                        inner_queue.append((prio, pos, int(env_idx), pub_copy, tuple(c_cands)))

                    # Execute highest-leverage inner searches first while reserving wall-clock margin for outer rollout
                    inner_queue.sort(key=lambda item: item[0])
                    outer_reserve_s = max(0.015, min(0.080, 0.25 * float(cfg.budget_ms) / 1000.0))
                    inner_deadline = deadline - outer_reserve_s

                    for _, pos, env_idx, pub_copy, c_cands in inner_queue:
                        if time.perf_counter() >= inner_deadline:
                            break
                        c_battles = _count_battles_before_node(int(pub_copy.node))
                        use_root_bel = (c_battles == root_battles) and (root_w_arr is not None)
                        in_seed = _independent_inner_seed(crn_seed, env_idx, pub_copy)
                        h_in_src = None
                        h_in = None
                        try:
                            h_in_src = _spawn_inner_from_pub(pub_copy, use_root_bel, in_seed)
                            k2_j = len(c_cands)
                            h_in = h_in_src.clone_batch(k2_j)
                            h_in_src.close()
                            h_in_src = None

                            h_in.batch_step(
                                np.repeat(np.asarray(c_cands, dtype=np.int32), m_in),
                                active_indices=np.arange(k2_j * m_in, dtype=np.int32),
                            )
                            te_in, in_steps, in_fwd, in_to = self._rollout_native_handle_to_end(
                                h_in, eff_roll_pol, inner_deadline
                            )
                            total_steps += 1 + in_steps
                            total_fwd += in_fwd
                            if (not in_to) and te_in is not None:
                                g_in = np.asarray(te_in["graduated"], dtype=np.float64).reshape(k2_j, m_in)
                                r_in = np.asarray(te_in["reward"], dtype=np.float64).reshape(k2_j, m_in)
                                ovr_in, best_k_in, _, _ = evaluate_paired_candidates(g_in, r_in, c_cands, inner_zgate)
                                if ovr_in:
                                    chosen_a2[pos] = int(c_cands[best_k_in])
                        finally:
                            if h_in_src is not None:
                                h_in_src.close()
                            if h_in is not None:
                                h_in.close()

                    roll_outer.batch_step(chosen_a2, active_indices=active_outer)
                    total_steps += 1

            # Outer completion from ply-2 post-state to F20 END
            te_out = None
            if not deadline_hit:
                if roll_outer.active_indices().size == 0:
                    te_out = roll_outer.batch_terminal_eval()
                else:
                    te_out, out_steps, out_fwd, out_to = self._rollout_native_handle_to_end(
                        roll_outer, eff_roll_pol, deadline
                    )
                    total_steps += out_steps
                    total_fwd += out_fwd
                    if out_to or te_out is None:
                        deadline_hit = True

            # Strictly honor allow_timeout_override=False on wall-clock timeout
            if deadline_hit or te_out is None:
                return SearchDecision(
                    action_index=base_idx, base_action_index=base_idx,
                    override_applied=False, search_triggered=True, trigger_reason=reason,
                    q_values=q, v_state=v_state, state_probs=sp, candidate_indices=matched_cands,
                    stage1_particles=m_out, stage2_particles=m_in,
                    rollout_steps=total_steps, nn_forwards=total_fwd,
                    deadline_hit=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )

            g_out = np.asarray(te_out["graduated"], dtype=np.float64).reshape(k1, m_out)
            r_out = np.asarray(te_out["reward"], dtype=np.float64).reshape(k1, m_out)
            root_zgate = replace(cfg.zgate, require_stage2_nonneg=False)
            ovr_r, best_k_r, z_r, stats_r = evaluate_paired_candidates(g_out, r_out, matched_cands, root_zgate)
            chosen_idx = matched_cands[best_k_r] if ovr_r else base_idx
            return SearchDecision(
                action_index=int(chosen_idx), base_action_index=base_idx,
                override_applied=bool(ovr_r), search_triggered=True, trigger_reason=reason,
                q_values=q, v_state=v_state, state_probs=sp, candidate_indices=matched_cands,
                stage1_particles=m_out, stage2_particles=m_in,
                rollout_steps=total_steps, nn_forwards=total_fwd,
                deadline_hit=False, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                challenger_stats=stats_r, chosen_z=float(z_r if ovr_r else 0.0),
                actual_backend=backend_tag,
            )
        finally:
            if src_handle is not None:
                src_handle.close()
            if roll_outer is not None:
                roll_outer.close()

    def decide(
        self,
        snapshot: PublicStateSnapshot,
        actions: Sequence[Any],
        rules: Any,
        budget: ModifierBudget,
        objective_cfg: TieredObjectiveConfig = DEFAULT_UNIVERSAL_OBJECTIVE,
        *,
        feat: Mapping[str, np.ndarray] | None = None,
        use_fast_cpp_encode: bool = True,
        allow_buy_note: bool | None = None,
    ) -> SearchDecision:
        """执行单步在线 Z-Gated 搜索决策（保证在 `budget_ms` 内返回，且严禁泄漏任何隐藏状态）。"""
        t0 = time.perf_counter()
        deadline = t0 + max(1.0, float(self.config.budget_ms) - float(self.config.safety_margin_ms)) / 1000.0
        actions = tuple(actions)
        eff_allow_buy_note = self.config.allow_buy_note if allow_buy_note is None else bool(allow_buy_note)

        if feat is None:
            view = SimpleNamespace(
                core=snapshot.core,
                notes=snapshot.notes,
                setup=snapshot.setup,
                goods=snapshot.goods,
                event_option_cnt=snapshot.event_option_cnt,
            )
            feat = encode_joint_menu(view, actions, rules, budget, use_fast_cpp=use_fast_cpp_encode)

        pred = self.policy.predict_encoded(feat)
        q = pred["q"]
        v_state = float(pred["v_state"])
        sp = pred["state_probs"]
        p_grad = float(sp[0])
        base_idx = self._base_pick(q, str(snapshot.core.phase))

        distinct_order = self._distinct_ordered_indices(snapshot, actions, q, base_idx)

        f20_fallback_reason = ""
        # 可选 F20 低币无补货零泄漏精确 Expectimax 快速路径（默认关闭，保持向后兼容）
        if (
            self.config.use_f20_exact
            and str(snapshot.core.phase) == "SHOP"
            and int(snapshot.core.shopOrdinal) == 4
            and int(snapshot.core.restocks) == 0
            and str(snapshot.core.shopReturnPhase) == "END"
            and len(distinct_order) >= 2
        ):
            from .f20_exact import solve_f20_exact

            ex = solve_f20_exact(
                snapshot,
                actions,
                rules,
                budget,
                objective_cfg,
                enforce_score_gate=bool(getattr(self.backend, "enforce_score_gate", False)),
                allow_buy_note=eff_allow_buy_note,
            )
            if ex.solved and 0 <= ex.best_action_index < len(actions):
                best_i = int(ex.best_action_index)
                base_r = float(ex.q_reward[base_idx])
                best_r = float(ex.q_reward[best_i])
                base_g = float(ex.p_grad[base_idx])
                best_g = float(ex.p_grad[best_i])
                # 仅在精确期望严格优于基础动作时执行覆写（避免浮点平局抖动）
                improved = (best_r > base_r + 1e-9) or (
                    abs(best_r - base_r) <= 1e-9 and best_g > base_g + 1e-9
                )
                chosen_i = best_i if improved else base_idx
                return SearchDecision(
                    action_index=chosen_i,
                    base_action_index=base_idx,
                    override_applied=(chosen_i != base_idx),
                    search_triggered=True,
                    trigger_reason=f"f20_exact:{ex.exact_mode}",
                    q_values=q,
                    v_state=v_state,
                    state_probs=sp,
                    candidate_indices=tuple(distinct_order),
                    stage1_particles=0,
                    stage2_particles=0,
                    rollout_steps=0,
                    nn_forwards=1,
                    deadline_hit=False,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    chosen_z=float("inf") if chosen_i != base_idx else 0.0,
                    actual_backend="f20_exact",
                )
            f20_fallback_reason = f"f20_exact:{getattr(ex, 'reason', 'unsolved')}"

        lv0_must6_indices = (
            _find_lv0_must6_action_indices(snapshot, actions)
            if self._force_include_lv0_must6_enabled()
            else ()
        )
        triggered, reason = self._check_trigger(
            snapshot,
            actions,
            feat,
            q,
            p_grad,
            distinct_order,
            lv0_must6_indices=lv0_must6_indices,
        )
        if not triggered:
            return SearchDecision(
                action_index=base_idx,
                base_action_index=base_idx,
                override_applied=False,
                search_triggered=False,
                trigger_reason=reason,
                q_values=q,
                v_state=v_state,
                state_probs=sp,
                candidate_indices=(base_idx,),
                stage1_particles=0,
                stage2_particles=0,
                rollout_steps=0,
                nn_forwards=1,
                deadline_hit=False,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                actual_backend="base_policy",
                fallback_reason=f20_fallback_reason or reason,
            )

        eff_top_k, m1, m2 = self._resolve_floor_budget(int(snapshot.core.floor))
        cands = self._select_candidates(
            q,
            distinct_order,
            top_k=eff_top_k,
            forced_indices=lv0_must6_indices,
        )
        if len(cands) <= 1:
            return SearchDecision(
                action_index=base_idx,
                base_action_index=base_idx,
                override_applied=False,
                search_triggered=False,
                trigger_reason="single_candidate_after_prune",
                q_values=q,
                v_state=v_state,
                state_probs=sp,
                candidate_indices=cands,
                stage1_particles=0,
                stage2_particles=0,
                rollout_steps=0,
                nn_forwards=1,
                deadline_hit=False,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 选择性 F19-20 零透视 2-Ply 分支（仅在启用且满足楼层门槛 + NativeRolloutBackend 时激活）
        if (
            self.config.two_ply_enabled
            and int(snapshot.core.floor) >= int(self.config.two_ply_min_floor)
            and isinstance(self.backend, NativeRolloutBackend)
        ):
            try:
                return self._decide_two_ply(
                    snapshot,
                    actions,
                    rules,
                    budget,
                    objective_cfg,
                    q=q,
                    v_state=v_state,
                    sp=sp,
                    base_idx=base_idx,
                    cands=cands,
                    reason=reason,
                    t0=t0,
                    deadline=deadline,
                    allow_buy_note=eff_allow_buy_note,
                )
            except RuntimeError as exc:
                return SearchDecision(
                    action_index=base_idx,
                    base_action_index=base_idx,
                    override_applied=False,
                    search_triggered=True,
                    trigger_reason=reason,
                    q_values=q,
                    v_state=v_state,
                    state_probs=sp,
                    candidate_indices=cands,
                    stage1_particles=0,
                    stage2_particles=0,
                    rollout_steps=0,
                    nn_forwards=1,
                    deadline_hit=False,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    actual_backend="base_policy",
                    fallback_reason=f"native_runtime_error:{exc}",
                )

        eff_roll_pol = self.rollout_tiny_policy if self.rollout_tiny_policy is not None else self.policy
        rollout_backend_tag = self._resolve_rollout_backend_tag(eff_roll_pol, two_ply=False)
        crn_seed = snapshot.public_fingerprint_seed(self.config.base_seed)
        try:
            g1, r1, cands, steps1, fwd1, hit1 = self._rollout_candidates(
                snapshot,
                actions,
                budget,
                objective_cfg,
                cands,
                m1,
                crn_seed,
                deadline,
                allow_buy_note=eff_allow_buy_note,
            )
        except RuntimeError as exc:
            return SearchDecision(
                action_index=base_idx,
                base_action_index=base_idx,
                override_applied=False,
                search_triggered=True,
                trigger_reason=reason,
                q_values=q,
                v_state=v_state,
                state_probs=sp,
                candidate_indices=cands,
                stage1_particles=0,
                stage2_particles=0,
                rollout_steps=0,
                nn_forwards=1,
                deadline_hit=False,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                actual_backend="base_policy",
                fallback_reason=f"native_runtime_error:{exc}",
            )
        total_steps = steps1
        total_fwd = 1 + fwd1

        if g1 is None or r1 is None:
            return SearchDecision(
                action_index=base_idx,
                base_action_index=base_idx,
                override_applied=False,
                search_triggered=True,
                trigger_reason=reason,
                q_values=q,
                v_state=v_state,
                state_probs=sp,
                candidate_indices=cands,
                stage1_particles=0,
                stage2_particles=0,
                rollout_steps=total_steps,
                nn_forwards=total_fwd,
                deadline_hit=bool(hit1),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                actual_backend="base_policy",
                fallback_reason="deadline_hit_stage1" if hit1 else (f20_fallback_reason or "rollout_aborted_stage1"),
            )

        ovr1, best_k1, z1, stats1 = evaluate_paired_candidates(g1, r1, cands, self.config.zgate)

        # 单阶段固定粒子数模式
        if not self.config.two_stage or int(m2) <= 0:
            chosen_idx = cands[best_k1] if ovr1 else base_idx
            return SearchDecision(
                action_index=int(chosen_idx),
                base_action_index=base_idx,
                override_applied=bool(ovr1),
                search_triggered=True,
                trigger_reason=reason,
                q_values=q,
                v_state=v_state,
                state_probs=sp,
                candidate_indices=cands,
                stage1_particles=m1,
                stage2_particles=0,
                rollout_steps=total_steps,
                nn_forwards=total_fwd,
                deadline_hit=hit1,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                challenger_stats=stats1,
                chosen_z=float(z1 if ovr1 else 0.0),
                actual_backend=rollout_backend_tag,
                fallback_reason=f20_fallback_reason,
            )

        # 两阶段 CRN：检查 Stage 1 是否有挑战者通过初筛
        screened = [
            (ci + 1, st)
            for ci, st in enumerate(stats1)
            if st.passes_screen
        ]
        if not screened:
            return SearchDecision(
                action_index=base_idx,
                base_action_index=base_idx,
                override_applied=False,
                search_triggered=True,
                trigger_reason=reason,
                q_values=q,
                v_state=v_state,
                state_probs=sp,
                candidate_indices=cands,
                stage1_particles=m1,
                stage2_particles=0,
                rollout_steps=total_steps,
                nn_forwards=total_fwd,
                deadline_hit=hit1,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                challenger_stats=stats1,
                chosen_z=0.0,
                actual_backend=rollout_backend_tag,
                fallback_reason=f20_fallback_reason,
            )

        # 仅保留 {greedy, 最强初筛挑战者} 进入 Stage 2，把粒子预算集中在 2-way 决胜上
        best_screen_k, _ = max(screened, key=lambda pair: (pair[1].mean_dg, pair[1].mean_dr))
        pair_cands = (cands[0], cands[best_screen_k])
        try:
            g2, r2, pair_cands, steps2, fwd2, hit2 = self._rollout_candidates(
                snapshot,
                actions,
                budget,
                objective_cfg,
                pair_cands,
                m2,
                crn_seed + m1,
                deadline,
                allow_buy_note=eff_allow_buy_note,
            )
        except RuntimeError as exc:
            return SearchDecision(
                action_index=base_idx,
                base_action_index=base_idx,
                override_applied=False,
                search_triggered=True,
                trigger_reason=reason,
                q_values=q,
                v_state=v_state,
                state_probs=sp,
                candidate_indices=cands,
                stage1_particles=m1,
                stage2_particles=0,
                rollout_steps=total_steps,
                nn_forwards=total_fwd,
                deadline_hit=False,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                challenger_stats=stats1,
                chosen_z=0.0,
                actual_backend="base_policy",
                fallback_reason=f"native_runtime_error:{exc}",
            )
        total_steps += steps2
        total_fwd += fwd2

        if g2 is None or r2 is None:
            if self.config.allow_stage1_override_on_timeout and ovr1:
                chosen_idx = cands[best_k1]
                return SearchDecision(
                    action_index=int(chosen_idx),
                    base_action_index=base_idx,
                    override_applied=True,
                    search_triggered=True,
                    trigger_reason=reason,
                    q_values=q,
                    v_state=v_state,
                    state_probs=sp,
                    candidate_indices=cands,
                    stage1_particles=m1,
                    stage2_particles=0,
                    rollout_steps=total_steps,
                    nn_forwards=total_fwd,
                    deadline_hit=True,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    challenger_stats=stats1,
                    chosen_z=float(z1),
                    actual_backend=rollout_backend_tag,
                    fallback_reason="deadline_hit_stage2_stage1_override",
                )
            return SearchDecision(
                action_index=base_idx,
                base_action_index=base_idx,
                override_applied=False,
                search_triggered=True,
                trigger_reason=reason,
                q_values=q,
                v_state=v_state,
                state_probs=sp,
                candidate_indices=cands,
                stage1_particles=m1,
                stage2_particles=0,
                rollout_steps=total_steps,
                nn_forwards=total_fwd,
                deadline_hit=True,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                challenger_stats=stats1,
                chosen_z=0.0,
                actual_backend="base_policy",
                fallback_reason="deadline_hit_stage2",
            )

        # 合并 Stage 1 + Stage 2 的独立配对 CRN 样本做最终显著性检验
        g_pair = np.concatenate((g1[[0, best_screen_k], :], g2), axis=1)
        r_pair = np.concatenate((r1[[0, best_screen_k], :], r2), axis=1)
        ovr_final, best_k_final, z_final, stats_final = evaluate_paired_candidates(
            g_pair, r_pair, pair_cands, self.config.zgate
        )

        # 防赢家诅咒：要求 Stage 2 独立样本本身也不劣于基础动作
        if ovr_final and self.config.zgate.require_stage2_nonneg:
            s2_dg = float((g2[1] - g2[0]).mean())
            s2_dr = float((r2[1] - r2[0]).mean())
            if s2_dg < -1e-6 or (abs(s2_dg) <= 1e-6 and s2_dr <= 0.0):
                ovr_final = False
                best_k_final = 0
                z_final = 0.0

        chosen_idx = pair_cands[best_k_final] if ovr_final else base_idx
        return SearchDecision(
            action_index=int(chosen_idx),
            base_action_index=base_idx,
            override_applied=bool(ovr_final),
            search_triggered=True,
            trigger_reason=reason,
            q_values=q,
            v_state=v_state,
            state_probs=sp,
            candidate_indices=pair_cands,
            stage1_particles=m1,
            stage2_particles=m2,
            rollout_steps=total_steps,
            nn_forwards=total_fwd,
            deadline_hit=bool(hit1 or hit2),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            challenger_stats=stats_final,
            chosen_z=float(z_final if ovr_final else 0.0),
            actual_backend=rollout_backend_tag,
            fallback_reason=f20_fallback_reason,
        )


SEARCH_PRESETS: tuple[str, ...] = (
    "f18_20_hybrid_500ms",
    "f19_20_hybrid_500ms",
    "afk_f19_20_2000ms",
    "v4_tiny_500ms",
    "v4_tiny_2ply_500ms",
    "v4_tiny_2ply_afk_2000ms",
)


def make_search_preset(
    name: str,
    *,
    budget_ms: float | None = None,
    safety_margin_ms: float | None = None,
    num_threads: int = 4,
    max_rollout_steps: int | None = None,
    base_seed: int = 20261208,
    use_f20_exact: bool | None = None,
    allow_buy_note: bool = True,
) -> OnlineSearchConfig:
    """构造经验证的命名在线搜索预设（严格零泄漏 + 精确终局 + Lv0 Must6 强保 + 无 EVENT 浪费）。

    可用预设：
    - `f18_20_hybrid_500ms`: F18-19 走 `K=2, M=16+16`，F20 走 `K<=3, M=16+32`，500 ms 硬截止；
    - `f19_20_hybrid_500ms`: F19-20 终局高杠杆档（F19 `K=2, M=16+16`；F20 `K<=3, M=16+32`），500 ms 硬截止；
    - `afk_f19_20_2000ms`: 挂机长预算 F19-20 精搜档（F19 `K=3, M=32+32`；F20 `K=3, M=32+64`），2000 ms 硬截止；
    - `v4_tiny_500ms`: 配合 0.55M Tiny-Net 的 F19-20 高粒子档（F19 `K<=3, M=32+64`；F20 `K<=3, M=32+96`），500 ms 硬截止 + 默认 `use_f20_exact=True`；
    - `v4_tiny_2ply_500ms`: 配合 0.55M Tiny-Net 的 F19-20 零透视 2-Ply 档（`K1=3, M_outer=24, K2=2, M_inner=12`），500 ms 硬截止 + `use_f20_exact=True`；
    - `v4_tiny_2ply_afk_2000ms`: 挂机长预算 F19-20 零透视 2-Ply 精搜档（`K1=3, M_outer=32, K2=2, M_inner=16`），2000 ms 硬截止 + `use_f20_exact=True`。
    """
    key = str(name).strip().lower()
    if key not in SEARCH_PRESETS:
        raise ValueError(f"Unknown search preset={name!r}; expected one of {SEARCH_PRESETS}")

    eff_f20_exact = key.startswith("v4_tiny") if use_f20_exact is None else bool(use_f20_exact)

    zgate = ZGateConfig(
        stage1_z_g=1.0,
        stage1_min_dg=0.06,
        stage1_z_r=1.5,
        stage1_min_dr=2.0,
        z_g_thresh=1.65,
        min_dg=0.06,
        z_r_thresh=2.0,
        min_dr=2.5,
        min_dg_for_r_override=-1e-6,
        se_g_floor=0.04,
        se_r_floor=1.0,
        require_stage2_nonneg=True,
    )

    if key == "v4_tiny_500ms":
        schedule = (
            (19, 19, 3, 32, 64),
            (20, 20, 3, 32, 96),
        )
        eff_budget = 500.0 if budget_ms is None else float(budget_ms)
        eff_margin = 25.0 if safety_margin_ms is None else float(safety_margin_ms)
        q_gaps = {
            "PAGE": 0.42,
            "SHOP": 0.20,
            "ENHANCE_PAGE": 0.80,
        }
        return OnlineSearchConfig(
            top_k=3,
            max_candidate_q_gap=0.8,
            rollout_particles=32,
            two_stage=True,
            confirm_particles=64,
            floor_schedule=schedule,
            max_rollout_steps=max_rollout_steps,
            rollout_policy_mode="joint_fast",
            budget_ms=eff_budget,
            safety_margin_ms=eff_margin,
            deadline_partial_mode="fallback_base",
            allow_timeout_override=False,
            num_threads=int(num_threads),
            base_seed=int(base_seed),
            force_include_lv0_must6=True,
            use_f20_exact=eff_f20_exact,
            allow_buy_note=bool(allow_buy_note),
            two_ply_enabled=False,
            trigger=SearchTriggerConfig(
                enabled_phases=("PAGE", "ENHANCE_PAGE", "SHOP"),
                min_floor=19,
                max_floor=20,
                max_q_gap=0.42,
                max_q_gap_by_phase=q_gaps,
                force_include_lv0_must6=True,
                trigger_on_fatal_slot=True,
                trigger_on_late_reroll=False,
                trigger_on_shop_buy_note=False,
            ),
            zgate=zgate,
        )

    if key in ("v4_tiny_2ply_500ms", "v4_tiny_2ply_afk_2000ms"):
        is_afk = key == "v4_tiny_2ply_afk_2000ms"
        m_out = 32 if is_afk else 24
        m_in = 16 if is_afk else 12
        eff_budget = (2000.0 if is_afk else 500.0) if budget_ms is None else float(budget_ms)
        eff_margin = (40.0 if is_afk else 25.0) if safety_margin_ms is None else float(safety_margin_ms)
        q_gaps = (
            {"PAGE": 0.40, "SHOP": 0.20, "ENHANCE_PAGE": 0.80}
            if is_afk
            else {"PAGE": 0.35, "SHOP": 0.18, "ENHANCE_PAGE": 0.70}
        )
        two_ply_zgate = ZGateConfig(
            stage1_z_g=1.0,
            stage1_min_dg=0.05,
            stage1_z_r=1.5,
            stage1_min_dr=2.0,
            z_g_thresh=1.55,
            min_dg=0.055,
            z_r_thresh=2.0,
            min_dr=2.5,
            min_dg_for_r_override=-1e-6,
            se_g_floor=0.035,
            se_r_floor=1.0,
            require_stage2_nonneg=False,
        )
        return OnlineSearchConfig(
            top_k=3,
            max_candidate_q_gap=0.80,
            rollout_particles=m_out,
            two_stage=False,
            confirm_particles=0,
            floor_schedule=None,
            max_rollout_steps=max_rollout_steps,
            rollout_policy_mode="joint_fast",
            budget_ms=eff_budget,
            safety_margin_ms=eff_margin,
            deadline_partial_mode="fallback_base",
            allow_timeout_override=False,
            num_threads=int(num_threads),
            base_seed=int(base_seed),
            force_include_lv0_must6=True,
            use_f20_exact=eff_f20_exact,
            allow_buy_note=bool(allow_buy_note),
            two_ply_enabled=True,
            two_ply_min_floor=19,
            two_ply_m_outer=m_out,
            two_ply_k2=2,
            two_ply_m_inner=m_in,
            two_ply_inner_q_gap=0.22,
            trigger=SearchTriggerConfig(
                enabled_phases=("PAGE", "ENHANCE_PAGE", "SHOP"),
                min_floor=19,
                max_floor=20,
                max_q_gap=0.35 if not is_afk else 0.40,
                max_q_gap_by_phase=q_gaps,
                force_include_lv0_must6=True,
                trigger_on_fatal_slot=True,
                trigger_on_late_reroll=False,
                trigger_on_shop_buy_note=False,
            ),
            zgate=two_ply_zgate,
        )

    if key == "afk_f19_20_2000ms":
        min_floor = 19
        schedule = (
            (19, 19, 3, 32, 32),
            (20, 20, 3, 32, 64),
        )
        eff_budget = 2000.0 if budget_ms is None else float(budget_ms)
        eff_margin = 40.0 if safety_margin_ms is None else float(safety_margin_ms)
        q_gaps = {
            "PAGE": 0.45,
            "SHOP": 0.22,
            "ENHANCE_PAGE": 0.85,
        }
        return OnlineSearchConfig(
            top_k=3,
            max_candidate_q_gap=1.0,
            rollout_particles=32,
            two_stage=True,
            confirm_particles=32,
            floor_schedule=schedule,
            max_rollout_steps=max_rollout_steps,
            rollout_policy_mode="joint_fast",
            budget_ms=eff_budget,
            safety_margin_ms=eff_margin,
            deadline_partial_mode="fallback_base",
            allow_timeout_override=False,
            num_threads=int(num_threads),
            base_seed=int(base_seed),
            force_include_lv0_must6=True,
            use_f20_exact=eff_f20_exact,
            allow_buy_note=bool(allow_buy_note),
            trigger=SearchTriggerConfig(
                enabled_phases=("PAGE", "ENHANCE_PAGE", "SHOP"),
                min_floor=min_floor,
                max_floor=20,
                max_q_gap=0.45,
                max_q_gap_by_phase=q_gaps,
                force_include_lv0_must6=True,
                trigger_on_fatal_slot=True,
                trigger_on_late_reroll=False,
                trigger_on_shop_buy_note=False,
            ),
            zgate=zgate,
        )

    surgical_q_gaps = {
        "PAGE": 0.40,
        "SHOP": 0.18,
        "EVENT": 0.35,
        "ENHANCE_PAGE": 0.80,
    }
    eff_budget = 500.0 if budget_ms is None else float(budget_ms)
    eff_margin = 30.0 if safety_margin_ms is None else float(safety_margin_ms)
    if key == "f18_20_hybrid_500ms":
        min_floor = 18
        schedule = (
            (18, 19, 2, 16, 16),
            (20, 20, 3, 16, 32),
        )
    else:
        min_floor = 19
        schedule = (
            (19, 19, 2, 16, 16),
            (20, 20, 3, 16, 32),
        )

    return OnlineSearchConfig(
        top_k=2,
        max_candidate_q_gap=0.5,
        rollout_particles=16,
        two_stage=True,
        confirm_particles=16,
        floor_schedule=schedule,
        max_rollout_steps=max_rollout_steps,
        rollout_policy_mode="joint_fast",
        budget_ms=eff_budget,
        safety_margin_ms=eff_margin,
        deadline_partial_mode="fallback_base",
        allow_timeout_override=False,
        num_threads=int(num_threads),
        base_seed=int(base_seed),
        force_include_lv0_must6=True,
        use_f20_exact=eff_f20_exact,
        trigger=SearchTriggerConfig(
            enabled_phases=("PAGE", "ENHANCE_PAGE", "SHOP"),
            min_floor=min_floor,
            max_floor=20,
            max_q_gap=0.40,
            max_q_gap_by_phase=surgical_q_gaps,
            force_include_lv0_must6=True,
            trigger_on_fatal_slot=True,
            trigger_on_late_reroll=False,
            trigger_on_shop_buy_note=False,
        ),
        zgate=zgate,
    )


__all__ = [
    "BatchRolloutBackend",
    "ChallengerStats",
    "NativeRolloutBackend",
    "OnlineSearchConfig",
    "OnlineZGatedSearcher",
    "PublicStateSnapshot",
    "PythonPublicRolloutBackend",
    "SEARCH_PRESETS",
    "SearchDecision",
    "SearchTriggerConfig",
    "TerminalBatchEval",
    "ZGateConfig",
    "_find_lv0_must6_action_indices",
    "evaluate_paired_candidates",
    "make_search_preset",
    "match_action_semantically",
]
