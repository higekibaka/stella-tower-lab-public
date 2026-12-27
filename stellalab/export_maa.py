"""将训练好的 ConditionedJointGradNet 导出为纯 NumPy 便携权重 (.npz)，并提供零 PyTorch 推理引擎。

设计目标：
1. 严格零 PyTorch 依赖推理（仅需 Python 3.10+ 与 NumPy），可直接热插拔运行于 MaaStellaSora Windows x64 环境；
2. 逐算子等价复现 PyTorch `ConditionedJointGradNet`（纯潜能核 + 末商店残差 + FiLM 条件化联合残差 + 早退概率头），
   数值误差 < 1e-4；
3. 内置早退止损判据 `evaluate_early_reset()` 与终局「臻藏之酿+万籁之音」修补方案建议生成器。
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

from . import MAA_NEURAL_ROOT, ensure_trainer_on_path
from .features_joint import COND_ACTION_DIM, COND_STATE_DIM, encode_joint_menu
from .modifiers import NOTE_IDS, NOTE_INDEX, extract_concerto_tables
from .objectives import (
    DEFAULT_UNIVERSAL_OBJECTIVE,
    ModifierBudget,
    TieredObjectiveConfig,
    evaluate_terminal_state,
)

EXPORT_FORMAT_VERSION = "stella_cond_joint_numpy_v2"
VALID_LOOKAHEAD_MODES = frozenset(
    ("off", "event_and_shop", "event_and_f20_shop", "event_only", "shop_only", "f20_shop_only")
)
# 纯金币/音符事件集合：所有合法选项 1 步后均进入同一无随机抽卡页的 ADVANCE 尺度
_PURE_COIN_NOTE_EVENT_IDS = frozenset((103, 105, 107, 108, 117, 120))

NOTE_NAMES_CN = {
    90011: "强攻", 90012: "暴击", 90013: "暴伤", 90014: "生命",
    90015: "普攻", 90016: "技伤", 90017: "必杀",
    90018: "水", 90019: "火", 90020: "风", 90021: "地", 90022: "光", 90023: "暗",
}


def _silu(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return x / (np.float32(1.0) + np.exp(-x))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(x, -40.0, 40.0)))


def _layernorm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + np.float32(eps))) * weight + bias


def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    y = x @ weight.T
    if bias is not None:
        y = y + bias
    return y


def export_pt_to_npz(
    pt_path: str | Path,
    npz_path: str | Path,
    *,
    model_id: str = "stella_cond_joint_v1",
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """将 PyTorch 训练产出的 best.pt 导出为 MaaStellaSora 零 PyTorch 依赖的纯 NumPy .npz 文件。"""
    import torch

    pt_path = Path(pt_path)
    npz_path = Path(npz_path)
    saved = torch.load(pt_path, map_location="cpu", weights_only=True)
    sd = saved["state_dict"]
    mk = dict(saved.get("model_kwargs", {"width": 384, "state_blocks": 3, "action_blocks": 2}))

    arrays: dict[str, np.ndarray] = {}
    for k, v in sd.items():
        arr = v.detach().cpu().numpy()
        if arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        arrays[k] = np.ascontiguousarray(arr)

    width = int(mk["width"])
    has_dual_stage = "early_head_out.weight" in arrays
    mk["dual_stage_head"] = has_dual_stage
    pure_root_dim = (
        int(arrays["pure_core.structured_core.weights.root_projection_W"].shape[1])
        if "pure_core.structured_core.weights.root_projection_W" in arrays
        else 384
    )
    pure_action_dim = (
        int(arrays["pure_core.structured_core.weights.action_2_W"].shape[0])
        if "pure_core.structured_core.weights.action_2_W" in arrays
        else 256
    )
    inferred_state_dim = (
        int(arrays["root_in.0.weight"].shape[1]) - pure_root_dim
        if "root_in.0.weight" in arrays
        else int(COND_STATE_DIM)
    )
    inferred_action_dim = (
        int(arrays["action_in.0.weight"].shape[1]) - width - pure_action_dim - 2
        if "action_in.0.weight" in arrays
        else int(COND_ACTION_DIM)
    )

    meta = {
        "export_format": EXPORT_FORMAT_VERSION,
        "model_id": model_id,
        "architecture": saved.get("architecture", "stella_cond_joint_grad_v2_dueling"),
        "model_kwargs": mk,
        "cond_state_dim": inferred_state_dim,
        "cond_action_dim": inferred_action_dim,
        "dual_stage_head": has_dual_stage,
        "source_pt_sha256": hashlib.sha256(pt_path.read_bytes()).hexdigest(),
        "train_meta": saved.get("meta", {}),
    }
    if extra_metadata:
        meta.update(dict(extra_metadata))
    arrays["__metadata__"] = np.asarray(json.dumps(meta, ensure_ascii=False))

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = npz_path.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    tmp.replace(npz_path)
    meta["npz_sha256"] = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    meta["npz_bytes"] = npz_path.stat().st_size
    return meta


def _public_deterministic_seed(*parts: Any) -> int:
    payload = json.dumps(parts, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def _clone_state_view(state, *, core, notes: tuple[int, ...], goods=None) -> SimpleNamespace:
    cur_goods = tuple(state.goods) if goods is None else tuple(goods)
    return SimpleNamespace(
        core=core,
        notes=tuple(int(x) for x in notes),
        setup=state.setup,
        goods=cur_goods,
        shop_note_goods=tuple(g for g in cur_goods if getattr(g, "type", None) == "note"),
        event_option_cnt=getattr(state, "event_option_cnt", None),
    )


def _public_spend_samples(
    notes: tuple[int, ...],
    count: int,
    seed_parts: tuple[Any, ...],
    k_samples: int = 3,
) -> list[tuple[float, tuple[int, ...]]]:
    """仅用公开当前音符库存，确定性采样扣减 count 枚音符后的分布（零私有 RNG 泄漏）。"""
    total = sum(notes)
    if count <= 0 or total < count:
        return [(1.0, notes)]
    nonzero = [i for i, v in enumerate(notes) if v > 0]
    if len(nonzero) == 1:
        arr = list(notes)
        arr[nonzero[0]] -= count
        return [(1.0, tuple(arr))]
    rng = Random(_public_deterministic_seed("spend", *seed_parts))
    acc: dict[tuple[int, ...], float] = {}
    w = 1.0 / float(max(1, k_samples))
    for _ in range(max(1, k_samples)):
        arr = list(notes)
        rem_total = total
        for _step in range(count):
            u = rng.randrange(rem_total)
            for idx, v in enumerate(arr):
                if v <= 0:
                    continue
                if u < v:
                    arr[idx] -= 1
                    rem_total -= 1
                    break
                u -= v
        key = tuple(arr)
        acc[key] = acc.get(key, 0.0) + w
    return [(p, n) for n, p in acc.items()]


def _public_random_note_samples(
    notes: tuple[int, ...],
    count: int,
    setup,
    rules,
    seed_parts: tuple[Any, ...],
    k_samples: int = 3,
) -> list[tuple[float, tuple[int, ...]]]:
    """仅用公开 drop_pool 与主秘纹协奏需求（C: 4/5, N: 1/5 公开先验）确定性采样随机音符增量。"""
    if count <= 0:
        return [(1.0, notes)]
    drop_nids = tuple(int(nid) for nid in rules.drop_pool(setup))
    drop_coords = tuple(NOTE_INDEX[nid] for nid in drop_nids if nid in NOTE_INDEX)
    if not drop_coords:
        return [(1.0, notes)]
    main_disc_ids = tuple(int(d) for d in getattr(setup, "main_disc_ids", ()) or ())
    groups = extract_concerto_tables(rules, main_disc_ids) if main_disc_ids else ()
    needed_coords = {ni for lvl_reqs in groups for reqs in lvl_reqs for ni, _ in reqs}
    c_pool = tuple(i for i in drop_coords if i in needed_coords)
    n_pool = tuple(i for i in drop_coords if i not in needed_coords)

    rng = Random(_public_deterministic_seed("rand_gain", *seed_parts))
    acc: dict[tuple[int, ...], float] = {}
    w = 1.0 / float(max(1, k_samples))
    for _ in range(max(1, k_samples)):
        arr = list(notes)
        for _step in range(count):
            if c_pool and n_pool:
                pool = c_pool if rng.randrange(5) < 4 else n_pool
            else:
                pool = drop_coords
            arr[pool[rng.randrange(len(pool))]] += 1
        key = tuple(arr)
        acc[key] = acc.get(key, 0.0) + w
    return [(p, n) for n, p in acc.items()]


def _public_event_action_outcomes(
    event_id: int,
    action,
    notes: tuple[int, ...],
    setup,
    rules,
    *,
    event_option_cnt: int | None,
    floor: int,
    coins: int,
) -> list[tuple[float, int, tuple[int, ...]]] | None:
    """用公开 EVENT_DATA 展开单个事件选项的 1 步分布 [(prob, coin_delta, notes_after), ...]。

    若任何分支触发随机潜能抽卡页（rarity != 'none'），返回 None（避免跨尺度偏置）。
    """
    if action.kind == "SKIP_EVENT":
        return [(1.0, 0, notes)]
    if action.kind != "EVENT_OPTION":
        return None
    ensure_trainer_on_path()
    from integrated_r3.stella.vendor import stella_sim as sim

    ev_entry = sim.EVENT_DATA.get(int(event_id))
    if ev_entry is None:
        return None
    opt_id = int(action.index)
    opt_entry = ev_entry[2].get(opt_id)
    if opt_entry is None:
        return None
    _cost, outcomes = opt_entry
    if opt_id == 10502 and event_option_cnt in (0, 1, 2):
        p_num, p_den = ((3, 10), (13, 20), (1, 1))[int(event_option_cnt)]
        outcomes = (
            (p_num, p_den, 650, "none", "none"),
            (p_den - p_num, p_den, -200, "none", "none"),
        )

    expanded: list[tuple[float, int, tuple[int, ...]]] = []
    for n, d, coin_delta, rarity, _scope in outcomes:
        if not n:
            continue
        if rarity != "none":
            return None
        base_p = float(n) / float(d)
        dc = int(coin_delta)
        if opt_id == 10301:
            for sp, n_after in _public_spend_samples(notes, 5, (event_id, opt_id, floor, coins, notes)):
                expanded.append((base_p * sp, dc, n_after))
        elif 10701 <= opt_id <= 10707 or 10801 <= opt_id <= 10807:
            nid = 90010 + (opt_id % 100)
            qty = 5 if int(event_id) == 107 else 10
            arr = list(notes)
            arr[NOTE_INDEX[nid]] += qty
            expanded.append((base_p, dc, tuple(arr)))
        elif opt_id in (10708, 10808, 12001):
            qty = 10 if opt_id == 10808 else 5
            for rp, n_after in _public_random_note_samples(
                notes, qty, setup, rules, (event_id, opt_id, floor, coins, notes)
            ):
                expanded.append((base_p * rp, dc, n_after))
        elif opt_id == 12002:
            expanded.append((base_p * 0.5, dc, notes))
            for rp, n_after in _public_random_note_samples(
                notes, 5, setup, rules, (event_id, opt_id, floor, coins, notes)
            ):
                expanded.append((base_p * 0.5 * rp, dc, n_after))
        else:
            expanded.append((base_p, dc, notes))

    # 合并相同 (coin_delta, notes_after) 分支以最小化前向次数
    merged: dict[tuple[int, tuple[int, ...]], float] = {}
    for p, dc, n_after in expanded:
        if p <= 0.0:
            continue
        key = (dc, n_after)
        merged[key] = merged.get(key, 0.0) + p
    return [(p, dc, n_after) for (dc, n_after), p in merged.items()]


def _eval_terminal_metrics_safe(
    H,
    pools,
    notes: Sequence[int],
    main_disc_ids: Sequence[int],
    rules,
    budget: ModifierBudget,
    obj_cfg: TieredObjectiveConfig,
) -> tuple[float, int, bool]:
    """计算 F20 商店精确终局指标 (tiered_reward, mod_concerto_lv1_count, mod_graduated)，兼容轻/全量规则。"""
    if hasattr(rules, "concerto_levels"):
        ev = evaluate_terminal_state(H, pools, notes, main_disc_ids, rules, budget, obj_cfg)
        return float(ev.tiered_reward), int(ev.mod_concerto_lv1_count), bool(ev.mod_graduated)

    class _RulesWithConcerto:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def concerto_levels(self, _notes, _disc_ids):
            return ()

    ev = evaluate_terminal_state(
        H, pools, notes, main_disc_ids, _RulesWithConcerto(rules), budget, obj_cfg
    )
    return float(ev.tiered_reward), int(ev.mod_concerto_lv1_count), bool(ev.mod_graduated)


# 联合世界安全严格占优表（源自 stella_sim.DOMINANCE，剔除在联合世界有 5 音符代价的 10301）
_JOINT_SAFE_EVENT_DOMINANCE: dict[int, tuple[tuple[int, int], ...]] = {
    103: ((10302, 0),),
    105: ((10503, 0),),
    108: ((10809, 0),),
    117: ((11702, 0),),
    120: ((12002, 0),),
}


class NumpyConditionedJointPolicy:
    """零 PyTorch 依赖纯 NumPy 推理器（完整支持 Cadenza-II 主干 + 末商店残差 + 条件联合头 + 早退概率头）。"""

    def __init__(self, params: Mapping[str, np.ndarray], metadata: Mapping[str, Any]):
        self.params = dict(params)
        self.metadata = dict(metadata)
        mk = self.metadata["model_kwargs"]
        self.width = int(mk["width"])
        self.state_blocks = int(mk["state_blocks"])
        self.action_blocks = int(mk["action_blocks"])

        # 自动兼容 v1 (148/68) 与 v2 (160/76) 权重：从权重真实矩阵形状精确反推
        self.pure_root_dim = (
            int(self.params["pure_core.structured_core.weights.root_projection_W"].shape[1])
            if "pure_core.structured_core.weights.root_projection_W" in self.params
            else 384
        )
        self.pure_action_dim = (
            int(self.params["pure_core.structured_core.weights.action_2_W"].shape[0])
            if "pure_core.structured_core.weights.action_2_W" in self.params
            else 256
        )
        inferred_state_dim = (
            int(self.params["root_in.0.weight"].shape[1]) - self.pure_root_dim
            if "root_in.0.weight" in self.params
            else int(self.metadata.get("cond_state_dim", 148))
        )
        inferred_action_dim = (
            int(self.params["action_in.0.weight"].shape[1]) - self.width - self.pure_action_dim - 2
            if "action_in.0.weight" in self.params
            else int(self.metadata.get("cond_action_dim", 68))
        )
        meta_sd = self.metadata.get("cond_state_dim")
        meta_ad = self.metadata.get("cond_action_dim")
        self.cond_state_dim = (
            int(meta_sd) if meta_sd is not None and int(meta_sd) == inferred_state_dim else inferred_state_dim
        )
        self.cond_action_dim = (
            int(meta_ad) if meta_ad is not None and int(meta_ad) == inferred_action_dim else inferred_action_dim
        )
        self.dual_stage_head = "early_head_out.weight" in self.params

        # 复用 MaaStellaSora 现有的纯 NumPy PublicProjector 与 tail_features 投影器（零重复造轮子！）
        maa_parent = str(MAA_NEURAL_ROOT.parent)
        import sys
        if maa_parent not in sys.path:
            sys.path.insert(0, maa_parent)
        from climb_tower_neural.critic._projection import PublicProjector
        from climb_tower_neural.critic._tail_projection import tail_domain, tail_features

        self.projector = PublicProjector()
        self.tail_domain = tail_domain
        self.tail_features = tail_features
        self.max_coins = int(np.asarray(self.params["tail_action.max_coins_value"]).reshape(-1)[0])
        self.target_scale = np.float32(20.0)

    def _align_cond_state(self, cond_state: np.ndarray) -> np.ndarray:
        cs = np.asarray(cond_state, dtype=np.float32)
        if cs.shape[0] > self.cond_state_dim:
            return cs[: self.cond_state_dim]
        if cs.shape[0] < self.cond_state_dim:
            out = np.zeros(self.cond_state_dim, dtype=np.float32)
            out[: cs.shape[0]] = cs
            return out
        return cs

    def _align_cond_actions(self, cond_actions: np.ndarray) -> np.ndarray:
        ca = np.asarray(cond_actions, dtype=np.float32)
        if ca.shape[1] > self.cond_action_dim:
            return ca[:, : self.cond_action_dim]
        if ca.shape[1] < self.cond_action_dim:
            out = np.zeros((ca.shape[0], self.cond_action_dim), dtype=np.float32)
            out[:, : ca.shape[1]] = ca
            return out
        return ca

    @classmethod
    def load(cls, npz_path: str | Path) -> "NumpyConditionedJointPolicy":
        with np.load(npz_path, allow_pickle=False) as data:
            metadata = json.loads(data["__metadata__"].item())
            params = {k: np.array(data[k], copy=True) for k in data.files if k != "__metadata__"}
        for v in params.values():
            v.flags.writeable = False
        return cls(params, metadata)

    def _core_linear(self, name: str, x: np.ndarray) -> np.ndarray:
        # Cadenza-II TorchQ 核心矩阵存储为 [in, out] 布局
        w = self.params[f"pure_core.structured_core.weights.{name}_W"]
        b = self.params[f"pure_core.structured_core.weights.{name}_b"]
        return x @ w + b

    def _run_pure_root_only(self, pure_rows: np.ndarray) -> np.ndarray:
        """仅运行 Cadenza-II 根部状态编码，用于极速评估 1 步展开后的状态价值 V(s')。"""
        rows = np.asarray(pure_rows, dtype=np.float32)
        roles, global_, _inventory = self.projector.roots(rows[:1])
        role = _silu(self._core_linear("role_0", roles))
        role = _silu(self._core_linear("role_1", role))
        tokens = np.concatenate((roles, role), axis=-1)

        enc_g = _silu(self._core_linear("global_0", global_))
        enc_g = _silu(self._core_linear("global_1", enc_g))
        ctx = np.concatenate((global_, enc_g, tokens.reshape(1, -1)), axis=-1)
        ctx = _silu(self._core_linear("context_0", ctx))
        ctx = _silu(self._core_linear("context_1", ctx))
        norm = ctx / np.sqrt(np.mean(ctx * ctx, axis=-1, keepdims=True) + np.float32(1e-6))
        norm = norm * self.params["pure_core.structured_core.weights.residual_gamma"]
        ctx = ctx + self._core_linear("residual_0_1", _silu(self._core_linear("residual_0_0", norm))) / np.float32(np.sqrt(2.0))
        packet = np.concatenate((ctx, global_, roles.reshape(1, -1)), axis=-1)
        root_proj = self._core_linear("root_projection", packet)
        return root_proj[0].astype(np.float32)

    def _run_pure_numpy(self, pure_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """纯 NumPy 运行 Cadenza-II MediumPure + TailActionResidual。

        返回: (root_proj [256], act_hidden [P, 256], actor_q [P])
        """
        rows = np.asarray(pure_rows, dtype=np.float32)
        roles, global_, inventory = self.projector.roots(rows[:1])
        role = _silu(self._core_linear("role_0", roles))
        role = _silu(self._core_linear("role_1", role))
        tokens = np.concatenate((roles, role), axis=-1)

        enc_g = _silu(self._core_linear("global_0", global_))
        enc_g = _silu(self._core_linear("global_1", enc_g))
        ctx = np.concatenate((global_, enc_g, tokens.reshape(1, -1)), axis=-1)
        ctx = _silu(self._core_linear("context_0", ctx))
        ctx = _silu(self._core_linear("context_1", ctx))
        norm = ctx / np.sqrt(np.mean(ctx * ctx, axis=-1, keepdims=True) + np.float32(1e-6))
        norm = norm * self.params["pure_core.structured_core.weights.residual_gamma"]
        ctx = ctx + self._core_linear("residual_0_1", _silu(self._core_linear("residual_0_0", norm))) / np.float32(np.sqrt(2.0))
        packet = np.concatenate((ctx, global_, roles.reshape(1, -1)), axis=-1)
        root_proj = self._core_linear("root_projection", packet)  # [1, 256]
        offset = self._core_linear("offset_1", _silu(self._core_linear("offset_0", packet))).reshape(-1)

        projected = self.projector.actions(rows, roles, inventory)
        semantic, after, derived, selected, select, reward, terminal = projected
        own = tokens[0, selected] * select[:, None]
        act_pkt = np.concatenate((semantic, own, after, derived), axis=-1)
        hidden = _silu(root_proj + self._core_linear("action_projection", act_pkt))
        hidden = _silu(self._core_linear("action_0", hidden))
        hidden = _silu(self._core_linear("action_1", hidden))  # [P, 256]
        residual = self._core_linear("action_2", hidden).reshape(-1)

        base_q = (reward / self.target_scale + (~terminal) * (offset + residual)) * self.target_scale
        base_q = np.where(terminal, reward, base_q).astype(np.float32)

        # 末商店精确残差头
        actor_q = base_q.copy()
        if len(rows) > 0 and self.tail_domain(rows[0], self.max_coins):
            global_tail, t_actions = self.tail_features(rows, roles, inventory, projected, self.projector)
            t_pkt = np.concatenate(
                (np.broadcast_to(global_tail, (len(rows), global_tail.shape[-1])), t_actions, base_q[:, None] / self.target_scale),
                axis=-1,
            )
            t_h = _silu(_linear(t_pkt, self.params["tail_action.hidden.weight"], self.params["tail_action.hidden.bias"]))
            t_corr = _linear(t_h, self.params["tail_action.out.weight"], self.params["tail_action.out.bias"]).reshape(-1)
            actor_q = np.where(terminal, base_q, base_q + t_corr).astype(np.float32)

        return root_proj[0].astype(np.float32), hidden.astype(np.float32), actor_q.astype(np.float32)

    def _film_block(self, prefix: str, x: np.ndarray, cond: np.ndarray) -> np.ndarray:
        h = _layernorm(x, self.params[f"{prefix}.norm.weight"], self.params[f"{prefix}.norm.bias"])
        gb = _linear(cond, self.params[f"{prefix}.film.weight"], self.params[f"{prefix}.film.bias"])
        gamma, beta = np.split(gb, 2, axis=-1)
        h = h * (np.float32(1.0) + np.tanh(gamma)) + beta
        ff = _silu(_linear(h, self.params[f"{prefix}.fc1.weight"], self.params[f"{prefix}.fc1.bias"]))
        ff = _linear(ff, self.params[f"{prefix}.fc2.weight"], self.params[f"{prefix}.fc2.bias"])
        return x + ff

    def predict_state_value(self, feat: Mapping[str, np.ndarray]) -> float:
        """极速计算状态价值 V(s)（跳过动作编码与末商店动作头，供 1 步展开使用）。"""
        cond_state = self._align_cond_state(feat["cond_state"])
        cond = cond_state[:4]
        root_proj = self._run_pure_root_only(feat["pure_rows"])
        r = _silu(
            _linear(
                np.concatenate([root_proj, cond_state]),
                self.params["root_in.0.weight"],
                self.params["root_in.0.bias"],
            )
        )
        r = _linear(r, self.params["root_in.2.weight"], self.params["root_in.2.bias"])
        for i in range(self.state_blocks):
            r = self._film_block(f"root_blocks.{i}", r, cond)
        r = _layernorm(r, self.params["root_norm.weight"], self.params["root_norm.bias"])
        vs_h = _silu(_linear(r, self.params["state_val_head.0.weight"], self.params["state_val_head.0.bias"]))
        return float(
            _linear(vs_h, self.params["state_val_head.2.weight"], self.params["state_val_head.2.bias"]).reshape(-1)[0]
        )

    def predict_encoded(self, feat: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """对 encode_joint_menu 输出的单个菜单特征做纯 NumPy 毫秒级推理（自动兼容 v1/v2 特征维度）。"""
        pure_rows = feat["pure_rows"]
        j2p = feat["joint_to_pure"]
        cond_state = self._align_cond_state(feat["cond_state"])
        cond_actions = self._align_cond_actions(feat["cond_actions"])
        cond = cond_state[:4]

        root_proj, pure_act_hidden, pure_actor_q = self._run_pure_numpy(pure_rows)

        # 1. 根部编码
        r = _silu(_linear(np.concatenate([root_proj, cond_state]), self.params["root_in.0.weight"], self.params["root_in.0.bias"]))
        r = _linear(r, self.params["root_in.2.weight"], self.params["root_in.2.bias"])
        for i in range(self.state_blocks):
            r = self._film_block(f"root_blocks.{i}", r, cond)
        r = _layernorm(r, self.params["root_norm.weight"], self.params["root_norm.bias"])

        # 2. 动作编码
        na = len(j2p)
        has_pure = j2p >= 0
        safe_idx = np.maximum(j2p, 0)
        gathered_q = np.where(has_pure, pure_actor_q[safe_idx], np.float32(0.0))
        gathered_h = np.where(has_pure[:, None], pure_act_hidden[safe_idx], np.float32(0.0))
        prior_feat = np.stack([gathered_q / np.float32(20.0), has_pure.astype(np.float32)], axis=-1)

        r_exp = np.broadcast_to(r[None, :], (na, r.shape[0]))
        a_in = np.concatenate([r_exp, gathered_h, prior_feat, cond_actions], axis=-1)
        a = _silu(_linear(a_in, self.params["action_in.0.weight"], self.params["action_in.0.bias"]))
        a = _linear(a, self.params["action_in.2.weight"], self.params["action_in.2.bias"])
        for i in range(self.action_blocks):
            a = self._film_block(f"action_blocks.{i}", a, cond)
        a = _layernorm(a, self.params["action_norm.weight"], self.params["action_norm.bias"])

        # 3. Dueling Prior-Anchored 输出 Q 与早退概率
        vs_h = _silu(_linear(r, self.params["state_val_head.0.weight"], self.params["state_val_head.0.bias"]))
        v_state = np.float32(
            _linear(vs_h, self.params["state_val_head.2.weight"], self.params["state_val_head.2.bias"]).reshape(-1)[0]
        )

        pure_cnt = max(1.0, float(has_pure.sum()))
        menu_base_q = float(gathered_q[has_pure].sum()) / pure_cnt if np.any(has_pure) else 0.0
        anchor_q = np.where(has_pure, gathered_q, np.float32(menu_base_q - 0.5)).astype(np.float32)
        anchor_mean = np.float32(anchor_q.mean()) if na > 0 else np.float32(0.0)
        anchor_adv = (anchor_q - anchor_mean).astype(np.float32)

        qh = _silu(_linear(a, self.params["q_head_hidden.weight"], self.params["q_head_hidden.bias"]))
        raw_delta = _linear(qh, self.params["q_head_out.weight"], self.params["q_head_out.bias"]).reshape(-1).astype(np.float32)
        if self.dual_stage_head:
            sg_h = _silu(_linear(r, self.params["stage_gate.0.weight"], self.params["stage_gate.0.bias"]))
            sg_logit = _linear(sg_h, self.params["stage_gate.2.weight"], self.params["stage_gate.2.bias"]).reshape(-1)[0]
            g = np.float32(_sigmoid(np.asarray(sg_logit, dtype=np.float32)))
            eh = _silu(_linear(a, self.params["early_head_hidden.weight"], self.params["early_head_hidden.bias"]))
            raw_early = _linear(eh, self.params["early_head_out.weight"], self.params["early_head_out.bias"]).reshape(-1).astype(np.float32)
            lh = _silu(_linear(a, self.params["late_head_hidden.weight"], self.params["late_head_hidden.bias"]))
            raw_late = _linear(lh, self.params["late_head_out.weight"], self.params["late_head_out.bias"]).reshape(-1).astype(np.float32)
            raw_delta = (raw_delta + g * raw_early + (np.float32(1.0) - g) * raw_late).astype(np.float32)
        delta_mean = np.float32(raw_delta.mean()) if na > 0 else np.float32(0.0)
        adv_delta = (raw_delta - delta_mean).astype(np.float32)

        p_scale = float(np.asarray(self.params["prior_scale"]).reshape(-1)[0])
        eff_scale = np.float32(np.clip(p_scale, 0.8, 5.0))
        q_total = (v_state + eff_scale * anchor_adv + adv_delta).astype(np.float32)

        sp_h = _silu(_linear(r, self.params["state_prob_head.0.weight"], self.params["state_prob_head.0.bias"]))
        state_logits = _linear(sp_h, self.params["state_prob_head.2.weight"], self.params["state_prob_head.2.bias"])
        ap_h = _silu(_linear(a, self.params["action_prob_head.0.weight"], self.params["action_prob_head.0.bias"]))
        action_logits = _linear(ap_h, self.params["action_prob_head.2.weight"], self.params["action_prob_head.2.bias"])

        return {
            "q": q_total,
            "v_state": v_state,
            "adv_delta": adv_delta,
            "delta_q": adv_delta,
            "state_probs": _sigmoid(state_logits).astype(np.float32),
            "action_probs": _sigmoid(action_logits).astype(np.float32),
        }

    def _lookahead_event(
        self,
        state,
        actions: Sequence,
        rules,
        budget: ModifierBudget,
        base_pred: Mapping[str, np.ndarray],
        *,
        max_forwards: int = 10,
    ) -> tuple[np.ndarray, bool, int]:
        """对纯金币/音符事件执行零未来泄漏、统一退场尺度 1 步精确期望展开与严格占优保护。"""
        core = state.core
        event_id = int(getattr(core, "eventId", 0))
        if event_id not in _PURE_COIN_NOTE_EVENT_IDS:
            return base_pred["q"], False, 0

        cur_coins = int(core.coins)
        cur_notes = tuple(int(x) for x in state.notes)
        ev_cnt = getattr(state, "event_option_cnt", None)
        floor = int(core.floor)

        action_outcomes: list[list[tuple[float, int, tuple[int, ...]]]] = []
        unique_targets: list[tuple[int, tuple[int, ...]]] = []
        seen_targets: set[tuple[int, tuple[int, ...]]] = set()

        for act in actions:
            outcomes = _public_event_action_outcomes(
                event_id,
                act,
                cur_notes,
                state.setup,
                rules,
                event_option_cnt=ev_cnt,
                floor=floor,
                coins=cur_coins,
            )
            if not outcomes:
                # 存在含随机潜能页或不可无偏枚举的选项：整菜单回退网络直出，严防跨尺度偏置
                return base_pred["q"], False, 0
            action_outcomes.append(outcomes)
            for _p, dc, n_after in outcomes:
                key = (cur_coins + dc, n_after)
                if key not in seen_targets:
                    seen_targets.add(key)
                    unique_targets.append(key)

        if not unique_targets or len(unique_targets) > int(max_forwards):
            return base_pred["q"], False, 0

        # 全部选项的 1 步后继统一退场为 phase="ADVANCE", eventId=0, eventOptions=()，确保 100% 同尺度估值
        v_cache: dict[tuple[int, tuple[int, ...]], float] = {}
        exited_base_core = replace(core, phase="ADVANCE", eventId=0, eventOptions=())
        dummy_acts = (actions[0],)
        forwards = 0
        for coins_after, notes_after in unique_targets:
            next_core = replace(exited_base_core, coins=coins_after)
            next_view = _clone_state_view(state, core=next_core, notes=notes_after)
            next_feat = encode_joint_menu(next_view, dummy_acts, rules, budget)
            v_cache[(coins_after, notes_after)] = self.predict_state_value(next_feat)
            forwards += 1

        q_out = np.empty(len(actions), dtype=np.float32)
        for i, outcomes in enumerate(action_outcomes):
            ev = 0.0
            for p, dc, n_after in outcomes:
                ev += p * v_cache[(cur_coins + dc, n_after)]
            q_out[i] = np.float32(ev)

        # 强制执行联合世界严格占优与免费非负收益单调保护（绝不允许 SKIP_EVENT 反超 0 成本白送项）
        opt_to_idx: dict[int, int] = {}
        skip_idx: int | None = None
        for i, act in enumerate(actions):
            if act.kind == "SKIP_EVENT":
                opt_to_idx[0] = i
                skip_idx = i
            elif act.kind == "EVENT_OPTION":
                opt_to_idx[int(act.index)] = i

        for winner_opt, loser_opt in _JOINT_SAFE_EVENT_DOMINANCE.get(event_id, ()):
            if winner_opt in opt_to_idx and loser_opt in opt_to_idx:
                wi, li = opt_to_idx[winner_opt], opt_to_idx[loser_opt]
                if q_out[li] >= q_out[wi]:
                    q_out[li] = np.float32(float(q_out[wi]) - 1.0)

        if skip_idx is not None:
            free_dom_indices = []
            for i, (act, outcomes) in enumerate(zip(actions, action_outcomes)):
                if i == skip_idx or int(getattr(act, "price", 0)) > 0:
                    continue
                all_nonneg = all(
                    dc >= 0 and all(na >= cn for na, cn in zip(n_after, cur_notes))
                    for _p, dc, n_after in outcomes
                )
                any_strictly_better = any(
                    dc > 0 or sum(n_after) > sum(cur_notes)
                    for _p, dc, n_after in outcomes
                )
                if all_nonneg and any_strictly_better:
                    free_dom_indices.append(i)
            if free_dom_indices:
                # 免费非负白送项（如 12002 / 10701..10708 / 10503 / 11702）严格优于 SKIP_EVENT
                min_winner_q = min(float(q_out[i]) for i in free_dom_indices)
                if float(q_out[skip_idx]) >= min_winner_q:
                    q_out[skip_idx] = np.float32(min_winner_q - 1.0)

        return q_out, True, forwards

    def _lookahead_shop(
        self,
        state,
        actions: Sequence,
        rules,
        budget: ModifierBudget,
        base_pred: Mapping[str, np.ndarray],
        *,
        objective_cfg: TieredObjectiveConfig,
        max_forwards: int = 10,
    ) -> tuple[np.ndarray, bool, int]:
        """仅对 F20 终盘商店执行零跨尺度偏置 1 步精确展开（已禁用非 F20 商店单边 max Q 替换）。

        仅在满足以下两条件之一时覆写排序：
        1) 尾币收官阶段：无非音符动作优于 LEAVE（0 额外神经网络前向，精确 1～2 枚音符组合 vs LEAVE）；
        2) T0 绝杀阶段：买 1～2 枚音符可净增 T0 mod_concerto_lv1_count 或 mod_graduated
           （仅对 T0 绝杀音符覆写，绝不允许微小 T2 音符分抢占 BUY 特饮 / ENHANCE 预算）。
        """
        core = state.core
        is_final_shop = (int(core.floor) == 20 and int(core.shopOrdinal) >= 4) or (
            getattr(core, "shopReturnPhase", "") == "END"
        )
        if not is_final_shop:
            return base_pred["q"], False, 0

        buy_note_indices = [i for i, a in enumerate(actions) if a.kind == "BUY_NOTE"]
        if not buy_note_indices:
            return base_pred["q"], False, 0

        leave_idx = next((i for i, a in enumerate(actions) if a.kind == "LEAVE"), None)
        if leave_idx is None:
            return base_pred["q"], False, 0

        goods_by_sid = {int(g.sid): g for g in state.goods}
        cur_coins = int(core.coins)
        cur_notes = tuple(int(x) for x in state.notes)
        main_disc_ids = tuple(int(d) for d in getattr(state.setup, "main_disc_ids", ()) or ())
        q_base = np.asarray(base_pred["q"], dtype=np.float32)

        non_note_indices = [i for i, a in enumerate(actions) if a.kind not in ("BUY_NOTE", "LEAVE")]
        best_non_note_adv = max(
            (float(q_base[i] - q_base[leave_idx]) for i in non_note_indices),
            default=-1e9,
        )
        has_better_non_note = best_non_note_adv > 0.0

        def _build_after_buy_note(act):
            sid = int(act.index) - 1
            good = goods_by_sid.get(sid)
            if good is None or int(good.note_id) not in NOTE_INDEX:
                return None
            coins_after = cur_coins - int(act.price)
            arr = list(cur_notes)
            arr[NOTE_INDEX[int(good.note_id)]] += int(good.quantity)
            notes_after = tuple(arr)
            goods_after = tuple(g for g in state.goods if int(g.sid) != sid)
            next_actions = []
            for other in actions:
                if other.kind == "BUY_NOTE":
                    if int(other.index) == int(act.index):
                        continue
                    nid2 = int(other.type)
                    if int(other.price) <= coins_after and nid2 in NOTE_INDEX and notes_after[NOTE_INDEX[nid2]] < 99:
                        next_actions.append(other)
                elif other.kind == "LEAVE":
                    next_actions.append(other)
                else:
                    if int(other.price) <= coins_after:
                        next_actions.append(other)
            next_core = replace(core, coins=coins_after)
            next_view = _clone_state_view(state, core=next_core, notes=notes_after, goods=goods_after)
            return next_view, tuple(next_actions), coins_after, notes_after

        # 精确计算 LEAVE 终局指标及每个 BUY_NOTE 的 1～2 枚音符可达精确终局指标（纯精算，0 神经网络前向）
        r_leave, c1_leave, grad_leave = _eval_terminal_metrics_safe(
            core.H, core.pools, cur_notes, main_disc_ids, rules, budget, objective_cfg
        )

        note_evals: dict[int, dict[str, Any]] = {}
        t0_clutch_indices: list[int] = []
        for idx in buy_note_indices:
            built = _build_after_buy_note(actions[idx])
            if built is None:
                continue
            next_view, next_actions, coins_after, notes_after = built
            r1, c1_1, grad1 = _eval_terminal_metrics_safe(
                core.H, core.pools, notes_after, main_disc_ids, rules, budget, objective_cfg
            )
            r_best, c1_best, grad_best = r1, c1_1, grad1
            for other in next_actions:
                if other.kind != "BUY_NOTE":
                    continue
                g2 = goods_by_sid.get(int(other.index) - 1)
                if g2 is None or int(other.price) > coins_after or int(g2.note_id) not in NOTE_INDEX:
                    continue
                arr2 = list(notes_after)
                arr2[NOTE_INDEX[int(g2.note_id)]] += int(g2.quantity)
                r2, c1_2, grad2 = _eval_terminal_metrics_safe(
                    core.H, core.pools, tuple(arr2), main_disc_ids, rules, budget, objective_cfg
                )
                if r2 > r_best:
                    r_best = r2
                if c1_2 > c1_best:
                    c1_best = c1_2
                if grad2:
                    grad_best = True
            is_t0_clutch = (c1_best > c1_leave) or (grad_best and not grad_leave)
            note_evals[idx] = {
                "next_view": next_view,
                "next_actions": next_actions,
                "r1": r1,
                "r_best": r_best,
                "is_t0_clutch": is_t0_clutch,
            }
            if is_t0_clutch:
                t0_clutch_indices.append(idx)

        if not note_evals:
            return base_pred["q"], False, 0

        # 门控 1：尾币收官（无非音符动作优于 LEAVE），0 额外神经网络前向，精确 1～2 枚音符组合 vs LEAVE
        if not has_better_non_note:
            q_out = (np.float32(r_leave) + (q_base - q_base[leave_idx])).astype(np.float32)
            q_out[leave_idx] = np.float32(r_leave)
            for idx, info in note_evals.items():
                r1 = info["r1"]
                r_best = info["r_best"]
                if r_best > r_leave + 1e-6:
                    # 轻微打破 2 枚音符组合平局（优先高单步增幅、低价格）
                    tie_break = 1e-4 * (r1 - r_leave) - 1e-5 * float(actions[idx].price)
                    q_out[idx] = np.float32(r_best + tie_break)
                else:
                    q_out[idx] = np.float32(min(r1, r_leave - 1e-3))
            return q_out, True, 0

        # 门控 2：仍有特饮/强化优于 LEAVE 时，仅当存在 T0 绝杀音符才覆写，严禁 T2 微小音符分抢占预算
        if not t0_clutch_indices:
            return base_pred["q"], False, 0

        q_out = (np.float32(r_leave) + (q_base - q_base[leave_idx])).astype(np.float32)
        q_out[leave_idx] = np.float32(r_leave)
        forwards = 0
        ordered_clutch = sorted(
            t0_clutch_indices, key=lambda idx: note_evals[idx]["r_best"], reverse=True
        )[: int(max_forwards)]
        for idx in ordered_clutch:
            info = note_evals[idx]
            r1 = info["r1"]
            cont_gain = max(0.0, info["r_best"] - r1)
            next_actions = info["next_actions"]
            if len(next_actions) > 1 and forwards < int(max_forwards):
                next_feat = encode_joint_menu(info["next_view"], next_actions, rules, budget)
                next_pred = self.predict_encoded(next_feat)
                forwards += 1
                next_leave_idx = next(
                    (j for j, a in enumerate(next_actions) if a.kind == "LEAVE"), None
                )
                if next_leave_idx is not None:
                    next_q = np.asarray(next_pred["q"], dtype=np.float32)
                    neural_cont = max(0.0, float(np.max(next_q) - next_q[next_leave_idx]))
                    if neural_cont > cont_gain:
                        cont_gain = neural_cont
            q_out[idx] = np.float32(r1 + cont_gain)
        return q_out, True, forwards

    def decide_joint(
        self,
        state,
        actions: Sequence,
        rules,
        *,
        pot_budget: int = 5,
        note_budget: int = 15,
        early_reset_floor: int = 11,
        early_reset_threshold: float = 0.05,
        prefer_grad_prob_weight: float = 0.0,
        enable_lookahead: bool = False,
        lookahead_mode: str = "event_and_f20_shop",
        objective_cfg: TieredObjectiveConfig = DEFAULT_UNIVERSAL_OBJECTIVE,
        max_lookahead_forwards: int = 10,
    ) -> dict[str, Any]:
        """MaaStellaSora 实机统一决策入口（同时返回最优动作 + 毕业概率 + 早退止损建议 + 可选 1 步精确期望展开）。"""
        if lookahead_mode not in VALID_LOOKAHEAD_MODES:
            raise ValueError(
                f"Invalid lookahead_mode={lookahead_mode!r}; expected one of {sorted(VALID_LOOKAHEAD_MODES)}"
            )
        eff_mode = str(lookahead_mode) if (enable_lookahead and lookahead_mode != "off") else "off"

        budget = ModifierBudget(pot_budget=pot_budget, note_budget=note_budget)
        feat = encode_joint_menu(state, actions, rules, budget)
        pred = self.predict_encoded(feat)
        q = pred["q"]
        lookahead_used = False
        lookahead_forwards = 0

        phase = str(getattr(state.core, "phase", ""))
        if eff_mode != "off" and len(actions) > 1:
            if phase == "EVENT" and eff_mode in ("event_and_f20_shop", "event_and_shop", "event_only"):
                q, lookahead_used, lookahead_forwards = self._lookahead_event(
                    state, actions, rules, budget, pred, max_forwards=max_lookahead_forwards
                )
            elif phase == "SHOP" and eff_mode in ("event_and_f20_shop", "event_and_shop", "shop_only", "f20_shop_only"):
                q, lookahead_used, lookahead_forwards = self._lookahead_shop(
                    state,
                    actions,
                    rules,
                    budget,
                    pred,
                    objective_cfg=objective_cfg,
                    max_forwards=max_lookahead_forwards,
                )

        act_p_grad = pred["action_probs"][:, 0]
        # 支持按需叠加纯毕业概率权重（极品冲刺模式）
        score = q + float(prefer_grad_prob_weight) * (act_p_grad * 50.0)
        best_idx = int(np.argmax(score))
        sp = pred["state_probs"]
        floor = int(state.core.floor)
        should_reset = bool(floor >= early_reset_floor and float(sp[0]) < early_reset_threshold)
        return {
            "action_index": best_idx,
            "action": actions[best_idx],
            "q_values": q.tolist(),
            "best_q": float(q[best_idx]),
            "p_grad": float(sp[0]),
            "p_must6": float(sp[1]),
            "p_conc1": float(sp[2]),
            "best_action_p_grad": float(act_p_grad[best_idx]),
            "early_reset_recommend": should_reset,
            "floor": floor,
            "budget": {"pot_budget": pot_budget, "note_budget": note_budget},
            "lookahead_mode": eff_mode,
            "lookahead_used": lookahead_used,
            "lookahead_forwards": lookahead_forwards,
        }
