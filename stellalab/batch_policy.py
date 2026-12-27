"""零 PyTorch 纯 NumPy 批处理条件化联合策略推理引擎（支持 v1 148/68 与 v2/RSI 160/80）。

设计目标：
1. 严格零 `torch` 依赖（仅用标准库 + NumPy + 现有纯 NumPy 投影器），无缝兼容 MaaStellaSora CPU 环境；
2. 单次向量化 GEMM 批处理 `B` 个不等长菜单（root `[B, D]`，pure actions `[total_P, D]`，
   joint actions `[total_A, D]`，末商店 `tail_action` 仅在命中 `tail_domain` 的子集上批处理）；
3. 内置四条推理路径供在线搜索与离线评测按需切换：
   - `predict_batch(..., rollout_only=False)`：完整前向（与 `NumpyConditionedJointPolicy.predict_encoded` 误差 < 1e-4）；
   - `choose_actions_batch(...)` / `predict_batch(..., rollout_only=True)`：滚演极速路径
     （跳过 `state_val_head`/`state_prob_head`/`action_prob_head`、常量 FiLM 广播、跳过冗余均值中心化，
     保持每菜单 `argmax` 与完整前向数学等价）；
   - `predict_state_value_batch(...)`：状态价值/毕业率批评估路径（跳过全部动作分支，供深度截断叶节点估值）；
   - `choose_actions_pure_core_batch(...)`：纯潜能主干极速滚演路径（跳过全部联合 FiLM 残差干，供速度对比与混合滚演）。
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from . import MAA_NEURAL_ROOT
from .features_joint import COND_ACTION_DIM, COND_STATE_DIM


def _load_pure_projectors():
    """加载纯 NumPy `PublicProjector` 与 `tail_features`（严禁引入 torch）。"""
    maa_parent = str(MAA_NEURAL_ROOT.parent)
    if maa_parent not in sys.path:
        sys.path.insert(0, maa_parent)
    from climb_tower_neural.critic._projection import PublicProjector, part
    from climb_tower_neural.critic._tail_projection import tail_domain, tail_features
    from climb_tower_neural.critic.features import KINDS, PHASES
    from climb_tower_neural.critic.vendor import stella_sim as sim

    return PublicProjector, part, tail_domain, tail_features, KINDS, PHASES, sim


def _silu(x: np.ndarray) -> np.ndarray:
    """AVX2 SIMD 友好精确 SiLU：0.5 * x * (1 + tanh(0.5 * x)) == x / (1 + exp(-x))，无 exp 溢出且比 exp 快 ~2x。"""
    y = x * np.float32(0.5)
    np.tanh(y, out=y)
    y += np.float32(1.0)
    y *= np.float32(0.5)
    y *= x
    return y


def _silu_inplace(x: np.ndarray) -> np.ndarray:
    """原地精确 SiLU（利用恒等式 0.5*x*(1 + tanh(0.5*x))，消除 exp 慢路径并减少峰值内存）。"""
    t = x * np.float32(0.5)
    np.tanh(t, out=t)
    t += np.float32(1.0)
    t *= np.float32(0.5)
    x *= t
    return x


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """AVX2 SIMD 友好精确 Sigmoid：0.5 * (1 + tanh(0.5 * x))。"""
    y = x * np.float32(0.5)
    np.tanh(y, out=y)
    y += np.float32(1.0)
    y *= np.float32(0.5)
    return y


def _layernorm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    xc = x - mean
    # float32 向量化方差计算，避免 xc**2 额外 pow 分派
    var = np.einsum("...i,...i->...", xc, xc)[..., None] * np.float32(1.0 / x.shape[-1])
    inv_std = np.float32(1.0) / np.sqrt(var + np.float32(eps))
    xc *= inv_std
    xc *= weight
    xc += bias
    return xc


def _argmax_segmented(scores: np.ndarray, act_offsets: np.ndarray) -> np.ndarray:
    """对不等长扁平分数数组按 `act_offsets` 求每个菜单的局部 argmax（返回 int64 [B]）。"""
    b = len(act_offsets) - 1
    out = np.empty(b, dtype=np.int64)
    # 常见等长快速路径（如全批均为 3 或 4 个动作的 PAGE 菜单）
    if b > 0:
        counts = np.diff(act_offsets)
        first_c = int(counts[0])
        if first_c > 0 and bool(np.all(counts == first_c)):
            return np.argmax(scores.reshape(b, first_c), axis=1).astype(np.int64)
        for i in range(b):
            s = int(act_offsets[i])
            e = int(act_offsets[i + 1])
            out[i] = int(np.argmax(scores[s:e])) if e > s else 0
    return out


@dataclass(frozen=True)
class BatchEncodedMenus:
    """扁平化批菜单特征包（与 `NativeBatchSim.batch_encode_menus` 内存布局 100% 一致）。"""

    pure_rows: np.ndarray       # float32 [total_P, 958]
    pure_offsets: np.ndarray    # int64   [B + 1], 每菜单至少 1 行（首行为根特征）
    cond_state: np.ndarray      # float32 [B, Ds]
    cond_actions: np.ndarray    # float32 [total_A, Da]
    joint_to_pure: np.ndarray   # int64   [total_A], 菜单局部 pure 行索引 (0..P_b-1) 或 -1
    act_offsets: np.ndarray     # int64   [B + 1]

    @property
    def batch_size(self) -> int:
        return int(self.cond_state.shape[0])


def collate_encoded_menus(feats: Sequence[Mapping[str, np.ndarray]]) -> BatchEncodedMenus:
    """将若干单菜单 `encode_joint_menu` 字典拼装为连续 `BatchEncodedMenus`。"""
    b = len(feats)
    if b == 0:
        return BatchEncodedMenus(
            pure_rows=np.empty((0, 958), dtype=np.float32),
            pure_offsets=np.zeros(1, dtype=np.int64),
            cond_state=np.empty((0, COND_STATE_DIM), dtype=np.float32),
            cond_actions=np.empty((0, COND_ACTION_DIM), dtype=np.float32),
            joint_to_pure=np.empty((0,), dtype=np.int64),
            act_offsets=np.zeros(1, dtype=np.int64),
        )

    pure_offsets = np.empty(b + 1, dtype=np.int64)
    act_offsets = np.empty(b + 1, dtype=np.int64)
    pure_offsets[0] = 0
    act_offsets[0] = 0
    for i, f in enumerate(feats):
        pure_offsets[i + 1] = pure_offsets[i] + int(f["pure_rows"].shape[0])
        act_offsets[i + 1] = act_offsets[i] + int(f["cond_actions"].shape[0])

    total_p = int(pure_offsets[b])
    total_a = int(act_offsets[b])
    pure_dim = int(feats[0]["pure_rows"].shape[1])
    cs_dim = int(feats[0]["cond_state"].shape[0])
    ca_dim = int(feats[0]["cond_actions"].shape[1])

    pure_rows = np.empty((total_p, pure_dim), dtype=np.float32)
    cond_state = np.empty((b, cs_dim), dtype=np.float32)
    cond_actions = np.empty((total_a, ca_dim), dtype=np.float32)
    joint_to_pure = np.empty((total_a,), dtype=np.int64)

    for i, f in enumerate(feats):
        p0, p1 = int(pure_offsets[i]), int(pure_offsets[i + 1])
        a0, a1 = int(act_offsets[i]), int(act_offsets[i + 1])
        pure_rows[p0:p1] = f["pure_rows"]
        cond_state[i] = f["cond_state"]
        cond_actions[a0:a1] = f["cond_actions"]
        joint_to_pure[a0:a1] = f["joint_to_pure"]

    return BatchEncodedMenus(
        pure_rows=pure_rows,
        pure_offsets=pure_offsets,
        cond_state=cond_state,
        cond_actions=cond_actions,
        joint_to_pure=joint_to_pure,
        act_offsets=act_offsets,
    )


class BatchedNumpyPolicy:
    """零 PyTorch 纯 NumPy 批处理条件化联合策略推理器。

    与 `NumpyConditionedJointPolicy` 完全兼容全部导出权重格式（v1 148/68, v2 160/76, RSI 160/80），
    并通过单次批 GEMM、预转置 C-连续权重、常量 FiLM 广播、以及滚演极速路径最大化 CPU 吞吐。
    """

    def __init__(
        self,
        params: Mapping[str, np.ndarray],
        metadata: Mapping[str, Any],
        *,
        pretranspose: bool = True,
        compute_dtype: str = "float32",
    ) -> None:
        if compute_dtype not in ("float32", "float16"):
            raise ValueError(f"Unsupported compute_dtype={compute_dtype!r}; expected 'float32' or 'float16'")
        self.compute_dtype = np.float16 if compute_dtype == "float16" else np.float32
        self.pretranspose = bool(pretranspose)
        self.params = dict(params)
        self.metadata = dict(metadata)

        mk = self.metadata["model_kwargs"]
        self.width = int(mk["width"])
        self.state_blocks = int(mk["state_blocks"])
        self.action_blocks = int(mk["action_blocks"])

        # 从权重真实矩阵形状精确反推维度，无缝兼容 v1/v2/RSI 权重
        self.pure_root_dim = (
            int(self.params["pure_core.structured_core.weights.root_projection_W"].shape[1])
            if "pure_core.structured_core.weights.root_projection_W" in self.params
            else 384
        )
        self.pure_action_dim = (
            int(self.params["pure_core.structured_core.weights.action_2_W"].shape[0])
            if "pure_core.structured_core.weights.action_2_W" in self.params
            else 128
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
        self.cond_state_dim = int(inferred_state_dim)
        self.cond_action_dim = int(inferred_action_dim)
        self.dual_stage_head = "early_head_out.weight" in self.params

        PublicProjector, part, tail_domain, tail_features, KINDS, PHASES, sim = _load_pure_projectors()
        self.projector = PublicProjector()
        self._part = part
        self.tail_domain = tail_domain
        self.tail_features = tail_features
        self._kind_select = KINDS.index("SELECT")
        self._kind_leave = KINDS.index("LEAVE")
        self._kind_advance = KINDS.index("ADVANCE")
        self._phase_shop = PHASES.index("SHOP")
        self._phase_page = PHASES.index("PAGE")
        self._phase_enhance_page = PHASES.index("ENHANCE_PAGE")
        self._route_len_plus_1 = len(sim.ROUTE) + 1
        self._inv_sqrt2 = np.float32(1.0 / np.sqrt(2.0))
        self.max_coins = int(np.asarray(self.params["tail_action.max_coins_value"]).reshape(-1)[0])
        self.target_scale = np.float32(20.0)
        self._inv_target_scale = np.float32(1.0 / 20.0)
        p_scale = float(np.asarray(self.params["prior_scale"]).reshape(-1)[0])
        self.eff_scale = np.float32(np.clip(p_scale, 0.8, 5.0))

        self._prepare_weights()

    def _pack_w(self, arr: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        a = np.asarray(arr, dtype=self.compute_dtype)
        if transpose:
            a = a.T
            if self.pretranspose:
                a = np.ascontiguousarray(a)
        else:
            a = np.ascontiguousarray(a)
        return a

    def _pack_b(self, arr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(arr, dtype=np.float32)

    def _prepare_weights(self) -> None:
        """预打包全部线性权重与 LayerNorm 参数，消除热路径字典拼接与重复转置。"""
        p = self.params
        cp = "pure_core.structured_core.weights."

        # Cadenza-II pure_core（原权重已为 [in, out] 布局）
        self._core_w: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name in (
            "role_0",
            "role_1",
            "global_0",
            "global_1",
            "context_0",
            "context_1",
            "residual_0_0",
            "residual_0_1",
            "root_projection",
            "offset_0",
            "offset_1",
            "action_projection",
            "action_0",
            "action_1",
            "action_2",
        ):
            self._core_w[name] = (
                self._pack_w(p[f"{cp}{name}_W"], transpose=False),
                self._pack_b(p[f"{cp}{name}_b"]),
            )
        self._residual_gamma = self._pack_b(p[f"{cp}residual_gamma"])

        # Tail action residual
        self._tail_h_w = self._pack_w(p["tail_action.hidden.weight"], transpose=True)
        self._tail_h_b = self._pack_b(p["tail_action.hidden.bias"])
        self._tail_o_w = self._pack_w(p["tail_action.out.weight"], transpose=True)
        self._tail_o_b = self._pack_b(p["tail_action.out.bias"])

        # Joint root trunk
        self._root_in0_w = self._pack_w(p["root_in.0.weight"], transpose=True)
        self._root_in0_b = self._pack_b(p["root_in.0.bias"])
        self._root_in2_w = self._pack_w(p["root_in.2.weight"], transpose=True)
        self._root_in2_b = self._pack_b(p["root_in.2.bias"])
        self._root_blocks = tuple(
            self._pack_film_block(f"root_blocks.{i}") for i in range(self.state_blocks)
        )
        self._root_norm_w = self._pack_b(p["root_norm.weight"])
        self._root_norm_b = self._pack_b(p["root_norm.bias"])

        # Joint action trunk
        self._act_in0_w = self._pack_w(p["action_in.0.weight"], transpose=True)
        self._act_in0_b = self._pack_b(p["action_in.0.bias"])
        self._act_in2_w = self._pack_w(p["action_in.2.weight"], transpose=True)
        self._act_in2_b = self._pack_b(p["action_in.2.bias"])
        self._action_blocks = tuple(
            self._pack_film_block(f"action_blocks.{i}") for i in range(self.action_blocks)
        )
        self._action_norm_w = self._pack_b(p["action_norm.weight"])
        self._action_norm_b = self._pack_b(p["action_norm.bias"])

        # Output heads
        self._sv0_w = self._pack_w(p["state_val_head.0.weight"], transpose=True)
        self._sv0_b = self._pack_b(p["state_val_head.0.bias"])
        self._sv2_w = self._pack_w(p["state_val_head.2.weight"], transpose=True)
        self._sv2_b = self._pack_b(p["state_val_head.2.bias"])

        self._qh_w = self._pack_w(p["q_head_hidden.weight"], transpose=True)
        self._qh_b = self._pack_b(p["q_head_hidden.bias"])
        self._qo_w = self._pack_w(p["q_head_out.weight"], transpose=True)
        self._qo_b = self._pack_b(p["q_head_out.bias"])

        if self.dual_stage_head:
            self._sg0_w = self._pack_w(p["stage_gate.0.weight"], transpose=True)
            self._sg0_b = self._pack_b(p["stage_gate.0.bias"])
            self._sg2_w = self._pack_w(p["stage_gate.2.weight"], transpose=True)
            self._sg2_b = self._pack_b(p["stage_gate.2.bias"])
            self._eh_w = self._pack_w(p["early_head_hidden.weight"], transpose=True)
            self._eh_b = self._pack_b(p["early_head_hidden.bias"])
            self._eo_w = self._pack_w(p["early_head_out.weight"], transpose=True)
            self._eo_b = self._pack_b(p["early_head_out.bias"])
            self._lh_w = self._pack_w(p["late_head_hidden.weight"], transpose=True)
            self._lh_b = self._pack_b(p["late_head_hidden.bias"])
            self._lo_w = self._pack_w(p["late_head_out.weight"], transpose=True)
            self._lo_b = self._pack_b(p["late_head_out.bias"])

        self._sp0_w = self._pack_w(p["state_prob_head.0.weight"], transpose=True)
        self._sp0_b = self._pack_b(p["state_prob_head.0.bias"])
        self._sp2_w = self._pack_w(p["state_prob_head.2.weight"], transpose=True)
        self._sp2_b = self._pack_b(p["state_prob_head.2.bias"])

        self._ap0_w = self._pack_w(p["action_prob_head.0.weight"], transpose=True)
        self._ap0_b = self._pack_b(p["action_prob_head.0.bias"])
        self._ap2_w = self._pack_w(p["action_prob_head.2.weight"], transpose=True)
        self._ap2_b = self._pack_b(p["action_prob_head.2.bias"])

    def _pack_film_block(self, prefix: str) -> tuple[np.ndarray, ...]:
        p = self.params
        return (
            self._pack_b(p[f"{prefix}.norm.weight"]),
            self._pack_b(p[f"{prefix}.norm.bias"]),
            self._pack_w(p[f"{prefix}.film.weight"], transpose=True),
            self._pack_b(p[f"{prefix}.film.bias"]),
            self._pack_w(p[f"{prefix}.fc1.weight"], transpose=True),
            self._pack_b(p[f"{prefix}.fc1.bias"]),
            self._pack_w(p[f"{prefix}.fc2.weight"], transpose=True),
            self._pack_b(p[f"{prefix}.fc2.bias"]),
        )

    @classmethod
    def load(
        cls,
        npz_path: str | Path,
        *,
        pretranspose: bool = True,
        compute_dtype: str = "float32",
    ) -> "BatchedNumpyPolicy":
        with np.load(npz_path, allow_pickle=False) as data:
            metadata = json.loads(data["__metadata__"].item())
            params = {k: np.array(data[k], copy=True) for k in data.files if k != "__metadata__"}
        for v in params.values():
            v.flags.writeable = False
        return cls(params, metadata, pretranspose=pretranspose, compute_dtype=compute_dtype)

    def _mm(self, x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        if self.compute_dtype is np.float16:
            y = (x.astype(np.float16, copy=False) @ w).astype(np.float32)
            y += b
            return y
        y = x @ w
        y += b
        return y

    def _core_linear(self, name: str, x: np.ndarray) -> np.ndarray:
        w, b = self._core_w[name]
        return self._mm(x, w, b)

    def _align_cond_state_batch(self, cond_state: np.ndarray) -> np.ndarray:
        cs = np.asarray(cond_state, dtype=np.float32)
        if cs.ndim == 1:
            cs = cs[None, :]
        d = cs.shape[1]
        if d == self.cond_state_dim:
            return cs
        if d > self.cond_state_dim:
            return cs[:, : self.cond_state_dim]
        out = np.zeros((cs.shape[0], self.cond_state_dim), dtype=np.float32)
        out[:, :d] = cs
        return out

    def _align_cond_actions_batch(self, cond_actions: np.ndarray) -> np.ndarray:
        ca = np.asarray(cond_actions, dtype=np.float32)
        if ca.ndim == 1:
            ca = ca[None, :]
        d = ca.shape[1]
        if d == self.cond_action_dim:
            return ca
        if d > self.cond_action_dim:
            return ca[:, : self.cond_action_dim]
        out = np.zeros((ca.shape[0], self.cond_action_dim), dtype=np.float32)
        out[:, :d] = ca
        return out

    def _film_block(
        self,
        blk: tuple[np.ndarray, ...],
        x: np.ndarray,
        cond_unique: np.ndarray,
        cond_is_const: bool,
        menu_idx: np.ndarray | None = None,
    ) -> np.ndarray:
        nw, nb, fw, fb, fc1w, fc1b, fc2w, fc2b = blk
        h = _layernorm(x, nw, nb)
        gb = self._mm(cond_unique, fw, fb)
        half = gb.shape[-1] // 2
        gamma_s = np.float32(1.0) + np.tanh(gb[:, :half])
        beta = gb[:, half:]
        if cond_is_const:
            h *= gamma_s
            h += beta
        elif menu_idx is not None:
            h *= gamma_s[menu_idx]
            h += beta[menu_idx]
        else:
            h *= gamma_s
            h += beta
        ff = _silu_inplace(self._mm(h, fc1w, fc1b))
        ff = self._mm(ff, fc2w, fc2b)
        ff += x
        return ff

    def _project_actions_batched(
        self,
        rows: np.ndarray,
        roles: np.ndarray,
        inventory: np.ndarray,
        pure_menu_idx: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """完全向量化的 `PublicProjector.actions`，支持 `B` 个不等长菜单单次批投影。"""
        n = len(rows)
        part = self._part
        kind = part(rows, "action_kind")
        numbers = part(rows, "action_numbers")
        card = part(rows, "selected_offer")

        select = kind[:, self._kind_select] > 0
        new = (card[:, 1] > 0) & select
        selected = card[:, 2:5].argmax(-1)
        quality = card[:, 5:7].argmax(-1)
        target = card[:, 7:14].argmax(-1)
        old = card[:, 14:21].argmax(-1)
        level = card[:, 21:28].argmax(-1)

        before = roles[pure_menu_idx, selected]
        role_inv = before[:, :84].reshape(n, 2, 7, 6)

        delta = np.zeros((n, 84), dtype=np.float32)
        sel_idx = np.flatnonzero(select)
        if sel_idx.size > 0:
            inv9 = np.float32(1.0 / 9.0)
            add_pos = quality[sel_idx] * 42 + target[sel_idx] * 6 + np.maximum(level[sel_idx] - 1, 0)
            delta[sel_idx, add_pos] += inv9
            upd_mask = ~new[sel_idx]
            if np.any(upd_mask):
                upd_idx = sel_idx[upd_mask]
                rem_pos = quality[upd_idx] * 42 + target[upd_idx] * 6 + np.maximum(old[upd_idx] - 1, 0)
                delta[upd_idx, rem_pos] -= inv9
        delta_4d = delta.reshape(n, 2, 7, 6)
        post_role_inv = role_inv + delta_4d

        # 避免构造 [n, 3, 2, 7, 6] one-hot 乘法临时张量，直接原地更新选中角色槽
        post_inv = inventory[pure_menu_idx]
        if sel_idx.size > 0:
            post_inv[sel_idx, selected[sel_idx]] += delta_4d[sel_idx] * np.float32(9.0)

        pools = before[:, 84:108].reshape(n, 12, 2).copy()
        new_idx = np.flatnonzero(new)
        if new_idx.size > 0:
            q_new = quality[new_idx]
            offset = q_new * 3
            p_sub = pools[new_idx]
            rare_cnt = p_sub[:, :3, 1].sum(axis=-1)
            comm_cnt = p_sub[:, 3:, 1].sum(axis=-1)
            pool_count = np.rint(np.where(q_new == 0, rare_cnt, comm_cnt)).astype(np.intp)
            remove_index = offset + np.rint(card[new_idx, 28] * np.float32(9.0)).astype(np.intp) - 1
            last_index = np.clip(offset + pool_count - 1, 0, 11)
            safe_remove = np.clip(remove_index, 0, 11)
            ar = np.arange(new_idx.size, dtype=np.intp)
            replacement = p_sub[ar, last_index].copy()
            p_sub[ar, safe_remove] = replacement
            p_sub[ar, last_index] = np.float32(0.0)
            pools[new_idx] = p_sub

        counts = post_role_inv * np.float32(9.0)
        target_axis = self.projector.targets.reshape(1, 1, 7, 1)
        level_axis = self.projector.levels.reshape(1, 1, 1, 6)
        summary = np.stack(
            (
                counts.sum((2, 3)),
                (counts * level_axis).sum((2, 3)),
                (counts * np.minimum(target_axis, level_axis)).sum((2, 3)),
                (counts * np.maximum(target_axis - level_axis, 0)).sum((2, 3)),
                (counts * (target_axis > level_axis)).sum((2, 3)),
            ),
            axis=-1,
        )
        pool_sum = np.stack((pools[:, :3, 0].sum(-1) * np.float32(6.0), pools[:, 3:, 0].sum(-1) * np.float32(6.0)), axis=-1)
        pool_cnt_2 = np.stack((pools[:, :3, 1].sum(-1), pools[:, 3:, 1].sum(-1)), axis=-1)
        summary = (
            np.concatenate(
                (
                    summary,
                    pool_sum[:, :, None],
                    pool_cnt_2[:, :, None],
                    (pool_sum / np.maximum(pool_cnt_2, np.float32(1.0)))[:, :, None],
                ),
                axis=-1,
            )
            / self.projector.summary_scale
        )

        after = (
            np.concatenate(
                (
                    post_role_inv.reshape(n, -1),
                    pools.reshape(n, -1),
                    before[:, 108:122],
                    summary.reshape(n, -1),
                    before[:, 138:139],
                    np.zeros((n, 1), dtype=np.float32),
                ),
                axis=-1,
            )
            * select[:, None]
        )
        semantic = np.concatenate(
            (
                kind,
                numbers[:, (0, 1, 3, 4, 5)],
                card[:, :28],
                card[:, 29:],
                part(rows, "action_option"),
                part(rows, "event_expectation"),
            ),
            axis=-1,
        )
        derived = self.projector.resources(rows, post_inv, select, new, selected, old, level)

        source = part(rows, "source")
        position = part(rows, "position")
        returns = part(rows, "return_phase")
        node_end = np.rint(position[:, 0] * np.float32(46.0)) > (self._route_len_plus_1 - 1)
        terminal = select & ((source[:, 13] > 0) | ((source[:, 11] > 0) & node_end))
        terminal |= (kind[:, self._kind_leave] > 0) & ((returns[:, 2] > 0) | ((returns[:, 0] > 0) & node_end))
        terminal |= (kind[:, self._kind_advance] > 0) & node_end
        return semantic, after, derived, selected, select, numbers[:, 5] * np.float32(6.0), terminal

    def _run_pure_roots_only(
        self,
        root_rows: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """仅运行 `pure_core` 根部编码（返回 `root_proj [B, 384]`, `packet [B, 1242]`, `roles`, `inventory`, `tokens`）。"""
        b = len(root_rows)
        roles, global_, inventory = self.projector.roots(root_rows)
        # roles: [B, 3, 140] -> 压平为 [3B, 140] 走单次 2D SGEMM
        role_2d = roles.reshape(b * 3, roles.shape[-1])
        role_h = _silu_inplace(self._core_linear("role_0", role_2d))
        role_h = _silu_inplace(self._core_linear("role_1", role_h)).reshape(b, 3, -1)
        tokens = np.concatenate((roles, role_h), axis=-1)  # [B, 3, 396]

        enc_g = _silu_inplace(self._core_linear("global_0", global_))
        enc_g = _silu_inplace(self._core_linear("global_1", enc_g))
        ctx = np.concatenate((global_, enc_g, tokens.reshape(b, -1)), axis=-1)
        ctx = _silu_inplace(self._core_linear("context_0", ctx))
        ctx = _silu_inplace(self._core_linear("context_1", ctx))

        rms_sq = np.einsum("ij,ij->i", ctx, ctx)[:, None] * np.float32(1.0 / ctx.shape[-1])
        norm = ctx * (np.float32(1.0) / np.sqrt(rms_sq + np.float32(1e-6)))
        norm *= self._residual_gamma
        res = self._core_linear("residual_0_1", _silu_inplace(self._core_linear("residual_0_0", norm)))
        res *= self._inv_sqrt2
        ctx = ctx + res

        packet = np.concatenate((ctx, global_, roles.reshape(b, -1)), axis=-1)
        root_proj = self._core_linear("root_projection", packet)
        return root_proj, packet, roles, inventory, tokens

    def _tail_domain_mask(self, root_rows: np.ndarray) -> np.ndarray:
        part = self._part
        phase = part(root_rows, "phase")
        position = part(root_rows, "position")
        returns = part(root_rows, "return_phase")
        source = part(root_rows, "source")
        wallet = part(root_rows, "wallet")
        shop = phase[:, self._phase_shop] == 1
        page = (phase[:, self._phase_page] == 1) | (phase[:, self._phase_enhance_page] == 1)
        return (
            (np.rint(position[:, 0] * np.float32(46.0)) == self._route_len_plus_1)
            & (np.rint(position[:, 1] * np.float32(20.0)) == 20)
            & (shop | (page & (source[:, 12] == 1)))
            & ((returns[:, 0] == 1) | (returns[:, 2] == 1))
            & (np.rint(wallet[:, 0] * np.float32(2000.0)) <= self.max_coins)
        )

    def _run_pure_batch(
        self,
        pure_rows: np.ndarray,
        pure_offsets: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """批量运行 Cadenza-II MediumPure + TailActionResidual。

        返回: `(root_proj [B, 384], pure_act_hidden [total_P, 128], pure_actor_q [total_P])`。
        """
        rows = np.asarray(pure_rows, dtype=np.float32)
        offsets = np.asarray(pure_offsets, dtype=np.intp)
        b = len(offsets) - 1
        if b == 0:
            return (
                np.empty((0, self.pure_root_dim), dtype=np.float32),
                np.empty((0, self.pure_action_dim), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )
        pure_counts = np.diff(offsets)
        if np.any(pure_counts <= 0):
            raise ValueError("Every menu in pure_offsets must contain at least 1 row (root row)")

        root_rows = rows[offsets[:-1]]
        root_proj, packet, roles, inventory, tokens = self._run_pure_roots_only(root_rows)
        offset = self._core_linear("offset_1", _silu_inplace(self._core_linear("offset_0", packet))).reshape(-1)

        pure_menu_idx = np.repeat(np.arange(b, dtype=np.intp), pure_counts)
        projected = self._project_actions_batched(rows, roles, inventory, pure_menu_idx)
        semantic, after, derived, selected, select, reward, terminal = projected

        own = tokens[pure_menu_idx, selected] * select[:, None]
        act_pkt = np.concatenate((semantic, own, after, derived), axis=-1)
        hidden = self._core_linear("action_projection", act_pkt)
        hidden += root_proj[pure_menu_idx]
        _silu_inplace(hidden)
        hidden = _silu_inplace(self._core_linear("action_0", hidden))
        hidden = _silu_inplace(self._core_linear("action_1", hidden))  # [total_P, 128]
        residual = self._core_linear("action_2", hidden).reshape(-1)

        base_q = (reward * self._inv_target_scale + (~terminal) * (offset[pure_menu_idx] + residual)) * self.target_scale
        base_q = np.where(terminal, reward, base_q).astype(np.float32)

        # 末商店残差头（仅在命中 tail_domain 的根上执行，批合成单次 GEMM）
        tail_mask = self._tail_domain_mask(root_rows)
        if np.any(tail_mask):
            actor_q = base_q.copy()
            tail_roots = np.flatnonzero(tail_mask)
            t_pkts: list[np.ndarray] = []
            t_slices: list[tuple[int, int]] = []
            for bi in tail_roots:
                p0 = int(offsets[bi])
                p1 = int(offsets[bi + 1])
                proj_b = (
                    semantic[p0:p1],
                    after[p0:p1],
                    derived[p0:p1],
                    selected[p0:p1],
                    select[p0:p1],
                    reward[p0:p1],
                    terminal[p0:p1],
                )
                global_tail, t_actions = self.tail_features(
                    rows[p0:p1], roles[bi : bi + 1], inventory[bi : bi + 1], proj_b, self.projector
                )
                t_pkts.append(
                    np.concatenate(
                        (
                            np.broadcast_to(global_tail, (p1 - p0, global_tail.shape[-1])),
                            t_actions,
                            base_q[p0:p1, None] * self._inv_target_scale,
                        ),
                        axis=-1,
                    )
                )
                t_slices.append((p0, p1))
            t_pkt_all = np.concatenate(t_pkts, axis=0)
            t_h = _silu_inplace(self._mm(t_pkt_all, self._tail_h_w, self._tail_h_b))
            t_corr_all = self._mm(t_h, self._tail_o_w, self._tail_o_b).reshape(-1)
            cursor = 0
            for p0, p1 in t_slices:
                cnt = p1 - p0
                tc = t_corr_all[cursor : cursor + cnt]
                actor_q[p0:p1] = np.where(terminal[p0:p1], base_q[p0:p1], base_q[p0:p1] + tc)
                cursor += cnt
        else:
            actor_q = base_q

        return root_proj.astype(np.float32, copy=False), hidden.astype(np.float32, copy=False), actor_q

    def _run_joint_root(
        self,
        root_proj: np.ndarray,
        cond_state: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        cs = self._align_cond_state_batch(cond_state)
        cond = cs[:, :4]
        cond_is_const = bool(cond.shape[0] <= 1 or np.all(cond == cond[0]))
        cond_unique = cond[:1] if cond_is_const else cond

        r = _silu_inplace(self._mm(np.concatenate((root_proj, cs), axis=-1), self._root_in0_w, self._root_in0_b))
        r = self._mm(r, self._root_in2_w, self._root_in2_b)
        for blk in self._root_blocks:
            r = self._film_block(blk, r, cond_unique, cond_is_const)
        r = _layernorm(r, self._root_norm_w, self._root_norm_b)
        return r, cond_unique, cond_is_const

    def predict_state_value_batch(
        self,
        pure_rows: np.ndarray,
        pure_offsets: np.ndarray,
        cond_state: np.ndarray,
        *,
        need_probs: bool = True,
    ) -> dict[str, np.ndarray]:
        """批量计算状态价值 `V(s)` 与可选 `[P_grad, P_must6, P_conc1]`（跳过全部动作分支，供截断滚演叶节点估值）。"""
        rows = np.asarray(pure_rows, dtype=np.float32)
        offsets = np.asarray(pure_offsets, dtype=np.intp)
        b = len(offsets) - 1
        if b == 0:
            res = {"v_state": np.empty((0,), dtype=np.float32)}
            if need_probs:
                res["state_probs"] = np.empty((0, 3), dtype=np.float32)
            return res

        root_rows = rows[offsets[:-1]]
        root_proj, *_ = self._run_pure_roots_only(root_rows)
        r, _, _ = self._run_joint_root(root_proj, cond_state)

        vs_h = _silu_inplace(self._mm(r, self._sv0_w, self._sv0_b))
        v_state = self._mm(vs_h, self._sv2_w, self._sv2_b).reshape(-1).astype(np.float32)
        out: dict[str, np.ndarray] = {"v_state": v_state}
        if need_probs:
            sp_h = _silu_inplace(self._mm(r, self._sp0_w, self._sp0_b))
            state_logits = self._mm(sp_h, self._sp2_w, self._sp2_b)
            out["state_probs"] = _sigmoid(state_logits).astype(np.float32)
        return out

    def predict_batch(
        self,
        pure_rows: np.ndarray,
        pure_offsets: np.ndarray,
        cond_state: np.ndarray,
        cond_actions: np.ndarray,
        joint_to_pure: np.ndarray,
        act_offsets: np.ndarray,
        *,
        rollout_only: bool = False,
        joint_to_pure_is_global: bool = False,
    ) -> dict[str, np.ndarray]:
        """单次向量化前向推理 `B` 个不等长联合菜单。

        参数约定：
        - `pure_rows`: `float32 [total_P, 958]`
        - `pure_offsets`: `int [B + 1]`（每菜单至少 1 行）
        - `cond_state`: `float32 [B, Ds]`（自动对齐 148/160 维）
        - `cond_actions`: `float32 [total_A, Da]`（自动对齐 68/76/80 维）
        - `joint_to_pure`: `int [total_A]`（默认菜单局部索引 `0..P_b-1` 或 `-1`）
        - `act_offsets`: `int [B + 1]`
        - `rollout_only=True`: 跳过 `state_val_head` / `state_prob_head` / `action_prob_head` 与冗余均值减法，
          直接返回 `{"scores": [total_A], "chosen": [B]}`，每菜单 `argmax` 与完整 `q` 数学等价。
        """
        p_off = np.asarray(pure_offsets, dtype=np.intp)
        a_off = np.asarray(act_offsets, dtype=np.intp)
        b = len(a_off) - 1
        if b != len(p_off) - 1:
            raise ValueError(f"Mismatched batch sizes: pure_offsets has {len(p_off)-1}, act_offsets has {b}")
        if b == 0:
            if rollout_only:
                return {"scores": np.empty((0,), dtype=np.float32), "chosen": np.empty((0,), dtype=np.int64)}
            return {
                "q": np.empty((0,), dtype=np.float32),
                "v_state": np.empty((0,), dtype=np.float32),
                "adv_delta": np.empty((0,), dtype=np.float32),
                "delta_q": np.empty((0,), dtype=np.float32),
                "state_probs": np.empty((0, 3), dtype=np.float32),
                "action_probs": np.empty((0, 3), dtype=np.float32),
            }

        act_counts = np.diff(a_off)
        act_menu_idx = np.repeat(np.arange(b, dtype=np.intp), act_counts)
        total_a = int(a_off[b])

        # 1. Cadenza-II pure_core + tail_action 批前向
        root_proj, pure_act_hidden, pure_actor_q = self._run_pure_batch(pure_rows, p_off)

        # 2. 联合根部编码 [B, W]
        r, cond_unique, cond_is_const = self._run_joint_root(root_proj, cond_state)

        # 3. 联合动作编码 [total_A, W]
        j2p = np.asarray(joint_to_pure, dtype=np.intp)
        has_pure = j2p >= 0
        all_pure = bool(np.all(has_pure))
        if joint_to_pure_is_global:
            safe_p = np.where(has_pure, j2p, 0)
        else:
            safe_p = np.where(has_pure, p_off[act_menu_idx] + j2p, 0)

        if all_pure:
            gathered_q = pure_actor_q[safe_p]
            gathered_h = pure_act_hidden[safe_p]
            prior_feat = np.empty((total_a, 2), dtype=np.float32)
            prior_feat[:, 0] = gathered_q * self._inv_target_scale
            prior_feat[:, 1] = np.float32(1.0)
        else:
            gathered_q = np.where(has_pure, pure_actor_q[safe_p], np.float32(0.0))
            gathered_h = np.where(has_pure[:, None], pure_act_hidden[safe_p], np.float32(0.0))
            prior_feat = np.empty((total_a, 2), dtype=np.float32)
            prior_feat[:, 0] = gathered_q * self._inv_target_scale
            prior_feat[:, 1] = has_pure.astype(np.float32)

        ca = self._align_cond_actions_batch(cond_actions)
        a_in = np.concatenate((r[act_menu_idx], gathered_h, prior_feat, ca), axis=-1)
        a = _silu_inplace(self._mm(a_in, self._act_in0_w, self._act_in0_b))
        a = self._mm(a, self._act_in2_w, self._act_in2_b)
        for blk in self._action_blocks:
            a = self._film_block(blk, a, cond_unique, cond_is_const, menu_idx=act_menu_idx)
        a = _layernorm(a, self._action_norm_w, self._action_norm_b)

        # 4. 动作优势头
        qh = _silu_inplace(self._mm(a, self._qh_w, self._qh_b))
        raw_delta = self._mm(qh, self._qo_w, self._qo_b).reshape(-1).astype(np.float32)
        if self.dual_stage_head:
            sg_h = _silu_inplace(self._mm(r, self._sg0_w, self._sg0_b))
            g_b = _sigmoid(self._mm(sg_h, self._sg2_w, self._sg2_b).reshape(-1)).astype(np.float32)
            g_a = g_b[act_menu_idx]
            eh = _silu_inplace(self._mm(a, self._eh_w, self._eh_b))
            raw_early = self._mm(eh, self._eo_w, self._eo_b).reshape(-1).astype(np.float32)
            lh = _silu_inplace(self._mm(a, self._lh_w, self._lh_b))
            raw_late = self._mm(lh, self._lo_w, self._lo_b).reshape(-1).astype(np.float32)
            raw_delta = (raw_delta + g_a * raw_early + (np.float32(1.0) - g_a) * raw_late).astype(np.float32)

        if all_pure:
            anchor_q = gathered_q
        else:
            pure_cnt_b = np.bincount(act_menu_idx, weights=has_pure.astype(np.float64), minlength=b)
            pure_sum_b = np.bincount(act_menu_idx, weights=gathered_q.astype(np.float64), minlength=b)
            menu_base_q_b = np.where(pure_cnt_b > 0.0, pure_sum_b / np.maximum(pure_cnt_b, 1.0), 0.0)
            anchor_q = np.where(has_pure, gathered_q, (menu_base_q_b[act_menu_idx] - 0.5).astype(np.float32)).astype(
                np.float32
            )

        if rollout_only:
            # 对同一菜单，v_state、anchor_mean、delta_mean 均为菜单常量，跳过不影响 argmax！
            scores = (self.eff_scale * anchor_q + raw_delta).astype(np.float32)
            chosen = _argmax_segmented(scores, a_off)
            return {"scores": scores, "chosen": chosen}

        # 5. 完整 Dueling 输出（含 v_state / adv_delta / state_probs / action_probs）
        vs_h = _silu_inplace(self._mm(r, self._sv0_w, self._sv0_b))
        v_state = self._mm(vs_h, self._sv2_w, self._sv2_b).reshape(-1).astype(np.float32)

        act_cnt_b = np.maximum(act_counts.astype(np.float64), 1.0)
        anchor_mean_b = (np.bincount(act_menu_idx, weights=anchor_q.astype(np.float64), minlength=b) / act_cnt_b).astype(
            np.float32
        )
        anchor_adv = (anchor_q - anchor_mean_b[act_menu_idx]).astype(np.float32)

        delta_mean_b = (
            np.bincount(act_menu_idx, weights=raw_delta.astype(np.float64), minlength=b) / act_cnt_b
        ).astype(np.float32)
        adv_delta = (raw_delta - delta_mean_b[act_menu_idx]).astype(np.float32)

        q_total = (v_state[act_menu_idx] + self.eff_scale * anchor_adv + adv_delta).astype(np.float32)

        sp_h = _silu_inplace(self._mm(r, self._sp0_w, self._sp0_b))
        state_logits = self._mm(sp_h, self._sp2_w, self._sp2_b)
        ap_h = _silu_inplace(self._mm(a, self._ap0_w, self._ap0_b))
        action_logits = self._mm(ap_h, self._ap2_w, self._ap2_b)

        return {
            "q": q_total,
            "v_state": v_state,
            "adv_delta": adv_delta,
            "delta_q": adv_delta,
            "state_probs": _sigmoid(state_logits).astype(np.float32),
            "action_probs": _sigmoid(action_logits).astype(np.float32),
        }

    def choose_actions_batch(
        self,
        pure_rows: np.ndarray,
        pure_offsets: np.ndarray,
        cond_state: np.ndarray,
        cond_actions: np.ndarray,
        joint_to_pure: np.ndarray,
        act_offsets: np.ndarray,
        *,
        joint_to_pure_is_global: bool = False,
    ) -> np.ndarray:
        """滚演极速选动作：跳过全部辅助头与冗余常数项，直接返回每菜单局部 argmax `int64 [B]`。"""
        out = self.predict_batch(
            pure_rows,
            pure_offsets,
            cond_state,
            cond_actions,
            joint_to_pure,
            act_offsets,
            rollout_only=True,
            joint_to_pure_is_global=joint_to_pure_is_global,
        )
        return out["chosen"]

    def choose_actions_pure_core_batch(
        self,
        pure_rows: np.ndarray,
        pure_offsets: np.ndarray,
        joint_to_pure: np.ndarray,
        act_offsets: np.ndarray,
        *,
        joint_to_pure_is_global: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """纯潜能主干极速滚演（完全跳过联合 FiLM 干，仅用 Cadenza-II `pure_actor_q` 选动作）。"""
        p_off = np.asarray(pure_offsets, dtype=np.intp)
        a_off = np.asarray(act_offsets, dtype=np.intp)
        b = len(a_off) - 1
        if b == 0:
            return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float32)

        act_counts = np.diff(a_off)
        act_menu_idx = np.repeat(np.arange(b, dtype=np.intp), act_counts)
        _, _, pure_actor_q = self._run_pure_batch(pure_rows, p_off)

        j2p = np.asarray(joint_to_pure, dtype=np.intp)
        has_pure = j2p >= 0
        if joint_to_pure_is_global:
            safe_p = np.where(has_pure, j2p, 0)
        else:
            safe_p = np.where(has_pure, p_off[act_menu_idx] + j2p, 0)

        if bool(np.all(has_pure)):
            scores = pure_actor_q[safe_p]
        else:
            gathered_q = np.where(has_pure, pure_actor_q[safe_p], np.float32(0.0))
            pure_cnt_b = np.bincount(act_menu_idx, weights=has_pure.astype(np.float64), minlength=b)
            pure_sum_b = np.bincount(act_menu_idx, weights=gathered_q.astype(np.float64), minlength=b)
            menu_base_q_b = np.where(pure_cnt_b > 0.0, pure_sum_b / np.maximum(pure_cnt_b, 1.0), 0.0)
            scores = np.where(has_pure, gathered_q, (menu_base_q_b[act_menu_idx] - 0.5).astype(np.float32)).astype(
                np.float32
            )
        return _argmax_segmented(scores, a_off), scores

    def predict_encoded(self, feat: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """单菜单兼容接口（与 `NumpyConditionedJointPolicy.predict_encoded` 返回结构一致）。"""
        batch = collate_encoded_menus((feat,))
        out = self.predict_batch(
            batch.pure_rows,
            batch.pure_offsets,
            batch.cond_state,
            batch.cond_actions,
            batch.joint_to_pure,
            batch.act_offsets,
            rollout_only=False,
        )
        return {
            "q": out["q"],
            "v_state": np.float32(out["v_state"][0]),
            "adv_delta": out["adv_delta"],
            "delta_q": out["delta_q"],
            "state_probs": out["state_probs"][0],
            "action_probs": out["action_probs"],
        }


__all__ = [
    "BatchEncodedMenus",
    "BatchedNumpyPolicy",
    "collate_encoded_menus",
]
