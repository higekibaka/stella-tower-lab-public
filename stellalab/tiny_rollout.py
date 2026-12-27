"""0.55M L3-Resident Pure-CPU Rollout Tiny-Net (`RolloutTinyNet` + zero-`torch` `BatchedTinyRolloutPolicy`).

Architecture (~557K params, ~2.23 MB FP32 -> 100% L3-cache resident, ~16x fewer FLOPs than 8.9M full model):
  Consumes full public features ALREADY emitted by `stella_sim_native.cpp` / `encode_joint_menu`:
    - State input:  `concat(pure_state[809], cond_state[Ds])` -> `981` when `Ds=172` (dynamic `148..172`)
    - Action input: `concat(root_h[192], pure_action[149], has_pure[1], cond_action[Da])` -> `430` when `Da=88`
      (`pure_action = 0`, `has_pure = 0` when `joint_to_pure == -1`, e.g. `BUY_NOTE`)
  Trunks:
    - Root trunk (~391K): `Linear(809 + Ds, 192) -> SiLU -> 2x FiLM/Pre-LN ResBlock(192, hidden=256, cond_dim=4) -> LayerNorm(192)`
    - Action trunk (~154K): `Linear(192 + 149 + 1 + Da, 160) -> SiLU -> 1x FiLM/Pre-LN ResBlock(160, hidden=256, cond_dim=4) -> LayerNorm(160) -> Linear(160, 1)`
    - Optional aux state head (~12.6K): `Linear(192, 64) -> SiLU -> Linear(64, 4)` for `[V, logit_grad, logit_m6, logit_c1]`

Zero-`torch` guarantee:
  Importing this module and using `BatchedTinyRolloutPolicy` or NumPy-only `export_tiny_to_npz`
  NEVER imports `torch` (safe under zero-`torch` System Python 3.12 and verified `"torch" not in sys.modules`).
  `RolloutTinyNet` / `TinyFiLMResBlock` are lazily instantiated via PEP 562 `__getattr__` on demand.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .batch_policy import (
    _argmax_segmented,
    _layernorm,
    _sigmoid,
    _silu_inplace,
    collate_encoded_menus,
)
from .features_joint import COND_ACTION_DIM, COND_STATE_DIM

PURE_STATE_DIM = 809
PURE_ACTION_DIM = 149
PURE_FEATURE_DIM = PURE_STATE_DIM + PURE_ACTION_DIM  # 958

DEFAULT_TINY_ROOT_DIM = 192
DEFAULT_TINY_ROOT_HIDDEN = 256
DEFAULT_TINY_ROOT_BLOCKS = 2
DEFAULT_TINY_ACT_DIM = 160
DEFAULT_TINY_ACT_HIDDEN = 256
DEFAULT_TINY_ACT_BLOCKS = 1
DEFAULT_TINY_AUX_HIDDEN = 64

TINY_EXPORT_FORMAT = "stella_tiny_rollout_numpy_v1"
TINY_ARCH_VERSION = "stella_tiny_rollout_mlp_v1"


def count_tiny_params(
    *,
    cond_state_dim: int = COND_STATE_DIM,
    cond_action_dim: int = COND_ACTION_DIM,
    root_dim: int = DEFAULT_TINY_ROOT_DIM,
    root_hidden: int = DEFAULT_TINY_ROOT_HIDDEN,
    root_blocks: int = DEFAULT_TINY_ROOT_BLOCKS,
    act_dim: int = DEFAULT_TINY_ACT_DIM,
    act_hidden: int = DEFAULT_TINY_ACT_HIDDEN,
    act_blocks: int = DEFAULT_TINY_ACT_BLOCKS,
    has_aux_head: bool = True,
    aux_hidden: int = DEFAULT_TINY_AUX_HIDDEN,
    pure_state_dim: int = PURE_STATE_DIM,
    pure_action_dim: int = PURE_ACTION_DIM,
) -> int:
    """Exact scalar parameter count matching both `RolloutTinyNet` and C++ `StellaTinyNNModel`."""
    def _lin(out_d: int, in_d: int) -> int:
        return out_d * in_d + out_d

    def _film_blk(dim: int, hid: int) -> int:
        return 2 * dim + _lin(dim * 2, 4) + _lin(hid, dim) + _lin(dim, hid)

    tot = _lin(root_dim, pure_state_dim + cond_state_dim)
    tot += root_blocks * _film_blk(root_dim, root_hidden)
    tot += 2 * root_dim

    tot += _lin(act_dim, root_dim + pure_action_dim + 1 + cond_action_dim)
    tot += act_blocks * _film_blk(act_dim, act_hidden)
    tot += 2 * act_dim
    tot += _lin(1, act_dim)

    if has_aux_head:
        tot += _lin(aux_hidden, root_dim) + _lin(4, aux_hidden)
    return int(tot)


def _infer_tiny_config_from_params(
    params: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Infer all architectural dims strictly from weight shapes (metadata used only as fallback)."""
    meta = dict(metadata or {})
    mk = dict(meta.get("model_kwargs") or {})

    root_in_w = np.asarray(params["root_in.weight"])
    root_dim = int(root_in_w.shape[0])
    pure_state_dim = int(mk.get("pure_state_dim", PURE_STATE_DIM))
    cond_state_dim = int(root_in_w.shape[1]) - pure_state_dim

    root_blocks = 0
    while f"root_blocks.{root_blocks}.fc1.weight" in params:
        root_blocks += 1
    root_hidden = (
        int(np.asarray(params["root_blocks.0.fc1.weight"]).shape[0])
        if root_blocks > 0
        else int(mk.get("root_hidden", DEFAULT_TINY_ROOT_HIDDEN))
    )

    act_in_w = np.asarray(params["act_in.weight"])
    act_dim = int(act_in_w.shape[0])
    pure_action_dim = int(mk.get("pure_action_dim", PURE_ACTION_DIM))
    cond_action_dim = int(act_in_w.shape[1]) - root_dim - pure_action_dim - 1

    act_blocks = 0
    while f"act_blocks.{act_blocks}.fc1.weight" in params:
        act_blocks += 1
    act_hidden = (
        int(np.asarray(params["act_blocks.0.fc1.weight"]).shape[0])
        if act_blocks > 0
        else int(mk.get("act_hidden", DEFAULT_TINY_ACT_HIDDEN))
    )

    has_aux_head = "aux_head.0.weight" in params and "aux_head.2.weight" in params
    aux_hidden = (
        int(np.asarray(params["aux_head.0.weight"]).shape[0])
        if has_aux_head
        else int(mk.get("aux_hidden", DEFAULT_TINY_AUX_HIDDEN))
    )

    return {
        "pure_state_dim": pure_state_dim,
        "pure_action_dim": pure_action_dim,
        "cond_state_dim": cond_state_dim,
        "cond_action_dim": cond_action_dim,
        "root_dim": root_dim,
        "root_hidden": root_hidden,
        "root_blocks": root_blocks,
        "act_dim": act_dim,
        "act_hidden": act_hidden,
        "act_blocks": act_blocks,
        "has_aux_head": has_aux_head,
        "aux_hidden": aux_hidden,
    }


def _align_last_dim_np(x: np.ndarray, target_dim: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    d = arr.shape[1]
    if d == target_dim:
        return arr
    if d > target_dim:
        return arr[:, :target_dim]
    out = np.zeros((arr.shape[0], target_dim), dtype=np.float32)
    out[:, :d] = arr
    return out


class BatchedTinyRolloutPolicy:
    """100% pure-NumPy, zero-`torch` batched inference engine for 0.55M Rollout Tiny-Net.

    Matches `BatchedNumpyPolicy` conventions (`choose_actions_batch`, `predict_batch`,
    `predict_state_value_batch`, `predict_encoded`) with dynamic `cond_state_dim` (`148..172`)
    and `cond_action_dim` (`68..88`) alignment and ZERO `Cadenza-II` / `PublicProjector` overhead.
    """

    is_tiny_rollout: bool = True

    def __init__(
        self,
        params: Mapping[str, np.ndarray],
        metadata: Mapping[str, Any] | None = None,
        *,
        pretranspose: bool = True,
        compute_dtype: str = "float32",
    ) -> None:
        if compute_dtype not in ("float32", "float16"):
            raise ValueError(f"Unsupported compute_dtype={compute_dtype!r}; expected 'float32' or 'float16'")
        self.compute_dtype = np.float16 if compute_dtype == "float16" else np.float32
        self.pretranspose = bool(pretranspose)
        self.params = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in params.items()}
        for v in self.params.values():
            v.flags.writeable = False
        self.metadata = dict(metadata or {})

        cfg = _infer_tiny_config_from_params(self.params, self.metadata)
        self.pure_state_dim = int(cfg["pure_state_dim"])
        self.pure_action_dim = int(cfg["pure_action_dim"])
        self.cond_state_dim = int(cfg["cond_state_dim"])
        self.cond_action_dim = int(cfg["cond_action_dim"])
        self.root_dim = int(cfg["root_dim"])
        self.root_hidden = int(cfg["root_hidden"])
        self.root_blocks = int(cfg["root_blocks"])
        self.act_dim = int(cfg["act_dim"])
        self.act_hidden = int(cfg["act_hidden"])
        self.act_blocks = int(cfg["act_blocks"])
        self.has_aux_head = bool(cfg["has_aux_head"])
        self.aux_hidden = int(cfg["aux_hidden"])
        self.param_count = count_tiny_params(**cfg)

        self._prepare_weights()

    def _pack_w(self, key: str, *, force_fp32: bool = False) -> np.ndarray:
        dt = np.float32 if force_fp32 else self.compute_dtype
        w = np.asarray(self.params[key], dtype=dt).T
        if self.pretranspose:
            w = np.ascontiguousarray(w)
        return w

    def _pack_b(self, key: str) -> np.ndarray:
        return np.ascontiguousarray(self.params[key], dtype=np.float32)

    def _pack_film_block(self, prefix: str) -> tuple[np.ndarray, ...]:
        return (
            self._pack_b(f"{prefix}.norm.weight"),
            self._pack_b(f"{prefix}.norm.bias"),
            self._pack_w(f"{prefix}.film.weight", force_fp32=True),
            self._pack_b(f"{prefix}.film.bias"),
            self._pack_w(f"{prefix}.fc1.weight"),
            self._pack_b(f"{prefix}.fc1.bias"),
            self._pack_w(f"{prefix}.fc2.weight"),
            self._pack_b(f"{prefix}.fc2.bias"),
        )

    def _prepare_weights(self) -> None:
        self._root_in_w = self._pack_w("root_in.weight")
        self._root_in_b = self._pack_b("root_in.bias")
        self._root_blks = tuple(self._pack_film_block(f"root_blocks.{i}") for i in range(self.root_blocks))
        self._root_norm_w = self._pack_b("root_norm.weight")
        self._root_norm_b = self._pack_b("root_norm.bias")

        self._act_in_w = self._pack_w("act_in.weight")
        self._act_in_b = self._pack_b("act_in.bias")
        self._act_blks = tuple(self._pack_film_block(f"act_blocks.{i}") for i in range(self.act_blocks))
        self._act_norm_w = self._pack_b("act_norm.weight")
        self._act_norm_b = self._pack_b("act_norm.bias")

        self._q_out_w = self._pack_w("q_out.weight", force_fp32=True)
        self._q_out_b = self._pack_b("q_out.bias")

        if self.has_aux_head:
            self._aux0_w = self._pack_w("aux_head.0.weight")
            self._aux0_b = self._pack_b("aux_head.0.bias")
            self._aux2_w = self._pack_w("aux_head.2.weight", force_fp32=True)
            self._aux2_b = self._pack_b("aux_head.2.bias")

    @classmethod
    def load(
        cls,
        npz_path: str | Path,
        *,
        pretranspose: bool = True,
        compute_dtype: str = "float32",
    ) -> "BatchedTinyRolloutPolicy":
        """Load exported `.npz` tiny-net weights with zero `torch` dependency."""
        with np.load(npz_path, allow_pickle=False) as data:
            metadata = json.loads(data["__metadata__"].item()) if "__metadata__" in data.files else {}
            params = {k: np.array(data[k], copy=True) for k in data.files if k != "__metadata__"}
        return cls(params, metadata, pretranspose=pretranspose, compute_dtype=compute_dtype)

    def _mm(self, x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        if w.dtype == np.float16:
            y = (x.astype(np.float16, copy=False) @ w).astype(np.float32)
            y += b
            return y
        y = x @ w
        y += b
        return y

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

    def _run_root_trunk(
        self,
        pure_rows: np.ndarray,
        pure_offsets: np.ndarray,
        cond_state: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        rows = np.asarray(pure_rows, dtype=np.float32)
        p_off = np.asarray(pure_offsets, dtype=np.intp)
        cs = _align_last_dim_np(cond_state, self.cond_state_dim)
        pure_state = rows[p_off[:-1], : self.pure_state_dim]

        cond = cs[:, :4]
        cond_is_const = bool(cond.shape[0] <= 1 or np.all(cond == cond[0]))
        cond_unique = cond[:1] if cond_is_const else cond

        r_in = np.concatenate((pure_state, cs), axis=-1)
        r = _silu_inplace(self._mm(r_in, self._root_in_w, self._root_in_b))
        for blk in self._root_blks:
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
        """Batch state-value and graduation-prob evaluation (skips action trunk)."""
        p_off = np.asarray(pure_offsets, dtype=np.intp)
        b = len(p_off) - 1
        if b == 0:
            out: dict[str, np.ndarray] = {"v_state": np.empty((0,), dtype=np.float32)}
            if need_probs:
                out["state_probs"] = np.empty((0, 3), dtype=np.float32)
            return out
        if not self.has_aux_head:
            out = {"v_state": np.zeros((b,), dtype=np.float32)}
            if need_probs:
                out["state_probs"] = np.full((b, 3), 0.5, dtype=np.float32)
            return out

        r, _, _ = self._run_root_trunk(pure_rows, p_off, cond_state)
        ah = _silu_inplace(self._mm(r, self._aux0_w, self._aux0_b))
        aux = self._mm(ah, self._aux2_w, self._aux2_b).astype(np.float32, copy=False)
        out = {"v_state": aux[:, 0].copy()}
        if need_probs:
            out["state_probs"] = _sigmoid(aux[:, 1:4]).astype(np.float32, copy=False)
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
        """Batched forward pass over `B` variable-length menus (matches `BatchedNumpyPolicy`)."""
        p_off = np.asarray(pure_offsets, dtype=np.intp).reshape(-1)
        a_off = np.asarray(act_offsets, dtype=np.intp).reshape(-1)
        b = len(a_off) - 1
        if b != len(p_off) - 1:
            raise ValueError(f"Mismatched batch sizes: pure_offsets has {len(p_off) - 1}, act_offsets has {b}")
        if b == 0:
            if rollout_only:
                return {"scores": np.empty((0,), dtype=np.float32), "chosen": np.empty((0,), dtype=np.int64)}
            return {
                "q": np.empty((0,), dtype=np.float32),
                "scores": np.empty((0,), dtype=np.float32),
                "chosen": np.empty((0,), dtype=np.int64),
                "v_state": np.empty((0,), dtype=np.float32),
                "adv_delta": np.empty((0,), dtype=np.float32),
                "delta_q": np.empty((0,), dtype=np.float32),
                "state_probs": np.empty((0, 3), dtype=np.float32),
            }

        rows = np.asarray(pure_rows, dtype=np.float32)
        act_counts = np.diff(a_off)
        act_menu_idx = np.repeat(np.arange(b, dtype=np.intp), act_counts)
        total_a = int(a_off[b])

        # 1. Root trunk [B, root_dim]
        r, cond_unique, cond_is_const = self._run_root_trunk(rows, p_off, cond_state)

        # 2. Gather pure_action[149] + has_pure[1] per joint action
        j2p = np.asarray(joint_to_pure, dtype=np.intp).reshape(-1)
        if joint_to_pure_is_global:
            valid = (j2p >= 0) & (j2p < rows.shape[0])
            safe_gp = np.where(valid, j2p, 0)
        else:
            p_cnts = np.diff(p_off)[act_menu_idx]
            valid = (j2p >= 0) & (j2p < p_cnts)
            safe_gp = np.where(valid, p_off[act_menu_idx] + j2p, 0)

        pure_act = np.zeros((total_a, self.pure_action_dim), dtype=np.float32)
        if total_a > 0 and bool(np.any(valid)):
            v_idx = np.flatnonzero(valid)
            pure_act[v_idx] = rows[safe_gp[v_idx], self.pure_state_dim : self.pure_state_dim + self.pure_action_dim]
        has_pure_col = valid.astype(np.float32)[:, None]

        ca = _align_last_dim_np(cond_actions, self.cond_action_dim)
        a_in = np.concatenate((r[act_menu_idx], pure_act, has_pure_col, ca), axis=-1)

        # 3. Action trunk [total_A, act_dim] -> raw scores [total_A]
        a = _silu_inplace(self._mm(a_in, self._act_in_w, self._act_in_b))
        for blk in self._act_blks:
            a = self._film_block(blk, a, cond_unique, cond_is_const, menu_idx=act_menu_idx)
        a = _layernorm(a, self._act_norm_w, self._act_norm_b)
        scores = self._mm(a, self._q_out_w, self._q_out_b).reshape(-1).astype(np.float32, copy=False)
        chosen = _argmax_segmented(scores, a_off)

        if rollout_only:
            return {"scores": scores, "chosen": chosen}

        # 4. Full output: centered advantage + optional aux V / state_probs
        act_cnt_b = np.maximum(act_counts.astype(np.float64), 1.0)
        score_mean_b = (
            np.bincount(act_menu_idx, weights=scores.astype(np.float64), minlength=b) / act_cnt_b
        ).astype(np.float32)
        adv_delta = (scores - score_mean_b[act_menu_idx]).astype(np.float32)

        if self.has_aux_head:
            ah = _silu_inplace(self._mm(r, self._aux0_w, self._aux0_b))
            aux = self._mm(ah, self._aux2_w, self._aux2_b).astype(np.float32, copy=False)
            v_state = aux[:, 0].copy()
            state_probs = _sigmoid(aux[:, 1:4]).astype(np.float32, copy=False)
            q_total = (v_state[act_menu_idx] + adv_delta).astype(np.float32)
        else:
            v_state = np.zeros((b,), dtype=np.float32)
            state_probs = np.full((b, 3), 0.5, dtype=np.float32)
            q_total = scores.copy()

        return {
            "q": q_total,
            "scores": scores,
            "chosen": chosen,
            "v_state": v_state,
            "adv_delta": adv_delta,
            "delta_q": adv_delta,
            "state_probs": state_probs,
        }

    forward_batch = predict_batch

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
        """Fast rollout action selection returning menu-local argmax `int64[B]`."""
        return self.predict_batch(
            pure_rows,
            pure_offsets,
            cond_state,
            cond_actions,
            joint_to_pure,
            act_offsets,
            rollout_only=True,
            joint_to_pure_is_global=joint_to_pure_is_global,
        )["chosen"]

    def predict_encoded(self, feat: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Single-menu convenience wrapper matching `BatchedNumpyPolicy.predict_encoded`."""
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
            "scores": out["scores"],
            "v_state": np.float32(out["v_state"][0]),
            "adv_delta": out["adv_delta"],
            "delta_q": out["delta_q"],
            "state_probs": out["state_probs"][0],
        }


def export_tiny_to_npz(
    model_or_pt: Any,
    npz_path: str | Path,
    *,
    model_id: str = "stella_tiny_rollout_v1",
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export a `RolloutTinyNet`, `.pt` checkpoint, `BatchedTinyRolloutPolicy`, or numpy param dict to `.npz`.

    Zero-`torch` safe when passed a `BatchedTinyRolloutPolicy`, `Mapping[str, np.ndarray]`, or `.npz` path.
    Lazily imports `torch` only when given a PyTorch `nn.Module` or `.pt` file path.
    """
    out_path = Path(npz_path)
    source_meta: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}

    if isinstance(model_or_pt, BatchedTinyRolloutPolicy):
        source_meta = dict(model_or_pt.metadata)
        arrays = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in model_or_pt.params.items()}
    elif isinstance(model_or_pt, Mapping):
        for k, v in model_or_pt.items():
            if k == "__metadata__":
                continue
            arr = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
            arrays[str(k)] = np.ascontiguousarray(arr, dtype=np.float32)
    elif isinstance(model_or_pt, (str, Path)):
        src_p = Path(model_or_pt)
        if not src_p.is_file():
            raise FileNotFoundError(f"Tiny checkpoint not found: {src_p}")
        if src_p.suffix.lower() == ".npz":
            with np.load(src_p, allow_pickle=False) as data:
                if "__metadata__" in data.files:
                    source_meta = json.loads(data["__metadata__"].item())
                arrays = {k: np.ascontiguousarray(data[k], dtype=np.float32) for k in data.files if k != "__metadata__"}
        else:
            import torch

            saved = torch.load(src_p, map_location="cpu", weights_only=True)
            sd = saved["state_dict"] if isinstance(saved, Mapping) and "state_dict" in saved else saved
            if isinstance(saved, Mapping):
                source_meta = dict(saved.get("meta") or {})
                if "model_kwargs" in saved:
                    source_meta["model_kwargs"] = dict(saved["model_kwargs"])
            source_meta["source_pt_sha256"] = hashlib.sha256(src_p.read_bytes()).hexdigest()
            for k, v in sd.items():
                arrays[str(k)] = np.ascontiguousarray(v.detach().cpu().numpy(), dtype=np.float32)
    elif hasattr(model_or_pt, "state_dict"):
        sd = model_or_pt.state_dict()
        for k, v in sd.items():
            arrays[str(k)] = np.ascontiguousarray(v.detach().cpu().numpy(), dtype=np.float32)
        if hasattr(model_or_pt, "model_kwargs"):
            source_meta["model_kwargs"] = dict(model_or_pt.model_kwargs)
    else:
        raise TypeError(f"Unsupported model_or_pt type: {type(model_or_pt).__name__}")

    cfg = _infer_tiny_config_from_params(arrays, source_meta)
    param_count = count_tiny_params(**cfg)
    meta: dict[str, Any] = {
        "export_format": TINY_EXPORT_FORMAT,
        "architecture": TINY_ARCH_VERSION,
        "model_id": str(model_id),
        "model_kwargs": cfg,
        "cond_state_dim": int(cfg["cond_state_dim"]),
        "cond_action_dim": int(cfg["cond_action_dim"]),
        "param_count": param_count,
    }
    if source_meta:
        for k, v in source_meta.items():
            if k not in ("export_format", "architecture", "model_kwargs", "cond_state_dim", "cond_action_dim", "param_count"):
                meta[k] = v
    if metadata:
        meta.update(dict(metadata))

    arrays["__metadata__"] = np.asarray(json.dumps(meta, ensure_ascii=False))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".npz.tmp")
    with tmp_path.open("wb") as f:
        np.savez(f, **arrays)
    tmp_path.replace(out_path)

    meta["npz_sha256"] = hashlib.sha256(out_path.read_bytes()).hexdigest()
    meta["npz_bytes"] = int(out_path.stat().st_size)
    return meta


# ============================================================================
# Lazy PyTorch Model Definitions (PEP 562 — NEVER imported unless accessed)
# ============================================================================

def _build_torch_classes() -> tuple[type, type]:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F

    class TinyFiLMResBlock(nn.Module):
        """Compact Pre-LN FiLM residual block (arbitrary `dim` and `hidden`, `cond_dim=4`)."""

        def __init__(self, dim: int, hidden: int = 256, cond_dim: int = 4) -> None:
            super().__init__()
            self.dim = int(dim)
            self.hidden = int(hidden)
            self.cond_dim = int(cond_dim)
            self.norm = nn.LayerNorm(self.dim)
            self.film = nn.Linear(self.cond_dim, self.dim * 2)
            self.fc1 = nn.Linear(self.dim, self.hidden)
            self.fc2 = nn.Linear(self.hidden, self.dim)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

        def forward(
            self,
            x: Tensor,
            cond: Tensor,
            menu_idx: Tensor | None = None,
        ) -> Tensor:
            h = self.norm(x)
            gb = self.film(cond)
            gamma, beta = gb.chunk(2, dim=-1)
            gamma_s = 1.0 + torch.tanh(gamma)
            if menu_idx is not None:
                h = h * gamma_s[menu_idx] + beta[menu_idx]
            else:
                h = h * gamma_s + beta
            return x + self.fc2(F.silu(self.fc1(h)))

    class RolloutTinyNet(nn.Module):
        """0.55M L3-resident structured rollout MLP consuming raw 809+Ds / 149+1+Da public features."""

        architecture = TINY_ARCH_VERSION

        def __init__(
            self,
            *,
            cond_state_dim: int = COND_STATE_DIM,
            cond_action_dim: int = COND_ACTION_DIM,
            root_dim: int = DEFAULT_TINY_ROOT_DIM,
            root_hidden: int = DEFAULT_TINY_ROOT_HIDDEN,
            root_blocks: int = DEFAULT_TINY_ROOT_BLOCKS,
            act_dim: int = DEFAULT_TINY_ACT_DIM,
            act_hidden: int = DEFAULT_TINY_ACT_HIDDEN,
            act_blocks: int = DEFAULT_TINY_ACT_BLOCKS,
            has_aux_head: bool = True,
            aux_hidden: int = DEFAULT_TINY_AUX_HIDDEN,
            pure_state_dim: int = PURE_STATE_DIM,
            pure_action_dim: int = PURE_ACTION_DIM,
        ) -> None:
            super().__init__()
            self.pure_state_dim = int(pure_state_dim)
            self.pure_action_dim = int(pure_action_dim)
            self.cond_state_dim = int(cond_state_dim)
            self.cond_action_dim = int(cond_action_dim)
            self.root_dim = int(root_dim)
            self.root_hidden = int(root_hidden)
            self.root_blocks_count = int(root_blocks)
            self.act_dim = int(act_dim)
            self.act_hidden = int(act_hidden)
            self.act_blocks_count = int(act_blocks)
            self.has_aux_head = bool(has_aux_head)
            self.aux_hidden = int(aux_hidden)

            # Root trunk: Linear(809 + Ds, 192) -> SiLU -> 2x FiLM ResBlock(192, 256, 4) -> LN(192)
            self.root_in = nn.Linear(self.pure_state_dim + self.cond_state_dim, self.root_dim)
            self.root_blocks = nn.ModuleList(
                TinyFiLMResBlock(self.root_dim, hidden=self.root_hidden, cond_dim=4)
                for _ in range(self.root_blocks_count)
            )
            self.root_norm = nn.LayerNorm(self.root_dim)

            # Action trunk: Linear(192 + 149 + 1 + Da, 160) -> SiLU -> 1x FiLM ResBlock(160, 256, 4) -> LN(160) -> Linear(160, 1)
            self.act_in = nn.Linear(
                self.root_dim + self.pure_action_dim + 1 + self.cond_action_dim,
                self.act_dim,
            )
            self.act_blocks = nn.ModuleList(
                TinyFiLMResBlock(self.act_dim, hidden=self.act_hidden, cond_dim=4)
                for _ in range(self.act_blocks_count)
            )
            self.act_norm = nn.LayerNorm(self.act_dim)
            self.q_out = nn.Linear(self.act_dim, 1)

            # Optional aux state value/prob head: [V, logit_grad, logit_m6, logit_c1]
            if self.has_aux_head:
                self.aux_head = nn.Sequential(
                    nn.Linear(self.root_dim, self.aux_hidden),
                    nn.SiLU(),
                    nn.Linear(self.aux_hidden, 4),
                )
            else:
                self.aux_head = None

        @property
        def model_kwargs(self) -> dict[str, Any]:
            return {
                "pure_state_dim": self.pure_state_dim,
                "pure_action_dim": self.pure_action_dim,
                "cond_state_dim": self.cond_state_dim,
                "cond_action_dim": self.cond_action_dim,
                "root_dim": self.root_dim,
                "root_hidden": self.root_hidden,
                "root_blocks": self.root_blocks_count,
                "act_dim": self.act_dim,
                "act_hidden": self.act_hidden,
                "act_blocks": self.act_blocks_count,
                "has_aux_head": self.has_aux_head,
                "aux_hidden": self.aux_hidden,
            }

        @property
        def param_count(self) -> int:
            return sum(p.numel() for p in self.parameters())

        @staticmethod
        def _align_last_dim(x: Tensor, target_dim: int) -> Tensor:
            d = int(x.shape[-1])
            if d == target_dim:
                return x
            if d > target_dim:
                return x[..., :target_dim]
            pad = torch.zeros((*x.shape[:-1], target_dim - d), dtype=x.dtype, device=x.device)
            return torch.cat((x, pad), dim=-1)

        def forward_prepacked(
            self,
            pure_state: Tensor,         # [B, 809]
            cond_state: Tensor,         # [B, Ds]
            pure_action: Tensor,        # [total_A, 149]
            has_pure: Tensor,           # [total_A] float (0.0 or 1.0)
            cond_actions: Tensor,       # [total_A, Da]
            act_menu_idx: Tensor,       # [total_A] long (0..B-1)
            act_counts: Tensor,         # [B] long
            *,
            rollout_only: bool = False,
        ) -> dict[str, Tensor]:
            b = int(pure_state.shape[0])
            cs = self._align_last_dim(cond_state.float(), self.cond_state_dim)
            ca = self._align_last_dim(cond_actions.float(), self.cond_action_dim)
            ps = pure_state.float()[:, : self.pure_state_dim]
            pa = pure_action.float()[:, : self.pure_action_dim]
            hp = has_pure.float().reshape(-1, 1)
            cond4 = cs[:, :4]

            r = F.silu(self.root_in(torch.cat((ps, cs), dim=-1)))
            for blk in self.root_blocks:
                r = blk(r, cond4)
            r = self.root_norm(r)

            a_in = torch.cat((r[act_menu_idx], pa, hp, ca), dim=-1)
            a = F.silu(self.act_in(a_in))
            for blk in self.act_blocks:
                a = blk(a, cond4, menu_idx=act_menu_idx)
            a = self.act_norm(a)
            scores = self.q_out(a).squeeze(-1)

            if rollout_only:
                return {"scores": scores}

            # Centered menu advantage
            sum_s = torch.zeros(b, dtype=scores.dtype, device=scores.device)
            sum_s.index_add_(0, act_menu_idx, scores)
            mean_s = sum_s / act_counts.to(scores.dtype).clamp_min(1.0)
            adv_delta = scores - mean_s[act_menu_idx]

            if self.has_aux_head and self.aux_head is not None:
                aux = self.aux_head(r)
                v_state = aux[:, 0]
                state_logits = aux[:, 1:4]
                state_probs = torch.sigmoid(state_logits)
                q_total = v_state[act_menu_idx] + adv_delta
            else:
                v_state = torch.zeros(b, dtype=scores.dtype, device=scores.device)
                state_logits = torch.zeros((b, 3), dtype=scores.dtype, device=scores.device)
                state_probs = torch.full((b, 3), 0.5, dtype=scores.dtype, device=scores.device)
                q_total = scores

            return {
                "q": q_total,
                "scores": scores,
                "v_state": v_state,
                "adv_delta": adv_delta,
                "state_logits": state_logits,
                "state_probs": state_probs,
            }

        def forward(
            self,
            pure_rows: Tensor,
            pure_offsets: Tensor,
            cond_state: Tensor,
            cond_actions: Tensor,
            joint_to_pure: Tensor,
            act_offsets: Tensor,
            *,
            rollout_only: bool = False,
            joint_to_pure_is_global: bool = False,
        ) -> dict[str, Tensor]:
            dev = pure_rows.device
            p_off = pure_offsets.to(device=dev, dtype=torch.long).reshape(-1)
            a_off = act_offsets.to(device=dev, dtype=torch.long).reshape(-1)
            b = int(a_off.numel()) - 1
            if b == 0:
                empty_f = torch.empty(0, dtype=torch.float32, device=dev)
                if rollout_only:
                    return {"scores": empty_f}
                return {
                    "q": empty_f,
                    "scores": empty_f,
                    "v_state": empty_f,
                    "adv_delta": empty_f,
                    "state_logits": torch.empty((0, 3), dtype=torch.float32, device=dev),
                    "state_probs": torch.empty((0, 3), dtype=torch.float32, device=dev),
                }

            act_counts = a_off[1:] - a_off[:-1]
            act_menu_idx = torch.repeat_interleave(torch.arange(b, device=dev, dtype=torch.long), act_counts)
            pure_state = pure_rows[p_off[:-1], : self.pure_state_dim]

            j2p = joint_to_pure.to(device=dev, dtype=torch.long).reshape(-1)
            if joint_to_pure_is_global:
                valid = (j2p >= 0) & (j2p < pure_rows.shape[0])
                safe_gp = torch.where(valid, j2p, torch.zeros_like(j2p))
            else:
                p_cnts = (p_off[1:] - p_off[:-1])[act_menu_idx]
                valid = (j2p >= 0) & (j2p < p_cnts)
                safe_gp = torch.where(valid, p_off[act_menu_idx] + j2p, torch.zeros_like(j2p))

            gathered_pa = pure_rows[safe_gp, self.pure_state_dim : self.pure_state_dim + self.pure_action_dim]
            pure_action = torch.where(valid.unsqueeze(-1), gathered_pa, torch.zeros_like(gathered_pa))
            has_pure = valid.float()

            return self.forward_prepacked(
                pure_state,
                cond_state,
                pure_action,
                has_pure,
                cond_actions,
                act_menu_idx,
                act_counts,
                rollout_only=rollout_only,
            )

        @torch.no_grad()
        def choose_actions_batch(
            self,
            pure_rows: np.ndarray | Tensor,
            pure_offsets: np.ndarray | Tensor,
            cond_state: np.ndarray | Tensor,
            cond_actions: np.ndarray | Tensor,
            joint_to_pure: np.ndarray | Tensor,
            act_offsets: np.ndarray | Tensor,
            *,
            joint_to_pure_is_global: bool = False,
        ) -> np.ndarray:
            """Drop-in rollout helper compatible with `rollout_handles_lockstep`."""
            first_p = next(self.parameters(), None)
            dev = first_p.device if first_p is not None else torch.device("cpu")
            pr = pure_rows if isinstance(pure_rows, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(pure_rows, dtype=np.float32))
            po = pure_offsets if isinstance(pure_offsets, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(pure_offsets, dtype=np.int64))
            cs = cond_state if isinstance(cond_state, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(cond_state, dtype=np.float32))
            ca = cond_actions if isinstance(cond_actions, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(cond_actions, dtype=np.float32))
            j2p = joint_to_pure if isinstance(joint_to_pure, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(joint_to_pure, dtype=np.int64))
            ao = act_offsets if isinstance(act_offsets, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(act_offsets, dtype=np.int64))

            out = self.forward(
                pr.to(dev), po.to(dev), cs.to(dev), ca.to(dev), j2p.to(dev), ao.to(dev),
                rollout_only=True, joint_to_pure_is_global=joint_to_pure_is_global,
            )
            scores_np = out["scores"].detach().cpu().numpy().astype(np.float32, copy=False)
            ao_np = ao.detach().cpu().numpy() if isinstance(ao, torch.Tensor) else np.asarray(act_offsets)
            return _argmax_segmented(scores_np, ao_np)

        def to_numpy_policy(
            self,
            *,
            metadata: Mapping[str, Any] | None = None,
            pretranspose: bool = True,
            compute_dtype: str = "float32",
        ) -> BatchedTinyRolloutPolicy:
            params = {
                k: v.detach().cpu().numpy().astype(np.float32, copy=True)
                for k, v in self.state_dict().items()
            }
            meta = {"model_kwargs": self.model_kwargs, "architecture": self.architecture}
            if metadata:
                meta.update(dict(metadata))
            return BatchedTinyRolloutPolicy(
                params, meta, pretranspose=pretranspose, compute_dtype=compute_dtype
            )

    return TinyFiLMResBlock, RolloutTinyNet


def __getattr__(name: str) -> Any:
    if name in ("TinyFiLMResBlock", "RolloutTinyNet"):
        try:
            blk_cls, net_cls = _build_torch_classes()
        except ImportError as exc:
            raise ImportError(
                f"{name} requires PyTorch (use BatchedTinyRolloutPolicy or NativeTinyNNModel for zero-torch CPU inference)"
            ) from exc
        globals()["TinyFiLMResBlock"] = blk_cls
        globals()["RolloutTinyNet"] = net_cls
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BatchedTinyRolloutPolicy",
    "DEFAULT_TINY_ACT_BLOCKS",
    "DEFAULT_TINY_ACT_DIM",
    "DEFAULT_TINY_ACT_HIDDEN",
    "DEFAULT_TINY_AUX_HIDDEN",
    "DEFAULT_TINY_ROOT_BLOCKS",
    "DEFAULT_TINY_ROOT_DIM",
    "DEFAULT_TINY_ROOT_HIDDEN",
    "PURE_ACTION_DIM",
    "PURE_FEATURE_DIM",
    "PURE_STATE_DIM",
    "RolloutTinyNet",
    "TINY_ARCH_VERSION",
    "TINY_EXPORT_FORMAT",
    "TinyFiLMResBlock",
    "count_tiny_params",
    "export_tiny_to_npz",
]
