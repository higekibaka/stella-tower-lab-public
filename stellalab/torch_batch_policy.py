"""CUDA FP16-GEMM + FP32-Accumulation Batched Policy loading official .npz weights.

Zero dependency on Cadenza-II.pt; mathematically matches BatchedNumpyPolicy (stellalab/batch_policy.py)
while running full PublicProjector + tail_features + Cadenza-II pure_core + FiLM joint trunk on CUDA
with FP16 Tensor Core GEMMs and FP32 LayerNorm / RMSNorm / reductions / prior_scale / Q accumulation.

NOTE: Kept intentionally lazy (NOT imported in stellalab/__init__.py) so zero-torch callers
(e.g. MaaStellaSora system Python) never fail on missing PyTorch.
"""
from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from stellalab import MAA_NEURAL_ROOT
from stellalab.batch_policy import collate_encoded_menus


@lru_cache(maxsize=1)
def _load_pure_meta():
    maa_parent = str(MAA_NEURAL_ROOT.parent)
    if maa_parent not in sys.path:
        sys.path.insert(0, maa_parent)
    from climb_tower_neural.critic._projection import PublicProjector
    from climb_tower_neural.critic._tail_projection import _QUOTE_PRICES
    from climb_tower_neural.critic.features import KINDS, PHASES, THRESHOLDS, _slices
    from climb_tower_neural.critic.vendor import stella_sim as sim

    return PublicProjector(), _QUOTE_PRICES, KINDS, PHASES, THRESHOLDS, dict(_slices), sim


def _to_float_scalar(v: Any) -> float:
    if isinstance(v, torch.Tensor):
        return float(v.detach().reshape(-1)[0].item())
    return float(np.asarray(v).reshape(-1)[0])


def _to_int_scalar(v: Any) -> int:
    if isinstance(v, torch.Tensor):
        return int(v.detach().reshape(-1)[0].item())
    return int(np.asarray(v).reshape(-1)[0])


class BatchedTorchPolicy:
    """High-throughput PyTorch CUDA FP16/FP32 batched policy compatible with BatchedNumpyPolicy."""

    def __init__(
        self,
        params: Mapping[str, np.ndarray | Tensor],
        metadata: Mapping[str, Any],
        *,
        device: str | torch.device = "cuda",
        use_fp16_gemm: bool = True,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.use_fp16_gemm = bool(use_fp16_gemm and self.device.type == "cuda")
        self.gemm_dtype = torch.float16 if self.use_fp16_gemm else torch.float32
        self.params = dict(params)
        self.metadata = dict(metadata)

        mk = self.metadata["model_kwargs"]
        self.width = int(mk["width"])
        self.state_blocks = int(mk["state_blocks"])
        self.action_blocks = int(mk["action_blocks"])

        cp = "pure_core.structured_core.weights."
        self.pure_root_dim = (
            int(self.params[f"{cp}root_projection_W"].shape[1])
            if f"{cp}root_projection_W" in self.params
            else 384
        )
        self.pure_action_dim = (
            int(self.params[f"{cp}action_2_W"].shape[0])
            if f"{cp}action_2_W" in self.params
            else 128
        )
        self.cond_state_dim = (
            int(self.params["root_in.0.weight"].shape[1]) - self.pure_root_dim
            if "root_in.0.weight" in self.params
            else int(self.metadata.get("cond_state_dim", 148))
        )
        self.cond_action_dim = (
            int(self.params["action_in.0.weight"].shape[1]) - self.width - self.pure_action_dim - 2
            if "action_in.0.weight" in self.params
            else int(self.metadata.get("cond_action_dim", 68))
        )
        self.dual_stage_head = "early_head_out.weight" in self.params

        proj, quote_prices, kinds, phases, thresholds, slices_map, sim = _load_pure_meta()
        self._S = slices_map
        self._kind_select = kinds.index("SELECT")
        self._kind_buy = kinds.index("BUY")
        self._kind_enhance = kinds.index("ENHANCE")
        self._kind_restock = kinds.index("RESTOCK")
        self._kind_leave = kinds.index("LEAVE")
        self._kind_open_shop = kinds.index("OPEN_SHOP")
        self._kind_advance = kinds.index("ADVANCE")
        self._kind_event_opt = kinds.index("EVENT_OPTION")
        self._kind_skip_event = kinds.index("SKIP_EVENT")
        self._phase_shop = phases.index("SHOP")
        self._phase_page = phases.index("PAGE")
        self._phase_enhance_page = phases.index("ENHANCE_PAGE")
        self._route_len = len(sim.ROUTE)
        self._route_len_plus_1 = len(sim.ROUTE) + 1
        self._pos_floor_col = int(self._S["position"].start) + 1

        self._inv_sqrt2 = float(1.0 / math.sqrt(2.0))
        self.max_coins = _to_int_scalar(self.params["tail_action.max_coins_value"])
        self.target_scale = 20.0
        self._inv_target_scale = 1.0 / 20.0
        p_scale = _to_float_scalar(self.params["prior_scale"])
        self.eff_scale = float(np.clip(p_scale, 0.8, 5.0))

        # Static projector tensors on device (FP32)
        dev = self.device
        self._targets = torch.tensor(proj.targets, dtype=torch.float32, device=dev)  # [1,1,1,7,1]
        self._levels = torch.tensor(proj.levels, dtype=torch.float32, device=dev)    # [1,1,1,1,6]
        self._prices = torch.tensor(proj.prices, dtype=torch.float32, device=dev)
        self._drink_prices = torch.tensor(proj.drink_prices, dtype=torch.float32, device=dev)
        self._role_cutoff = torch.tensor(proj.role_cutoff, dtype=torch.float32, device=dev)
        self._role_multiplier = torch.tensor(proj.role_multiplier, dtype=torch.float32, device=dev)
        self._bonus_prob = torch.tensor(proj.bonus_probability, dtype=torch.float32, device=dev)
        self._route_table = torch.tensor(proj.route_table, dtype=torch.float32, device=dev)
        self._event_prob = torch.tensor(proj.event_probability, dtype=torch.float32, device=dev)
        self._event_delta = torch.tensor(proj.event_delta, dtype=torch.float32, device=dev)
        self._main_flag = torch.tensor(proj.main_flag, dtype=torch.float32, device=dev)
        self._summary_scale = torch.tensor(proj.summary_scale, dtype=torch.float32, device=dev)
        self._thresholds = torch.tensor(thresholds, dtype=torch.float32, device=dev)
        self._quote_prices = torch.tensor(quote_prices, dtype=torch.float32, device=dev)
        self._target_axis_4d = self._targets.reshape(1, 1, 7, 1)
        self._level_axis_4d = self._levels.reshape(1, 1, 1, 6)
        self._eye2 = torch.eye(2, dtype=torch.float32, device=dev)
        self._eye3 = torch.eye(3, dtype=torch.float32, device=dev)
        self._eye6 = torch.eye(6, dtype=torch.float32, device=dev)
        self._three = torch.tensor(3.0, dtype=torch.float32, device=dev)
        self._inf_pos = torch.tensor(float("inf"), dtype=torch.float32, device=dev)
        self._inf_neg = torch.tensor(float("-inf"), dtype=torch.float32, device=dev)

        self._prepare_weights()

    def _pack_w(self, arr: np.ndarray | Tensor, *, transpose: bool = False, fp32: bool = False) -> Tensor:
        dt = torch.float32 if fp32 else self.gemm_dtype
        if isinstance(arr, torch.Tensor):
            t = arr.detach().to(device=self.device, dtype=dt)
            if transpose:
                t = t.t()
            return t.contiguous().clone()
        a = np.asarray(arr, dtype=np.float32)
        if transpose:
            a = a.T
        return torch.tensor(np.ascontiguousarray(a), dtype=dt, device=self.device)

    def _pack_b(self, arr: np.ndarray | Tensor) -> Tensor:
        if isinstance(arr, torch.Tensor):
            return arr.detach().to(device=self.device, dtype=torch.float32).contiguous().clone()
        return torch.tensor(np.ascontiguousarray(arr, dtype=np.float32), dtype=torch.float32, device=self.device)

    def _prepare_weights(self) -> None:
        p = self.params
        cp = "pure_core.structured_core.weights."

        # Keep heavy GEMMs in FP16 (on CUDA); keep tiny scalar output heads & FiLM 4->768 in FP32
        fp32_core_layers = {"offset_1", "action_2"}
        self._core_w: dict[str, tuple[Tensor, Tensor, bool]] = {}
        for name in (
            "role_0", "role_1", "global_0", "global_1",
            "context_0", "context_1", "residual_0_0", "residual_0_1",
            "root_projection", "offset_0", "offset_1",
            "action_projection", "action_0", "action_1", "action_2",
        ):
            is_fp32 = name in fp32_core_layers
            self._core_w[name] = (
                self._pack_w(p[f"{cp}{name}_W"], transpose=False, fp32=is_fp32),
                self._pack_b(p[f"{cp}{name}_b"]),
                is_fp32,
            )
        self._residual_gamma = self._pack_b(p[f"{cp}residual_gamma"])

        # Tail action residual
        self._tail_h_w = self._pack_w(p["tail_action.hidden.weight"], transpose=True, fp32=False)
        self._tail_h_b = self._pack_b(p["tail_action.hidden.bias"])
        self._tail_o_w = self._pack_w(p["tail_action.out.weight"], transpose=True, fp32=True)
        self._tail_o_b = self._pack_b(p["tail_action.out.bias"])

        # Joint root trunk
        self._root_in0_w = self._pack_w(p["root_in.0.weight"], transpose=True, fp32=False)
        self._root_in0_b = self._pack_b(p["root_in.0.bias"])
        self._root_in2_w = self._pack_w(p["root_in.2.weight"], transpose=True, fp32=False)
        self._root_in2_b = self._pack_b(p["root_in.2.bias"])
        self._root_blocks = tuple(self._pack_film_block(f"root_blocks.{i}") for i in range(self.state_blocks))
        self._root_norm_w = self._pack_b(p["root_norm.weight"])
        self._root_norm_b = self._pack_b(p["root_norm.bias"])

        # Joint action trunk
        self._act_in0_w = self._pack_w(p["action_in.0.weight"], transpose=True, fp32=False)
        self._act_in0_b = self._pack_b(p["action_in.0.bias"])
        self._act_in2_w = self._pack_w(p["action_in.2.weight"], transpose=True, fp32=False)
        self._act_in2_b = self._pack_b(p["action_in.2.bias"])
        self._action_blocks = tuple(self._pack_film_block(f"action_blocks.{i}") for i in range(self.action_blocks))
        self._action_norm_w = self._pack_b(p["action_norm.weight"])
        self._action_norm_b = self._pack_b(p["action_norm.bias"])

        # Output heads (hidden FP16, tiny scalar/3-dim output FP32)
        self._sv0_w = self._pack_w(p["state_val_head.0.weight"], transpose=True, fp32=False)
        self._sv0_b = self._pack_b(p["state_val_head.0.bias"])
        self._sv2_w = self._pack_w(p["state_val_head.2.weight"], transpose=True, fp32=True)
        self._sv2_b = self._pack_b(p["state_val_head.2.bias"])

        self._qh_w = self._pack_w(p["q_head_hidden.weight"], transpose=True, fp32=False)
        self._qh_b = self._pack_b(p["q_head_hidden.bias"])
        self._qo_w = self._pack_w(p["q_head_out.weight"], transpose=True, fp32=True)
        self._qo_b = self._pack_b(p["q_head_out.bias"])

        if self.dual_stage_head:
            self._sg0_w = self._pack_w(p["stage_gate.0.weight"], transpose=True, fp32=True)
            self._sg0_b = self._pack_b(p["stage_gate.0.bias"])
            self._sg2_w = self._pack_w(p["stage_gate.2.weight"], transpose=True, fp32=True)
            self._sg2_b = self._pack_b(p["stage_gate.2.bias"])
            self._eh_w = self._pack_w(p["early_head_hidden.weight"], transpose=True, fp32=False)
            self._eh_b = self._pack_b(p["early_head_hidden.bias"])
            self._eo_w = self._pack_w(p["early_head_out.weight"], transpose=True, fp32=True)
            self._eo_b = self._pack_b(p["early_head_out.bias"])
            self._lh_w = self._pack_w(p["late_head_hidden.weight"], transpose=True, fp32=False)
            self._lh_b = self._pack_b(p["late_head_hidden.bias"])
            self._lo_w = self._pack_w(p["late_head_out.weight"], transpose=True, fp32=True)
            self._lo_b = self._pack_b(p["late_head_out.bias"])

        self._sp0_w = self._pack_w(p["state_prob_head.0.weight"], transpose=True, fp32=False)
        self._sp0_b = self._pack_b(p["state_prob_head.0.bias"])
        self._sp2_w = self._pack_w(p["state_prob_head.2.weight"], transpose=True, fp32=True)
        self._sp2_b = self._pack_b(p["state_prob_head.2.bias"])

        self._ap0_w = self._pack_w(p["action_prob_head.0.weight"], transpose=True, fp32=False)
        self._ap0_b = self._pack_b(p["action_prob_head.0.bias"])
        self._ap2_w = self._pack_w(p["action_prob_head.2.weight"], transpose=True, fp32=True)
        self._ap2_b = self._pack_b(p["action_prob_head.2.bias"])

    def _pack_film_block(self, prefix: str) -> tuple[Tensor, ...]:
        p = self.params
        return (
            self._pack_b(p[f"{prefix}.norm.weight"]),
            self._pack_b(p[f"{prefix}.norm.bias"]),
            self._pack_w(p[f"{prefix}.film.weight"], transpose=True, fp32=True),
            self._pack_b(p[f"{prefix}.film.bias"]),
            self._pack_w(p[f"{prefix}.fc1.weight"], transpose=True, fp32=False),
            self._pack_b(p[f"{prefix}.fc1.bias"]),
            self._pack_w(p[f"{prefix}.fc2.weight"], transpose=True, fp32=False),
            self._pack_b(p[f"{prefix}.fc2.bias"]),
        )

    @classmethod
    def load(
        cls,
        npz_path: str | Path,
        *,
        device: str | torch.device = "cuda",
        use_fp16_gemm: bool = True,
    ) -> "BatchedTorchPolicy":
        with np.load(npz_path, allow_pickle=False) as data:
            metadata = json.loads(data["__metadata__"].item())
            params = {k: np.array(data[k], copy=True) for k in data.files if k != "__metadata__"}
        return cls(params, metadata, device=device, use_fp16_gemm=use_fp16_gemm)

    @classmethod
    def from_model(
        cls,
        model: Any,
        *,
        device: str | torch.device | None = None,
        compute_dtype: str = "float16",
        use_fp16_gemm: bool | None = None,
    ) -> "BatchedTorchPolicy":
        """零磁盘 I/O 实时权重快照：直接从内存中的 `ConditionedJointGradNet` 构建批处理推理器。"""
        cd = str(compute_dtype).strip().lower()
        if cd in ("float16", "fp16"):
            want_fp16 = True
        elif cd in ("float32", "fp32"):
            want_fp16 = False
        else:
            raise ValueError(f"Unsupported compute_dtype={compute_dtype!r}; expected 'float16' or 'float32'")
        eff_fp16 = want_fp16 if use_fp16_gemm is None else bool(use_fp16_gemm)

        if device is None:
            first_param = next(model.parameters(), None)
            eff_device: str | torch.device = first_param.device if first_param is not None else "cpu"
        else:
            eff_device = device

        sd = {k: v.detach() for k, v in model.state_dict().items()}
        has_dual = "early_head_out.weight" in sd
        pure_root_dim = int(getattr(model, "pure_root_dim", 384))
        pure_action_dim = int(getattr(model, "pure_action_dim", 128))
        width = int(getattr(model, "width", 384))
        metadata = {
            "model_kwargs": {
                "width": width,
                "state_blocks": int(getattr(model, "state_blocks_count", 3)),
                "action_blocks": int(getattr(model, "action_blocks_count", 2)),
                "dual_stage_head": has_dual,
            },
            "cond_state_dim": int(sd["root_in.0.weight"].shape[1]) - pure_root_dim,
            "cond_action_dim": int(sd["action_in.0.weight"].shape[1]) - width - pure_action_dim - 2,
            "dual_stage_head": has_dual,
        }
        return cls(sd, metadata, device=eff_device, use_fp16_gemm=eff_fp16)

    def _part(self, x: Tensor, key: str) -> Tensor:
        return x[..., self._S[key]]

    def _mm(self, x: Tensor, w: Tensor, b: Tensor, *, fp32: bool = False) -> Tensor:
        if (not fp32) and self.use_fp16_gemm:
            y = torch.matmul(x.to(torch.float16), w).float()
        else:
            y = torch.matmul(x, w)
        return y + b

    def _core_linear(self, name: str, x: Tensor) -> Tensor:
        w, b, is_fp32 = self._core_w[name]
        return self._mm(x, w, b, fp32=is_fp32)

    def _weights(self, inventory: Tensor) -> Tensor:
        owned = inventory.sum(dim=(2, 3, 4))
        return self._role_multiplier * torch.clamp(30.0 * torch.clamp(self._role_cutoff - owned, 0.0, 4.0) - 10.0, 1.0, 100.0)

    def _enhance(self, inventory: Tensor, belief: Tensor) -> Tensor:
        eligible = (self._levels < 6.0).float()
        m = (inventory * eligible).sum(dim=(1, 2, 3, 4))
        u = (inventory * eligible * (self._targets > self._levels).float()).sum(dim=(1, 2, 3, 4))
        v = (inventory * eligible * ((self._targets - self._levels) >= 2.0).float()).sum(dim=(1, 2, 3, 4))
        p = (belief * self._bonus_prob).sum(dim=-1)
        k = torch.minimum(m, self._three)

        def avoid(count: Tensor) -> Tensor:
            res = torch.ones_like(m)
            for j in range(3):
                jf = float(j)
                res = res * torch.where(k > jf, torch.clamp(count - jf, min=0.0) / torch.clamp(m - jf, min=1.0), 1.0)
            return res

        p0 = avoid(m - u)
        p2 = p * (1.0 - avoid(m - v))
        p1 = torch.clamp(1.0 - p0 - p2, min=0.0)
        return torch.stack((p0, p1, p2, (1.0 - p0 + p2) * 0.5, p, m / 36.0, u / 36.0, v / 36.0), dim=-1)

    def _project_roots(self, root_rows: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        n = root_rows.shape[0]
        inv_raw = self._part(root_rows, "inventory")
        inventory = inv_raw.reshape(n, 3, 2, 7, 6) * 9.0
        source = self._part(root_rows, "source")
        roles = torch.cat(
            (
                inv_raw.reshape(n, 3, 84),
                self._part(root_rows, "ordered_pools").reshape(n, 3, 24),
                self._part(root_rows, "original_histogram").reshape(n, 3, 14),
                self._part(root_rows, "inventory_summary").reshape(n, 3, 16),
                self._main_flag.expand(n, 3, 1),
                source[:, 8:11].unsqueeze(-1),
            ),
            dim=-1,
        )
        w = self._weights(inventory)
        owned = inventory.sum(dim=(2, 3, 4)) / 12.0
        eligible = (inventory * (self._levels < 6.0).float()).sum(dim=(2, 3, 4)) / 12.0
        deficit = (inventory * torch.clamp(self._targets - self._levels, min=0.0)).sum(dim=(2, 3, 4)) / 72.0
        saturated = inventory[:, :, :, :, -1].sum(dim=(2, 3)) / 12.0
        mechanism = torch.cat(
            (
                self._enhance(inventory, self._part(root_rows, "event_posterior")),
                w / 400.0,
                w.sum(dim=-1, keepdim=True) / 1000.0,
                owned,
                eligible,
                deficit,
                saturated,
                (self._part(root_rows, "wallet")[:, :1] < 0.0).float(),
            ),
            dim=-1,
        )
        node = torch.round(self._part(root_rows, "position")[:, 0] * 46.0).long().clamp(0, self._route_table.shape[0] - 1)
        global_ = torch.cat(
            (
                self._part(root_rows, "event_posterior"),
                self._part(root_rows, "coin_posterior").reshape(n, 24, 2).sum(dim=-1),
                self._part(root_rows, "phase"),
                self._part(root_rows, "position"),
                self._part(root_rows, "return_phase"),
                self._part(root_rows, "wallet"),
                self._part(root_rows, "new_history"),
                source[:, :7],
                source[:, 11:15],
                self._part(root_rows, "seen_events"),
                self._part(root_rows, "event_id"),
                self._part(root_rows, "event_options"),
                self._part(root_rows, "event_history")[:, :1],
                self._part(root_rows, "objective"),
                self._part(root_rows, "affordability"),
                self._route_table[node],
                mechanism,
            ),
            dim=-1,
        )
        return roles, global_, inventory

    def _project_resources(
        self,
        rows: Tensor,
        post_inv: Tensor,
        select: Tensor,
        new: Tensor,
        selected: Tensor,
        old: Tensor,
        level: Tensor,
    ) -> Tensor:
        n = rows.shape[0]
        dev = self.device
        kind = self._part(rows, "action_kind")
        numbers = self._part(rows, "action_numbers")
        wallet = self._part(rows, "wallet")

        coins = wallet[:, 0] * 2000.0
        buy = kind[:, self._kind_buy] > 0.0
        enhance = kind[:, self._kind_enhance] > 0.0
        restock = kind[:, self._kind_restock] > 0.0
        leave = kind[:, self._kind_leave] > 0.0

        paid = torch.round(wallet[:, 3] * 6.0).long()
        free = wallet[:, 2] > 0.0
        rest = torch.round(wallet[:, 10] * 2.0)
        paid = torch.where(enhance & (~free), torch.clamp(paid + 1, max=6), paid)
        free = free & (~enhance)

        stock = torch.round(wallet[:, 4:10] * 8.0)
        slot = (torch.round(numbers[:, 3] * 2.0).long() - 1) * 3 + torch.round(numbers[:, 2] * 9.0).long() - 1
        stock = (stock - self._eye6[slot.clamp(0, 5)] * buy.float().unsqueeze(-1)) * (~restock).float().unsqueeze(-1)
        rest = rest - restock.float()

        inf_t = self._inf_pos
        masked = torch.where(stock > 0.0, self._drink_prices.unsqueeze(0), inf_t)
        cheapest, choice = masked.min(dim=-1)
        second = torch.where((stock - self._eye6[choice]) > 0.0, self._drink_prices.unsqueeze(0), inf_t).min(dim=-1).values

        eligible = post_inv[:, :, :, :, :5].sum(dim=(1, 2, 3, 4)) > 0.0
        cost = torch.where(free, torch.zeros_like(coins), self._prices[paid])
        next_cost = self._prices[torch.where(free, paid, torch.clamp(paid + 1, max=6))]
        cost = torch.where(eligible, cost, inf_t)

        bills = torch.stack(
            (
                cost,
                masked[:, :3].min(dim=-1).values,
                masked[:, 3:].min(dim=-1).values,
                torch.where(rest > 0.0, torch.full_like(coins, 100.0), inf_t),
            ),
            dim=1,
        )
        combos = torch.stack((cost + cheapest, cheapest + second, cost + next_cost), dim=1)

        source = self._part(rows, "source")
        phase = self._part(rows, "phase")
        in_shop = ((phase[:, self._phase_shop] > 0.0) | (source[:, 12] > 0.0)) & (~leave)
        bills = torch.where(in_shop.unsqueeze(-1), bills, inf_t)
        combos = torch.where(in_shop.unsqueeze(-1), combos, inf_t)

        event = (kind[:, self._kind_event_opt] + kind[:, self._kind_skip_event]) > 0.0
        option = self._part(rows, "action_option").argmax(dim=-1)
        probability = self._event_prob[option]
        deltas = self._event_delta[option]
        one = torch.zeros_like(probability)
        one[:, 0] = 1.0
        probability = torch.where(event.unsqueeze(-1), probability, one)
        wallets = torch.where(event.unsqueeze(-1), coins.unsqueeze(-1) + deltas, numbers[:, 1:2] * 2000.0)

        w_exp = wallets.unsqueeze(-1)
        th_ind = (w_exp >= self._thresholds).float()
        th_dist = torch.clamp((w_exp - self._thresholds) / 500.0, -3.0, 3.0)
        threshold = torch.stack((th_ind, th_dist), dim=-1)
        threshold = (probability[:, :, None, None] * threshold).sum(dim=1).reshape(n, -1)

        valid = torch.isfinite(bills)
        combo_valid = torch.isfinite(combos)
        # Safe clamp before multiplying by valid avoids 0 * inf = NaN
        lb_valid = valid.unsqueeze(1).expand(n, probability.shape[1], 4).float()
        lb_ge = (w_exp >= bills.unsqueeze(1)).float()
        lb_dist = torch.clamp((w_exp - bills.unsqueeze(1)) / 500.0, -3.0, 3.0) * valid.unsqueeze(1).float()
        ledger_b = torch.stack((lb_valid, lb_ge, lb_dist), dim=-1)

        lc_ge = (w_exp >= combos.unsqueeze(1)).float()
        lc_dist = torch.clamp((w_exp - combos.unsqueeze(1)) / 500.0, -3.0, 3.0) * combo_valid.unsqueeze(1).float()
        ledger_c = torch.stack((lc_ge, lc_dist), dim=-1)

        ledger = torch.cat(
            (
                (probability[:, :, None, None] * ledger_b).sum(dim=1).reshape(n, -1),
                (probability[:, :, None, None] * ledger_c).sum(dim=1).reshape(n, -1),
                paid.float().unsqueeze(-1) / 6.0,
                free.float().unsqueeze(-1),
            ),
            dim=-1,
        )

        history = self._part(rows, "new_history")
        h = history[:, 2] * 10.0 + (new & (level == 3)).float()
        p_flag = history[:, 0]
        q_flag = history[:, 1] * (h < 10.0).float()

        owned = post_inv.sum(dim=(2, 3, 4))
        w_post = self._weights(post_inv)
        idx = torch.arange(n, device=dev)
        own = post_inv[idx, selected]
        eligible_count = own[:, :, :, :5].sum(dim=(1, 2, 3))
        rare_count = own[:, 0, :, :5].sum(dim=(1, 2))
        common_count = own[:, 1, :, :5].sum(dim=(1, 2))
        count = owned[idx, selected]
        cutoff = torch.where(selected == 0, torch.full_like(count, 6.0), torch.full_like(count, 5.0))
        quota = torch.where(
            count <= 1.0,
            torch.zeros_like(count),
            torch.where(
                count <= 3.0,
                torch.full_like(count, 0.5),
                torch.where(count < cutoff, torch.full_like(count, 0.75), torch.ones_like(count)),
            ),
        )
        sel_f = select.float()
        local = torch.stack(
            (
                new.float(),
                count / 12.0,
                eligible_count / 12.0,
                rare_count / 3.0,
                common_count / 9.0,
                ((old < 6) & (level == 6)).float(),
            ),
            dim=-1,
        ) * sel_f.unsqueeze(-1)
        local = torch.cat(
            (
                local,
                (h / 10.0).unsqueeze(-1),
                p_flag.unsqueeze(-1),
                q_flag.unsqueeze(-1),
                ((w_post[idx, selected] / 400.0) * sel_f).unsqueeze(-1),
                w_post.sum(dim=-1, keepdim=True) / 1000.0,
                (quota * sel_f).unsqueeze(-1),
            ),
            dim=-1,
        )
        return torch.cat((threshold, ledger, local, self._enhance(post_inv, self._part(rows, "event_posterior"))), dim=-1)

    def _project_actions_batched(
        self,
        rows: Tensor,
        roles: Tensor,
        inventory: Tensor,
        pure_menu_idx: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        n = rows.shape[0]
        dev = self.device
        kind = self._part(rows, "action_kind")
        numbers = self._part(rows, "action_numbers")
        card = self._part(rows, "selected_offer")

        select = kind[:, self._kind_select] > 0.0
        new = (card[:, 1] > 0.0) & select
        selected = card[:, 2:5].argmax(dim=-1)
        quality = card[:, 5:7].argmax(dim=-1)
        target = card[:, 7:14].argmax(dim=-1)
        old = card[:, 14:21].argmax(dim=-1)
        level = card[:, 21:28].argmax(dim=-1)

        before = roles[pure_menu_idx, selected]  # [n, 140]
        role_inv = before[:, :84].reshape(n, 2, 7, 6)

        delta = torch.zeros((n, 84), dtype=torch.float32, device=dev)
        ar = torch.arange(n, device=dev)
        inv9 = 1.0 / 9.0
        add_pos = quality * 42 + target * 6 + torch.clamp(level - 1, min=0)
        rem_pos = quality * 42 + target * 6 + torch.clamp(old - 1, min=0)
        delta.scatter_add_(1, add_pos.unsqueeze(1), select.float().unsqueeze(1) * inv9)
        upd_mask = select & (~new)
        delta.scatter_add_(1, rem_pos.unsqueeze(1), -upd_mask.float().unsqueeze(1) * inv9)

        delta_4d = delta.reshape(n, 2, 7, 6)
        post_role_inv = role_inv + delta_4d

        post_inv = inventory[pure_menu_idx].clone()
        post_inv[ar, selected] = post_inv[ar, selected] + delta_4d * 9.0

        pools = before[:, 84:108].reshape(n, 12, 2).clone()
        offset = quality * 3
        rare_cnt = pools[:, :3, 1].sum(dim=-1)
        comm_cnt = pools[:, 3:, 1].sum(dim=-1)
        pool_count = torch.round(torch.where(quality == 0, rare_cnt, comm_cnt)).long()
        remove_index = offset + torch.round(card[:, 28] * 9.0).long() - 1
        last_index = (offset + pool_count - 1).clamp(0, 11)
        safe_remove = remove_index.clamp(0, 11)
        replacement = pools[ar, last_index].clone()
        new_2 = new.unsqueeze(-1)
        pools[ar, safe_remove] = torch.where(new_2, replacement, pools[ar, safe_remove])
        pools[ar, last_index] = torch.where(new_2, torch.zeros_like(replacement), pools[ar, last_index])

        counts = post_role_inv * 9.0
        t_ax = self._target_axis_4d
        l_ax = self._level_axis_4d
        summary = torch.stack(
            (
                counts.sum(dim=(2, 3)),
                (counts * l_ax).sum(dim=(2, 3)),
                (counts * torch.minimum(t_ax, l_ax)).sum(dim=(2, 3)),
                (counts * torch.clamp(t_ax - l_ax, min=0.0)).sum(dim=(2, 3)),
                (counts * (t_ax > l_ax).float()).sum(dim=(2, 3)),
            ),
            dim=-1,
        )
        pool_sum = torch.stack((pools[:, :3, 0].sum(dim=-1) * 6.0, pools[:, 3:, 0].sum(dim=-1) * 6.0), dim=-1)
        pool_cnt_2 = torch.stack((pools[:, :3, 1].sum(dim=-1), pools[:, 3:, 1].sum(dim=-1)), dim=-1)
        summary = (
            torch.cat(
                (
                    summary,
                    pool_sum.unsqueeze(-1),
                    pool_cnt_2.unsqueeze(-1),
                    (pool_sum / torch.clamp(pool_cnt_2, min=1.0)).unsqueeze(-1),
                ),
                dim=-1,
            )
            / self._summary_scale
        )

        after = (
            torch.cat(
                (
                    post_role_inv.reshape(n, -1),
                    pools.reshape(n, -1),
                    before[:, 108:122],
                    summary.reshape(n, -1),
                    before[:, 138:139],
                    torch.zeros((n, 1), dtype=torch.float32, device=dev),
                ),
                dim=-1,
            )
            * select.float().unsqueeze(-1)
        )
        semantic = torch.cat(
            (
                kind,
                numbers[:, (0, 1, 3, 4, 5)],
                card[:, :28],
                card[:, 29:],
                self._part(rows, "action_option"),
                self._part(rows, "event_expectation"),
            ),
            dim=-1,
        )
        derived = self._project_resources(rows, post_inv, select, new, selected, old, level)

        source = self._part(rows, "source")
        position = self._part(rows, "position")
        returns = self._part(rows, "return_phase")
        node_end = torch.round(position[:, 0] * 46.0) > float(self._route_len)
        terminal = select & ((source[:, 13] > 0.0) | ((source[:, 11] > 0.0) & node_end))
        terminal = terminal | ((kind[:, self._kind_leave] > 0.0) & ((returns[:, 2] > 0.0) | ((returns[:, 0] > 0.0) & node_end)))
        terminal = terminal | ((kind[:, self._kind_advance] > 0.0) & node_end)
        return semantic, after, derived, selected, select, numbers[:, 5] * 6.0, terminal

    def _run_pure_roots_only(self, root_rows: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        b = root_rows.shape[0]
        roles, global_, inventory = self._project_roots(root_rows)
        role_2d = roles.reshape(b * 3, roles.shape[-1])
        role_h = F.silu(self._core_linear("role_0", role_2d))
        role_h = F.silu(self._core_linear("role_1", role_h)).reshape(b, 3, -1)
        tokens = torch.cat((roles, role_h), dim=-1)

        enc_g = F.silu(self._core_linear("global_0", global_))
        enc_g = F.silu(self._core_linear("global_1", enc_g))
        ctx = torch.cat((global_, enc_g, tokens.reshape(b, -1)), dim=-1)
        ctx = F.silu(self._core_linear("context_0", ctx))
        ctx = F.silu(self._core_linear("context_1", ctx))

        # RMSNorm strictly in FP32
        rms_sq = (ctx * ctx).mean(dim=-1, keepdim=True)
        norm = ctx * torch.rsqrt(rms_sq + 1e-6) * self._residual_gamma
        res = self._core_linear("residual_0_1", F.silu(self._core_linear("residual_0_0", norm)))
        ctx = ctx + res * self._inv_sqrt2

        packet = torch.cat((ctx, global_, roles.reshape(b, -1)), dim=-1)
        root_proj = self._core_linear("root_projection", packet)
        return root_proj, packet, roles, inventory, tokens

    def _tail_domain_mask(self, root_rows: Tensor) -> Tensor:
        phase = self._part(root_rows, "phase")
        position = self._part(root_rows, "position")
        returns = self._part(root_rows, "return_phase")
        source = self._part(root_rows, "source")
        wallet = self._part(root_rows, "wallet")
        shop = phase[:, self._phase_shop] == 1.0
        page = (phase[:, self._phase_page] == 1.0) | (phase[:, self._phase_enhance_page] == 1.0)
        return (
            (torch.round(position[:, 0] * 46.0) == float(self._route_len_plus_1))
            & (torch.round(position[:, 1] * 20.0) == 20.0)
            & (shop | (page & (source[:, 12] == 1.0)))
            & ((returns[:, 0] == 1.0) | (returns[:, 2] == 1.0))
            & (torch.round(wallet[:, 0] * 2000.0) <= float(self.max_coins))
        )

    @staticmethod
    def _without_role(card: Tensor) -> Tensor:
        return torch.cat((card[..., :2], card[..., 5:], card[..., 2:3]), dim=-1)

    def _action_wallet_batched(self, rows: Tensor) -> Tensor:
        kind = self._part(rows, "action_kind")
        numbers = self._part(rows, "action_numbers")
        wallet = self._part(rows, "wallet")

        enhance = kind[:, self._kind_enhance] > 0.0
        buy = kind[:, self._kind_buy] > 0.0
        restock = kind[:, self._kind_restock] > 0.0
        leave = kind[:, self._kind_leave] > 0.0
        open_shop = kind[:, self._kind_open_shop] > 0.0
        event = (kind[:, self._kind_event_opt] + kind[:, self._kind_skip_event]) > 0.0

        free = wallet[:, 2] > 0.0
        paid = torch.round(wallet[:, 3] * 6.0)
        paid = torch.where(leave, torch.zeros_like(paid), torch.clamp(paid + (enhance & (~free)).float(), max=6.0))
        stock = torch.round(wallet[:, 4:10] * 8.0)
        slot = (torch.round(numbers[:, 3] * 2.0).long() - 1) * 3 + torch.round(numbers[:, 2] * 9.0).long() - 1
        stock = (stock - self._eye6[slot.clamp(0, 5)] * buy.float().unsqueeze(-1)) * (~(restock | open_shop | leave)).float().unsqueeze(-1)

        option = self._part(rows, "action_option").argmax(dim=-1)
        probability = self._event_prob[option]
        delta = self._event_delta[option]
        minimum = torch.where(probability == 0.0, self._inf_pos, delta).min(dim=-1).values
        maximum = torch.where(probability == 0.0, self._inf_neg, delta).max(dim=-1).values
        deterministic = minimum == maximum
        event_coins = wallet[:, 0] * 2000.0 + (probability * delta).sum(dim=-1)
        coins = torch.where(event, torch.where(deterministic, event_coins, torch.zeros_like(event_coins)), numbers[:, 1] * 2000.0)

        return torch.cat(
            (
                (coins / 2000.0).unsqueeze(-1),
                (torch.sign(coins) * torch.log1p(torch.abs(coins)) / 10.0).unsqueeze(-1),
                (free & (~enhance)).float().unsqueeze(-1),
                (paid / 6.0).unsqueeze(-1),
                stock / 8.0,
                (wallet[:, 10] - restock.float() * 0.5).unsqueeze(-1),
                (wallet[:, 11] * (~(restock | open_shop | leave)).float()).unsqueeze(-1),
                ((~event) | deterministic).float().unsqueeze(-1),
                (~(restock | open_shop)).float().unsqueeze(-1),
            ),
            dim=-1,
        )

    def _apply_tail_residual_batched(
        self,
        rows: Tensor,
        root_rows: Tensor,
        roles: Tensor,
        inventory: Tensor,
        pure_menu_idx: Tensor,
        tail_mask: Tensor,
        after: Tensor,
        derived: Tensor,
        selected: Tensor,
        select: Tensor,
        terminal: Tensor,
        base_q: Tensor,
    ) -> Tensor:
        """Fully vectorized GPU TailActionResidual with zero Python loops."""
        dev = self.device
        tail_roots_idx = torch.nonzero(tail_mask, as_tuple=False).reshape(-1)  # [T_b]
        t_b = int(tail_roots_idx.numel())
        if t_b == 0:
            return base_q

        # Map global menu id -> local tail menu id (0..T_b-1) or -1
        b = root_rows.shape[0]
        menu_to_tail = torch.full((b,), -1, dtype=torch.long, device=dev)
        menu_to_tail[tail_roots_idx] = torch.arange(t_b, dtype=torch.long, device=dev)

        row_tail_id = menu_to_tail[pure_menu_idx]
        row_sel_mask = row_tail_id >= 0
        row_indices = torch.nonzero(row_sel_mask, as_tuple=False).reshape(-1)  # [T_n]
        t_menu_idx = row_tail_id[row_indices]  # [T_n] in 0..T_b-1
        t_rows = rows[row_indices]

        # 1. Vectorized _legal_features per tail menu via index_add_
        kind = self._part(t_rows, "action_kind")           # [T_n, 14]
        numbers = self._part(t_rows, "action_numbers")     # [T_n, 6]
        price = torch.round(numbers[:, 0] * 740.0)
        quote = (price.unsqueeze(-1) == self._quote_prices.unsqueeze(0)).float()  # [T_n, Q]
        q_dim = self._quote_prices.shape[0]
        k_dim = kind.shape[1]

        quotes_row = (kind.unsqueeze(-1) * quote.unsqueeze(1)).reshape(-1, k_dim * q_dim)
        quotes = torch.zeros((t_b, k_dim * q_dim), dtype=torch.float32, device=dev)
        quotes.index_add_(0, t_menu_idx, quotes_row)
        quotes = quotes / 12.0

        drink = torch.round(numbers[:, 3] * 2.0).long()
        drink_type = self._eye2[(drink - 1).clamp(0, 1)] * kind[:, self._kind_buy : self._kind_buy + 1]
        drinks_row = (drink_type.unsqueeze(-1) * quote.unsqueeze(1)).reshape(-1, 2 * q_dim)
        drinks = torch.zeros((t_b, 2 * q_dim), dtype=torch.float32, device=dev)
        drinks.index_add_(0, t_menu_idx, drinks_row)
        drinks = drinks / 12.0

        opt_rows = self._part(t_rows, "action_option")
        options = torch.zeros((t_b, opt_rows.shape[1]), dtype=torch.float32, device=dev)
        options.index_add_(0, t_menu_idx, opt_rows)

        sel_col = kind[:, self._kind_select : self._kind_select + 1]
        slot = torch.round(numbers[:, 2] * 9.0).long() - 1
        off_sup_row = self._eye3[slot.clamp(0, 2)] * sel_col
        offer_support = torch.zeros((t_b, 3), dtype=torch.float32, device=dev)
        offer_support.index_add_(0, t_menu_idx, off_sup_row)

        legal = torch.cat((quotes, drinks, options, offer_support), dim=-1)  # [T_b, L]

        # 2. Global tail features [T_b, G_tail]
        t_roots = root_rows[tail_roots_idx]
        t_source = self._part(t_roots, "source")
        t_node = torch.round(self._part(t_roots, "position")[:, 0] * 46.0).long().clamp(0, self._route_table.shape[0] - 1)
        t_offers = self._without_role(self._part(t_roots, "offers").reshape(t_b, 3, 31)).reshape(t_b, -1)
        global_tail = torch.cat(
            tuple(
                self._part(t_roots, name)
                for name in (
                    "event_posterior", "coin_posterior", "phase", "position", "return_phase",
                    "wallet", "new_history", "seen_events", "event_id", "event_options",
                    "event_history", "objective", "affordability",
                )
            )
            + (
                t_source[:, :8],
                t_source[:, 11:],
                t_offers,
                self._route_table[t_node],
                self._enhance(inventory[tail_roots_idx], self._part(t_roots, "event_posterior")),
                legal,
            ),
            dim=-1,
        )

        # 3. Action tail features [T_n, A_tail]
        t_selected = selected[row_indices]
        t_select = select[row_indices]
        t_roles = roles[tail_roots_idx]
        local_before = t_roles[t_menu_idx, t_selected] * t_select.float().unsqueeze(-1)
        t_actions = torch.cat(
            (
                kind,
                numbers,
                self._without_role(self._part(t_rows, "selected_offer")),
                opt_rows,
                self._part(t_rows, "event_expectation"),
                local_before,
                after[row_indices],
                derived[row_indices],
                self._action_wallet_batched(t_rows),
            ),
            dim=-1,
        )

        t_pkt = torch.cat(
            (global_tail[t_menu_idx], t_actions, base_q[row_indices].unsqueeze(-1) * self._inv_target_scale),
            dim=-1,
        )
        t_h = F.silu(self._mm(t_pkt, self._tail_h_w, self._tail_h_b, fp32=False))
        t_corr = self._mm(t_h, self._tail_o_w, self._tail_o_b, fp32=True).reshape(-1)

        actor_q = base_q.clone()
        t_term = terminal[row_indices]
        actor_q[row_indices] = torch.where(t_term, base_q[row_indices], base_q[row_indices] + t_corr)
        return actor_q

    def _run_pure_batch(self, rows: Tensor, p_off: Tensor, *, may_have_tail: bool = True) -> tuple[Tensor, Tensor, Tensor]:
        b = p_off.shape[0] - 1
        dev = self.device
        if b == 0:
            return (
                torch.empty((0, self.pure_root_dim), dtype=torch.float32, device=dev),
                torch.empty((0, self.pure_action_dim), dtype=torch.float32, device=dev),
                torch.empty((0,), dtype=torch.float32, device=dev),
            )
        pure_counts = p_off[1:] - p_off[:-1]
        root_rows = rows[p_off[:-1]]
        root_proj, packet, roles, inventory, tokens = self._run_pure_roots_only(root_rows)
        offset = self._core_linear("offset_1", F.silu(self._core_linear("offset_0", packet))).reshape(-1)

        pure_menu_idx = torch.repeat_interleave(torch.arange(b, dtype=torch.long, device=dev), pure_counts)
        semantic, after, derived, selected, select, reward, terminal = self._project_actions_batched(
            rows, roles, inventory, pure_menu_idx
        )

        own = tokens[pure_menu_idx, selected] * select.float().unsqueeze(-1)
        act_pkt = torch.cat((semantic, own, after, derived), dim=-1)
        hidden = self._core_linear("action_projection", act_pkt) + root_proj[pure_menu_idx]
        hidden = F.silu(hidden)
        hidden = F.silu(self._core_linear("action_0", hidden))
        hidden = F.silu(self._core_linear("action_1", hidden))
        residual = self._core_linear("action_2", hidden).reshape(-1)

        # FP32 base_q accumulation
        base_q = (reward * self._inv_target_scale + (~terminal).float() * (offset[pure_menu_idx] + residual)) * self.target_scale
        base_q = torch.where(terminal, reward, base_q)

        if may_have_tail:
            tail_mask = self._tail_domain_mask(root_rows)
            if bool(tail_mask.any().item()):
                actor_q = self._apply_tail_residual_batched(
                    rows, root_rows, roles, inventory, pure_menu_idx, tail_mask,
                    after, derived, selected, select, terminal, base_q,
                )
            else:
                actor_q = base_q
        else:
            actor_q = base_q
        return root_proj, hidden, actor_q

    def _align_dim(self, x: Tensor, target_dim: int) -> Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        d = x.shape[1]
        if d == target_dim:
            return x
        if d > target_dim:
            return x[:, :target_dim]
        out = torch.zeros((x.shape[0], target_dim), dtype=torch.float32, device=x.device)
        out[:, :d] = x
        return out

    def _film_block(
        self,
        blk: tuple[Tensor, ...],
        x: Tensor,
        cond_unique: Tensor,
        cond_is_const: bool,
        menu_idx: Tensor | None = None,
    ) -> Tensor:
        nw, nb, fw, fb, fc1w, fc1b, fc2w, fc2b = blk
        # LayerNorm & FiLM strictly in FP32
        h = F.layer_norm(x, (x.shape[-1],), nw, nb, 1e-5)
        gb = self._mm(cond_unique, fw, fb, fp32=True)
        half = gb.shape[-1] // 2
        gamma_s = 1.0 + torch.tanh(gb[:, :half])
        beta = gb[:, half:]
        if cond_is_const or menu_idx is None:
            h = h * gamma_s + beta
        else:
            h = h * gamma_s[menu_idx] + beta[menu_idx]
        ff = F.silu(self._mm(h, fc1w, fc1b, fp32=False))
        ff = self._mm(ff, fc2w, fc2b, fp32=False)
        return x + ff

    def _run_joint_root(
        self,
        root_proj: Tensor,
        cond_state: Tensor,
        *,
        cond_is_const: bool | None = None,
    ) -> tuple[Tensor, Tensor, bool]:
        cs = self._align_dim(cond_state, self.cond_state_dim)
        cond = cs[:, :4]
        if cond_is_const is None:
            cond_is_const = bool(cond.shape[0] <= 1 or bool((cond == cond[:1]).all().item()))
        cond_unique = cond[:1] if cond_is_const else cond

        r = F.silu(self._mm(torch.cat((root_proj, cs), dim=-1), self._root_in0_w, self._root_in0_b, fp32=False))
        r = self._mm(r, self._root_in2_w, self._root_in2_b, fp32=False)
        for blk in self._root_blocks:
            r = self._film_block(blk, r, cond_unique, cond_is_const)
        r = F.layer_norm(r, (r.shape[-1],), self._root_norm_w, self._root_norm_b, 1e-5)
        return r, cond_unique, cond_is_const

    @staticmethod
    def _argmax_segmented_gpu(
        scores: Tensor,
        a_off: Tensor,
        act_counts: Tensor,
        act_menu_idx: Tensor,
        *,
        min_c: int,
        max_c: int,
    ) -> Tensor:
        b = int(a_off.shape[0] - 1)
        if b == 0:
            return torch.empty((0,), dtype=torch.long, device=scores.device)
        if max_c == min_c and max_c > 0:
            return scores.reshape(b, max_c).argmax(dim=1)
        padded = torch.full((b, max_c), float("-inf"), dtype=torch.float32, device=scores.device)
        local_pos = torch.arange(scores.shape[0], dtype=torch.long, device=scores.device) - a_off[act_menu_idx]
        padded[act_menu_idx, local_pos] = scores
        return padded.argmax(dim=1)

    @torch.inference_mode()
    def predict_state_value_batch(
        self,
        pure_rows: np.ndarray,
        pure_offsets: np.ndarray,
        cond_state: np.ndarray,
        *,
        need_probs: bool = True,
    ) -> dict[str, np.ndarray]:
        p_off_np = np.asarray(pure_offsets, dtype=np.int64)
        b = len(p_off_np) - 1
        if b == 0:
            res: dict[str, np.ndarray] = {"v_state": np.empty((0,), dtype=np.float32)}
            if need_probs:
                res["state_probs"] = np.empty((0, 3), dtype=np.float32)
            return res

        dev = self.device
        rows_t = torch.from_numpy(np.ascontiguousarray(pure_rows, dtype=np.float32)).to(dev, non_blocking=True)
        p_off_t = torch.from_numpy(p_off_np).to(dev, non_blocking=True)
        cs_t = torch.from_numpy(np.ascontiguousarray(cond_state, dtype=np.float32)).to(dev, non_blocking=True)

        root_rows = rows_t[p_off_t[:-1]]
        root_proj, *_ = self._run_pure_roots_only(root_rows)
        r, _, _ = self._run_joint_root(root_proj, cs_t)

        vs_h = F.silu(self._mm(r, self._sv0_w, self._sv0_b, fp32=False))
        v_state = self._mm(vs_h, self._sv2_w, self._sv2_b, fp32=True).reshape(-1)
        out: dict[str, np.ndarray] = {"v_state": v_state.cpu().numpy()}
        if need_probs:
            sp_h = F.silu(self._mm(r, self._sp0_w, self._sp0_b, fp32=False))
            state_logits = self._mm(sp_h, self._sp2_w, self._sp2_b, fp32=True)
            out["state_probs"] = torch.sigmoid(state_logits).cpu().numpy()
        return out

    @torch.inference_mode()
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
        return_scores: bool = True,
        joint_to_pure_is_global: bool = False,
    ) -> dict[str, np.ndarray]:
        p_off_np = np.asarray(pure_offsets, dtype=np.int64)
        a_off_np = np.asarray(act_offsets, dtype=np.int64)
        b = len(a_off_np) - 1
        if b != len(p_off_np) - 1:
            raise ValueError(f"Mismatched batch sizes: pure_offsets={len(p_off_np)-1}, act_offsets={b}")
        if b == 0:
            if rollout_only:
                return {"scores": np.empty((0,), dtype=np.float32), "chosen": np.empty((0,), dtype=np.int64)}
            return {
                "q": np.empty((0,), dtype=np.float32),
                "chosen": np.empty((0,), dtype=np.int64),
                "v_state": np.empty((0,), dtype=np.float32),
                "adv_delta": np.empty((0,), dtype=np.float32),
                "delta_q": np.empty((0,), dtype=np.float32),
                "state_probs": np.empty((0, 3), dtype=np.float32),
                "action_probs": np.empty((0, 3), dtype=np.float32),
            }

        dev = self.device
        pr_np = np.ascontiguousarray(pure_rows, dtype=np.float32)
        cs_np = np.ascontiguousarray(cond_state, dtype=np.float32)
        if cs_np.ndim == 1:
            cs_np = cs_np[None, :]
        ca_np = np.ascontiguousarray(cond_actions, dtype=np.float32)
        j2p_np = np.ascontiguousarray(joint_to_pure, dtype=np.int64)

        # Zero-GPU-sync CPU metadata checks (avoids 5 CUDA stream sync stalls per forward!)
        act_counts_np = np.diff(a_off_np)
        min_c = int(act_counts_np.min())
        max_c = int(act_counts_np.max())
        all_pure = bool(np.all(j2p_np >= 0))
        cond_is_const = bool(b <= 1 or np.all(cs_np[:, :4] == cs_np[0:1, :4]))
        may_have_tail = bool(np.any(pr_np[p_off_np[:-1], self._pos_floor_col] > 0.975))

        rows_t = torch.from_numpy(pr_np).to(dev, non_blocking=True)
        p_off_t = torch.from_numpy(p_off_np).to(dev, non_blocking=True)
        cs_t = torch.from_numpy(cs_np).to(dev, non_blocking=True)
        ca_t = torch.from_numpy(ca_np).to(dev, non_blocking=True)
        j2p_t = torch.from_numpy(j2p_np).to(dev, non_blocking=True)
        a_off_t = torch.from_numpy(a_off_np).to(dev, non_blocking=True)

        act_counts = a_off_t[1:] - a_off_t[:-1]
        act_menu_idx = torch.repeat_interleave(torch.arange(b, dtype=torch.long, device=dev), act_counts)

        # 1. Cadenza-II pure_core + tail_action
        root_proj, pure_act_hidden, pure_actor_q = self._run_pure_batch(rows_t, p_off_t, may_have_tail=may_have_tail)

        # 2. Joint root trunk
        r, cond_unique, cond_is_const = self._run_joint_root(root_proj, cs_t, cond_is_const=cond_is_const)

        # 3. Joint action trunk
        has_pure = j2p_t >= 0
        if joint_to_pure_is_global:
            safe_p = torch.where(has_pure, j2p_t, torch.zeros_like(j2p_t))
        else:
            safe_p = torch.where(has_pure, p_off_t[act_menu_idx] + j2p_t, torch.zeros_like(j2p_t))

        if all_pure:
            gathered_q = pure_actor_q[safe_p]
            gathered_h = pure_act_hidden[safe_p]
            prior_feat = torch.stack((gathered_q * self._inv_target_scale, torch.ones_like(gathered_q)), dim=-1)
        else:
            hp_f = has_pure.float()
            gathered_q = torch.where(has_pure, pure_actor_q[safe_p], torch.zeros_like(hp_f))
            gathered_h = pure_act_hidden[safe_p] * hp_f.unsqueeze(-1)
            prior_feat = torch.stack((gathered_q * self._inv_target_scale, hp_f), dim=-1)

        ca_aligned = self._align_dim(ca_t, self.cond_action_dim)
        a_in = torch.cat((r[act_menu_idx], gathered_h, prior_feat, ca_aligned), dim=-1)
        a = F.silu(self._mm(a_in, self._act_in0_w, self._act_in0_b, fp32=False))
        a = self._mm(a, self._act_in2_w, self._act_in2_b, fp32=False)
        for blk in self._action_blocks:
            a = self._film_block(blk, a, cond_unique, cond_is_const, menu_idx=act_menu_idx)
        a = F.layer_norm(a, (a.shape[-1],), self._action_norm_w, self._action_norm_b, 1e-5)

        # 4. Action advantage head (FP32 output & Q accumulation)
        qh = F.silu(self._mm(a, self._qh_w, self._qh_b, fp32=False))
        raw_delta = self._mm(qh, self._qo_w, self._qo_b, fp32=True).reshape(-1)
        if self.dual_stage_head:
            sg_h = F.silu(self._mm(r, self._sg0_w, self._sg0_b, fp32=True))
            g_b = torch.sigmoid(self._mm(sg_h, self._sg2_w, self._sg2_b, fp32=True).reshape(-1))
            g_a = g_b[act_menu_idx]
            eh = F.silu(self._mm(a, self._eh_w, self._eh_b, fp32=False))
            raw_early = self._mm(eh, self._eo_w, self._eo_b, fp32=True).reshape(-1)
            lh = F.silu(self._mm(a, self._lh_w, self._lh_b, fp32=False))
            raw_late = self._mm(lh, self._lo_w, self._lo_b, fp32=True).reshape(-1)
            raw_delta = raw_delta + g_a * raw_early + (1.0 - g_a) * raw_late

        if all_pure:
            anchor_q = gathered_q
        else:
            pure_cnt_b = torch.zeros(b, dtype=torch.float32, device=dev)
            pure_sum_b = torch.zeros(b, dtype=torch.float32, device=dev)
            pure_cnt_b.index_add_(0, act_menu_idx, has_pure.float())
            pure_sum_b.index_add_(0, act_menu_idx, gathered_q)
            menu_base_q_b = torch.where(pure_cnt_b > 0.0, pure_sum_b / torch.clamp(pure_cnt_b, min=1.0), torch.zeros_like(pure_cnt_b))
            anchor_q = torch.where(has_pure, gathered_q, menu_base_q_b[act_menu_idx] - 0.5)

        if rollout_only:
            scores = self.eff_scale * anchor_q + raw_delta
            chosen = self._argmax_segmented_gpu(scores, a_off_t, act_counts, act_menu_idx, min_c=min_c, max_c=max_c)
            out_ro: dict[str, np.ndarray] = {
                "chosen": chosen.cpu().numpy().astype(np.int64, copy=False),
            }
            if return_scores:
                out_ro["scores"] = scores.cpu().numpy()
            return out_ro

        # 5. Full Dueling output (FP32)
        vs_h = F.silu(self._mm(r, self._sv0_w, self._sv0_b, fp32=False))
        v_state = self._mm(vs_h, self._sv2_w, self._sv2_b, fp32=True).reshape(-1)

        act_cnt_f = torch.clamp(act_counts.float(), min=1.0)
        anchor_sum_b = torch.zeros(b, dtype=torch.float32, device=dev)
        anchor_sum_b.index_add_(0, act_menu_idx, anchor_q)
        anchor_mean_b = anchor_sum_b / act_cnt_f
        anchor_adv = anchor_q - anchor_mean_b[act_menu_idx]

        delta_sum_b = torch.zeros(b, dtype=torch.float32, device=dev)
        delta_sum_b.index_add_(0, act_menu_idx, raw_delta)
        delta_mean_b = delta_sum_b / act_cnt_f
        adv_delta = raw_delta - delta_mean_b[act_menu_idx]

        q_total = v_state[act_menu_idx] + self.eff_scale * anchor_adv + adv_delta
        chosen = self._argmax_segmented_gpu(q_total, a_off_t, act_counts, act_menu_idx, min_c=min_c, max_c=max_c)

        sp_h = F.silu(self._mm(r, self._sp0_w, self._sp0_b, fp32=False))
        state_logits = self._mm(sp_h, self._sp2_w, self._sp2_b, fp32=True)
        ap_h = F.silu(self._mm(a, self._ap0_w, self._ap0_b, fp32=False))
        action_logits = self._mm(ap_h, self._ap2_w, self._ap2_b, fp32=True)

        return {
            "q": q_total.cpu().numpy(),
            "chosen": chosen.cpu().numpy().astype(np.int64, copy=False),
            "v_state": v_state.cpu().numpy(),
            "adv_delta": adv_delta.cpu().numpy(),
            "delta_q": adv_delta.cpu().numpy(),
            "state_probs": torch.sigmoid(state_logits).cpu().numpy(),
            "action_probs": torch.sigmoid(action_logits).cpu().numpy(),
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
        return self.predict_batch(
            pure_rows, pure_offsets, cond_state, cond_actions, joint_to_pure, act_offsets,
            rollout_only=True, return_scores=False, joint_to_pure_is_global=joint_to_pure_is_global,
        )["chosen"]

    def predict_encoded(self, feat: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        batch = collate_encoded_menus((feat,))
        out = self.predict_batch(
            batch.pure_rows, batch.pure_offsets, batch.cond_state,
            batch.cond_actions, batch.joint_to_pure, batch.act_offsets,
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


__all__ = ["BatchedTorchPolicy"]
