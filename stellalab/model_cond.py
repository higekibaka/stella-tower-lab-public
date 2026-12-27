"""条件化潜能+音符联合价值网络与早退毕业概率头（零损耗热启动自 Cadenza-II.pt）。

架构设计：
1. Pure Core（继承 Cadenza-II 238 轮纯潜能核 4.82M + 末商店残差头 80K）：
   - 保持 MediumPure 完整参数布局，从 Cadenza-II.pt 精确载入；
   - 提取每个合法纯动作的 base_q、末商店 tail_q、根部上下文 root_projection (256 维) 与 action_hidden (256 维)；
   - 推理期支持纯 NumPy 零 PyTorch 导出，毫秒级运行于 MaaStellaSora Windows x64 环境。
2. Conditioned Joint Residual Trunk（~1.9M 轻量高效残差网络，支持 4 档修改道具开关 FiLM 调制）：
   - 输入：Cadenza-II 根部表示 (256) + COND_STATE_DIM (160，含 4 档条件开关 + 潜能/血包修补态 + 13 维音符/6 协奏万籁修补态 + 12 维商店留币经济特征)；
   - FiLM 条件门控：由 4 维道具条件向量 [pot/5, note/15, has_pot, has_note] 生成 (gamma, beta) 调制所有残差层；
   - Dueling Prior-Anchored 动作交叉打分头：独立状态价值头 V(s) 吸收 150～210 全局分层终局分基线，
     动作头仅学习合法动作零均值中心化优势 adv_delta，
     最终 Q(s, a; K_P, K_N) = V(s) + clamp(prior_scale, 0.8, 5.0) * anchor_adv + adv_delta；
   - 独立早退校准概率头：
     - state_probs(s; K_P, K_N) -> [P_grad, P_must6, P_conc1] (经 sigmoid 校准到 (0, 1))
     - action_grad_logits(s, a; K_P, K_N) -> 选完该动作后的毕业概率预测（可辅助风险敏感选牌）。
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import PROJECT_ROOT, ensure_trainer_on_path
from .features_joint import COND_ACTION_DIM, COND_STATE_DIM

CADENZA_II_PT = Path(
    os.environ.get("STELLA_CADENZA_II_PT", str(PROJECT_ROOT / "weights" / "Cadenza-II.pt"))
)
MODEL_ARCH_VERSION = "stella_cond_joint_grad_v2_dueling"
_DUAL_STAGE_HEAD_KEYS = frozenset(
    (
        "stage_gate.0.weight",
        "stage_gate.0.bias",
        "stage_gate.2.weight",
        "stage_gate.2.bias",
        "early_head_hidden.weight",
        "early_head_hidden.bias",
        "early_head_out.weight",
        "early_head_out.bias",
        "late_head_hidden.weight",
        "late_head_hidden.bias",
        "late_head_out.weight",
        "late_head_out.bias",
    )
)
_DUAL_STAGE_ZERO_OUT_KEYS = frozenset(
    (
        "early_head_out.weight",
        "early_head_out.bias",
        "late_head_out.weight",
        "late_head_out.bias",
    )
)


class FiLMResBlock(nn.Module):
    """带 4 档修改道具 FiLM 条件调制的 Pre-LN 残差块（纯 Linear+LN+SiLU，便于纯 NumPy 导出）。"""

    def __init__(self, width: int, cond_dim: int = 4, expansion: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * expansion)
        self.fc2 = nn.Linear(width * expansion, width)
        self.film = nn.Linear(cond_dim, width * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        h = self.norm(x)
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        if x.ndim == 3 and gamma.ndim == 2:
            gamma = gamma[:, None, :]
            beta = beta[:, None, :]
        h = h * (1.0 + torch.tanh(gamma)) + beta
        return x + self.fc2(F.silu(self.fc1(h)))


class ConditionedJointGradNet(nn.Module):
    """站在 Cadenza-II 巨人肩膀上的条件化联合价值 + 早退毕业率预测网络。"""

    architecture = MODEL_ARCH_VERSION

    def __init__(
        self,
        pure_core: nn.Module,
        tail_action: nn.Module,
        *,
        width: int = 384,
        state_blocks: int = 3,
        action_blocks: int = 2,
        freeze_pure: bool = True,
        dual_stage_head: bool = True,
    ):
        super().__init__()
        self.pure_core = pure_core
        self.tail_action = tail_action
        self.width = width
        self.state_blocks_count = state_blocks
        self.action_blocks_count = action_blocks
        self.dual_stage_head = bool(dual_stage_head)
        self.cond_state_dim = int(COND_STATE_DIM)
        self.cond_action_dim = int(COND_ACTION_DIM)

        if freeze_pure:
            self.set_pure_trainable(False)

        # Cadenza-II MediumPure 输出维度：root_projection=256, action_hidden=256
        # 注：从 structured_network 动态读取以防上游维度微调
        from integrated_r3.stella.structured_network import LINEAR_SPECS

        self.pure_root_dim = int(LINEAR_SPECS["root_projection"][1])
        self.pure_action_dim = int(LINEAR_SPECS["action_2"][0])

        # 根部融合编码器
        self.root_in = nn.Sequential(
            nn.Linear(self.pure_root_dim + COND_STATE_DIM, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.root_blocks = nn.ModuleList(
            FiLMResBlock(width, cond_dim=4, expansion=2) for _ in range(state_blocks)
        )
        self.root_norm = nn.LayerNorm(width)

        # 动作融合编码器：root(width) + pure_action_hidden + pure_prior(2) + cond_action(COND_ACTION_DIM=76)
        act_in_dim = width + self.pure_action_dim + 2 + COND_ACTION_DIM
        self.action_in = nn.Sequential(
            nn.Linear(act_in_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.action_blocks = nn.ModuleList(
            FiLMResBlock(width, cond_dim=4, expansion=2) for _ in range(action_blocks)
        )
        self.action_norm = nn.LayerNorm(width)

        # 1) Dueling 状态价值头 V(s)：专门吸收 150～210 全局分层终局分绝对基线（末层零初始化 -> 初始偏置 0）
        self.state_val_head = nn.Sequential(
            nn.Linear(width, width // 2),
            nn.SiLU(),
            nn.Linear(width // 2, 1),
        )
        nn.init.zeros_(self.state_val_head[2].weight)
        nn.init.zeros_(self.state_val_head[2].bias)

        # 2) 动作零均值中心化优势残差头（末层零初始化 -> 第 0 步精确退化为 Cadenza-II 纯潜能排序！）
        self.q_head_hidden = nn.Linear(width, width // 2)
        self.q_head_out = nn.Linear(width // 2, 1)
        nn.init.zeros_(self.q_head_out.weight)
        nn.init.zeros_(self.q_head_out.bias)

        # 2b) v4 零退化双阶段门控残差头（early/late 末层严格零初始化 -> 热启动第 0 步与单头完全等价）
        if self.dual_stage_head:
            self.stage_gate = nn.Sequential(
                nn.Linear(width, 64),
                nn.SiLU(),
                nn.Linear(64, 1),
            )
            self.early_head_hidden = nn.Linear(width, width // 2)
            self.early_head_out = nn.Linear(width // 2, 1)
            nn.init.zeros_(self.early_head_out.weight)
            nn.init.zeros_(self.early_head_out.bias)

            self.late_head_hidden = nn.Linear(width, width // 2)
            self.late_head_out = nn.Linear(width // 2, 1)
            nn.init.zeros_(self.late_head_out.weight)
            nn.init.zeros_(self.late_head_out.bias)
        else:
            self.stage_gate = None
            self.early_head_hidden = None
            self.early_head_out = None
            self.late_head_hidden = None
            self.late_head_out = None

        # 可学习先验缩放置信度（初始 2.0 匹配 tiered_reward 综合斜率，前向 clamp 到 [0.8, 5.0]）
        self.prior_scale = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))

        # 3) 早退止损状态概率头: 预测 [P_grad, P_must6, P_conc1]
        self.state_prob_head = nn.Sequential(
            nn.Linear(width, width // 2),
            nn.SiLU(),
            nn.Linear(width // 2, 3),
        )
        # 4) 动作级毕业概率头: 预测执行动作 a 后的 [P_grad(s,a), P_must6(s,a), P_conc1(s,a)]
        self.action_prob_head = nn.Sequential(
            nn.Linear(width, width // 2),
            nn.SiLU(),
            nn.Linear(width // 2, 3),
        )

    def set_pure_trainable(self, trainable: bool, *, include_tail: bool = False) -> None:
        self.pure_core.requires_grad_(trainable)
        tail_trainable = bool(trainable and include_tail)
        self.tail_action.requires_grad_(tail_trainable)
        if not trainable:
            self.pure_core.eval()
        if not tail_trainable:
            self.tail_action.eval()

    def snapshot_pure_params(self) -> dict[str, Tensor]:
        """保存 pure_core 当前参数只读快照（用于锚定正则防遗忘原版 Cadenza-II 排序）。"""
        return {
            name: p.detach().clone()
            for name, p in self.pure_core.named_parameters()
        }

    def pure_anchor_loss(self, ref_params: Mapping[str, Tensor]) -> Tensor:
        """计算当前解冻的 pure_core 参数相对参考权重的均方偏移 (MSE)。"""
        first_param = next(self.pure_core.parameters(), None)
        device = first_param.device if first_param is not None else torch.device("cpu")
        sq_sum = torch.zeros((), device=device, dtype=torch.float32)
        total_elems = 0
        for name, p in self.pure_core.named_parameters():
            if not p.requires_grad:
                continue
            ref = ref_params.get(name)
            if ref is None:
                continue
            if ref.device != p.device or ref.dtype != p.dtype:
                ref = ref.to(device=p.device, dtype=p.dtype)
            diff = p - ref
            sq_sum = sq_sum + (diff * diff).sum().float()
            total_elems += p.numel()
        if total_elems == 0:
            return sq_sum
        return sq_sum / float(total_elems)

    @classmethod
    def from_cadenza_ii(
        cls,
        checkpoint_path: str | Path = CADENZA_II_PT,
        *,
        device: str | torch.device = "cpu",
        width: int = 384,
        state_blocks: int = 3,
        action_blocks: int = 2,
        freeze_pure: bool = True,
        dual_stage_head: bool = True,
    ) -> "ConditionedJointGradNet":
        """从官方定稿 Cadenza-II.pt 精确提取 MediumPure + TailActionResidual 并热启动构建模型。"""
        ensure_trainer_on_path()
        from integrated_r3.stella.network import QNetwork
        from stella.value_training.model_medium import MediumPure
        from stella.value_training.model_tail import TAIL_DEFAULTS, TailActionResidual
        from stella.value_training.model_inputs import example_pure_features

        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        sd = saved["state_dict"]
        ex_feats = example_pure_features(include_raw_public=True)

        # 构建 MediumPure 与 TailActionResidual 并逐张量精确拷贝权重
        pure = MediumPure(ex_feats, source=QNetwork.structured(seed=0))
        pure_sd = {
            k.removeprefix("readout.pure."): v
            for k, v in sd.items()
            if k.startswith("readout.pure.")
        }
        pure.load_state_dict(pure_sd, strict=True)

        tail_cfg = saved.get("model_config", {}).get("tail_action", TAIL_DEFAULTS)
        tail = TailActionResidual(pure.feature_dimensions, **tail_cfg)
        tail_sd = {
            k.removeprefix("tail_action."): v
            for k, v in sd.items()
            if k.startswith("tail_action.")
        }
        tail.load_state_dict(tail_sd, strict=True)

        model = cls(
            pure,
            tail,
            width=width,
            state_blocks=state_blocks,
            action_blocks=action_blocks,
            freeze_pure=freeze_pure,
            dual_stage_head=dual_stage_head,
        )
        return model.to(device)

    def load_warmstart_compatible(self, path: str | Path) -> dict[str, Any]:
        """跨代零退化热启动加载：同时支持 .pt 与 .npz，兼容 148/68、160/76、160/80、172/88 及单头/双阶段头。

        额外输入列 (`root_in.0.weight` / `action_in.0.weight`) 自动零填充，
        单头热启动至双阶段头时保持 `early_head_out` 与 `late_head_out` 严格零初始化，确保第 0 步 max|ΔQ| < 1e-5。
        """
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Warmstart checkpoint not found: {p}")

        is_npz = p.suffix.lower() == ".npz"
        if is_npz:
            with np.load(p, allow_pickle=False) as data:
                src_sd: dict[str, Tensor] = {
                    k: torch.from_numpy(np.array(data[k], copy=True))
                    for k in data.files
                    if k != "__metadata__"
                }
        else:
            saved = torch.load(p, map_location="cpu", weights_only=True)
            if isinstance(saved, Mapping) and "state_dict" in saved:
                src_sd = dict(saved["state_dict"])
            elif isinstance(saved, Mapping):
                src_sd = dict(saved)
            else:
                raise ValueError(f"Unsupported checkpoint payload type in {p}: {type(saved).__name__}")

        src_cs_dim = (
            int(src_sd["root_in.0.weight"].shape[1]) - self.pure_root_dim
            if "root_in.0.weight" in src_sd
            else None
        )
        src_ca_dim = (
            int(src_sd["action_in.0.weight"].shape[1]) - self.width - self.pure_action_dim - 2
            if "action_in.0.weight" in src_sd
            else None
        )
        src_has_dual_stage = "early_head_out.weight" in src_sd

        cur_sd = self.state_dict()
        merged: dict[str, Tensor] = {}
        expanded: dict[str, tuple[int, int]] = {}
        truncated: dict[str, tuple[int, int]] = {}
        initialized_new_keys: list[str] = []

        for k, tgt in cur_sd.items():
            if k in src_sd:
                val = src_sd[k]
                if not isinstance(val, torch.Tensor):
                    val = torch.as_tensor(val)
                if tuple(val.shape) == tuple(tgt.shape):
                    merged[k] = val.to(device=tgt.device, dtype=tgt.dtype)
                elif val.numel() == 1 and tgt.numel() == 1:
                    merged[k] = val.reshape(tgt.shape).to(device=tgt.device, dtype=tgt.dtype)
                elif (
                    k in ("root_in.0.weight", "action_in.0.weight")
                    and val.ndim == 2
                    and tgt.ndim == 2
                    and val.shape[0] == tgt.shape[0]
                ):
                    if val.shape[1] < tgt.shape[1]:
                        padded = torch.zeros_like(tgt)
                        padded[:, : val.shape[1]] = val.to(device=tgt.device, dtype=tgt.dtype)
                        merged[k] = padded
                        expanded[k] = (int(val.shape[1]), int(tgt.shape[1]))
                    else:
                        merged[k] = val[:, : tgt.shape[1]].to(device=tgt.device, dtype=tgt.dtype)
                        truncated[k] = (int(val.shape[1]), int(tgt.shape[1]))
                else:
                    raise ValueError(
                        f"Incompatible tensor shape for '{k}': source {tuple(val.shape)} vs model {tuple(tgt.shape)}"
                    )
            elif k in _DUAL_STAGE_HEAD_KEYS:
                if k in _DUAL_STAGE_ZERO_OUT_KEYS:
                    merged[k] = torch.zeros_like(tgt)
                else:
                    merged[k] = tgt.clone()
                initialized_new_keys.append(k)
            else:
                raise KeyError(f"Missing required parameter '{k}' in warmstart checkpoint {p}")

        ignored_unexpected = sorted(k for k in src_sd.keys() if k not in cur_sd)
        self.load_state_dict(merged, strict=True)

        return {
            "path": str(p),
            "format": "npz" if is_npz else "pt",
            "source_cond_state_dim": src_cs_dim,
            "source_cond_action_dim": src_ca_dim,
            "target_cond_state_dim": int(self.root_in[0].weight.shape[1]) - self.pure_root_dim,
            "target_cond_action_dim": int(self.action_in[0].weight.shape[1]) - self.width - self.pure_action_dim - 2,
            "source_dual_stage_head": src_has_dual_stage,
            "target_dual_stage_head": bool(self.dual_stage_head),
            "expanded": expanded,
            "truncated": truncated,
            "initialized_new_keys": initialized_new_keys,
            "ignored_unexpected_keys": ignored_unexpected,
        }

    def _run_pure_backbone(
        self,
        pure_rows: Tensor,
        pure_mask: Tensor,
        *,
        detach_all: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """运行 Cadenza-II MediumPure + TailActionResidual，返回 (root_proj [B,Dp], act_hidden [B,P,Da], actor_q [B,P])."""
        features = {"raw_public": pure_rows, "mask": pure_mask}
        allow_grad = (not detach_all) and any(p.requires_grad for p in self.pure_core.parameters())
        pure_grad_ctx = torch.enable_grad() if allow_grad else torch.no_grad()
        with pure_grad_ctx:
            q, encoded, _, projected, _, hidden = self.pure_core._score_menu(
                features, return_action_hidden=True
            )
            root_proj = encoded[3]  # [B, 256]
            act_hidden = hidden.reshape(pure_rows.shape[0], pure_rows.shape[1], -1)
            # 计算末商店精确残差修正（仅在终盘商店金币<=280生效，其余自动为 0）
            tail_feats = self.pure_core.tail_features(features, encoded, projected)
            tail_corr = self.tail_action(tail_feats, q)
            actor_q = (q + tail_corr).masked_fill(~pure_mask.bool(), 0.0)
        rp = root_proj.float()
        ah = act_hidden.float()
        aq = actor_q.float()
        if detach_all:
            return rp.detach(), ah.detach(), aq.detach()
        return rp, ah, aq

    def _forward_joint_head(
        self,
        root_proj: Tensor,
        pure_act_hidden: Tensor,
        pure_actor_q: Tensor,
        joint_to_pure: Tensor,
        cond_state: Tensor,
        cond_actions: Tensor,
        action_mask: Tensor,
        *,
        need_aux_heads: bool = True,
        detach_root_for_state_heads: bool = False,
    ) -> dict[str, Tensor]:
        """运行条件化联合残差头；need_aux_heads=False 时仅算 q_pair 优势支路；detach_root_for_state_heads=True 时阻断状态头对 root 主干的梯度回流。"""
        cond = cond_state[:, :4]  # [pot/5, note/15, has_pot, has_note]

        # 1. 根部条件化编码
        r = self.root_in(torch.cat([root_proj, cond_state], dim=-1))
        for blk in self.root_blocks:
            r = blk(r, cond)
        r = self.root_norm(r)

        # 2. 对齐每个联合动作对应的 Cadenza-II 先验特征
        mask_b = action_mask.bool()
        mask_f = mask_b.float()
        mask_cnt = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)

        has_pure = (joint_to_pure >= 0) & mask_b
        safe_idx = joint_to_pure.clamp_min(0)
        gathered_q = pure_actor_q.gather(1, safe_idx) * has_pure.float()
        gathered_h = pure_act_hidden.gather(
            1, safe_idx.unsqueeze(-1).expand(-1, -1, self.pure_action_dim)
        ) * has_pure.unsqueeze(-1).float()

        # 归一化 Cadenza-II 先验分数使其与残差同量纲（并标明是否存在纯潜能先验）
        prior_feat = torch.stack([gathered_q / 20.0, has_pure.float()], dim=-1)
        r_exp = r.unsqueeze(1).expand(-1, cond_actions.shape[1], -1)
        a_in = torch.cat([r_exp, gathered_h, prior_feat, cond_actions], dim=-1)
        a = self.action_in(a_in)
        for blk in self.action_blocks:
            a = blk(a, cond)
        a = self.action_norm(a)

        # 3. Dueling Prior-Anchored 动作零均值中心化优势
        pure_cnt = has_pure.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        menu_base_q = (gathered_q * has_pure.float()).sum(dim=-1, keepdim=True) / pure_cnt
        anchor_q = torch.where(has_pure, gathered_q, menu_base_q - 0.5)
        anchor_mean = (anchor_q * mask_f).sum(dim=-1, keepdim=True) / mask_cnt
        anchor_adv = (anchor_q - anchor_mean) * mask_f

        raw_main = self.q_head_out(F.silu(self.q_head_hidden(a))).squeeze(-1)
        if self.dual_stage_head:
            g = torch.sigmoid(self.stage_gate(r))
            raw_early = self.early_head_out(F.silu(self.early_head_hidden(a))).squeeze(-1)
            raw_late = self.late_head_out(F.silu(self.late_head_hidden(a))).squeeze(-1)
            raw_delta = raw_main + g * raw_early + (1.0 - g) * raw_late
        else:
            raw_delta = raw_main
        delta_mean = (raw_delta * mask_f).sum(dim=-1, keepdim=True) / mask_cnt
        adv_delta = (raw_delta - delta_mean) * mask_f

        eff_scale = self.prior_scale.clamp(0.8, 5.0)
        q_pair = (eff_scale * anchor_adv + adv_delta).masked_fill(~mask_b, 0.0)

        if not need_aux_heads:
            return {
                "q_pair": q_pair,
                "adv_delta": adv_delta,
                "pure_prior_q": anchor_q,
                "mask": mask_b,
            }

        r_state = r.detach() if detach_root_for_state_heads else r
        v_state = self.state_val_head(r_state)  # [B, 1]
        q_total = (v_state + q_pair).masked_fill(~mask_b, 0.0)

        # 4. 校准早退概率头（状态级 & 动作级；detach_root_for_state_heads=True 时三辅助头均与策略主干完全梯度隔离）
        state_logits = self.state_prob_head(r_state)    # [B, 3] -> (grad, must6, conc1)
        a_prob = a.detach() if detach_root_for_state_heads else a
        action_logits = self.action_prob_head(a_prob)   # [B, A, 3]

        return {
            "q": q_total,
            "q_pair": q_pair,
            "v_state": v_state.squeeze(-1),
            "adv_delta": adv_delta,
            "delta_q": adv_delta,
            "pure_prior_q": anchor_q,
            "state_prob_logits": state_logits,
            "state_probs": torch.sigmoid(state_logits),
            "action_prob_logits": action_logits,
            "action_probs": torch.sigmoid(action_logits),
            "mask": mask_b,
        }

    def forward_branch_split(
        self,
        pure_rows: Tensor,       # [B, P, 958]
        pure_mask: Tensor,       # [B, P] bool
        joint_to_pure: Tensor,   # [B, A] long
        cond_state: Tensor,      # [B, COND_STATE_DIM]
        cond_actions: Tensor,    # [B, A, COND_ACTION_DIM]
        action_mask: Tensor,     # [B, A] bool
    ) -> dict[str, Tensor]:
        """梯度截断分叉前向：pure_core 仅运行一次，仅 q_pair 保留 pure_core 梯度，其余辅助头严格阻断。"""
        rp, ah, aq = self._run_pure_backbone(pure_rows, pure_mask, detach_all=False)
        pure_live = rp.requires_grad or ah.requires_grad or aq.requires_grad
        if not pure_live:
            return self._forward_joint_head(
                rp, ah, aq, joint_to_pure, cond_state, cond_actions, action_mask, need_aux_heads=True
            )

        out_live = self._forward_joint_head(
            rp, ah, aq, joint_to_pure, cond_state, cond_actions, action_mask, need_aux_heads=False
        )
        out_aux = self._forward_joint_head(
            rp.detach(),
            ah.detach(),
            aq.detach(),
            joint_to_pure,
            cond_state,
            cond_actions,
            action_mask,
            need_aux_heads=True,
        )
        mask_b = out_aux["mask"]
        q_total = (out_aux["v_state"].unsqueeze(-1) + out_live["q_pair"]).masked_fill(~mask_b, 0.0)
        return {
            "q": q_total,
            "q_pair": out_live["q_pair"],
            "v_state": out_aux["v_state"],
            "adv_delta": out_aux["adv_delta"],
            "delta_q": out_aux["adv_delta"],
            "pure_prior_q": out_live["pure_prior_q"],
            "state_prob_logits": out_aux["state_prob_logits"],
            "state_probs": out_aux["state_probs"],
            "action_prob_logits": out_aux["action_prob_logits"],
            "action_probs": out_aux["action_probs"],
            "mask": mask_b,
        }

    def forward(
        self,
        pure_rows: Tensor,       # [B, P, 958]
        pure_mask: Tensor,       # [B, P] bool
        joint_to_pure: Tensor,   # [B, A] long (-1 表示无纯潜能对应动作如 BUY_NOTE)
        cond_state: Tensor,      # [B, COND_STATE_DIM]
        cond_actions: Tensor,    # [B, A, COND_ACTION_DIM]
        action_mask: Tensor,     # [B, A] bool
        *,
        detach_pure_all: bool = False,
        detach_pure_for_aux: bool = False,
        detach_root_for_state_heads: bool = False,
    ) -> dict[str, Tensor]:
        if detach_pure_for_aux and not detach_pure_all:
            return self.forward_branch_split(
                pure_rows, pure_mask, joint_to_pure, cond_state, cond_actions, action_mask
            )
        root_proj, pure_act_hidden, pure_actor_q = self._run_pure_backbone(
            pure_rows, pure_mask, detach_all=detach_pure_all
        )
        return self._forward_joint_head(
            root_proj,
            pure_act_hidden,
            pure_actor_q,
            joint_to_pure,
            cond_state,
            cond_actions,
            action_mask,
            need_aux_heads=True,
            detach_root_for_state_heads=detach_root_for_state_heads,
        )

    def trainable_parameter_summary(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        pure = sum(p.numel() for p in self.pure_core.parameters()) + sum(p.numel() for p in self.tail_action.parameters())
        return {
            "total": total,
            "trainable": trainable,
            "pure_backbone": pure,
            "joint_head": total - pure,
        }
