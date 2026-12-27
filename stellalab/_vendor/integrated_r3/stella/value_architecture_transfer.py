"""Minimal pure-checkpoint -> joint-readout prototype, independent of Joint V3.

The caller supplies the full pure legal menu and a semantic joint-to-pure
action index, not a truncated/reordered menu passed back into the pure critic.
Each joint action uses index -1 when it has no pure counterpart. Joint public
state [B,S] and per-action note/public features [B,J,N] belong to the caller;
this module neither constructs a joint simulator state nor assumes that the
two environments have the same continuation values.

``joint_immediate`` is [B,J,2], in raw (potential points, concerto levels).
NaN explicitly means an unknown immediate component. The learned U correction
and L residual target the same joint continuation policy. With no pure prior,
the U head learns the complete value beyond the known immediate component;
with an unknown immediate it learns that component too. Returned known/prior
flags distinguish an unknown component from an observed zero.

``encode_episode_weight`` embeds raw lambda in [0,5] through lambda/10 and
produces a FiLM context shared by both learned components. Cache it for an
episode with fixed model weights, or once per training graph. The raw lambda
is retained for the final U + lambda * L; U corrections are never multiplied
by lambda. A mixed-lambda batch can reuse or index-select the same context.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .value_architecture_models import (
    WIDTH, CrossAttentionBlock, FP32ScalarHead, PotentialQ, make_model,
)


@dataclass(frozen=True)
class EpisodeWeightContext:
    raw: Tensor  # [B,1], original public lambda, used in the final sum.
    gain: Tensor  # [B,1,256], learned FiLM gain from lambda/10.
    shift: Tensor  # [B,1,256], learned FiLM shift from lambda/10.

    def index_select(self, index: Tensor) -> "EpisodeWeightContext":
        """Reorder/repeat episodes without running the weight encoder again."""
        return EpisodeWeightContext(*(value.index_select(0, index)
                                      for value in (self.raw, self.gain, self.shift)))


def load_pure_checkpoint(
    checkpoint: str | Path | BinaryIO,
    example_pure_features: Mapping[str, Tensor], *,
    expected_signature: str | None = None,
    freeze: bool = True,
) -> tuple[nn.Module, dict]:
    """Strictly copy every pure tensor from comparison-runner best.pt format."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if expected_signature is not None and saved["signature"] != expected_signature:
        raise ValueError("Pure checkpoint signature does not match the requested experiment")
    if saved["architecture"] == "high":
        from .value_architecture_high import make_high_model
        pure = make_high_model(example_pure_features, **saved["config"])
    else:
        pure = make_model(saved["architecture"], example_pure_features, **saved.get("config", {}))
    pure.load_state_dict(saved["state_dict"], strict=True)
    pure.to(example_pure_features["entity"].device)
    pure.requires_grad_(not freeze)
    if freeze:
        pure.eval()
    metadata = {key: saved[key] for key in ("architecture", "seed", "step", "signature")}
    if "config" in saved:
        metadata["config"] = saved["config"]
    return pure, metadata


class JointPotentialReadout(nn.Module):
    """Frozen/importable pure module plus lambda-conditioned joint corrections.

    Pure centring happens once on its complete original menu. Joint branches
    have no action-menu centring or joint-action self-attention, so inserting
    or permuting joint actions does not change another action's initial prior.
    Known joint U immediate replaces the mapped pure immediate; all other
    changes to continuation value are learned as U correction and L residual.
    """

    def __init__(self, pure: nn.Module, joint_state_width: int, note_action_width: int):
        super().__init__()
        self.pure = pure
        # High-capacity imports also expose their wide activations. A joint
        # action may read them directly instead of relying on the base interface
        # to summarize what notes or a new payment might make relevant.
        wide = getattr(getattr(pure, "config", None), "width", None)
        self.wide_inputs = nn.ModuleDict({k:nn.Linear(wide, WIDTH, bias=False)
            for k in ("entity", "role", "global", "action")} if wide is not None else {})
        # Full root memory remains available through cross-attention, including
        # every ordered entity, all roles and the root-global representation.
        self.joint_input = nn.Linear(
            2 * WIDTH + joint_state_width + note_action_width + 6, WIDTH
        )
        self.weight_encoder = nn.Sequential(
            nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 2 * WIDTH)
        )
        self.cross = CrossAttentionBlock()
        self.norm = nn.LayerNorm(WIDTH)
        self.u_correction = FP32ScalarHead()
        self.l_residual = FP32ScalarHead()
        self.checkpoint_metadata: dict = {}

    @classmethod
    def from_checkpoint(
        cls, checkpoint: str | Path | BinaryIO,
        example_pure_features: Mapping[str, Tensor],
        joint_state_width: int, note_action_width: int, *,
        expected_signature: str | None = None, freeze_pure: bool = True,
    ) -> "JointPotentialReadout":
        pure, metadata = load_pure_checkpoint(
            checkpoint, example_pure_features,
            expected_signature=expected_signature, freeze=freeze_pure,
        )
        readout = cls(pure, joint_state_width, note_action_width)
        readout.checkpoint_metadata = metadata
        return readout.to(example_pure_features["entity"].device)

    def encode_episode_weight(self, lambda_raw: Tensor) -> EpisodeWeightContext:
        """Encode [B] or [B,1] once; the internal input is raw lambda / 10."""
        raw = lambda_raw.float().reshape(-1, 1)
        torch._assert_async((torch.isfinite(raw) & (raw >= 0) & (raw <= 5)).all(),
                            "Episode concerto weight must be finite and in [0,5]")
        gain, shift = self.weight_encoder(raw / 10).chunk(2, dim=-1)
        return EpisodeWeightContext(raw, torch.tanh(gain)[:, None], shift[:, None])

    def encode_pure_menu(self, pure_features: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """One full-menu pure call; its cache can score several joint menus."""
        return {
            **self.pure.forward_with_representations(pure_features),
            "reward": pure_features["reward"].float(),
        }

    @staticmethod
    def _gather(value: Tensor, index: Tensor) -> Tensor:
        if value.ndim == 2:
            return value.gather(1, index.clamp_min(0))
        return value.gather(1, index.clamp_min(0)[..., None].expand(-1, -1, value.shape[-1]))

    def read_joint(
        self, pure_menu: Mapping[str, Tensor], joint_state: Tensor,
        note_actions: Tensor, pure_action_index: Tensor, joint_immediate: Tensor,
        episode_weight: Tensor | EpisodeWeightContext,
    ) -> dict[str, Tensor]:
        """Score a joint menu using explicit pure indices; NaN immediate = unknown.

        Arguments have shapes [B,S], [B,J,N], long [B,J], [B,J,2], and
        lambda [B]/[B,1] or a precomputed EpisodeWeightContext. Every mapped
        index denotes a legal action in the unchanged complete pure menu.
        """
        weight = (episode_weight if isinstance(episode_weight, EpisodeWeightContext)
                  else self.encode_episode_weight(episode_weight))
        has_prior = pure_action_index >= 0
        pure_q = self._gather(pure_menu["q"], pure_action_index)
        pure_reward = self._gather(pure_menu["reward"], pure_action_index)
        pure_action = self._gather(pure_menu["action"], pure_action_index)
        pure_action = pure_action * has_prior[..., None]
        immediate_known = torch.isfinite(joint_immediate)
        immediate = torch.where(immediate_known, joint_immediate, 0.0).float()
        # For common actions, add the exact known immediate difference to the
        # copied pure Q, rather than subtracting/re-adding its continuation.
        immediate_change = torch.where(
            immediate_known[..., 0], immediate[..., 0] - pure_reward, 0.0
        )
        u_base = torch.where(has_prior, pure_q + immediate_change, immediate[..., 0])
        count = pure_action_index.shape[1]
        packet = torch.cat((
            pure_action,
            pure_menu["global"][:, None].expand(-1, count, -1),
            joint_state[:, None].expand(-1, count, -1), note_actions,
            has_prior[..., None].to(note_actions.dtype), u_base[..., None],
            immediate, immediate_known.to(note_actions.dtype),
        ), dim=-1)
        actions = F.silu(self.joint_input(packet))
        if self.wide_inputs:
            wide_action = self._gather(pure_menu["wide_action"], pure_action_index)
            actions = actions + self.wide_inputs["action"](wide_action) * has_prior[..., None]
        actions = actions * (1 + weight.gain) + weight.shift
        memory = torch.cat((
            pure_menu["entity"].flatten(1, 2), pure_menu["role"],
            pure_menu["global"][:, None],
        ), dim=1)
        if self.wide_inputs:
            memory = torch.cat((memory, self.wide_inputs["entity"](pure_menu["wide_entity"].flatten(1,2)),
                                self.wide_inputs["role"](pure_menu["wide_role"]),
                                self.wide_inputs["global"](pure_menu["wide_global"])[:, None]), dim=1)
        allowed = torch.ones(
            (*pure_action_index.shape, memory.shape[1]), dtype=torch.bool,
            device=pure_action_index.device,
        )
        actions = self.norm(self.cross(actions, memory, allowed))
        correction_u = self.u_correction(actions)
        residual_l = self.l_residual(actions)
        delta_u = u_base + correction_u
        delta_l = immediate[..., 1] + residual_l
        return {
            "q": delta_u + weight.raw * delta_l,
            "delta_u": delta_u, "delta_l": delta_l,
            "u_correction": correction_u, "l_residual": residual_l,
            "pure_prior": torch.where(has_prior, pure_q, torch.nan),
            "has_pure_prior": has_prior,
            "joint_immediate": joint_immediate,
            "immediate_known": immediate_known,
        }

    def forward(
        self, pure_features: Mapping[str, Tensor], joint_state: Tensor,
        note_actions: Tensor, pure_action_index: Tensor, joint_immediate: Tensor,
        episode_weight: Tensor | EpisodeWeightContext,
    ) -> dict[str, Tensor]:
        return self.read_joint(
            self.encode_pure_menu(pure_features), joint_state, note_actions,
            pure_action_index, joint_immediate, episode_weight,
        )


def cpu_example() -> list[dict]:
    """In-memory best.pt examples for both architectures; no simulator or GPU."""
    import io

    torch.set_num_threads(2)
    torch.manual_seed(17)
    batch, pure_count = 2, 4
    features = {
        "entity": torch.randn(batch, 3, 12, 34),
        "role": torch.randn(batch, 3, 140),
        "global": torch.randn(batch, 310),
        "action": torch.randn(batch, pure_count, 240),
        "action_role": torch.tensor([[0, 1, 2, -1], [2, 1, 0, -1]]),
        "reward": torch.tensor([[0., 1., 2., 0.], [2., 1., 0., 0.]]),
        "terminal": torch.zeros(batch, pure_count, dtype=torch.bool),
        "mask": torch.ones(batch, pure_count, dtype=torch.bool),
    }
    joint_state, note_actions = torch.randn(batch, 7), torch.randn(batch, 5, 9)
    indices = torch.tensor([[2, -1, 0, 1, -1], [1, -1, 2, 0, -1]])
    has_prior = indices >= 0
    immediate = torch.zeros(batch, 5, 2)
    immediate[..., 0] = torch.where(
        has_prior, features["reward"].gather(1, indices.clamp_min(0)), 0.75
    )
    immediate[:, 1, 1] = 2.0
    immediate[:, 4] = torch.nan
    lambda_raw = torch.tensor([0., 5.])
    results = []
    for architecture in ("mlp", "entity"):
        pure = make_model(architecture, features)
        # Nontrivial pure Q values prove that transfer copies a learned prior,
        # rather than obtaining equality only from the zero-head initialiser.
        with torch.no_grad():
            pure.baseline_head.out.weight.normal_(std=0.02)
            pure.advantage_head.out.weight.normal_(std=0.02)
        checkpoint = io.BytesIO()
        signature = f"cpu-example:{architecture}"
        torch.save({"architecture": architecture, "state_dict": pure.state_dict(),
                    "seed": 17, "step": 1, "signature": signature}, checkpoint)
        checkpoint.seek(0)
        joint = JointPotentialReadout.from_checkpoint(
            checkpoint, features, 7, 9, expected_signature=signature
        )
        strict_copy = all(torch.equal(value, joint.pure.state_dict()[key])
                          for key, value in pure.state_dict().items())
        assert strict_copy
        with torch.no_grad():
            menu = joint.encode_pure_menu(features)
            context = joint.encode_episode_weight(lambda_raw)
            initial = joint.read_joint(menu, joint_state, note_actions, indices, immediate, context)
            expected = menu["q"].gather(1, indices.clamp_min(0))
            common_error = (initial["delta_u"][has_prior] - expected[has_prior]).abs().max().item()
            assert common_error == 0.0
            permutation = torch.tensor([4, 0, 3, 1, 2])
            permuted = joint.read_joint(
                menu, joint_state, note_actions[:, permutation], indices[:, permutation],
                immediate[:, permutation], context,
            )
            assert torch.equal(permuted["q"], initial["q"][:, permutation])
            assert torch.isnan(initial["pure_prior"][:, 1]).all()
            assert not initial["immediate_known"][:, 4].any()
            known_new_q = initial["q"][:, 1].tolist()
            joint.u_correction.out.bias.fill_(1.25)
            joint.l_residual.out.bias.fill_(0.5)
            corrected = joint.read_joint(menu, joint_state, note_actions, indices, immediate, context)
            assert torch.allclose(corrected["q"] - initial["q"],
                                  torch.tensor([1.25, 3.75])[:, None].expand(-1, 5))
            # Exercise cached FiLM with nonconstant output heads as well.
            joint.u_correction.out.weight.normal_(std=0.01)
            joint.l_residual.out.weight.normal_(std=0.01)
            cached = joint.read_joint(menu, joint_state, note_actions, indices, immediate, context)
            direct = joint.read_joint(menu, joint_state, note_actions, indices, immediate, lambda_raw)
            cache_error = (cached["q"] - direct["q"]).abs().max().item()
            assert cache_error == 0.0
        results.append({
            "architecture": architecture, "strict_state_dict_copy": strict_copy,
            "common_action_max_difference": common_error, "joint_permutation_difference": 0.0,
            "lambda_raw": lambda_raw.tolist(), "known_new_action_initial_q": known_new_q,
            "unknown_new_action_immediate_known": initial["immediate_known"][:, 4].tolist(),
            "nonzero_correction_q_increase": [1.25, 3.75],
            "cached_weight_max_difference": cache_error,
        })
    return results


if __name__ == "__main__":
    import json

    print(json.dumps(cpu_example(), indent=2))
