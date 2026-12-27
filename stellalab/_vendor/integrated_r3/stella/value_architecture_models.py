"""Fresh pure-potential critics for the fixed architecture comparison.

``make_model(name, example_features)`` infers only the feature widths. Both
models consume the same public tensors and return FP32 Q values in raw points.
The root encoder runs once for a whole padded action menu. ``mask`` determines
which nonterminal advantages are centred; callers apply it when choosing an
action. Padded Q values are left finite.

The potential-only transfer interface is ``encode_roots``, ``encode_actions``
and ``forward_with_representations``. Root representations have keys ``entity``
([B, 3, 12, 256]), ``role`` ([B, 3, 256]) and ``global`` ([B, 256]); action
representations are [B, A, 256]. No note or tower inputs/parameters are present.
An eventual joint model can import the complete pure module's state_dict and
read these representations without changing the potential feature semantics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


WIDTH = 256
HEADS = 4
ENTITY_SLOTS = 12
ROLE_COUNT = 3
MODEL_VERSION = "stella_potential_architecture_v1"


@dataclass(frozen=True)
class FeatureDimensions:
    entity: int
    role: int
    global_: int
    action: int

    @classmethod
    def from_example(cls, features: Mapping[str, Tensor]) -> "FeatureDimensions":
        return cls(*(int(features[key].shape[-1])
                     for key in ("entity", "role", "global", "action")))


class ResidualMLP(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, hidden)
        self.down = nn.Linear(hidden, width)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.down(F.silu(self.up(self.norm(x))))


class SelfAttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ff = ResidualMLP(WIDTH, 4 * WIDTH)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(
            batch, length, 3, HEADS, WIDTH // HEADS
        ).unbind(2)
        attended = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            dropout_p=0.0,
        )
        x = x + self.out(attended.transpose(1, 2).reshape(batch, length, WIDTH))
        return self.ff(x)


class CrossAttentionBlock(nn.Module):
    """All action queries read one root-shared entity/role/resource memory."""

    def __init__(self):
        super().__init__()
        self.query_norm = nn.LayerNorm(WIDTH)
        self.memory_norm = nn.LayerNorm(WIDTH)
        self.query = nn.Linear(WIDTH, WIDTH)
        self.kv = nn.Linear(WIDTH, 2 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ff = ResidualMLP(WIDTH, 4 * WIDTH)

    def forward(self, actions: Tensor, memory: Tensor, allowed: Tensor) -> Tensor:
        batch, count, _ = actions.shape
        q = self.query(self.query_norm(actions)).reshape(
            batch, count, HEADS, WIDTH // HEADS
        ).transpose(1, 2)
        k, v = self.kv(self.memory_norm(memory)).reshape(
            batch, memory.shape[1], 2, HEADS, WIDTH // HEADS
        ).unbind(2)
        attended = F.scaled_dot_product_attention(
            q, k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=allowed[:, None], dropout_p=0.0,
        )
        actions = actions + self.out(
            attended.transpose(1, 2).reshape(batch, count, WIDTH)
        )
        return self.ff(actions)


class FP32ScalarHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(WIDTH, WIDTH)
        self.out = nn.Linear(WIDTH, 1)
        # Identical Q scale for both fresh architectures: known reward only.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: Tensor) -> Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            h = F.silu(F.linear(
                x.float(), self.hidden.weight.float(), self.hidden.bias.float()
            ))
            return F.linear(
                h, self.out.weight.float(), self.out.bias.float()
            ).squeeze(-1)


class PotentialQ(nn.Module):
    """Common raw-point duelling output and potential transfer interface."""

    def __init__(self, dimensions: FeatureDimensions):
        super().__init__()
        self.feature_dimensions = dimensions
        self.baseline_head = FP32ScalarHead()
        self.advantage_head = FP32ScalarHead()

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    @staticmethod
    def selected_role(features: Mapping[str, Tensor], roles: Tensor) -> Tensor:
        role_id = features["action_role"]
        selected = roles.gather(
            1, role_id.clamp_min(0)[..., None].expand(-1, -1, WIDTH)
        )
        return selected * (role_id >= 0)[..., None]

    def encode_roots(self, features: Mapping[str, Tensor]) -> dict[str, Tensor]:
        raise NotImplementedError

    def encode_actions(
        self, features: Mapping[str, Tensor], roots: Mapping[str, Tensor]
    ) -> Tensor:
        raise NotImplementedError

    def forward_with_representations(
        self, features: Mapping[str, Tensor],
        roots: Mapping[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        if roots is None:
            roots = self.encode_roots(features)
        actions = self.encode_actions(features, roots)
        baseline = self.baseline_head(roots["global"])[:, None]
        raw_advantage = self.advantage_head(actions)
        terminal = features["terminal"].bool()
        continuing = features["mask"].bool() & ~terminal
        count = continuing.sum(-1, keepdim=True).clamp_min(1)
        centre = (raw_advantage * continuing).sum(-1, keepdim=True) / count
        advantage = raw_advantage - centre
        reward = features["reward"].float()
        q = torch.where(terminal, reward, reward + baseline + advantage)
        return {
            **roots, "action": actions, "baseline": baseline,
            "advantage": advantage, "q": q,
        }

    def forward(self, features: Mapping[str, Tensor]) -> Tensor:
        return self.forward_with_representations(features)["q"]


class EntityPotentialQ(PotentialQ):
    architecture = "entity"

    def __init__(self, dimensions: FeatureDimensions):
        super().__init__(dimensions)
        self.entity_input = nn.Linear(dimensions.entity, WIDTH)
        self.role_input = nn.Linear(dimensions.role, WIDTH)
        self.global_input = nn.Linear(dimensions.global_, WIDTH)
        self.action_input = nn.Linear(dimensions.action, WIDTH)
        self.role_binding = nn.Linear(1, WIDTH)
        # Slot position, shared by every role. Roles have no index embedding.
        self.entity_position = nn.Parameter(torch.empty(ENTITY_SLOTS, WIDTH))
        nn.init.normal_(self.entity_position, std=0.02)
        self.local_blocks = nn.Sequential(*(SelfAttentionBlock() for _ in range(2)))
        self.global_blocks = nn.Sequential(*(SelfAttentionBlock() for _ in range(2)))
        self.action_blocks = nn.ModuleList(CrossAttentionBlock() for _ in range(2))
        self.entity_norm = nn.LayerNorm(WIDTH)
        self.role_norm = nn.LayerNorm(WIDTH)
        self.global_norm = nn.LayerNorm(WIDTH)
        self.action_norm = nn.LayerNorm(WIDTH)
        self.register_buffer(
            "entity_role", torch.arange(ROLE_COUNT).repeat_interleave(ENTITY_SLOTS),
            persistent=False,
        )

    def encode_roots(self, features: Mapping[str, Tensor]) -> dict[str, Tensor]:
        entities = self.entity_input(features["entity"]) + self.entity_position
        roles = self.role_input(features["role"])
        local = torch.cat((roles[:, :, None], entities), dim=2)
        local = self.local_blocks(local.flatten(0, 1)).reshape(
            -1, ROLE_COUNT, ENTITY_SLOTS + 1, WIDTH
        )
        global_token = self.global_input(features["global"])[:, None]
        context = self.global_blocks(torch.cat((global_token, local[:, :, 0]), dim=1))
        return {
            "entity": self.entity_norm(local[:, :, 1:]),
            "role": self.role_norm(context[:, 1:]),
            "global": self.global_norm(context[:, 0]),
        }

    def encode_actions(
        self, features: Mapping[str, Tensor], roots: Mapping[str, Tensor]
    ) -> Tensor:
        role_id = features["action_role"]
        binding = (role_id >= 0)[..., None].to(features["action"].dtype)
        actions = (
            self.action_input(features["action"])
            + self.selected_role(features, roots["role"])
            + roots["global"][:, None]
            + self.role_binding(binding)
        )
        memory = torch.cat((
            roots["entity"].flatten(1, 2), roots["role"], roots["global"][:, None]
        ), dim=1)
        # A bound action reads its complete local pool and all team/resources;
        # an unbound action reads every local entity as well as the team.
        local = (role_id[..., None] < 0) | (
            role_id[..., None] == self.entity_role
        )
        allowed = torch.cat((
            local, torch.ones_like(local[..., :ROLE_COUNT + 1])
        ), dim=-1)
        for block in self.action_blocks:
            actions = block(actions, memory, allowed)
        return self.action_norm(actions)


def _entity_parameter_count(dimensions: FeatureDimensions) -> int:
    # Exact count for the fixed d256 / four-head 2+2+2 reference above.
    return 4_878_338 + WIDTH * sum((
        dimensions.entity, dimensions.role, dimensions.global_, dimensions.action
    ))


class MLPPotentialQ(PotentialQ):
    """Strong residual MLP with full ordered role inputs and exact symmetry.

    A role MLP receives all twelve embedded slots in order. The global MLP
    receives the full main/support/support vectors in both support orders and
    averages its two outputs; there is no lossy hand-written role summary or
    auxiliary identity. All action queries share one MLP and one root context.
    """

    architecture = "mlp"
    hidden_width = 384

    def __init__(self, dimensions: FeatureDimensions):
        super().__init__(dimensions)
        hidden = self.hidden_width
        self.entity_input = nn.Linear(dimensions.entity, WIDTH)
        self.entity_position = nn.Parameter(torch.empty(ENTITY_SLOTS, WIDTH))
        nn.init.normal_(self.entity_position, std=0.02)
        self.role_input = nn.Linear(ENTITY_SLOTS * WIDTH + dimensions.role, hidden)
        self.role_output = nn.Linear(hidden, WIDTH)
        self.global_input = nn.Linear(dimensions.global_ + ROLE_COUNT * WIDTH, hidden)
        self.global_output = nn.Linear(hidden, WIDTH)
        self.action_input = nn.Linear(dimensions.action + 2 * WIDTH + 1, hidden)
        self.action_output = nn.Linear(hidden, WIDTH)
        self.entity_norm = nn.LayerNorm(WIDTH)
        self.role_norm = nn.LayerNorm(WIDTH)
        self.global_norm = nn.LayerNorm(WIDTH)
        self.action_norm = nn.LayerNorm(WIDTH)
        # Match useful learned capacity, not unused padding parameters. Four
        # residual blocks contribute 4 * ((2h+1) * ff + 3h) parameters.
        fixed = self.parameter_count + 4 * 3 * hidden
        target = _entity_parameter_count(dimensions)
        self.ff_width = max(128, 64 * round(
            (target - fixed) / (4 * (2 * hidden + 1) * 64)
        ))
        self.role_blocks = nn.Sequential(
            ResidualMLP(hidden, self.ff_width), ResidualMLP(hidden, self.ff_width)
        )
        self.global_block = ResidualMLP(hidden, self.ff_width)
        self.action_block = ResidualMLP(hidden, self.ff_width)
        self.register_buffer("support_order", torch.tensor([0, 2, 1]), persistent=False)
        self.observation = nn.ModuleDict()

    def install_observation_inputs(self, global_width: int = 0, role_width: int = 0):
        """Optional zero-start residuals; absent observations execute no adapter."""
        reference = self.entity_input.weight
        for key, size in (("global", global_width), ("role", role_width)):
            if key in self.observation and self.observation[key].in_features != size:
                raise ValueError(f"Existing {key} observation schema has a different width")
            if size and key not in self.observation:
                layer = nn.Linear(size, WIDTH, bias=False, device=reference.device, dtype=reference.dtype)
                nn.init.zeros_(layer.weight)
                self.observation[key] = layer
        return self

    @property
    def model_config(self):
        return {f"observation_{key}_width": self.observation[key].in_features if key in self.observation else 0
                for key in ("global", "role")}

    def _public_observation(self, key, features, value):
        feature = features.get(f"observation_{key}")
        if feature is None:
            return value
        if key not in self.observation:
            raise ValueError(f"Install the optional {key} observation adapter before enabling this field")
        return value + self.observation[key](feature)

    def encode_roots(self, features: Mapping[str, Tensor]) -> dict[str, Tensor]:
        entities = self.entity_norm(
            self.entity_input(features["entity"]) + self.entity_position
        )
        role_packet = torch.cat((entities.flatten(2), features["role"]), dim=-1)
        roles = self.role_norm(self.role_output(
            self.role_blocks(F.silu(self.role_input(role_packet)))
        ))
        roles = self._public_observation("role", features, roles)
        # Symmetrisation retains both full support vectors before learning.
        forward_order = roles.flatten(1)
        reverse_order = roles.index_select(1, self.support_order).flatten(1)
        team = torch.stack((forward_order, reverse_order), dim=1)
        global_packet = torch.cat((
            features["global"][:, None].expand(-1, 2, -1), team
        ), dim=-1)
        global_ = self.global_output(self.global_block(
            F.silu(self.global_input(global_packet))
        )).mean(1)
        global_ = self._public_observation("global", features, self.global_norm(global_))
        return {
            "entity": entities, "role": roles,
            "global": global_,
        }

    def encode_actions(
        self, features: Mapping[str, Tensor], roots: Mapping[str, Tensor]
    ) -> Tensor:
        count = features["action"].shape[1]
        binding = (features["action_role"] >= 0)[..., None]
        packet = torch.cat((
            features["action"], self.selected_role(features, roots["role"]),
            roots["global"][:, None].expand(-1, count, -1),
            binding.to(features["action"].dtype),
        ), dim=-1)
        actions = self.action_output(self.action_block(
            F.silu(self.action_input(packet))
        ))
        return self.action_norm(actions)


def make_model(
    architecture: str, example_features: Mapping[str, Tensor], *,
    observation_global_width: int = 0, observation_role_width: int = 0,
) -> PotentialQ:
    """Build an independently initialised model; old R4 weights are unrelated."""
    dimensions = FeatureDimensions.from_example(example_features)
    if architecture == "entity":
        return EntityPotentialQ(dimensions)
    if architecture == "mlp":
        return MLPPotentialQ(dimensions).install_observation_inputs(
            observation_global_width, observation_role_width)
    raise ValueError(f"Unknown potential architecture: {architecture!r}")
