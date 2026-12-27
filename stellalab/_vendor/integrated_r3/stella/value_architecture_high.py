"""Expandable pure-potential candidate above the complete trained MLP baseline.

The original MLP is retained intact. A new hierarchy reads the full raw public
entity/role/global/action tensors and learns a continuation-only residual.
Every attention stage can read every role: ownership and action binding are
finite learned relation biases, never exclusion masks or auxiliary identities.

Default: d384, 6 heads, 2 local + 2 team/resource + 2 action layers, FF=4d.
The same feature semantics support d512/8 heads and additional identity-start
layers. Final residual score projections start at zero with no zero multiplier;
they receive gradients immediately and open the deeper branch after one update.

Checkpoints use architecture='high', config=model.model_config, state_dict,
seed, step and signature. The config includes width, heads and all stage depths.
The common 256-wide transfer interface includes learned bridges from the rich
branch; wide_entity/role/global/action additionally expose its full width.
This candidate has not undergone a formal architecture comparison.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import BinaryIO, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .features import FEATURE_DIM, STATE_DIM, TARGET_SCALE
from .network import QNetwork
from .value_architecture_models import (
    ENTITY_SLOTS, ROLE_COUNT, WIDTH, FeatureDimensions, make_model,
)
from .value_architecture_absolute import AbsoluteQRefit


@dataclass(frozen=True)
class HighPotentialConfig:
    width: int = 384
    heads: int = 6
    local_layers: int = 2
    global_layers: int = 2
    action_layers: int = 2
    ff_multiplier: int = 4
    observation_global_width: int = 0
    observation_role_width: int = 0
    absolute_refit_width: int = 0
    absolute_refit_max_coins: int = 280
    absolute_refit_common: bool = False
    action_teacher: bool = False


class WideFeedForward(nn.Module):
    def __init__(self, width: int, multiplier: int, *, identity_start: bool = False):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, multiplier * width)
        self.down = nn.Linear(multiplier * width, width)
        if identity_start:
            nn.init.zeros_(self.down.weight)
            nn.init.zeros_(self.down.bias)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.down(F.silu(self.up(self.norm(x))))


class RelationAttentionBlock(nn.Module):
    """Full attention with a soft same-role bias; all other roles stay visible."""

    def __init__(self, config: HighPotentialConfig, *, cross: bool = False,
                 identity_start: bool = False):
        super().__init__()
        width = config.width
        self.width, self.heads, self.cross = width, config.heads, cross
        self.query_norm = nn.LayerNorm(width)
        if cross:
            self.memory_norm = nn.LayerNorm(width)
            self.query = nn.Linear(width, width)
            self.kv = nn.Linear(width, 2 * width)
        else:
            self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.same_role_bias = nn.Parameter(torch.full((config.heads,), 0.25))
        self.ff = WideFeedForward(width, config.ff_multiplier, identity_start=identity_start)
        if identity_start:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, queries: Tensor, relation: Tensor,
                memory: Tensor | None = None) -> Tensor:
        batch, length, width = queries.shape
        if self.cross:
            q = self.query(self.query_norm(queries)).reshape(
                batch, length, self.heads, width // self.heads
            )
            k, v = self.kv(self.memory_norm(memory)).reshape(
                batch, memory.shape[1], 2, self.heads, width // self.heads
            ).unbind(2)
        else:
            q, k, v = self.qkv(self.query_norm(queries)).reshape(
                batch, length, 3, self.heads, width // self.heads
            ).unbind(2)
        # relation is [B or 1,Q,K]; its only meaning is same bound object.
        bias = relation[:, None].to(q.dtype) * self.same_role_bias[None, :, None, None].to(q.dtype)
        attended = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=bias, dropout_p=0.0,
        )
        queries = queries + self.out(attended.transpose(1, 2).reshape(batch, length, width))
        return self.ff(queries)


class WideScalarHead(nn.Module):
    """FP32 raw-point residual, with only its final affine map zeroed."""

    def __init__(self, width: int):
        super().__init__()
        self.hidden = nn.Linear(width + WIDTH, width)
        self.out = nn.Linear(width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, wide: Tensor, common: Tensor) -> Tensor:
        with torch.autocast(device_type=wide.device.type, enabled=False):
            packet = torch.cat((wide.float(), common.float()), dim=-1)
            hidden = F.silu(F.linear(
                packet, self.hidden.weight.float(), self.hidden.bias.float()
            ))
            return F.linear(hidden, self.out.weight.float(), self.out.bias.float()).squeeze(-1)


class PublicActionTeacher(nn.Module):
    """The M213 public-action network stored as ordinary trainable parameters."""

    hidden = (1024, 768, 512)

    def __init__(self, source: QNetwork | None = None, *, device):
        super().__init__()
        from .fit_torch import TorchQ

        if source is None:
            source = QNetwork(FEATURE_DIM, self.hidden, heuristic_init=False)
        if source.is_structured or source.input_dim != FEATURE_DIM or source.hidden != self.hidden:
            raise ValueError("The action teacher requires the flat 958/1024/768/512 M213 architecture")
        self.mlp = TorchQ(source, device)
        self.high_gain = nn.Parameter(torch.zeros((), dtype=torch.float32, device=device))

    def forward(self, raw_public: Tensor) -> Tensor:
        """Score the original menu rows, including coordinate 957, in raw points."""
        q = self.mlp(raw_public.float(), amp=False)
        return q.reshape(raw_public.shape[:2]) * TARGET_SCALE

    def calibration_offset(self, features: Mapping[str, Tensor]) -> Tensor:
        """Existing additive state term shared by all actions in an unanchored menu."""
        mask = features["mask"].bool()
        raw = features["raw_public"]
        first = mask.long().argmax(-1)
        state = raw[torch.arange(len(first), device=raw.device), first, :STATE_DIM]
        weights = self.mlp.weights
        with torch.autocast(device_type=raw.device.type, enabled=False):
            common = state.detach().float() @ weights["skip_W"][:STATE_DIM] + weights["head_b"][0]
            common = common * TARGET_SCALE * (1 - self.high_gain.detach())
        # The exact terminal anchor subtracts this common term from the entire menu.
        anchored = (features["terminal"].bool() & mask).any(-1)
        return common.masked_fill(anchored, 0.)


class HighPotentialQ(nn.Module):
    architecture = "high"

    def __init__(self, dimensions: FeatureDimensions,
                 config: HighPotentialConfig = HighPotentialConfig()):
        super().__init__()
        self.feature_dimensions, self.config = dimensions, config
        width = config.width
        example = {key: torch.empty(0, dim) for key, dim in (
            ("entity", dimensions.entity), ("role", dimensions.role),
            ("global", dimensions.global_), ("action", dimensions.action)
        )}
        self.base = make_model("mlp", example)
        self.raw = nn.ModuleDict({
            "entity": nn.Linear(dimensions.entity, width),
            "role": nn.Linear(dimensions.role, width),
            "global": nn.Linear(dimensions.global_, width),
            "action": nn.Linear(dimensions.action, width),
            "binding": nn.Linear(1, width),
        })
        self.slot_position = nn.Parameter(torch.empty(ENTITY_SLOTS, width))
        self.token_type = nn.Parameter(torch.empty(3, width))
        nn.init.normal_(self.slot_position, std=0.02)
        nn.init.normal_(self.token_type, std=0.02)
        self.local_blocks = nn.ModuleList(RelationAttentionBlock(config) for _ in range(config.local_layers))
        self.global_blocks = nn.ModuleList(RelationAttentionBlock(config, cross=True)
                                           for _ in range(config.global_layers))
        self.action_blocks = nn.ModuleList(RelationAttentionBlock(config, cross=True)
                                           for _ in range(config.action_layers))
        self.norms = nn.ModuleDict({key: nn.LayerNorm(width)
                                   for key in ("entity", "role", "global", "action")})
        self.bridges = nn.ModuleDict({key: nn.Linear(width, WIDTH)
                                     for key in ("entity", "role", "global", "action")})
        # The projected entity/role/global interfaces participate in scoring,
        # so the bridges are learned during pure training, not unused exports.
        self.lifts = nn.ModuleDict({key: nn.Linear(WIDTH, width, bias=False)
                                   for key in ("entity", "role", "global")})
        self.residual_baseline = WideScalarHead(width)
        self.residual_advantage = WideScalarHead(width)
        owners = torch.cat((
            torch.arange(ROLE_COUNT).repeat_interleave(ENTITY_SLOTS),
            torch.arange(ROLE_COUNT), torch.tensor([-1]),
        ))
        self.register_buffer("memory_owner", owners, persistent=False)
        team_owner = torch.tensor([0, 1, 2, -1])
        self.register_buffer("team_owner", team_owner, persistent=False)
        self.register_buffer("local_relation", self._relation(owners[None], owners), persistent=False)
        self.register_buffer("team_relation", self._relation(team_owner[None], owners), persistent=False)
        self.base_checkpoint_metadata: dict = {}
        self.observation = nn.ModuleDict()
        self.install_observation_inputs(config.observation_global_width, config.observation_role_width)
        self.absolute_refit = None
        if config.absolute_refit_width or config.absolute_refit_common:
            self.install_absolute_refit(max_coins=config.absolute_refit_max_coins,
                width=config.absolute_refit_width or 128, tail=bool(config.absolute_refit_width),
                common=config.absolute_refit_common)
        self.action_teacher: PublicActionTeacher | None = None
        if config.action_teacher:
            self.action_teacher = PublicActionTeacher(device=self.raw["global"].weight.device)

    @property
    def requires_raw_public(self) -> bool:
        return self.action_teacher is not None

    def install_action_teacher(self, source: QNetwork | str | Path) -> "HighPotentialQ":
        """Initialize the owned action scorer once from an M213 checkpoint.

        Only teacher-enabled models consume raw_public [B, A, 958] in forward.
        The source is discarded after copying its parameters into the model.
        """
        if not isinstance(source, QNetwork):
            source = QNetwork.load(source, frozen=True)
        teacher = PublicActionTeacher(source, device=self.raw["global"].weight.device)
        self.action_teacher = teacher
        self.config = replace(self.config, action_teacher=True)
        return self

    def install_observation_inputs(self, global_width: int, role_width: int):
        """Attach fixed, public-only observation slots without changing any existing score.

        Each projection starts at zero but has no multiplicative zero gate: once
        observed fields are enabled it can learn. The same role map is used for
        both supports. Old high checkpoints have zero widths and still load strictly.
        """
        reference = self.raw["global"].weight
        for key, size in (("global",global_width),("role",role_width)):
            if key in self.observation:
                if self.observation[key].in_features != size:
                    raise ValueError(f"Existing {key} observation schema has a different width.")
            elif size:
                layer = nn.Linear(size,self.config.width,bias=False,device=reference.device,dtype=reference.dtype)
                nn.init.zeros_(layer.weight)
                self.observation[key] = layer
        self.config = replace(self.config,observation_global_width=global_width,
                              observation_role_width=role_width)
        return self

    def install_absolute_refit(self, *, max_coins: int = 280, width: int = 128,
                              tail: bool = True, common: bool = True):
        """Attach zero-start absolute-Q corrections; the existing high stays intact.

        Offline fitting may freeze the high, cache its Q/root representations,
        and call ``absolute_refit.tail_values(features, cached_q)`` directly.
        The common linear map reads cat(root['global'], root['wide_global']).
        Use common=False or tail=False to enable just one component.
        """
        tail_width = width if tail else 0
        if self.absolute_refit is None:
            reference = self.raw["global"].weight
            self.absolute_refit = AbsoluteQRefit(self.feature_dimensions,
                high_width=self.config.width, width=tail_width, max_coins=max_coins,
                common=common).to(device=reference.device, dtype=reference.dtype)
        elif (self.absolute_refit.width != tail_width
              or (self.absolute_refit.common is not None) != common):
            raise ValueError("The absolute refit is already installed with different head widths/options")
        self.absolute_refit.max_coins = max_coins
        self.config = replace(self.config, absolute_refit_width=tail_width,
            absolute_refit_max_coins=max_coins, absolute_refit_common=common)
        return self

    @property
    def model_config(self) -> dict[str, int | bool]:
        result = {**asdict(self.config), "local_layers": len(self.local_blocks),
                  "global_layers": len(self.global_blocks), "action_layers": len(self.action_blocks)}
        # Legacy checkpoints keep exactly the old config/hash fields when no
        # refit is enabled. New state_dict tensors likewise exist only on opt-in.
        if not self.config.absolute_refit_width:
            result.pop("absolute_refit_width")
        if not self.config.absolute_refit_common:
            result.pop("absolute_refit_common")
        if self.absolute_refit is None:
            result.pop("absolute_refit_max_coins")
        if self.action_teacher is None:
            result.pop("action_teacher")
        return result

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def parameter_breakdown(self) -> dict[str, int]:
        def count(module):
            return sum(parameter.numel() for parameter in module.parameters())
        result = {
            "complete_mlp_baseline": count(self.base),
            "raw_inputs_and_positions": count(self.raw) + self.slot_position.numel() + self.token_type.numel(),
            "local_attention": count(self.local_blocks),
            "team_resource_attention": count(self.global_blocks),
            "action_queries": count(self.action_blocks),
            "interface_bridges_and_lifts": count(self.bridges) + count(self.lifts),
            "wide_normalization": count(self.norms),
            "continuation_score_heads": count(self.residual_baseline) + count(self.residual_advantage),
            "public_observation_reserve": count(self.observation),
        }
        if self.absolute_refit is not None:
            result["absolute_q_refit"] = count(self.absolute_refit)
        if self.action_teacher is not None:
            result["public_action_teacher"] = count(self.action_teacher)
        return {**result, "total": sum(result.values())}

    @classmethod
    def from_mlp_checkpoint(
        cls, checkpoint: str | Path | BinaryIO, example_features: Mapping[str, Tensor], *,
        expected_signature: str | None = None, freeze_base: bool = False, **config,
    ) -> "HighPotentialQ":
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["architecture"] != "mlp":
            raise ValueError("The high-capacity baseline must be a complete MLP checkpoint")
        if expected_signature is not None and saved["signature"] != expected_signature:
            raise ValueError("MLP checkpoint signature does not match the requested experiment")
        model = make_high_model(example_features, **config)
        model.base.load_state_dict(saved["state_dict"], strict=True)
        model.base.requires_grad_(not freeze_base)
        model.base_checkpoint_metadata = {
            key: saved[key] for key in ("architecture", "seed", "step", "signature")
        }
        return model.to(example_features["entity"].device)

    def checkpoint_dict(self, *, seed: int, step: int, signature: str) -> dict:
        return {"architecture": self.architecture, "config": self.model_config,
                "state_dict": self.state_dict(), "seed": seed, "step": step,
                "signature": signature, "base_checkpoint": self.base_checkpoint_metadata}

    def append_depth(self, *, local: int = 0, global_: int = 0, action: int = 0) -> None:
        """Append trainable identity-start blocks without changing current Q.

        New attention-output and FF-output maps are zero, not their inputs or
        multiplicative gates. Their output-map gradients can therefore learn.
        """
        parameter = next(self.parameters())
        for blocks, count, cross in ((self.local_blocks, local, False),
                                     (self.global_blocks, global_, True),
                                     (self.action_blocks, action, True)):
            blocks.extend(RelationAttentionBlock(self.config, cross=cross, identity_start=True).to(
                device=parameter.device, dtype=parameter.dtype
            ) for _ in range(count))

    @staticmethod
    def _relation(query_owner: Tensor, memory_owner: Tensor) -> Tensor:
        return (query_owner[..., None] >= 0) & (query_owner[..., None] == memory_owner)

    @staticmethod
    def _selected(roles: Tensor, action_role: Tensor) -> Tensor:
        selected = roles.gather(1, action_role.clamp_min(0)[..., None].expand(-1, -1, roles.shape[-1]))
        return selected * (action_role >= 0)[..., None]

    @staticmethod
    def _base_roots(roots: Mapping[str, Tensor]) -> dict[str, Tensor]:
        return {key: roots[f"base_{key}"] for key in ("entity", "role", "global")}

    def encode_roots(self, features: Mapping[str, Tensor]) -> dict[str, Tensor]:
        # The high branch owns these adapters; its bare MLP keeps the old inputs.
        base = self.base.encode_roots({key: value for key, value in features.items()
                                      if not key.startswith("observation_")})
        roles = self.raw["role"](features["role"]) + self.token_type[1]
        if "role" in self.observation and "observation_role" in features:
            roles = roles + self.observation["role"](features["observation_role"])
        entities = (self.raw["entity"](features["entity"]) + self.slot_position
                    + self.token_type[0] + roles[:, :, None])
        global_ = self.raw["global"](features["global"]) + self.token_type[2]
        if "global" in self.observation and "observation_global" in features:
            global_ = global_ + self.observation["global"](features["observation_global"])
        tokens = torch.cat((entities.flatten(1, 2), roles, global_[:, None]), dim=1)
        for block in self.local_blocks:
            tokens = block(tokens, self.local_relation)
        entities = tokens[:, :ROLE_COUNT * ENTITY_SLOTS].reshape(
            -1, ROLE_COUNT, ENTITY_SLOTS, self.config.width
        )
        team = tokens[:, ROLE_COUNT * ENTITY_SLOTS:]
        for block in self.global_blocks:
            # Team queries directly read all rich entities as well as all roles.
            memory = torch.cat((entities.flatten(1, 2), team), dim=1)
            team = block(team, self.team_relation, memory)
        wide = {"entity": self.norms["entity"](entities),
                "role": self.norms["role"](team[:, :ROLE_COUNT]),
                "global": self.norms["global"](team[:, -1])}
        result = {key: base[key] + self.bridges[key](wide[key]) for key in wide}
        result.update({f"wide_{key}": value for key, value in wide.items()})
        result.update({f"base_{key}": value for key, value in base.items()})
        return result

    def _action_representations(
        self, features: Mapping[str, Tensor], roots: Mapping[str, Tensor], base_actions: Tensor,
    ) -> tuple[Tensor, Tensor]:
        action_role = features["action_role"]
        binding = (action_role >= 0)[..., None].to(features["action"].dtype)
        actions = (self.raw["action"](features["action"])
                   + self._selected(roots["wide_role"], action_role)
                   + roots["wide_global"][:, None] + self.raw["binding"](binding))
        rich = {key: roots[f"wide_{key}"] + self.lifts[key](roots[key])
                for key in ("entity", "role", "global")}
        memory = torch.cat((rich["entity"].flatten(1, 2), rich["role"], rich["global"][:, None]), dim=1)
        relation = self._relation(action_role, self.memory_owner)
        for block in self.action_blocks:
            actions = block(actions, relation, memory)
        wide_actions = self.norms["action"](actions)
        return base_actions + self.bridges["action"](wide_actions), wide_actions

    def encode_actions(self, features: Mapping[str, Tensor], roots: Mapping[str, Tensor]) -> Tensor:
        base_actions = self.base.encode_actions(features, self._base_roots(roots))
        return self._action_representations(features, roots, base_actions)[0]

    def score_migrated_actions(self, features: Mapping[str, Tensor], high_q: Tensor | None = None) -> Tensor:
        """Use the shared terminal anchor; a frozen zero-gain actor can omit high_q."""
        raw_public = features["raw_public"]
        if raw_public.shape != (*features["mask"].shape, FEATURE_DIM):
            raise ValueError(f"Expected raw_public [B, A, {FEATURE_DIM}] aligned with the full pure menu")
        mask = features["mask"].bool()
        terminal = mask & features["terminal"].bool()
        reward = features["reward"].float()
        teacher_q = self.action_teacher(raw_public)
        # A common offset preserves the teacher's action gaps. The first legal
        # terminal anchors the menu; any other terminals also use known reward.
        anchor = terminal.long().argmax(dim=-1, keepdim=True)
        shift = (reward - teacher_q).gather(-1, anchor)
        teacher_q = teacher_q + torch.where(terminal.any(-1, keepdim=True), shift, 0.0)
        # The difference of continuation scores lets the gain learn even when
        # a fresh high predicts only immediate reward.
        q = teacher_q if high_q is None else teacher_q + self.action_teacher.high_gain * (high_q.float() - teacher_q)
        return torch.where(mask, torch.where(terminal, reward, q), 0.0)

    def forward_with_representations(
        self, features: Mapping[str, Tensor], roots: Mapping[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        if roots is None:
            roots = self.encode_roots(features)
        base = self.base.forward_with_representations(features, self._base_roots(roots))
        actions, wide_actions = self._action_representations(features, roots, base["action"])
        baseline = self.residual_baseline(roots["wide_global"], roots["global"])[:, None]
        raw_advantage = self.residual_advantage(wide_actions, actions)
        terminal = features["terminal"].bool()
        continuing = features["mask"].bool() & ~terminal
        count = continuing.sum(-1, keepdim=True).clamp_min(1)
        advantage = raw_advantage - (raw_advantage * continuing).sum(-1, keepdim=True) / count
        correction = torch.where(terminal, 0.0, baseline + advantage)
        q = torch.where(terminal, features["reward"].float(), base["q"] + correction)
        result = {**roots, "action": actions, "wide_action": wide_actions,
                "baseline": base["baseline"] + baseline,
                "advantage": base["advantage"] + advantage,
                "base_q": base["q"], "continuation_correction": correction, "q": q}
        if self.absolute_refit is not None:
            refit = self.absolute_refit.forward_with_corrections(features, q, roots)
            result.update(refit)
            result["pre_refit_q"] = q
            result["continuation_correction"] = correction + refit["refit_correction"]
        if self.action_teacher is not None:
            result["q"] = self.score_migrated_actions(features, result["q"])
        return result

    def forward(self, features: Mapping[str, Tensor]) -> Tensor:
        return self.forward_with_representations(features)["q"]


def make_high_model(
    example_features: Mapping[str, Tensor], *, width: int = 384, heads: int | None = None,
    local_layers: int = 2, global_layers: int = 2, action_layers: int = 2,
    ff_multiplier: int = 4, observation_global_width: int = 0, observation_role_width: int = 0,
    absolute_refit_width: int = 0, absolute_refit_max_coins: int = 280,
    absolute_refit_common: bool = False, action_teacher: bool = False,
) -> HighPotentialQ:
    config = HighPotentialConfig(width, width // 64 if heads is None else heads,
                                  local_layers, global_layers, action_layers, ff_multiplier,
                                  observation_global_width, observation_role_width,
                                  absolute_refit_width, absolute_refit_max_coins, absolute_refit_common,
                                  action_teacher)
    return HighPotentialQ(FeatureDimensions.from_example(example_features), config)
