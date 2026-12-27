"""Small action-only tail policy residual, separate from Q^H regression."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from integrated_r3.stella.value_architecture_absolute import public_tail_domain


TAIL_VERSION = "pure_final_shop_action_residual_v1"
TAIL_DEFAULTS = {"width": 64, "max_coins": 280}


class TailActionResidual(nn.Module):
    """One public-feature MLP; only the final affine map starts at zero.

    Domain: node=len(ROUTE)+1, floor=20, SHOP or PAGE/ENHANCE_PAGE whose
    source returns to SHOP; shopReturnPhase=ADVANCE/END; coins<=max_coins.
    Terminal actions keep their known immediate values. The domain reader is
    shared with the existing strict final-shop public feature implementation.
    """

    def __init__(self, dimensions, *, width=64, max_coins=280):
        super().__init__()
        self.width, self.max_coins = int(width), int(max_coins)
        self.hidden = nn.Linear(dimensions.global_ + dimensions.action + 1, self.width)
        self.out = nn.Linear(self.width, 1)
        self.register_buffer("max_coins_value", torch.tensor(self.max_coins, dtype=torch.int64))
        self.zero_output()

    @property
    def model_config(self):
        return {"width": self.width, "max_coins": self.max_coins}

    @torch.no_grad()
    def zero_output(self):
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def is_zero(self):
        """Identity/hash check outside the captured actor, never in forward."""
        return bool((self.out.weight.detach() == 0).all() & (self.out.bias.detach() == 0).all())

    def domain(self, features):
        return public_tail_domain(features["global"], self.max_coins_value)

    def active_actions(self, features):
        return self.domain(features)[:, None] & features["mask"].bool() & ~features["terminal"].bool()

    def forward(self, features, base_q):
        base_q = base_q.detach().float()
        with torch.autocast(base_q.device.type, enabled=False):
            actions = features["action"].detach().float()
            global_ = features["global"].detach().float()
            packet = torch.cat((global_[:, None].expand(-1, actions.shape[1], -1),
                                actions, base_q[..., None] / 20), -1)
            hidden = F.silu(F.linear(packet, self.hidden.weight.float(), self.hidden.bias.float()))
            residual = F.linear(hidden, self.out.weight.float(), self.out.bias.float()).squeeze(-1)
        return torch.where(self.active_actions(features), residual, 0.)

    def preferences(self, features, base_q):
        base_q = base_q.detach().float()
        residual = self(features, base_q)
        actor_q = torch.where(self.active_actions(features), base_q + residual, base_q)
        return {"q": actor_q, "actor_q": actor_q, "base_q": base_q,
                "tail_residual": residual, "tail_domain": self.domain(features),
                "mask": features["mask"], "legal_mask": features["mask"]}


class PureTailActor(nn.Module):
    """The native pure scorer with its small tail head."""

    architecture = "high"

    def __init__(self, pure, tail_action):
        super().__init__()
        self.pure, self.tail_action = pure, tail_action
        self.architecture = pure.architecture
        self._skip_high = self._skip_tail = False

    def specialize_frozen_policy(self):
        """Choose a fixed forward path once for this immutable rollout snapshot."""
        migrated = self.pure.action_teacher
        self._skip_high = migrated is not None and migrated.high_gain.item() == 0.
        self._skip_tail = self.tail_action.is_zero()

    @property
    def config(self):
        return getattr(self.pure, "config", None)

    @property
    def structured_core(self):
        return getattr(self.pure, "structured_core", None)

    @property
    def requires_raw_public(self):
        return self.pure.requires_raw_public

    @property
    def feature_dimensions(self):
        return self.pure.feature_dimensions

    @property
    def model_config(self):
        return self.pure.model_config

    @property
    def parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, features):
        base_q = self.pure.score_migrated_actions(features) if self._skip_high else self.pure(features)
        if self._skip_tail:
            return base_q
        return self.tail_action.preferences(features, base_q)["actor_q"]


def preference_loss(prediction, target_q, *, root_weights=None):
    """Squared strict action-gap error, with no absolute-Q supervision.

    Centering (prediction-Q*) over the complete legal menu is the all-pairs
    squared action-difference objective up to a constant scale. Targets never
    enter the ordinary Q^H path, and only the tail parameters have a gradient.
    """
    valid = prediction["mask"].bool() & prediction["tail_domain"][:, None]
    count = valid.sum(-1)
    error = (prediction["actor_q"] - target_q.detach().float()).masked_fill(~valid, 0.)
    centered = error - error.sum(-1, keepdim=True) / count.clamp_min(1)[:, None]
    roots = centered.square().masked_fill(~valid, 0.).sum(-1) / count.clamp_min(1)
    weights = (count > 1).float()
    if root_weights is not None:
        weights = weights * root_weights.detach().float()
    return (roots * weights).sum() / weights.sum().clamp_min(1)
