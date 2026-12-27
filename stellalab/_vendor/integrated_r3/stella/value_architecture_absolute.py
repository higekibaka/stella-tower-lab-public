"""Optional absolute-point calibration for a frozen high-potential model.

The small tail head learns ``cached_high_q + residual`` against each action's
absolute point target. Its inputs are public features and cached Q, with no
high hidden representations, teacher scores, ranking or advantage centring.
The independent common linear map reads cached high root representations.
"""
from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .features import PHASES, RETURNS, _slices as S
from .value_architecture_models import WIDTH, FeatureDimensions
from .vendor import stella_sim as sim


# Coordinates in the existing prepare_features() public global packet. Keep
# this optional reader separate from the byte-hashed replay feature encoder.
_GLOBAL_FIELDS = ("event_posterior", "coin_posterior", "phase", "position", "return_phase",
    "wallet", "new_history", "seen_events", "event_id", "event_options",
    "event_history", "objective", "affordability")
GLOBAL_SLICES = {}
_global_offset = 0
for _name in _GLOBAL_FIELDS:
    _size = S[_name].stop - S[_name].start
    GLOBAL_SLICES[_name] = slice(_global_offset, _global_offset + _size)
    _global_offset += _size
GLOBAL_SLICES["source"] = slice(_global_offset, _global_offset + 12)


def public_tail_domain(global_, max_coins=280):
    """Exact public final-shop gate over ``prepare_features()['global']``.

    Includes PAGE/ENHANCE_PAGE returning to that shop. No teacher, solver or
    hidden state is read; numeric transport coordinates decode public integers.
    The global source block omits role pointers: its return phase starts at +8.
    """
    phase = global_[..., GLOBAL_SLICES["phase"]]
    position = global_[..., GLOBAL_SLICES["position"]].float()
    returns = global_[..., GLOBAL_SLICES["return_phase"]]
    source = global_[..., GLOBAL_SLICES["source"]]
    coins = (global_[..., GLOBAL_SLICES["wallet"].start].float() * 2000).round()
    shop = phase[..., PHASES.index("SHOP")] == 1
    page = ((phase[..., PHASES.index("PAGE")] == 1)
            | (phase[..., PHASES.index("ENHANCE_PAGE")] == 1))
    return ((position[..., 0] * 46).round() == len(sim.ROUTE) + 1) & (
        (position[..., 1] * 20).round() == 20) & (
        shop | (page & (source[..., 8 + RETURNS.index("SHOP")] == 1))) & (
        (returns[..., RETURNS.index("ADVANCE")] == 1)
        | (returns[..., RETURNS.index("END")] == 1)) & (coins <= max_coins)


class AbsoluteTailHead(nn.Module):
    def __init__(self, dimensions: FeatureDimensions, width: int):
        super().__init__()
        # Main role, symmetric support mean and the selected role. The role
        # pointer is used only to gather, never as a numerical identity.
        self.hidden = nn.Linear(dimensions.global_ + dimensions.action + 3 * dimensions.role + 2, width)
        self.out = nn.Linear(width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, features: Mapping[str, Tensor], base_q: Tensor) -> Tensor:
        with torch.autocast(device_type=base_q.device.type, enabled=False):
            roles, actions = features["role"].float(), features["action"].float()
            role_id = features["action_role"]
            binding = (role_id >= 0)[..., None]
            selected = roles.gather(1, role_id.clamp_min(0)[..., None].expand(-1, -1, roles.shape[-1]))
            count = actions.shape[1]
            root = torch.cat((features["global"].float(), roles[:, 0], roles[:, 1:].mean(1)), -1)
            packet = torch.cat((root[:, None].expand(-1, count, -1),
                selected * binding, actions, base_q.float()[..., None] / 20,
                binding.float()), -1)
            hidden = F.silu(F.linear(packet, self.hidden.weight.float(), self.hidden.bias.float()))
            return F.linear(hidden, self.out.weight.float(), self.out.bias.float()).squeeze(-1)


class AbsoluteQRefit(nn.Module):
    """Standalone cached-input fit API; all outputs/loss inputs are raw points.

    ``domain(features)`` is [B]. ``tail_values(features, base_q)`` is [B,A],
    unchanged outside the tail and exact reward on terminal actions. Fitting
    it needs only the ordinary prepared public features and cached high Q.
    ``common`` is an optional Linear(256 + high_width, 1), i.e. 640->1 for H8.
    Cache ``roots['global']``/``roots['wide_global']`` once to fit that map.
    """
    def __init__(self, dimensions: FeatureDimensions, *, high_width: int,
                 width: int = 128, max_coins: int = 280, common: bool = True):
        super().__init__()
        self.max_coins, self.width = max_coins, width
        self.tail = AbsoluteTailHead(dimensions, width) if width else None
        self.common = nn.Linear(WIDTH + high_width, 1) if common else None
        if self.common is not None:
            nn.init.zeros_(self.common.weight)
            nn.init.zeros_(self.common.bias)

    def domain(self, features: Mapping[str, Tensor]) -> Tensor:
        return public_tail_domain(features["global"], self.max_coins)

    def tail_correction(self, features: Mapping[str, Tensor], base_q: Tensor) -> Tensor:
        if self.tail is None:
            return torch.zeros_like(base_q, dtype=torch.float32)
        active = self.domain(features)[:, None] & features["mask"].bool() & ~features["terminal"].bool()
        return torch.where(active, self.tail(features, base_q), 0.)

    def tail_values(self, features: Mapping[str, Tensor], base_q: Tensor) -> Tensor:
        correction = self.tail_correction(features, base_q)
        active = self.domain(features)[:, None] & features["mask"].bool() & ~features["terminal"].bool()
        q = torch.where(active, base_q.float() + correction, base_q.float())
        return torch.where(features["terminal"].bool(), features["reward"].float(), q)

    def common_domain(self, features: Mapping[str, Tensor]) -> Tensor:
        terminal = features["terminal"].bool() & features["mask"].bool()
        return ~self.domain(features) & ~terminal.any(-1)

    def common_values(self, roots: Mapping[str, Tensor]) -> Tensor:
        with torch.autocast(device_type=roots["global"].device.type, enabled=False):
            packet = torch.cat((roots["global"].float(), roots["wide_global"].float()), -1)
            return F.linear(packet, self.common.weight.float(), self.common.bias.float()).squeeze(-1)

    def forward_with_corrections(self, features: Mapping[str, Tensor], base_q: Tensor,
                                 roots: Mapping[str, Tensor] | None = None) -> dict[str, Tensor]:
        tail = self.tail_correction(features, base_q)
        domain = self.domain(features)
        active = domain[:, None] & features["mask"].bool() & ~features["terminal"].bool()
        q = torch.where(active, base_q.float() + tail, base_q.float())
        common = torch.zeros_like(base_q, dtype=torch.float32)
        if self.common is not None:
            common_active = self.common_domain(features)[:, None] & features["mask"].bool()
            common = torch.where(common_active, self.common_values(roots)[:, None], 0.)
            q = torch.where(common_active, q + common, q)
        q = torch.where(features["terminal"].bool(), features["reward"].float(), q)
        return {"q": q, "tail_domain": domain, "tail_correction": tail,
                "common_correction": common, "refit_correction": tail + common}

    def forward(self, features: Mapping[str, Tensor], base_q: Tensor,
                roots: Mapping[str, Tensor] | None = None) -> Tensor:
        return self.forward_with_corrections(features, base_q, roots)["q"]
