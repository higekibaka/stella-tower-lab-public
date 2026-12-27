"""Native R4 structured scorer and the joint readout of its representations."""
from __future__ import annotations

import torch
from torch import nn

from integrated_r3.stella.features import FEATURE_DIM, FEATURE_VERSION, TARGET_SCALE
from integrated_r3.stella.fit_torch import TorchQ
from integrated_r3.stella.network import QNetwork
from integrated_r3.stella.structured_network import (
    ARCHITECTURE, LINEAR_SPECS, MODEL_VERSION as STRUCTURED_VERSION,
    encode_root_features, score_action_features,
)
from integrated_r3.stella.value_architecture_features import prepare_features
from integrated_r3.stella.value_architecture_models import WIDTH, FeatureDimensions
from integrated_r3.stella.value_architecture_transfer import JointPotentialReadout


ACTION_HIDDEN_WIDTH = LINEAR_SPECS["action_2"][0]


def native_medium_metadata(metadata):
    return (metadata.get("architecture") == ARCHITECTURE
            and metadata.get("model_version") == STRUCTURED_VERSION
            and metadata.get("feature_version") == FEATURE_VERSION
            and metadata.get("input_dim") == FEATURE_DIM
            and metadata.get("target_scale") == TARGET_SCALE)


class MediumPure(nn.Module):
    """The original trainable TorchQ and its unmodified parameter layout."""

    architecture = ARCHITECTURE
    requires_raw_public = True
    action_teacher = None

    def __init__(self, features, source=None):
        super().__init__()
        self.feature_dimensions = FeatureDimensions.from_example(features)
        if source is None:
            seed = int(torch.randint(2**32, ()).item())
            source = QNetwork.structured(seed=seed)
        self.structured_core = TorchQ(source)

    @property
    def model_config(self):
        return {}

    def _score_menu(self, features, *, state_only_calibration=False, return_action_hidden=False):
        raw, mask = features["raw_public"], features["mask"].bool()
        roots, actions = mask.shape
        row = torch.arange(roots, device=raw.device)
        groups = row.repeat_interleave(actions)
        # Joint menus without a pure action still carry the root in column zero.
        first = mask.long().argmax(-1)
        core = self.structured_core
        offset = None
        with torch.autocast(raw.device.type, enabled=False):
            root_rows = raw[row, first]
            if state_only_calibration:
                encoded, offset = encode_root_features(core, *core.projector.roots(root_rows),
                                                      return_calibration_offset=True)
            else:
                encoded = core.encode_roots(root_rows)
            projected = core.projector.actions(raw.flatten(0, 1), encoded[0], encoded[1], groups)
            scores = score_action_features(core, encoded, groups, *projected,
                                           return_action_hidden=return_action_hidden)
        values, hidden = scores if return_action_hidden else (scores, None)
        q = (values.reshape_as(mask) * TARGET_SCALE).masked_fill(~mask, 0.)
        if offset is not None:
            continuing = mask & ~projected[-1].reshape_as(mask)
            offset = offset * TARGET_SCALE * (continuing.sum(-1) / mask.sum(-1).clamp_min(1))
        return q, encoded, groups, projected, offset, hidden

    def forward(self, features):
        return self._score_menu(features)[0]

    def score_menu_with_reward(self, features, *, prepare_tail=False):
        q, encoded, _, projected, _, _ = self._score_menu(features)
        reward = projected[-2].reshape_as(q) * features["mask"]
        tail = self.tail_features(features, encoded, projected) if prepare_tail else None
        return q, reward, tail

    def tail_features(self, features, encoded, projected):
        raw = features["raw_public"]
        with torch.autocast(raw.device.type, enabled=False):
            return prepare_features(raw, features["mask"], tail_only=True,
                                    projection=(encoded[0], encoded[1], projected))

    def calibrated_forward(self, features):
        q, _, _, _, offset, _ = self._score_menu(features, state_only_calibration=True)
        return q, offset


class MediumJointReadout(JointPotentialReadout):
    """Read native root context and the configured medium action representation."""

    def __init__(self, pure, joint_state_width, note_action_width, *, use_action_hidden=False):
        super().__init__(pure, joint_state_width, note_action_width)
        self.use_action_hidden = use_action_hidden
        self.medium_global = nn.Linear(LINEAR_SPECS["root_projection"][1], WIDTH)
        if use_action_hidden:
            self.joint_input = nn.Linear(self.joint_input.in_features - WIDTH + ACTION_HIDDEN_WIDTH, WIDTH)
        else:
            self.medium_action = nn.Linear(LINEAR_SPECS["action_projection"][0], WIDTH)

    def encode_pure_menu(self, pure_features, *, prepare_tail=False):
        q, encoded, groups, projected, _, hidden = self.pure._score_menu(
            pure_features, return_action_hidden=self.use_action_hidden)
        roles, _, tokens, projection, _ = encoded
        if self.use_action_hidden:
            actions = hidden.reshape(*q.shape, ACTION_HIDDEN_WIDTH)
        else:
            semantic, after, derived, selected, select, _, _ = projected
            own = tokens[groups, selected] * select[:, None]
            packet = torch.cat((semantic, own, after, derived), -1)
            actions = self.medium_action(packet).reshape(*q.shape, WIDTH)
        role = tokens[..., roles.shape[-1]:]
        reward = (pure_features["reward"].float() if "reward" in pure_features
                  else projected[-2].reshape_as(q) * pure_features["mask"])
        menu = {
            "q": q, "reward": reward, "role": role,
            "global": self.medium_global(projection),
            "action": actions,
            # The structured trunk represents each ordered potential pool inside its role token.
            "entity": role[:, :, None][:, :, :0],
        }
        if prepare_tail:
            menu["tail_features"] = self.pure.tail_features(pure_features, encoded, projected)
        return menu
