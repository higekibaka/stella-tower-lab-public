"""Tensor inputs shared by pure R4 and current-rule joint value learning."""
from __future__ import annotations

from collections.abc import Mapping

import torch

from integrated_r3.stella.features import FEATURE_DIM
from integrated_r3.stella.value_architecture_features import prepare_features


def pure_inputs(features, mask=None, *, include_raw_public=False):
    """Keep each complete legal menu intact, including its pure centering set.

    Accept either prepare_features' dictionary or the existing [B,A,958]
    CUDA transport. A two-dimensional transport is one complete root menu.
    Optional raw rows and observation tensors already in a feature dictionary
    pass through unchanged.
    """
    if isinstance(features, Mapping):
        return features.get("pure_features", features)
    if features.ndim == 2:
        features = features.unsqueeze(0)
        if mask is not None and mask.ndim == 1:
            mask = mask.unsqueeze(0)
    if mask is None:
        mask = torch.ones(features.shape[:2], dtype=torch.bool, device=features.device)
    return prepare_features(features, mask, include_raw_public=include_raw_public)


def example_pure_features(*, include_raw_public=False):
    """A current-scope complete public menu used only to resolve tensor widths."""
    from integrated_r3.stella import features as encoder
    from integrated_r3.stella.preset_catalogue import catalogue_presets
    from integrated_r3.stella.vendor import stella_sim as sim

    state = sim.initial_from_pools(catalogue_presets()[0].pools)
    actions = sim.legal_actions(state)
    raw = torch.zeros((1, 5, FEATURE_DIM), dtype=torch.float32)
    mask = torch.zeros((1, 5), dtype=torch.bool)
    raw[0, :len(actions)] = torch.from_numpy(encoder.encode_actions(state, actions))
    mask[0, :len(actions)] = True
    return pure_inputs(raw, mask, include_raw_public=include_raw_public)


def prepare_inputs(sources, world, *, device="cpu", include_raw_public=None):
    """Current joint packet, including full correlated public posterior.

    The world supplies .config and may opt in to raw_public for the pure menu.
    Public sources follow joint_current's root contract. Device simulators may
    directly produce the same tensor packet:
    pure_features, joint_state, joint_actions, joint_to_pure,
    joint_immediate, joint_terminal, concerto_weight and mask.
    """
    from stella.joint_current.inputs import prepare_joint_inputs
    return prepare_joint_inputs(sources, world, device=device, include_raw_public=include_raw_public)
