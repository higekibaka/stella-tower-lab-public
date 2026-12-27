"""Versioned, opt-in public observations beside the stable potential inputs.

``pure_parts()`` returns global(1024) and role(3,1024) float32 arrays.
``observation_vector('pure')`` packs those to 4096 coordinates; ``'joint'``
appends 8192 note coordinates.  Every scalar owns [value, available, missing,
unknown].  Disabled fields are zero in all four channels.

Evidence is an explicit public envelope, never an episode/latent state::

    {"enabled_fields": ["event.repeat_121_context"], "fields": {
        "event.repeat_121_context": {"value": [2, None, 0],
            "status": ["known", "missing", "known"],
            "source": "public_history"}}}

None without a status means unknown.  An unread expected reading is missing;
an actual zero is known with value zero.  The JSON registry fixes field IDs,
axes, scales, evidence sources and reserved capacity.  Public posterior modes
share one mode axis across roles and coordinates: they are joint hypotheses,
not independently chosen marginal values or simulator truth.
"""
from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


OBSERVATION_SCHEMA = "joint_current_public_observation_v1"
CHANNELS = ("value", "available", "missing", "unknown")
PURE_GLOBAL_DIM = 1024
PURE_ROLE_DIM = 1024
PURE_OBSERVATION_DIM = PURE_GLOBAL_DIM + 3 * PURE_ROLE_DIM
NOTE_OBSERVATION_DIM = 8192
JOINT_OBSERVATION_DIM = PURE_OBSERVATION_DIM + NOTE_OBSERVATION_DIM
OBSERVATION_DIMS = {"pure": PURE_OBSERVATION_DIM, "joint": JOINT_OBSERVATION_DIM}


@lru_cache(maxsize=1)
def observation_registry() -> dict:
    return json.loads(Path(__file__).with_name("observation_fields.json").read_text(encoding="utf-8"))


def observation_shape(scope: str = "pure") -> tuple[int]:
    return (OBSERVATION_DIMS[scope],)


def _field_shape(field):
    shape = tuple(field["shape"])
    return (3, *shape) if field["storage"] == "pure_roles" else shape


def field_indices(stable_id: str, scope: str = "joint") -> np.ndarray:
    """Packed coordinate indices with the field's semantic axes then channels."""
    registry = observation_registry()
    field = next(item for item in registry["fields"] if item["id"] == stable_id)
    storage = field["storage"]
    width = int(np.prod(field["shape"]))
    if storage == "pure_roles":
        rows = [np.arange(PURE_GLOBAL_DIM + role * PURE_ROLE_DIM + 4 * field["offset"],
                          PURE_GLOBAL_DIM + role * PURE_ROLE_DIM + 4 * (field["offset"] + width))
                for role in range(3)]
        return np.stack(rows).reshape((*_field_shape(field), 4))
    base = 0 if storage == "pure_global" else PURE_OBSERVATION_DIM
    if storage == "joint_notes" and scope == "pure":
        raise ValueError(f"{stable_id} belongs to joint observations")
    return np.arange(base + 4 * field["offset"], base + 4 * (field["offset"] + width)).reshape(
        (*_field_shape(field), 4))


def _encode_record(field, record):
    shape = _field_shape(field)
    out = np.zeros((*shape, 4), dtype=np.float32)
    if record is None:
        out[..., 3] = 1
        return out
    if not isinstance(record, Mapping):
        raise TypeError(f"{field['id']} requires a public evidence record")
    source = record.get("source")
    if source not in field["sources"]:
        raise ValueError(f"{field['id']} does not accept evidence source {source!r}")
    values = np.asarray(record.get("value", None), dtype=object)
    values = np.broadcast_to(values, shape)
    raw_status = record.get("status")
    if raw_status is None:
        status = np.where(np.equal(values, None), "unknown", "known")
    else:
        status = np.broadcast_to(np.asarray(raw_status, dtype=object), shape)
    known = status == "known"
    missing = status == "missing"
    unknown = status == "unknown"
    if not np.all(known | missing | unknown):
        raise ValueError(f"{field['id']} status must be known, missing or unknown")
    if np.any(known & np.equal(values, None)):
        raise ValueError(f"{field['id']} cannot mark an absent value known")
    scale = np.broadcast_to(np.asarray(field.get("scale", 1), dtype=np.float32), shape)
    if np.any(known):
        out[..., 0][known] = np.asarray(values[known], dtype=np.float32) / scale[known]
    out[..., 1], out[..., 2], out[..., 3] = known, missing, unknown
    return out


def _parts(public_evidence=None, *, joint=False):
    blocks = {
        "pure_global": np.zeros((PURE_GLOBAL_DIM // 4, 4), dtype=np.float32),
        "pure_roles": np.zeros((3, PURE_ROLE_DIM // 4, 4), dtype=np.float32),
        "joint_notes": np.zeros((NOTE_OBSERVATION_DIM // 4, 4), dtype=np.float32),
    }
    if public_evidence is None:
        return blocks
    if not isinstance(public_evidence, Mapping):
        raise TypeError("Observation evidence must be an explicit public mapping")
    enabled = set(public_evidence.get("enabled_fields", ()))
    records = public_evidence.get("fields", {})
    registry = observation_registry()
    known_ids = {field["id"] for field in registry["fields"]}
    if enabled - known_ids:
        raise ValueError(f"Unregistered observation fields: {sorted(enabled - known_ids)}")
    for field in registry["fields"]:
        storage = field["storage"]
        if field["id"] not in enabled or storage == "joint_notes" and not joint:
            continue
        encoded = _encode_record(field, records.get(field["id"]))
        start = field["offset"]
        width = int(np.prod(field["shape"]))
        if storage == "pure_roles":
            blocks[storage][:, start:start + width] = encoded.reshape(3, width, 4)
        else:
            blocks[storage][start:start + width] = encoded.reshape(width, 4)
    return blocks


def pure_parts(public_evidence=None) -> tuple[np.ndarray, np.ndarray]:
    """Shared pure path: global[1024], roles[3,1024]; no base input changes."""
    blocks = _parts(public_evidence)
    return blocks["pure_global"].reshape(-1), blocks["pure_roles"].reshape(3, -1)


def joint_parts(public_evidence=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    blocks = _parts(public_evidence, joint=True)
    return (blocks["pure_global"].reshape(-1), blocks["pure_roles"].reshape(3, -1),
            blocks["joint_notes"].reshape(-1))


def observation_vector(scope: str, public_evidence=None) -> np.ndarray:
    """Return a fixed-width packed vector; omitted/disabled fields have no effect."""
    if scope == "pure":
        global_values, role_values = pure_parts(public_evidence)
        return np.concatenate((global_values, role_values.reshape(-1)))
    if scope == "joint":
        global_values, role_values, notes = joint_parts(public_evidence)
        return np.concatenate((global_values, role_values.reshape(-1), notes))
    raise ValueError("Observation scope must be pure or joint")


@lru_cache(maxsize=8)
def observation_role_permutation(scope: str = "pure", order=(0, 2, 1)) -> np.ndarray:
    """Indices for output-role -> input-role; a whole joint mode stays aligned."""
    if tuple(sorted(order)) != (0, 1, 2):
        raise ValueError("Role order must permute 0,1,2")
    result = np.arange(OBSERVATION_DIMS[scope], dtype=np.int64)
    roles = np.arange(PURE_GLOBAL_DIM, PURE_OBSERVATION_DIM).reshape(3, PURE_ROLE_DIM)
    result[PURE_GLOBAL_DIM:PURE_OBSERVATION_DIM] = roles[list(order)].reshape(-1)
    return result


def permute_observation_roles(values, scope: str = "pure", order=(0, 2, 1)) -> np.ndarray:
    return np.asarray(values)[..., observation_role_permutation(scope, tuple(order))]


def prepare_observation_inputs(state=None, observation=None, *, device="cpu") -> dict:
    """Torch bridge for current root adapters; state contributes no hidden values.

    The caller passes this envelope explicitly.  The returned note-only block
    belongs to the joint residual path; the shared global/role blocks belong
    to the pure module, including when it is used inside a joint model.
    """
    import torch

    global_values, role_values, notes = joint_parts(observation)
    return {
        "observation_global": torch.as_tensor(global_values[None], device=device),
        "observation_role": torch.as_tensor(role_values[None], device=device),
        "observation_joint": torch.as_tensor(notes[None], device=device),
    }
