"""Version binding for new joint roots, continuations and checkpoints."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
TRAINER = PACKAGE.parents[1]
PROJECT = TRAINER.parents[1]
POTENTIAL_RULES = "state_space_v6_20261115_r4"
NOTE_RULES = "note_state_v5_20261115_r3"
OBJECTIVE = "effective_potential_plus_lambda_times_concerto_levels_v1"

# The shared rules hash predates the separation of game sampling from rules.
# The two world.py revisions differ only in automatic loadout selection and
# its description. Keep the shared model and potential run identity for this
# specific revision; any other world.py revision uses its actual digest.
_WORLD_LOADOUT_REVISION = "3f3920be7765a8b7f26dfece23e2b0f5684ed185749d61911203f03ce495e35a"
_WORLD_SHARED_RULES_REVISION = "f19f60057bc6a8b86ba5409a7a1699eed515a78370f1e006628bfc3a6bea0961"


def _digest(files):
    digest = hashlib.sha256()
    for path in files:
        source = hashlib.sha256(path.read_bytes()).digest()
        if path == PACKAGE / "world.py" and source.hex() == _WORLD_LOADOUT_REVISION:
            source = bytes.fromhex(_WORLD_SHARED_RULES_REVISION)
        digest.update(path.name.encode("utf-8")+b"\0")
        digest.update(source)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def rule_binding():
    docs = (PROJECT / "Background/StateSpace.md", PROJECT / "Background/NoteStateSpace.md")
    present_docs = tuple(p for p in docs if p.is_file())
    if len(present_docs) == len(docs):
        for path, version in zip(docs, (POTENTIAL_RULES, NOTE_RULES)):
            if version not in path.read_text(encoding="utf-8").split("## 1.")[0]:
                raise ValueError(f"Current training rules and authoritative {path.name} version differ.")
    physics = sorted(p for p in PACKAGE.glob("*.py")
                     if p.stem in ("note_kernel", "note_belief") or p.stem.startswith("world"))
    note_rules_path = PROJECT / "ReverseEngineering/data/NoteRules.json"
    if not note_rules_path.is_file():
        note_rules_path = TRAINER.parents[1] / "data" / "NoteRules.json"
    kernel_files = (TRAINER / "integrated_r3/stella/vendor/stella_sim.py", *physics, note_rules_path)
    return {"potential_rules": POTENTIAL_RULES, "note_rules": NOTE_RULES,
            "rules_sha256": _digest((*present_docs, *kernel_files)), "objective": OBJECTIVE}


def require_current(binding):
    expected = rule_binding()
    if any(binding.get(k) != v for k,v in expected.items()):
        raise ValueError("Stale or missing joint-state rules; regenerate roots and action labels in joint_current.")


@lru_cache(maxsize=1)
def _observation_digest():
    return hashlib.sha256((PACKAGE/"observation_fields.json").read_bytes()).hexdigest()


def input_binding():
    return {**rule_binding(), "observation_schema_sha256":_observation_digest()}


@lru_cache(maxsize=1)
def pure_input_binding():
    """Public meaning of a reusable potential weight tensor, independent of note physics."""
    from integrated_r3.stella.features import schema
    reg = json.loads((PACKAGE/"observation_fields.json").read_text(encoding="utf-8"))
    keys = ("id", "storage", "offset", "shape", "axes", "scale", "association")
    fields = [{k:f[k] for k in keys if k in f} for f in reg["fields"] if f["storage"].startswith("pure_")]
    payload = [schema(), reg["channels"], reg["role_order"],
               [reg["scope_dimensions"][k] for k in ("pure_global","pure_role")], fields]
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",",":")).encode()).hexdigest()
    return {"potential_rules":POTENTIAL_RULES, "pure_semantics":"ordered_potential_root_action_v1",
            "pure_layout_sha256":fingerprint}


def require_pure_binding(binding):
    if binding != pure_input_binding():
        raise ValueError("Potential checkpoint uses a different public potential layout or potential rule version")
