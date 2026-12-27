#!/usr/bin/env python3
"""Package Stella Tower Lab release archives, verify official v4 weights, and emit SHA256SUMS.

CLI contract:
  python scripts/package_release.py --version <ver> [--exports-dir <dir>]
         [--dll-path <path>] [--out-dir dist/release] [--dry-run] [--skip-weights]

Produces:
  - stella-maa-dropin-<ver>-pure-py.zip  (7 host overlay files + self-contained joint_engine, no DLL)
  - stella-maa-dropin-<ver>-win-x64.zip  (when --dll-path is provided)
  - SHA256SUMS.txt
  - release_manifest.json
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from typing import Any
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import MAA_NEURAL_ROOT, maa_data_file
from stellalab.stage_maa_dropin import (
    make_synthetic_tiny_npz,
    make_synthetic_v4_dual_stage_npz,
    stage_joint_engine,
)

HOST_OVERLAY_DIR = PROJECT_ROOT / "maa_dropin" / "host_overlay"
HOST_OVERLAY_FILES: tuple[str, ...] = (
    "value_model.py",
    "shop.py",
    "maa_hook.py",
    "settlement_reader.py",
    "potential_adapter.py",
    "observation.py",
    "decision_log.py",
)
_REQUIRED_JOINT_ENGINE_IMPORTS = frozenset(
    (
        "MaaNativeSearcher",
        "NumpyConditionedJointPolicy",
        "load_joint_config",
        "resolve_checkpoint_path",
        "resolve_online_search_config",
    )
)
_FORBIDDEN_LOCAL_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[/\\](?:AI|Users|MaaStellaSora))",
    re.IGNORECASE,
)

# Official v4.0.0 released model weights (exact byte sizes & SHA256 hashes)
OFFICIAL_V4_WEIGHTS: tuple[dict[str, Any], ...] = (
    {
        "filename": "stella_universal_joint_v4.npz",
        "bytes": 36445706,
        "sha256": "016c68f863ed65245a6833917d7d259c4f298363bc5ef6a36d139583888eec48",
        "role": "universal_main",
    },
    {
        "filename": "stella_light_dust_rsi_v4.npz",
        "bytes": 36427222,
        "sha256": "7743a133cee9b95a34beb722a29a0315a49c167f64ea862355e2b7272b4ec28f",
        "role": "light_dust_main",
    },
    {
        "filename": "stella_rollout_tiny_univ_v4.npz",
        "bytes": 2246194,
        "sha256": "8c1071637890c19c3d1bc8bd6699b0cb1ccbfe6f7cc35c9b673a68af01868d7a",
        "role": "universal_tiny_rollout",
    },
    {
        "filename": "stella_rollout_tiny_ld_v4.npz",
        "bytes": 2246182,
        "sha256": "d8c06e9ba9ac06bdac09315de33b876cc714fafba2c75726365d75c38bb449fc",
        "role": "light_dust_tiny_rollout",
    },
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _required_extra_docs(docs_root: Path | None = None) -> list[tuple[Path, str]]:
    root = docs_root if docs_root is not None else PROJECT_ROOT
    docs = [
        (PROJECT_ROOT / "maa_dropin" / "README_zh.md", "README_zh.md"),
        (root / "LICENSE", "LICENSE"),
        (root / "THIRD_PARTY_NOTICES.md", "THIRD_PARTY_NOTICES.md"),
    ]
    missing: list[str] = []
    for src, arcname in docs:
        if not src.is_file() or src.stat().st_size <= 0:
            missing.append(f"{arcname} ({src})")
    if missing:
        raise FileNotFoundError("Missing required release notice/doc files: " + ", ".join(missing))
    for fname in HOST_OVERLAY_FILES:
        hf = HOST_OVERLAY_DIR / fname
        if not hf.is_file() or hf.stat().st_size <= 0:
            raise FileNotFoundError(f"Missing required host_overlay file: {hf}")
    return docs


def _audit_and_smoke_host_overlay(
    staged_engine_dir: Path | None = None,
    *,
    extracted_from_zip: Path | None = None,
) -> dict[str, Any]:
    """Verify all 7 host overlay files are hygienic and genuinely activate `joint_engine` in ValueModel.

    When `extracted_from_zip` is provided, extracts the actual built drop-in `.zip` archive into an isolated
    temp directory and runs the smoke test directly on the extracted archive contents.
    """
    if staged_engine_dir is None and extracted_from_zip is None:
        raise ValueError("Either staged_engine_dir or extracted_from_zip must be provided")
    if not HOST_OVERLAY_DIR.is_dir():
        raise FileNotFoundError(f"Missing host overlay directory: {HOST_OVERLAY_DIR}")

    overlay_hashes: dict[str, dict[str, Any]] = {}
    imported_joint_symbols: set[str] = set()

    for fname in HOST_OVERLAY_FILES:
        fpath = HOST_OVERLAY_DIR / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing required host overlay file: {fpath}")
        text = fpath.read_text(encoding="utf-8")
        if _FORBIDDEN_LOCAL_PATH_RE.search(text):
            raise RuntimeError(f"Forbidden local absolute path found in host overlay: {fname}")
        tree = ast.parse(text, filename=str(fpath))
        compile(tree, str(fpath), "exec")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".", 1)[0] in ("torch", "stellalab", "integrated_r3"):
                        raise RuntimeError(f"Forbidden import {alias.name!r} in host overlay {fname}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    if node.module.split(".", 1)[0] in ("torch", "stellalab", "integrated_r3"):
                        raise RuntimeError(f"Forbidden import {node.module!r} in host overlay {fname}")
                if fname == "value_model.py" and node.module == "joint_engine":
                    for alias in node.names:
                        imported_joint_symbols.add(alias.name)
        overlay_hashes[fname] = {
            "bytes": int(fpath.stat().st_size),
            "sha256": _sha256_file(fpath),
        }

    missing_syms = sorted(_REQUIRED_JOINT_ENGINE_IMPORTS - imported_joint_symbols)
    if missing_syms:
        raise RuntimeError(
            f"host_overlay/value_model.py does not import required joint_engine symbols: {missing_syms}"
        )

    # End-to-end isolated zero-torch ValueModel activation smoke check
    with tempfile.TemporaryDirectory(prefix="stella_overlay_smoke_") as tmp_str:
        tmp_dir = Path(tmp_str)
        pkg_root = tmp_dir / "climb_tower_neural"
        pkg_root.mkdir(parents=True, exist_ok=True)
        (pkg_root / "__init__.py").write_text("", encoding="utf-8", newline="\n")
        shutil.copytree(MAA_NEURAL_ROOT / "critic", pkg_root / "critic")
        shutil.copy2(MAA_NEURAL_ROOT / "deployment_preset.py", pkg_root / "deployment_preset.py")
        (pkg_root / "data").mkdir(parents=True, exist_ok=True)
        shutil.copy2(maa_data_file("note_rules.json"), pkg_root / "data" / "note_rules.json")
        (pkg_root / "event_policy.py").write_text(
            'EVENT_POLICY_ID = "stub_smoke"\n'
            "EVENT_VALUE_SAMPLES = 1\n"
            "def select_last_best(*args, **kwargs):\n"
            "    return None\n",
            encoding="utf-8",
            newline="\n",
        )
        if extracted_from_zip is not None:
            with zipfile.ZipFile(extracted_from_zip, mode="r") as zf:
                zf.extractall(pkg_root)
            for req_doc in ("README_zh.md", "LICENSE", "THIRD_PARTY_NOTICES.md"):
                doc_p = pkg_root / req_doc
                if not doc_p.is_file() or doc_p.stat().st_size <= 0:
                    raise RuntimeError(f"Extracted archive {extracted_from_zip.name} missing/empty {req_doc}")
            for fname in HOST_OVERLAY_FILES:
                hf_p = pkg_root / fname
                if not hf_p.is_file() or hf_p.stat().st_size <= 0:
                    raise RuntimeError(f"Extracted archive {extracted_from_zip.name} missing/empty {fname}")
            if not (pkg_root / "joint_engine" / "__init__.py").is_file():
                raise RuntimeError(f"Extracted archive {extracted_from_zip.name} missing joint_engine/__init__.py")
            expect_native = (pkg_root / "joint_engine" / "stella_sim_native.dll").is_file()
        else:
            assert staged_engine_dir is not None
            for fname in HOST_OVERLAY_FILES:
                shutil.copy2(HOST_OVERLAY_DIR / fname, pkg_root / fname)
            shutil.copytree(staged_engine_dir, pkg_root / "joint_engine")
            expect_native = (staged_engine_dir / "stella_sim_native.dll").is_file()

        models_dir = pkg_root / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        synth_main = models_dir / "stella_universal_joint_v4.npz"
        synth_tiny = models_dir / "stella_rollout_tiny_univ_v4.npz"
        make_synthetic_v4_dual_stage_npz(synth_main, seed=9101)
        make_synthetic_tiny_npz(synth_tiny, seed=9102)

        # Derive a valid checksum-verified synthetic stock v2.npz from the pure_core keys
        smoke_script = tmp_dir / "_verify_host_activation.py"
        smoke_code = textwrap.dedent(
            f"""\
            import hashlib
            import json
            import sys
            from dataclasses import replace
            from pathlib import Path
            import numpy as np

            sys.path.insert(0, {str(tmp_dir)!r})
            pkg_root = Path({str(pkg_root)!r})
            models_dir = pkg_root / "models"

            from climb_tower_neural.critic.features import FEATURE_VERSION, TARGET_SCALE
            from climb_tower_neural.critic.network import (
                ARCHITECTURE,
                CORE_PREFIX,
                MODEL_VERSION,
                QNetwork,
                TAIL_VERSION,
            )
            from climb_tower_neural.critic.vendor import stella_sim as sim

            with np.load(models_dir / "stella_universal_joint_v4.npz", allow_pickle=False) as src:
                v2_params = {{}}
                for k in src.files:
                    if k.startswith("pure_core.structured_core.weights."):
                        suffix = k[len("pure_core.structured_core.weights."):]
                        v2_params[CORE_PREFIX + suffix] = np.array(src[k], copy=True)
                    elif k.startswith("pure_core.tail_action."):
                        suffix = k[len("pure_core.tail_action."):]
                        v2_params["tail_action." + suffix] = np.array(src[k], copy=True)
                if "tail_action.max_coins_value" not in v2_params:
                    v2_params["tail_action.max_coins_value"] = np.asarray(1800, dtype=np.int32)

            digest = hashlib.sha256()
            for key in sorted(v2_params):
                value = v2_params[key]
                digest.update(key.encode("ascii"))
                digest.update(str(value.shape).encode("ascii"))
                digest.update(value.astype("<f4", copy=False).tobytes(order="C"))
            meta = {{
                "model_version": MODEL_VERSION,
                "feature_version": FEATURE_VERSION,
                "architecture": ARCHITECTURE,
                "tail_version": TAIL_VERSION,
                "target_scale": TARGET_SCALE,
                "rules_version": sim.MODEL_VERSION,
                "value_semantics": "expected_terminal_ordinary_levels",
                "parameter_sha256": digest.hexdigest(),
            }}
            v2_params["__metadata__"] = np.asarray(json.dumps(meta))
            np.savez(models_dir / "v2.npz", **v2_params)
            (pkg_root / "model.json").write_text(
                json.dumps({{"checkpoint": "models/v2.npz", "model_id": "v2"}}),
                encoding="utf-8",
            )

            from random import Random
            from climb_tower_neural.deployment_preset import DeploymentPreset
            from climb_tower_neural.joint_engine import is_native_sim_available
            from climb_tower_neural.value_model import Action, ValueModel

            expect_native = {expect_native!r}
            vm = ValueModel(pkg_root)
            assert vm.joint_active is True, "ValueModel failed to activate joint_engine (fell back to stock v2.npz)!"
            assert vm.versions.get("policy_mode") == "joint_conditioned", vm.versions
            assert vm.versions.get("dual_stage_head") is True
            assert vm.versions.get("policy_dims") == [172, 88]
            assert vm.note_buying_enabled is True
            assert vm.search_configured is True
            assert bool(is_native_sim_available()) is expect_native
            assert vm.search_ready is expect_native

            pools = (
                (6, 6, 0),
                (6, 6, 6, 6, 6, 2, 0, 0, 0),
                (6, 4, 0),
                (6, 0, 0, 0, 0, 0, 0, 0, 0),
                (6, 0, 0),
                (1, 2, 0, 0, 0, 0, 0, 0, 0),
            )
            preset = DeploymentPreset("overlay_smoke", pools)
            base = sim.initial_from_pools(pools)
            f20_shop = replace(
                base,
                phase="SHOP",
                floor=20,
                node=46,
                shopOrdinal=4,
                shopReturnPhase="ADVANCE",
                coins=120,
                restocks=0,
                freeEnhance=True,
                paidIndex=0,
                source=None,
                offer=(),
                H=((1, 1, 6, 5, 2), (1, 2, 6, 5, 4), (2, 1, 6, 5, 1), (3, 1, 6, 6, 1), (2, 2, 0, 4, 1)),
                pools=((0,), (6, 2, 0, 0, 0), (4, 0), (6, 0, 0, 0, 0, 0, 0, 0), (0, 0), (1, 2, 0, 0, 0, 0, 0, 0, 0)),
            )
            visible_items = [
                {{"slot": 1, "internal_name": "melody_of_lux", "quantity": 5, "price": 72, "bought": False, "trekker_specified": False}},
                {{"slot": 2, "internal_name": "melody_of_skill", "quantity": 5, "price": 90, "bought": False, "trekker_specified": False}},
            ]
            acts = (
                Action("ENHANCE", 0, 0, 0, ""),
                Action("BUY_NOTE", 1, 72, 90022, "shop_note_slot_1"),
                Action("BUY_NOTE", 2, 90, 90016, "shop_note_slot_2"),
                Action("LEAVE", 0, 0, 0, ""),
            )
            note_ctx = {{
                "counts": {{"melody_of_pummel": 12, "melody_of_luck": 15, "melody_of_stamina": 15, "melody_of_skill": 12, "melody_of_lux": 10}},
                "main_discs": [214066, 214067, 214038],
                "tower": "光土",
                "lead_element": 5,
            }}
            decision = vm.decide(
                f20_shop,
                acts,
                preset=preset,
                decision_context={{
                    "kind": "shop",
                    "note_context": note_ctx,
                    "visible_items": visible_items,
                }},
            )
            assert isinstance(decision["action"], str) and decision["action"]
            assert decision["action_record"]["kind"] in ("ENHANCE", "BUY_NOTE", "LEAVE")
            assert decision["model_profile"] == vm.model_profile
            assert "p_grad" in decision and "budget" in decision
            assert str(decision.get("evaluation_method", "")).startswith("joint_conditioned_")
            if expect_native:
                assert decision["actual_backend"] == "f20_exact", decision
                assert decision["online_search"]["exact_solver"] is True
                assert decision["dll_loaded"] is True and decision["tiny_loaded"] is True
            else:
                assert decision["dll_loaded"] is False
                assert decision["search_configured"] is True and decision["search_ready"] is False
                assert decision["actual_backend"] == "direct_joint_fallback", decision
                assert decision["fallback_reason"] == "native_dll_unavailable", decision

            # F19 PAGE + F20 可重抽饮品 SHOP 实机路径冒烟：win-x64 必须真正走 native_tiny (particles>0, steps>0)；pure-py 必须确认 dll_loaded==False
            rng_p = Random(202697001)
            tr_p = sim.advance_to_decision(sim.initial_from_pools(pools), rng_p)
            cur_p, lat_p = tr_p.state, tr_p.latent
            f19_page = None
            f19_acts = ()
            from climb_tower_neural.critic.environment import legal_actions as pure_legal_actions
            while cur_p.phase != "END":
                la = pure_legal_actions(cur_p)
                if cur_p.floor >= 19 and cur_p.phase == "PAGE" and len(la) >= 2:
                    f19_page = cur_p
                    f19_acts = la
                    break
                tr_p = sim.step(cur_p, la[0], rng_p, lat_p)
                cur_p, lat_p = tr_p.state, tr_p.latent
            assert f19_page is not None and len(f19_acts) >= 2

            f20_shop_mc = replace(
                f20_shop,
                coins=260,
                stock=((1, 0, 0), (0, 0, 0)),
            )
            f20_mc_items = [
                {{"slot": 1, "internal_name": "potential_drink", "quantity": 1, "price": 100, "bought": False, "trekker_specified": False}},
                {{"slot": 2, "internal_name": "melody_of_lux", "quantity": 5, "price": 72, "bought": False, "trekker_specified": False}},
            ]
            f20_mc_acts = (
                Action("BUY", 1, 100, 1, "shop_slot_1"),
                Action("ENHANCE", 0, 0, 0, ""),
                Action("BUY_NOTE", 2, 72, 90022, "shop_note_slot_2"),
                Action("LEAVE", 0, 0, 0, ""),
            )

            orig_scfg = vm._active_searcher.config if vm._active_searcher is not None else None
            if vm._active_searcher is not None:
                vm._active_searcher.config = replace(
                    vm._active_searcher.config,
                    budget_ms=1500.0,
                    trigger=replace(vm._active_searcher.config.trigger, max_q_gap=None, max_q_gap_by_phase=None),
                )
            try:
                dec_f19 = vm.decide(
                    f19_page,
                    f19_acts,
                    preset=preset,
                    decision_context={{"kind": "potential", "note_context": note_ctx}},
                )
                dec_f20_mc = vm.decide(
                    f20_shop_mc,
                    f20_mc_acts,
                    preset=preset,
                    decision_context={{"kind": "shop", "note_context": note_ctx, "visible_items": f20_mc_items}},
                )
            finally:
                if vm._active_searcher is not None and orig_scfg is not None:
                    vm._active_searcher.config = orig_scfg

            if expect_native:
                assert dec_f19["evaluation_method"] == "joint_conditioned_online_search_v4", dec_f19
                assert dec_f19["actual_backend"] == "native_tiny", dec_f19
                assert dec_f19["online_search"]["triggered"] is True
                assert dec_f19["online_search"]["tiny_rollout"] is True
                assert dec_f19["online_search"]["exact_solver"] is False
                assert dec_f19["online_search"]["stage1_particles"] > 0
                assert dec_f19["online_search"]["rollout_steps"] > 0
                assert dec_f19["dll_loaded"] is True and dec_f19["tiny_loaded"] is True

                assert dec_f20_mc["actual_backend"] == "native_tiny", dec_f20_mc
                assert dec_f20_mc["fallback_reason"] == "f20_exact:drink_allows_reroll", dec_f20_mc
                assert dec_f20_mc["online_search"]["stage1_particles"] > 0
                assert dec_f20_mc["online_search"]["rollout_steps"] > 0
                assert dec_f20_mc["dll_loaded"] is True and dec_f20_mc["tiny_loaded"] is True
            else:
                assert dec_f19["dll_loaded"] is False
                assert dec_f19["search_ready"] is False and dec_f19["search_configured"] is True
                assert dec_f19["actual_backend"] == "direct_joint_fallback", dec_f19
                assert dec_f19["fallback_reason"] == "native_dll_unavailable", dec_f19
                assert dec_f20_mc["dll_loaded"] is False

            # 主秘纹缺失 (<3) 时标 unknown，禁用联合毕业推断并安全退回纯潜能
            dec_unk = vm.decide(
                f19_page,
                f19_acts,
                preset=preset,
                decision_context={{"kind": "potential", "note_context": dict(note_ctx, main_discs=[214066, 214067])}},
            )
            assert dec_unk["concerto_status"] == "unknown"
            assert dec_unk["p_grad"] is None
            assert dec_unk["actual_backend"] == "pure_potential_fallback"
            assert dec_unk["fallback_reason"] == "incomplete_main_discs"

            # enable_shop_note_buying=False (joint_buy_notes=False) 全链路门控
            vm.apply_runtime_options({{"joint_buy_notes": False}})
            assert vm.note_buying_enabled is False
            dec_no_note = vm.decide(
                f20_shop,
                (Action("ENHANCE", 0, 0, 0, ""), Action("LEAVE", 0, 0, 0, "")),
                preset=preset,
                decision_context={{"kind": "shop", "note_context": note_ctx, "visible_items": visible_items}},
            )
            assert dec_no_note["action_record"]["kind"] in ("ENHANCE", "LEAVE")
            vm.apply_runtime_options({{}})

            assert "torch" not in sys.modules
            assert "stellalab" not in sys.modules
            print(json.dumps({{
                "activation_ok": True,
                "extracted_from_zip": {bool(extracted_from_zip is not None)!r},
                "expect_native": expect_native,
                "policy_mode": vm.versions["policy_mode"],
                "model_profile": vm.model_profile,
                "policy_dims": vm.versions["policy_dims"],
                "dual_stage_head": vm.versions["dual_stage_head"],
                "online_search_enabled": vm.versions["online_search_enabled"],
                "evaluation_method": decision["evaluation_method"],
                "f20_exact_backend": decision["actual_backend"],
                "chosen_kind": decision["action_record"]["kind"],
                "f19_backend": dec_f19["actual_backend"],
                "f19_particles": int((dec_f19.get("online_search") or {{}}).get("stage1_particles", 0)),
                "f19_rollout_steps": int((dec_f19.get("online_search") or {{}}).get("rollout_steps", 0)),
                "f20_mc_backend": dec_f20_mc["actual_backend"],
                "f20_mc_rollout_steps": int((dec_f20_mc.get("online_search") or {{}}).get("rollout_steps", 0)),
            }}))
            """
        )
        smoke_script.write_text(smoke_code, encoding="utf-8", newline="\n")

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.pop("PYTHONPATH", None)

        proc = subprocess.run(
            [sys.executable, str(smoke_script)],
            cwd=str(tmp_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Host overlay ValueModel activation smoke check FAILED (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
        smoke_res = json.loads(last_line)

    return {
        "ok": bool(smoke_res.get("activation_ok")),
        "overlay_file_count": len(HOST_OVERLAY_FILES),
        "overlay_files": list(HOST_OVERLAY_FILES),
        "overlay_hashes": overlay_hashes,
        "smoke": smoke_res,
    }


def _verify_official_weights(exports_dir: Path, *, strict: bool) -> list[dict[str, Any]]:
    verified: list[dict[str, Any]] = []
    errors: list[str] = []
    for spec in OFFICIAL_V4_WEIGHTS:
        fname = spec["filename"]
        fpath = exports_dir / fname
        if not fpath.is_file():
            errors.append(f"Missing official weight: {fpath}")
            verified.append({
                **spec,
                "present": False,
                "verified": False,
            })
            continue
        actual_bytes = int(fpath.stat().st_size)
        actual_sha = _sha256_file(fpath)
        size_ok = actual_bytes == int(spec["bytes"])
        sha_ok = actual_sha.lower() == str(spec["sha256"]).lower()
        if not (size_ok and sha_ok):
            errors.append(
                f"Weight mismatch for {fname}: bytes={actual_bytes} (expected {spec['bytes']}), "
                f"sha256={actual_sha} (expected {spec['sha256']})"
            )
        verified.append({
            **spec,
            "actual_bytes": actual_bytes,
            "actual_sha256": actual_sha,
            "present": True,
            "verified": bool(size_ok and sha_ok),
        })
    if strict and errors:
        raise RuntimeError("Official v4 weight verification FAILED:\n  - " + "\n  - ".join(errors))
    return verified


def _create_dropin_zip(
    staged_engine_dir: Path,
    zip_path: Path,
    *,
    docs_root: Path | None = None,
) -> dict[str, Any]:
    """Create a deterministic self-contained MaaStellaSora drop-in zip (7 host overlay files + joint_engine/)."""
    extra_docs = _required_extra_docs(docs_root=docs_root)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    entries: list[str] = []
    fixed_dt = (2026, 1, 1, 0, 0, 0)

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        def _add_file(src: Path, arcname: str) -> None:
            info = zipfile.ZipInfo(filename=arcname, date_time=fixed_dt)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, src.read_bytes())
            entries.append(arcname)

        # 1. 7 MIT-adapted MaaStellaSora host overlay files at zip root
        for fname in sorted(HOST_OVERLAY_FILES):
            _add_file(HOST_OVERLAY_DIR / fname, fname)

        # 2. Self-contained joint_engine/ package
        for f in sorted(staged_engine_dir.iterdir()):
            if f.is_file():
                _add_file(f, f"joint_engine/{f.name}")

        # 3. Drop-in docs & legal notices (mandatory)
        for src, arcname in extra_docs:
            _add_file(src, arcname)

    with zipfile.ZipFile(zip_path, mode="r") as zf_check:
        bad_member = zf_check.testzip()
        if bad_member is not None:
            raise RuntimeError(f"Zip integrity check failed on member: {bad_member}")
        actual_names = set(zf_check.namelist())
        for _, arcname in extra_docs:
            if arcname not in actual_names:
                raise RuntimeError(f"Missing required doc inside archive: {arcname}")

    return {
        "filename": zip_path.name,
        "bytes": int(zip_path.stat().st_size),
        "sha256": _sha256_file(zip_path),
        "entries": entries,
    }


def package_release(
    *,
    version: str,
    exports_dir: Path | None = None,
    dll_path: Path | None = None,
    fast_dll_path: Path | None = None,
    out_dir: Path = Path("dist/release"),
    dry_run: bool = False,
    skip_weights: bool = False,
    docs_root: Path | None = None,
) -> dict[str, Any]:
    if not version or not version.strip():
        raise ValueError("--version must be non-empty (e.g. v4.0.0)")
    ver = version.strip()
    _required_extra_docs(docs_root=docs_root)
    resolved_out = out_dir if out_dir.is_absolute() else (PROJECT_ROOT / out_dir)

    resolved_dll: Path | None = None
    if dll_path is not None:
        cand = dll_path if dll_path.is_absolute() else (PROJECT_ROOT / dll_path)
        if not cand.is_file():
            if not dry_run:
                raise FileNotFoundError(f"Native DLL not found at --dll-path: {cand}")
        else:
            resolved_dll = cand.resolve()

    resolved_fast_dll: Path | None = None
    if fast_dll_path is not None:
        fcand = fast_dll_path if fast_dll_path.is_absolute() else (PROJECT_ROOT / fast_dll_path)
        if not fcand.is_file():
            if not dry_run:
                raise FileNotFoundError(f"Fast DLL not found at --fast-dll-path: {fcand}")
        else:
            resolved_fast_dll = fcand.resolve()
    elif resolved_dll is not None:
        sibling_fast = resolved_dll.with_name("stella_fast.dll")
        if sibling_fast.is_file():
            resolved_fast_dll = sibling_fast.resolve()

    weight_results: list[dict[str, Any]] = []
    if exports_dir is not None and not skip_weights:
        exp_dir = exports_dir if exports_dir.is_absolute() else (PROJECT_ROOT / exports_dir)
        weight_results = _verify_official_weights(exp_dir, strict=not dry_run)
    else:
        weight_results = [
            {**spec, "present": False, "verified": False, "skipped": True}
            for spec in OFFICIAL_V4_WEIGHTS
        ]

    pure_zip_name = f"stella-maa-dropin-{ver}-pure-py.zip"
    win_zip_name = f"stella-maa-dropin-{ver}-win-x64.zip"

    packaged_archives: list[dict[str, Any]] = []
    audits: dict[str, Any] = {}
    overlay_check: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="stella_pkg_release_") as tmp_str:
        tmp_root = Path(tmp_str)

        # 1. Pure-Python self-contained drop-in (7 host overlay files + joint_engine, no DLL)
        pure_stage_dir = tmp_root / "pure_py" / "joint_engine"
        pure_manifest = stage_joint_engine(
            pure_stage_dir,
            include_dll=False,
            run_smoke=True,
        )
        if dry_run:
            overlay_check = _audit_and_smoke_host_overlay(pure_stage_dir)
            packaged_archives.append({
                "variant": "pure-py",
                "filename": pure_zip_name,
                "planned_only": True,
                "entries": sorted(HOST_OVERLAY_FILES)
                + [f"joint_engine/{fn}" for fn in sorted(pure_manifest["audit"]["file_hashes"])]
                + ["README_zh.md", "LICENSE", "THIRD_PARTY_NOTICES.md"],
            })
        else:
            resolved_out.mkdir(parents=True, exist_ok=True)
            pure_zip_path = resolved_out / pure_zip_name
            zinfo = _create_dropin_zip(pure_stage_dir, pure_zip_path, docs_root=docs_root)
            overlay_check = _audit_and_smoke_host_overlay(extracted_from_zip=pure_zip_path)
            zinfo["variant"] = "pure-py"
            packaged_archives.append(zinfo)
        audits["pure_py"] = {
            "audit_ok": bool(pure_manifest["audit"]["ok"]),
            "smoke_ok": bool((pure_manifest.get("smoke") or {}).get("smoke_ok", False)),
            "host_overlay_activation_ok": bool(overlay_check["ok"]),
            "file_count": len(pure_manifest["audit"]["file_hashes"]),
            "host_overlay_smoke": overlay_check.get("smoke"),
        }

        # 2. Windows x64 drop-in (7 host overlay files + joint_engine WITH native C++17 DLL)
        if resolved_dll is not None:
            win_stage_dir = tmp_root / "win_x64" / "joint_engine"
            win_manifest = stage_joint_engine(
                win_stage_dir,
                include_dll=True,
                dll_path=resolved_dll,
                run_smoke=True,
            )
            if dry_run:
                win_overlay_check = _audit_and_smoke_host_overlay(win_stage_dir)
                packaged_archives.append({
                    "variant": "win-x64",
                    "filename": win_zip_name,
                    "planned_only": True,
                    "entries": sorted(HOST_OVERLAY_FILES)
                    + [f"joint_engine/{fn}" for fn in sorted(win_manifest["audit"]["file_hashes"])]
                    + ["README_zh.md", "LICENSE", "THIRD_PARTY_NOTICES.md"],
                })
            else:
                win_zip_path = resolved_out / win_zip_name
                zinfo = _create_dropin_zip(win_stage_dir, win_zip_path, docs_root=docs_root)
                win_overlay_check = _audit_and_smoke_host_overlay(extracted_from_zip=win_zip_path)
                zinfo["variant"] = "win-x64"
                packaged_archives.append(zinfo)
            audits["win_x64"] = {
                "audit_ok": bool(win_manifest["audit"]["ok"]),
                "smoke_ok": bool((win_manifest.get("smoke") or {}).get("smoke_ok", False)),
                "host_overlay_activation_ok": bool(win_overlay_check["ok"]),
                "dll_name": resolved_dll.name,
                "dll_sha256": _sha256_file(resolved_dll),
                "file_count": len(win_manifest["audit"]["file_hashes"]),
                "host_overlay_smoke": win_overlay_check.get("smoke"),
            }
        elif dll_path is not None and dry_run:
            packaged_archives.append({
                "variant": "win-x64",
                "filename": win_zip_name,
                "planned_only": True,
                "note": f"DLL not present during dry-run: {dll_path}",
            })

    sha256_lines: list[str] = []
    standalone_dlls: list[dict[str, Any]] = []
    if not dry_run:
        for arc in packaged_archives:
            sha256_lines.append(f"{arc['sha256']}  {arc['filename']}")
        for dll_src in (resolved_dll, resolved_fast_dll):
            if dll_src is None:
                continue
            dst_dll = resolved_out / dll_src.name
            if not dst_dll.exists() or dst_dll.resolve() != dll_src:
                shutil.copy2(dll_src, dst_dll)
            digest = _sha256_file(dst_dll)
            sha256_lines.append(f"{digest}  {dst_dll.name}")
            standalone_dlls.append({
                "filename": dst_dll.name,
                "bytes": int(dst_dll.stat().st_size),
                "sha256": digest,
            })
        for w in weight_results:
            if w.get("verified"):
                sha256_lines.append(f"{w['actual_sha256']}  {w['filename']}")

    manifest: dict[str, Any] = {
        "schema_version": "stella_release_manifest_v1",
        "version": ver,
        "dry_run": bool(dry_run),
        "skip_weights": bool(skip_weights),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "archives": packaged_archives,
        "dlls": standalone_dlls,
        "staging_audits": audits,
        "host_overlay_activation": overlay_check,
        "weights": weight_results,
        "sha256sums_entries": len(sha256_lines),
    }

    if not dry_run:
        resolved_out.mkdir(parents=True, exist_ok=True)
        (resolved_out / "SHA256SUMS.txt").write_text(
            "\n".join(sha256_lines) + ("\n" if sha256_lines else ""),
            encoding="utf-8",
            newline="\n",
        )
        (resolved_out / "release_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    return manifest


def finalize_release_dir(
    release_dir: Path,
    *,
    version: str,
    exports_dir: Path | None = None,
) -> dict[str, Any]:
    """Seal a CI draft release directory (2 ZIP + 2 DLL) with the 4 verified official v4 .npz weights.

    Produces a finalized 8-entry `SHA256SUMS.txt` and `release_manifest.json` (`sha256sums_entries == 8`,
    `skip_weights == False`) so maintainers never have to hand-edit checksums or leave manifest counts stale.
    """
    ver = version.strip()
    if not ver:
        raise ValueError("--version must be non-empty")
    rel_dir = release_dir if release_dir.is_absolute() else (PROJECT_ROOT / release_dir)
    if not rel_dir.is_dir():
        raise FileNotFoundError(f"Release directory not found: {rel_dir}")

    weight_src_dir = (
        (exports_dir if exports_dir.is_absolute() else (PROJECT_ROOT / exports_dir))
        if exports_dir is not None
        else rel_dir
    )
    weight_results = _verify_official_weights(weight_src_dir, strict=True)

    manifest_path = rel_dir / "release_manifest.json"
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {
            "schema_version": "stella_release_manifest_v1",
            "version": ver,
            "dry_run": False,
        }
    )

    pure_zip_name = f"stella-maa-dropin-{ver}-pure-py.zip"
    win_zip_name = f"stella-maa-dropin-{ver}-win-x64.zip"
    required_binaries = [
        (pure_zip_name, "archive"),
        (win_zip_name, "archive"),
        ("stella_sim_native.dll", "dll"),
        ("stella_fast.dll", "dll"),
    ]
    sha256_lines: list[str] = []
    dll_entries: list[dict[str, Any]] = []
    for fname, kind in required_binaries:
        fpath = rel_dir / fname
        if not fpath.is_file() or fpath.stat().st_size <= 0:
            raise FileNotFoundError(f"Cannot finalize release: missing or empty {fname} in {rel_dir}")
        digest = _sha256_file(fpath)
        sha256_lines.append(f"{digest}  {fname}")
        if kind == "dll":
            dll_entries.append({
                "filename": fname,
                "bytes": int(fpath.stat().st_size),
                "sha256": digest,
            })

    for w in weight_results:
        sha256_lines.append(f"{w['actual_sha256']}  {w['filename']}")

    manifest["version"] = ver
    manifest["skip_weights"] = False
    manifest["finalized"] = True
    manifest["finalized_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest["dlls"] = dll_entries
    manifest["weights"] = weight_results
    manifest["sha256sums_entries"] = len(sha256_lines)

    (rel_dir / "SHA256SUMS.txt").write_text(
        "\n".join(sha256_lines) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Package Stella Tower Lab MaaStellaSora drop-in archives and verify official v4 weights."
    )
    p.add_argument("--version", required=True, help="Release version tag (e.g. v4.0.0).")
    p.add_argument(
        "--exports-dir",
        type=Path,
        default=None,
        help="Optional directory containing the 4 official v4 .npz weights to verify.",
    )
    p.add_argument(
        "--dll-path",
        type=Path,
        default=None,
        help="Optional compiled stella_sim_native.dll path to include in the win-x64 drop-in archive.",
    )
    p.add_argument(
        "--fast-dll-path",
        type=Path,
        default=None,
        help="Optional compiled stella_fast.dll path to stage alongside release artifacts and SHA256SUMS.txt.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("dist/release"),
        help="Output directory for release artifacts (default: dist/release).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate staging/AST hygiene and print planned release manifest without writing archives.",
    )
    p.add_argument(
        "--skip-weights",
        action="store_true",
        help="Skip verifying/recording the 4 large .npz weights (used in CI builds).",
    )
    p.add_argument(
        "--finalize-dir",
        type=Path,
        default=None,
        help="Seal an existing draft release directory with the 4 verified official .npz weights (emits 8-entry SHA256SUMS.txt and updated release_manifest.json).",
    )
    return p


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    if args.finalize_dir is not None:
        manifest = finalize_release_dir(
            args.finalize_dir,
            version=args.version,
            exports_dir=args.exports_dir,
        )
    else:
        manifest = package_release(
            version=args.version,
            exports_dir=args.exports_dir,
            dll_path=args.dll_path,
            fast_dll_path=args.fast_dll_path,
            out_dir=args.out_dir,
            dry_run=bool(args.dry_run),
            skip_weights=bool(args.skip_weights),
        )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


if __name__ == "__main__":
    main()
