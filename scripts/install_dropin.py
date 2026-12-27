#!/usr/bin/env python3
"""Safe MaaStellaSora v4.0.0 drop-in installer, pre-flight SHA256 verifier, and byte-exact rollback CLI.

Protects `<MaaStellaSora>/agent/custom/climb_tower_neural/` against:
1. Overwriting a modified/incompatible upstream `MaaStellaSora` host without a verified `e649527` stock backup;
2. Silently overwriting host files that were externally modified after drop-in installation (e.g. by Maa updater
   or user edits), tracked via `joint_engine/.installed_overlay.json`;
3. Polluting an existing `backup_stock_<timestamp>/` directory with already-overlaid files on repeated installs;
4. Leaving stale `stella_sim_native.dll` behind when switching from `win-x64` to `pure-py`.

Supports both LF (`git checkout` with `eol=lf` / Linux / macOS) and CRLF (Windows release archive) stock line endings.

Usage:
  python scripts/install_dropin.py check    --maa-root <MaaStellaSora>
  python scripts/install_dropin.py install  --maa-root <MaaStellaSora> --zip <stella-maa-dropin-v4.0.0-win-x64.zip>
  python scripts/install_dropin.py rollback --maa-root <MaaStellaSora> [--backup-dir <backup_stock_...>] [--force]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any
import zipfile

# Exact git commit SHA of the MaaStellaSora host baseline.
UPSTREAM_E649527_COMMIT = "e649527db59079ba7966c425bc27e7ea23a23cce"

# Exact git-blob (LF-normalized) SHA256 hashes of the 7 stock MaaStellaSora host files at e649527db590.
UPSTREAM_E649527_HOST_LF_SHA256: dict[str, str] = {
    "value_model.py": "f9bef356c81e7bbfeeef00b524e042fecf47c8de786ec8993f83f6a4dc60db92",
    "shop.py": "559bf8b94f1452371617f1df8dbb598c5407542b93e164109bdba97723e3f190",
    "maa_hook.py": "c0eb41b476221853b0c64f26fda8f0915d9602dd371def8d2a57d89fb46c8a51",
    "settlement_reader.py": "3f2f9cb2401fece295430d76ec440707c0bb9fa93e471efb6d1a76e69596c666",
    "potential_adapter.py": "f0726284d04246b7a477b4314bbd84fe64f2e647e5f5a47ae9670d447026f7ae",
    "observation.py": "2c345432c9c33d2469038605ee5c8a1b66542688a6a660f98b1fdae44d0b6ff5",
    "decision_log.py": "4d01915ec1c330935d0adfc2138d6041ae0c804b2dffba077ae009b35d711f8b",
}

# Exact Windows CRLF SHA256 hashes of the 7 stock MaaStellaSora host files at e649527db590.
UPSTREAM_E649527_HOST_CRLF_SHA256: dict[str, str] = {
    "value_model.py": "209342b1b1c17b6983cd39d1f0ad8d29c4b040d1515a2c0448705842224140b1",
    "shop.py": "ffea8550d2ebe7e77ef5d6ba6728e60b3f29c5c88af730d8784409f6a713e90b",
    "maa_hook.py": "039d92ae67d15cb5bd26444572b220da90e04163e9991247ad5a75ae5e2a25df",
    "settlement_reader.py": "39977152b0b15bfdeb478e88d48a759d50bc4c9447434dd0a3c6925653d41b0d",
    "potential_adapter.py": "d70a2542b5b8b317fca5da6438bec38fcd400ff03b190c09eec827894f5bce58",
    "observation.py": "eef59432b011978e6861a3af5e4ce114d0f0fb54bdc986983a85af23d6d10e2f",
    "decision_log.py": "a0012cfaa550af9c071b45ad863e697d4c8fe5e04c50defbe1a100f157d49652",
}

# Backward-compatible alias (Windows CRLF table).
UPSTREAM_E649527_HOST_SHA256: dict[str, str] = dict(UPSTREAM_E649527_HOST_CRLF_SHA256)

HOST_OVERLAY_FILES: tuple[str, ...] = tuple(UPSTREAM_E649527_HOST_LF_SHA256.keys())
DROPIN_ROOT_DOC_FILES: tuple[str, ...] = ("README_zh.md", "LICENSE", "THIRD_PARTY_NOTICES.md")
INSTALLED_OVERLAY_MANIFEST_NAME = ".installed_overlay.json"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_lf_bytes(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _sha256_lf_file(path: Path) -> str:
    return _sha256_lf_bytes(path.read_bytes())


def _allowed_stock_hashes_for(fname: str) -> set[str]:
    allowed: set[str] = set()
    for table in (
        UPSTREAM_E649527_HOST_LF_SHA256,
        UPSTREAM_E649527_HOST_CRLF_SHA256,
        UPSTREAM_E649527_HOST_SHA256,
    ):
        val = table.get(fname)
        if val:
            allowed.add(val.lower())
    return allowed


def is_matching_stock_file(path: Path, fname: str) -> bool:
    if not path.is_file():
        return False
    raw = path.read_bytes()
    allowed = _allowed_stock_hashes_for(fname)
    return (_sha256_bytes(raw).lower() in allowed) or (_sha256_lf_bytes(raw).lower() in allowed)


def resolve_neural_dir(maa_root: Path | None = None, target_dir: Path | None = None) -> Path:
    if target_dir is not None:
        resolved = target_dir.resolve()
    elif maa_root is not None:
        cand = maa_root / "agent" / "custom" / "climb_tower_neural"
        resolved = cand.resolve() if cand.is_dir() else maa_root.resolve()
    else:
        raise ValueError("Either --maa-root or --target-dir must be provided")
    if not resolved.is_dir():
        raise FileNotFoundError(f"Target climb_tower_neural directory not found: {resolved}")
    return resolved


def is_verified_stock_dir(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    for fname in HOST_OVERLAY_FILES:
        if not is_matching_stock_file(directory / fname, fname):
            return False
    return True


def find_verified_stock_backups(neural_dir: Path) -> list[Path]:
    out: list[Path] = []
    for child in sorted(neural_dir.glob("backup_stock_*")):
        if child.is_dir() and is_verified_stock_dir(child):
            out.append(child)
    return out


def read_installed_overlay_manifest(neural_dir: Path) -> dict[str, str] | None:
    mpath = neural_dir / "joint_engine" / INSTALLED_OVERLAY_MANIFEST_NAME
    if not mpath.is_file():
        return None
    try:
        raw = json.loads(mpath.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    hashes = raw.get("overlay_lf_sha256")
    if not isinstance(hashes, dict):
        return None
    out: dict[str, str] = {}
    for fname in HOST_OVERLAY_FILES:
        val = hashes.get(fname)
        if not isinstance(val, str) or len(val) != 64:
            return None
        out[fname] = val.lower()
    return out


def write_installed_overlay_manifest(
    neural_dir: Path,
    *,
    variant: str,
    overlay_lf_hashes: dict[str, str],
) -> Path:
    mpath = neural_dir / "joint_engine" / INSTALLED_OVERLAY_MANIFEST_NAME
    payload = {
        "schema_version": "stella_installed_overlay_v1",
        "baseline_commit": UPSTREAM_E649527_COMMIT,
        "variant": variant,
        "installed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "overlay_lf_sha256": {k: v.lower() for k, v in overlay_lf_hashes.items()},
    }
    mpath.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return mpath


def inspect_dropin_zip(zip_path: Path) -> dict[str, Any]:
    if not zip_path.is_file():
        raise FileNotFoundError(f"Drop-in zip archive not found: {zip_path}")
    overlay_hashes: dict[str, str] = {}
    overlay_lf_hashes: dict[str, str] = {}
    has_dll = False
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt member in {zip_path.name}: {bad}")
        names = set(zf.namelist())
        for req_doc in DROPIN_ROOT_DOC_FILES:
            if req_doc not in names or len(zf.read(req_doc)) == 0:
                raise RuntimeError(f"Drop-in archive {zip_path.name} missing or empty {req_doc}")
        if "joint_engine/__init__.py" not in names:
            raise RuntimeError(f"Drop-in archive {zip_path.name} missing joint_engine/__init__.py")
        for fname in HOST_OVERLAY_FILES:
            if fname not in names:
                raise RuntimeError(f"Drop-in archive {zip_path.name} missing host overlay file {fname}")
            raw = zf.read(fname)
            overlay_hashes[fname] = _sha256_bytes(raw)
            overlay_lf_hashes[fname] = _sha256_lf_bytes(raw)
        has_dll = "joint_engine/stella_sim_native.dll" in names
    return {
        "zip_path": str(zip_path.resolve()),
        "variant": "win-x64" if has_dll else "pure-py",
        "has_native_dll": has_dll,
        "overlay_hashes": overlay_hashes,
        "overlay_lf_hashes": overlay_lf_hashes,
    }


def check_target(
    neural_dir: Path,
    *,
    expected_overlay_hashes: dict[str, str] | None = None,
    expected_overlay_lf_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    eff_incoming_lf = expected_overlay_lf_hashes or expected_overlay_hashes
    manifest_lf = read_installed_overlay_manifest(neural_dir)

    file_reports: dict[str, dict[str, Any]] = {}
    all_stock = True
    all_incoming_overlay = eff_incoming_lf is not None
    all_manifest_overlay = manifest_lf is not None
    mismatched_stock: list[str] = []
    modified_vs_installed: list[str] = []

    for fname in HOST_OVERLAY_FILES:
        fpath = neural_dir / fname
        if not fpath.is_file():
            actual_sha = ""
            actual_lf_sha = ""
            is_stock = False
        else:
            raw = fpath.read_bytes()
            actual_sha = _sha256_bytes(raw)
            actual_lf_sha = _sha256_lf_bytes(raw)
            is_stock = is_matching_stock_file(fpath, fname)

        if not is_stock:
            all_stock = False
            mismatched_stock.append(fname)

        is_incoming = bool(
            eff_incoming_lf is not None
            and actual_lf_sha
            and actual_lf_sha.lower() == eff_incoming_lf.get(fname, "").lower()
        )
        if eff_incoming_lf is not None and not is_incoming:
            all_incoming_overlay = False

        is_manifest = bool(
            manifest_lf is not None
            and actual_lf_sha
            and actual_lf_sha.lower() == manifest_lf.get(fname, "").lower()
        )
        if manifest_lf is not None and not is_manifest:
            all_manifest_overlay = False

        if not is_incoming and not is_manifest:
            modified_vs_installed.append(fname)

        file_reports[fname] = {
            "present": fpath.is_file(),
            "sha256": actual_sha,
            "lf_sha256": actual_lf_sha,
            "matches_stock_e649527": is_stock,
            "matches_installed_manifest": is_manifest if manifest_lf is not None else None,
            "matches_dropin_overlay": is_incoming if eff_incoming_lf is not None else None,
        }

    verified_backups = find_verified_stock_backups(neural_dir)
    je_dir = neural_dir / "joint_engine"
    dll_present = (je_dir / "stella_sim_native.dll").is_file()

    if all_stock:
        status = "stock_e649527"
    elif eff_incoming_lf is not None and all_incoming_overlay:
        status = "dropin_installed_same"
    elif manifest_lf is not None and all_manifest_overlay:
        status = "dropin_installed_verified_overlay"
    elif je_dir.is_dir() or len(verified_backups) > 0:
        status = "modified_after_install"
    else:
        status = "unknown_or_modified"

    return {
        "target_dir": str(neural_dir),
        "baseline_commit": UPSTREAM_E649527_COMMIT,
        "status": status,
        "joint_engine_present": je_dir.is_dir(),
        "installed_manifest_present": manifest_lf is not None,
        "native_dll_present": dll_present,
        "verified_stock_backups": [str(p) for p in verified_backups],
        "mismatched_vs_stock": mismatched_stock,
        "modified_vs_installed": modified_vs_installed,
        "files": file_reports,
    }


def _create_unique_backup_dir(neural_dir: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cand = neural_dir / f"backup_stock_{stamp}"
    suffix = 1
    while cand.exists():
        cand = neural_dir / f"backup_stock_{stamp}_{suffix}"
        suffix += 1
    cand.mkdir(parents=False, exist_ok=False)
    return cand


def install_dropin(
    neural_dir: Path,
    zip_path: Path,
) -> dict[str, Any]:
    zip_info = inspect_dropin_zip(zip_path)
    overlay_lf_hashes = zip_info["overlay_lf_hashes"]
    pre = check_target(neural_dir, expected_overlay_lf_hashes=overlay_lf_hashes)
    status = pre["status"]

    created_backup: Path | None = None
    if status == "stock_e649527":
        if not pre["verified_stock_backups"]:
            created_backup = _create_unique_backup_dir(neural_dir)
            for fname in HOST_OVERLAY_FILES:
                shutil.copy2(neural_dir / fname, created_backup / fname)
            if not is_verified_stock_dir(created_backup):
                raise RuntimeError(f"Stock backup verification failed immediately after copy: {created_backup}")
    elif status in ("dropin_installed_same", "dropin_installed_verified_overlay"):
        if not pre["verified_stock_backups"]:
            raise RuntimeError(
                f"Target {neural_dir} already has overlay files installed, "
                "but no verified backup_stock_* directory matching e649527 was found. Aborting to prevent irreversible overwrite."
            )
    elif status == "modified_after_install":
        raise RuntimeError(
            f"Pre-flight check FAILED (modified_after_install): one or more host files in {neural_dir} were modified "
            f"after drop-in installation (e.g. upstream MaaStellaSora update or user edit): {pre['modified_vs_installed']}. "
            "Refusing to overwrite modified host files."
        )
    else:
        raise RuntimeError(
            f"Pre-flight check FAILED: target host files in {neural_dir} do not match upstream MaaStellaSora "
            f"commit {UPSTREAM_E649527_COMMIT[:7]} (mismatched: {pre['mismatched_vs_stock']}) and no verified stock backup exists."
        )

    # Always remove existing joint_engine/ before extraction so win-x64 -> pure-py leaves zero stale DLLs.
    je_dir = neural_dir / "joint_engine"
    if je_dir.exists():
        shutil.rmtree(je_dir)

    with zipfile.ZipFile(zip_path, mode="r") as zf:
        zf.extractall(neural_dir)

    manifest_path = write_installed_overlay_manifest(
        neural_dir,
        variant=zip_info["variant"],
        overlay_lf_hashes=overlay_lf_hashes,
    )

    post = check_target(neural_dir, expected_overlay_lf_hashes=overlay_lf_hashes)
    if post["status"] != "dropin_installed_same" or not post["installed_manifest_present"]:
        raise RuntimeError(f"Post-install overlay hash verification failed: {post}")
    if post["native_dll_present"] != bool(zip_info["has_native_dll"]):
        raise RuntimeError(
            f"Post-install DLL state mismatch: expected {zip_info['has_native_dll']}, got {post['native_dll_present']}"
        )

    return {
        "ok": True,
        "action": "install",
        "variant": zip_info["variant"],
        "pre_status": status,
        "backup_created": str(created_backup) if created_backup is not None else None,
        "installed_manifest": str(manifest_path),
        "verified_stock_backups": post["verified_stock_backups"],
        "native_dll_present": post["native_dll_present"],
        "target_dir": str(neural_dir),
    }


def rollback_dropin(
    neural_dir: Path,
    *,
    backup_dir: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    if backup_dir is not None:
        chosen_backup = backup_dir if backup_dir.is_absolute() else (neural_dir / backup_dir)
    else:
        backups = find_verified_stock_backups(neural_dir)
        if not backups:
            raise FileNotFoundError(
                f"No verified backup_stock_* directory matching upstream {UPSTREAM_E649527_COMMIT[:7]} found in {neural_dir}"
            )
        chosen_backup = backups[0]

    if not is_verified_stock_dir(chosen_backup):
        raise RuntimeError(
            f"Backup directory {chosen_backup} failed upstream {UPSTREAM_E649527_COMMIT[:7]} 7-file SHA256 verification; refusing to restore."
        )

    pre = check_target(neural_dir)
    if not force and pre["status"] not in ("dropin_installed_verified_overlay", "dropin_installed_same", "stock_e649527"):
        raise RuntimeError(
            f"Rollback blocked ({pre['status']}): current host files in {neural_dir} do not match the installed drop-in "
            f"overlay manifest (modified: {pre['modified_vs_installed']}). Restoring e649527 backup over an updated host "
            "could cause a version mix; pass --force only if you explicitly intend to overwrite."
        )

    je_dir = neural_dir / "joint_engine"
    if je_dir.exists():
        shutil.rmtree(je_dir)
    for doc_name in DROPIN_ROOT_DOC_FILES:
        doc_p = neural_dir / doc_name
        if doc_p.is_file():
            doc_p.unlink()

    for fname in HOST_OVERLAY_FILES:
        shutil.copy2(chosen_backup / fname, neural_dir / fname)

    post = check_target(neural_dir)
    if post["status"] != "stock_e649527" or post["joint_engine_present"]:
        raise RuntimeError(f"Post-rollback verification failed: {post}")
    for fname in HOST_OVERLAY_FILES:
        if _sha256_file(neural_dir / fname) != _sha256_file(chosen_backup / fname):
            raise RuntimeError(f"Byte-exact rollback mismatch on {fname}")

    return {
        "ok": True,
        "action": "rollback",
        "restored_from": str(chosen_backup.resolve()),
        "post_status": post["status"],
        "joint_engine_present": post["joint_engine_present"],
        "target_dir": str(neural_dir),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Verify, install, or roll back the Stella Tower Lab MaaStellaSora drop-in package."
    )
    sub = p.add_subparsers(dest="command", required=True)

    for cmd_name, help_txt in (
        ("check", "Verify 7 host file SHA256 hashes (LF & CRLF) against MaaStellaSora e649527db590."),
        ("install", "Safely back up stock e649527 files, clean old joint_engine/, and extract drop-in zip."),
        ("rollback", "Remove joint_engine/ and restore byte-verified e649527 stock host files."),
    ):
        sp = sub.add_parser(cmd_name, help=help_txt)
        sp.add_argument("--maa-root", type=Path, default=None, help="Path to MaaStellaSora root directory.")
        sp.add_argument(
            "--target-dir",
            type=Path,
            default=None,
            help="Direct path to agent/custom/climb_tower_neural directory (alternative to --maa-root).",
        )
        if cmd_name == "install":
            sp.add_argument("--zip", dest="zip_path", type=Path, required=True, help="Path to stella-maa-dropin-*.zip.")
        if cmd_name == "rollback":
            sp.add_argument("--backup-dir", type=Path, default=None, help="Optional specific backup_stock_* directory.")
            sp.add_argument(
                "--force",
                action="store_true",
                help="Force rollback even if host files were modified after drop-in installation.",
            )
    return p


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    neural_dir = resolve_neural_dir(maa_root=args.maa_root, target_dir=args.target_dir)
    if args.command == "check":
        res = check_target(neural_dir)
    elif args.command == "install":
        res = install_dropin(neural_dir, args.zip_path)
    elif args.command == "rollback":
        res = rollback_dropin(neural_dir, backup_dir=args.backup_dir, force=bool(args.force))
    else:
        raise ValueError(f"Unknown command: {args.command}")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return res


if __name__ == "__main__":
    main()
