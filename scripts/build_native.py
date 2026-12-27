#!/usr/bin/env python3
"""Build C++17 native shared libraries (`stella_sim_native` and `stella_fast`).

Critical portability guarantee:
- NEVER passes global `/arch:AVX2` (MSVC) or `-mavx2`/`-march=native` (GCC/MinGW).
- AVX2+FMA+F16C kernels in `stella_nn_native.hpp` are isolated behind function-level
  annotations and runtime CPUID + OS XSAVE checks, leaving scalar fallback and the
  simulator with 0 VEX/EVEX instructions for older CPUs.
- `--verify-no-vex` disassembles compiled code via `dumpbin` (MSVC) or `objdump` (GCC)
  and verifies `gemm_scalar_fp32`, `run_linear`, `layernorm_film`, and
  `stella_sim_batch_step` (plus all other non-AVX2/F16C scalar symbols) emit 0 VEX/EVEX
  instructions.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSRC_DIR = PROJECT_ROOT / "stellalab" / "csrc"

TARGET_SCALAR_SYMBOLS: tuple[str, ...] = (
    "gemm_scalar_fp32",
    "run_linear",
    "layernorm_film",
    "stella_sim_batch_step",
    "stella_abi_version",
)
REQUIRED_PRESENT_SYMBOLS: tuple[str, ...] = ("stella_sim_batch_step",)

# Matches AVX/AVX2/FMA/F16C/AVX-512 mnemonics starting with 'v', excluding legacy x86 'verr'/'verw'.
_VEX_MNEMONIC_RE = re.compile(r"^(?!ver[rw]\b)v[a-z0-9_]+$", re.IGNORECASE)
# Raw machine-code VEX (C4/C5) or EVEX (62) prefix byte at instruction start.
_VEX_PREFIX_BYTES = frozenset(("c4", "c5", "62"))
# Functions intentionally allowed to emit AVX2/FMA/F16C instructions (CPUID-gated).
_ALLOWED_SIMD_SYMBOL_RE = re.compile(r"(?:avx2|f16c|hsum256|__m256)", re.IGNORECASE)


@dataclass(frozen=True)
class TargetSpec:
    key: str
    cpp_file: str
    win_name: str
    posix_name: str
    openmp: bool
    verify_vex: bool
    required_symbols: tuple[str, ...] = ("stella_sim_batch_step",)


TARGETS: dict[str, TargetSpec] = {
    "sim": TargetSpec(
        key="sim",
        cpp_file="stella_sim_native.cpp",
        win_name="stella_sim_native.dll",
        posix_name="libstella_sim_native.so",
        openmp=True,
        verify_vex=True,
        required_symbols=("stella_sim_batch_step",),
    ),
    "fast": TargetSpec(
        key="fast",
        cpp_file="stella_fast.cpp",
        win_name="stella_fast.dll",
        posix_name="libstella_fast.so",
        openmp=False,
        verify_vex=True,
        required_symbols=("stella_abi_version",),
    ),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_vcvars64() -> Path | None:
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.is_file():
        try:
            proc = subprocess.run(
                [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
                capture_output=True,
                text=True,
                check=False,
            )
            install = proc.stdout.strip()
            if install:
                cand = Path(install) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if cand.is_file():
                    return cand
        except OSError:
            pass

    for edition in ("Community", "Professional", "Enterprise", "BuildTools"):
        for base in (Path(r"C:\Program Files"), Path(r"C:\Program Files (x86)")):
            cand = base / "Microsoft Visual Studio" / "2022" / edition / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if cand.is_file():
                return cand
    return None


def _resolve_compiler(requested: str) -> str:
    if requested in ("msvc", "gcc"):
        return requested
    if platform.system() == "Windows":
        if shutil.which("cl") or _find_vcvars64() is not None:
            return "msvc"
        if shutil.which("g++"):
            return "gcc"
        raise RuntimeError("No C++17 compiler found on Windows (checked cl.exe, VS 2022 vcvars64.bat, g++).")
    if shutil.which("g++"):
        return "gcc"
    raise RuntimeError("No g++ compiler found on PATH.")


def _run_in_msvc_env(commands: list[str], cwd: Path, vcvars: Path | None) -> subprocess.CompletedProcess[str]:
    if vcvars is None:
        # Already inside MSVC Developer Command Prompt (e.g. GitHub Actions ilammy/msvc-dev-cmd)
        joined = " && ".join(commands)
        return subprocess.run(
            ["cmd.exe", "/c", joined],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".cmd", prefix="_stella_msvc_", dir=str(cwd), delete=False, encoding="utf-8"
    ) as tf:
        bat_path = Path(tf.name)
        tf.write("@echo off\r\n")
        tf.write(f'call "{vcvars}" >nul\r\n')
        tf.write("if errorlevel 1 exit /b %errorlevel%\r\n")
        for cmd in commands:
            tf.write(f"{cmd}\r\n")
            tf.write("if errorlevel 1 exit /b %errorlevel%\r\n")
    try:
        return subprocess.run(
            ["cmd.exe", "/c", str(bat_path)],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        bat_path.unlink(missing_ok=True)


def _parse_dumpbin_disasm(disasm_text: str) -> dict[str, list[tuple[str, str]]]:
    """Parse `dumpbin /DISASM` output into {symbol_name: [(hex_bytes, mnemonic_line), ...]}."""
    sections: dict[str, list[tuple[str, str]]] = {}
    current_sym: str | None = None
    # Function header lines start at col 0 (no leading spaces) and end with ':'.
    # Note: demangled C++ names inside parentheses contain '::' (e.g. stella_nn::gemm_avx2_fp32),
    # so we must allow ':' inside the header before the trailing ':'.
    sym_re = re.compile(r"^([A-Za-z_?@][^\r\n]*):$")
    # Instruction lines look like:
    #   0000000000000010: 48 89 5C 24 08     mov         qword ptr [rsp+8],rbx
    insn_re = re.compile(
        r"^\s+[0-9A-Fa-f]{4,16}:\s+((?:[0-9A-Fa-f]{2}\s+)+)\s*([A-Za-z][A-Za-z0-9_]*)(.*)$"
    )

    for raw_line in disasm_text.splitlines():
        line = raw_line.rstrip()
        if not line:
            continue
        if line.startswith(("Dump of file ", "File Type:", "  Summary")):
            current_sym = None
            continue
        m_sym = sym_re.match(line)
        if m_sym:
            header = m_sym.group(1).strip()
            # Skip local jump labels ($LN12) and section metadata lines
            if not header.startswith("$") and not header.startswith("SECTION "):
                current_sym = header
                sections.setdefault(current_sym, [])
            continue
        if current_sym is None:
            continue
        m_ins = insn_re.match(line)
        if m_ins:
            hex_part = m_ins.group(1).strip()
            mnem = m_ins.group(2).strip()
            rest = m_ins.group(3).strip()
            sections[current_sym].append((hex_part, f"{mnem} {rest}".strip()))
    return sections


def _parse_objdump_disasm(disasm_text: str) -> dict[str, list[tuple[str, str]]]:
    """Parse `objdump -d -C` output into {symbol_name: [(hex_bytes, mnemonic_line), ...]}."""
    sections: dict[str, list[tuple[str, str]]] = {}
    current_sym: str | None = None
    sym_re = re.compile(r"^[0-9A-Fa-f]+\s+<(.+)>:$")
    insn_re = re.compile(
        r"^\s*[0-9A-Fa-f]+:\s+((?:[0-9A-Fa-f]{2}\s+)+)\s*([A-Za-z][A-Za-z0-9_]*)(.*)$"
    )

    for raw_line in disasm_text.splitlines():
        line = raw_line.rstrip()
        m_sym = sym_re.match(line)
        if m_sym:
            current_sym = m_sym.group(1).strip()
            sections.setdefault(current_sym, [])
            continue
        if current_sym is None:
            continue
        m_ins = insn_re.match(line)
        if m_ins:
            hex_part = m_ins.group(1).strip()
            mnem = m_ins.group(2).strip()
            rest = m_ins.group(3).strip()
            sections[current_sym].append((hex_part, f"{mnem} {rest}".strip()))
    return sections


def _is_vex_instruction(hex_bytes: str, insn_text: str) -> bool:
    tokens = hex_bytes.lower().split()
    if tokens and tokens[0] in _VEX_PREFIX_BYTES:
        return True
    mnem = insn_text.split(None, 1)[0] if insn_text else ""
    return bool(_VEX_MNEMONIC_RE.match(mnem))


def _audit_disasm_sections(
    sections: dict[str, list[tuple[str, str]]],
    tool_name: str,
    required_symbols: tuple[str, ...] = REQUIRED_PRESENT_SYMBOLS,
) -> dict[str, Any]:
    target_report: dict[str, dict[str, Any]] = {}
    violations: list[dict[str, Any]] = []

    for sym_key in TARGET_SCALAR_SYMBOLS:
        matched_syms = [
            name for name in sections
            if sym_key in name and not _ALLOWED_SIMD_SYMBOL_RE.search(name)
        ]
        vex_hits: list[dict[str, str]] = []
        total_insns = 0
        for name in matched_syms:
            insns = sections[name]
            total_insns += len(insns)
            for hx, txt in insns:
                if _is_vex_instruction(hx, txt):
                    vex_hits.append({"symbol": name, "bytes": hx, "insn": txt})
        target_report[sym_key] = {
            "matched_symbols": matched_syms,
            "instruction_count": total_insns,
            "vex_count": len(vex_hits),
            "inlined_or_absent": len(matched_syms) == 0,
        }
        if vex_hits:
            violations.append({"target": sym_key, "hits": vex_hits[:10], "total_hits": len(vex_hits)})

    # Also check ALL non-AVX2/F16C functions so inlined scalar helpers cannot silently leak VEX.
    scalar_funcs_checked = 0
    simd_funcs_skipped = 0
    other_vex_hits: list[dict[str, str]] = []
    for name, insns in sections.items():
        if _ALLOWED_SIMD_SYMBOL_RE.search(name):
            simd_funcs_skipped += 1
            continue
        scalar_funcs_checked += 1
        for hx, txt in insns:
            if _is_vex_instruction(hx, txt):
                other_vex_hits.append({"symbol": name, "bytes": hx, "insn": txt})

    if other_vex_hits:
        violations.append({
            "target": "<non_simd_scalar_functions>",
            "hits": other_vex_hits[:10],
            "total_hits": len(other_vex_hits),
        })

    missing_required = [
        req for req in required_symbols if target_report.get(req, {}).get("inlined_or_absent", True)
    ]
    if missing_required:
        violations.append({
            "target": "<missing_required_symbols>",
            "missing": missing_required,
        })

    return {
        "tool": tool_name,
        "ok": len(violations) == 0,
        "scalar_functions_checked": scalar_funcs_checked,
        "simd_functions_skipped": simd_funcs_skipped,
        "targets": target_report,
        "violations": violations,
    }


def _verify_no_vex_msvc(
    obj_path: Path,
    vcvars: Path | None,
    strict: bool,
    required_symbols: tuple[str, ...] = REQUIRED_PRESENT_SYMBOLS,
) -> dict[str, Any]:
    if not obj_path.is_file():
        msg = f"Expected MSVC object file for no-VEX audit not found: {obj_path}"
        if strict:
            raise RuntimeError(msg)
        print(f"[WARN] {msg}", file=sys.stderr)
        return {"tool": "dumpbin", "ok": False, "skipped": True, "reason": msg}

    proc = _run_in_msvc_env([f'dumpbin /nologo /DISASM "{obj_path}"'], obj_path.parent, vcvars)
    if proc.returncode != 0:
        msg = f"dumpbin failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()[:300]}"
        if strict:
            raise RuntimeError(msg)
        print(f"[WARN] {msg}", file=sys.stderr)
        return {"tool": "dumpbin", "ok": False, "skipped": True, "reason": msg}

    sections = _parse_dumpbin_disasm(proc.stdout)
    report = _audit_disasm_sections(sections, "dumpbin", required_symbols=required_symbols)
    if not report["ok"]:
        raise RuntimeError(
            f"No-VEX verification FAILED via dumpbin:\n{json.dumps(report['violations'], indent=2)}"
        )
    return report


def _verify_no_vex_gcc(
    binary_path: Path,
    strict: bool,
    required_symbols: tuple[str, ...] = REQUIRED_PRESENT_SYMBOLS,
) -> dict[str, Any]:
    objdump = shutil.which("objdump")
    if not objdump:
        msg = "objdump not found on PATH; cannot verify no-VEX scalar fallback."
        if strict:
            raise RuntimeError(msg)
        print(f"[WARN] {msg}", file=sys.stderr)
        return {"tool": "objdump", "ok": False, "skipped": True, "reason": msg}

    proc = subprocess.run(
        [objdump, "-d", "-C", str(binary_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        msg = f"objdump failed (rc={proc.returncode}): {proc.stderr.strip()}"
        if strict:
            raise RuntimeError(msg)
        print(f"[WARN] {msg}", file=sys.stderr)
        return {"tool": "objdump", "ok": False, "skipped": True, "reason": msg}

    sections = _parse_objdump_disasm(proc.stdout)
    report = _audit_disasm_sections(sections, "objdump", required_symbols=required_symbols)
    if not report["ok"]:
        raise RuntimeError(
            f"No-VEX verification FAILED via objdump:\n{json.dumps(report['violations'], indent=2)}"
        )
    return report


def build_target(
    spec: TargetSpec,
    *,
    csrc_dir: Path,
    out_dir: Path,
    compiler: str,
    verify_no_vex: bool,
    strict_verify: bool,
) -> dict[str, Any]:
    cpp_path = csrc_dir / spec.cpp_file
    if not cpp_path.is_file():
        raise FileNotFoundError(f"Missing C++17 source: {cpp_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    is_win = platform.system() == "Windows"
    out_name = spec.win_name if is_win else spec.posix_name
    out_path = out_dir / out_name
    vex_report: dict[str, Any] | None = None

    if compiler == "msvc":
        vcvars = None if shutil.which("cl") else _find_vcvars64()
        if not shutil.which("cl") and vcvars is None:
            raise RuntimeError("MSVC compiler requested but neither cl.exe nor VS 2022 vcvars64.bat was found.")

        stem = out_path.stem
        tmp_dll = out_dir / f"{stem}.build.dll"
        obj_path = out_dir / f"{stem}.obj"
        flags = ["/nologo", "/O2", "/std:c++17", "/EHsc"]
        if spec.openmp:
            flags.append("/openmp")
        flags.append("/LD")
        # CRITICAL: NEVER add /arch:AVX2 globally!
        cmd = f'cl {" ".join(flags)} "{cpp_path}" /Fo"{obj_path}" /Fe"{tmp_dll}"'
        proc = _run_in_msvc_env([cmd], out_dir, vcvars)
        if proc.returncode != 0 or not tmp_dll.is_file():
            raise RuntimeError(
                f"MSVC build of {spec.key} failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        try:
            if verify_no_vex and spec.verify_vex:
                vex_report = _verify_no_vex_msvc(
                    obj_path, vcvars, strict=strict_verify, required_symbols=spec.required_symbols
                )
        finally:
            for suffix in (".obj", ".build.exp", ".build.lib", ".build.pdb"):
                p = out_dir / f"{stem}{suffix}"
                if p.exists():
                    p.unlink(missing_ok=True)
        tmp_dll.replace(out_path)
    else:
        gpp = shutil.which("g++")
        if not gpp:
            raise RuntimeError("GCC compiler requested but g++ was not found on PATH.")
        tmp_out = out_dir / f"{out_path.stem}.build{out_path.suffix}"
        # CRITICAL: NEVER pass global -mavx2 or -march=native!
        cmd = [gpp, "-O3", "-std=c++17"]
        if spec.openmp:
            cmd.append("-fopenmp")
        cmd.append("-shared")
        if not is_win:
            cmd.append("-fPIC")
        cmd.extend([str(cpp_path), "-o", str(tmp_out)])
        proc = subprocess.run(cmd, cwd=str(out_dir), capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not tmp_out.is_file():
            raise RuntimeError(
                f"g++ build of {spec.key} failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        try:
            if verify_no_vex and spec.verify_vex:
                vex_report = _verify_no_vex_gcc(
                    tmp_out, strict=strict_verify, required_symbols=spec.required_symbols
                )
        except Exception:
            tmp_out.unlink(missing_ok=True)
            raise
        tmp_out.replace(out_path)

    return {
        "target": spec.key,
        "compiler": compiler,
        "output": str(out_path.resolve()),
        "bytes": int(out_path.stat().st_size),
        "sha256": _sha256_file(out_path),
        "no_vex_verification": vex_report,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build Stella Tower Lab C++17 native shared libraries with zero-VEX scalar verification."
    )
    p.add_argument(
        "--target",
        choices=("all", "sim", "fast"),
        default="all",
        help="Target library to build (default: all).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_CSRC_DIR,
        help="Output directory for compiled DLL/SO files (default: stellalab/csrc).",
    )
    p.add_argument(
        "--compiler",
        choices=("auto", "msvc", "gcc"),
        default="auto",
        help="Compiler toolchain (default: auto).",
    )
    p.add_argument(
        "--verify-no-vex",
        action="store_true",
        help="Verify scalar fallback & simulator functions emit 0 VEX/EVEX instructions.",
    )
    p.add_argument(
        "--strict-verify",
        action="store_true",
        help="Fail with non-zero exit if dumpbin/objdump is missing during --verify-no-vex.",
    )
    return p


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    compiler = _resolve_compiler(args.compiler)
    out_dir = args.out_dir if args.out_dir.is_absolute() else (PROJECT_ROOT / args.out_dir)

    target_keys = ("sim", "fast") if args.target == "all" else (args.target,)
    results = []
    for key in target_keys:
        res = build_target(
            TARGETS[key],
            csrc_dir=DEFAULT_CSRC_DIR,
            out_dir=out_dir,
            compiler=compiler,
            verify_no_vex=bool(args.verify_no_vex),
            strict_verify=bool(args.strict_verify),
        )
        results.append(res)

    summary = {
        "ok": True,
        "platform": platform.system(),
        "compiler": compiler,
        "out_dir": str(out_dir.resolve()),
        "artifacts": results,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    main()
