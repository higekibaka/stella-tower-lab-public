# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `v4.x` | Yes |
| `< v4.0` | No (archived research baselines) |

## Reporting a Vulnerability

If you discover a security issue (for example, unsafe deserialization, path traversal in packaging/drop-in tooling, memory safety bug in the C++17 native engine, or supply-chain integrity defect), please **do not** open a public GitHub Issue.

Instead, report it privately via **GitHub Security Advisories** ("Security" tab -> "Report a vulnerability") on this repository, including:
- Affected component/file and version tag
- Minimal reproduction steps or proof of concept
- Impact assessment and suggested mitigation (if any)

## Binary & Weight Supply-Chain Verification

1. **No binaries in Git history**: Compiled native libraries (`.dll`, `.so`), model weights (`.npz`, `.pt`), and databases (`.sqlite3`) are never tracked in Git; CI enforces this on every push and pull request.
2. **Reproducible CI-built Windows DLLs**: Official `stella_sim_native.dll` and `stella_fast.dll` release binaries are compiled in clean GitHub Actions `windows-latest` runners (MSVC x64) with strict zero-VEX scalar fallback verification (`--verify-no-vex --strict-verify`).
3. **SHA256 verification**: Always verify downloaded release archives, DLLs, and `.npz` weights against the release `SHA256SUMS.txt` before deployment:
   - Windows (PowerShell): `Get-FileHash <file> -Algorithm SHA256`
   - Linux/macOS: `sha256sum -c SHA256SUMS.txt`
4. **Safe weight format**: Distributed model weights use pure NumPy `.npz` numeric arrays loaded without Python `pickle` execution (`allow_pickle=False`).
5. **Fail-open native acceleration**: The C++17 native DLL is strictly optional. If you prefer not to run prebuilt native binaries, use the `pure-py` drop-in package or compile from source with `python scripts/build_native.py`.

## Scope

This project provides offline simulation, neural scoring models, and drop-in decision modules for research and `MaaStellaSora` integration. It does **not** perform game memory reading, process injection, network interception, or anti-cheat bypass.
