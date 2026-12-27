"""Pytest session configuration: prevent implicit native DLL compilation on clean checkouts."""
from __future__ import annotations

import os
from pathlib import Path
import platform

_CSRC_DIR = Path(__file__).resolve().parents[1] / "stellalab" / "csrc"
_SIM_LIB = _CSRC_DIR / ("stella_sim_native.dll" if platform.system() == "Windows" else "libstella_sim_native.so")
if not _SIM_LIB.is_file():
    os.environ.setdefault("STELLA_NO_AUTO_BUILD", "1")
