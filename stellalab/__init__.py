"""Stella Tower Lab — 条件化潜能+音符联合抓牌模型与修补精算库。"""
from __future__ import annotations

import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
MAA_DATA_ROOT = DATA_ROOT / "maa"
VENDOR_ROOT = Path(__file__).resolve().parent / "_vendor"

TRAINER_ROOT = Path(os.environ.get("STELLA_TRAINER_ROOT", str(VENDOR_ROOT)))
MAA_NEURAL_ROOT = Path(
    os.environ.get(
        "STELLA_MAA_NEURAL_ROOT",
        str(VENDOR_ROOT / "maa_compat" / "climb_tower_neural"),
    )
)


def maa_data_file(filename: str) -> Path:
    """Resolve a static MaaStellaSora JSON table (env/override first, bundled MIT data fallback)."""
    override_candidate = MAA_NEURAL_ROOT / "data" / filename
    if override_candidate.is_file():
        return override_candidate
    return MAA_DATA_ROOT / filename


def ensure_trainer_on_path() -> Path:
    """将内置 MIT 上游仿真与规则核目录加入 sys.path（可通过 STELLA_TRAINER_ROOT 覆盖）。"""
    path_str = str(TRAINER_ROOT)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
    return TRAINER_ROOT
