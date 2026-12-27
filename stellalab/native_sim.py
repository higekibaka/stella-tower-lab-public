"""C++17 全塔批量原生仿真器 (`stella_sim_native.dll` / `libstella_sim_native.so`) 的零依赖 ctypes 桥接层。

特性：
1. 100% 复现 `FastJointEpisode`（F1..F20 完整阶段机、精确 CPython MT19937 双随机流、战斗音符、商店货架、事件分支、合法动作生成）；
2. 单次 C++ 融合调用完成批量编码 `batch_encode_menus` (`cond_state[B,160]`, `cond_actions[A,80]`, `pure_rows[P,958]`, `joint_to_pure`, `act_offsets`, `pure_offsets`)、锁步推演 `batch_step`、与精确终局 `batch_terminal_eval`（臻藏+万籁+分层奖励）；
3. 零信息泄漏公开态分叉入口 `spawn_from_public_state`（严格只读公开可观测量 + 精确 `PublicNoteBelief` / 兼容无历史 MAA 节点对齐先验）与扁平 `memcpy` CRN 克隆 `clone_batch` / `clone_indices`。
"""
from __future__ import annotations

from collections import OrderedDict
import ctypes
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
from typing import Any, Mapping, Sequence

import numpy as np

from . import MAA_NEURAL_ROOT, ensure_trainer_on_path
from .modifiers import NOTE_IDS, NOTE_INDEX, extract_concerto_tables
from .objectives import DEFAULT_UNIVERSAL_OBJECTIVE, ModifierBudget, TieredObjectiveConfig

CSRC_DIR = Path(__file__).resolve().parent / "csrc"
HPP_SOURCE = CSRC_DIR / "stella_sim_native.hpp"
NN_HPP_SOURCE = CSRC_DIR / "stella_nn_native.hpp"
CPP_SOURCE = CSRC_DIR / "stella_sim_native.cpp"
EXPECTED_ABI_VERSION = 3

NN_PRECISION_TO_ID = {
    "fp32": 0,
    "f16c": 1,
    "fp16": 1,
    "w8a32": 2,
}

COND_STATE_DIM = 172
COND_ACTION_DIM = 88
PURE_FEATURE_DIM = 958
BELIEF_DIM = 21
MAX_ACTIONS = 24
MAX_GOODS = 8
MAX_H_ROWS = 36
MAX_OFFERS = 3
MAX_EV_OPTS = 12
NOTE_CAND_STRIDE = 36

PHASE_TO_ID = {
    "ADVANCE": 0,
    "CORE": 1,
    "DRAW": 2,
    "EVENT_DRAW": 3,
    "SHOP_UNSEEN": 4,
    "PAGE": 5,
    "ENHANCE_PAGE": 6,
    "EVENT": 7,
    "SHOP": 8,
    "END": 9,
}
ID_TO_PHASE = {v: k for k, v in PHASE_TO_ID.items()}
RETURN_TO_ID = {"ADVANCE": 0, "SHOP": 1, "END": 2}
ID_TO_RETURN = {v: k for k, v in RETURN_TO_ID.items()}
RARITY_TO_ID = {"regular": 0, "common": 1, "rare": 2}
ID_TO_RARITY = {v: k for k, v in RARITY_TO_ID.items()}
MODE_TO_ID = {"any": 0, "main": 1, "bound": 2}
ID_TO_MODE = {v: k for k, v in MODE_TO_ID.items()}
CAUSE_TO_ID = {"": 0, "NONE": 0, "INITIAL": 1, "RESTOCK": 2}
ID_TO_CAUSE = {0: "", 1: "INITIAL", 2: "RESTOCK"}

JOINT_ID_TO_KIND = (
    "SELECT",
    "REROLL",
    "BUY",
    "BUY_NOTE",
    "ENHANCE",
    "RESTOCK",
    "LEAVE",
    "EVENT_OPTION",
    "SKIP_EVENT",
)
JOINT_KIND_TO_ID = {k: i for i, k in enumerate(JOINT_ID_TO_KIND)}

PURE_ID_TO_KIND = (
    "SELECT",
    "REROLL",
    "ENHANCE",
    "BUY",
    "RESTOCK",
    "LEAVE",
    "EVENT_OPTION",
    "SKIP_EVENT",
    "CONTINUE",
    "ADVANCE",
    "CONFIRM_CORE",
    "GENERATE_PAGE",
    "GENERATE_EVENT",
    "OPEN_SHOP",
)

# Tower & element constants matching note_kernel.py & MaaNoteRules
TOWER_DROP_GROUPS = {
    "light_earth": 2,
    "光土": 2,
    109: 2,
    "water_wind": 3,
    "水风": 3,
    209: 3,
    "fire_dark": 4,
    "火暗": 4,
    309: 4,
}
DROP_GROUPS = {
    1: tuple(range(7)),
    2: (*range(7), 10, 11),
    3: (*range(7), 7, 9),
    4: (*range(7), 8, 12),
}
ELEMENT_EET_TO_COORD = {1: 7, 2: 8, 3: 10, 4: 9, 5: 11, 6: 12}

_C_INT32_P = ctypes.POINTER(ctypes.c_int32)
_C_INT64_P = ctypes.POINTER(ctypes.c_int64)
_C_UINT8_P = ctypes.POINTER(ctypes.c_uint8)
_C_UINT64_P = ctypes.POINTER(ctypes.c_uint64)
_C_FLOAT_P = ctypes.POINTER(ctypes.c_float)
_C_DOUBLE_P = ctypes.POINTER(ctypes.c_double)


# ============================================================================
# ctypes Structure Mirrors (must match stella_sim_native.hpp byte-for-byte)
# ============================================================================

class ObjectiveConfigC(ctypes.Structure):
    _fields_ = [
        ("w_must6_level", ctypes.c_double),
        ("penalty_must6_unacquired", ctypes.c_double),
        ("bonus_all_must6", ctypes.c_double),
        ("w_concerto_lv1", ctypes.c_double),
        ("bonus_all_concerto_lv1", ctypes.c_double),
        ("bonus_graduated", ctypes.c_double),
        ("w_secondary_level", ctypes.c_double),
        ("w_concerto_extra_level", ctypes.c_double),
        ("w_extra_potential", ctypes.c_double),
        ("w_note_total", ctypes.c_double),
        ("has_group_extra_weights", ctypes.c_int32),
        ("group_extra_weights", ctypes.c_double * 16),
        ("n_preferred_notes", ctypes.c_int32),
        ("preferred_note_indices", ctypes.c_int32 * 13),
        ("w_preferred_note", ctypes.c_double),
        ("w_smooth_must6_progress", ctypes.c_double),
        ("w_smooth_unlock_ratio", ctypes.c_double),
        ("bonus_all_must6_unlocked", ctypes.c_double),
        ("enforce_score_gate", ctypes.c_int32),
    ]


class PublicSnapshotC(ctypes.Structure):
    _fields_ = [
        ("phase", ctypes.c_int32),
        ("node", ctypes.c_int32),
        ("floor", ctypes.c_int32),
        ("shopOrdinal", ctypes.c_int32),
        ("shopReturnPhase", ctypes.c_int32),
        ("coins", ctypes.c_int32),
        ("freeEnhance", ctypes.c_int32),
        ("paidIndex", ctypes.c_int32),
        ("restocks", ctypes.c_int32),
        ("firstInitial", ctypes.c_int32),
        ("P", ctypes.c_int32),
        ("Q", ctypes.c_int32),
        ("h", ctypes.c_int32),
        ("cap", ctypes.c_int32),
        ("k", ctypes.c_int32),
        ("eventId", ctypes.c_int32),
        ("has_source", ctypes.c_int32),
        ("src_rarity", ctypes.c_int32),
        ("src_roleMode", ctypes.c_int32),
        ("src_boundRole", ctypes.c_int32),
        ("src_returnPhase", ctypes.c_int32),
        ("src_rerollAllowed", ctypes.c_int32),
        ("h_count", ctypes.c_int32),
        ("h_rows", ctypes.c_int32 * (MAX_H_ROWS * 5)),
        ("pool_lens", ctypes.c_int32 * 6),
        ("pools", ctypes.c_int32 * (6 * 9)),
        ("stock", ctypes.c_int32 * 6),
        ("offer_count", ctypes.c_int32),
        ("offer_rows", ctypes.c_int32 * (MAX_OFFERS * 7)),
        ("seen_mask", ctypes.c_uint32),
        ("ev_opt_count", ctypes.c_int32),
        ("ev_options", ctypes.c_int32 * MAX_EV_OPTS),
        ("eBel", ctypes.c_double * BELIEF_DIM),
        ("cBel", ctypes.c_double * BELIEF_DIM),
        ("notes", ctypes.c_int32 * 13),
        ("goods_count", ctypes.c_int32),
        ("goods_rows", ctypes.c_int32 * (MAX_GOODS * 10)),
        ("shelf_generation", ctypes.c_int32),
        ("shelf_cause", ctypes.c_int32),
        ("ev_disabled_count", ctypes.c_int32),
        ("ev_disabled", ctypes.c_int32 * MAX_EV_OPTS),
        ("event_option_cnt", ctypes.c_int32),
        ("steps", ctypes.c_int32),
    ]


class TerminalEvalC(ctypes.Structure):
    _fields_ = [
        ("tiered_reward", ctypes.c_double),
        ("mod_graduated", ctypes.c_int32),
        ("mod_all_must6", ctypes.c_int32),
        ("mod_all_concerto_lv1", ctypes.c_int32),
        ("raw_graduated", ctypes.c_int32),
        ("raw_all_must6", ctypes.c_int32),
        ("raw_all_concerto_lv1", ctypes.c_int32),
        ("mod_must6_maxed", ctypes.c_int32),
        ("mod_must6_unlocked", ctypes.c_int32),
        ("must6_total", ctypes.c_int32),
        ("mod_concerto_lv1_count", ctypes.c_int32),
        ("mod_concerto_level_sum", ctypes.c_int32),
        ("raw_concerto_lv1_count", ctypes.c_int32),
        ("raw_concerto_level_sum", ctypes.c_int32),
        ("mod_potential_effective", ctypes.c_int32),
        ("raw_potential_effective", ctypes.c_int32),
        ("build_score_estimate", ctypes.c_int32),
        ("pot_points_moved", ctypes.c_int32),
        ("note_points_moved", ctypes.c_int32),
    ]


class EnvInspectC(ctypes.Structure):
    _fields_ = [
        ("pub", PublicSnapshotC),
        ("act_count", ctypes.c_int32),
        ("actions", ctypes.c_int32 * (MAX_ACTIONS * 5)),
        ("pure_act_count", ctypes.c_int32),
        ("pure_actions", ctypes.c_int32 * (MAX_ACTIONS * 4)),
        ("joint_to_pure", ctypes.c_int32 * MAX_ACTIONS),
    ]


class NNModelConfigC(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int32),
        ("state_blocks", ctypes.c_int32),
        ("action_blocks", ctypes.c_int32),
        ("pure_root_dim", ctypes.c_int32),
        ("pure_action_dim", ctypes.c_int32),
        ("cond_state_dim", ctypes.c_int32),
        ("cond_action_dim", ctypes.c_int32),
        ("tail_hidden_dim", ctypes.c_int32),
        ("head_hidden_dim", ctypes.c_int32),
        ("max_coins", ctypes.c_int32),
        ("eff_scale", ctypes.c_float),
        ("precision_mode", ctypes.c_int32),
        ("dual_stage_head", ctypes.c_int32),
        ("stage_gate_dim", ctypes.c_int32),
    ]


class TinyNNModelConfigC(ctypes.Structure):
    _fields_ = [
        ("pure_state_dim", ctypes.c_int32),
        ("pure_action_dim", ctypes.c_int32),
        ("cond_state_dim", ctypes.c_int32),
        ("cond_action_dim", ctypes.c_int32),
        ("root_dim", ctypes.c_int32),
        ("root_hidden", ctypes.c_int32),
        ("root_blocks", ctypes.c_int32),
        ("act_dim", ctypes.c_int32),
        ("act_hidden", ctypes.c_int32),
        ("act_blocks", ctypes.c_int32),
        ("has_aux_head", ctypes.c_int32),
        ("aux_hidden", ctypes.c_int32),
        ("precision_mode", ctypes.c_int32),
    ]


class RolloutSummaryC(ctypes.Structure):
    _fields_ = [
        ("steps_executed", ctypes.c_int32),
        ("nn_forwards", ctypes.c_int32),
        ("trivial_steps", ctypes.c_int32),
        ("timed_out", ctypes.c_int32),
        ("completed_envs", ctypes.c_int32),
        ("elapsed_ms", ctypes.c_double),
    ]


# ============================================================================
# Library Loading & Auto-Build (Windows MSVC / Linux g++)
# ============================================================================

_LIB_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None
_LIB_CHECKED: bool = False


def native_sim_lib_path() -> Path:
    if platform.system() == "Windows":
        return CSRC_DIR / "stella_sim_native.dll"
    return CSRC_DIR / "libstella_sim_native.so"


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.stella_sim_abi_version.argtypes = []
    lib.stella_sim_abi_version.restype = ctypes.c_int32

    lib.stella_sim_create_episodes.argtypes = [
        ctypes.c_int32, _C_INT32_P, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P, _C_INT32_P, _C_INT32_P, _C_INT32_P, _C_INT32_P,
        ctypes.POINTER(ObjectiveConfigC),
        ctypes.c_int32, ctypes.c_int32,
        _C_UINT64_P, _C_UINT64_P,
    ]
    lib.stella_sim_create_episodes.restype = ctypes.c_void_p

    lib.stella_sim_spawn_from_public.argtypes = [
        ctypes.POINTER(PublicSnapshotC),
        ctypes.c_int32, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P, _C_INT32_P, _C_INT32_P, _C_INT32_P, _C_INT32_P,
        ctypes.POINTER(ObjectiveConfigC),
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, _C_INT32_P, _C_DOUBLE_P,
        ctypes.c_int32, _C_INT32_P,
        ctypes.c_int32, ctypes.c_uint64,
    ]
    lib.stella_sim_spawn_from_public.restype = ctypes.c_void_p

    lib.stella_sim_clone_batch.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.stella_sim_clone_batch.restype = ctypes.c_void_p

    lib.stella_sim_clone_indices.argtypes = [ctypes.c_void_p, ctypes.c_int32, _C_INT32_P]
    lib.stella_sim_clone_indices.restype = ctypes.c_void_p

    lib.stella_sim_destroy.argtypes = [ctypes.c_void_p]
    lib.stella_sim_destroy.restype = None

    lib.stella_sim_batch_size.argtypes = [ctypes.c_void_p]
    lib.stella_sim_batch_size.restype = ctypes.c_int32

    lib.stella_sim_get_active.argtypes = [ctypes.c_void_p, _C_INT32_P, _C_UINT8_P]
    lib.stella_sim_get_active.restype = ctypes.c_int32

    lib.stella_sim_get_status.argtypes = [
        ctypes.c_void_p, _C_INT32_P, _C_INT32_P, _C_INT32_P, _C_INT32_P, _C_INT32_P, _C_INT32_P,
    ]
    lib.stella_sim_get_status.restype = None

    lib.stella_sim_measure_encode.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, _C_INT32_P, _C_INT32_P, _C_INT32_P,
    ]
    lib.stella_sim_measure_encode.restype = None

    lib.stella_sim_batch_encode_menus.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, _C_INT32_P,
        _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P, _C_INT64_P, _C_INT32_P, _C_INT32_P,
    ]
    lib.stella_sim_batch_encode_menus.restype = None

    lib.stella_sim_batch_step.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, _C_INT32_P, _C_INT32_P, _C_UINT8_P,
    ]
    lib.stella_sim_batch_step.restype = ctypes.c_int32

    lib.stella_sim_batch_terminal_eval.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, _C_INT32_P, ctypes.POINTER(TerminalEvalC),
    ]
    lib.stella_sim_batch_terminal_eval.restype = None

    lib.stella_sim_inspect_env.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(EnvInspectC),
    ]
    lib.stella_sim_inspect_env.restype = ctypes.c_int32

    lib.stella_sim_set_strict_live_events.argtypes = [
        ctypes.c_void_p, ctypes.c_int32,
    ]
    lib.stella_sim_set_strict_live_events.restype = ctypes.c_int32

    if hasattr(lib, "stella_sim_set_allow_buy_note"):
        lib.stella_sim_set_allow_buy_note.argtypes = [
            ctypes.c_void_p, ctypes.c_int32,
        ]
        lib.stella_sim_set_allow_buy_note.restype = ctypes.c_int32

    lib.stella_nn_cpu_caps.argtypes = [_C_INT32_P]
    lib.stella_nn_cpu_caps.restype = None

    lib.stella_nn_expected_floats.argtypes = [ctypes.POINTER(NNModelConfigC)]
    lib.stella_nn_expected_floats.restype = ctypes.c_uint64

    lib.stella_nn_create.argtypes = [
        ctypes.POINTER(NNModelConfigC), _C_FLOAT_P, ctypes.c_uint64,
        _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P,
    ]
    lib.stella_nn_create.restype = ctypes.c_void_p

    lib.stella_nn_destroy.argtypes = [ctypes.c_void_p]
    lib.stella_nn_destroy.restype = None

    lib.stella_nn_forward_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_int32,
        _C_FLOAT_P, _C_INT32_P, _C_FLOAT_P, ctypes.c_int32,
        _C_FLOAT_P, ctypes.c_int32, _C_INT64_P, _C_INT32_P,
        ctypes.c_int32, ctypes.c_int32,
        _C_FLOAT_P, _C_INT32_P, _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P,
    ]
    lib.stella_nn_forward_batch.restype = ctypes.c_int32

    lib.stella_nn_predict_state_value_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_int32,
        _C_FLOAT_P, _C_INT32_P, _C_FLOAT_P, ctypes.c_int32,
        ctypes.c_int32, _C_FLOAT_P, _C_FLOAT_P,
    ]
    lib.stella_nn_predict_state_value_batch.restype = ctypes.c_int32

    lib.stella_sim_rollout_to_end_fused.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_double, ctypes.c_int32, ctypes.c_int32,
        _C_UINT8_P, ctypes.POINTER(TerminalEvalC), _C_FLOAT_P, _C_FLOAT_P,
        ctypes.POINTER(RolloutSummaryC),
    ]
    lib.stella_sim_rollout_to_end_fused.restype = ctypes.c_int32

    if hasattr(lib, "stella_tiny_nn_create"):
        lib.stella_tiny_nn_expected_floats.argtypes = [ctypes.POINTER(TinyNNModelConfigC)]
        lib.stella_tiny_nn_expected_floats.restype = ctypes.c_uint64

        lib.stella_tiny_nn_create.argtypes = [
            ctypes.POINTER(TinyNNModelConfigC), _C_FLOAT_P, ctypes.c_uint64,
        ]
        lib.stella_tiny_nn_create.restype = ctypes.c_void_p

        lib.stella_tiny_nn_destroy.argtypes = [ctypes.c_void_p]
        lib.stella_tiny_nn_destroy.restype = None

        lib.stella_tiny_nn_forward_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_int32,
            _C_FLOAT_P, _C_INT32_P, _C_FLOAT_P, ctypes.c_int32,
            _C_FLOAT_P, ctypes.c_int32, _C_INT64_P, _C_INT32_P,
            ctypes.c_int32, ctypes.c_int32,
            _C_FLOAT_P, _C_INT32_P, _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P,
        ]
        lib.stella_tiny_nn_forward_batch.restype = ctypes.c_int32

        lib.stella_tiny_nn_predict_state_value_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_int32,
            _C_FLOAT_P, _C_INT32_P, _C_FLOAT_P, ctypes.c_int32,
            ctypes.c_int32, _C_FLOAT_P, _C_FLOAT_P,
        ]
        lib.stella_tiny_nn_predict_state_value_batch.restype = ctypes.c_int32

        lib.stella_sim_rollout_to_end_tiny_fused.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_double, ctypes.c_int32, ctypes.c_int32,
            _C_UINT8_P, ctypes.POINTER(TerminalEvalC), _C_FLOAT_P, _C_FLOAT_P,
            ctypes.POINTER(RolloutSummaryC),
        ]
        lib.stella_sim_rollout_to_end_tiny_fused.restype = ctypes.c_int32


def _load_lib_unlocked() -> ctypes.CDLL | None:
    global _LIB, _LIB_CHECKED
    _LIB_CHECKED = True
    path = native_sim_lib_path()
    if not path.is_file():
        _LIB = None
        return None
    try:
        lib = ctypes.CDLL(str(path))
        _configure_signatures(lib)
        if int(lib.stella_sim_abi_version()) != EXPECTED_ABI_VERSION:
            _LIB = None
            return None
        _LIB = lib
        return lib
    except (OSError, AttributeError):
        _LIB = None
        return None


def _get_lib() -> ctypes.CDLL | None:
    if _LIB_CHECKED:
        return _LIB
    with _LIB_LOCK:
        if _LIB_CHECKED:
            return _LIB
        return _load_lib_unlocked()


def reload_native_sim_lib() -> bool:
    global _LIB_CHECKED
    with _LIB_LOCK:
        _LIB_CHECKED = False
        return _load_lib_unlocked() is not None


def is_native_sim_available() -> bool:
    return _get_lib() is not None


def _find_vcvars64() -> Path | None:
    candidates = [
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def build_native_sim_lib(*, force: bool = False) -> Path:
    """编译 `stella_sim_native.cpp` 为本机共享库 (`stella_sim_native.dll` / `.so`) 并加载。"""
    out_path = native_sim_lib_path()
    latest_src_mtime = max(
        CPP_SOURCE.stat().st_mtime if CPP_SOURCE.is_file() else 0.0,
        HPP_SOURCE.stat().st_mtime if HPP_SOURCE.is_file() else 0.0,
        NN_HPP_SOURCE.stat().st_mtime if NN_HPP_SOURCE.is_file() else 0.0,
    )
    if not force and out_path.is_file() and out_path.stat().st_mtime >= latest_src_mtime:
        reload_native_sim_lib()
        if is_native_sim_available():
            return out_path

    if not CPP_SOURCE.is_file() or not HPP_SOURCE.is_file() or not NN_HPP_SOURCE.is_file():
        raise FileNotFoundError(f"Missing C++17 sources: {CPP_SOURCE} / {HPP_SOURCE} / {NN_HPP_SOURCE}")
    CSRC_DIR.mkdir(parents=True, exist_ok=True)

    if platform.system() == "Windows":
        vcvars = _find_vcvars64()
        if vcvars is not None:
            tmp_dll = CSRC_DIR / "stella_sim_native.build.dll"
            obj_path = CSRC_DIR / "stella_sim_native.obj"
            bat_path = CSRC_DIR / "_build_stella_sim_native.cmd"
            # IMPORTANT: omit /arch:AVX2 so scalar fallback & simulator emit zero VEX instructions
            # on pre-AVX2 CPUs while STELLA_AVX2_FN kernels use runtime-CPUID-gated AVX2+FMA+F16C.
            bat_content = (
                "@echo off\r\n"
                f'call "{vcvars}" >nul\r\n'
                f'cl /nologo /O2 /std:c++17 /EHsc /openmp /LD "{CPP_SOURCE}" /Fo"{obj_path}" /Fe"{tmp_dll}"\r\n'
            )
            try:
                bat_path.write_text(bat_content, encoding="utf-8")
                proc = subprocess.run(
                    ["cmd.exe", "/c", str(bat_path)],
                    cwd=str(CSRC_DIR),
                    capture_output=True,
                    text=True,
                    check=False,
                )
            finally:
                bat_path.unlink(missing_ok=True)
            if proc.returncode != 0 or not tmp_dll.is_file():
                raise RuntimeError(
                    f"MSVC build failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            for suffix in (".obj", ".build.exp", ".build.lib"):
                p = CSRC_DIR / f"stella_sim_native{suffix}"
                if p.exists():
                    p.unlink(missing_ok=True)
            tmp_dll.replace(out_path)
        else:
            gpp = shutil.which("g++")
            if not gpp:
                raise RuntimeError("Neither VS 2022 vcvars64.bat nor g++ found on Windows")
            proc = subprocess.run(
                [gpp, "-O3", "-std=c++17", "-fopenmp", "-shared", str(CPP_SOURCE), "-o", str(out_path)],
                cwd=str(CSRC_DIR),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"g++ build failed: {proc.stderr}")
    else:
        gpp = shutil.which("g++") or "g++"
        tmp_so = CSRC_DIR / "libstella_sim_native.build.so"
        proc = subprocess.run(
            [gpp, "-O3", "-std=c++17", "-fopenmp", "-shared", "-fPIC", str(CPP_SOURCE), "-o", str(tmp_so)],
            cwd=str(CSRC_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not tmp_so.is_file():
            raise RuntimeError(f"g++ build failed (rc={proc.returncode}):\n{proc.stderr}")
        tmp_so.replace(out_path)

    if not reload_native_sim_lib():
        raise RuntimeError(f"Built {out_path} but failed to load via ctypes")
    return out_path


def _require_lib() -> ctypes.CDLL:
    lib = _get_lib()
    if lib is None:
        if os.environ.get("STELLA_NO_AUTO_BUILD", "").strip().lower() in ("1", "true", "yes"):
            raise RuntimeError("stella_sim_native shared library not built (STELLA_NO_AUTO_BUILD=1)")
        build_native_sim_lib(force=False)
        lib = _get_lib()
    if lib is None:
        raise RuntimeError("Failed to load stella_sim_native shared library")
    return lib


# ============================================================================
# Packing Helpers & Incremental Public Belief Cache (STRICTLY ZERO-LEAKAGE)
# ============================================================================

def _canonical_note_seed(seed: int) -> int:
    payload = json.dumps(["joint_current_notes", int(seed)], ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def _extract_setup_pools_and_concerto(setup: Any, rules: Any) -> dict[str, Any]:
    """仅基于公开 setup 与静态 NoteRules 提取 (D, C, N) 池与扁平协奏需求/分数表。"""
    if isinstance(setup, Mapping):
        tower = setup.get("tower", "light_earth")
        main_disc_ids = tuple(int(d) for d in (setup.get("main_disc_ids") or setup.get("main_discs") or ()))
        lead_el = setup.get("lead_element")
    else:
        tower = getattr(setup, "tower", "light_earth")
        main_disc_ids = tuple(int(d) for d in (getattr(setup, "main_disc_ids", None) or getattr(setup, "main_discs", None) or ()))
        lead_el = getattr(setup, "lead_element", None)

    group_id = TOWER_DROP_GROUPS.get(tower, 2)
    drop = DROP_GROUPS[group_id]
    lead_coord = None
    if lead_el is not None:
        lead_int = int(lead_el)
        if lead_int in ELEMENT_EET_TO_COORD:
            lead_coord = ELEMENT_EET_TO_COORD[lead_int]
        elif lead_int in NOTE_INDEX:
            lead_coord = NOTE_INDEX[lead_int]
    if lead_coord is not None and lead_coord in drop[7:]:
        drop = (*range(7), lead_coord)

    # Filter known discs gracefully for partial MAA setups
    known_discs = getattr(rules, "discs", None)
    if known_discs is not None:
        valid_discs = tuple(d for d in main_disc_ids if d in known_discs)
    else:
        valid_discs = main_disc_ids

    concerto_groups = extract_concerto_tables(rules, valid_discs) if valid_discs else ()
    needed = {ni for lvl_reqs in concerto_groups for req in lvl_reqs for ni, _ in req}
    pool_D = tuple(drop)
    pool_C = tuple(c for c in pool_D if c in needed)
    pool_N = tuple(c for c in pool_D if c not in needed)

    # Flatten concerto tables + tier scores
    g_count = len(concerto_groups)
    g_offsets = [0]
    t_offsets = [0]
    r_ni = []
    r_cnt = []
    t_scores = []
    for disc_id in valid_discs:
        for gid in rules.discs[int(disc_id)]["secondary_group_ids"]:
            rows = sorted(rules.secondary_by_group[int(gid)], key=lambda r: int(r["level"]))
            for row in rows:
                if int(row["level"]) <= 0:
                    continue
                for nid, cnt in row["need"].items():
                    if int(cnt) > 0:
                        r_ni.append(int(NOTE_INDEX[int(nid)]))
                        r_cnt.append(int(cnt))
                t_offsets.append(len(r_ni))
                t_scores.append(int(row.get("score", 0)))
            g_offsets.append(len(t_offsets) - 1)

    return {
        "pool_D": np.asarray(pool_D, dtype=np.int32),
        "pool_C": np.asarray(pool_C, dtype=np.int32),
        "pool_N": np.asarray(pool_N, dtype=np.int32),
        "drop_ids": tuple(90011 + c for c in pool_D),
        "preferred_ids": tuple(90011 + c for c in pool_C),
        "g_count": g_count,
        "group_tier_offsets": np.asarray(g_offsets, dtype=np.int32),
        "tier_req_offsets": np.asarray(t_offsets, dtype=np.int32),
        "req_note_idx": np.asarray(r_ni if r_ni else [0], dtype=np.int32),
        "req_cnt": np.asarray(r_cnt if r_cnt else [0], dtype=np.int32),
        "tier_scores": np.asarray(t_scores if t_scores else [0], dtype=np.int32),
    }


def _pack_objective_config(cfg: TieredObjectiveConfig | None, *, enforce_score_gate: bool = False) -> ObjectiveConfigC:
    c = cfg if cfg is not None else DEFAULT_UNIVERSAL_OBJECTIVE
    out = ObjectiveConfigC()
    out.w_must6_level = float(c.w_must6_level)
    out.penalty_must6_unacquired = float(c.penalty_must6_unacquired)
    out.bonus_all_must6 = float(c.bonus_all_must6)
    out.w_concerto_lv1 = float(c.w_concerto_lv1)
    out.bonus_all_concerto_lv1 = float(c.bonus_all_concerto_lv1)
    out.bonus_graduated = float(c.bonus_graduated)
    out.w_secondary_level = float(c.w_secondary_level)
    out.w_concerto_extra_level = float(c.w_concerto_extra_level)
    out.w_extra_potential = float(c.w_extra_potential)
    out.w_note_total = float(c.w_note_total)
    if c.concerto_extra_weights is not None:
        out.has_group_extra_weights = 1
        for i, w in enumerate(c.concerto_extra_weights[:16]):
            out.group_extra_weights[i] = float(w)
    else:
        out.has_group_extra_weights = 0
    pref = tuple(int(x) for x in (c.preferred_note_indices or ()))
    out.n_preferred_notes = min(13, len(pref))
    for i in range(out.n_preferred_notes):
        out.preferred_note_indices[i] = pref[i]
    out.w_preferred_note = float(c.w_preferred_note)
    out.w_smooth_must6_progress = float(c.w_smooth_must6_progress)
    out.w_smooth_unlock_ratio = float(c.w_smooth_unlock_ratio)
    out.bonus_all_must6_unlocked = float(c.bonus_all_must6_unlocked)
    out.enforce_score_gate = 1 if enforce_score_gate else 0
    return out


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _pack_belief_21(rows: Sequence, dst_arr) -> None:
    for i in range(BELIEF_DIM):
        dst_arr[i] = 0.0
    total = 0.0
    for row in rows:
        g, f, p = int(row[0]), int(row[1]), float(row[2])
        idx = 20 if g >= 5 else (g * 4 + f)
        if 0 <= idx < BELIEF_DIM and p > 0.0:
            dst_arr[idx] += p
            total += p
    if total <= 0.0:
        dst_arr[0] = 1.0
    else:
        for i in range(BELIEF_DIM):
            dst_arr[i] /= total


def pack_public_snapshot(public_state_snapshot: Any) -> tuple[PublicSnapshotC, Any, tuple | None]:
    """严格只从公开可观测量提取 `PublicSnapshotC`，绝不访问 `_latent`/`_note_latent`/`_rng`/`_note_rng`。

    支持输入：
    - `JointRoot`（仿真公开状态）；
    - `SimpleNamespace`（如 `MAA` `make_joint_state_view` 视图）；
    - `dict`（含 `core`, `notes`, `setup`, 可选 `full_stock`/`goods`/`visible_items`/`event_disabled`/`note_history`）。
    """
    # Zero-leakage firewall: reject episode controllers that hold private truth!
    if hasattr(public_state_snapshot, "_latent") or hasattr(public_state_snapshot, "_note_latent"):
        raise TypeError(
            "Zero-leakage violation: pass public state snapshot (e.g. ep.state / dict / view), "
            "NOT an Episode object containing private _latent/_note_latent/_rng!"
        )

    core = _get_field(public_state_snapshot, "core")
    if core is None:
        raise ValueError("public_state_snapshot must provide a 'core' PublicState field")

    snap = PublicSnapshotC()
    phase_str = str(_get_field(core, "phase", "ADVANCE"))
    snap.phase = PHASE_TO_ID[phase_str]
    snap.node = int(_get_field(core, "node", 1))
    snap.floor = int(_get_field(core, "floor", 0))
    snap.shopOrdinal = int(_get_field(core, "shopOrdinal", 0))
    ret_str = str(_get_field(core, "shopReturnPhase", "ADVANCE"))
    # G2 normalization: F20 shop 4 returns to END even if MAA observation.py left ADVANCE
    if snap.shopOrdinal == 4 and snap.phase in (PHASE_TO_ID["SHOP"], PHASE_TO_ID["SHOP_UNSEEN"]):
        ret_str = "END"
    snap.shopReturnPhase = RETURN_TO_ID[ret_str]
    snap.coins = int(_get_field(core, "coins", 400))
    snap.freeEnhance = 1 if _get_field(core, "freeEnhance", True) else 0
    snap.paidIndex = int(_get_field(core, "paidIndex", 0))
    snap.restocks = int(_get_field(core, "restocks", 2))
    snap.firstInitial = 1 if _get_field(core, "firstInitial", False) else 0
    snap.P = 1 if _get_field(core, "P", False) else 0
    snap.Q = 1 if _get_field(core, "Q", False) else 0
    snap.h = int(_get_field(core, "h", 0))
    snap.cap = int(_get_field(core, "cap", 0))
    snap.k = int(_get_field(core, "k", 0))
    snap.eventId = int(_get_field(core, "eventId", 0))

    src = _get_field(core, "source", None)
    if src is not None:
        snap.has_source = 1
        snap.src_rarity = RARITY_TO_ID[str(_get_field(src, "rarity", "regular"))]
        snap.src_roleMode = MODE_TO_ID[str(_get_field(src, "roleMode", "any"))]
        snap.src_boundRole = int(_get_field(src, "boundRole", 0))
        snap.src_returnPhase = RETURN_TO_ID[str(_get_field(src, "returnPhase", "ADVANCE"))]
        snap.src_rerollAllowed = 1 if _get_field(src, "rerollAllowed", True) else 0
    else:
        snap.has_source = 0

    H = _get_field(core, "H", ()) or ()
    snap.h_count = min(MAX_H_ROWS, len(H))
    for i in range(snap.h_count):
        r = H[i]
        off = i * 5
        for j in range(5):
            snap.h_rows[off + j] = int(r[j])

    pools = _get_field(core, "pools", ((), (), (), (), (), ()))
    for pi in range(6):
        p = pools[pi]
        snap.pool_lens[pi] = len(p)
        for j, t in enumerate(p):
            snap.pools[pi * 9 + j] = int(t)

    stock = _get_field(core, "stock", ((0, 0, 0), (0, 0, 0)))
    snap.stock[0] = int(stock[0][0])
    snap.stock[1] = int(stock[0][1])
    snap.stock[2] = int(stock[0][2])
    snap.stock[3] = int(stock[1][0])
    snap.stock[4] = int(stock[1][1])
    snap.stock[5] = int(stock[1][2])

    offer = _get_field(core, "offer", ()) or ()
    snap.offer_count = min(MAX_OFFERS, len(offer))
    for i in range(snap.offer_count):
        c = offer[i]
        off = i * 7
        for j in range(7):
            snap.offer_rows[off + j] = int(c[j])

    seen_mask = 0
    for ev in (_get_field(core, "seen", ()) or ()):
        ev_i = int(ev)
        if 101 <= ev_i <= 128:
            seen_mask |= (1 << (ev_i - 101))
    snap.seen_mask = seen_mask

    ev_opts = _get_field(core, "eventOptions", ()) or ()
    snap.ev_opt_count = min(MAX_EV_OPTS, len(ev_opts))
    for i in range(snap.ev_opt_count):
        snap.ev_options[i] = int(ev_opts[i])

    _pack_belief_21(_get_field(core, "eBel", ((0, 0, 1.0),)), snap.eBel)
    _pack_belief_21(_get_field(core, "cBel", ((0, 0, 1.0),)), snap.cBel)

    notes = _get_field(public_state_snapshot, "notes", (0,) * 13)
    for j in range(13):
        snap.notes[j] = int(notes[j])

    # Goods: prefer full_stock (preserves purchased flags & exact sids), else goods
    raw_goods = _get_field(public_state_snapshot, "full_stock", None)
    if raw_goods is None:
        raw_goods = _get_field(public_state_snapshot, "goods", ()) or ()
    snap.goods_count = min(MAX_GOODS, len(raw_goods))
    for i in range(snap.goods_count):
        g = raw_goods[i]
        off = i * 10
        g_type = str(_get_field(g, "type", "drink"))
        is_note = 1 if g_type == "note" else 0
        role = int(_get_field(g, "role", 0))
        if not is_note and role == 0:
            role = 2 if g_type == "specified_drink" else 1
        purchased = bool(_get_field(g, "purchased", _get_field(g, "bought", False)))
        snap.goods_rows[off + 0] = int(_get_field(g, "sid", i))
        snap.goods_rows[off + 1] = is_note
        snap.goods_rows[off + 2] = int(_get_field(g, "note_id", 0))
        snap.goods_rows[off + 3] = int(_get_field(g, "quantity", 1))
        snap.goods_rows[off + 4] = int(_get_field(g, "base_price", _get_field(g, "price", 0)))
        snap.goods_rows[off + 5] = int(_get_field(g, "price", 0))
        snap.goods_rows[off + 6] = role
        snap.goods_rows[off + 7] = int(_get_field(g, "generation", 0))
        snap.goods_rows[off + 8] = CAUSE_TO_ID.get(str(_get_field(g, "cause", "")), 0)
        snap.goods_rows[off + 9] = 1 if purchased else 0

    snap.shelf_generation = int(_get_field(public_state_snapshot, "shelf_generation", 0))
    snap.shelf_cause = CAUSE_TO_ID.get(str(_get_field(public_state_snapshot, "shelf_cause", "")), 0)

    ev_dis = _get_field(public_state_snapshot, "event_disabled", ()) or ()
    snap.ev_disabled_count = min(MAX_EV_OPTS, len(ev_dis))
    for i in range(snap.ev_disabled_count):
        snap.ev_disabled[i] = int(ev_dis[i])

    ev_cnt = _get_field(public_state_snapshot, "event_option_cnt", None)
    snap.event_option_cnt = -1 if ev_cnt is None else int(ev_cnt)
    snap.steps = int(_get_field(public_state_snapshot, "steps", 0))

    setup = _get_field(public_state_snapshot, "setup", None)
    note_history = _get_field(public_state_snapshot, "note_history", None)
    if note_history is not None:
        note_history = tuple(note_history)
    return snap, setup, note_history


# Incremental LRU cache for PublicNoteBelief so sequential search steps pay ~0.2ms instead of recomputing
_BELIEF_CACHE_LOCK = threading.Lock()
_BELIEF_CACHE: OrderedDict[tuple, Any] = OrderedDict()


def _resolve_public_note_belief(drop_ids: tuple[int, ...], preferred_ids: tuple[int, ...], note_history: tuple):
    ensure_trainer_on_path()
    from stella.joint_current.note_belief import PublicNoteBelief

    key_hist = tuple(
        (
            str(_get_field(item, "source")),
            int(_get_field(item, "floor", 0)),
            tuple(int(x) for x in _get_field(item, "delta")),
            bool(_get_field(item, "opening_included", False)),
        )
        for item in note_history
    )
    full_key = (drop_ids, preferred_ids, key_hist)
    with _BELIEF_CACHE_LOCK:
        hit = _BELIEF_CACHE.get(full_key)
        if hit is not None:
            _BELIEF_CACHE.move_to_end(full_key)
            return hit
        # Incremental prefix hit check (longest prefix in cache)
        prefix_belief = None
        prefix_len = 0
        for plen in range(len(key_hist) - 1, 0, -1):
            pk = (drop_ids, preferred_ids, key_hist[:plen])
            pb = _BELIEF_CACHE.get(pk)
            if pb is not None:
                prefix_belief = pb
                prefix_len = plen
                break

    if prefix_belief is None:
        belief = PublicNoteBelief.initial(drop_ids, preferred_ids)
    else:
        belief = prefix_belief

    for src, fl, delta, op_inc in key_hist[prefix_len:]:
        belief = belief.observe(source=src, floor=fl, delta=delta, opening_included=op_inc)

    with _BELIEF_CACHE_LOCK:
        _BELIEF_CACHE[full_key] = belief
        if len(_BELIEF_CACHE) > 256:
            _BELIEF_CACHE.popitem(last=False)
    return belief


def _pack_belief_candidates(belief: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tbl = belief.candidate_table()
    vals = tbl["values"]
    weights = tbl["weights"]
    proc = tbl["processed_floors"]
    cand_arr = np.asarray(vals, dtype=np.int32)
    if cand_arr.ndim == 1:
        cand_arr = cand_arr.reshape(-1, NOTE_CAND_STRIDE)
    cand_arr = np.ascontiguousarray(cand_arr)
    w_arr = np.ascontiguousarray(np.asarray(weights, dtype=np.float64))
    p_arr = np.ascontiguousarray(np.asarray(proc, dtype=np.int32))
    return cand_arr, w_arr, p_arr


# ============================================================================
# Public Python API: NativeBatchSim
# ============================================================================

class NativeBatchSim:
    """C++17 全塔批量仿真器句柄（支持零拷贝批量编码、锁步推演、CRN 克隆与终局精算）。"""

    def __init__(self, handle: int, lib: ctypes.CDLL, batch_size: int) -> None:
        self._handle = int(handle)
        self._lib = lib
        self._batch_size = int(batch_size)
        # Reusable scratch buffers for zero-allocation hot loops
        self._buf_active = np.empty(self._batch_size, dtype=np.int32)
        self._buf_done = np.empty(self._batch_size, dtype=np.uint8)
        self._buf_evals = (TerminalEvalC * self._batch_size)()

    @classmethod
    def create_episodes(
        cls,
        pools: Sequence[Sequence[int]],
        setup: Any,
        rules: Any,
        seeds: Sequence[int],
        *,
        objective_cfg: TieredObjectiveConfig | None = None,
        budget: ModifierBudget = ModifierBudget(5, 15),
        enforce_score_gate: bool = False,
        strict_live_events: bool = True,
        allow_buy_note: bool = True,
    ) -> "NativeBatchSim":
        """创建 `B = len(seeds)` 局全新全塔对局（与 `make_fast_joint_episode` 100% 逐比特一致）。"""
        lib = _require_lib()
        batch_size = len(seeds)
        if batch_size <= 0:
            raise ValueError("seeds must be non-empty")

        flat_pools = [int(v) for row in pools for v in row]
        if len(flat_pools) != 36:
            raise ValueError(f"Expected 36 pool targets, got {len(flat_pools)}")
        pools_arr = np.ascontiguousarray(np.asarray(flat_pools, dtype=np.int32))

        init_notes = _get_field(setup, "initial_notes", None)
        if init_notes is None:
            supply = rules.auxiliary_supply(setup)
        else:
            supply = init_notes
        supply_arr = np.ascontiguousarray(np.asarray([int(x) for x in supply], dtype=np.int32))
        if supply_arr.shape != (13,):
            raise ValueError(f"Expected 13 initial supply notes, got {supply_arr.shape}")

        packed = _extract_setup_pools_and_concerto(setup, rules)
        obj_c = _pack_objective_config(objective_cfg, enforce_score_gate=enforce_score_gate)

        core_seeds = np.ascontiguousarray(np.asarray([int(s) & 0xFFFFFFFFFFFFFFFF for s in seeds], dtype=np.uint64))
        note_seeds = np.ascontiguousarray(np.asarray([_canonical_note_seed(int(s)) for s in seeds], dtype=np.uint64))

        p_D = packed["pool_D"]
        p_C = packed["pool_C"]
        p_N = packed["pool_N"]
        handle = lib.stella_sim_create_episodes(
            batch_size,
            pools_arr.ctypes.data_as(_C_INT32_P),
            supply_arr.ctypes.data_as(_C_INT32_P),
            len(p_D), p_D.ctypes.data_as(_C_INT32_P) if len(p_D) else None,
            len(p_C), p_C.ctypes.data_as(_C_INT32_P) if len(p_C) else None,
            len(p_N), p_N.ctypes.data_as(_C_INT32_P) if len(p_N) else None,
            packed["g_count"],
            packed["group_tier_offsets"].ctypes.data_as(_C_INT32_P),
            packed["tier_req_offsets"].ctypes.data_as(_C_INT32_P),
            packed["req_note_idx"].ctypes.data_as(_C_INT32_P),
            packed["req_cnt"].ctypes.data_as(_C_INT32_P),
            packed["tier_scores"].ctypes.data_as(_C_INT32_P),
            ctypes.byref(obj_c),
            int(budget.pot_budget),
            int(budget.note_budget),
            core_seeds.ctypes.data_as(_C_UINT64_P),
            note_seeds.ctypes.data_as(_C_UINT64_P),
        )
        if not handle:
            raise RuntimeError("stella_sim_create_episodes returned NULL")
        if not strict_live_events:
            rc = lib.stella_sim_set_strict_live_events(ctypes.c_void_p(handle), 0)
            if rc != 0:
                lib.stella_sim_destroy(ctypes.c_void_p(handle))
                raise RuntimeError(f"stella_sim_set_strict_live_events(0) failed (rc={rc})")
        if not allow_buy_note:
            if not hasattr(lib, "stella_sim_set_allow_buy_note"):
                lib.stella_sim_destroy(ctypes.c_void_p(handle))
                raise RuntimeError("stella_sim_set_allow_buy_note unavailable in native library")
            rc = lib.stella_sim_set_allow_buy_note(ctypes.c_void_p(handle), 0)
            if rc != 0:
                lib.stella_sim_destroy(ctypes.c_void_p(handle))
                raise RuntimeError(f"stella_sim_set_allow_buy_note(0) failed (rc={rc})")
        return cls(handle, lib, batch_size)

    @classmethod
    def spawn_from_public_state(
        cls,
        public_state_snapshot: Any,
        preset_spec: Any,
        rules_table: Any,
        objective_cfg: TieredObjectiveConfig | None,
        budget: ModifierBudget,
        num_particles: int,
        crn_seed: int,
        *,
        belief: Any = None,
        enforce_score_gate: bool = False,
        strict_live_events: bool = True,
        allow_buy_note: bool = True,
    ) -> "NativeBatchSim":
        """严格仅从公开可观测快照生成 `num_particles` 条独立轨迹（零隐藏状态/RNG 泄漏）。

        - `public_state_snapshot`: `JointRoot` / `make_joint_state_view` / dict（严禁传 Episode 对象）
        - `preset_spec`: 可选预设或 `setup` 兜底（当 snapshot.setup 缺失时补充 tower/main_disc_ids/lead_element）
        - `rules_table`: `NoteRules` / `CurrentNoteRules` / `MaaNoteRules`
        - `objective_cfg`: `TieredObjectiveConfig`（None 默认 `DEFAULT_UNIVERSAL_OBJECTIVE`）
        - `budget`: `ModifierBudget`
        - `num_particles`: CRN 粒子数 `M >= 1`
        - `crn_seed`: 确定性粒子与未来随机流根种子（与原局 RNG 完全独立）
        - `belief`: 可选预计算 `PublicNoteBelief`；未传且 `note_history` 非空时自动增量计算精确后验；
          若 `note_history` 缺失/为空（极简实机 MAA 快照），自动在 C++ 中按 `core.node` 推进先验对齐楼层与惊喜上限。
        """
        if num_particles <= 0:
            raise ValueError("num_particles must be >= 1")
        lib = _require_lib()

        snap, setup, note_history = pack_public_snapshot(public_state_snapshot)
        if setup is None:
            setup = preset_spec
        if setup is None:
            raise ValueError("Either public_state_snapshot.setup or preset_spec must be provided")

        packed = _extract_setup_pools_and_concerto(setup, rules_table)
        obj_c = _pack_objective_config(objective_cfg, enforce_score_gate=enforce_score_gate)

        # Resolve exact public note belief if available (strictly from public history ONLY)
        n_cand = 0
        cand_arr = None
        w_arr = None
        proc_arr = None
        if belief is not None:
            cand_arr, w_arr, proc_arr = _pack_belief_candidates(belief)
            n_cand = len(w_arr)
        elif note_history:
            resolved_belief = _resolve_public_note_belief(
                packed["drop_ids"], packed["preferred_ids"], note_history
            )
            cand_arr, w_arr, proc_arr = _pack_belief_candidates(resolved_belief)
            n_cand = len(w_arr)

        p_D = packed["pool_D"]
        p_C = packed["pool_C"]
        p_N = packed["pool_N"]
        handle = lib.stella_sim_spawn_from_public(
            ctypes.byref(snap),
            len(p_D), p_D.ctypes.data_as(_C_INT32_P) if len(p_D) else None,
            len(p_C), p_C.ctypes.data_as(_C_INT32_P) if len(p_C) else None,
            len(p_N), p_N.ctypes.data_as(_C_INT32_P) if len(p_N) else None,
            packed["g_count"],
            packed["group_tier_offsets"].ctypes.data_as(_C_INT32_P),
            packed["tier_req_offsets"].ctypes.data_as(_C_INT32_P),
            packed["req_note_idx"].ctypes.data_as(_C_INT32_P),
            packed["req_cnt"].ctypes.data_as(_C_INT32_P),
            packed["tier_scores"].ctypes.data_as(_C_INT32_P),
            ctypes.byref(obj_c),
            int(budget.pot_budget),
            int(budget.note_budget),
            n_cand,
            cand_arr.ctypes.data_as(_C_INT32_P) if n_cand > 0 else None,
            w_arr.ctypes.data_as(_C_DOUBLE_P) if n_cand > 0 else None,
            len(proc_arr) if proc_arr is not None else 0,
            proc_arr.ctypes.data_as(_C_INT32_P) if (proc_arr is not None and len(proc_arr) > 0) else None,
            int(num_particles),
            ctypes.c_uint64(int(crn_seed) & 0xFFFFFFFFFFFFFFFF),
        )
        if not handle:
            raise RuntimeError("stella_sim_spawn_from_public returned NULL")
        if not strict_live_events:
            rc = lib.stella_sim_set_strict_live_events(ctypes.c_void_p(handle), 0)
            if rc != 0:
                lib.stella_sim_destroy(ctypes.c_void_p(handle))
                raise RuntimeError(f"stella_sim_set_strict_live_events(0) failed (rc={rc})")
        if not allow_buy_note:
            if not hasattr(lib, "stella_sim_set_allow_buy_note"):
                lib.stella_sim_destroy(ctypes.c_void_p(handle))
                raise RuntimeError("stella_sim_set_allow_buy_note unavailable in native library")
            rc = lib.stella_sim_set_allow_buy_note(ctypes.c_void_p(handle), 0)
            if rc != 0:
                lib.stella_sim_destroy(ctypes.c_void_p(handle))
                raise RuntimeError(f"stella_sim_set_allow_buy_note(0) failed (rc={rc})")
        return cls(handle, lib, int(num_particles))

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def closed(self) -> bool:
        return self._handle == 0

    def _ensure_open(self) -> None:
        if self._handle == 0:
            raise RuntimeError("NativeBatchSim handle has been closed")

    def close(self) -> None:
        if self._handle != 0:
            self._lib.stella_sim_destroy(ctypes.c_void_p(self._handle))
            self._handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "NativeBatchSim":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def set_strict_live_events(self, enabled: bool) -> None:
        """动态切换本批环境的 CN 2.0.0 实机事件 `SKIP_EVENT` 过滤开关，并立即重算合法动作。"""
        self._ensure_open()
        rc = self._lib.stella_sim_set_strict_live_events(
            ctypes.c_void_p(self._handle), 1 if enabled else 0
        )
        if rc != 0:
            raise RuntimeError(f"stella_sim_set_strict_live_events failed (rc={rc})")

    def set_allow_buy_note(self, enabled: bool) -> None:
        """动态切换本批环境的商店 `BUY_NOTE` 音符购买合法动作开关，并立即重算合法动作。"""
        self._ensure_open()
        if not hasattr(self._lib, "stella_sim_set_allow_buy_note"):
            raise RuntimeError("stella_sim_set_allow_buy_note unavailable in native library")
        rc = self._lib.stella_sim_set_allow_buy_note(
            ctypes.c_void_p(self._handle), 1 if enabled else 0
        )
        if rc != 0:
            raise RuntimeError(f"stella_sim_set_allow_buy_note failed (rc={rc})")

    def clone_batch(self, k_copies: int = 1) -> "NativeBatchSim":
        """CRN 克隆：返回大小为 `k_copies * B` 的新批量句柄，第 `c` 份第 `m` 粒子位于 `c * B + m` 且共享完全一致的隐状态与双 RNG。"""
        self._ensure_open()
        k = int(k_copies)
        if k <= 0:
            raise ValueError("k_copies must be >= 1")
        h2 = self._lib.stella_sim_clone_batch(ctypes.c_void_p(self._handle), k)
        if not h2:
            raise RuntimeError("stella_sim_clone_batch returned NULL")
        return NativeBatchSim(h2, self._lib, self._batch_size * k)

    def clone_indices(self, indices: Sequence[int] | np.ndarray) -> "NativeBatchSim":
        """按索引列表精选/复制克隆（用于 Successive Halving 等多阶段筛选）。"""
        self._ensure_open()
        idx_arr = np.ascontiguousarray(np.asarray(indices, dtype=np.int32).reshape(-1))
        if len(idx_arr) == 0:
            raise ValueError("indices must be non-empty")
        h2 = self._lib.stella_sim_clone_indices(
            ctypes.c_void_p(self._handle),
            len(idx_arr),
            idx_arr.ctypes.data_as(_C_INT32_P),
        )
        if not h2:
            raise RuntimeError("stella_sim_clone_indices returned NULL")
        return NativeBatchSim(h2, self._lib, len(idx_arr))

    def active_indices(self) -> np.ndarray:
        """返回当前未结束 (`phase != END`) 的环境下标 `int32[B_act]`。"""
        self._ensure_open()
        n_act = self._lib.stella_sim_get_active(
            ctypes.c_void_p(self._handle),
            self._buf_active.ctypes.data_as(_C_INT32_P),
            self._buf_done.ctypes.data_as(_C_UINT8_P),
        )
        return self._buf_active[:n_act].copy()

    def done_mask(self) -> np.ndarray:
        """返回全部 `B` 条环境的终局掩码 `bool[B]`。"""
        self._ensure_open()
        self._lib.stella_sim_get_active(
            ctypes.c_void_p(self._handle),
            None,
            self._buf_done.ctypes.data_as(_C_UINT8_P),
        )
        return self._buf_done.astype(bool, copy=True)

    def status(self) -> dict[str, np.ndarray]:
        """批量查询所有 `B` 条环境的轻量标量状态。"""
        self._ensure_open()
        B = self._batch_size
        phases = np.empty(B, dtype=np.int32)
        floors = np.empty(B, dtype=np.int32)
        coins = np.empty(B, dtype=np.int32)
        steps = np.empty(B, dtype=np.int32)
        act_counts = np.empty(B, dtype=np.int32)
        pure_counts = np.empty(B, dtype=np.int32)
        self._lib.stella_sim_get_status(
            ctypes.c_void_p(self._handle),
            phases.ctypes.data_as(_C_INT32_P),
            floors.ctypes.data_as(_C_INT32_P),
            coins.ctypes.data_as(_C_INT32_P),
            steps.ctypes.data_as(_C_INT32_P),
            act_counts.ctypes.data_as(_C_INT32_P),
            pure_counts.ctypes.data_as(_C_INT32_P),
        )
        return {
            "phases": phases,
            "floors": floors,
            "coins": coins,
            "steps": steps,
            "act_counts": act_counts,
            "pure_counts": pure_counts,
        }

    def batch_encode_menus(
        self,
        active_indices: Sequence[int] | np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """单次 C++ 融合编码全部活跃菜单，直接产出连续 NumPy 张量包供 `BatchedNumpyPolicy.predict_batch` 使用。

        返回字典：
        - `active_indices`: `int32[B_act]`
        - `cond_state`: `float32[B_act, 160]`
        - `cond_actions`: `float32[total_A, 80]`
        - `pure_rows`: `float32[total_P, 958]`
        - `joint_to_pure`: `int64[total_A]`
        - `act_offsets`: `int32[B_act + 1]`
        - `pure_offsets`: `int32[B_act + 1]`
        """
        self._ensure_open()
        if active_indices is None:
            n_act = self._lib.stella_sim_get_active(
                ctypes.c_void_p(self._handle),
                self._buf_active.ctypes.data_as(_C_INT32_P),
                None,
            )
            act_idx = np.ascontiguousarray(self._buf_active[:n_act].copy())
        else:
            act_idx = np.ascontiguousarray(np.asarray(active_indices, dtype=np.int32).reshape(-1))
            n_act = len(act_idx)

        if n_act == 0:
            return {
                "active_indices": np.empty(0, dtype=np.int32),
                "cond_state": np.empty((0, COND_STATE_DIM), dtype=np.float32),
                "cond_actions": np.empty((0, COND_ACTION_DIM), dtype=np.float32),
                "pure_rows": np.empty((0, PURE_FEATURE_DIM), dtype=np.float32),
                "joint_to_pure": np.empty(0, dtype=np.int64),
                "act_offsets": np.zeros(1, dtype=np.int32),
                "pure_offsets": np.zeros(1, dtype=np.int32),
            }

        tot_a = ctypes.c_int32(0)
        tot_p = ctypes.c_int32(0)
        self._lib.stella_sim_measure_encode(
            ctypes.c_void_p(self._handle),
            n_act,
            act_idx.ctypes.data_as(_C_INT32_P),
            ctypes.byref(tot_a),
            ctypes.byref(tot_p),
        )
        na = int(tot_a.value)
        np_rows = int(tot_p.value)

        cond_state = np.empty((n_act, COND_STATE_DIM), dtype=np.float32)
        cond_actions = np.empty((na, COND_ACTION_DIM), dtype=np.float32)
        pure_rows = np.empty((np_rows, PURE_FEATURE_DIM), dtype=np.float32)
        joint_to_pure = np.empty(na, dtype=np.int64)
        act_offsets = np.empty(n_act + 1, dtype=np.int32)
        pure_offsets = np.empty(n_act + 1, dtype=np.int32)

        self._lib.stella_sim_batch_encode_menus(
            ctypes.c_void_p(self._handle),
            n_act,
            act_idx.ctypes.data_as(_C_INT32_P),
            cond_state.ctypes.data_as(_C_FLOAT_P),
            cond_actions.ctypes.data_as(_C_FLOAT_P) if na > 0 else None,
            pure_rows.ctypes.data_as(_C_FLOAT_P) if np_rows > 0 else None,
            joint_to_pure.ctypes.data_as(_C_INT64_P) if na > 0 else None,
            act_offsets.ctypes.data_as(_C_INT32_P),
            pure_offsets.ctypes.data_as(_C_INT32_P),
        )
        return {
            "active_indices": act_idx,
            "cond_state": cond_state,
            "cond_actions": cond_actions,
            "pure_rows": pure_rows,
            "joint_to_pure": joint_to_pure,
            "act_offsets": act_offsets,
            "pure_offsets": pure_offsets,
        }

    def batch_step(
        self,
        chosen_action_indices: Sequence[int] | np.ndarray,
        active_indices: Sequence[int] | np.ndarray | None = None,
    ) -> np.ndarray:
        """锁步推演全部指定活跃环境至下一决策点或 END，返回全批量 `done_mask: bool[B]`。"""
        self._ensure_open()
        chosen = np.ascontiguousarray(np.asarray(chosen_action_indices, dtype=np.int32).reshape(-1))
        if active_indices is None:
            if len(chosen) == self._batch_size:
                act_idx = np.arange(self._batch_size, dtype=np.int32)
            else:
                n_act = self._lib.stella_sim_get_active(
                    ctypes.c_void_p(self._handle),
                    self._buf_active.ctypes.data_as(_C_INT32_P),
                    None,
                )
                act_idx = np.ascontiguousarray(self._buf_active[:n_act])
        else:
            act_idx = np.ascontiguousarray(np.asarray(active_indices, dtype=np.int32).reshape(-1))

        if len(act_idx) != len(chosen):
            raise ValueError(f"active_indices length ({len(act_idx)}) != chosen_action_indices length ({len(chosen)})")

        rc = self._lib.stella_sim_batch_step(
            ctypes.c_void_p(self._handle),
            len(act_idx),
            act_idx.ctypes.data_as(_C_INT32_P) if len(act_idx) else None,
            chosen.ctypes.data_as(_C_INT32_P) if len(chosen) else None,
            self._buf_done.ctypes.data_as(_C_UINT8_P),
        )
        if rc == -2:
            raise RuntimeError("stella_sim_batch_step aborted: native simulation runtime error (draw pool < 3 exhausted)")
        if rc < 0:
            raise ValueError("stella_sim_batch_step failed: invalid env index or out-of-range action index")
        return self._buf_done.astype(bool, copy=True)

    def batch_terminal_eval(
        self,
        indices: Sequence[int] | np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """在 C++17 中批量执行精确臻藏+万籁最优修补与分层奖励计算。"""
        self._ensure_open()
        if indices is None:
            n = self._batch_size
            idx_ptr = None
            n_arg = 0
            out_arr = self._buf_evals
        else:
            idx_np = np.ascontiguousarray(np.asarray(indices, dtype=np.int32).reshape(-1))
            n = len(idx_np)
            idx_ptr = idx_np.ctypes.data_as(_C_INT32_P) if n > 0 else None
            n_arg = n
            out_arr = (TerminalEvalC * max(1, n))()

        if n > 0:
            self._lib.stella_sim_batch_terminal_eval(
                ctypes.c_void_p(self._handle),
                n_arg,
                idx_ptr,
                out_arr,
            )
        return _unpack_terminal_evals(out_arr, n)

    def rollout_to_end_fused(
        self,
        nn_model: "NativeNNModel",
        *,
        max_steps: int = 0,
        deadline_ms: float = 0.0,
        num_threads: int = 2,
        return_leaf_val: bool = False,
    ) -> dict[str, Any]:
        """纯 C++17 融合滚演闭环（encode -> AVX2/F16C/scalar NN -> argmax -> step -> 终局/叶估值，零 Python 跨步开销）。

        参数：
        - `nn_model`: 已加载的 `NativeNNModel`
        - `max_steps`: 最大决策步数（`<= 0` 表示滚演至全批 `END`）
        - `deadline_ms`: 墙钟超时预算（毫秒，`<= 0.0` 表示不限时）；内置自适应步耗时 EMA 保护
        - `num_threads`: 本次滚演 OpenMP 线程数（调用结束后自动恢复原值）
        - `return_leaf_val`: 截断/超时时对未结束环境执行 `predict_state_value_batch` 返回 `leaf_v_state`/`leaf_p_grad`/`leaf_state_probs`

        返回字典：
        - `done_mask`: `bool[B]`
        - `terminal_eval`: `dict[str, np.ndarray]`（与 `batch_terminal_eval` 同结构；`done_mask=True` 位置为精确终局值）
        - `leaf_v_state`: `float32[B] | None`（仅 `return_leaf_val=True` 返回，未结束环境为 `V(s)`，已结束为 `NaN`）
        - `leaf_p_grad`: `float32[B] | None`（仅 `return_leaf_val=True` 返回，未结束环境为 `P_grad`，已结束为 `NaN`）
        - `leaf_state_probs`: `float32[B, 3] | None`（仅 `return_leaf_val=True` 返回，`[P_grad, P_must6, P_conc1]`）
        - `steps_run`, `nn_forwards`, `trivial_steps`, `timed_out`, `completed_envs`, `elapsed_ms`
        """
        self._ensure_open()
        nn_model._ensure_open()
        B = self._batch_size
        done_u8 = self._buf_done
        eval_arr = self._buf_evals
        leaf_v = np.empty(B, dtype=np.float32) if return_leaf_val else None
        leaf_sp = np.empty((B, 3), dtype=np.float32) if return_leaf_val else None
        summary = RolloutSummaryC()

        rc = self._lib.stella_sim_rollout_to_end_fused(
            ctypes.c_void_p(self._handle),
            ctypes.c_void_p(nn_model._handle),
            int(max_steps),
            float(deadline_ms),
            int(num_threads),
            1 if return_leaf_val else 0,
            done_u8.ctypes.data_as(_C_UINT8_P) if B > 0 else None,
            eval_arr if B > 0 else None,
            leaf_v.ctypes.data_as(_C_FLOAT_P) if (leaf_v is not None and B > 0) else None,
            leaf_sp.ctypes.data_as(_C_FLOAT_P) if (leaf_sp is not None and B > 0) else None,
            ctypes.byref(summary),
        )
        if rc != 0:
            raise RuntimeError(f"stella_sim_rollout_to_end_fused failed (rc={rc})")

        return {
            "done_mask": done_u8.astype(bool, copy=True),
            "terminal_eval": _unpack_terminal_evals(eval_arr, B),
            "leaf_v_state": leaf_v,
            "leaf_p_grad": leaf_sp[:, 0].copy() if leaf_sp is not None else None,
            "leaf_state_probs": leaf_sp,
            "steps_run": int(summary.steps_executed),
            "nn_forwards": int(summary.nn_forwards),
            "trivial_steps": int(summary.trivial_steps),
            "timed_out": bool(summary.timed_out),
            "completed_envs": int(summary.completed_envs),
            "elapsed_ms": float(summary.elapsed_ms),
        }

    def rollout_to_end_tiny_fused(
        self,
        tiny_nn_model: "NativeTinyNNModel",
        *,
        max_steps: int = 0,
        deadline_ms: float = 0.0,
        num_threads: int = 2,
        return_leaf_val: bool = False,
    ) -> dict[str, Any]:
        """纯 C++17 0.55M Tiny-Net 融合滚演闭环（encode -> AVX2/F16C/scalar TinyNN -> argmax -> step，零 Python 跨步开销）。"""
        self._ensure_open()
        tiny_nn_model._ensure_open()
        if not hasattr(self._lib, "stella_sim_rollout_to_end_tiny_fused"):
            raise NotImplementedError("Loaded stella_sim_native shared library does not export tiny fused rollout symbols")
        B = self._batch_size
        done_u8 = self._buf_done
        eval_arr = self._buf_evals
        want_leaf = bool(return_leaf_val and tiny_nn_model.has_aux_head)
        leaf_v = np.empty(B, dtype=np.float32) if want_leaf else None
        leaf_sp = np.empty((B, 3), dtype=np.float32) if want_leaf else None
        summary = RolloutSummaryC()

        rc = self._lib.stella_sim_rollout_to_end_tiny_fused(
            ctypes.c_void_p(self._handle),
            ctypes.c_void_p(tiny_nn_model._handle),
            int(max_steps),
            float(deadline_ms),
            int(num_threads),
            1 if want_leaf else 0,
            done_u8.ctypes.data_as(_C_UINT8_P) if B > 0 else None,
            eval_arr if B > 0 else None,
            leaf_v.ctypes.data_as(_C_FLOAT_P) if (leaf_v is not None and B > 0) else None,
            leaf_sp.ctypes.data_as(_C_FLOAT_P) if (leaf_sp is not None and B > 0) else None,
            ctypes.byref(summary),
        )
        if rc != 0:
            raise RuntimeError(f"stella_sim_rollout_to_end_tiny_fused failed (rc={rc})")

        return {
            "done_mask": done_u8.astype(bool, copy=True),
            "terminal_eval": _unpack_terminal_evals(eval_arr, B),
            "leaf_v_state": leaf_v,
            "leaf_p_grad": leaf_sp[:, 0].copy() if leaf_sp is not None else None,
            "leaf_state_probs": leaf_sp,
            "steps_run": int(summary.steps_executed),
            "nn_forwards": int(summary.nn_forwards),
            "trivial_steps": int(summary.trivial_steps),
            "timed_out": bool(summary.timed_out),
            "completed_envs": int(summary.completed_envs),
            "elapsed_ms": float(summary.elapsed_ms),
        }

    def inspect_env(self, env_idx: int = 0) -> dict[str, Any]:
        """读取单条环境的公开状态与当前合法动作（用于单测对拍与语义动作对齐）。"""
        self._ensure_open()
        ins = EnvInspectC()
        rc = self._lib.stella_sim_inspect_env(
            ctypes.c_void_p(self._handle), int(env_idx), ctypes.byref(ins)
        )
        if rc != 0:
            raise IndexError(f"env_idx {env_idx} out of range [0, {self._batch_size})")

        p = ins.pub
        H = tuple(tuple(int(p.h_rows[i * 5 + j]) for j in range(5)) for i in range(p.h_count))
        pools = tuple(tuple(int(p.pools[pi * 9 + j]) for j in range(p.pool_lens[pi])) for pi in range(6))
        stock = (
            (int(p.stock[0]), int(p.stock[1]), int(p.stock[2])),
            (int(p.stock[3]), int(p.stock[4]), int(p.stock[5])),
        )
        offer = tuple(tuple(int(p.offer_rows[i * 7 + j]) for j in range(7)) for i in range(p.offer_count))
        seen = tuple(101 + i for i in range(28) if (int(p.seen_mask) >> i) & 1)
        ev_options = tuple(int(p.ev_options[i]) for i in range(p.ev_opt_count))
        ev_disabled = tuple(int(p.ev_disabled[i]) for i in range(p.ev_disabled_count))
        notes = tuple(int(p.notes[j]) for j in range(13))

        goods = []
        for i in range(p.goods_count):
            off = i * 10
            goods.append({
                "sid": int(p.goods_rows[off + 0]),
                "type": "note" if p.goods_rows[off + 1] else "drink",
                "note_id": int(p.goods_rows[off + 2]),
                "quantity": int(p.goods_rows[off + 3]),
                "base_price": int(p.goods_rows[off + 4]),
                "price": int(p.goods_rows[off + 5]),
                "role": int(p.goods_rows[off + 6]),
                "generation": int(p.goods_rows[off + 7]),
                "cause": ID_TO_CAUSE.get(int(p.goods_rows[off + 8]), ""),
                "purchased": bool(p.goods_rows[off + 9]),
            })

        actions = []
        for i in range(ins.act_count):
            off = i * 5
            actions.append({
                "kind": JOINT_ID_TO_KIND[int(ins.actions[off + 0])],
                "index": int(ins.actions[off + 1]),
                "price": int(ins.actions[off + 2]),
                "type": int(ins.actions[off + 3]),
                "sid": int(ins.actions[off + 4]),
            })

        pure_actions = []
        for i in range(ins.pure_act_count):
            off = i * 4
            pure_actions.append({
                "kind": PURE_ID_TO_KIND[int(ins.pure_actions[off + 0])],
                "index": int(ins.pure_actions[off + 1]),
                "price": int(ins.pure_actions[off + 2]),
                "type": int(ins.pure_actions[off + 3]),
            })

        eBel = []
        cBel = []
        for bi in range(BELIEF_DIM):
            g, f = (5, 0) if bi == 20 else (bi // 4, bi % 4)
            if p.eBel[bi] > 0.0:
                eBel.append((g, f, float(p.eBel[bi])))
            if p.cBel[bi] > 0.0:
                cBel.append((g, f, float(p.cBel[bi])))

        return {
            "phase": ID_TO_PHASE[int(p.phase)],
            "node": int(p.node),
            "floor": int(p.floor),
            "shopOrdinal": int(p.shopOrdinal),
            "shopReturnPhase": ID_TO_RETURN[int(p.shopReturnPhase)],
            "coins": int(p.coins),
            "freeEnhance": bool(p.freeEnhance),
            "paidIndex": int(p.paidIndex),
            "restocks": int(p.restocks),
            "firstInitial": bool(p.firstInitial),
            "P": bool(p.P),
            "Q": bool(p.Q),
            "h": int(p.h),
            "cap": int(p.cap),
            "k": int(p.k),
            "eventId": int(p.eventId),
            "source": None if not p.has_source else {
                "rarity": ID_TO_RARITY[int(p.src_rarity)],
                "roleMode": ID_TO_MODE[int(p.src_roleMode)],
                "boundRole": int(p.src_boundRole),
                "returnPhase": ID_TO_RETURN[int(p.src_returnPhase)],
                "rerollAllowed": bool(p.src_rerollAllowed),
            },
            "H": H,
            "pools": pools,
            "stock": stock,
            "offer": offer,
            "seen": seen,
            "eventOptions": ev_options,
            "event_disabled": ev_disabled,
            "event_option_cnt": None if p.event_option_cnt < 0 else int(p.event_option_cnt),
            "eBel": tuple(eBel),
            "cBel": tuple(cBel),
            "notes": notes,
            "full_stock": tuple(goods),
            "shelf_generation": int(p.shelf_generation),
            "shelf_cause": ID_TO_CAUSE.get(int(p.shelf_cause), ""),
            "steps": int(p.steps),
            "actions": tuple(actions),
            "pure_actions": tuple(pure_actions),
            "joint_to_pure": tuple(int(ins.joint_to_pure[i]) for i in range(ins.act_count)),
        }

    def resolve_action_index(self, action: Any, env_idx: int = 0) -> int:
        """G3 语义动作对齐：把外部 Action（world.py 或 MAA）映射为本地合法动作下标（绝不依赖数组位置）。"""
        snap = self.inspect_env(env_idx)
        native_acts = snap["actions"]

        a_kind = str(_get_field(action, "kind"))
        a_index = int(_get_field(action, "index", 0))
        a_price = int(_get_field(action, "price", 0))
        a_type = int(_get_field(action, "type", 0))
        a_key = str(_get_field(action, "key", "") or "")

        # 1. Exact match including sid for SHOP drink/note actions
        if a_kind == "BUY" and a_key.startswith("04_DRINK_SID_"):
            target_sid = int(a_key.rsplit("_", 1)[-1])
            for i, na in enumerate(native_acts):
                if na["kind"] == "BUY" and na["sid"] == target_sid:
                    return i
        if a_kind == "BUY_NOTE":
            target_sid = a_index - 1
            for i, na in enumerate(native_acts):
                if na["kind"] == "BUY_NOTE" and na["sid"] == target_sid:
                    return i
            # Fallback for MAA shop_note_slot_* where index may differ from sid+1: match (note_id, price)
            for i, na in enumerate(native_acts):
                if na["kind"] == "BUY_NOTE" and na["type"] == a_type and na["price"] == a_price:
                    return i

        # 2. Exact semantic match on (kind, index, price, type)
        for i, na in enumerate(native_acts):
            if na["kind"] == a_kind and na["index"] == a_index and na["price"] == a_price and na["type"] == a_type:
                return i

        # 3. Fallback for MAA deduplicated BUY drink (matches kind="BUY", role=type, price=price)
        if a_kind == "BUY":
            for i, na in enumerate(native_acts):
                if na["kind"] == "BUY" and na["type"] == a_type and na["price"] == a_price:
                    return i

        raise ValueError(f"Could not match external action ({a_kind}, idx={a_index}, price={a_price}, type={a_type}, key={a_key!r}) to native legal actions: {native_acts}")


def _unpack_terminal_evals(out_arr: Any, n: int) -> dict[str, np.ndarray]:
    reward = np.empty(n, dtype=np.float64)
    graduated = np.empty(n, dtype=bool)
    all_must6 = np.empty(n, dtype=bool)
    all_conc1 = np.empty(n, dtype=bool)
    raw_grad = np.empty(n, dtype=bool)
    raw_m6 = np.empty(n, dtype=bool)
    raw_c1 = np.empty(n, dtype=bool)
    mod_m6_maxed = np.empty(n, dtype=np.int32)
    mod_m6_unlk = np.empty(n, dtype=np.int32)
    m6_total = np.empty(n, dtype=np.int32)
    mod_c1_cnt = np.empty(n, dtype=np.int32)
    mod_c_sum = np.empty(n, dtype=np.int32)
    raw_c1_cnt = np.empty(n, dtype=np.int32)
    raw_c_sum = np.empty(n, dtype=np.int32)
    mod_pot_eff = np.empty(n, dtype=np.int32)
    raw_pot_eff = np.empty(n, dtype=np.int32)
    build_score = np.empty(n, dtype=np.int32)
    pot_moved = np.empty(n, dtype=np.int32)
    note_moved = np.empty(n, dtype=np.int32)

    for i in range(n):
        e = out_arr[i]
        reward[i] = e.tiered_reward
        graduated[i] = bool(e.mod_graduated)
        all_must6[i] = bool(e.mod_all_must6)
        all_conc1[i] = bool(e.mod_all_concerto_lv1)
        raw_grad[i] = bool(e.raw_graduated)
        raw_m6[i] = bool(e.raw_all_must6)
        raw_c1[i] = bool(e.raw_all_concerto_lv1)
        mod_m6_maxed[i] = e.mod_must6_maxed
        mod_m6_unlk[i] = e.mod_must6_unlocked
        m6_total[i] = e.must6_total
        mod_c1_cnt[i] = e.mod_concerto_lv1_count
        mod_c_sum[i] = e.mod_concerto_level_sum
        raw_c1_cnt[i] = e.raw_concerto_lv1_count
        raw_c_sum[i] = e.raw_concerto_level_sum
        mod_pot_eff[i] = e.mod_potential_effective
        raw_pot_eff[i] = e.raw_potential_effective
        build_score[i] = e.build_score_estimate
        pot_moved[i] = e.pot_points_moved
        note_moved[i] = e.note_points_moved

    return {
        "reward": reward,
        "graduated": graduated,
        "all_must6_maxed": all_must6,
        "all_concerto_lv1": all_conc1,
        "raw_graduated": raw_grad,
        "raw_all_must6": raw_m6,
        "raw_all_concerto_lv1": raw_c1,
        "mod_must6_maxed": mod_m6_maxed,
        "mod_must6_unlocked": mod_m6_unlk,
        "must6_total": m6_total,
        "mod_concerto_lv1_count": mod_c1_cnt,
        "mod_concerto_level_sum": mod_c_sum,
        "raw_concerto_lv1_count": raw_c1_cnt,
        "raw_concerto_level_sum": raw_c_sum,
        "mod_potential_effective": mod_pot_eff,
        "raw_potential_effective": raw_pot_eff,
        "build_score_estimate": build_score,
        "pot_points_moved": pot_moved,
        "note_points_moved": note_moved,
    }


# ============================================================================
# Native C++17 AVX2+FMA / F16C / Scalar Neural Policy (`NativeNNModel`)
# ============================================================================

@lru_cache(maxsize=1)
def _get_projector_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """零 torch 加载 PublicProjector 静态查找表 (`route_table[47*12]`, `event_prob[87*4]`, `event_delta[87*4]`)."""
    maa_parent = str(MAA_NEURAL_ROOT.parent)
    if maa_parent not in sys.path:
        sys.path.insert(0, maa_parent)
    from climb_tower_neural.critic._projection import PublicProjector

    proj = PublicProjector()
    route_tbl = np.ascontiguousarray(proj.route_table, dtype=np.float32).reshape(-1)
    ev_prob = np.ascontiguousarray(proj.event_probability, dtype=np.float32).reshape(-1)
    ev_delta = np.ascontiguousarray(proj.event_delta, dtype=np.float32).reshape(-1)
    return route_tbl, ev_prob, ev_delta


def _pack_npz_weights(
    params: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    precision_mode: int,
) -> tuple[NNModelConfigC, np.ndarray]:
    mk = metadata["model_kwargs"]
    width = int(mk["width"])
    state_blocks = int(mk["state_blocks"])
    action_blocks = int(mk["action_blocks"])

    cp = "pure_core.structured_core.weights."
    pure_root_dim = (
        int(params[f"{cp}root_projection_W"].shape[1])
        if f"{cp}root_projection_W" in params
        else 384
    )
    pure_action_dim = (
        int(params[f"{cp}action_2_W"].shape[0])
        if f"{cp}action_2_W" in params
        else 128
    )
    cond_state_dim = (
        int(params["root_in.0.weight"].shape[1]) - pure_root_dim
        if "root_in.0.weight" in params
        else int(metadata.get("cond_state_dim", 148))
    )
    cond_action_dim = (
        int(params["action_in.0.weight"].shape[1]) - width - pure_action_dim - 2
        if "action_in.0.weight" in params
        else int(metadata.get("cond_action_dim", 68))
    )
    tail_hidden_dim = int(params["tail_action.hidden.weight"].shape[0])
    head_hidden_dim = int(params["state_val_head.0.weight"].shape[0])
    max_coins = int(np.asarray(params["tail_action.max_coins_value"]).reshape(-1)[0])
    p_scale = float(np.asarray(params["prior_scale"]).reshape(-1)[0])
    eff_scale = float(np.clip(p_scale, 0.8, 5.0))

    chunks: list[np.ndarray] = []

    def add_core_lin(name: str) -> None:
        w = np.ascontiguousarray(params[f"{cp}{name}_W"].T, dtype=np.float32).reshape(-1)
        b = np.ascontiguousarray(params[f"{cp}{name}_b"], dtype=np.float32).reshape(-1)
        chunks.extend((w, b))

    def add_pt_lin(w_key: str, b_key: str) -> None:
        w = np.ascontiguousarray(params[w_key], dtype=np.float32).reshape(-1)
        b = np.ascontiguousarray(params[b_key], dtype=np.float32).reshape(-1)
        chunks.extend((w, b))

    def add_vec(key: str) -> None:
        chunks.append(np.ascontiguousarray(params[key], dtype=np.float32).reshape(-1))

    # 1. pure_core
    for name in (
        "role_0", "role_1", "global_0", "global_1",
        "context_0", "context_1", "residual_0_0", "residual_0_1",
        "root_projection", "offset_0", "offset_1",
        "action_projection", "action_0", "action_1", "action_2",
    ):
        add_core_lin(name)
    add_vec(f"{cp}residual_gamma")

    # 2. tail_action
    add_pt_lin("tail_action.hidden.weight", "tail_action.hidden.bias")
    add_pt_lin("tail_action.out.weight", "tail_action.out.bias")

    # 3. joint root trunk
    add_pt_lin("root_in.0.weight", "root_in.0.bias")
    add_pt_lin("root_in.2.weight", "root_in.2.bias")
    for i in range(state_blocks):
        add_vec(f"root_blocks.{i}.norm.weight")
        add_vec(f"root_blocks.{i}.norm.bias")
        add_pt_lin(f"root_blocks.{i}.film.weight", f"root_blocks.{i}.film.bias")
        add_pt_lin(f"root_blocks.{i}.fc1.weight", f"root_blocks.{i}.fc1.bias")
        add_pt_lin(f"root_blocks.{i}.fc2.weight", f"root_blocks.{i}.fc2.bias")
    add_vec("root_norm.weight")
    add_vec("root_norm.bias")

    # 4. joint action trunk
    add_pt_lin("action_in.0.weight", "action_in.0.bias")
    add_pt_lin("action_in.2.weight", "action_in.2.bias")
    for i in range(action_blocks):
        add_vec(f"action_blocks.{i}.norm.weight")
        add_vec(f"action_blocks.{i}.norm.bias")
        add_pt_lin(f"action_blocks.{i}.film.weight", f"action_blocks.{i}.film.bias")
        add_pt_lin(f"action_blocks.{i}.fc1.weight", f"action_blocks.{i}.fc1.bias")
        add_pt_lin(f"action_blocks.{i}.fc2.weight", f"action_blocks.{i}.fc2.bias")
    add_vec("action_norm.weight")
    add_vec("action_norm.bias")

    # 5. output heads
    add_pt_lin("state_val_head.0.weight", "state_val_head.0.bias")
    add_pt_lin("state_val_head.2.weight", "state_val_head.2.bias")
    add_pt_lin("q_head_hidden.weight", "q_head_hidden.bias")
    add_pt_lin("q_head_out.weight", "q_head_out.bias")
    add_pt_lin("state_prob_head.0.weight", "state_prob_head.0.bias")
    add_pt_lin("state_prob_head.2.weight", "state_prob_head.2.bias")
    add_pt_lin("action_prob_head.0.weight", "action_prob_head.0.bias")
    add_pt_lin("action_prob_head.2.weight", "action_prob_head.2.bias")

    # 5b. optional v4 dual-stage gated residual head
    has_dual_stage = "early_head_out.weight" in params
    stage_gate_dim = 0
    if has_dual_stage:
        stage_gate_dim = int(params["stage_gate.0.weight"].shape[0])
        add_pt_lin("stage_gate.0.weight", "stage_gate.0.bias")
        add_pt_lin("stage_gate.2.weight", "stage_gate.2.bias")
        add_pt_lin("early_head_hidden.weight", "early_head_hidden.bias")
        add_pt_lin("early_head_out.weight", "early_head_out.bias")
        add_pt_lin("late_head_hidden.weight", "late_head_hidden.bias")
        add_pt_lin("late_head_out.weight", "late_head_out.bias")

    cfg = NNModelConfigC(
        width=width,
        state_blocks=state_blocks,
        action_blocks=action_blocks,
        pure_root_dim=pure_root_dim,
        pure_action_dim=pure_action_dim,
        cond_state_dim=cond_state_dim,
        cond_action_dim=cond_action_dim,
        tail_hidden_dim=tail_hidden_dim,
        head_hidden_dim=head_hidden_dim,
        max_coins=max_coins,
        eff_scale=eff_scale,
        precision_mode=precision_mode,
        dual_stage_head=1 if has_dual_stage else 0,
        stage_gate_dim=stage_gate_dim,
    )
    flat = np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)
    return cfg, flat


def native_nn_cpu_caps() -> dict[str, bool]:
    """查询本机运行时 CPUID SIMD 能力（AVX2 / FMA / F16C）。"""
    lib = _require_lib()
    caps = np.zeros(3, dtype=np.int32)
    lib.stella_nn_cpu_caps(caps.ctypes.data_as(_C_INT32_P))
    return {"avx2": bool(caps[0]), "fma": bool(caps[1]), "f16c": bool(caps[2])}


class NativeNNModel:
    """零 PyTorch C++17 AVX2+FMA / F16C / 标量回退条件化联合策略推理器。

    直接从导出 `.npz` 权重加载（兼容 v1 148/68、v2 160/76、RSI 160/80），可配合
    `NativeBatchSim.rollout_to_end_fused(nn_model, ...)` 实现零 Python 跨步的纯 C++ 滚演，
    也支持独立批推理 `forward_batch` / `predict_batch` / `choose_actions_batch` / `predict_state_value_batch`。
    """

    def __init__(
        self,
        lib: ctypes.CDLL,
        handle: int,
        cfg: NNModelConfigC,
        metadata: Mapping[str, Any],
        *,
        precision: str = "fp32",
        default_num_threads: int = 2,
    ) -> None:
        self._lib = lib
        self._handle: int | None = int(handle)
        self._cfg = cfg
        self.metadata = dict(metadata)
        self.precision = precision
        self.default_num_threads = int(default_num_threads)

        self.width = int(cfg.width)
        self.state_blocks = int(cfg.state_blocks)
        self.action_blocks = int(cfg.action_blocks)
        self.pure_root_dim = int(cfg.pure_root_dim)
        self.pure_action_dim = int(cfg.pure_action_dim)
        self.cond_state_dim = int(cfg.cond_state_dim)
        self.cond_action_dim = int(cfg.cond_action_dim)
        self.dual_stage_head = bool(cfg.dual_stage_head)
        self.max_coins = int(cfg.max_coins)
        self.eff_scale = float(cfg.eff_scale)

    def _ensure_open(self) -> None:
        if self._handle is None:
            raise RuntimeError("NativeNNModel handle has been closed")

    def close(self) -> None:
        if self._handle is not None:
            self._lib.stella_nn_destroy(ctypes.c_void_p(self._handle))
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "NativeNNModel":
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def cpu_caps(self) -> dict[str, bool]:
        caps = np.zeros(3, dtype=np.int32)
        self._lib.stella_nn_cpu_caps(caps.ctypes.data_as(_C_INT32_P))
        return {"avx2": bool(caps[0]), "fma": bool(caps[1]), "f16c": bool(caps[2])}

    @classmethod
    def from_params(
        cls,
        params: Mapping[str, np.ndarray],
        metadata: Mapping[str, Any],
        *,
        precision: str = "fp32",
        num_threads: int = 2,
    ) -> "NativeNNModel":
        prec_key = str(precision).strip().lower()
        if prec_key not in NN_PRECISION_TO_ID:
            raise ValueError(f"Unsupported precision={precision!r}; expected one of {tuple(NN_PRECISION_TO_ID)}")
        lib = _require_lib()
        cfg, flat = _pack_npz_weights(params, metadata, NN_PRECISION_TO_ID[prec_key])
        exp_n = int(lib.stella_nn_expected_floats(ctypes.byref(cfg)))
        if exp_n != int(flat.size):
            raise ValueError(f"Packed weight size mismatch: expected {exp_n} floats, got {flat.size}")
        route_tbl, ev_prob, ev_delta = _get_projector_tables()
        handle = lib.stella_nn_create(
            ctypes.byref(cfg),
            flat.ctypes.data_as(_C_FLOAT_P),
            ctypes.c_uint64(flat.size),
            route_tbl.ctypes.data_as(_C_FLOAT_P),
            ev_prob.ctypes.data_as(_C_FLOAT_P),
            ev_delta.ctypes.data_as(_C_FLOAT_P),
        )
        if not handle:
            raise RuntimeError("stella_nn_create returned NULL")
        return cls(lib, handle, cfg, metadata, precision=prec_key, default_num_threads=num_threads)

    @classmethod
    def load(
        cls,
        npz_path: str | Path,
        *,
        precision: str = "fp32",
        num_threads: int = 2,
    ) -> "NativeNNModel":
        """直接从导出 `.npz` 文件加载原生 C++17 神经网络权重（零 `torch` 依赖）。"""
        with np.load(npz_path, allow_pickle=False) as data:
            metadata = json.loads(data["__metadata__"].item())
            params = {k: np.array(data[k], copy=True) for k in data.files if k != "__metadata__"}
        return cls.from_params(params, metadata, precision=precision, num_threads=num_threads)

    def predict_batch(
        self,
        pure_rows: np.ndarray,
        pure_offsets: np.ndarray,
        cond_state: np.ndarray,
        cond_actions: np.ndarray,
        joint_to_pure: np.ndarray,
        act_offsets: np.ndarray,
        *,
        rollout_only: bool = False,
        num_threads: int | None = None,
    ) -> dict[str, np.ndarray]:
        """批量前向推理（与 `BatchedNumpyPolicy.predict_batch` 签名与输出语义完全对齐）。"""
        self._ensure_open()
        p_off = np.ascontiguousarray(pure_offsets, dtype=np.int32).reshape(-1)
        a_off = np.ascontiguousarray(act_offsets, dtype=np.int32).reshape(-1)
        b = len(a_off) - 1
        if b != len(p_off) - 1:
            raise ValueError(f"Mismatched batch sizes: pure_offsets has {len(p_off) - 1}, act_offsets has {b}")
        if b == 0:
            if rollout_only:
                return {"scores": np.empty((0,), dtype=np.float32), "chosen": np.empty((0,), dtype=np.int64)}
            return {
                "q": np.empty((0,), dtype=np.float32),
                "chosen": np.empty((0,), dtype=np.int64),
                "v_state": np.empty((0,), dtype=np.float32),
                "adv_delta": np.empty((0,), dtype=np.float32),
                "delta_q": np.empty((0,), dtype=np.float32),
                "state_probs": np.empty((0, 3), dtype=np.float32),
                "action_probs": np.empty((0, 3), dtype=np.float32),
            }

        tot_a = int(a_off[b])
        pr = np.ascontiguousarray(pure_rows, dtype=np.float32)
        cs = np.ascontiguousarray(cond_state, dtype=np.float32)
        if cs.ndim == 1:
            cs = cs[None, :]
        ca = np.ascontiguousarray(cond_actions, dtype=np.float32)
        if ca.ndim == 1:
            ca = ca[None, :]
        j2p = np.ascontiguousarray(joint_to_pure, dtype=np.int64).reshape(-1)
        nt = self.default_num_threads if num_threads is None else int(num_threads)

        out_scores = np.empty(tot_a, dtype=np.float32)
        out_chosen = np.empty(b, dtype=np.int32)
        if rollout_only:
            rc = self._lib.stella_nn_forward_batch(
                ctypes.c_void_p(self._handle),
                b,
                pr.ctypes.data_as(_C_FLOAT_P),
                p_off.ctypes.data_as(_C_INT32_P),
                cs.ctypes.data_as(_C_FLOAT_P),
                int(cs.shape[1]),
                ca.ctypes.data_as(_C_FLOAT_P),
                int(ca.shape[1]),
                j2p.ctypes.data_as(_C_INT64_P),
                a_off.ctypes.data_as(_C_INT32_P),
                1,
                nt,
                out_scores.ctypes.data_as(_C_FLOAT_P) if tot_a > 0 else None,
                out_chosen.ctypes.data_as(_C_INT32_P),
                None, None, None, None,
            )
            if rc != 0:
                raise RuntimeError(f"stella_nn_forward_batch(rollout_only=True) failed (rc={rc})")
            return {"scores": out_scores, "chosen": out_chosen.astype(np.int64)}

        out_v = np.empty(b, dtype=np.float32)
        out_adv = np.empty(tot_a, dtype=np.float32)
        out_sp = np.empty((b, 3), dtype=np.float32)
        out_ap = np.empty((tot_a, 3), dtype=np.float32)
        rc = self._lib.stella_nn_forward_batch(
            ctypes.c_void_p(self._handle),
            b,
            pr.ctypes.data_as(_C_FLOAT_P),
            p_off.ctypes.data_as(_C_INT32_P),
            cs.ctypes.data_as(_C_FLOAT_P),
            int(cs.shape[1]),
            ca.ctypes.data_as(_C_FLOAT_P),
            int(ca.shape[1]),
            j2p.ctypes.data_as(_C_INT64_P),
            a_off.ctypes.data_as(_C_INT32_P),
            0,
            nt,
            out_scores.ctypes.data_as(_C_FLOAT_P) if tot_a > 0 else None,
            out_chosen.ctypes.data_as(_C_INT32_P),
            out_v.ctypes.data_as(_C_FLOAT_P),
            out_adv.ctypes.data_as(_C_FLOAT_P) if tot_a > 0 else None,
            out_sp.ctypes.data_as(_C_FLOAT_P),
            out_ap.ctypes.data_as(_C_FLOAT_P) if tot_a > 0 else None,
        )
        if rc != 0:
            raise RuntimeError(f"stella_nn_forward_batch(rollout_only=False) failed (rc={rc})")
        return {
            "q": out_scores,
            "chosen": out_chosen.astype(np.int64),
            "v_state": out_v,
            "adv_delta": out_adv,
            "delta_q": out_adv,
            "state_probs": out_sp,
            "action_probs": out_ap,
        }

    forward_batch = predict_batch

    def choose_actions_batch(
        self,
        pure_rows: np.ndarray,
        pure_offsets: np.ndarray,
        cond_state: np.ndarray,
        cond_actions: np.ndarray,
        joint_to_pure: np.ndarray,
        act_offsets: np.ndarray,
        *,
        num_threads: int | None = None,
    ) -> np.ndarray:
        """滚演极速选动作：返回每菜单局部 argmax `int64[B]`。"""
        return self.predict_batch(
            pure_rows, pure_offsets, cond_state, cond_actions, joint_to_pure, act_offsets,
            rollout_only=True, num_threads=num_threads,
        )["chosen"]

    def predict_state_value_batch(
        self,
        pure_rows: np.ndarray,
        pure_offsets: np.ndarray,
        cond_state: np.ndarray,
        *,
        need_probs: bool = True,
        num_threads: int | None = None,
    ) -> dict[str, np.ndarray]:
        """批量计算状态价值 `V(s)` 与可选 `[P_grad, P_must6, P_conc1]`（跳过全部动作分支）。"""
        self._ensure_open()
        p_off = np.ascontiguousarray(pure_offsets, dtype=np.int32).reshape(-1)
        b = len(p_off) - 1
        if b == 0:
            res: dict[str, np.ndarray] = {"v_state": np.empty((0,), dtype=np.float32)}
            if need_probs:
                res["state_probs"] = np.empty((0, 3), dtype=np.float32)
            return res

        pr = np.ascontiguousarray(pure_rows, dtype=np.float32)
        cs = np.ascontiguousarray(cond_state, dtype=np.float32)
        if cs.ndim == 1:
            cs = cs[None, :]
        nt = self.default_num_threads if num_threads is None else int(num_threads)

        out_v = np.empty(b, dtype=np.float32)
        out_sp = np.empty((b, 3), dtype=np.float32) if need_probs else None
        rc = self._lib.stella_nn_predict_state_value_batch(
            ctypes.c_void_p(self._handle),
            b,
            pr.ctypes.data_as(_C_FLOAT_P),
            p_off.ctypes.data_as(_C_INT32_P),
            cs.ctypes.data_as(_C_FLOAT_P),
            int(cs.shape[1]),
            nt,
            out_v.ctypes.data_as(_C_FLOAT_P),
            out_sp.ctypes.data_as(_C_FLOAT_P) if out_sp is not None else None,
        )
        if rc != 0:
            raise RuntimeError(f"stella_nn_predict_state_value_batch failed (rc={rc})")
        res = {"v_state": out_v}
        if out_sp is not None:
            res["state_probs"] = out_sp
        return res


# ============================================================================
# Native C++17 AVX2+FMA / F16C / Scalar 0.55M Rollout Tiny-Net (`NativeTinyNNModel`)
# ============================================================================

def _pack_tiny_npz_weights(
    params: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any] | None,
    precision_mode: int,
) -> tuple[TinyNNModelConfigC, np.ndarray]:
    mk = dict((metadata or {}).get("model_kwargs") or {})
    pure_state_dim = int(mk.get("pure_state_dim", 809))
    pure_action_dim = int(mk.get("pure_action_dim", 149))

    root_in_w = np.asarray(params["root_in.weight"], dtype=np.float32)
    root_dim = int(root_in_w.shape[0])
    cond_state_dim = int(root_in_w.shape[1]) - pure_state_dim

    root_blocks = 0
    while f"root_blocks.{root_blocks}.fc1.weight" in params:
        root_blocks += 1
    root_hidden = (
        int(np.asarray(params["root_blocks.0.fc1.weight"]).shape[0])
        if root_blocks > 0
        else int(mk.get("root_hidden", 256))
    )

    act_in_w = np.asarray(params["act_in.weight"], dtype=np.float32)
    act_dim = int(act_in_w.shape[0])
    cond_action_dim = int(act_in_w.shape[1]) - root_dim - pure_action_dim - 1

    act_blocks = 0
    while f"act_blocks.{act_blocks}.fc1.weight" in params:
        act_blocks += 1
    act_hidden = (
        int(np.asarray(params["act_blocks.0.fc1.weight"]).shape[0])
        if act_blocks > 0
        else int(mk.get("act_hidden", 256))
    )

    has_aux = ("aux_head.0.weight" in params) and ("aux_head.2.weight" in params)
    aux_hidden = int(np.asarray(params["aux_head.0.weight"]).shape[0]) if has_aux else int(mk.get("aux_hidden", 64))

    chunks: list[np.ndarray] = []

    def add_lin(w_key: str, b_key: str) -> None:
        w = np.ascontiguousarray(params[w_key], dtype=np.float32).reshape(-1)
        b = np.ascontiguousarray(params[b_key], dtype=np.float32).reshape(-1)
        chunks.extend((w, b))

    def add_vec(key: str) -> None:
        chunks.append(np.ascontiguousarray(params[key], dtype=np.float32).reshape(-1))

    # 1. Root trunk
    add_lin("root_in.weight", "root_in.bias")
    for i in range(root_blocks):
        add_vec(f"root_blocks.{i}.norm.weight")
        add_vec(f"root_blocks.{i}.norm.bias")
        add_lin(f"root_blocks.{i}.film.weight", f"root_blocks.{i}.film.bias")
        add_lin(f"root_blocks.{i}.fc1.weight", f"root_blocks.{i}.fc1.bias")
        add_lin(f"root_blocks.{i}.fc2.weight", f"root_blocks.{i}.fc2.bias")
    add_vec("root_norm.weight")
    add_vec("root_norm.bias")

    # 2. Action trunk
    add_lin("act_in.weight", "act_in.bias")
    for i in range(act_blocks):
        add_vec(f"act_blocks.{i}.norm.weight")
        add_vec(f"act_blocks.{i}.norm.bias")
        add_lin(f"act_blocks.{i}.film.weight", f"act_blocks.{i}.film.bias")
        add_lin(f"act_blocks.{i}.fc1.weight", f"act_blocks.{i}.fc1.bias")
        add_lin(f"act_blocks.{i}.fc2.weight", f"act_blocks.{i}.fc2.bias")
    add_vec("act_norm.weight")
    add_vec("act_norm.bias")
    add_lin("q_out.weight", "q_out.bias")

    # 3. Optional aux head
    if has_aux:
        add_lin("aux_head.0.weight", "aux_head.0.bias")
        add_lin("aux_head.2.weight", "aux_head.2.bias")

    cfg = TinyNNModelConfigC(
        pure_state_dim=pure_state_dim,
        pure_action_dim=pure_action_dim,
        cond_state_dim=cond_state_dim,
        cond_action_dim=cond_action_dim,
        root_dim=root_dim,
        root_hidden=root_hidden,
        root_blocks=root_blocks,
        act_dim=act_dim,
        act_hidden=act_hidden,
        act_blocks=act_blocks,
        has_aux_head=1 if has_aux else 0,
        aux_hidden=aux_hidden,
        precision_mode=int(precision_mode),
    )
    flat = np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)
    return cfg, flat


class NativeTinyNNModel:
    """零 PyTorch C++17 AVX2+FMA / F16C / 标量回退 0.55M L3 常驻滚演 Tiny-Net 推理器。"""

    is_tiny_rollout: bool = True

    def __init__(
        self,
        lib: ctypes.CDLL,
        handle: int,
        cfg: TinyNNModelConfigC,
        metadata: Mapping[str, Any] | None = None,
        *,
        precision: str = "fp32",
        default_num_threads: int = 2,
    ) -> None:
        self._lib = lib
        self._handle: int | None = int(handle)
        self._cfg = cfg
        self.metadata = dict(metadata or {})
        self.precision = precision
        self.default_num_threads = int(default_num_threads)

        self.pure_state_dim = int(cfg.pure_state_dim)
        self.pure_action_dim = int(cfg.pure_action_dim)
        self.cond_state_dim = int(cfg.cond_state_dim)
        self.cond_action_dim = int(cfg.cond_action_dim)
        self.root_dim = int(cfg.root_dim)
        self.root_hidden = int(cfg.root_hidden)
        self.root_blocks = int(cfg.root_blocks)
        self.act_dim = int(cfg.act_dim)
        self.act_hidden = int(cfg.act_hidden)
        self.act_blocks = int(cfg.act_blocks)
        self.has_aux_head = bool(cfg.has_aux_head)
        self.aux_hidden = int(cfg.aux_hidden)

    def _ensure_open(self) -> None:
        if self._handle is None:
            raise RuntimeError("NativeTinyNNModel handle has been closed")

    def close(self) -> None:
        if self._handle is not None:
            self._lib.stella_tiny_nn_destroy(ctypes.c_void_p(self._handle))
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "NativeTinyNNModel":
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def cpu_caps(self) -> dict[str, bool]:
        caps = np.zeros(3, dtype=np.int32)
        self._lib.stella_nn_cpu_caps(caps.ctypes.data_as(_C_INT32_P))
        return {"avx2": bool(caps[0]), "fma": bool(caps[1]), "f16c": bool(caps[2])}

    @classmethod
    def from_params(
        cls,
        params: Mapping[str, np.ndarray],
        metadata: Mapping[str, Any] | None = None,
        *,
        precision: str = "fp32",
        num_threads: int = 2,
    ) -> "NativeTinyNNModel":
        prec_key = str(precision).strip().lower()
        if prec_key not in NN_PRECISION_TO_ID:
            raise ValueError(f"Unsupported precision={precision!r}; expected one of {tuple(NN_PRECISION_TO_ID)}")
        lib = _require_lib()
        if not hasattr(lib, "stella_tiny_nn_create"):
            raise NotImplementedError("Loaded stella_sim_native shared library does not export tiny NN symbols")
        cfg, flat = _pack_tiny_npz_weights(params, metadata, NN_PRECISION_TO_ID[prec_key])
        exp_n = int(lib.stella_tiny_nn_expected_floats(ctypes.byref(cfg)))
        if exp_n != int(flat.size):
            raise ValueError(f"Packed tiny weight size mismatch: expected {exp_n} floats, got {flat.size}")
        handle = lib.stella_tiny_nn_create(
            ctypes.byref(cfg),
            flat.ctypes.data_as(_C_FLOAT_P),
            ctypes.c_uint64(flat.size),
        )
        if not handle:
            raise RuntimeError("stella_tiny_nn_create returned NULL")
        return cls(lib, handle, cfg, metadata, precision=prec_key, default_num_threads=num_threads)

    @classmethod
    def load(
        cls,
        npz_path: str | Path,
        *,
        precision: str = "fp32",
        num_threads: int = 2,
    ) -> "NativeTinyNNModel":
        """直接从导出 `.npz` 文件加载原生 C++17 0.55M Tiny-Net（零 `torch` 依赖）。"""
        with np.load(npz_path, allow_pickle=False) as data:
            metadata = json.loads(data["__metadata__"].item()) if "__metadata__" in data.files else {}
            params = {k: np.array(data[k], copy=True) for k in data.files if k != "__metadata__"}
        return cls.from_params(params, metadata, precision=precision, num_threads=num_threads)

    def predict_batch(
        self,
        pure_rows: np.ndarray,
        pure_offsets: np.ndarray,
        cond_state: np.ndarray,
        cond_actions: np.ndarray,
        joint_to_pure: np.ndarray,
        act_offsets: np.ndarray,
        *,
        rollout_only: bool = False,
        num_threads: int | None = None,
    ) -> dict[str, np.ndarray]:
        self._ensure_open()
        p_off = np.ascontiguousarray(pure_offsets, dtype=np.int32).reshape(-1)
        a_off = np.ascontiguousarray(act_offsets, dtype=np.int32).reshape(-1)
        b = len(a_off) - 1
        if b != len(p_off) - 1:
            raise ValueError(f"Mismatched batch sizes: pure_offsets has {len(p_off) - 1}, act_offsets has {b}")
        if b == 0:
            if rollout_only:
                return {"scores": np.empty((0,), dtype=np.float32), "chosen": np.empty((0,), dtype=np.int64)}
            return {
                "q": np.empty((0,), dtype=np.float32),
                "chosen": np.empty((0,), dtype=np.int64),
                "v_state": np.empty((0,), dtype=np.float32),
                "adv_delta": np.empty((0,), dtype=np.float32),
                "delta_q": np.empty((0,), dtype=np.float32),
                "state_probs": np.empty((0, 3), dtype=np.float32),
            }

        tot_a = int(a_off[b])
        pr = np.ascontiguousarray(pure_rows, dtype=np.float32)
        cs = np.ascontiguousarray(cond_state, dtype=np.float32)
        if cs.ndim == 1:
            cs = cs[None, :]
        ca = np.ascontiguousarray(cond_actions, dtype=np.float32)
        if ca.ndim == 1:
            ca = ca[None, :]
        j2p = np.ascontiguousarray(joint_to_pure, dtype=np.int64).reshape(-1)
        nt = self.default_num_threads if num_threads is None else int(num_threads)

        out_scores = np.empty(tot_a, dtype=np.float32)
        out_chosen = np.empty(b, dtype=np.int32)
        if rollout_only:
            rc = self._lib.stella_tiny_nn_forward_batch(
                ctypes.c_void_p(self._handle),
                b,
                pr.ctypes.data_as(_C_FLOAT_P),
                p_off.ctypes.data_as(_C_INT32_P),
                cs.ctypes.data_as(_C_FLOAT_P),
                int(cs.shape[1]),
                ca.ctypes.data_as(_C_FLOAT_P),
                int(ca.shape[1]),
                j2p.ctypes.data_as(_C_INT64_P),
                a_off.ctypes.data_as(_C_INT32_P),
                1,
                nt,
                out_scores.ctypes.data_as(_C_FLOAT_P) if tot_a > 0 else None,
                out_chosen.ctypes.data_as(_C_INT32_P),
                None, None, None,
            )
            if rc != 0:
                raise RuntimeError(f"stella_tiny_nn_forward_batch(rollout_only=True) failed (rc={rc})")
            return {"scores": out_scores, "chosen": out_chosen.astype(np.int64)}

        out_v = np.empty(b, dtype=np.float32)
        out_adv = np.empty(tot_a, dtype=np.float32)
        out_sp = np.empty((b, 3), dtype=np.float32)
        rc = self._lib.stella_tiny_nn_forward_batch(
            ctypes.c_void_p(self._handle),
            b,
            pr.ctypes.data_as(_C_FLOAT_P),
            p_off.ctypes.data_as(_C_INT32_P),
            cs.ctypes.data_as(_C_FLOAT_P),
            int(cs.shape[1]),
            ca.ctypes.data_as(_C_FLOAT_P),
            int(ca.shape[1]),
            j2p.ctypes.data_as(_C_INT64_P),
            a_off.ctypes.data_as(_C_INT32_P),
            0,
            nt,
            out_scores.ctypes.data_as(_C_FLOAT_P) if tot_a > 0 else None,
            out_chosen.ctypes.data_as(_C_INT32_P),
            out_v.ctypes.data_as(_C_FLOAT_P),
            out_adv.ctypes.data_as(_C_FLOAT_P) if tot_a > 0 else None,
            out_sp.ctypes.data_as(_C_FLOAT_P),
        )
        if rc != 0:
            raise RuntimeError(f"stella_tiny_nn_forward_batch(rollout_only=False) failed (rc={rc})")
        return {
            "q": out_scores,
            "chosen": out_chosen.astype(np.int64),
            "v_state": out_v,
            "adv_delta": out_adv,
            "delta_q": out_adv,
            "state_probs": out_sp,
        }

    forward_batch = predict_batch

    def choose_actions_batch(
        self,
        pure_rows: np.ndarray,
        pure_offsets: np.ndarray,
        cond_state: np.ndarray,
        cond_actions: np.ndarray,
        joint_to_pure: np.ndarray,
        act_offsets: np.ndarray,
        *,
        num_threads: int | None = None,
    ) -> np.ndarray:
        return self.predict_batch(
            pure_rows, pure_offsets, cond_state, cond_actions, joint_to_pure, act_offsets,
            rollout_only=True, num_threads=num_threads,
        )["chosen"]

    def predict_state_value_batch(
        self,
        pure_rows: np.ndarray,
        pure_offsets: np.ndarray,
        cond_state: np.ndarray,
        *,
        need_probs: bool = True,
        num_threads: int | None = None,
    ) -> dict[str, np.ndarray]:
        self._ensure_open()
        p_off = np.ascontiguousarray(pure_offsets, dtype=np.int32).reshape(-1)
        b = len(p_off) - 1
        if b == 0:
            res: dict[str, np.ndarray] = {"v_state": np.empty((0,), dtype=np.float32)}
            if need_probs:
                res["state_probs"] = np.empty((0, 3), dtype=np.float32)
            return res

        pr = np.ascontiguousarray(pure_rows, dtype=np.float32)
        cs = np.ascontiguousarray(cond_state, dtype=np.float32)
        if cs.ndim == 1:
            cs = cs[None, :]
        nt = self.default_num_threads if num_threads is None else int(num_threads)

        out_v = np.empty(b, dtype=np.float32)
        out_sp = np.empty((b, 3), dtype=np.float32) if need_probs else None
        rc = self._lib.stella_tiny_nn_predict_state_value_batch(
            ctypes.c_void_p(self._handle),
            b,
            pr.ctypes.data_as(_C_FLOAT_P),
            p_off.ctypes.data_as(_C_INT32_P),
            cs.ctypes.data_as(_C_FLOAT_P),
            int(cs.shape[1]),
            nt,
            out_v.ctypes.data_as(_C_FLOAT_P),
            out_sp.ctypes.data_as(_C_FLOAT_P) if out_sp is not None else None,
        )
        if rc != 0:
            raise RuntimeError(f"stella_tiny_nn_predict_state_value_batch failed (rc={rc})")
        res = {"v_state": out_v}
        if out_sp is not None:
            res["state_probs"] = out_sp
        return res
