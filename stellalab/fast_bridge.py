"""C++17 原生加速核 (`stella_fast.dll` / `libstella_fast.so`) 的零依赖 ctypes 桥接层。

特性：
- Windows 自动探测 VS 2022 `vcvars64.bat` + `cl /O2 /std:c++17 /EHsc /LD` 编译；
- Linux 自动调用 `g++ -O3 -std=c++17 -shared -fPIC` 编译；
- 不可用时 `is_native_available()` 返回 False，调用方透明回退纯 Python（绝不破坏 MaaStellaSora 零依赖部署）；
- 线程局部复用扁平 ctypes 缓冲 + 协奏表/信仰缓存，单步编码耗时压至微秒级。
"""
from __future__ import annotations

from collections import OrderedDict
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import platform
import shutil
import subprocess
import threading
from typing import Any, Sequence

import numpy as np

from . import ensure_trainer_on_path
from .modifiers import (
    DEFAULT_NOTE_BUDGET,
    DEFAULT_POTENTIAL_BUDGET,
    NoteModifyResult,
    PotentialItem,
    PotentialModifyResult,
    extract_concerto_tables,
)
from .objectives import ModifierBudget

CSRC_DIR = Path(__file__).resolve().parent / "csrc"
CPP_SOURCE = CSRC_DIR / "stella_fast.cpp"
EXPECTED_ABI_VERSION = 1

COND_STATE_DIM = 160
COND_ACTION_DIM = 80
PURE_FEATURE_DIM = 958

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
RETURN_TO_ID = {"ADVANCE": 0, "SHOP": 1, "END": 2}
RARITY_TO_ID = {"regular": 0, "common": 1, "rare": 2}
MODE_TO_ID = {"any": 0, "main": 1, "bound": 2}
PURE_KIND_TO_ID = {
    "SELECT": 0,
    "REROLL": 1,
    "ENHANCE": 2,
    "BUY": 3,
    "RESTOCK": 4,
    "LEAVE": 5,
    "EVENT_OPTION": 6,
    "SKIP_EVENT": 7,
    "CONTINUE": 8,
    "ADVANCE": 9,
    "CONFIRM_CORE": 10,
    "GENERATE_PAGE": 11,
    "GENERATE_EVENT": 12,
    "OPEN_SHOP": 13,
}
JOINT_KIND_TO_ID = {
    "SELECT": 0,
    "REROLL": 1,
    "BUY": 2,
    "BUY_NOTE": 3,
    "ENHANCE": 4,
    "RESTOCK": 5,
    "LEAVE": 6,
    "EVENT_OPTION": 7,
    "SKIP_EVENT": 8,
}

_C_INT32_P = ctypes.POINTER(ctypes.c_int32)
_C_UINT8_P = ctypes.POINTER(ctypes.c_uint8)
_C_FLOAT_P = ctypes.POINTER(ctypes.c_float)
_C_DOUBLE_P = ctypes.POINTER(ctypes.c_double)

_LIB_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None
_LIB_CHECKED: bool = False
_DEFAULT_PURE_LEGAL_FN = None


def native_lib_path() -> Path:
    if platform.system() == "Windows":
        return CSRC_DIR / "stella_fast.dll"
    return CSRC_DIR / "libstella_fast.so"


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.stella_abi_version.argtypes = []
    lib.stella_abi_version.restype = ctypes.c_int32

    lib.stella_optimize_potentials_brew.argtypes = [
        ctypes.c_int32, _C_INT32_P, _C_INT32_P, _C_UINT8_P, _C_DOUBLE_P,
        ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        _C_INT32_P, _C_INT32_P,
    ]
    lib.stella_optimize_potentials_brew.restype = None

    lib.stella_optimize_notes_melody.argtypes = [
        _C_INT32_P, ctypes.c_int32, _C_INT32_P, _C_INT32_P, _C_INT32_P, _C_INT32_P,
        ctypes.c_int32, _C_DOUBLE_P, ctypes.c_double, ctypes.c_double,
        _C_INT32_P, _C_INT32_P, _C_INT32_P, _C_INT32_P,
    ]
    lib.stella_optimize_notes_melody.restype = None

    lib.stella_encode_pure_actions.argtypes = [
        ctypes.c_int32, _C_INT32_P, _C_INT32_P, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P, _C_FLOAT_P,
        ctypes.c_int32, _C_INT32_P, _C_FLOAT_P,
        _C_INT32_P, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P,
        _C_FLOAT_P,
    ]
    lib.stella_encode_pure_actions.restype = None

    lib.stella_encode_joint_features.argtypes = [
        ctypes.c_int32, _C_INT32_P, _C_INT32_P, _C_INT32_P,
        _C_INT32_P, _C_UINT8_P,
        ctypes.c_int32, _C_INT32_P, _C_INT32_P, _C_INT32_P, _C_INT32_P,
        _C_INT32_P, _C_INT32_P,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P, _C_INT32_P,
        _C_FLOAT_P, _C_FLOAT_P,
    ]
    lib.stella_encode_joint_features.restype = None

    lib.stella_encode_joint_menu_fused.argtypes = [
        ctypes.c_int32, _C_INT32_P, _C_INT32_P, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P, _C_FLOAT_P,
        ctypes.c_int32, _C_INT32_P, _C_FLOAT_P,
        _C_INT32_P, _C_UINT8_P,
        ctypes.c_int32, _C_INT32_P, _C_INT32_P, _C_INT32_P, _C_INT32_P,
        _C_INT32_P, _C_INT32_P,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P,
        ctypes.c_int32, _C_INT32_P, _C_INT32_P,
        _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P,
    ]
    lib.stella_encode_joint_menu_fused.restype = None


def _load_lib_unlocked() -> ctypes.CDLL | None:
    global _LIB, _LIB_CHECKED
    _LIB_CHECKED = True
    path = native_lib_path()
    if not path.is_file():
        _LIB = None
        return None
    try:
        lib = ctypes.CDLL(str(path))
        _configure_signatures(lib)
        if int(lib.stella_abi_version()) != EXPECTED_ABI_VERSION:
            _LIB = None
            return None
        _LIB = lib
        return lib
    except OSError:
        _LIB = None
        return None


def _get_lib() -> ctypes.CDLL | None:
    if _LIB_CHECKED:
        return _LIB
    with _LIB_LOCK:
        if _LIB_CHECKED:
            return _LIB
        return _load_lib_unlocked()


def reload_native_lib() -> bool:
    """重新探测并加载动态库（编译完成后调用）。"""
    global _LIB_CHECKED
    with _LIB_LOCK:
        _LIB_CHECKED = False
        return _load_lib_unlocked() is not None


def is_native_available() -> bool:
    """当前平台是否已加载可用的 C++17 加速动态库。"""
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


def build_native_lib(*, force: bool = False) -> Path:
    """自动编译 `stella_fast.cpp` 为本机共享库并加载。"""
    out_path = native_lib_path()
    if not force and out_path.is_file() and out_path.stat().st_mtime >= CPP_SOURCE.stat().st_mtime:
        reload_native_lib()
        if is_native_available():
            return out_path

    if not CPP_SOURCE.is_file():
        raise FileNotFoundError(f"Missing C++17 source: {CPP_SOURCE}")
    CSRC_DIR.mkdir(parents=True, exist_ok=True)

    if platform.system() == "Windows":
        vcvars = _find_vcvars64()
        if vcvars is not None:
            tmp_dll = CSRC_DIR / "stella_fast.build.dll"
            obj_path = CSRC_DIR / "stella_fast.obj"
            bat_path = CSRC_DIR / "_build_stella_fast.cmd"
            bat_content = (
                "@echo off\r\n"
                f'call "{vcvars}" >nul\r\n'
                f'cl /nologo /O2 /std:c++17 /EHsc /LD "{CPP_SOURCE}" /Fo"{obj_path}" /Fe"{tmp_dll}"\r\n'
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
            # 清理中间产物 (.obj / .exp / .lib)
            for suffix in (".obj", ".build.exp", ".build.lib"):
                p = CSRC_DIR / f"stella_fast{suffix}"
                if p.exists():
                    p.unlink(missing_ok=True)
            tmp_dll.replace(out_path)
        else:
            gpp = shutil.which("g++")
            if not gpp:
                raise RuntimeError("Neither VS 2022 vcvars64.bat nor g++ found on Windows")
            proc = subprocess.run(
                [gpp, "-O3", "-std=c++17", "-shared", str(CPP_SOURCE), "-o", str(out_path)],
                cwd=str(CSRC_DIR),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"g++ build failed: {proc.stderr}")
    else:
        gpp = shutil.which("g++") or "g++"
        tmp_so = CSRC_DIR / "libstella_fast.build.so"
        proc = subprocess.run(
            [gpp, "-O3", "-std=c++17", "-shared", "-fPIC", str(CPP_SOURCE), "-o", str(tmp_so)],
            cwd=str(CSRC_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not tmp_so.is_file():
            raise RuntimeError(f"g++ build failed (rc={proc.returncode}):\n{proc.stderr}")
        tmp_so.replace(out_path)

    if not reload_native_lib():
        raise RuntimeError(f"Built {out_path} but failed to load via ctypes")
    return out_path


# ============================================================================
# 线程局部复用扁平缓冲 & 协奏表/信仰缓存（最小化 Python->C 封送开销）
# ============================================================================

class _ThreadScratch:
    __slots__ = (
        "h_rows", "pool_offsets", "pool_targets",
        "notes", "scalars", "stock",
        "offer_rows", "seen_events", "ev_options",
        "goods_rows", "pure_act_rows", "action_rows", "j2p_i32",
        "brew_target", "brew_actual", "brew_m6", "brew_pw", "brew_out", "brew_sum",
        "mel_orig", "mel_w", "mel_mod", "mel_lvb", "mel_lva", "mel_sum",
        "belief_cache",
    )

    def __init__(self) -> None:
        self.h_rows = (ctypes.c_int32 * (64 * 5))()
        self.pool_offsets = (ctypes.c_int32 * 7)()
        self.pool_targets = (ctypes.c_int32 * 64)()
        self.notes = (ctypes.c_int32 * 13)()
        self.scalars = (ctypes.c_int32 * 22)()
        self.stock = (ctypes.c_int32 * 6)()
        self.offer_rows = (ctypes.c_int32 * (8 * 7))()
        self.seen_events = (ctypes.c_int32 * 32)()
        self.ev_options = (ctypes.c_int32 * 16)()
        self.goods_rows = (ctypes.c_int32 * (16 * 6))()
        self.pure_act_rows = (ctypes.c_int32 * (32 * 4))()
        self.action_rows = (ctypes.c_int32 * (32 * 4))()
        self.j2p_i32 = (ctypes.c_int32 * 32)()

        self.brew_target = (ctypes.c_int32 * 64)()
        self.brew_actual = (ctypes.c_int32 * 64)()
        self.brew_m6 = (ctypes.c_uint8 * 64)()
        self.brew_pw = (ctypes.c_double * 64)()
        self.brew_out = (ctypes.c_int32 * 64)()
        self.brew_sum = (ctypes.c_int32 * 6)()

        self.mel_orig = (ctypes.c_int32 * 13)()
        self.mel_w = (ctypes.c_double * 16)()
        self.mel_mod = (ctypes.c_int32 * 13)()
        self.mel_lvb = (ctypes.c_int32 * 16)()
        self.mel_lva = (ctypes.c_int32 * 16)()
        self.mel_sum = (ctypes.c_int32 * 4)()

        self.belief_cache: OrderedDict[int, tuple[Any, int, Any, Any]] = OrderedDict()


_TLS = threading.local()


def _scratch() -> _ThreadScratch:
    s = getattr(_TLS, "buf", None)
    if s is None:
        s = _ThreadScratch()
        _TLS.buf = s
    return s


def _pack_belief(rows, sc: _ThreadScratch):
    key = id(rows)
    hit = sc.belief_cache.get(key)
    if hit is not None and hit[0] is rows:
        sc.belief_cache.move_to_end(key)
        return hit[1], hit[2], hit[3]
    n = len(rows)
    gf = (ctypes.c_int32 * max(2, n * 2))()
    pr = (ctypes.c_float * max(1, n))()
    for i, r in enumerate(rows):
        gf[i * 2] = int(r[0])
        gf[i * 2 + 1] = int(r[1])
        pr[i] = float(r[2])
    sc.belief_cache[key] = (rows, n, gf, pr)
    if len(sc.belief_cache) > 256:
        sc.belief_cache.popitem(last=False)
    return n, gf, pr


@lru_cache(maxsize=1024)
def _pack_concerto_tables_cached(concerto_groups: tuple):
    g_count = len(concerto_groups)
    g_offsets = [0]
    t_offsets = [0]
    r_ni = []
    r_cnt = []
    for lvl_reqs in concerto_groups:
        for req in lvl_reqs:
            for ni, cnt in req:
                r_ni.append(int(ni))
                r_cnt.append(int(cnt))
            t_offsets.append(len(r_ni))
        g_offsets.append(len(t_offsets) - 1)

    c_goff = (ctypes.c_int32 * len(g_offsets))(*g_offsets)
    c_toff = (ctypes.c_int32 * len(t_offsets))(*t_offsets)
    c_rni = (ctypes.c_int32 * max(1, len(r_ni)))(*r_ni) if r_ni else (ctypes.c_int32 * 1)(0)
    c_rcnt = (ctypes.c_int32 * max(1, len(r_cnt)))(*r_cnt) if r_cnt else (ctypes.c_int32 * 1)(0)
    return g_count, c_goff, c_toff, c_rni, c_rcnt


_SETUP_RULES_CACHE: dict[tuple[int, tuple[int, ...], str, Any], tuple[Any, Any, Any]] = {}


def _pack_setup_rules_cached(
    rules_id: int,
    main_disc_ids: tuple[int, ...],
    tower: str,
    lead_element: Any,
    rules,
    setup,
):
    key = (rules_id, main_disc_ids, tower, lead_element)
    hit = _SETUP_RULES_CACHE.get(key)
    if hit is not None and hit[0] is rules:
        return hit[1], hit[2]
    groups = extract_concerto_tables(rules, main_disc_ids)
    packed_tbl = _pack_concerto_tables_cached(groups)
    dp_set = {int(x) for x in rules.drop_pool(setup)}
    c_drop = (ctypes.c_uint8 * 13)(*(1 if (90011 + j) in dp_set else 0 for j in range(13)))
    if len(_SETUP_RULES_CACHE) > 2048:
        _SETUP_RULES_CACHE.clear()
    _SETUP_RULES_CACHE[key] = (rules, packed_tbl, c_drop)
    return packed_tbl, c_drop


def _get_default_pure_legal_fn():
    global _DEFAULT_PURE_LEGAL_FN
    if _DEFAULT_PURE_LEGAL_FN is None:
        ensure_trainer_on_path()
        from integrated_r3.stella.environment import legal_actions
        _DEFAULT_PURE_LEGAL_FN = legal_actions
    return _DEFAULT_PURE_LEGAL_FN


# ============================================================================
# Python 包装 API
# ============================================================================

def optimize_potentials_with_brew_fast(
    items: Sequence[PotentialItem],
    budget: int = DEFAULT_POTENTIAL_BUDGET,
    *,
    w_must6: float = 10.0,
    w_secondary: float = 1.5,
    w_extra: float = 0.05,
    all_must6_bonus: float = 40.0,
) -> PotentialModifyResult:
    lib = _get_lib()
    if lib is None:
        from .modifiers import optimize_potentials_with_brew
        return optimize_potentials_with_brew(
            items, budget=budget, w_must6=w_must6, w_secondary=w_secondary,
            w_extra=w_extra, all_must6_bonus=all_must6_bonus,
        )
    sc = _scratch()
    n = len(items)
    if n > 64:
        from .modifiers import optimize_potentials_with_brew
        return optimize_potentials_with_brew(
            items, budget=budget, w_must6=w_must6, w_secondary=w_secondary,
            w_extra=w_extra, all_must6_bonus=all_must6_bonus,
        )
    has_pw = False
    orig = []
    for i, it in enumerate(items):
        sc.brew_target[i] = int(it.target)
        a = int(it.actual)
        sc.brew_actual[i] = a
        orig.append(a)
        sc.brew_m6[i] = 1 if it.must_max6 else 0
        pw = float(it.priority_weight)
        sc.brew_pw[i] = pw
        if pw > 0.0:
            has_pw = True

    lib.stella_optimize_potentials_brew(
        n, sc.brew_target, sc.brew_actual, sc.brew_m6,
        sc.brew_pw if has_pw else None,
        max(0, int(budget)), float(w_must6), float(w_secondary), float(w_extra), float(all_must6_bonus),
        sc.brew_out, sc.brew_sum,
    )
    mod = tuple(int(sc.brew_out[i]) for i in range(n))
    orig_t = tuple(orig)
    deltas = tuple(m - o for m, o in zip(mod, orig_t))
    flags = int(sc.brew_sum[5])
    return PotentialModifyResult(
        original_levels=orig_t,
        modified_levels=mod,
        deltas=deltas,
        points_moved=int(sc.brew_sum[0]),
        budget=max(0, int(budget)),
        must6_total=int(sc.brew_sum[1]),
        must6_unlocked=int(sc.brew_sum[2]),
        must6_maxed_before=int(sc.brew_sum[3]),
        must6_maxed_after=int(sc.brew_sum[4]),
        all_must6_maxed_before=bool(flags & 1),
        all_must6_maxed_after=bool(flags & 2),
    )


def optimize_notes_with_melody_fast(
    notes: Sequence[int],
    concerto_groups: Sequence[Sequence[Sequence[tuple[int, int]]]],
    budget: int = DEFAULT_NOTE_BUDGET,
    *,
    group_extra_weights: Sequence[float] | None = None,
    w_lv1: float = 100.0,
    w_extra_lv: float = 10.0,
) -> NoteModifyResult:
    lib = _get_lib()
    if lib is None or len(concerto_groups) > 16:
        from .modifiers import optimize_notes_with_melody
        return optimize_notes_with_melody(
            notes, concerto_groups, budget=budget, group_extra_weights=group_extra_weights,
            w_lv1=w_lv1, w_extra_lv=w_extra_lv,
        )
    if len(notes) != 13:
        raise ValueError(f"Expected 13 note counts, got {len(notes)}")
    sc = _scratch()
    orig = tuple(int(x) for x in notes)
    for j in range(13):
        sc.mel_orig[j] = orig[j]

    groups_t = tuple(tuple(tuple((int(ni), int(c)) for ni, c in req) for req in g) for g in concerto_groups)
    g_count, c_goff, c_toff, c_rni, c_rcnt = _pack_concerto_tables_cached(groups_t)

    w_ptr = None
    if group_extra_weights is not None:
        for i in range(g_count):
            sc.mel_w[i] = float(group_extra_weights[i])
        w_ptr = sc.mel_w

    lib.stella_optimize_notes_melody(
        sc.mel_orig, g_count, c_goff, c_toff, c_rni, c_rcnt,
        max(0, int(budget)), w_ptr, float(w_lv1), float(w_extra_lv),
        sc.mel_mod, sc.mel_lvb, sc.mel_lva, sc.mel_sum,
    )
    mod = tuple(int(sc.mel_mod[j]) for j in range(13))
    deltas = tuple(m - o for m, o in zip(mod, orig))
    lv_b = tuple(int(sc.mel_lvb[i]) for i in range(g_count))
    lv_a = tuple(int(sc.mel_lva[i]) for i in range(g_count))
    lv1_b = int(sc.mel_sum[1])
    lv1_a = int(sc.mel_sum[2])
    return NoteModifyResult(
        original_notes=orig,
        modified_notes=mod,
        deltas=deltas,
        notes_moved=int(sc.mel_sum[0]),
        budget=max(0, int(budget)),
        concerto_levels_before=lv_b,
        concerto_levels_after=lv_a,
        lv1_count_before=lv1_b,
        lv1_count_after=lv1_a,
        total_groups=g_count,
        all_lv1_before=(g_count > 0 and lv1_b == g_count),
        all_lv1_after=(g_count > 0 and lv1_a == g_count),
        extra_levels_after=int(sc.mel_sum[3]),
    )


def _pack_core_common(core, sc: _ThreadScratch):
    h_rows = sc.h_rows
    H = core.H
    h_count = len(H)
    for i, r in enumerate(H):
        off = i * 5
        h_rows[off] = r[0]
        h_rows[off + 1] = r[1]
        h_rows[off + 2] = r[2]
        h_rows[off + 3] = r[3]
        h_rows[off + 4] = r[4]

    p_off = sc.pool_offsets
    p_tgt = sc.pool_targets
    cur = 0
    p_off[0] = 0
    for i, pool in enumerate(core.pools):
        for t in pool:
            p_tgt[cur] = t
            cur += 1
        p_off[i + 1] = cur

    scalars = sc.scalars
    scalars[0] = PHASE_TO_ID[core.phase]
    scalars[1] = core.node
    scalars[2] = core.floor
    scalars[3] = core.shopOrdinal
    scalars[4] = RETURN_TO_ID[core.shopReturnPhase]
    scalars[5] = core.coins
    scalars[6] = 1 if core.freeEnhance else 0
    scalars[7] = core.paidIndex
    scalars[8] = core.restocks
    scalars[9] = 1 if core.firstInitial else 0
    scalars[10] = 1 if core.P else 0
    scalars[11] = 1 if core.Q else 0
    scalars[12] = core.h
    scalars[13] = core.cap
    scalars[14] = core.k
    scalars[15] = core.eventId
    src = core.source
    if src is not None:
        scalars[16] = 1
        scalars[17] = RARITY_TO_ID[src.rarity]
        scalars[18] = MODE_TO_ID[src.roleMode]
        scalars[19] = src.boundRole
        scalars[20] = RETURN_TO_ID[src.returnPhase]
        scalars[21] = 1 if src.rerollAllowed else 0
    else:
        scalars[16] = 0
        scalars[17] = 0
        scalars[18] = 0
        scalars[19] = 0
        scalars[20] = 0
        scalars[21] = 0

    stk = core.stock
    sc.stock[0] = stk[0][0]
    sc.stock[1] = stk[0][1]
    sc.stock[2] = stk[0][2]
    sc.stock[3] = stk[1][0]
    sc.stock[4] = stk[1][1]
    sc.stock[5] = stk[1][2]

    offer = core.offer
    offer_count = len(offer)
    o_buf = sc.offer_rows
    for i, c in enumerate(offer):
        off = i * 7
        o_buf[off] = c[0]
        o_buf[off + 1] = c[1]
        o_buf[off + 2] = c[2]
        o_buf[off + 3] = c[3]
        o_buf[off + 4] = c[4]
        o_buf[off + 5] = c[5]
        o_buf[off + 6] = c[6]

    return h_count, offer_count


def encode_pure_actions_fast(core, pure_acts: Sequence) -> np.ndarray:
    """C++17 极速编码 pure_rows [P, 958] float32（与 encode_pure_actions_flex 误差 <1e-6）。"""
    lib = _get_lib()
    pure_acts = tuple(pure_acts)
    n_p = len(pure_acts)
    if n_p == 0:
        return np.empty((0, PURE_FEATURE_DIM), dtype=np.float32)
    if lib is None or n_p > 32 or len(core.H) > 64:
        from .env import encode_pure_actions_flex
        return encode_pure_actions_flex(core, pure_acts)

    sc = _scratch()
    h_count, offer_count = _pack_core_common(core, sc)
    eb_n, eb_gf, eb_pr = _pack_belief(core.eBel, sc)
    cb_n, cb_gf, cb_pr = _pack_belief(core.cBel, sc)

    seen_n = len(core.seen)
    for i, ev in enumerate(core.seen):
        sc.seen_events[i] = ev
    ev_opt_n = len(core.eventOptions)
    for i, opt in enumerate(core.eventOptions):
        sc.ev_options[i] = opt

    pa_buf = sc.pure_act_rows
    for i, a in enumerate(pure_acts):
        off = i * 4
        pa_buf[off] = PURE_KIND_TO_ID[a.kind]
        pa_buf[off + 1] = a.index
        pa_buf[off + 2] = a.price
        pa_buf[off + 3] = a.type

    out = np.empty((n_p, PURE_FEATURE_DIM), dtype=np.float32)
    lib.stella_encode_pure_actions(
        h_count, sc.h_rows, sc.pool_offsets, sc.pool_targets,
        eb_n, eb_gf, eb_pr, cb_n, cb_gf, cb_pr,
        sc.scalars, sc.stock,
        offer_count, sc.offer_rows,
        seen_n, sc.seen_events,
        ev_opt_n, sc.ev_options,
        n_p, pa_buf,
        out.ctypes.data_as(_C_FLOAT_P),
    )
    return out


def encode_joint_menu_fast(
    state,
    actions: Sequence,
    rules,
    budget: ModifierBudget,
    *,
    pure_legal_actions_fn=None,
) -> dict[str, np.ndarray]:
    """单次 C++17 融合调用直接产出完整 {pure_rows, joint_to_pure, cond_state[160], cond_actions[A,80]}。"""
    lib = _get_lib()
    core = state.core
    actions = tuple(actions)
    n_a = len(actions)

    # PAGE / ENHANCE_PAGE 阶段 world.legal_actions 与 sim.legal_actions(core) 完全同源，直接复用免重算
    phase = core.phase
    if phase in ("PAGE", "ENHANCE_PAGE") and (
        pure_legal_actions_fn is None or pure_legal_actions_fn is _get_default_pure_legal_fn()
    ):
        pure_acts = actions
        same_as_pure = True
    else:
        if pure_legal_actions_fn is None:
            pure_legal_actions_fn = _get_default_pure_legal_fn()
        pure_acts = tuple(pure_legal_actions_fn(core))
        same_as_pure = False
    n_p = len(pure_acts)

    if lib is None or n_p > 32 or n_a > 32 or len(core.H) > 64 or len(state.goods) > 16:
        from .features_joint import encode_joint_menu
        return encode_joint_menu(
            state, actions, rules, budget, pure_legal_actions_fn=pure_legal_actions_fn, use_fast_cpp=False
        )

    sc = _scratch()
    h_count, offer_count = _pack_core_common(core, sc)
    eb_n, eb_gf, eb_pr = _pack_belief(core.eBel, sc)
    cb_n, cb_gf, cb_pr = _pack_belief(core.cBel, sc)

    s_notes = state.notes
    c_notes = sc.notes
    for j in range(13):
        c_notes[j] = s_notes[j]

    seen_n = len(core.seen)
    for i, ev in enumerate(core.seen):
        sc.seen_events[i] = ev
    ev_opt_n = len(core.eventOptions)
    for i, opt in enumerate(core.eventOptions):
        sc.ev_options[i] = opt

    goods = state.goods
    g_n = len(goods)
    g_buf = sc.goods_rows
    for i, g in enumerate(goods):
        off = i * 6
        g_buf[off] = g.sid
        g_buf[off + 1] = 1 if g.type == "note" else 0
        g_buf[off + 2] = g.note_id
        g_buf[off + 3] = g.quantity
        g_buf[off + 4] = g.price
        g_buf[off + 5] = g.base_price

    pa_buf = sc.pure_act_rows
    ja_buf = sc.action_rows
    j2p_i32 = sc.j2p_i32
    if same_as_pure:
        joint_to_pure = np.arange(n_a, dtype=np.int64)
        for i, a in enumerate(actions):
            off = i * 4
            k = a.kind
            pa_buf[off] = PURE_KIND_TO_ID[k]
            pa_buf[off + 1] = a.index
            pa_buf[off + 2] = a.price
            pa_buf[off + 3] = a.type
            ja_buf[off] = JOINT_KIND_TO_ID.get(k, 0)
            ja_buf[off + 1] = a.index
            ja_buf[off + 2] = a.price
            ja_buf[off + 3] = a.type
            j2p_i32[i] = i
    else:
        pure_idx_by_sig = {}
        for i, a in enumerate(pure_acts):
            off = i * 4
            pa_buf[off] = PURE_KIND_TO_ID[a.kind]
            pa_buf[off + 1] = a.index
            pa_buf[off + 2] = a.price
            pa_buf[off + 3] = a.type
            pure_idx_by_sig[(a.kind, a.index, a.price, a.type)] = i

        joint_to_pure = np.empty(n_a, dtype=np.int64)
        for i, a in enumerate(actions):
            off = i * 4
            ja_buf[off] = JOINT_KIND_TO_ID.get(a.kind, 0)
            ja_buf[off + 1] = a.index
            ja_buf[off + 2] = a.price
            ja_buf[off + 3] = a.type
            p_idx = pure_idx_by_sig.get((a.kind, a.index, a.price, a.type), -1)
            joint_to_pure[i] = p_idx
            j2p_i32[i] = p_idx

    setup = state.setup
    main_disc_ids = tuple(int(d) for d in setup.main_disc_ids)
    (g_count, c_goff, c_toff, c_rni, c_rcnt), c_drop = _pack_setup_rules_cached(
        id(rules),
        main_disc_ids,
        str(getattr(setup, "tower", "")),
        getattr(setup, "lead_element", None),
        rules,
        setup,
    )

    if n_p > 0:
        out_pure = np.empty((n_p, PURE_FEATURE_DIM), dtype=np.float32)
    else:
        out_pure = np.zeros((1, PURE_FEATURE_DIM), dtype=np.float32)
    out_state = np.empty(COND_STATE_DIM, dtype=np.float32)
    out_actions = np.empty((n_a, COND_ACTION_DIM), dtype=np.float32)

    lib.stella_encode_joint_menu_fused(
        h_count, sc.h_rows, sc.pool_offsets, sc.pool_targets,
        eb_n, eb_gf, eb_pr, cb_n, cb_gf, cb_pr,
        sc.notes, c_drop,
        g_count, c_goff, c_toff, c_rni, c_rcnt,
        sc.scalars, sc.stock,
        int(budget.pot_budget), int(budget.note_budget),
        offer_count, sc.offer_rows,
        seen_n, sc.seen_events,
        ev_opt_n, sc.ev_options,
        g_n, g_buf,
        n_p, pa_buf,
        n_a, ja_buf, j2p_i32,
        out_pure.ctypes.data_as(_C_FLOAT_P),
        out_state.ctypes.data_as(_C_FLOAT_P),
        out_actions.ctypes.data_as(_C_FLOAT_P),
    )

    return {
        "pure_rows": out_pure,
        "joint_to_pure": joint_to_pure,
        "cond_state": out_state,
        "cond_actions": out_actions,
    }
