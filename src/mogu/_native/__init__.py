"""Optional zero-dependency C99 ctypes accelerator for Mogu hot kernels.

Automatically loads ``_mogu_fast.so`` (compiling it once via ``gcc -O3 -shared -fPIC`` if a C
compiler is available and the shared library is missing or older than ``mogu_fast.c``).
If compilation or loading fails on any platform, all callers fall back cleanly to NumPy/Python.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np

_DIR = Path(__file__).resolve().parent
_SRC = _DIR / "mogu_fast.c"
_SO = _DIR / "_mogu_fast.so"

_LIB: ctypes.CDLL | None = None
_TRIED: bool = False


def _load_native_lib() -> ctypes.CDLL | None:
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    try:
        need_build = not _SO.exists() or (_SRC.exists() and _SRC.stat().st_mtime > _SO.stat().st_mtime)
        if need_build and _SRC.exists():
            cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
            if cc:
                tmp_so = _SO.with_suffix(".so.tmp")
                res = subprocess.run(
                    [cc, "-O3", "-shared", "-fPIC", str(_SRC), "-lm", "-o", str(tmp_so)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=30,
                    check=False,
                )
                if res.returncode == 0 and tmp_so.exists():
                    tmp_so.replace(_SO)
                else:
                    tmp_so.unlink(missing_ok=True)
        if not _SO.exists():
            return None
        lib = ctypes.CDLL(str(_SO))
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        c_int_p = ctypes.POINTER(ctypes.c_int)
        c_u8_p = ctypes.POINTER(ctypes.c_ubyte)

        lib.curve_dtw_c.argtypes = [
            c_dbl_p, c_dbl_p, ctypes.c_int,
            c_dbl_p, c_dbl_p, ctypes.c_int,
            ctypes.c_double,
            c_int_p, c_int_p, ctypes.c_int,
            c_dbl_p,
        ]
        lib.curve_dtw_c.restype = ctypes.c_int

        lib.tps_eval_c.argtypes = [
            c_dbl_p, ctypes.c_int,
            c_dbl_p, ctypes.c_int,
            c_dbl_p,
            c_dbl_p,
        ]
        lib.tps_eval_c.restype = None

        lib.robust_summary_c.argtypes = [
            c_dbl_p, c_dbl_p, ctypes.c_int,
            c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
        ]
        lib.robust_summary_c.restype = None

        lib.fit_quad_bezier_ring_c.argtypes = [
            c_dbl_p, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            c_dbl_p, c_dbl_p, c_u8_p, ctypes.c_int,
        ]
        lib.fit_quad_bezier_ring_c.restype = ctypes.c_int

        _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def native_available() -> bool:
    return _load_native_lib() is not None


def curve_dtw_native(
    ga: np.ndarray, ma: np.ndarray,
    gb: np.ndarray, mb: np.ndarray,
    pen_penalty: float,
) -> tuple[float, list[tuple[int, int]]] | None:
    lib = _load_native_lib()
    if lib is None:
        return None
    ga_c = np.ascontiguousarray(ga, dtype=np.float64)
    ma_c = np.ascontiguousarray(ma, dtype=np.float64)
    gb_c = np.ascontiguousarray(gb, dtype=np.float64)
    mb_c = np.ascontiguousarray(mb, dtype=np.float64)
    na, nb = int(ga_c.shape[0]), int(gb_c.shape[0])
    max_path = na + nb + 2
    out_i = np.empty(max_path, dtype=np.int32)
    out_j = np.empty(max_path, dtype=np.int32)
    total_cost = ctypes.c_double(0.0)
    plen = lib.curve_dtw_c(
        ga_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ma_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        na,
        gb_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        mb_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        nb,
        float(pen_penalty),
        out_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_j.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        max_path,
        ctypes.byref(total_cost),
    )
    if plen <= 0:
        return None
    path = list(zip(out_i[:plen].tolist(), out_j[:plen].tolist()))
    return float(total_cost.value), path


def tps_eval_native(pts: np.ndarray, ctrl: np.ndarray, W: np.ndarray) -> np.ndarray | None:
    lib = _load_native_lib()
    if lib is None:
        return None
    pts_c = np.ascontiguousarray(pts, dtype=np.float64)
    ctrl_c = np.ascontiguousarray(ctrl, dtype=np.float64)
    W_c = np.ascontiguousarray(W, dtype=np.float64)
    out = np.empty_like(pts_c)
    lib.tps_eval_c(
        pts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(pts_c.shape[0]),
        ctrl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(ctrl_c.shape[0]),
        W_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


def robust_summary_native(
    values: Any,
    weights: Any | None = None,
) -> dict[str, float] | None:
    lib = _load_native_lib()
    if lib is None:
        return None
    v_c = np.ascontiguousarray(values, dtype=np.float64)
    n = int(v_c.size)
    if n == 0:
        return {"median": 0.0, "mad": 0.0, "q10": 0.0, "q90": 0.0, "n": 0, "n_eff": 0.0}
    if weights is not None:
        w_c = np.ascontiguousarray(weights, dtype=np.float64)
        w_ptr = w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    else:
        w_ptr = ctypes.POINTER(ctypes.c_double)()
    med = ctypes.c_double(0.0)
    mad = ctypes.c_double(0.0)
    q10 = ctypes.c_double(0.0)
    q90 = ctypes.c_double(0.0)
    neff = ctypes.c_double(0.0)
    lib.robust_summary_c(
        v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        w_ptr,
        n,
        ctypes.byref(med),
        ctypes.byref(mad),
        ctypes.byref(q10),
        ctypes.byref(q90),
        ctypes.byref(neff),
    )
    return {
        "median": round(float(med.value), 4),
        "mad": round(float(mad.value), 4),
        "q10": round(float(q10.value), 4),
        "q90": round(float(q90.value), 4),
        "n": n,
        "n_eff": round(float(neff.value), 3),
    }


def fit_quad_bezier_ring_native(
    ring: Any,
    cusp_angle_deg: float = 55.0,
    max_err_upm: float = 0.8,
) -> list[tuple[float, float, bool]] | None:
    lib = _load_native_lib()
    if lib is None:
        return None
    arr = np.ascontiguousarray(ring, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 2:
        return []
    if arr.shape[1] > 2:
        arr = np.ascontiguousarray(arr[:, :2], dtype=np.float64)
    n_in = int(arr.shape[0])
    max_out = max(32, n_in * 3)
    out_x = np.empty(max_out, dtype=np.float64)
    out_y = np.empty(max_out, dtype=np.float64)
    out_on = np.empty(max_out, dtype=np.uint8)
    n_out = lib.fit_quad_bezier_ring_c(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_in,
        float(cusp_angle_deg),
        float(max_err_upm),
        out_x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_on.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
        max_out,
    )
    if n_out < 3:
        return []
    xs = np.round(out_x[:n_out], 2).tolist()
    ys = np.round(out_y[:n_out], 2).tolist()
    ons = [bool(v) for v in out_on[:n_out].tolist()]
    return list(zip(xs, ys, ons))
