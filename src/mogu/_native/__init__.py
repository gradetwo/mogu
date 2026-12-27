"""Optional zero-dependency C99 ctypes accelerator for Mogu hot kernels.

Automatically loads ``_mogu_fast.so`` (compiling it once via ``gcc -O3 -shared -fPIC`` if a C
compiler is available and the shared library is missing or older than ``mogu_fast.c``).
If compilation or loading fails on any platform, all callers fall back cleanly to NumPy/Python.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import os
import subprocess
import tempfile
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
                fd, tmp_name = tempfile.mkstemp(
                    dir=str(_SO.parent), prefix=".mogu_fast.", suffix=".so.tmp"
                )
                os.close(fd)
                tmp_so = Path(tmp_name)
                try:
                    res = subprocess.run(
                        [cc, "-O3", "-shared", "-fPIC", str(_SRC), "-lm", "-o", str(tmp_so)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=30,
                        check=False,
                    )
                    if res.returncode == 0 and tmp_so.exists():
                        os.replace(tmp_so, _SO)
                    else:
                        tmp_so.unlink(missing_ok=True)
                except Exception:
                    tmp_so.unlink(missing_ok=True)
                    raise
        if not _SO.exists():
            return None
        lib = ctypes.CDLL(str(_SO))
        c_dbl_p = ctypes.c_void_p
        c_int_p = ctypes.c_void_p
        c_u8_p = ctypes.c_void_p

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

        lib.raster_ribbon_c.argtypes = [
            c_dbl_p, c_int_p, c_int_p, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, c_u8_p,
        ]
        lib.raster_ribbon_c.restype = None

        lib.resample_polyline_c.argtypes = [
            c_dbl_p, ctypes.c_int, ctypes.c_int, c_dbl_p,
        ]
        lib.resample_polyline_c.restype = ctypes.c_int

        lib.stroke_ribbon_sweep_c.argtypes = [
            c_dbl_p, c_dbl_p, c_dbl_p, ctypes.c_int,
            ctypes.c_double, ctypes.c_int, ctypes.c_int,
            c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, ctypes.c_int,
        ]
        lib.stroke_ribbon_sweep_c.restype = ctypes.c_int

        lib.smooth_polyline_c.argtypes = [
            c_dbl_p, ctypes.c_int,
            ctypes.c_int,
            c_dbl_p,
        ]
        lib.smooth_polyline_c.restype = ctypes.c_int

        lib.rdp_simplify_c.argtypes = [
            c_dbl_p, ctypes.c_int,
            ctypes.c_double,
            c_dbl_p,
        ]
        lib.rdp_simplify_c.restype = ctypes.c_int

        lib.fit_cubic_beziers_c.argtypes = [
            c_dbl_p, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            c_dbl_p, ctypes.c_int,
            c_int_p, ctypes.c_int,
            c_int_p,
        ]
        lib.fit_cubic_beziers_c.restype = ctypes.c_int

        lib.simplify_and_fit_em_c.argtypes = [
            c_dbl_p, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            c_dbl_p, c_int_p,
            c_dbl_p, ctypes.c_int, c_int_p,
            c_int_p, ctypes.c_int, c_int_p,
            c_int_p, c_dbl_p,
        ]
        lib.simplify_and_fit_em_c.restype = ctypes.c_int

        c_flt_p = ctypes.c_void_p
        lib.normal_radii_px_c.argtypes = [
            c_u8_p, ctypes.c_int, ctypes.c_int,
            c_flt_p,
            c_dbl_p, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            c_dbl_p, c_dbl_p,
        ]
        lib.normal_radii_px_c.restype = ctypes.c_int

        lib.trace_skeleton_branches_c.argtypes = [
            c_u8_p, ctypes.c_int, ctypes.c_int,
            c_dbl_p, c_dbl_p, c_int_p,
            ctypes.c_int, c_int_p,
            c_int_p, c_int_p, c_int_p, c_int_p, c_dbl_p,
            ctypes.c_int, c_int_p,
            c_dbl_p, ctypes.c_int, c_int_p,
        ]
        lib.trace_skeleton_branches_c.restype = ctypes.c_int

        lib.stroke_morphology_metrics_c.argtypes = [
            c_dbl_p, ctypes.c_int,
            c_dbl_p, ctypes.c_int,
            c_dbl_p,
        ]
        lib.stroke_morphology_metrics_c.restype = ctypes.c_int

        lib.clean_simple_polygon_c.argtypes = [
            c_dbl_p, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_int,
            c_dbl_p,
        ]
        lib.clean_simple_polygon_c.restype = ctypes.c_int

        lib.skeletonize_zhang_suen_c.argtypes = [
            c_u8_p, ctypes.c_int, ctypes.c_int, c_u8_p,
        ]
        lib.skeletonize_zhang_suen_c.restype = ctypes.c_int

        lib.simplify_closed_contour_c.argtypes = [
            c_dbl_p, ctypes.c_int, ctypes.c_double, c_dbl_p,
        ]
        lib.simplify_closed_contour_c.restype = ctypes.c_int

        lib.contour_nesting_depths_c.argtypes = [
            c_dbl_p, c_int_p, ctypes.c_int, c_int_p,
        ]
        lib.contour_nesting_depths_c.restype = ctypes.c_int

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
    if ga_c.ndim != 2 or gb_c.ndim != 2 or ga_c.shape[1] != 2 or gb_c.shape[1] != 2:
        return None
    na, nb = int(ga_c.shape[0]), int(gb_c.shape[0])
    if na <= 0 or nb <= 0 or ma_c.size != na or mb_c.size != nb:
        return None
    max_path = na + nb + 2
    out_i = np.empty(max_path, dtype=np.int32)
    out_j = np.empty(max_path, dtype=np.int32)
    total_cost = ctypes.c_double(0.0)
    plen = lib.curve_dtw_c(
        ga_c.ctypes.data,
        ma_c.ctypes.data,
        na,
        gb_c.ctypes.data,
        mb_c.ctypes.data,
        nb,
        float(pen_penalty),
        out_i.ctypes.data,
        out_j.ctypes.data,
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
    if pts_c.ndim != 2 or pts_c.shape[1] != 2 or ctrl_c.ndim != 2 or ctrl_c.shape[1] != 2:
        return None
    if W_c.ndim != 2 or W_c.shape != (int(ctrl_c.shape[0]) + 3, 2):
        return None
    out = np.empty_like(pts_c)
    lib.tps_eval_c(
        pts_c.ctypes.data,
        int(pts_c.shape[0]),
        ctrl_c.ctypes.data,
        int(ctrl_c.shape[0]),
        W_c.ctypes.data,
        out.ctypes.data,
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
        if int(w_c.size) != n:
            return None
        w_ptr = w_c.ctypes.data
    else:
        w_ptr = 0
    med = ctypes.c_double(0.0)
    mad = ctypes.c_double(0.0)
    q10 = ctypes.c_double(0.0)
    q90 = ctypes.c_double(0.0)
    neff = ctypes.c_double(0.0)
    lib.robust_summary_c(
        v_c.ctypes.data,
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
        arr.ctypes.data,
        n_in,
        float(cusp_angle_deg),
        float(max_err_upm),
        out_x.ctypes.data,
        out_y.ctypes.data,
        out_on.ctypes.data,
        max_out,
    )
    if n_out < 3:
        return []
    xs = np.round(out_x[:n_out], 2).tolist()
    ys = np.round(out_y[:n_out], 2).tolist()
    ons = [bool(v) for v in out_on[:n_out].tolist()]
    return list(zip(xs, ys, ons))


def raster_ribbon_native(
    pts_flat: np.ndarray,
    offsets: np.ndarray,
    radii: np.ndarray,
    mid_x: float,
    mid_y: float,
    scale_to_px: float,
    size: int,
) -> np.ndarray | None:
    lib = _load_native_lib()
    if lib is None:
        return None
    pts_c = np.ascontiguousarray(pts_flat, dtype=np.float64)
    off_c = np.ascontiguousarray(offsets, dtype=np.int32)
    rad_c = np.ascontiguousarray(radii, dtype=np.int32)
    if int(size) <= 0:
        raise ValueError(f"raster_ribbon_native: size must be > 0, got {size}")
    if pts_c.ndim != 2 or pts_c.shape[1] != 2:
        raise ValueError(f"raster_ribbon_native: pts_flat must have shape (N, 2), got {pts_c.shape}")
    if off_c.size < rad_c.size + 1:
        raise ValueError(f"raster_ribbon_native: offsets length {off_c.size} < radii+1 ({rad_c.size + 1})")
    grid = np.zeros((int(size), int(size)), dtype=np.uint8)
    lib.raster_ribbon_c(
        pts_c.ctypes.data,
        off_c.ctypes.data,
        rad_c.ctypes.data,
        int(rad_c.size),
        float(mid_x),
        float(mid_y),
        float(scale_to_px),
        int(size),
        grid.ctypes.data,
    )
    return grid.astype(bool)


def resample_polyline_native(pts: np.ndarray, n_out: int) -> np.ndarray | None:
    lib = _load_native_lib()
    if lib is None:
        return None
    pts_c = np.ascontiguousarray(pts, dtype=np.float64)
    if pts_c.ndim != 2 or pts_c.shape[0] <= 0 or pts_c.shape[1] < 2 or n_out <= 0:
        return np.zeros((0, 2), dtype=np.float64)
    if pts_c.shape[1] > 2:
        pts_c = np.ascontiguousarray(pts_c[:, :2], dtype=np.float64)
    out = np.empty((n_out, 2), dtype=np.float64)
    res = lib.resample_polyline_c(
        pts_c.ctypes.data,
        int(pts_c.shape[0]),
        int(n_out),
        out.ctypes.data,
    )
    if res <= 0:
        return None
    return out


def stroke_ribbon_sweep_native(
    pts_in: np.ndarray,
    wl_in: np.ndarray,
    wr_in: np.ndarray,
    max_chord_em: float,
    *,
    do_densify: bool = True,
    corner_widen: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    lib = _load_native_lib()
    if lib is None:
        return None
    pts_c = np.ascontiguousarray(pts_in, dtype=np.float64)
    wl_c = np.ascontiguousarray(wl_in, dtype=np.float64)
    wr_c = np.ascontiguousarray(wr_in, dtype=np.float64)
    if pts_c.ndim != 2 or pts_c.shape[1] != 2:
        raise ValueError(f"stroke_ribbon_sweep_native: pts_in must have shape (N, 2), got {pts_c.shape}")
    n_in = int(pts_c.shape[0])
    if n_in < 2:
        return None
    if wl_c.size < n_in or wr_c.size < n_in:
        raise ValueError(f"stroke_ribbon_sweep_native: width arrays ({wl_c.size}, {wr_c.size}) shorter than n_in={n_in}")
    if do_densify:
        diffs = np.diff(pts_c, axis=0)
        dists = np.hypot(diffs[:, 0], diffs[:, 1])
        denom = max(1.0, float(max_chord_em))
        max_out = int(np.sum(np.maximum(1, np.ceil(dists / denom)))) + 2
    else:
        max_out = n_in
    pts_out = np.empty((max_out, 2), dtype=np.float64)
    tang_out = np.empty((max_out, 2), dtype=np.float64)
    left_out = np.empty((max_out, 2), dtype=np.float64)
    right_out = np.empty((max_out, 2), dtype=np.float64)
    n_out = lib.stroke_ribbon_sweep_c(
        pts_c.ctypes.data,
        wl_c.ctypes.data,
        wr_c.ctypes.data,
        n_in,
        float(max_chord_em),
        1 if do_densify else 0,
        1 if corner_widen else 0,
        pts_out.ctypes.data,
        tang_out.ctypes.data,
        left_out.ctypes.data,
        right_out.ctypes.data,
        max_out,
    )
    if n_out < 2:
        return None
    return pts_out[:n_out], tang_out[:n_out], left_out[:n_out], right_out[:n_out]


def smooth_polyline_native(pts: Any, passes: int = 1) -> list[tuple[float, float]] | None:
    lib = _load_native_lib()
    if lib is None:
        return None
    arr = np.ascontiguousarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] < 2:
        return []
    if arr.shape[1] > 2:
        arr = np.ascontiguousarray(arr[:, :2], dtype=np.float64)
    n_in = int(arr.shape[0])
    out = np.empty((n_in, 2), dtype=np.float64)
    m = lib.smooth_polyline_c(arr.ctypes.data, n_in, int(passes), out.ctypes.data)
    if m < 0:
        return None
    if m == 0:
        return []
    return list(zip(out[:m, 0].tolist(), out[:m, 1].tolist()))


def rdp_simplify_native(pts: Any, epsilon: float) -> list[tuple[float, float]] | None:
    lib = _load_native_lib()
    if lib is None:
        return None
    arr = np.ascontiguousarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] < 2:
        return []
    if arr.shape[1] > 2:
        arr = np.ascontiguousarray(arr[:, :2], dtype=np.float64)
    n_in = int(arr.shape[0])
    out = np.empty((n_in, 2), dtype=np.float64)
    m = lib.rdp_simplify_c(arr.ctypes.data, n_in, float(epsilon), out.ctypes.data)
    if m < 0:
        return None
    if m == 0:
        return []
    return list(zip(out[:m, 0].tolist(), out[:m, 1].tolist()))


def fit_cubic_beziers_native(
    pts: Any,
    max_error: float = 12.0,
    corner_angle_deg: float = 55.0,
    min_corner_leg: float = 18.0,
) -> tuple[list[dict[str, Any]], list[int]] | None:
    lib = _load_native_lib()
    if lib is None:
        return None
    arr = np.ascontiguousarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return [], []
    if arr.shape[1] > 2:
        arr = np.ascontiguousarray(arr[:, :2], dtype=np.float64)
    n_in = int(arr.shape[0])
    max_segs = max(64, n_in * 2)
    out_segs = np.empty((max_segs, 8), dtype=np.float64)
    out_corners = np.empty(n_in, dtype=np.int32)
    n_corners = ctypes.c_int(0)
    n_segs = lib.fit_cubic_beziers_c(
        arr.ctypes.data,
        n_in,
        float(max_error),
        float(corner_angle_deg),
        float(min_corner_leg),
        out_segs.ctypes.data,
        max_segs,
        out_corners.ctypes.data,
        n_in,
        ctypes.byref(n_corners),
    )
    if n_segs < 0:
        return None
    if n_segs == 0:
        return [], out_corners[:n_corners.value].tolist()
    rounded = np.round(out_segs[:n_segs], 2).tolist()
    segments = [
        {
            "p0": [row[0], row[1]],
            "c1": [row[2], row[3]],
            "c2": [row[4], row[5]],
            "p1": [row[6], row[7]],
        }
        for row in rounded
    ]
    return segments, out_corners[:n_corners.value].tolist()


def simplify_and_fit_em_native(
    pts: Any,
    *,
    rdp_epsilon_em: float = 8.0,
    bezier_error_em: float = 14.0,
    min_points: int = 4,
    corner_angle_deg: float = 55.0,
    min_corner_leg_em: float = 18.0,
) -> dict[str, Any] | None:
    lib = _load_native_lib()
    if lib is None:
        return None
    arr = np.ascontiguousarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] < 2:
        return {
            "points": [],
            "bezier": [],
            "turn_pts": [],
            "fit": {
                "n_input": 0, "n_simplified": 0, "n_cubic": 0,
                "rdp_epsilon_em": float(rdp_epsilon_em),
                "bezier_error_em": float(bezier_error_em),
                "max_error_em": 0.0,
            },
        }
    if arr.shape[1] > 2:
        arr = np.ascontiguousarray(arr[:, :2], dtype=np.float64)
    n_in = int(arr.shape[0])
    cap = max(n_in, int(min_points), 4)
    max_segs = max(64, cap * 2)
    out_simp = np.empty((cap, 2), dtype=np.float64)
    out_segs = np.empty((max_segs, 8), dtype=np.float64)
    out_corners = np.empty(cap, dtype=np.int32)
    n_simp = ctypes.c_int(0)
    n_segs = ctypes.c_int(0)
    n_corners = ctypes.c_int(0)
    n_input = ctypes.c_int(0)
    max_err = ctypes.c_double(0.0)
    rc = lib.simplify_and_fit_em_c(
        arr.ctypes.data, n_in,
        float(rdp_epsilon_em), float(bezier_error_em), int(min_points),
        float(corner_angle_deg), float(min_corner_leg_em),
        out_simp.ctypes.data, ctypes.byref(n_simp),
        out_segs.ctypes.data, max_segs, ctypes.byref(n_segs),
        out_corners.ctypes.data, cap, ctypes.byref(n_corners),
        ctypes.byref(n_input), ctypes.byref(max_err),
    )
    if rc < 0:
        return None
    ns = int(n_simp.value)
    ng = int(n_segs.value)
    nc = int(n_corners.value)
    ni = int(n_input.value)
    if ni < 2:
        pts_list = out_simp[:ns].tolist()
        return {
            "points": pts_list,
            "bezier": [],
            "turn_pts": [],
            "fit": {
                "n_input": ni, "n_simplified": ns, "n_cubic": 0,
                "rdp_epsilon_em": rdp_epsilon_em,
                "bezier_error_em": bezier_error_em,
                "max_error_em": 0.0,
            },
        }
    simp_rounded = np.round(out_simp[:ns], 2).tolist()
    if ng > 0:
        seg_rows = np.round(out_segs[:ng], 2).tolist()
        bezier = [
            {
                "p0": [r[0], r[1]],
                "c1": [r[2], r[3]],
                "c2": [r[4], r[5]],
                "p1": [r[6], r[7]],
            }
            for r in seg_rows
        ]
    else:
        bezier = []
    corners_list = out_corners[:nc].tolist()
    turn_pts = [simp_rounded[i] for i in corners_list if 0 < i < ns - 1]
    return {
        "points": simp_rounded,
        "bezier": bezier,
        "turn_pts": turn_pts,
        "fit": {
            "n_input": ni,
            "n_simplified": ns,
            "n_cubic": ng,
            "rdp_epsilon_em": float(rdp_epsilon_em),
            "bezier_error_em": float(bezier_error_em),
            "max_error_em": round(float(max_err.value), 3),
        },
    }


def normal_radii_px_native(
    canvas: np.ndarray,
    pts_px: list[tuple[float, float]] | np.ndarray,
    *,
    step: float = 0.5,
    max_r: float = 26.0,
    dist: np.ndarray | None = None,
    max_dist_factor: float = 1.5,
) -> tuple[list[float], list[float]] | None:
    lib = _load_native_lib()
    if lib is None:
        return None
    if len(pts_px) == 0:
        return [], []
    c_u8 = np.ascontiguousarray(canvas, dtype=np.uint8)
    if c_u8.ndim != 2:
        return None
    h, w = int(c_u8.shape[0]), int(c_u8.shape[1])
    pts_arr = np.ascontiguousarray(pts_px, dtype=np.float64)
    if pts_arr.ndim != 2 or pts_arr.shape[1] < 2:
        return None
    if pts_arr.shape[1] > 2:
        pts_arr = np.ascontiguousarray(pts_arr[:, :2], dtype=np.float64)
    n = int(pts_arr.shape[0])
    dist_ptr = 0
    dist_f32 = None
    if dist is not None:
        dist_f32 = np.ascontiguousarray(dist, dtype=np.float32)
        if dist_f32.shape != (h, w):
            return None
        dist_ptr = dist_f32.ctypes.data
    out_l = np.empty(n, dtype=np.float64)
    out_r = np.empty(n, dtype=np.float64)
    rc = lib.normal_radii_px_c(
        c_u8.ctypes.data, h, w,
        dist_ptr,
        pts_arr.ctypes.data, n,
        float(step), float(max_r), float(max_dist_factor),
        out_l.ctypes.data, out_r.ctypes.data,
    )
    if rc < 0:
        return None
    return out_l.tolist(), out_r.tolist()


def trace_skeleton_branches_native(
    skeleton: np.ndarray,
) -> tuple[list[tuple[float, float, bool]], list[tuple[int | None, int | None, list[tuple[float, float]], float]]] | None:
    lib = _load_native_lib()
    if lib is None:
        return None
    sk = np.ascontiguousarray(skeleton > 0, dtype=np.uint8)
    if sk.ndim != 2 or sk.size == 0:
        return [], []
    h, w = int(sk.shape[0]), int(sk.shape[1])
    n_on = int(np.count_nonzero(sk))
    if n_on == 0:
        return [], []
    max_nodes = max(64, n_on + 16)
    max_branches = max(128, n_on * 2 + 32)
    max_pts = max(256, n_on * 4 + 64)
    node_cx = np.empty(max_nodes, dtype=np.float64)
    node_cy = np.empty(max_nodes, dtype=np.float64)
    node_junc = np.empty(max_nodes, dtype=np.int32)
    n_nodes = ctypes.c_int(0)
    br_a = np.empty(max_branches, dtype=np.int32)
    br_b = np.empty(max_branches, dtype=np.int32)
    br_off = np.empty(max_branches, dtype=np.int32)
    br_cnt = np.empty(max_branches, dtype=np.int32)
    br_len = np.empty(max_branches, dtype=np.float64)
    n_br = ctypes.c_int(0)
    pts_xy = np.empty((max_pts, 2), dtype=np.float64)
    n_pts = ctypes.c_int(0)
    rc = lib.trace_skeleton_branches_c(
        sk.ctypes.data, h, w,
        node_cx.ctypes.data, node_cy.ctypes.data, node_junc.ctypes.data,
        max_nodes, ctypes.byref(n_nodes),
        br_a.ctypes.data, br_b.ctypes.data, br_off.ctypes.data, br_cnt.ctypes.data, br_len.ctypes.data,
        max_branches, ctypes.byref(n_br),
        pts_xy.ctypes.data, max_pts, ctypes.byref(n_pts),
    )
    if rc < 0:
        return None
    nn = int(n_nodes.value)
    nb = int(n_br.value)
    np_tot = int(n_pts.value)
    nodes_out = [
        (float(node_cx[i]), float(node_cy[i]), bool(node_junc[i]))
        for i in range(nn)
    ]
    pts_list = [tuple(p) for p in pts_xy[:np_tot].tolist()]
    branches_out = []
    for i in range(nb):
        a = int(br_a[i])
        b = int(br_b[i])
        off = int(br_off[i])
        cnt = int(br_cnt[i])
        branches_out.append((
            a if a >= 0 else None,
            b if b >= 0 else None,
            pts_list[off:off + cnt],
            float(br_len[i]),
        ))
    return nodes_out, branches_out


def stroke_morphology_metrics_native(
    pts: list[list[float]] | np.ndarray,
    env: list[float] | np.ndarray | None,
) -> tuple[float, int, int, float, float, float, float | None, float | None, float | None, int, float | None, float | None] | None:
    lib = _load_native_lib()
    if lib is None:
        return None
    if len(pts) > 0:
        pts_arr = np.ascontiguousarray(pts, dtype=np.float64)
        if pts_arr.ndim != 2 or pts_arr.shape[1] < 2:
            return None
        if pts_arr.shape[1] > 2:
            pts_arr = np.ascontiguousarray(pts_arr[:, :2], dtype=np.float64)
        pts_ptr = pts_arr.ctypes.data
        n_pts = int(pts_arr.shape[0])
    else:
        pts_arr = None
        pts_ptr = 0
        n_pts = 0
    if env is not None and len(env) > 0:
        env_arr = np.ascontiguousarray(env, dtype=np.float64)
        env_ptr = env_arr.ctypes.data
        n_env = int(env_arr.shape[0])
    else:
        env_arr = None
        env_ptr = 0
        n_env = 0
    out = np.empty(12, dtype=np.float64)
    rc = lib.stroke_morphology_metrics_c(pts_ptr, n_pts, env_ptr, n_env, out.ctypes.data)
    if rc < 0:
        return None
    if n_env > 0:
        return (
            float(out[0]), int(out[1]), int(out[2]), float(out[3]), float(out[4]), float(out[5]),
            float(out[6]), float(out[7]), float(out[8]), int(out[9]), float(out[10]), float(out[11]),
        )
    return (
        float(out[0]), int(out[1]), int(out[2]), float(out[3]), float(out[4]), float(out[5]),
        None, None, None, 0, None, None,
    )


def clean_simple_polygon_native(
    pts: list[tuple[float, float]] | np.ndarray,
    *,
    cleanup_radius: float = 0.6,
    min_area: float = 1.0,
    force_ccw: bool = True,
) -> tuple[int, list[tuple[float, float]]] | None:
    """Fast C99 simple-polygon validator & CCW orienter.

    Returns:
        (m, ring) where m > 0 means a clean simple polygon (safe to bypass Shapely),
        (0, []) means degenerate or below min_area (safe to skip),
        None means native unavailable OR complex/spiky/self-intersecting (fallback to Shapely).
    """
    lib = _load_native_lib()
    if lib is None:
        return None
    n = len(pts)
    if n < 3:
        return (0, [])
    if n > 512:
        return None
    arr = np.ascontiguousarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return None
    out = np.empty((n, 2), dtype=np.float64)
    m = int(
        lib.clean_simple_polygon_c(
            arr.ctypes.data,
            n,
            float(cleanup_radius),
            float(min_area),
            1 if force_ccw else 0,
            out.ctypes.data,
        )
    )
    if m < 0:
        return None
    if m == 0:
        return (0, [])
    xs = out[:m, 0].tolist()
    ys = out[:m, 1].tolist()
    return (m, list(zip(xs, ys)))


def skeletonize_zhang_suen_native(mask: np.ndarray) -> np.ndarray | None:
    """Fast C99 active-frontier Zhang-Suen thinning with bit-exact parity."""
    lib = _load_native_lib()
    if lib is None:
        return None
    m_in = np.ascontiguousarray(mask > 0, dtype=np.uint8)
    if m_in.ndim != 2:
        return None
    h, w = int(m_in.shape[0]), int(m_in.shape[1])
    out = np.empty((h, w), dtype=np.uint8)
    rc = int(lib.skeletonize_zhang_suen_c(m_in.ctypes.data, h, w, out.ctypes.data))
    if rc != 0:
        return None
    return out > 0


def simplify_closed_contour_native(
    pts: list[tuple[float, float]],
    tol: float = 0.4,
) -> list[tuple[float, float]] | None:
    lib = _load_native_lib()
    if lib is None:
        return None
    n = len(pts)
    if n < 4 or n > 512:
        return None
    arr = np.ascontiguousarray(pts, dtype=np.float64)
    out = np.empty((n, 2), dtype=np.float64)
    m = int(lib.simplify_closed_contour_c(arr.ctypes.data, n, float(tol), out.ctypes.data))
    if m < 3:
        return None
    return list(zip(out[:m, 0].tolist(), out[:m, 1].tolist()))


def contour_nesting_depths_native(
    contours: list[list[tuple[float, float]]],
) -> list[int] | None:
    lib = _load_native_lib()
    if lib is None or not contours:
        return None
    n_c = len(contours)
    offsets = np.empty(n_c + 1, dtype=np.int32)
    total = 0
    for i, c in enumerate(contours):
        offsets[i] = total
        total += len(c)
    offsets[n_c] = total
    if total == 0:
        return [0] * n_c
    flat = np.empty((total, 2), dtype=np.float64)
    pos = 0
    for c in contours:
        ln = len(c)
        if ln > 0:
            flat[pos:pos + ln] = c
            pos += ln
    depths = np.empty(n_c, dtype=np.int32)
    rc = int(lib.contour_nesting_depths_c(flat.ctypes.data, offsets.ctypes.data, n_c, depths.ctypes.data))
    if rc != 0:
        return None
    return depths.tolist()
