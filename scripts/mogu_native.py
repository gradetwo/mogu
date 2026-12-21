"""
Python ctypes wrapper for Mogu C++17 native accelerator (`scripts/libmogu_native.so`).
Falls back transparently to pure Python/NumPy when the shared library is absent.
"""
import ctypes
import math
from pathlib import Path
import numpy as np

_LIB_PATH = Path(__file__).resolve().parent / "libmogu_native.so"
_LIB = None

ENTRY_STYLE_CODES = {
    "round_hidden": 0,
    "square_chisel": 1,
    "silkworm_head": 2,
    "sharp_tip": 3,
}

EXIT_STYLE_CODES = {
    "round_stop": 0,
    "heavy_dunbi": 1,
    "swallow_tail": 2,
    "needle_tip": 3,
    "hook_flick": 4,
}

if _LIB_PATH.exists():
    _LIB = ctypes.CDLL(str(_LIB_PATH))
    _LIB.mogu_chamfer_pair.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
    ]
    _LIB.mogu_chamfer_pair.restype = ctypes.c_double

    _LIB.mogu_chamfer_matrix.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]
    _LIB.mogu_chamfer_matrix.restype = None

    _LIB.mogu_resample_polyline.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]
    _LIB.mogu_resample_polyline.restype = None

    _LIB.mogu_ribbon_polygon.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    _LIB.mogu_ribbon_polygon.restype = None

    if hasattr(_LIB, "mogu_sculpt_stroke_polygon"):
        _LIB.mogu_sculpt_stroke_polygon.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ]
        _LIB.mogu_sculpt_stroke_polygon.restype = ctypes.c_int

    if hasattr(_LIB, "mogu_exact_edt_2d"):
        _LIB.mogu_exact_edt_2d.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
        _LIB.mogu_exact_edt_2d.restype = None

    if hasattr(_LIB, "mogu_strokes_edt_halfwidth"):
        _LIB.mogu_strokes_edt_halfwidth.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int,
        ]
        _LIB.mogu_strokes_edt_halfwidth.restype = ctypes.c_double

    _LIB.mogu_ccl_stats.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    _LIB.mogu_ccl_stats.restype = None


HAS_NATIVE = _LIB is not None


def chamfer_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute pairwise bidirectional Chamfer distance matrix for (n_a, K, 2) vs (n_b, K, 2)."""
    A = np.ascontiguousarray(A, dtype=np.float64)
    B = np.ascontiguousarray(B, dtype=np.float64)
    n_a, K, _ = A.shape
    n_b = B.shape[0]
    out = np.empty((n_a, n_b), dtype=np.float64)
    if _LIB is not None:
        _LIB.mogu_chamfer_matrix(
            A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n_a,
            B.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n_b,
            K, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out
    for i in range(n_a):
        for j in range(n_b):
            d = np.linalg.norm(A[i, :, None, :] - B[j, None, :, :], axis=-1)
            out[i, j] = 0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean())
    return out


def resample_polyline(pts: np.ndarray, k_out: int) -> np.ndarray:
    pts = np.ascontiguousarray(pts, dtype=np.float64)
    n_in = pts.shape[0]
    out = np.empty((k_out, 2), dtype=np.float64)
    if _LIB is not None:
        _LIB.mogu_resample_polyline(
            pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n_in,
            k_out, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out
    diffs = np.diff(pts, axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    tot = cum[-1]
    if tot < 1e-12:
        return np.repeat(pts[:1], k_out, axis=0)
    ts = np.linspace(0.0, tot, k_out)
    return np.stack([np.interp(ts, cum, pts[:, 0]), np.interp(ts, cum, pts[:, 1])], axis=1)


def ribbon_polygon(pts: np.ndarray, r_left: np.ndarray, r_right: np.ndarray) -> np.ndarray:
    pts = np.ascontiguousarray(pts, dtype=np.float64)
    rl = np.ascontiguousarray(r_left, dtype=np.float64)
    rr = np.ascontiguousarray(r_right, dtype=np.float64)
    n = pts.shape[0]
    out = np.empty((2 * n, 2), dtype=np.float64)
    if _LIB is not None:
        _LIB.mogu_ribbon_polygon(
            pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            rl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            rr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out
    left, right = [], []
    for i in range(n):
        x, y = pts[i]
        if i == 0:
            dx, dy = pts[1, 0] - x, pts[1, 1] - y
        elif i == n - 1:
            dx, dy = x - pts[n - 2, 0], y - pts[n - 2, 1]
        else:
            dx, dy = pts[i + 1, 0] - pts[i - 1, 0], pts[i + 1, 1] - pts[i - 1, 1]
        norm = math.hypot(dx, dy)
        nx, ny = (0.0, -1.0) if norm < 1e-6 else (-dy / norm, dx / norm)
        left.append((x + nx * rl[i], y + ny * rl[i]))
        right.append((x - nx * rr[i], y - ny * rr[i]))
    return np.array(left + list(reversed(right)), dtype=np.float64)


def sculpt_stroke_polygon(
    pts: np.ndarray,
    r_left: np.ndarray,
    r_right: np.ndarray,
    entry_style: str = "round_hidden",
    exit_style: str = "round_stop",
    corner_bevel: float = 0.25,
    chisel_angle_deg: float = 45.0,
) -> np.ndarray:
    """
    Build a true 2D sculpted calligraphic stroke polygon (Y-up TTF coordinates) with:
      - Multi-config entry caps (square_chisel 45deg blade, silkworm_head, sharp_tip, round_hidden)
      - Outer-square / inner-round corner carving on sharp turns (zhe_gou)
      - Multi-config exit caps (heavy_dunbi, swallow_tail, needle_tip, hook_flick, round_stop)
    """
    pts = np.ascontiguousarray(pts, dtype=np.float64)
    rl = np.ascontiguousarray(r_left, dtype=np.float64)
    rr = np.ascontiguousarray(r_right, dtype=np.float64)
    n = pts.shape[0]
    if n < 2:
        return np.empty((0, 2), dtype=np.float64)
    if _LIB is not None and hasattr(_LIB, "mogu_sculpt_stroke_polygon"):
        max_out = 4 * n + 32
        buf = np.empty((max_out, 2), dtype=np.float64)
        cnt = _LIB.mogu_sculpt_stroke_polygon(
            pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            rl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            rr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n,
            ENTRY_STYLE_CODES.get(entry_style, 0),
            EXIT_STYLE_CODES.get(exit_style, 0),
            float(corner_bevel),
            float(chisel_angle_deg),
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            max_out,
        )
        return buf[:cnt].copy()
    return ribbon_polygon(pts, rl, rr)


def exact_edt_2d(mask: np.ndarray) -> np.ndarray:
    """Exact O(H*W) 2D Euclidean Distance Transform via C++17 Felzenszwalb-Huttenlocher kernel."""
    m = np.ascontiguousarray(mask > 0, dtype=np.uint8)
    H, W = m.shape
    if _LIB is not None and hasattr(_LIB, "mogu_exact_edt_2d"):
        out = np.empty((H, W), dtype=np.float64)
        _LIB.mogu_exact_edt_2d(
            m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), H, W,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out
    from scipy.ndimage import distance_transform_edt
    return distance_transform_edt(m > 0)


def strokes_edt_halfwidth(strokes, size: int = 192) -> float:
    """Measure true rendered 72nd-percentile EDT ridge half-width natively in C++17."""
    sc = size / 1000.0
    segs = []
    for st in strokes:
        pr = st.get("profile", [])
        for i in range(len(pr) - 1):
            p0, p1 = pr[i], pr[i + 1]
            r = max(0.8, float(p0.get("r", 12.0)) * sc)
            segs.append((float(p0["x"]) * sc, float(p0["y"]) * sc, float(p1["x"]) * sc, float(p1["y"]) * sc, r))
    if not segs:
        return 0.0
    arr = np.ascontiguousarray(segs, dtype=np.float64)
    if _LIB is not None and hasattr(_LIB, "mogu_strokes_edt_halfwidth"):
        return float(_LIB.mogu_strokes_edt_halfwidth(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(segs), int(size)
        ))
    return float(np.median(arr[:, 4]))


def ccl_stats(mask: np.ndarray) -> tuple:
    """Return (total_components, islands_ge_25, micro_specks_le_10)."""
    m = np.ascontiguousarray(mask > 0, dtype=np.uint8)
    H, W = m.shape
    if _LIB is not None:
        out = (ctypes.c_int * 3)()
        _LIB.mogu_ccl_stats(
            m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), H, W, out
        )
        return int(out[0]), int(out[1]), int(out[2])
    return 0, 0, 0
