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
