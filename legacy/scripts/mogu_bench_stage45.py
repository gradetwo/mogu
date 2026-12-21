#!/usr/bin/env python3
"""
Benchmark Python vs C++17 OpenMP native kernels for Stage 4 & Stage 5:
  - Stage 4: pairwise candidate scoring (10,000 candidates)
  - Stage 5: real raster bitmap defect auditing (1,000 glyphs at 80x80 uint8)
"""
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import mogu_native_accel as na


def bench_stage4(n=10000, repeats=5):
    rng = np.random.default_rng(2026)
    n_strokes = rng.integers(1, 18, size=n, dtype=np.int32)
    cx = rng.uniform(420, 580, size=n)
    cy = rng.uniform(420, 580, size=n)
    bw = rng.uniform(380, 860, size=n)
    bh = rng.uniform(380, 860, size=n)
    zg = rng.uniform(0.48, 0.88, size=n)
    kj = rng.uniform(-16.0, 8.0, size=n)
    r_min = rng.uniform(2.5, 10.0, size=n)
    r_max = rng.uniform(18.0, 50.0, size=n)
    prov_bonus = rng.choice([0.8, 1.6, 2.4, 3.2], size=n)
    tgt_kj = np.full(n, -7.67, dtype=np.float64)
    tgt_zg = np.full(n, 0.688, dtype=np.float64)

    # Pure Python baseline
    t0 = time.perf_counter()
    py_tot = np.empty(n, dtype=np.float64)
    for i in range(n):
        ns = int(n_strokes[i])
        s = max(55.0, 98.0 - 0.10 * math.hypot(cx[i] - 500.0, cy[i] - 500.0) - (12.0 if max(bw[i], bh[i]) < 420.0 else 0.0))
        b = max(55.0, 96.0 - (14.0 if r_max[i] > 45.0 else 0.0) - (10.0 if r_min[i] < 3.5 else 0.0))
        f = max(55.0, 97.0 - 2.4 * abs(kj[i] - tgt_kj[i]) - 45.0 * abs(zg[i] - tgt_zg[i]))
        r = max(60.0, 96.0 - (15.0 if ns < 2 else 0.0))
        py_tot[i] = min(99.2, 0.28 * s + 0.26 * b + 0.28 * f + 0.18 * r + prov_bonus[i])
    py_ms = (time.perf_counter() - t0) * 1000.0

    # Warm up + C++17 OpenMP batch
    _ = na.score_stage4_candidates_native(n_strokes, cx, cy, bw, bh, zg, kj, r_min, r_max, prov_bonus, tgt_kj, tgt_zg)
    t_runs = []
    for _ in range(repeats):
        t1 = time.perf_counter()
        _, _, _, _, c_tot = na.score_stage4_candidates_native(n_strokes, cx, cy, bw, bh, zg, kj, r_min, r_max, prov_bonus, tgt_kj, tgt_zg)
        t_runs.append((time.perf_counter() - t1) * 1000.0)
    cpp_ms = float(np.median(t_runs))
    max_diff = float(np.max(np.abs(py_tot - c_tot)))
    return py_ms, cpp_ms, py_ms / max(cpp_ms, 1e-6), max_diff


def bench_stage5(n=1000, h=80, w=80, repeats=5):
    rng = np.random.default_rng(2026)
    bitmaps = rng.integers(0, 256, size=(n, h, w), dtype=np.uint8)
    # Create realistic sparse ink distribution (~15% dark pixels)
    bitmaps = np.where(bitmaps < 38, 20, 250).astype(np.uint8)

    # Python/NumPy per-glyph loop (mirrors original Stage 5 audit)
    t0 = time.perf_counter()
    py_ink = np.empty(n, dtype=np.float64)
    for i in range(n):
        arr = bitmaps[i]
        mask = arr < 128
        py_ink[i] = float(np.mean(mask))
        ys, xs = np.nonzero(mask)
        if ys.size > 0:
            _ = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            _ = (float(xs.mean()), float(ys.mean()))
    py_ms = (time.perf_counter() - t0) * 1000.0

    # Warm up + C++17 OpenMP batch
    _ = na.audit_stage5_bitmaps_native(bitmaps, ink_thr=128)
    t_runs = []
    for _ in range(repeats):
        t1 = time.perf_counter()
        c_ink, _, _, _ = na.audit_stage5_bitmaps_native(bitmaps, ink_thr=128)
        t_runs.append((time.perf_counter() - t1) * 1000.0)
    cpp_ms = float(np.median(t_runs))
    max_diff = float(np.max(np.abs(py_ink - c_ink)))
    return py_ms, cpp_ms, py_ms / max(cpp_ms, 1e-6), max_diff


if __name__ == "__main__":
    s4_py, s4_cpp, s4_x, s4_err = bench_stage4()
    s5_py, s5_cpp, s5_x, s5_err = bench_stage5()
    tot_py = s4_py + s5_py
    tot_cpp = s4_cpp + s5_cpp
    print(f"Stage 4 (10,000 candidates): Python {s4_py:.2f} ms -> C++17 {s4_cpp:.3f} ms ({s4_x:.1f}x, max_err={s4_err:.2e})")
    print(f"Stage 5 (1,000x80x80 glyphs): Python {s5_py:.2f} ms -> C++17 {s5_cpp:.3f} ms ({s5_x:.1f}x, max_err={s5_err:.2e})")
    print(f"Combined Stage 4+5 Core:     Python {tot_py:.2f} ms -> C++17 {tot_cpp:.3f} ms ({tot_py/max(tot_cpp,1e-6):.1f}x)")
