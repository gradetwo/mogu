"""Parity and regression tests for C99 native performance kernels."""

from __future__ import annotations

import numpy as np
import pytest

import mogu._native as nat
from mogu.corpus import morphology as morph
from mogu.corpus.stage01 import _normal_radii_px
from mogu.corpus.stroke_geometry import _build_pixel_graph, _cluster_nodes, _trace_branches


pytestmark = pytest.mark.skipif(
    not nat.native_available(),
    reason="Native _mogu_fast.so library not available",
)


def test_normal_radii_px_native_exact_parity():
    rng = np.random.default_rng(123)
    h, w = 128, 128
    binary = np.zeros((h, w), dtype=np.uint8)
    yy, xx = np.ogrid[:h, :w]
    binary[((xx - 64) ** 2 + (yy - 64) ** 2) <= 45**2] = 1
    binary[30:98, 20:108] = 1
    dist = rng.uniform(2.0, 20.0, size=(h, w)).astype(np.float32)

    t = np.linspace(0, 1, 80)
    pts = [(float(22 + 82 * ti), float(64 + 18 * np.sin(4 * ti))) for ti in t]

    rl_nat, rr_nat = _normal_radii_px(binary, pts, dist=dist)
    orig = nat.normal_radii_px_native
    nat.normal_radii_px_native = lambda *a, **kw: None
    try:
        rl_py, rr_py = _normal_radii_px(binary, pts, dist=dist)
    finally:
        nat.normal_radii_px_native = orig

    assert len(rl_nat) == len(rl_py) == len(pts)
    assert len(rr_nat) == len(rr_py) == len(pts)
    assert max(abs(a - b) for a, b in zip(rl_nat, rl_py)) == 0.0
    assert max(abs(a - b) for a, b in zip(rr_nat, rr_py)) == 0.0


def test_trace_skeleton_branches_native_exact_parity():
    skel = np.zeros((160, 160), dtype=np.uint8)
    for y in range(20, 145, 25):
        skel[y, 20:140] = 1
    for x in range(20, 145, 30):
        skel[20:140, x] = 1
    for i in range(100):
        skel[25 + i, 25 + i] = 1

    pts_py, adj_py = _build_pixel_graph(skel > 0)
    nodes_py, pix_to_node_py = _cluster_nodes(pts_py, adj_py)
    branches_py = _trace_branches(nodes_py, adj_py, pix_to_node_py)

    raw_nodes_c, raw_branches_c = nat.trace_skeleton_branches_native(skel)
    assert len(raw_nodes_c) == len(nodes_py)

    def _norm_py(brs):
        out = []
        for b in brs:
            t = tuple((round(x, 4), round(y, 4)) for x, y in b.points)
            out.append((round(b.length, 4), min(t, tuple(reversed(t)))))
        return sorted(out)

    def _norm_c(brs):
        out = []
        for _a, _b, pts_b, blen in brs:
            t = tuple((round(x, 4), round(y, 4)) for x, y in pts_b)
            out.append((round(blen, 4), min(t, tuple(reversed(t)))))
        return sorted(out)

    assert _norm_c(raw_branches_c) == _norm_py(branches_py)


def test_stroke_morphology_metrics_native_exact_parity():
    strokes = []
    for s in range(6):
        t = np.linspace(0, 1, 40)
        x = 80 + 750 * t + 50 * np.sin(5 * t + s)
        y = 120 + 700 * (t**1.15) + 40 * np.cos(4 * t - s)
        pts = [[float(xi), float(yi)] for xi, yi in zip(x, y)]
        env = [float(10.0 + 7.0 * np.sin(np.pi * ti) + 2.0 * np.cos(5 * ti + s)) for ti in t]
        strokes.append(
            {
                "stroke_idx": s,
                "stroke_class": "heng" if s % 2 == 0 else "shu",
                "entry_pt": pts[0],
                "body_pts": pts[1:-1],
                "exit_pt": pts[-1],
                "pressure_envelope": env,
            }
        )

    res_nat = morph.extract_stroke_morphology(strokes)
    orig = nat.stroke_morphology_metrics_native
    nat.stroke_morphology_metrics_native = lambda *a, **kw: None
    try:
        res_py = morph.extract_stroke_morphology(strokes)
    finally:
        nat.stroke_morphology_metrics_native = orig

    assert res_nat == res_py


def test_clean_simple_polygon_native_fast_path_and_fallbacks():
    # Clean CW square -> fast path reverses to CCW
    cw_sq = [(100.0, 100.0), (100.0, 500.0), (500.0, 500.0), (500.0, 100.0)]
    res = nat.clean_simple_polygon_native(cw_sq, cleanup_radius=0.6, min_area=1.0, force_ccw=True)
    assert res is not None
    m, ring = res
    assert m == 4 and len(ring) == 4
    # Signed area must be positive (CCW)
    area = 0.5 * sum(ring[i][0] * ring[(i + 1) % 4][1] - ring[(i + 1) % 4][0] * ring[i][1] for i in range(4))
    assert area > 0

    # Hairline spike -> must return None to fall back to Shapely morphological opening
    sq_spike = [
        (100.0, 100.0), (500.0, 100.0), (500.0, 299.0), (760.0, 299.0),
        (760.0, 300.0), (500.0, 300.0), (500.0, 500.0), (100.0, 500.0),
    ]
    assert nat.clean_simple_polygon_native(sq_spike, cleanup_radius=0.6, min_area=1.0, force_ccw=True) is None

    # Self-intersecting bowtie -> must return None to fall back to Shapely buffer(0)
    bowtie = [(0.0, 0.0), (100.0, 100.0), (100.0, 0.0), (0.0, 100.0)]
    assert nat.clean_simple_polygon_native(bowtie, cleanup_radius=0.0, min_area=1.0, force_ccw=True) is None

    # Tiny degenerate triangle below min_area -> fast skip (0, [])
    tiny = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)]
    assert nat.clean_simple_polygon_native(tiny, cleanup_radius=0.6, min_area=1.0, force_ccw=True) == (0, [])


def test_stage3_parallel_decode_exact_parity():
    import json
    import zlib
    from concurrent.futures import ProcessPoolExecutor
    from mogu.corpus.stage3 import (
        _stage3_decode_chunk,
        _stage3_decode_row_tuple,
        _stage3_worker_init,
    )

    chassis_map = {
        ch: {
            "char": ch, "ids": f"⿰木{ch}", "ids_operator": "⿰",
            "components": ["木", ch], "stroke_count": 4,
            "stroke_order_priors": [], "in_gb2312": True,
        }
        for ch in ("永", "木", "大", "中")
    }
    sample_strokes = [
        {
            "stroke_idx": s,
            "stroke_class": "heng" if s % 2 == 0 else "shu",
            "entry_pt": [150.0, 200.0 + s * 120.0],
            "body_pts": [[450.0, 210.0 + s * 120.0], [700.0, 205.0 + s * 120.0]],
            "exit_pt": [850.0, 200.0 + s * 120.0],
            "polyline": [[150.0, 200.0 + s * 120.0], [450.0, 210.0 + s * 120.0], [850.0, 200.0 + s * 120.0]],
            "pressure_envelope": [10.0, 14.0, 12.0],
            "chord_angle_deg": 2.0,
        }
        for s in range(4)
    ]
    strokes_z = zlib.compress(json.dumps(sample_strokes).encode("utf-8"))
    structural_j = json.dumps({"aspect_ratio": 0.9, "zhonggong_ratio": 0.55})
    style_j = json.dumps({"has_horizontal_stroke": True, "kangjian_deg": 3.5, "thick_thin_ratio": 1.8})
    morph_j = json.dumps({"entry_sharpness": 0.5})
    chars = list(chassis_map.keys())
    rows = [
        (f"r{i}", "kai", f"s{i % 3}", f"m{i % 2}", chars[i % len(chars)], 4, structural_j, style_j, strokes_z, morph_j)
        for i in range(48)
    ]

    seq = [_stage3_decode_row_tuple(rt, chassis_map) for rt in rows]
    chunks = [rows[i:i + 12] for i in range(0, len(rows), 12)]
    par = []
    with ProcessPoolExecutor(max_workers=2, initializer=_stage3_worker_init, initargs=(chassis_map,)) as pool:
        for ch_out in pool.map(_stage3_decode_chunk, chunks):
            par.extend(ch_out)
    assert par == seq


def test_category_skeleton_parallel_exact_parity(tmp_cfg, tmp_repo):
    import json
    from mogu.stats.category import build_category_skeleton
    from tests.conftest import make_sample_ir, save_ir_to_repo

    chars = ["永", "木", "大", "中", "国", "人"]
    for i in range(18):
        ch = chars[i % len(chars)]
        ir = make_sample_ir(char=ch, glyph_id=f"m_a/w_1/{ch}/g{i:03d}")
        save_ir_to_repo(tmp_cfg, tmp_repo, ir, accepted=True)

    def _snapshot():
        out = {}
        d = tmp_cfg.paths.layer1_dir / "kai"
        for p in sorted(d.glob("*.json*")):
            txt = p.read_text(encoding="utf-8")
            if p.suffix == ".json":
                obj = json.loads(txt)
                obj.pop("built_at", None)
                obj.pop("generated_at", None)
                # Wall-clock phase timings are observability metadata and naturally
                # differ between serial/parallel runs; all semantic outputs must match.
                obj.pop("timings_sec", None)
                obj.pop("pass1_cache_hit", None)
                out[p.name] = obj
            else:
                out[p.name] = txt
        return out

    build_category_skeleton(tmp_cfg, tmp_repo, script="kai", full_charset=False, workers=1)
    snap_seq = _snapshot()
    build_category_skeleton(tmp_cfg, tmp_repo, script="kai", full_charset=False, workers=2)
    snap_par = _snapshot()
    assert snap_par == snap_seq


def test_skeletonize_zhang_suen_native_bit_exact():
    from mogu.corpus.stage01 import _skeletonize_fallback

    mask = np.zeros((160, 160), dtype=bool)
    mask[20:42, 20:140] = True
    mask[20:145, 70:92] = True
    for i in range(90):
        mask[45 + i, max(0, 75 - i // 2):min(160, 90 - i // 2)] = True
        mask[45 + i, max(0, 75 + i // 2):min(160, 90 + i // 2)] = True
    sk_nat = nat.skeletonize_zhang_suen_native(mask)
    sk_py = _skeletonize_fallback(mask)
    assert sk_nat is not None
    assert np.array_equal(sk_nat, sk_py)


def test_stroke_geometry_tokens_exact_parity():
    import math
    from mogu.stats.alignment import stroke_geometry_tokens

    t = np.linspace(0, 1, 25)
    st = {
        "centerline_em": [[float(100 + 720 * ti), float(450 + 40 * math.sin(3.5 * ti))] for ti in t],
        "widths_em": [float(18.0 + 16.0 * math.sin(math.pi * ti)) for ti in t],
    }
    tok = stroke_geometry_tokens(st)
    pts = np.asarray(st["centerline_em"], dtype=np.float64)
    ws = np.asarray(st["widths_em"], dtype=np.float64)
    dx, dy = float(pts[-1, 0] - pts[0, 0]), float(pts[-1, 1] - pts[0, 1])
    chord = math.hypot(dx, dy)
    arc = float(np.sum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))))
    mean_w = max(1.0, float(np.mean(ws)))
    p90 = float(np.percentile(ws, 90))
    p10 = max(1.0, float(np.percentile(ws, 10)))
    expected = {
        "chord_angle_deg": round(math.degrees(math.atan2(dy, dx)), 3),
        "arc_chord_ratio": round(arc / max(1.0, chord), 4),
        "thick_thin_ratio": round(p10 / max(1.0, p90), 4),
        "entry_width_ratio": round(float(ws[0]) / mean_w, 4),
        "exit_width_ratio": round(float(ws[-1]) / mean_w, 4),
        "width_mean_em": round(mean_w, 3),
    }
    assert tok == expected


def test_simplify_closed_contour_and_nesting_depths_native():
    # Ring with collinear intermediate points should simplify cleanly while staying simple
    outer = [(0.0, 0.0), (50.0, 0.05), (100.0, 0.0), (100.0, 50.02), (100.0, 100.0), (0.0, 100.0)]
    simp = nat.simplify_closed_contour_native(outer, tol=0.4)
    assert simp is not None
    assert 4 <= len(simp) < len(outer)

    # 3-level nested rings: outer (depth 0), hole (depth 1), island (depth 2)
    r0 = [(0.0, 0.0), (500.0, 0.0), (500.0, 500.0), (0.0, 500.0)]
    r1 = [(50.0, 50.0), (450.0, 50.0), (450.0, 450.0), (50.0, 450.0)]
    r2 = [(150.0, 150.0), (350.0, 150.0), (350.0, 350.0), (150.0, 350.0)]
    r_aside = [(600.0, 0.0), (800.0, 0.0), (800.0, 200.0), (600.0, 200.0)]
    depths = nat.contour_nesting_depths_native([r0, r1, r2, r_aside])
    assert depths == [0, 1, 2, 0]


def test_master_style_pack_parallel_exact_parity(tmp_cfg, tmp_repo):
    from mogu.stats.category import build_category_skeleton
    from mogu.stats.master_style import build_master_style_pack
    from tests.conftest import make_sample_ir, save_ir_to_repo

    chars = ["永", "木", "大", "中", "国", "人"]
    for i in range(18):
        ch = chars[i % len(chars)]
        ir = make_sample_ir(char=ch, glyph_id=f"m_par/w_1/{ch}/g{i:03d}")
        ir["provenance"]["master_id"] = "m_par"
        ir["source"]["master_id"] = "m_par"
        save_ir_to_repo(tmp_cfg, tmp_repo, ir, accepted=True)

    build_category_skeleton(tmp_cfg, tmp_repo, script="kai", full_charset=False, workers=1)
    sp1 = build_master_style_pack(tmp_cfg, tmp_repo, master_id="m_par", workers=1)
    sp2 = build_master_style_pack(tmp_cfg, tmp_repo, master_id="m_par", workers=2)
    sp1.pop("built_at", None)
    sp2.pop("built_at", None)
    assert sp1 == sp2
