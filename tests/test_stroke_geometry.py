"""Tests for skeleton-graph stroke merging, RDP simplification and cubic Bézier fitting."""
from __future__ import annotations

import math
import zlib
import json

import cv2
import numpy as np
import pytest

from mogu.corpus.bridge import stage2_row_to_glyph_ir
from mogu.corpus.stage01 import extract_stage1_from_mask
from mogu.corpus.stage2 import canonicalize_stroke_direction, optimize_stage1_features
from mogu.corpus.stroke_geometry import (
    extract_merged_strokes,
    fit_cubic_beziers,
    rdp_simplify,
    simplify_and_fit_em,
)
from mogu.font.outlines import stroke_ir_to_polygon


def _draw_shi() -> np.ndarray:
    mask = np.zeros((80, 80), dtype=np.uint8)
    cv2.line(mask, (15, 20), (65, 20), 1, 5)
    cv2.line(mask, (40, 10), (40, 72), 1, 5)
    return mask.astype(bool)


def _draw_bu() -> np.ndarray:
    mask = np.zeros((120, 120), dtype=np.uint8)
    cv2.line(mask, (25, 30), (95, 30), 1, 9)   # heng
    cv2.line(mask, (58, 30), (22, 92), 1, 9)   # pie
    cv2.line(mask, (62, 22), (70, 98), 1, 9)   # shu
    cv2.line(mask, (78, 55), (98, 82), 1, 9)   # dian
    return mask.astype(bool)


def test_rdp_and_cubic_bezier_fit_accuracy():
    x = np.linspace(0.0, 100.0, 41)
    pts = [(float(xi), float(40.0 + 0.004 * (xi - 50.0) ** 2)) for xi in x]
    simplified = rdp_simplify(pts, 1.0)
    assert len(simplified) < len(pts)
    assert simplified[0] == pts[0] and simplified[-1] == pts[-1]

    segs, _corners = fit_cubic_beziers(simplified, max_error=2.0, min_corner_leg=1.0)
    assert len(segs) >= 1
    assert segs[0]["p0"] == [round(simplified[0][0], 2), round(simplified[0][1], 2)]
    assert segs[-1]["p1"] == [round(simplified[-1][0], 2), round(simplified[-1][1], 2)]
    # Dense samples from the fitted curve should track the source curve closely.
    curve = []
    for seg in segs:
        p0 = np.array(seg["p0"]); c1 = np.array(seg["c1"]); c2 = np.array(seg["c2"]); p1 = np.array(seg["p1"])
        for t in np.linspace(0.0, 1.0, 9):
            mt = 1.0 - t
            curve.append(mt ** 3 * p0 + 3 * mt * mt * t * c1 + 3 * mt * t * t * c2 + t ** 3 * p1)
    for p in simplified:
        assert min(float(np.linalg.norm(np.asarray(p) - q)) for q in curve) < 4.0

    # A straight line is represented by one cubic rather than many short segments.
    straight = [(0.0, 0.0), (20.0, 10.0), (40.0, 20.0), (60.0, 30.0)]
    segs2, corners2 = fit_cubic_beziers(straight, max_error=1.0, min_corner_leg=1.0)
    assert len(segs2) == 1 and corners2 == []


def test_skeleton_graph_merges_crossing_strokes_into_four():
    mask = _draw_bu()
    fp = extract_stage1_from_mask(mask, "不", "kai", {"ids_operator": "⿸", "stroke_count": 4})
    assert fp is not None
    strokes = fp["stroke_keypoints"]
    assert len(strokes) == 4
    geom = fp["skeleton_stats"]["stroke_geometry"]
    assert geom["chains_before_normalize"] >= 4
    assert geom["chains_after_normalize"] == 4
    assert geom["expected_stroke_count"] == 4

    # The horizontal stroke must pass straight through the junction cluster, not detour to
    # an off-centre junction centroid.
    heng = next(s for s in strokes if s["stroke_class"] == "heng")
    ys = [p[1] for p in heng["centerline_simplified"]]
    assert max(ys) - min(ys) < 8.0
    assert len(heng["body_samples"]) == len(heng["centerline_simplified"]) - 2
    assert heng["centerline_bezier"]
    assert heng["centerline_fit"]["n_simplified"] < heng["centerline_fit"]["n_input"]

    total_points = sum(len(s["centerline_simplified"]) for s in strokes)
    assert total_points <= 32  # sparse semantic control points, not dense pixel skeleton
    assert all(s["width_samples_em"] for s in strokes)


def test_stage1_horizontal_and_vertical_merged():
    fp = extract_stage1_from_mask(_draw_shi(), "十", "kai", {"ids_operator": "single", "stroke_count": 2})
    assert fp is not None
    assert len(fp["stroke_keypoints"]) == 2
    classes = sorted(s["stroke_class"] for s in fp["stroke_keypoints"])
    assert classes == ["heng", "shu"]


def test_dot_fragment_is_pruned_against_expected_count():
    sk = np.zeros((40, 40), dtype=bool)
    cv2.line(sk.view(np.uint8), (5, 20), (35, 20), 1, 1)
    sk[4, 4] = True  # isolated single-pixel fleck
    paths, meta = extract_merged_strokes(sk, expected_strokes=1, script="kai")
    assert len(paths) == 1
    assert meta["drops"] >= 1


def test_stage2_refits_and_reverses_geometry_fields():
    # Reversed heng carrying new simplified/Bezier fields.
    stroke = {
        "stroke_idx": 0,
        "stroke_class": "heng",
        "entry_pt": [800.0, 300.0],
        "exit_pt": [200.0, 300.0],
        "body_samples": [[650.0, 300.0], [350.0, 300.0]],
        "pressure_envelope": [1.0] * 12,
        "r_left_mean": 2.0,
        "r_right_mean": 2.0,
        "centerline_simplified": [[800.0, 300.0], [650.0, 300.0], [350.0, 300.0], [200.0, 300.0]],
        "centerline_bezier": [{"p0": [800.0, 300.0], "c1": [600.0, 300.0], "c2": [400.0, 300.0], "p1": [200.0, 300.0]}],
        "centerline_fit": {"n_simplified": 4, "n_cubic": 1},
        "width_samples_em": [10.0, 20.0, 18.0, 8.0],
    }
    fixed, rev, _ = canonicalize_stroke_direction(stroke)
    assert rev is True
    assert fixed["entry_pt"] == [200.0, 300.0]
    assert fixed["centerline_bezier"][0]["p0"] == [200.0, 300.0]
    assert fixed["centerline_bezier"][0]["p1"] == [800.0, 300.0]
    assert fixed["centerline_simplified"][0] == [200.0, 300.0]

    out = optimize_stage1_features("十", "kai", {}, {}, [stroke])
    fitted = out["stroke_keypoints"][0]
    assert fitted["centerline_bezier"]
    assert fitted["centerline_fit"]["n_cubic"] >= 1
    assert out["prior_log"]["geometry_fit"]["beziers_fitted"] == 1
    assert out["prior_log"]["geometry_fit"]["centerline_points_out"] <= out["prior_log"]["geometry_fit"]["centerline_points_in"]


def test_bridge_carries_simplified_curve_and_font_consumes_it():
    stroke = {
        "stroke_idx": 0,
        "stroke_class": "heng",
        "entry_pt": [100.0, 300.0],
        "exit_pt": [900.0, 260.0],
        "body_samples": [[350.0, 290.0], [650.0, 280.0]],
        "pressure_envelope": [1.0] * 12,
        "r_left_mean": 2.5,
        "r_right_mean": 2.5,
        "centerline_simplified": [[100.0, 300.0], [350.0, 290.0], [650.0, 280.0], [900.0, 260.0]],
        "width_samples_em": [40.0, 64.0, 52.0, 34.0],
        "centerline_bezier": [{"p0": [100.0, 300.0], "c1": [350.0, 288.0], "c2": [650.0, 278.0], "p1": [900.0, 260.0]}],
        "centerline_fit": {"n_simplified": 4, "n_cubic": 1},
        "turn_pts": [],
    }
    row = {
        "char": "一",
        "script": "kai",
        "calligrapher": "测试",
        "source_id": "s1",
        "record_id": "r1",
        "quality_grade": "A",
        "provenance_class": "authentic",
        "dataset_id": "test/ds",
        "structural_json": "{}",
        "prior_log_json": "{}",
        "strokes_z": zlib.compress(json.dumps([stroke], ensure_ascii=False).encode("utf-8")),
    }
    ir, reason = stage2_row_to_glyph_ir(row)
    assert ir is not None, reason
    st = ir["strokes"][0]
    assert st["centerline_em"] == stroke["centerline_simplified"]
    assert st["widths_em"] == [40.0, 64.0, 52.0, 34.0]
    assert st["centerline_bezier"][0]["p0"] == [100.0, 300.0]
    assert st["curve_fit"]["n_cubic"] == 1
    poly = stroke_ir_to_polygon(st, max_chord_em=20.0)
    assert len(poly) >= 8


def test_native_c99_geometry_parity():
    import math
    import mogu._native as nat
    from mogu.corpus import stroke_geometry as sg

    if not nat.native_available():
        return
    orig_lib = nat._LIB
    pts = [
        (100.0 + i * 3.2, 200.0 + 45.0 * math.sin(i * 0.12) + (i > 40) * (i - 40) * 4.5)
        for i in range(90)
    ]
    try:
        s_c = sg._smooth_polyline(pts, passes=3)
        r_c = sg.rdp_simplify(pts, epsilon=4.0)
        f_c = sg.fit_cubic_beziers(pts, max_error=12.0)
        sf_c = sg.simplify_and_fit_em(pts)

        nat._LIB = None
        s_py = sg._smooth_polyline(pts, passes=3)
        r_py = sg.rdp_simplify(pts, epsilon=4.0)
        f_py = sg.fit_cubic_beziers(pts, max_error=12.0)
        sf_py = sg.simplify_and_fit_em(pts)
    finally:
        nat._LIB = orig_lib

    assert len(s_c) == len(s_py)
    assert max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(s_c, s_py)) < 1e-11
    assert r_c == r_py
    assert f_c == f_py
    assert sf_c["points"] == sf_py["points"]
    assert sf_c["bezier"] == sf_py["bezier"]
    assert sf_c["turn_pts"] == sf_py["turn_pts"]
    assert abs(sf_c["fit"]["max_error_em"] - sf_py["fit"]["max_error_em"]) <= 0.002


def test_extract_stage1_handles_uint8_255_mask_without_overflow():
    import cv2
    import numpy as np

    mask_01 = np.zeros((128, 128), dtype=np.uint8)
    cv2.line(mask_01, (20, 64), (108, 64), 1, 8)
    cv2.line(mask_01, (64, 20), (64, 108), 1, 8)
    mask_255 = (mask_01 * 255).astype(np.uint8)

    r01 = extract_stage1_from_mask(mask_01, "十", "kai", {"stroke_count": 2})
    r255 = extract_stage1_from_mask(mask_255, "十", "kai", {"stroke_count": 2})
    assert r01 is not None and r255 is not None
    assert len(r255["stroke_keypoints"]) == len(r01["stroke_keypoints"])
    assert r255["skeleton_stats"]["endpoints"] == r01["skeleton_stats"]["endpoints"]
    assert r255["skeleton_stats"]["junctions"] == r01["skeleton_stats"]["junctions"]


def test_stage1_skeleton_topology_endpoints_junctions_and_corner_pause():
    import cv2
    import numpy as np

    # "二": 2 disconnected bars -> 4 endpoints, 0 junctions, ligature_rate == 0.0, corner_pause == 1.0
    er = np.zeros((128, 128), dtype=np.uint8)
    cv2.line(er, (28, 36), (100, 36), 1, 8)
    cv2.line(er, (18, 88), (110, 88), 1, 8)
    r_er = extract_stage1_from_mask(er, "二", "kai", {"stroke_count": 2})
    assert r_er is not None
    assert r_er["skeleton_stats"]["endpoints"] == 4
    assert r_er["skeleton_stats"]["junctions"] == 0
    assert r_er["style_keypoints"]["ligature_rate"] == 0.0
    assert r_er["style_keypoints"]["corner_pause_index"] == 1.0

    # "十": 1 crossing -> 4 endpoints, 1 junction, corner_pause > 1.0 (junction thicker than stroke body)
    shi = np.zeros((128, 128), dtype=np.uint8)
    cv2.line(shi, (20, 64), (108, 64), 1, 8)
    cv2.line(shi, (64, 20), (64, 108), 1, 8)
    r_shi = extract_stage1_from_mask(shi, "十", "kai", {"stroke_count": 2})
    assert r_shi is not None
    assert r_shi["skeleton_stats"]["endpoints"] == 4
    assert r_shi["skeleton_stats"]["junctions"] >= 1
    assert r_shi["style_keypoints"]["corner_pause_index"] > 1.0

    # "田": 5+ junctions, 0 endpoints, ligature_rate > er's ligature_rate
    tian = np.zeros((128, 128), dtype=np.uint8)
    cv2.rectangle(tian, (20, 20), (108, 108), 1, 8)
    cv2.line(tian, (64, 20), (64, 108), 1, 8)
    cv2.line(tian, (20, 64), (108, 64), 1, 8)
    r_tian = extract_stage1_from_mask(tian, "田", "kai", {"stroke_count": 5})
    assert r_tian is not None
    assert r_tian["skeleton_stats"]["endpoints"] == 0
    assert r_tian["skeleton_stats"]["junctions"] >= 5
    assert r_tian["style_keypoints"]["corner_pause_index"] > 1.0
    assert r_tian["style_keypoints"]["ligature_rate"] > r_er["style_keypoints"]["ligature_rate"]


def test_stage1_preserves_closed_loop_strokes():
    import cv2
    import numpy as np

    ring = np.zeros((128, 128), dtype=np.uint8)
    cv2.circle(ring, (64, 64), 38, 1, 8)
    res = extract_stage1_from_mask(ring, "口", "seal", {"stroke_count": 1})
    assert res is not None
    assert len(res["stroke_keypoints"]) >= 1
    assert res["skeleton_stats"]["junctions"] == 0
