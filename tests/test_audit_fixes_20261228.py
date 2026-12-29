"""Regression tests for v14 font/corpus audit fixes (bounds, duplicates, strokes, scaffolds)."""
from __future__ import annotations

from mogu.corpus.stroke_geometry import _enforce_stroke_count
from mogu.font.builder import (
    _contour_net_area_ratio,
    _contours_signature,
    _contours_to_ttglyph,
    _filter_thin_bar_contours,
    _is_cjk_ideograph,
    _is_zigzag_stroke,
    _strip_ir_frame_strokes,
    _load_basic_glyphs,
    _sanitize_zigzag_strokes,
    _scale_stroke_widths_ir,
    _thin_bar_contour_count,
)
from mogu.font.homogenize import clamp_contours_to_safe_box
from mogu.font.outlines import fit_quadratic_bezier_contours
from mogu.font.union import union_and_validate_polygons
from mogu.stats.category import _explicit_skeleton_strokes, _fallback_component_strokes


def test_clamp_contours_to_safe_box_guards_em_bounds() -> None:
    overflowing = [[[0.0, 0.0], [1000.0, 0.0], [1000.0, 1000.0], [0.0, 1000.0]]]
    clamped = clamp_contours_to_safe_box(overflowing)
    xs = [p[0] for p in clamped[0]]
    ys = [p[1] for p in clamped[0]]
    assert min(xs) >= 40.0 and max(xs) <= 960.0
    assert min(ys) >= 40.0 and max(ys) <= 960.0
    # aspect ratio preserved (square stays square)
    assert abs((max(xs) - min(xs)) - (max(ys) - min(ys))) < 1e-6


def test_contour_signature_and_area_ratio() -> None:
    a = [[(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]]
    b = [[(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]]
    assert _contours_signature(a) == _contours_signature(b)
    assert abs(_contour_net_area_ratio(a, 1000.0) - 0.01) < 1e-6


def test_union_filters_tiny_disconnected_island() -> None:
    main = [(0.0, 0.0), (300.0, 0.0), (300.0, 300.0), (0.0, 300.0)]
    speck = [(500.0, 500.0), (505.0, 500.0), (505.0, 505.0), (500.0, 505.0)]  # 25 unit^2
    contours, stats = union_and_validate_polygons([main, speck], min_area_ratio=0.001, max_area_ratio=0.9)
    # Only the main component survives
    assert len(contours) == 1
    assert stats["contour_count"] == 1


def _chain(points: list[tuple[float, float]]) -> dict:
    length = 0.0
    for i in range(1, len(points)):
        length += ((points[i][0] - points[i - 1][0]) ** 2 + (points[i][1] - points[i - 1][1]) ** 2) ** 0.5
    return {"points": points, "length": length, "merged_from": [], "closed": False}


def test_enforce_stroke_count_keeps_short_left_radical_strokes() -> None:
    # Long right-hand chains plus two short (4 px) strokes on the left; expected count 4.
    long_a = _chain([(60.0, 10.0 + i * 6.0) for i in range(12)])  # ~66 px
    long_b = _chain([(80.0, 10.0 + i * 6.0) for i in range(12)])  # ~66 px
    short_a = _chain([(45.0, 30.0), (49.0, 30.0)])  # 4 px
    short_b = _chain([(48.0, 15.0), (50.0, 19.0)])  # ~4.5 px
    chains = [long_a, long_b, short_a, short_b]
    out, meta = _enforce_stroke_count(chains, expected=4, script="kai")
    assert len(out) >= 3  # must not collapse to only long chains / a single bar
    assert meta["chains_before_normalize"] == 4


def test_fallback_component_scaffold_non_empty() -> None:
    strokes = _fallback_component_strokes("彐", 0, [50.0, 50.0, 950.0, 950.0], ["heng", "shu", "shu"], {}, 70.0)
    assert 2 <= len(strokes) <= 4
    assert all(s["width_mean_em"] <= 0.18 * 900.0 + 0.01 for s in strokes)
    # single-stroke 巛 sub-box respects the requested shu kind
    one = _fallback_component_strokes("𡿨", 0, [0.0, 0.0, 300.0, 900.0], ["shu"], {}, 70.0)
    assert len(one) == 1


def test_scale_stroke_widths_ir_preserves_topology_and_original() -> None:
    ir = {
        "char": "国",
        "strokes": [
            {
                "centerline_em": [[100.0, 100.0], [900.0, 100.0]],
                "widths_em": [40.0, 60.0],
                "width_left_em": [18.0, 28.0],
                "width_right_em": [22.0, 32.0],
            }
        ],
    }
    scaled = _scale_stroke_widths_ir(ir, 1.5)
    assert scaled["strokes"][0]["widths_em"] == [60.0, 90.0]
    assert scaled["strokes"][0]["width_left_em"] == [27.0, 42.0]
    assert scaled["strokes"][0]["width_right_em"] == [33.0, 48.0]
    assert scaled["strokes"][0]["centerline_em"] == ir["strokes"][0]["centerline_em"]
    # original must not be mutated
    assert ir["strokes"][0]["widths_em"] == [40.0, 60.0]


def test_is_cjk_ideograph_scope() -> None:
    assert _is_cjk_ideograph("永")
    assert not _is_cjk_ideograph("，")
    assert not _is_cjk_ideograph("A")
    assert not _is_cjk_ideograph("永和")


def test_fit_quadratic_bezier_never_inflates_bbox_by_control_points() -> None:
    # Sharp cusp spans used to emit off-curve control points far outside the source
    # polygon (e.g. glyf yMax 1012 for a glyph clamped to [-80, 840]).
    ring = [[40.0, 40.0], [960.0, 40.0], [960.0, 960.0], [500.0, 60.0], [40.0, 960.0]]
    fitted = fit_quadratic_bezier_contours([ring])
    assert fitted and len(fitted[0]) >= 3
    xs = [p[0] for p in fitted[0]]
    ys = [p[1] for p in fitted[0]]
    assert min(xs) >= 40.0 - 0.75 and max(xs) <= 960.0 + 0.75
    assert min(ys) >= 40.0 - 0.75 and max(ys) <= 960.0 + 0.75


def test_contours_to_ttglyph_bbox_stays_within_polygon_extent() -> None:
    # Dense jagged polygon (mimics a clamped glyph outline); the emitted glyf bbox must
    # never exceed the polygon bbox in TTF coordinates, so off-curve overshoot is rejected.
    import math

    ring = []
    for i in range(40):
        ang = 2 * math.pi * i / 40
        r = 420.0 + (70.0 if i % 2 else 0.0)
        ring.append((500.0 + r * math.cos(ang), 500.0 + r * math.sin(ang)))
    contours = [[(x, y) for x, y in ring]]
    ttg = _contours_to_ttglyph(contours, ascender=880)
    xs = [p[0] for p in ring]
    ys = [880.0 - p[1] for p in ring]
    assert ttg.xMin >= min(xs) - 1 and ttg.xMax <= max(xs) + 1
    assert ttg.yMin >= min(ys) - 1 and ttg.yMax <= max(ys) + 1


def test_explicit_skeleton_radicals_fix_ji_chuan_yi() -> None:
    for ch in ("彐", "巛", "衤"):
        strokes = _explicit_skeleton_strokes(ch)
        assert len(strokes) >= 3, ch
        for st in strokes:
            assert len(st["centerline_mean_em"]) >= 2
    assert [s["kind"] for s in _explicit_skeleton_strokes("巛")] == ["pie", "pie", "pie"]
    assert _explicit_skeleton_strokes("永") == []


def test_thin_bar_guard_detects_and_filters_fence_slivers() -> None:
    bars = [
        [(200.0 + i * 12.0, 300.0), (204.0 + i * 12.0, 300.0),
         (204.0 + i * 12.0, 800.0), (200.0 + i * 12.0, 800.0)]
        for i in range(5)
    ]
    body = [[100.0, 100.0], [900.0, 100.0], [900.0, 200.0], [100.0, 200.0]]
    ctrs = bars + [body]
    assert _thin_bar_contour_count(ctrs) == 5
    kept = _filter_thin_bar_contours(ctrs)
    assert _thin_bar_contour_count(kept) == 0
    assert body in kept


def test_zigzag_stroke_sanitizer_collapses_oscillation() -> None:
    cl = [[676.0 + i * 8.0, 300.0 + (620.0 if i % 2 else -30.0)] for i in range(20)]
    zig, axis = _is_zigzag_stroke(cl, 9.3)
    assert zig and axis == 0
    ir = {"char": "菌", "strokes": [{"kind": "shu", "centerline_em": cl, "widths_em": [9.3] * 20}]}
    fixed, n = _sanitize_zigzag_strokes(ir)
    assert n == 1 and len(fixed["strokes"][0]["centerline_em"]) <= 5
    assert ir["strokes"][0]["centerline_em"] == cl  # original untouched


def test_basic_glyphs_data_covers_ascii_and_punctuation() -> None:
    data = _load_basic_glyphs()
    glyphs = data.get("glyphs") or {}
    assert "0041" in glyphs and "FF0C" in glyphs
    assert all(len(g.get("contours") or []) >= 1 for g in glyphs.values())


def test_strip_ir_frame_strokes_removes_top_border_only() -> None:
    border = {"kind": "heng", "centerline_em": [[56.0, 9.0], [907.0, 9.0]], "widths_em": [37.0, 37.0]}
    real_top = {"kind": "heng", "centerline_em": [[157.0, 36.0], [842.0, 68.0]], "widths_em": [97.0, 97.0]}
    body = {"kind": "shu", "centerline_em": [[500.0, 100.0], [500.0, 800.0]], "widths_em": [50.0, 50.0]}
    ir = {"char": "雀", "strokes": [border, real_top, body]}
    fixed, n = _strip_ir_frame_strokes(ir)
    assert n == 1 and len(fixed["strokes"]) == 2
    assert real_top in fixed["strokes"] and body in fixed["strokes"]
    assert len(ir["strokes"]) == 3  # original untouched


def test_canonical_medians_cover_gb2312_and_fix_broken_structure() -> None:
    from mogu.stats.canonical_medians import (
        canonical_chamfer_distance,
        canonical_skeleton_strokes,
        canonical_stroke_counts,
    )

    counts = canonical_stroke_counts()
    assert len(counts) >= 9500
    expected = {"钯": 9, "钔": 8, "锪": 13, "产": 6, "闩": 4, "丨": 1, "囗": 3, "钅": 5, "讠": 2, "氵": 3}
    for ch, n in expected.items():
        assert counts[ch] == n, (ch, counts[ch], n)
        strokes = canonical_skeleton_strokes(ch)
        assert len(strokes) == n
        for st in strokes:
            assert len(st["centerline_mean_em"]) >= 2
            assert 60.0 <= st["centerline_mean_em"][0][0] <= 940.0
    # Canonical scaffold must be much closer to canonical medians than the
    # corrupted v15 L1 assembly of 钯 (collapsed into scattered dots).
    d = canonical_chamfer_distance("钯", canonical_skeleton_strokes("钯"))
    assert d is not None and d < 0.5
