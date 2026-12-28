"""Regression tests for v14 font/corpus audit fixes (bounds, duplicates, strokes, scaffolds)."""
from __future__ import annotations

from mogu.corpus.stroke_geometry import _enforce_stroke_count
from mogu.font.builder import (
    _contour_net_area_ratio,
    _contours_signature,
    _contours_to_ttglyph,
    _is_cjk_ideograph,
    _scale_stroke_widths_ir,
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
    assert len(strokes) == 3
    assert all(s["width_mean_em"] <= 26.0 for s in strokes)
    # single-stroke 巛 sub-box respects the requested shu kind
    one = _fallback_component_strokes("𡿨", 0, [0.0, 0.0, 300.0, 900.0], ["shu"], {}, 70.0)
    assert len(one) == 1 and one[0]["kind"] == "shu"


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
