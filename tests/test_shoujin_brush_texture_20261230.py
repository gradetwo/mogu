"""Regression tests for Shoujin brush-texture prior consumption (飞白/锋面/笔锋)."""
from __future__ import annotations

import copy

import pytest

from mogu.font.outlines import glyph_ir_to_stroke_polygons
from mogu.font.union import union_and_validate_polygons


def _stroke(*, dry: float = 0.0, total_width: float = 45.0, flat: float = 0.3, n: int = 48) -> dict:
    xs = [150.0 + 700.0 * i / (n - 1) for i in range(n)]
    pts = [[round(x, 2), 500.0 + 18.0 * __import__("math").sin(i / 7.0)] for i, x in enumerate(xs)]
    half = total_width * 0.5
    return {
        "stroke_index": 0,
        "kind": "heng",
        "centerline_em": pts,
        "widths_em": [total_width] * n,
        "width_left_em": [half] * n,
        "width_right_em": [half] * n,
        "entry_style": "lu_feng",
        "exit_style": "xuan_zhen",
        "corner_style": "none",
        "tips": {
            "entry_micro": {
                "protrusion_em": 18.0, "apex_lateral_offset": 0.0,
                "apex_sharpness": 0.95, "cut_angle_deg": 0.0,
                "bevel_flatness": 0.0, "shoulder_bulge_left": 0.0,
                "shoulder_bulge_right": 0.0,
            },
            "exit_micro": {
                "protrusion_em": 24.0, "apex_lateral_offset": 0.0,
                "apex_sharpness": 0.98, "cut_angle_deg": 0.0,
                "bevel_flatness": 0.0, "shoulder_bulge_left": 0.0,
                "shoulder_bulge_right": 0.0,
            },
        },
        "dryness_profile": [dry] * n,
        "speed_profile": [0.75] * n,
        "pressure_profile": [0.6] * n,
        "brush_face_profile": [0.0] * n,
        "nib_flatness_profile": [flat] * n,
        "flying_silk_strength": 0.4,
    }


def _ir(stroke: dict) -> dict:
    return {
        "schema_version": "callig-ir/2.0",
        "glyph_id": "test/shoujin/glyph",
        "char": "天",
        "script": "shoujin",
        "em_size": 1000,
        "source_to_em": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "strokes": [stroke],
    }


def _net_area_ratio(polys) -> float:
    ctrs, stats = union_and_validate_polygons(polys)
    return float(stats["area_ratio"])


def test_dry_stroke_splits_into_bristle_ribbons_and_reduces_ink_area():
    wet = glyph_ir_to_stroke_polygons(_ir(_stroke(dry=0.0)))
    dry = glyph_ir_to_stroke_polygons(_ir(_stroke(dry=0.40)))
    assert len(wet) == 1
    assert len(dry) >= 2
    assert _net_area_ratio(dry) < _net_area_ratio(wet) * 0.98


def test_hairline_thread_body_does_not_split_even_when_dry():
    # Shoujin thin thread bodies (<~24-30 UPM) must stay connected; only wide sweeps 飞白.
    hairline = glyph_ir_to_stroke_polygons(_ir(_stroke(dry=0.45, total_width=20.0)))
    assert len(hairline) == 1


def test_flat_side_brush_profile_increases_dry_suppression():
    low_flat = glyph_ir_to_stroke_polygons(_ir(_stroke(dry=0.28, flat=0.30)))
    high_flat = glyph_ir_to_stroke_polygons(_ir(_stroke(dry=0.28, flat=0.90)))
    assert _net_area_ratio(high_flat) <= _net_area_ratio(low_flat)


def test_missing_optional_brush_profiles_keeps_legacy_ribbon_path():
    legacy = _stroke(dry=0.0)
    for key in (
        "dryness_profile", "speed_profile", "pressure_profile",
        "brush_face_profile", "nib_flatness_profile", "flying_silk_strength",
    ):
        legacy.pop(key, None)
    polys = glyph_ir_to_stroke_polygons(_ir(copy.deepcopy(legacy)))
    assert len(polys) == 1
