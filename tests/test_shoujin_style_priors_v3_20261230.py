"""Regression tests for v3 Shoujin style-prior coverage.

Covers: canonical shoujin script identity, shoujin fallback grammar width/aspect,
Stage2->GlyphIR brush-profile propagation/derivation, and outline-level consumption of
speed/pressure profiles with deterministic dry-brush noise.
"""
from __future__ import annotations

import copy

from mogu.corpus.bridge import _stroke_ir, skeleton_row_to_glyph_ir
from mogu.font.outlines import glyph_ir_to_stroke_polygons
from mogu.font.union import union_and_validate_polygons
from mogu.ir.canonical import CANONICAL_SCRIPTS, canonical_script
from mogu.stats.script_grammar import apply_script_geometry_grammar


def _row(script: str) -> dict:
    return {
        "char": "天",
        "script": script,
        "source": "assembled",
        "confidence": 0.6,
        "strokes": [
            {
                "kind": "heng",
                "centerline_mean_em": [[100.0, 300.0], [500.0, 280.0], [900.0, 300.0]],
                "width_mean_em": 70.0,
            },
            {
                "kind": "shu",
                "centerline_mean_em": [[500.0, 120.0], [510.0, 500.0], [500.0, 880.0]],
                "width_mean_em": 70.0,
            },
        ],
        "evidence": {"canonical_medians": {}},
    }


def test_canonical_script_supports_shoujin_distinct_from_kai():
    assert "shoujin" in CANONICAL_SCRIPTS
    assert canonical_script("shoujin") == "shoujin"
    assert canonical_script("shoujinti") == "shoujin"
    assert canonical_script("kai") == "kai"


def test_shoujin_grammar_applies_manuscript_aspect_and_thin_width():
    rec = _row("shoujin")
    rec.pop("evidence")
    out = apply_script_geometry_grammar(copy.deepcopy(rec), force=True)
    assert out["evidence"]["script_grammar"]["script"] == "shoujin"
    assert abs(out["evidence"]["script_grammar"]["aspect_after"] - 0.943) < 0.01
    # Canonical skeleton widths (70 UPM) are scaled to the Shoujin thread body.
    w_after = out["strokes"][0]["width_mean_em"]
    assert w_after < 70.0 * 0.6
    assert out["evidence"]["script_grammar"]["forced"] is True


def test_bridge_skeleton_fallback_uses_shoujin_grammar_not_kai():
    shoujin_ir, err = skeleton_row_to_glyph_ir(_row("shoujin"))
    kai_ir, err2 = skeleton_row_to_glyph_ir(_row("kai"))
    assert err is None and err2 is None
    assert shoujin_ir["script"] == "shoujin"
    assert kai_ir["script"] == "kai"
    w_shoujin = sum(shoujin_ir["strokes"][0]["widths_em"]) / len(shoujin_ir["strokes"][0]["widths_em"])
    w_kai = sum(kai_ir["strokes"][0]["widths_em"]) / len(kai_ir["strokes"][0]["widths_em"])
    assert w_shoujin < 0.65 * w_kai


def test_bridge_propagates_measured_brush_profiles_and_derives_side_brush():
    stroke = {
        "centerline_fine": [[100.0, 200.0], [200.0, 200.0], [300.0, 200.0], [400.0, 200.0]],
        "width_left_samples_em": [20.0, 30.0, 26.0, 18.0],
        "width_right_samples_em": [12.0, 16.0, 20.0, 10.0],
        "pressure_envelope": [0.5, 1.0, 2.0, 2.5],
        "dryness_profile": [0.0, 0.2, 0.45, 0.1],
        "speed_profile": [0.4, 0.7, 0.9, 0.5],
        "nib_flatness_profile": [0.2, 0.4, 0.7, 0.3],
        "nib_angle_profile": [10.0, 20.0, 30.0, 40.0],
        "flying_silk_strength": 0.75,
    }
    out = _stroke_ir(stroke, 0)
    n = len(out["centerline_em"])
    assert n >= 2
    for key in (
        "dryness_profile", "speed_profile", "pressure_profile",
        "nib_flatness_profile", "nib_angle_profile", "brush_face_profile",
    ):
        assert key in out and len(out[key]) == n, key
    # Left width > right width throughout -> positive side-brush bias.
    assert all(v > 0.0 for v in out["brush_face_profile"])
    assert out["flying_silk_strength"] == 0.75
    # pressure_envelope values > 1 are normalized to the 0..1 schema range.
    assert max(out["pressure_profile"]) <= 1.0 and min(out["pressure_profile"]) >= 0.0


def test_bridge_derives_flatness_from_nib_aspect_when_profile_missing():
    stroke = {
        "centerline_fine": [[0.0, 0.0], [100.0, 0.0], [200.0, 0.0]],
        "width_left_samples_em": [10.0, 10.0, 10.0],
        "width_right_samples_em": [10.0, 10.0, 10.0],
        "nib_ar": 0.55,
    }
    out = _stroke_ir(stroke, 0)
    assert "nib_flatness_profile" in out
    assert all(abs(v - 0.45) < 1e-6 for v in out["nib_flatness_profile"])


def _dry_ir(*, speed=0.5, pressure=0.7, glyph_id="test/glyph/A"):
    n = 48
    xs = [150.0 + 700.0 * i / (n - 1) for i in range(n)]
    pts = [[round(x, 2), 500.0 + 18.0 * __import__("math").sin(i / 7.0)] for i, x in enumerate(xs)]
    total = 45.0
    stroke = {
        "stroke_index": 0,
        "kind": "heng",
        "centerline_em": pts,
        "widths_em": [total] * n,
        "width_left_em": [total * 0.5] * n,
        "width_right_em": [total * 0.5] * n,
        "entry_style": "lu_feng",
        "exit_style": "xuan_zhen",
        "corner_style": "none",
        "dryness_profile": [0.35] * n,
        "speed_profile": [speed] * n,
        "pressure_profile": [pressure] * n,
        "brush_face_profile": [0.0] * n,
        "nib_flatness_profile": [0.3] * n,
        "flying_silk_strength": 0.4,
    }
    return {
        "schema_version": "callig-ir/2.0",
        "glyph_id": glyph_id,
        "char": "天",
        "script": "shoujin",
        "em_size": 1000,
        "source_to_em": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "strokes": [stroke],
    }


def _area(ir):
    polys = glyph_ir_to_stroke_polygons(ir)
    _, stats = union_and_validate_polygons(polys)
    return float(stats["area_ratio"])


def test_outline_consumes_speed_and_pressure_profiles():
    slow = _area(_dry_ir(speed=0.2, pressure=0.7))
    fast = _area(_dry_ir(speed=0.95, pressure=0.7))
    assert fast < slow
    low_p = _area(_dry_ir(speed=0.5, pressure=0.25))
    high_p = _area(_dry_ir(speed=0.5, pressure=0.95))
    assert high_p > low_p


def test_dry_brush_noise_is_reproducible_but_glyph_seeded():
    ir_a = _dry_ir(glyph_id="test/glyph/A")
    polys_a1 = glyph_ir_to_stroke_polygons(copy.deepcopy(ir_a))
    polys_a2 = glyph_ir_to_stroke_polygons(copy.deepcopy(ir_a))
    assert polys_a1 == polys_a2
    polys_b = glyph_ir_to_stroke_polygons(_dry_ir(glyph_id="test/glyph/B"))
    assert polys_a1 != polys_b
