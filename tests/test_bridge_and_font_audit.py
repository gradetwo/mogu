"""Regression tests for corpus/bridge.py, ir/validate.py fast-path, and font/outlines.py."""

from __future__ import annotations

import copy
import json
import zlib
from unittest.mock import patch

import numpy as np
import pytest

from mogu.corpus.bridge import stage2_row_to_glyph_ir
from mogu.font.outlines import fit_quadratic_bezier_contours, stroke_ir_to_polygon
from mogu.ir.validate import ValidationError, _check_schema, _fast_check_callig_ir_v2, validate_ir


def _sample_valid_ir() -> dict:
    return {
        "schema_version": "callig-ir/2.0",
        "glyph_id": "test_glyph_001",
        "char": "永",
        "script": "kai",
        "em_size": 1000,
        "source_to_em": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "strokes": [
            {
                "stroke_index": 0,
                "kind": "heng",
                "centerline_em": [[180.0, 620.0], [500.0, 635.0], [820.0, 645.0]],
                "widths_em": [48.0, 42.0, 56.0],
                "width_left_em": [24.0, 21.0, 28.0],
                "width_right_em": [24.0, 21.0, 28.0],
                "entry_style": "qie_feng",
                "exit_style": "chui_lu",
                "corner_style": "square_chisel",
                "edge_mode": "crisp",
                "nib_angle_deg": 42.0,
                "nib_ar": 0.65,
                "tilt_roll": 0.15,
            }
        ],
        "provenance": {
            "master_id": "test_master",
            "work_id": "test_work",
            "provenance_grade": "authentic",
        },
        "quality": {
            "confidence": 0.92,
            "accepted": True,
            "agent_review": None,
        },
    }


def test_bridge_preserves_micro_contour_fields_to_outlines() -> None:
    """Stage 2 brush tips, corner styles, nib params, and corner_pivots survive bridge -> outlines."""
    raw_strokes = [
        {
            "stroke_class": "hengzhe",
            "centerline_fine": [
                [180.0, 720.0],
                [460.0, 730.0],
                [720.0, 740.0],
                [715.0, 500.0],
                [705.0, 240.0],
            ],
            "width_samples_em": [44.0, 40.0, 52.0, 46.0, 50.0],
            "entry_style": "qie_feng",
            "exit_style": "chui_lu",
            "corner_style": "square_chisel",
            "edge_mode": "crisp",
            "nib_angle_deg": 45.0,
            "nib_ar": 0.6,
            "tilt_roll": 0.1,
            "tips": {
                "entry_micro": {"kind": "qie_feng", "bevel_deg": 42.0, "shoulder_em": 14.0},
                "exit_micro": {"kind": "chui_lu", "bulb_ratio": 1.28, "drop_em": 10.0},
            },
            "corner_pivots": [
                {"s_norm": 0.52, "turn_deg": 90.0, "outer_ridge_offset_em": [18.0, 18.0]},
            ],
        }
    ]
    row = {
        "record_id": "rec_micro_001",
        "char": "口",
        "script": "kai",
        "calligrapher": "ouyang_xun",
        "source_id": "jiuchenggong",
        "provenance_class": "authentic",
        "strokes_z": zlib.compress(json.dumps(raw_strokes).encode("utf-8")),
    }
    ir, err = stage2_row_to_glyph_ir(row, validate=True)
    assert err is None and ir is not None
    st = ir["strokes"][0]
    assert st["entry_style"] == "qie_feng"
    assert st["exit_style"] == "chui_lu"
    assert st["corner_style"] == "square_chisel"
    assert st["edge_mode"] == "crisp"
    assert st["nib_angle_deg"] == 45.0
    assert st["nib_ar"] == 0.6
    assert st["tilt_roll"] == 0.1
    assert st["tips"]["entry_micro"]["kind"] == "qie_feng"
    assert st["tips"]["exit_micro"]["kind"] == "chui_lu"
    assert len(st["corner_pivots"]) == 1
    assert st["corner_pivots"][0]["outer_ridge_offset_em"] == [18.0, 18.0]

    # Compiling with preserved metadata must measurably differ from stripped round-cap fallback.
    poly_with = stroke_ir_to_polygon(st)
    st_stripped = {
        k: v for k, v in st.items()
        if k not in ("entry_style", "exit_style", "corner_style", "tips", "corner_pivots")
    }
    poly_without = stroke_ir_to_polygon(st_stripped)
    assert len(poly_with) >= 8 and len(poly_without) >= 8
    assert poly_with != poly_without


def test_validate_ir_fast_path_parity_with_jsonschema() -> None:
    """_fast_check_callig_ir_v2 matches Draft202012Validator on valid & edge-case invalid IRs."""
    base = _sample_valid_ir()
    assert _fast_check_callig_ir_v2(base) is True
    validate_ir(base)

    def _mutate(fn):
        d = copy.deepcopy(base)
        fn(d)
        return d

    invalid_cases = [
        _mutate(lambda d: d.__setitem__("em_size", True)),
        _mutate(lambda d: d.__setitem__("em_size", 2048)),
        _mutate(lambda d: d.__setitem__("script", "unknown_script")),
        _mutate(lambda d: d["strokes"][0].__setitem__("stroke_index", True)),
        _mutate(lambda d: d["strokes"][0].__setitem__("widths_em", [True, 10.0, 10.0])),
        _mutate(lambda d: d["strokes"][0].__setitem__("widths_em", [-1.0, 10.0, 10.0])),
        _mutate(lambda d: d["strokes"][0].__setitem__("nib_ar", 0.1)),
        _mutate(lambda d: d["strokes"][0].__setitem__("nib_ar", 1.5)),
        _mutate(lambda d: d["provenance"].__setitem__("provenance_grade", "fake")),
        _mutate(lambda d: d.__setitem__("source_to_em", [[1.0, 0.0]])),
        _mutate(lambda d: d.pop("provenance")),
        _mutate(lambda d: d["quality"].__setitem__("confidence", 1.5)),
    ]
    for bad in invalid_cases:
        assert _fast_check_callig_ir_v2(bad) is False
        with pytest.raises(ValidationError):
            _check_schema(bad, "callig_ir_v2.schema.json")
        with pytest.raises(ValidationError):
            validate_ir(bad)


def test_stroke_ir_to_polygon_accepts_numpy_arrays() -> None:
    """NumPy arrays for centerline/widths must not trigger truthiness ValueError."""
    st = {
        "centerline_em": np.array([[100.0, 500.0], [500.0, 520.0], [900.0, 500.0]]),
        "widths_em": np.array([40.0, 48.0, 42.0]),
        "width_left_em": np.array([20.0, 25.0, 21.0]),
        "width_right_em": np.array([20.0, 23.0, 21.0]),
    }
    poly = stroke_ir_to_polygon(st)
    assert len(poly) >= 6


def test_fit_quadratic_bezier_fallback_preserves_self_touching_anchor() -> None:
    """Python fallback in fit_quadratic_bezier_contours must not drop interior anchors equal to span[-1]."""
    # Construct a smooth closed contour that passes through (0, 0) mid-span as well as at span[-1]
    contour = [
        (0.0, 0.0),
        (25.0, 40.0),
        (50.0, 50.0),
        (25.0, 20.0),
        (0.0, 0.0),
        (-25.0, -20.0),
        (-50.0, -50.0),
        (-25.0, -40.0),
    ]
    with patch("mogu.font.outlines.fit_quad_bezier_ring_native", return_value=None):
        fitted = fit_quadratic_bezier_contours([contour], max_err_upm=0.5)
    assert len(fitted) == 1
    on_curve = [(x, y) for x, y, is_on in fitted[0] if is_on]
    assert len(on_curve) >= 4


def test_union_nested_island_in_hole_orientation() -> None:
    """Nested 回-style contours must get exact CCW (outer), CW (hole), CCW (inner island) winding."""
    from mogu.font.union import _polygon_area, union_and_validate_polygons

    outer_bar_l = [(100.0, 100.0), (180.0, 100.0), (180.0, 900.0), (100.0, 900.0)]
    outer_bar_r = [(820.0, 100.0), (900.0, 100.0), (900.0, 900.0), (820.0, 900.0)]
    outer_bar_t = [(100.0, 820.0), (900.0, 820.0), (900.0, 900.0), (100.0, 900.0)]
    outer_bar_b = [(100.0, 100.0), (900.0, 100.0), (900.0, 180.0), (100.0, 180.0)]
    inner_island = [(380.0, 380.0), (620.0, 380.0), (620.0, 620.0), (380.0, 620.0)]

    contours, stats = union_and_validate_polygons(
        [outer_bar_l, outer_bar_r, outer_bar_t, outer_bar_b, inner_island],
        upm=1000.0,
    )
    assert stats["contour_count"] == 3
    assert stats["hole_count"] == 1
    areas = sorted(_polygon_area(c) for c in contours)
    # 1 negative hole, 2 positive exteriors (inner island + outer frame)
    assert areas[0] < 0.0
    assert areas[1] > 0.0 and areas[2] > 0.0


def test_union_falls_back_to_pathops_when_shapely_raises(monkeypatch) -> None:
    """If Shapely vectorized union raises unexpectedly, union_and_validate_polygons falls back to pathops."""
    from mogu.font import union as u_mod

    monkeypatch.setattr(u_mod, "_union_via_shapely", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    sq = [(150.0, 150.0), (850.0, 150.0), (850.0, 850.0), (150.0, 850.0)]
    contours, stats = u_mod.union_and_validate_polygons([sq], upm=1000.0)
    assert stats["contour_count"] == 1
    assert stats["hole_count"] == 0
    assert len(contours) == 1


def test_builder_passes_upm_2048_to_union_and_validate(tmp_cfg) -> None:
    """build_ttf_font must forward cfg.fonts.units_per_em=2048 to union_and_validate_polygons."""
    from mogu.font.builder import build_ttf_font

    from dataclasses import replace
    tmp_cfg = replace(tmp_cfg, fonts=replace(tmp_cfg.fonts, units_per_em=2048, ascender=1800, descender=-248))
    ir_2048 = _sample_valid_ir()
    ir_2048["glyph_id"] = "test_2048_glyph"
    ir_2048["strokes"] = [
        {
            "stroke_index": 0,
            "kind": "heng",
            "centerline_em": [[260.0, 1400.0], [1000.0, 1420.0], [1780.0, 1400.0]],
            "widths_em": [140.0, 130.0, 140.0],
        }
    ]
    res = build_ttf_font(
        tmp_cfg,
        master_id="test_2048",
        glyph_irs=[ir_2048],
        charset=None,
        homogenize=False,
    )
    assert res.compiled_count == 1
    assert not res.failed_glyphs
