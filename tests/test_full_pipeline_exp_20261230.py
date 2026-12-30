"""Regression tests for the 2026-12-30 full Stage0->font pipeline fixes."""
from __future__ import annotations

import json
import math

import pytest

numpy = pytest.importorskip("numpy")

from mogu.corpus.bridge import _stroke_ir
from mogu.corpus.morphology import _stroke_points_compact, _smooth_polyline_tri5
from mogu.corpus.source_grading import (
    build_stage0_visual_grade_map,
    compact_stage0_lookup,
    compact_visual_grade_record,
)
from mogu.corpus.stage2 import _reverse_stroke
from mogu.corpus.stage3 import (
    _accumulate_partial_evidence,
    _blank_partial_evidence,
    _partial_evidence_to_dict,
)


def test_compact_visual_grade_map_keeps_record_id_and_applies_lookup(tmp_path):
    p = tmp_path / "grades.jsonl"
    rec = {
        "record_id": "r1", "source_id": "s1", "char": "欢", "script": "running",
        "visual_grade": "partial_stroke", "usable_stroke_ids": [0, 1],
        "discard_reasons": ["stroke_broken"], "evidence": ["x" * 1000],
    }
    p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    gm = build_stage0_visual_grade_map(p)
    assert "r1" in gm
    hit = compact_stage0_lookup({"record_id": "r1"}, gm)
    assert hit is not None and hit["record_id"] == "r1"
    assert hit["visual_grade"] == "partial_stroke"
    assert hit["usable_stroke_ids"] == [0, 1]
    # compact helper also accepts a record with glyph_id only and preserves scope
    c = compact_visual_grade_record(
        {"glyph_id": "g1", "visual_grade": "partial_detail", "usable_features": ["width"]}
    )
    assert c["usable_scope"] == "partial"


def test_morphology_prefers_smoothed_dense_centerline_and_preserves_endpoints():
    fine = [[0.0, 0.0], [10.0, 1.0], [20.0, -1.0], [30.0, 1.0], [40.0, 0.0],
            [50.0, 1.0], [60.0, -1.0], [70.0, 0.8], [80.0, 0.0]]
    st = {
        "centerline_fine": fine,
        "centerline_simplified": [[0.0, 0.0], [80.0, 0.0]],
        "entry_pt": [999.0, 999.0], "exit_pt": [888.0, 888.0],
        "body_samples": [[500.0, 500.0]],
    }
    pts, body = _stroke_points_compact(st)
    assert len(pts) == len(fine)
    assert pts[0] == fine[0] and pts[-1] == fine[-1]
    # staircase jitter on interior points is damped
    assert abs(pts[2][1]) < abs(fine[2][1])
    assert len(body) == len(fine) - 2
    # fallback when fine is absent still prefers simplified
    st2 = {"centerline_simplified": [[0, 0], [100, 100]], "entry_pt": [9, 9], "body_samples": []}
    pts2, _ = _stroke_points_compact(st2)
    assert pts2 == [[0.0, 0.0], [100.0, 100.0]]


def test_reverse_stroke_reverses_profiles_and_swaps_entry_exit_side_features():
    st = {
        "entry_pt": [1.0, 2.0], "exit_pt": [9.0, 8.0],
        "body_samples": [[2, 2], [5, 5]], "centerline_fine": [[1, 2], [5, 5], [9, 8]],
        "centerline_simplified": [[1, 2], [9, 8]],
        "pressure_envelope": [0.5, 1.0, 0.8],
        "dryness_profile": [0.1, 0.2, 0.3],
        "pressure_profile": [0.4, 0.6, 0.8],
        "nib_flatness_profile": [0.1, 0.5, 0.9],
        "entry_width_ratio": 1.2, "exit_width_ratio": 0.7,
        "face_asymmetry": 0.25, "r_left_mean": 5.0, "r_right_mean": 3.0,
        "width_samples_em": [10, 20, 30],
    }
    r = _reverse_stroke(st)
    assert r["entry_pt"] == [9.0, 8.0] and r["exit_pt"] == [1.0, 2.0]
    assert r["pressure_envelope"] == [0.8, 1.0, 0.5]
    assert r["dryness_profile"] == [0.3, 0.2, 0.1]
    assert r["pressure_profile"] == [0.8, 0.6, 0.4]
    assert r["nib_flatness_profile"] == [0.9, 0.5, 0.1]
    assert r["entry_width_ratio"] == 0.7 and r["exit_width_ratio"] == 1.2
    assert r["face_asymmetry"] == -0.25
    assert r["r_left_mean"] == 3.0 and r["r_right_mean"] == 5.0
    assert r["centerline_fine"][0] == [9, 8]
    assert r["width_samples_em"] == [30, 20, 10]


def test_bridge_normalizes_pressure_profile_to_schema_bounds():
    stroke = {
        "stroke_class": "heng", "entry_pt": [100, 100], "exit_pt": [900, 100],
        "centerline_simplified": [[100, 100], [500, 100], [900, 100]],
        "width_samples_em": [10, 12, 10], "r_left_mean": 5, "r_right_mean": 5,
        "pressure_envelope": [1.0, 1.04, 1.0],
    }
    ir = _stroke_ir(stroke, 0)
    assert ir is not None
    pp = ir["pressure_profile"]
    assert pp and max(pp) <= 1.0 and min(pp) >= 0.0
    assert math.isclose(max(pp), 1.0, abs_tol=1e-4)


def test_stage3_partial_detail_evidence_accumulates_as_style_only():
    cat_aggs = {"kai": {}}
    master_aggs = {("王", "kai"): {}}
    style = {"ink_density": 0.23, "dryness_mean": 0.12, "flying_silk_mean": 0.04}
    vsg = {"record_id": "r1", "char": "九", "script": "kai", "visual_grade": "partial_detail"}
    grade, used = _accumulate_partial_evidence(
        cat_aggs, master_aggs, cat="kai", callig="王", src="s1",
        style=style, strokes=[], vsg=vsg, w=0.35,
    )
    assert grade == "partial_detail" and used == 0
    for target in (cat_aggs["kai"], master_aggs[("王", "kai")]):
        ev = target["partial_evidence"]
        assert ev["partial_detail_glyphs"] == 1
        assert ev["metrics"]["partial_ink_density"].n == 1
        payload = _partial_evidence_to_dict(ev)
        assert payload["consumption_mode"] == "style_evidence_only_excluded_from_topology"
        assert "ink_density" in payload["fields_consumed"]
        assert "partial_ink_density" in payload["metrics"]


def test_blank_partial_evidence_to_dict_empty_when_no_glyphs():
    assert _partial_evidence_to_dict(_blank_partial_evidence()) == {}
