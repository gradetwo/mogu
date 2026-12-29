import json
import sqlite3

import pytest

from mogu.corpus.source_grading import (
    apply_visual_grades_to_stage0,
    apply_visual_grade_to_stage0_row,
    build_visual_grade_index,
    load_visual_grades,
    lookup_visual_grade,
    normalize_visual_grade,
    summarize_visual_grades,
    write_visual_grade_registry,
)


def test_visual_grade_normalization_and_validation():
    rec = normalize_visual_grade(
        {"glyph_id": "m/x/九/abc", "char": "九", "script": "kai", "visual_grade": "partial_stroke"}
    )
    assert rec["usable_scope"] == "partial"
    assert "stroke_centerline" in rec["usable_features"]
    with pytest.raises(ValueError):
        normalize_visual_grade({"glyph_id": "x", "visual_grade": "bad"})
    with pytest.raises(ValueError):
        normalize_visual_grade({"visual_grade": "unusable"})
    detail = normalize_visual_grade(
        {"glyph_id": "m/x/欢/def", "char": "欢", "script": "running", "visual_grade": "partial_detail"}
    )
    assert "brush_detail" in detail["usable_features"]
    assert detail["usable_parts"] == []


def test_visual_grade_lookup_priority_and_file_roundtrip(tmp_path):
    reg = [
        {"glyph_id": "g1", "record_id": "r1", "char": "九", "script": "kai", "visual_grade": "unusable",
         "discard_reasons": ["wrong_char"]},
        {"source_id": "s2", "char": "欢", "script": "running", "visual_grade": "partial_detail",
         "usable_features": ["stroke_width"]},
    ]
    p = write_visual_grade_registry(tmp_path / "grades.jsonl", reg)
    loaded = load_visual_grades(p)
    idx = build_visual_grade_index(loaded)
    assert lookup_visual_grade({"glyph_id": "g1"}, idx)["visual_grade"] == "unusable"
    assert lookup_visual_grade({"record_id": "r1"}, idx)["visual_grade"] == "unusable"
    assert lookup_visual_grade({"source_id": "s2", "char": "欢", "script": "running"}, idx)["usable_features"] == ["stroke_width"]
    assert lookup_visual_grade({"source_id": "s2", "char": "欢", "script": "kai"}, idx) is None
    summary = summarize_visual_grades(loaded)
    assert summary["by_grade"] == {"unusable": 1, "partial_detail": 1}


def test_apply_visual_grade_stage0_eligibility():
    base = {
        "record_id": "r1", "char": "九", "provenance_class": "authentic",
        "quality_grade": "A", "visual_gate_status": "PASS", "production_eligible": 1,
        "reference_only": 0, "defect_tags_json": "[]", "metrics_json": "{}",
    }
    partial = apply_visual_grade_to_stage0_row(
        base, {"glyph_id": "g", "visual_grade": "partial_stroke", "usable_parts": [{"kind": "bbox", "bbox_norm": [0, 0, 0.5, 1]}]}
    )
    assert partial["production_eligible"] == 0 and partial["reference_only"] == 1
    assert partial["visual_gate_status"] == "REVIEW"
    assert "visual_partial_stroke" in json.loads(partial["defect_tags_json"])
    m = json.loads(partial["metrics_json"])["visual_source_grade"]
    assert m["usable_scope"] == "partial" and m["usable_parts"][0]["kind"] == "bbox"

    bad = apply_visual_grade_to_stage0_row(
        base, {"glyph_id": "g", "visual_grade": "unusable", "discard_reasons": ["unrecoverable"]}
    )
    assert bad["production_eligible"] == 0 and bad["reference_only"] == 0
    assert bad["quality_grade"] == "C" and bad["visual_gate_status"] == "FAIL"
    assert "visual_unusable:unrecoverable" in json.loads(bad["defect_tags_json"])

    clean = apply_visual_grade_to_stage0_row(
        {**base, "quality_grade": "B", "visual_gate_status": "REVIEW", "production_eligible": 0, "reference_only": 1},
        {"glyph_id": "g", "visual_grade": "full_clean"},
    )
    assert clean["production_eligible"] == 1 and clean["reference_only"] == 0
    assert clean["visual_gate_status"] == "PASS"

    # A visual "full" grade must never override a hard automatic FAIL.
    hard_fail = apply_visual_grade_to_stage0_row(
        {**base, "quality_grade": "C", "visual_gate_status": "FAIL", "production_eligible": 0},
        {"glyph_id": "g", "visual_grade": "full_clean"},
    )
    assert hard_fail["production_eligible"] == 0 and hard_fail["visual_gate_status"] == "FAIL"


def test_apply_registry_to_sqlite_stage0(tmp_path):
    db = tmp_path / "t.db"
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE corpus_stage0 (
            record_id TEXT PRIMARY KEY, source_id TEXT, dataset_id TEXT, char TEXT,
            provenance_class TEXT, quality_grade TEXT, visual_gate_status TEXT,
            production_eligible INTEGER, reference_only INTEGER, defect_tags_json TEXT,
            metrics_json TEXT
        )"""
    )
    conn.execute(
        "INSERT INTO corpus_stage0 VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ("r1", "s1", "d", "九", "authentic", "A", "PASS", 1, 0, "[]", "{}"),
    )
    counts = apply_visual_grades_to_stage0(
        conn,
        [{"record_id": "r1", "glyph_id": "g1", "char": "九", "visual_grade": "unusable", "discard_reasons": ["wrong_char"]}],
    )
    row = conn.execute("SELECT * FROM corpus_stage0 WHERE record_id = 'r1'").fetchone()
    conn.close()
    assert row["production_eligible"] == 0 and row["reference_only"] == 0
    assert row["visual_gate_status"] == "FAIL" and row["quality_grade"] == "C"
    assert counts["unusable"] == 1
