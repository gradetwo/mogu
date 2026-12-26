"""Offline tests for the expert-dimension morphology stage (Stage 2B)."""
from __future__ import annotations

import json
import sqlite3
import zlib
from pathlib import Path

import pytest

pytest.importorskip("numpy")

from mogu.corpus.morphology import (
    MORPHOLOGY_KEYS,
    assemble_morphology,
    extract_ink_tone_from_crop,
    extract_page_layout,
    extract_stroke_morphology,
    flatten_morphology_metrics,
    run_morphology,
    summarize_morphology,
)
from mogu.corpus.stage2 import run_stage2
from mogu.corpus.stage3 import run_stage3
from mogu.store.db import init_db


def _stroke(idx: int, x0: float, y0: float, x1: float, y1: float, cls: str = "heng",
            pressure: list[float] | None = None, angle: float | None = None) -> dict:
    body = [
        [round(x0 + (x1 - x0) * i / 9.0, 1), round(y0 + (y1 - y0) * i / 9.0, 1)]
        for i in range(1, 9)
    ]
    env = pressure or [1.0] * 12
    ang = angle if angle is not None else 0.0
    return {
        "stroke_idx": idx,
        "stroke_class": cls,
        "entry_pt": [x0, y0],
        "body_samples": body,
        "turn_pts": [],
        "exit_pt": [x1, y1],
        "pressure_envelope": env,
        "r_left_mean": 2.0,
        "r_right_mean": 2.0,
        "chord_angle_deg": ang,
        "arc_chord_ratio": 1.0,
    }


def test_stroke_morphology_extracts_expert_dimensions():
    strokes = [
        _stroke(0, 100, 300, 800, 300, "heng", pressure=[0.5, 0.8, 1.2, 1.4, 1.3, 1.0, 0.9, 0.8, 0.8, 0.9, 1.0, 0.5]),
        _stroke(1, 800, 300, 800, 800, "shu", pressure=[1.0] * 12, angle=90.0),
        _stroke(2, 750, 750, 300, 900, "pie", pressure=[0.4, 0.7, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.3]),
    ]
    structural = {
        "optical_centroid": [430.0, 510.0],
        "ids_operator": "single",
        "component_slots": [
            {"slot_id": "comp_0", "area_ratio": 0.6, "centroid": [300, 400]},
            {"slot_id": "comp_1", "area_ratio": 0.4, "centroid": [700, 400]},
        ],
        "stroke_count_delta": 1,
    }
    m = extract_stroke_morphology(strokes, structural, {})
    assert m["available"] is True
    assert m["quality_meta"]["n_strokes"] == 3
    assert m["stroke_class_distribution"]["counts"] == {"heng": 1, "shu": 1, "pie": 1}
    assert m["stroke_class_transitions"]["pairs"] == {"heng>shu": 1, "shu>pie": 1}
    assert m["length_profile"]["main_stroke"]["stroke_class"] == "heng"
    assert 0.0 <= m["length_profile"]["max_stroke_ratio"] <= 1.0
    assert m["entry_exit_profile"]["available"] is True
    assert m["entry_exit_profile"]["pointed_tip_ratio"] is not None
    assert m["pressure_rhythm"]["available"] is True
    assert m["pressure_rhythm"]["peak_index_mean"] is not None
    assert m["turn_shape"]["turn_basis"] == "connected_stroke_pair_junctions"
    assert m["turn_shape"]["turn_count_ge_20"] >= 1
    assert m["turn_shape"]["square_turn_ratio"] == pytest.approx(1.0)
    assert m["turn_shape"]["intra_stroke_max_turn_deg_mean"] < 1.0
    assert m["metrics"]["square_turn_ratio"] == pytest.approx(1.0)
    assert m["connection_topology"]["connected_pair_count"] >= 1
    assert m["connection_topology"]["edges"]
    assert m["structural_morphology"]["component_count"] == 2
    assert m["structural_morphology"]["max_component_area_ratio"] == 0.6
    assert m["structural_morphology"]["centroid_offset_x"] == pytest.approx(-0.07)
    assert set(m["metrics"]) <= set(MORPHOLOGY_KEYS)

    flat = flatten_morphology_metrics(assemble_morphology(m, None, None))
    assert "stroke_class_entropy" in flat
    assert "entry_angle_abs_mean_deg" in flat
    assert "main_stroke_position" not in flat or isinstance(flat["main_stroke_position"], float)


def test_page_layout_vertical_columns_and_missing_bbox():
    rows = [
        {"record_id": "r1", "bbox_norm": [0.70, 0.10, 0.90, 0.30], "line_index": None, "char_index": 0},
        {"record_id": "r2", "bbox_norm": [0.71, 0.35, 0.88, 0.55], "line_index": None, "char_index": 1},
        {"record_id": "r3", "bbox_norm": [0.20, 0.10, 0.42, 0.30], "line_index": None, "char_index": 2},
        {"record_id": "r4", "bbox_norm": [0.21, 0.34, 0.41, 0.56], "line_index": None, "char_index": 3},
        {"record_id": "r5", "bbox_norm": None, "line_index": None, "char_index": 4},
    ]
    layout = extract_page_layout(rows)
    assert layout["r1"]["available"] is True
    assert layout["r1"]["page"]["line_count"] == 2
    assert layout["r1"]["page"]["line_pitch_ratio"] is not None
    assert layout["r1"]["metrics"]["char_gap_ratio"] >= 0
    assert layout["r1"]["metrics"]["glyph_area_norm"] > 0
    assert "line_axis_sway_norm" in layout["r1"]["metrics"]
    assert layout["r5"]["available"] is False
    assert layout["r5"]["reason"] == "no_bbox"


def test_ink_tone_from_synthetic_crop():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from mogu.corpus.morphology import _parse_bbox  # noqa: F401

    img = np.full((160, 160), 235, dtype=np.uint8)
    img[40:120, 45:115] = 25
    img[65:85, 60:100] = 190  # lighter dry-brush patch inside the dark block
    img[45:50, 48:52] = 235  # small internal gap
    out = extract_ink_tone_from_crop(img, [0.1, 0.1, 0.9, 0.9])
    assert out["status"] == "ok"
    assert out["available"] is True
    assert out["polarity"] == "dark_ink"
    for k in ("ink_tone_mean", "ink_tone_std", "ink_tone_p10", "ink_tone_p90",
              "ink_tone_contrast", "flying_white_ratio", "dry_brush_ratio"):
        assert k in out["metrics"] and out["metrics"][k] is not None
    assert out["metrics"]["dry_brush_ratio"] > 0.05

    flat = np.full((80, 80), 240, dtype=np.uint8)
    out_flat = extract_ink_tone_from_crop(flat, None)
    assert out_flat["available"] is False
    assert out_flat["status"] in ("flat_image", "no_ink")


def _insert_source(conn: sqlite3.Connection, sid: str) -> None:
    conn.execute(
        """INSERT INTO corpus_sources(source_id, dataset_id, source_kind, calligrapher, dynasty, script,
           metadata_json, created_at) VALUES (?,?,?,?,?,?,?,?)""",
        (sid, "test/ds", "test", "测试书家", "唐", "kai", "{}", "2026-01-01T00:00:00+00:00"),
    )


def _insert_stage_inputs(conn: sqlite3.Connection, tmp_path: Path) -> None:
    _insert_source(conn, "s1")
    bboxes = {
        "r1": [0.10, 0.08, 0.42, 0.40],
        "r2": [0.12, 0.46, 0.40, 0.80],
        "r3": [0.58, 0.10, 0.88, 0.42],
    }
    for i, (rid, ch) in enumerate((("r1", "永"), ("r2", "十"), ("r3", "明"))):
        conn.execute(
            """INSERT INTO corpus_characters(record_id, source_id, dataset_id, char, char_index, calligrapher,
               dynasty, script, bbox_norm_json, ground_truth_text, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (rid, "s1", "test/ds", ch, i, "测试书家", "唐", "kai", json.dumps(bboxes[rid]), ch, "2026-01-01T00:00:00+00:00"),
        )
        conn.execute(
            """INSERT INTO corpus_stage0(record_id, source_id, dataset_id, char, provenance_class, quality_grade,
               visual_gate_status, production_eligible, reference_only, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (rid, "s1", "test/ds", ch, "authentic", "A", "PASS", 1, 0, "2026-01-01T00:00:00+00:00"),
        )
        strokes = [
            _stroke(0, 200, 200, 800, 200, "heng"),
            _stroke(1, 500, 150, 500, 850, "shu", angle=90.0),
        ]
        structural = {"aspect_ratio": 1.0, "zhonggong_ratio": 0.42, "ids_operator": "single",
                      "component_slots": [], "benchmark_stroke_count": 2, "stroke_count_delta": 0}
        style = {"kangjian_deg": -3.0, "thick_thin_ratio": 2.0, "ligature_rate": 0.2,
                 "corner_pause_index": 1.0, "ink_density": 0.22, "wavy_strokes_count": 0,
                 "wobble_rms_px": 2.0, "has_horizontal_stroke": True}
        conn.execute(
            """INSERT INTO corpus_stage1(record_id, source_id, dataset_id, char, script, calligrapher, status,
               quality_grade, ink_bbox_json, stroke_count, structural_json, style_json, stroke_keypoints_z, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (rid, "s1", "test/ds", ch, "kai", "测试书家", "ok", "A", "[100,100,900,900]", len(strokes),
             json.dumps(structural, ensure_ascii=False), json.dumps(style, ensure_ascii=False),
             zlib.compress(json.dumps(strokes, ensure_ascii=False).encode("utf-8"), 6),
             "2026-01-01T00:00:00+00:00"),
        )

    cache = tmp_path / "cache"
    (cache / "images").mkdir(parents=True, exist_ok=True)
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    img = np.full((240, 240), 235, dtype=np.uint8)
    for x0, y0, x1, y1 in ((25, 20, 100, 96), (30, 112, 96, 190), (140, 25, 210, 100)):
        img[y0:y1, x0:x1] = 25
    cv2.imwrite(str(cache / "images" / "page.png"), img)
    conn.execute(
        """INSERT INTO corpus_images(source_id, dataset_id, row_index, image_filename, local_relpath,
           image_width, image_height, file_bytes, sha256, status, fetched_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        ("s1", "test/ds", 0, "page.png", "images/page.png", 240, 240, 1000, "x", "ok", "2026-01-01T00:00:00+00:00"),
    )


def test_morphology_full_run_stage3_aggregation_and_cli(tmp_path: Path):
    db = tmp_path / "index.sqlite"
    conn = init_db(db)
    _insert_stage_inputs(conn, tmp_path)
    conn.commit()
    conn.close()
    run_stage2(db, workers=1, progress=False)
    cache = tmp_path / "cache"
    summary = run_morphology(db, cache, workers=1, progress=False)
    assert summary["coverage"]["morphology_ok_rows"] == 3
    assert summary["coverage"]["ink_ok_rows"] == 3
    assert summary["metrics_this_run"]["class_heng_ratio"]["count"] == 3
    assert summary["metrics_this_run"]["ink_tone_mean"]["count"] == 3
    assert summary["metrics_this_run"]["char_gap_ratio"]["count"] == 3

    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    mr = con.execute("SELECT * FROM corpus_morphology WHERE record_id='r1'").fetchone()
    assert mr["status"] == "ok" and mr["ink_status"] == "ok"
    morph = json.loads(mr["morphology_json"])
    assert morph["stroke_morphology"]["available"] is True
    assert morph["page_layout"]["available"] is True
    assert morph["ink_tone"]["available"] is True
    con.close()

    chassis = tmp_path / "chassis.jsonl"
    chassis.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in [
            {"char": "永", "ids": "永", "ids_operator": "single", "components": [{"slot": "single", "radical": "永"}],
             "stroke_count": 5, "stroke_order_priors": ["dian", "heng", "shu", "pie", "na"]},
            {"char": "十", "ids": "十", "ids_operator": "single", "components": [{"slot": "single", "radical": "十"}],
             "stroke_count": 2, "stroke_order_priors": ["heng", "shu"]},
            {"char": "明", "ids": "⿰日月", "ids_operator": "⿰",
             "components": [{"slot": "left", "radical": "日"}, {"slot": "right", "radical": "月"}],
             "stroke_count": 8, "stroke_order_priors": ["shu", "heng"]},
            {"char": "水", "ids": "水", "ids_operator": "single", "components": [{"slot": "single", "radical": "水"}],
             "stroke_count": 4, "stroke_order_priors": ["shu", "pie", "na"]},
        ]) + "\n", encoding="utf-8"
    )
    export = tmp_path / "export"
    s3 = run_stage3(db, chassis_path=chassis, export_dir=export, progress=False)
    assert s3["input"]["rows_with_morphology"] == 3
    assert s3["categories"]["kai"]["bank"]["morphology_metrics_available"] > 0

    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    rec = json.loads(con.execute(
        "SELECT record_json FROM corpus_stage3 WHERE script_category='kai' AND char='永'"
    ).fetchone()[0])
    assert rec["morphology_stats"]
    assert any(v["source"] in ("shrunk_to_category", "raw") for v in rec["morphology_stats"].values())
    unseen = json.loads(con.execute(
        "SELECT record_json FROM corpus_stage3 WHERE script_category='kai' AND char='水'"
    ).fetchone()[0])
    assert unseen["source"] == "chassis_prior"
    assert unseen["morphology_stats"]
    assert all(v["source"] == "category_prior" for v in unseen["morphology_stats"].values())
    cm_payload = json.loads(con.execute(
        "SELECT payload_json FROM corpus_stage3_category_masters WHERE script_category='kai'"
    ).fetchone()[0])
    assert cm_payload["morphology_macro"]
    ajson = json.loads(con.execute("SELECT asset_json FROM corpus_stage3_master_assets LIMIT 1").fetchone()[0])
    assert "morphology_macro" in ajson and ajson["morphology_macro"]
    con.close()

    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(Path("schemas/category_statistical_skeleton.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(rec, schema)

    from mogu.cli import main
    assert main(["corpus", "morphology-summary", "--db", str(db)]) == 0
    ms = summarize_morphology(db)
    assert ms["coverage"]["morphology_ok_rows"] == 3
    assert ms["metric_count"] == len(MORPHOLOGY_KEYS)

def test_extract_stroke_morphology_nearest_distance_mean_is_symmetric_and_finite():
    from mogu.corpus.morphology import extract_stroke_morphology

    strokes = [
        {"stroke_idx": 0, "stroke_class": "heng", "entry_pt": [100.0, 200.0], "exit_pt": [500.0, 200.0],
         "body_samples": [[300.0, 200.0]], "pressure_envelope": [1.0] * 12, "chord_angle_deg": 0.0},
        {"stroke_idx": 1, "stroke_class": "heng", "entry_pt": [100.0, 300.0], "exit_pt": [500.0, 300.0],
         "body_samples": [[300.0, 300.0]], "pressure_envelope": [1.0] * 12, "chord_angle_deg": 0.0},
        {"stroke_idx": 2, "stroke_class": "heng", "entry_pt": [100.0, 500.0], "exit_pt": [500.0, 500.0],
         "body_samples": [[300.0, 500.0]], "pressure_envelope": [1.0] * 12, "chord_angle_deg": 0.0},
    ]
    res = extract_stroke_morphology(strokes)
    # Pairwise nearest distances: s0->s1 = 100, s1->s0 = 100, s2->s1 = 200 => mean = 400/3 = 133.33
    ndm = res["connection_topology"]["nearest_distance_mean"]
    assert ndm is not None
    assert abs(ndm - 133.33) < 0.05
