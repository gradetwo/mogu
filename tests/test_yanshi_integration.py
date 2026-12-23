"""Tests for yanshi-fit augmentation: Stage 1 refinement, L2 physics prior, font QA."""

from __future__ import annotations

import json
import sqlite3
import zlib
from pathlib import Path

import numpy as np

from mogu.compose.request_builder import build_style_fit_request
from mogu.config import MoguConfig
from mogu.corpus.geometry_confidence import score_stage1_geometry
from mogu.corpus import yanshi_refine
from mogu.corpus.yanshi_refine import select_low_confidence_rows, yanshi_ir_to_stage1_strokes
from mogu.font.builder import build_ttf_font
from mogu.font.yanshi_qa import attach_yanshi_qa_to_manifest, render_ttf_glyph_image, run_yanshi_font_qa
from mogu.stats.physics_style import aggregate_physics_observations, extract_physics_observation

from .conftest import make_sample_ir


def _fake_quality_ir(metrics: dict, confidence: float = 0.9) -> dict:
    return {
        "glyphs": [
            {
                "strokes": [],
                "quality": {"confidence": confidence, "metrics": metrics},
            }
        ]
    }


def test_geometry_confidence_distinguishes_clean_and_mismatched() -> None:
    good = [
        {
            "stroke_class": "heng",
            "centerline_simplified": [[0, 0], [10, 0], [20, 0], [30, 0]],
            "centerline_fit": {"max_error_em": 4.0, "bezier_error_em": 16.0},
        }
        for _ in range(4)
    ]
    conf = score_stage1_geometry(good, {"benchmark_stroke_count": 4}, skeleton_stats={"stroke_geometry": {
        "chains_before_normalize": 4, "merges": 0, "drops": 0, "spurs_pruned": 0,
    }})
    assert conf["score"] > 0.9 and conf["level"] == "high"

    bad = good + [
        {
            "stroke_class": "dian",
            "centerline_simplified": [[0, 0], [1, 1]],
            "centerline_fit": {"max_error_em": 30.0, "bezier_error_em": 16.0},
        }
        for _ in range(6)
    ]
    conf_bad = score_stage1_geometry(bad, {"benchmark_stroke_count": 4}, skeleton_stats={"stroke_geometry": {
        "chains_before_normalize": 18, "merges": 10, "drops": 4, "spurs_pruned": 2,
    }})
    assert conf_bad["score"] < conf["score"] and conf_bad["level"] == "low"
    assert any(r.startswith("stroke_count_mismatch") for r in conf_bad["reasons"])


def test_yanshi_ir_maps_back_to_stage1_schema() -> None:
    ir = {
        "glyphs": [
            {
                "strokes": [
                    {
                        "kind": "heng",
                        "entry_style": "hidden_tip",
                        "exit_style": "square",
                        "corner_style": "none",
                        "centerline": {
                            "knots": [
                                {"x_em": 220, "y_em": 320, "width_left_em": 20, "width_right_em": 28, "pressure": 0.7},
                                {"x_em": 500, "y_em": 295, "width_left_em": 18, "width_right_em": 22, "pressure": 0.9},
                                {"x_em": 760, "y_em": 275, "width_left_em": 22, "width_right_em": 30, "pressure": 0.8},
                            ]
                        },
                    }
                ]
            }
        ]
    }
    strokes = yanshi_ir_to_stage1_strokes(ir, script="kai")
    assert len(strokes) == 1
    st = strokes[0]
    assert st["stroke_class"] == "heng" and st["yanshi_refined"] is True
    assert len(st["centerline_simplified"]) >= 2
    assert len(st["width_samples_em"]) >= 2
    assert len(st["pressure_envelope"]) == 12
    assert st["centerline_bezier"] and "max_error_em" in st["centerline_fit"]


def _make_minimal_stage1_db(db_path: Path) -> None:
    c = sqlite3.connect(str(db_path))
    c.executescript(
        """
        CREATE TABLE corpus_stage1 (record_id TEXT PRIMARY KEY, source_id TEXT, dataset_id TEXT, char TEXT,
          script TEXT, calligrapher TEXT, stroke_count INTEGER, structural_json TEXT, style_json TEXT,
          stroke_keypoints_z BLOB, status TEXT);
        CREATE TABLE corpus_characters (record_id TEXT PRIMARY KEY, source_id TEXT, char TEXT, bbox_norm_json TEXT);
        CREATE TABLE corpus_images (source_id TEXT, local_relpath TEXT);
        """
    )
    old_strokes = [{"stroke_class": "dian", "centerline_simplified": [[0, 0], [1, 0]]} for _ in range(8)]
    c.execute(
        "INSERT INTO corpus_stage1 VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ("r1", "s1", "ds", "不", "kai", "测试", 8, '{"benchmark_stroke_count":4}', "{}",
         zlib.compress(json.dumps(old_strokes).encode()), "ok"),
    )
    c.execute("INSERT INTO corpus_characters VALUES ('r1','s1','不','[]')")
    c.execute("INSERT INTO corpus_images VALUES ('s1','img.png')")
    c.commit()
    c.close()


def test_select_low_confidence_and_refine_writeback(tmp_path: Path, tmp_cfg: MoguConfig, monkeypatch) -> None:
    db = tmp_path / "test.sqlite"
    _make_minimal_stage1_db(db)
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    rows = select_low_confidence_rows(conn, threshold=0.6, limit=5, scan_limit=100)
    conn.close()
    assert len(rows) == 1 and rows[0]["record_id"] == "r1"
    assert rows[0]["confidence"]["level"] == "low"

    cfg = tmp_cfg
    monkeypatch.setattr(yanshi_refine, "load_gray_image", lambda p: np.zeros((64, 64), dtype=np.uint8))
    monkeypatch.setattr(yanshi_refine, "crop_with_bbox", lambda gray, bbox: (np.zeros((64, 64), dtype=np.uint8), (0, 0, 64, 64), {}))
    new_strokes = [
        {
            "stroke_class": "heng",
            "centerline_simplified": [[0, 0], [10, 0], [20, 0]],
            "centerline_fit": {"max_error_em": 3.0, "bezier_error_em": 16.0},
        }
        for _ in range(4)
    ]
    monkeypatch.setattr(
        yanshi_refine,
        "refine_stage1_with_yanshi",
        lambda old, **kwargs: {
            "strokes": new_strokes,
            "ir_doc": {"glyphs": []},
            "quality": {"metrics": {"topology_ok": True, "actual_strokes": 4}},
            "ir_path": str(Path(kwargs["out_dir"]) / "ir.json"),
        },
    )
    summary = yanshi_refine.run_refine_low_confidence(
        cfg, db_path=db, cache_dir=tmp_path, threshold=0.6, limit=2,
        write=True, run_dir=tmp_path / "refine", progress=False,
    )
    assert summary["refined"] == 1 and summary["errors"] == 0
    conn = sqlite3.connect(str(db))
    row = conn.execute("SELECT stroke_count, stroke_keypoints_z, structural_json FROM corpus_stage1 WHERE record_id='r1'").fetchone()
    conn.close()
    assert row[0] == 4
    strokes = json.loads(zlib.decompress(row[1]).decode())
    assert len(strokes) == 4 and strokes[0]["yanshi_refined"] is True
    structural = json.loads(row[2])
    assert structural["yanshi_refine"]["source"] == "yanshi-fit fit-single"
    assert structural["geometry_confidence"]["score"] > 0.6


def test_physics_prior_extraction_aggregation_and_request_bounds(tmp_cfg: MoguConfig) -> None:
    ir = {
        "material": {
            "fitted_nib_angle_deg": 158.9, "fitted_nib_ar": 1.8, "side_brush_ratio": 0.44,
            "fitted_material": {"water_load": 0.42, "dry_edge_crispness": 0.31, "tip_ink": 0.9, "belly_ink": 0.7, "size_scale": 1.0},
            "brush_name": "wolf_hair",
        },
        "glyphs": [{
            "strokes": [{
                "entry_style": "hidden_tip", "exit_style": "square", "corner_style": "folded",
                "connection": {"from_prev": "none", "to_next": "travel"},
                "centerline": {"knots": [
                    {"pressure": 0.8, "speed_em_s": 420, "dwell_ms": 12, "roll_deg": 4, "z": 0.4,
                     "width_left_em": 20, "width_right_em": 26},
                    {"pressure": 0.65, "speed_em_s": 500, "dwell_ms": 8, "roll_deg": -2, "z": 0.6,
                     "width_left_em": 18, "width_right_em": 24},
                ]},
            }],
            "quality": {"metrics": {"soft_iou": 0.88, "total_loss": 0.15, "width_rel_err": 0.2, "topology_ok": True}},
        }],
    }
    obs1 = extract_physics_observation(ir, char="右", record_id="r1")
    obs2 = extract_physics_observation({**ir, "material": {**ir["material"], "fitted_nib_angle_deg": 160.0}}, char="永", record_id="r2")
    prior = aggregate_physics_observations([obs1, obs2], master_id="m", script="kai")
    assert prior["sources"]["sample_count"] == 2 and prior["sources"]["total_strokes"] == 2
    assert 158.9 <= prior["material"]["nib_angle_deg"]["median"] <= 160
    assert prior["material"]["brush_names"]["wolf_hair"]["count"] == 2
    assert prior["kinematics"]["pressure"]["n"] == 4
    assert prior["styles"]["entry"]["hidden_tip"]["ratio"] == 1.0
    assert 0.3 < prior["material_hints"]["water_load"] < 0.5

    style_pack = {
        "material": {"water_load": {"median": 0.5, "mad": 0.1}},
        "physics_prior": {
            **prior,
            "material_hints": {"water_load": 0.7},
        },
    }
    req = build_style_fit_request(tmp_cfg, master_id="m", char="永", script="kai", style_pack_doc=style_pack)
    wb = req["material_bounds"]["water_load"]
    assert abs(wb["median"] - 0.58) < 1e-6  # 0.60*0.5 + 0.40*0.7
    assert wb["physics_median"] == 0.7 and wb["source"] == "blended_physics_prior"
    assert req["retrieval"]["physics_prior"]["sample_count"] == 2
    assert req["retrieval"]["physics_prior"]["material_hints"]["water_load"] == 0.7


def test_font_yanshi_qa_flags_and_manifest(tmp_cfg: MoguConfig, monkeypatch) -> None:
    res = build_ttf_font(tmp_cfg, master_id="m", glyph_irs=[make_sample_ir(char="永", glyph_id="m/w/永/0")], weight="Regular")
    img = render_ttf_glyph_image(res.ttf_path, "永", tmp_cfg.paths.runs / "glyph_test.png")
    assert img.exists()

    from mogu.font import yanshi_qa

    good = _fake_quality_ir({
        "total_loss": 0.12, "soft_iou": 0.91, "width_rel_err": 0.18,
        "topology_ok": True, "topology_count_ok": True, "expected_strokes": 3, "actual_strokes": 3,
    }, confidence=0.9)
    monkeypatch.setattr(yanshi_qa, "run_fit_single", lambda *a, **k: good)
    build_dir = res.manifest_path.parent
    report = run_yanshi_font_qa(res.ttf_path, out_dir=build_dir / "yanshi_qa", chars=["永"], limit=1, progress=False)
    assert report["passed"] is True and report["flagged_count"] == 0
    manifest = attach_yanshi_qa_to_manifest(build_dir, report)
    assert manifest["yanshi_qa_status"] == "passed"

    bad = _fake_quality_ir({
        "total_loss": 0.52, "soft_iou": 0.58, "width_rel_err": 0.62,
        "topology_ok": False, "topology_count_ok": False, "expected_strokes": 3, "actual_strokes": 7,
    }, confidence=0.4)
    monkeypatch.setattr(yanshi_qa, "run_fit_single", lambda *a, **k: bad)
    report_bad = run_yanshi_font_qa(res.ttf_path, out_dir=build_dir / "yanshi_qa_bad", chars=["永"], limit=1, progress=False)
    assert report_bad["passed"] is False and report_bad["flagged_count"] == 1
    flags = report_bad["results"][0]["flags"]
    assert "topology_not_ok" in flags and "topology_count_mismatch" in flags
    assert report_bad["results"][0]["repair_hints"]

def test_refine_rejects_worse_stroke_count_even_if_score_rises(tmp_path: Path, tmp_cfg: MoguConfig, monkeypatch) -> None:
    db = tmp_path / "test_reject.sqlite"
    _make_minimal_stage1_db(db)
    cfg = tmp_cfg
    monkeypatch.setattr(yanshi_refine, "load_gray_image", lambda p: np.zeros((64, 64), dtype=np.uint8))
    monkeypatch.setattr(yanshi_refine, "crop_with_bbox", lambda gray, bbox: (np.zeros((64, 64), dtype=np.uint8), (0, 0, 64, 64), {}))
    # 3 strokes vs expected 4 is closer than 8; here old=8, new=4 IS better. Use 11 new strokes
    # so the stroke count becomes strictly worse while the mocked quality score improves.
    bad_new = [
        {"stroke_class": "dian", "centerline_simplified": [[0, 0], [10, 0]], "yanshi_refined": True}
        for _ in range(11)
    ]
    monkeypatch.setattr(
        yanshi_refine,
        "refine_stage1_with_yanshi",
        lambda old, **kwargs: {
            "strokes": bad_new,
            "ir_doc": {"glyphs": []},
            "quality": {"metrics": {"topology_ok": False, "actual_strokes": 11}},
            "ir_path": str(Path(kwargs["out_dir"]) / "ir.json"),
        },
    )
    summary = yanshi_refine.run_refine_low_confidence(
        cfg, db_path=db, cache_dir=tmp_path, threshold=0.6, limit=2,
        write=True, run_dir=tmp_path / "refine_reject", progress=False,
    )
    assert summary["refined"] == 0 and summary["rejected"] == 1
    res = summary["results"][0]
    assert res["status"] == "rejected_no_gain"
    assert res["rejected_reason"].startswith("stroke_count_worse:8->11")
    conn = sqlite3.connect(str(db))
    row = conn.execute("SELECT stroke_count, stroke_keypoints_z FROM corpus_stage1 WHERE record_id='r1'").fetchone()
    conn.close()
    assert row[0] == 8 and len(json.loads(zlib.decompress(row[1]).decode())) == 8
