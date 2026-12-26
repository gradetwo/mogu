"""Offline tests for corpus Stage 2 prior optimisation and Stage 3 skeletons/master assets."""
from __future__ import annotations

import json
import sqlite3
import zlib
from pathlib import Path

import pytest

pytest.importorskip("numpy")

from mogu.corpus.stage2 import (
    canonicalize_stroke_direction,
    optimize_stage1_features,
    run_stage2,
    summarize_stage2,
)
from mogu.corpus.stage3 import CANONICAL_SCRIPT_5, load_chassis, run_stage3, summarize_stage3
from mogu.store.db import init_db


def _line_stroke(idx: int, x0: float, y0: float, x1: float, y1: float, cls: str = "heng") -> dict:
    body = [
        [round(x0 + (x1 - x0) * i / 9.0, 1), round(y0 + (y1 - y0) * i / 9.0, 1)]
        for i in range(1, 9)
    ]
    return {
        "stroke_idx": idx,
        "stroke_class": cls,
        "entry_pt": [x0, y0],
        "body_samples": body,
        "turn_pts": [],
        "exit_pt": [x1, y1],
        "pressure_envelope": [1.0] * 12,
        "r_left_mean": 2.0,
        "r_right_mean": 2.0,
        "chord_angle_deg": 0.0,
        "arc_chord_ratio": 1.0,
    }


def _kinds(strokes: list[dict]) -> list[str]:
    return [s["stroke_class"] for s in strokes]


def _insert_source(conn: sqlite3.Connection, sid: str, dataset_id: str = "test/ds", script: str = "kai") -> None:
    conn.execute(
        """INSERT INTO corpus_sources(source_id, dataset_id, source_kind, calligrapher, dynasty, script,
           metadata_json, created_at) VALUES (?,?,?,?,?,?,?,?)""",
        (sid, dataset_id, "test", "测试书家", "唐", script, "{}", "2026-01-01T00:00:00+00:00"),
    )


def _insert_char(conn: sqlite3.Connection, rid: str, sid: str, ch: str, script: str | None = "kai",
                 dataset_id: str = "test/ds", calligrapher: str = "测试书家") -> None:
    conn.execute(
        """INSERT INTO corpus_characters(record_id, source_id, dataset_id, char, char_index, calligrapher,
           dynasty, script, bbox_norm_json, ground_truth_text, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (rid, sid, dataset_id, ch, 0, calligrapher, "唐", script, None, ch, "2026-01-01T00:00:00+00:00"),
    )


def _insert_stage0(conn: sqlite3.Connection, rid: str, sid: str, ch: str, grade: str = "A",
                   production: int = 1, dataset_id: str = "test/ds") -> None:
    conn.execute(
        """INSERT INTO corpus_stage0(record_id, source_id, dataset_id, char, provenance_class, quality_grade,
           visual_gate_status, production_eligible, reference_only, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (rid, sid, dataset_id, ch, "authentic", grade, "PASS" if grade == "A" else "REVIEW",
         1 if production else 0, 0 if production else 1, "2026-01-01T00:00:00+00:00"),
    )


def _insert_stage1(conn: sqlite3.Connection, rid: str, sid: str, ch: str, script: str | None,
                   strokes: list[dict], status: str = "ok", grade: str = "A",
                   structural: dict | None = None, style: dict | None = None) -> None:
    structural = structural or {
        "aspect_ratio": 1.0, "zhonggong_ratio": 0.42, "ids_operator": "single",
        "component_slots": [], "benchmark_stroke_count": 4, "stroke_count_delta": len(strokes) - 4,
    }
    style = style or {
        "kangjian_deg": -4.0, "thick_thin_ratio": 2.0, "ligature_rate": 0.2,
        "corner_pause_index": 1.0, "ink_density": 0.22, "wavy_strokes_count": 0,
        "wobble_rms_px": 2.0, "has_horizontal_stroke": True,
    }
    conn.execute(
        """INSERT INTO corpus_stage1(record_id, source_id, dataset_id, char, script, calligrapher, status,
           quality_grade, ink_bbox_json, stroke_count, structural_json, style_json, stroke_keypoints_z, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            rid, sid, "test/ds", ch, script, "测试书家", status, grade,
            "[100,100,900,900]", len(strokes), json.dumps(structural, ensure_ascii=False),
            json.dumps(style, ensure_ascii=False),
            zlib.compress(json.dumps(strokes, ensure_ascii=False).encode("utf-8"), 6) if status == "ok" else None,
            "2026-01-01T00:00:00+00:00",
        ),
    )


def test_stage2_direction_and_script_priors():
    # Reversed heng (right->left) must be flipped to left->right.
    rev_heng = _line_stroke(0, 800, 300, 200, 300, "heng")
    fixed, rev, _ = canonicalize_stroke_direction(rev_heng)
    assert rev is True
    assert fixed["entry_pt"][0] < fixed["exit_pt"][0]
    assert fixed["exit_pt"] == [800.0, 300.0]
    assert fixed["body_samples"][0][0] < fixed["body_samples"][-1][0]

    # Reversed shu (bottom->top) must be flipped to top->bottom.
    rev_shu = _line_stroke(0, 500, 800, 500, 200, "shu")
    fixed2, rev2, _ = canonicalize_stroke_direction(rev_shu)
    assert rev2 is True and fixed2["entry_pt"][1] < fixed2["exit_pt"][1]

    # Kai: two hengs with one outlier angle are pulled toward the glyph axis.
    heng_a = _line_stroke(0, 100, 300, 800, 263, "heng")  # about -3 degrees
    heng_b = _line_stroke(1, 100, 500, 800, 584, "heng")  # about +7 degrees
    out = optimize_stage1_features("十", "kai", {}, {"has_horizontal_stroke": True}, [heng_a, heng_b])
    assert out["rule_mode"] == "orthodox_hv_prior"
    assert out["prior_log"]["axis_adjusted"] >= 1
    assert out["prior_log"]["axis_jitter_after_deg"] < out["prior_log"]["axis_jitter_before_deg"]
    angles = [s["chord_angle_deg"] for s in out["stroke_keypoints"]]
    assert max(angles) < 7.0 and min(angles) > -3.0

    # Running/cursive and unknown scripts now receive a gentle adaptive axis correction
    # (jitter reduced) without being flattened to a strict 0-degree orthodox prior.
    run_out = optimize_stage1_features("十", "running", {}, {"has_horizontal_stroke": True}, [heng_a, heng_b])
    assert run_out["rule_mode"] == "running_cursive_adaptive"
    assert run_out["prior_log"]["axis_adjusted"] >= 1
    assert run_out["prior_log"]["axis_jitter_after_deg"] < run_out["prior_log"]["axis_jitter_before_deg"]
    run_angles = [s["chord_angle_deg"] for s in run_out["stroke_keypoints"]]
    assert max(abs(a) for a in run_angles) > 2.0
    unk_out = optimize_stage1_features("十", None, {}, {"has_horizontal_stroke": True}, [heng_a, heng_b])
    assert unk_out["rule_mode"] == "unknown_adaptive"
    assert unk_out["effective_script"] == "unknown"
    assert unk_out["prior_log"]["axis_adjusted"] >= 1
    assert unk_out["prior_log"]["axis_jitter_after_deg"] < unk_out["prior_log"]["axis_jitter_before_deg"]


def test_stage2_run_resume_and_cli(tmp_path: Path):
    db = tmp_path / "index.sqlite"
    conn = init_db(db)
    _insert_source(conn, "s1", script="kai")
    _insert_char(conn, "r1", "s1", "十", script="kai")
    _insert_char(conn, "r2", "s1", "永", script="kai")
    _insert_stage1(conn, "r1", "s1", "十", "kai", [
        _line_stroke(0, 800, 300, 200, 300, "heng"),
        _line_stroke(1, 500, 200, 500, 800, "shu"),
    ])
    _insert_stage1(conn, "r2", "s1", "永", "kai", [], status="no_ink")
    conn.commit()
    conn.close()

    summary = run_stage2(db, workers=2, progress=False, batch_size=1)
    assert summary["coverage"]["stage2_rows"] == 2
    assert summary["stage2"]["by_status"].get("ok") == 1
    assert summary["stage2"]["by_status"].get("stage1_no_ink") == 1
    assert summary["stage2"]["total_direction_fixes"] >= 1

    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    r = con.execute("SELECT * FROM corpus_stage2 WHERE record_id='r1'").fetchone()
    assert r["status"] == "ok"
    assert r["rule_mode"] == "orthodox_hv_prior"
    strokes = json.loads(zlib.decompress(r["strokes_z"]).decode("utf-8"))
    assert strokes[0]["entry_pt"][0] < strokes[0]["exit_pt"][0]
    style = json.loads(r["style_json"])
    assert style["stage2"]["rule_mode"] == "orthodox_hv_prior"
    assert style["reversed_strokes_count"] == 0
    assert json.loads(r["prior_log_json"])["schema_version"] == "mogu-corpus-stage2/1.0"
    r2 = con.execute("SELECT * FROM corpus_stage2 WHERE record_id='r2'").fetchone()
    assert r2["status"] == "stage1_no_ink" and r2["strokes_z"] is None
    con.close()

    summary2 = run_stage2(db, workers=1, progress=False, skip_existing=True)
    assert summary2["run"]["characters_processed"] == 0

    from mogu.cli import main

    rc = main(["corpus", "stage2-summary", "--db", str(db)])
    assert rc == 0


def _chassis_file(tmp_path: Path) -> Path:
    rows = [
        {"char": "永", "ids": "永", "ids_operator": "single", "components": [{"slot": "single", "radical": "永"}],
         "stroke_count": 5, "stroke_order_priors": ["dian", "heng", "shu", "pie", "na"]},
        {"char": "十", "ids": "十", "ids_operator": "single", "components": [{"slot": "single", "radical": "十"}],
         "stroke_count": 2, "stroke_order_priors": ["heng", "shu"]},
        {"char": "明", "ids": "⿰日月", "ids_operator": "⿰",
         "components": [{"slot": "left", "radical": "日"}, {"slot": "right", "radical": "月"}],
         "stroke_count": 8, "stroke_order_priors": ["shu", "heng"]},
    ]
    p = tmp_path / "chassis.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return p


def _make_stage3_input(tmp_path: Path):
    db = tmp_path / "index.sqlite"
    conn = init_db(db)
    _insert_source(conn, "s_kai", script="kai")
    _insert_source(conn, "s_run", script="running")
    _insert_char(conn, "r1", "s_kai", "永", script="kai", calligrapher="书家甲")
    _insert_char(conn, "r2", "s_kai", "十", script="kai", calligrapher="书家甲")
    _insert_char(conn, "r3", "s_run", "明", script="running", calligrapher="书家乙")
    _insert_char(conn, "r4", "s_kai", "永", script="kai", calligrapher="书家甲")
    _insert_char(conn, "r5", "s_kai", "永", script=None, calligrapher="书家丙")
    for rid, sid, ch, grade, prod in (
        ("r1", "s_kai", "永", "A", 1), ("r2", "s_kai", "十", "A", 1),
        ("r3", "s_run", "明", "A", 1), ("r4", "s_kai", "永", "B", 0), ("r5", "s_kai", "永", "A", 1),
    ):
        _insert_stage0(conn, rid, sid, ch, grade=grade, production=prod)
    _insert_stage1(conn, "r1", "s_kai", "永", "kai", [
        _line_stroke(0, 200, 200, 800, 200, "heng"), _line_stroke(1, 500, 100, 500, 900, "shu"),
        _line_stroke(2, 500, 300, 250, 800, "pie"),
    ])
    _insert_stage1(conn, "r2", "s_kai", "十", "kai", [
        _line_stroke(0, 150, 400, 850, 370, "heng"), _line_stroke(1, 500, 150, 500, 850, "shu"),
    ])
    _insert_stage1(conn, "r3", "s_run", "明", "running", [
        _line_stroke(0, 200, 300, 450, 300, "heng"), _line_stroke(1, 650, 200, 650, 800, "shu"),
        _line_stroke(2, 250, 600, 700, 750, "na"),
    ])
    _insert_stage1(conn, "r4", "s_kai", "永", "kai", [_line_stroke(0, 200, 200, 800, 200, "heng")])
    _insert_stage1(conn, "r5", "s_kai", "永", None, [_line_stroke(0, 200, 200, 800, 200, "heng")])
    conn.commit()
    conn.close()
    run_stage2(db, workers=1, progress=False)
    return db


def test_stage3_bank_masters_and_schema(tmp_path: Path):
    db = _make_stage3_input(tmp_path)
    chassis = _chassis_file(tmp_path)
    export = tmp_path / "export"
    summary = run_stage3(db, chassis_path=chassis, export_dir=export, progress=False)
    assert summary["coverage"]["stage3_bank_rows"] == 5 * 3
    assert summary["coverage"]["category_masters"] == 5
    assert summary["coverage"]["master_assets"] == 2
    assert summary["input"]["unlabeled_skipped"] == 1
    assert summary["input"]["eligible_by_script"].get("kai") == 2
    assert summary["input"]["eligible_by_script"].get("running") == 1

    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    rows = con.execute("SELECT * FROM corpus_stage3").fetchall()
    assert len(rows) == 15
    by_key = {(r["script_category"], r["char"]): r for r in rows}
    assert by_key[("kai", "永")]["support_count"] == 1
    assert by_key[("kai", "永")]["source"] in ("observed", "mixed")
    assert by_key[("kai", "十")]["support_count"] == 1
    assert by_key[("kan", "永") if False else ("running", "永")]["source"] == "chassis_prior"
    assert by_key[("kai", "明")]["source"] == "chassis_prior"
    assert by_key[("running", "明")]["support_count"] == 1
    assert by_key[("kai", "明")]["in_gb2312"] == 1

    # Validate per-char record against the published schema.
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(Path("schemas/category_statistical_skeleton.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(json.loads(by_key[("kai", "永")]["record_json"]), schema)
    jsonschema.validate(json.loads(by_key[("running", "十")]["record_json"]), schema)

    assert (export / "layer1_categories" / "kai" / "master_skeleton.json").exists()
    bank_lines = (export / "layer1_categories" / "kai" / "full_charset.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(bank_lines) == 3
    master_files = list((export / "layer2_masters").glob("*/*.json"))
    assert len(master_files) == 2
    asset = json.loads(master_files[0].read_text(encoding="utf-8"))
    assert {"macro_metrics", "stroke_atoms", "radical_bank", "exemplars"} <= set(asset)
    # Stage 3 radical bank now carries exemplar stroke geometry so downstream retrieval
    # can operate without a legacy L2 style-pack radical_bank.jsonl.
    assert any(e.get("strokes") and e.get("centerline_em", e["strokes"][0].get("centerline_em")) for e in asset["radical_bank"])
    cm = json.loads((export / "layer1_categories" / "kai" / "master_skeleton.json").read_text(encoding="utf-8"))
    assert any(e.get("strokes") for e in cm["radical_bank"])
    assert all("schema_version" in e for e in cm["radical_bank"] if e.get("strokes"))
    # Semantic slots are preserved and each radical carries only its own strokes
    # (明 = ⿰日月 -> left/right, not two whole-glyph copies both labelled single).
    run_assets = list((export / "layer2_masters").glob("running/*.json"))
    assert run_assets
    run_asset = json.loads(run_assets[0].read_text(encoding="utf-8"))
    assert {e.get("slot") for e in run_asset["radical_bank"]} & {"left", "right"}
    assert any(e.get("component") == "日" and e.get("slot") == "left" for e in run_asset["radical_bank"])
    assert any(e.get("component") == "月" and e.get("slot") == "right" for e in run_asset["radical_bank"])
    exported_rows = [json.loads(x) for x in bank_lines]
    assert any(r.get("char") == "永" and r.get("exemplar_strokes") for r in exported_rows)
    con.close()

    s2 = summarize_stage3(db)
    assert s2["coverage"]["stage3_bank_rows"] == 15
    assert s2["coverage"]["category_masters"] == 5
    assert s2["coverage"]["master_assets"] == 2


def test_stage3_cli_and_summary(tmp_path: Path, capsys):
    db = _make_stage3_input(tmp_path)
    chassis = _chassis_file(tmp_path)
    out = tmp_path / "stage3_summary.json"
    export = tmp_path / "export_cli"
    from mogu.cli import main

    rc = main([
        "corpus", "stage3", "--db", str(db), "--chassis", str(chassis),
        "--export-dir", str(export), "--quiet", "--out", str(out),
    ])
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["coverage"]["stage3_bank_rows"] == 15
    capsys.readouterr()
    rc2 = main(["corpus", "stage3-summary", "--db", str(db)])
    assert rc2 == 0
    assert '"stage3_bank_rows": 15' in capsys.readouterr().out


def test_load_chassis_components_and_gb2312(tmp_path: Path):
    chassis = _chassis_file(tmp_path)
    rows = load_chassis(chassis)
    assert [r["char"] for r in rows] == ["永", "十", "明"]
    assert rows[2]["components"] == ["日", "月"]
    assert rows[2]["ids_operator"] == "⿰"
    assert all(r["in_gb2312"] for r in rows)
    assert CANONICAL_SCRIPT_5 == ("kai", "running", "cursive", "clerical", "seal")

def test_stroke_atom_acc_pressure_denominator_and_nan_guard():
    import math
    from mogu.corpus.stage3 import StrokeAtomAcc

    acc = StrokeAtomAcc()
    acc.add(0.0, 1.0, 200.0, 5.0, [1.2] * 12, 2.0)
    acc.add(10.0, 1.1, 220.0, 6.0, None, 2.0)  # missing pressure must not dilute pressure mean
    acc.add(float("nan"), 1.0, 200.0, 5.0, [0.5] * 12, 1.0)  # NaN must be ignored
    acc.add(5.0, 1.0, 200.0, 5.0, [float("nan")] * 12, 1.0)  # NaN pressure must not poison pressure
    d = acc.to_dict()
    assert d["sample_count"] == 3
    assert math.isfinite(d["angle_mean_deg"])
    assert abs(d["pressure_envelope_mean"][0] - 1.2) < 1e-4
    assert d["pressure_envelope_std"][0] == 0.0
