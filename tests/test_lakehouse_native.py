"""End-to-end tests for the Parquet-native stage lakehouse + incremental builds."""
from __future__ import annotations

import json
import sqlite3
import zlib
from pathlib import Path

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")
pytest.importorskip("cv2")
import cv2
import numpy as np

from mogu.corpus.bridge import ingest_stage2_glyphs, master_key_for
from mogu.corpus.stage01 import run_stage01, summarize_stage01
from mogu.corpus.stage2 import run_stage2, summarize_stage2
from mogu.corpus.stage3 import run_stage3, summarize_stage3
from mogu.stats.category import build_category_skeleton
from mogu.stats.master_style import build_master_style_pack
from mogu.store import lakehouse as lh
from mogu.store.db import init_db
from mogu.store.migrate_stage_tables import migrate_stage_tables, verify_migration
from mogu.store.repository import Repository


def _draw_glyph(path: Path, w: int = 140, h: int = 140) -> None:
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    cv2.line(img, (24, 34), (116, 34), (20, 20, 20), 7)
    cv2.line(img, (70, 14), (70, 126), (20, 20, 20), 7)
    cv2.line(img, (70, 42), (24, 108), (20, 20, 20), 6)
    cv2.line(img, (70, 42), (116, 108), (20, 20, 20), 6)
    cv2.line(img, (34, 118), (106, 118), (20, 20, 20), 5)
    cv2.imwrite(str(path), img)


def _line_stroke(idx: int, x0: float, y0: float, x1: float, y1: float, cls: str = "heng") -> dict:
    body = [[round(x0 + (x1 - x0) * i / 9.0, 1), round(y0 + (y1 - y0) * i / 9.0, 1)] for i in range(1, 9)]
    return {
        "stroke_idx": idx, "stroke_class": cls,
        "entry_pt": [x0, y0], "body_samples": body, "turn_pts": [], "exit_pt": [x1, y1],
        "pressure_envelope": [1.0] * 12, "r_left_mean": 2.0, "r_right_mean": 2.0,
        "chord_angle_deg": 0.0, "arc_chord_ratio": 1.0,
    }


def _insert_source(conn: sqlite3.Connection, sid: str, dataset_id: str = "test/ds", script: str = "kai") -> None:
    conn.execute(
        """INSERT INTO corpus_sources(source_id, dataset_id, source_kind, calligrapher, dynasty, script,
           metadata_json, created_at) VALUES (?,?,?,?,?,?,?,?)""",
        (sid, dataset_id, "test", "测试书家", "唐", script, "{}", "2026-01-01T00:00:00+00:00"),
    )


def _insert_char(conn: sqlite3.Connection, rid: str, sid: str, ch: str, script: str | None = "kai",
                 dataset_id: str = "test/ds", calligrapher: str = "测试书家",
                 bbox: list[float] | None = None) -> None:
    conn.execute(
        """INSERT INTO corpus_characters(record_id, source_id, dataset_id, char, char_index, calligrapher,
           dynasty, script, bbox_norm_json, ground_truth_text, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (rid, sid, dataset_id, ch, 0, calligrapher, "唐", script,
         json.dumps(bbox) if bbox is not None else None, ch, "2026-01-01T00:00:00+00:00"),
    )


def _insert_image(conn: sqlite3.Connection, sid: str, dataset_id: str, rel: str, width: int = 140, height: int = 140) -> None:
    conn.execute(
        """INSERT INTO corpus_images(source_id, dataset_id, row_index, image_filename, local_relpath,
           image_width, image_height, file_bytes, sha256, status, fetched_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (sid, dataset_id, 0, Path(rel).name, rel, width, height, 1, "0" * 64, "ok", "2026-01-01T00:00:00+00:00"),
    )


def _insert_stage0(conn: sqlite3.Connection, rid: str, sid: str, ch: str, *, grade: str = "A",
                   production: int = 1, dataset_id: str = "test/ds") -> None:
    conn.execute(
        """INSERT INTO corpus_stage0(record_id, source_id, dataset_id, char, provenance_class, quality_grade,
           visual_gate_status, production_eligible, reference_only, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (rid, sid, dataset_id, ch, "authentic", grade, "PASS" if grade == "A" else "REVIEW",
         1 if production else 0, 0 if production else 1, "2026-01-01T00:00:00+00:00"),
    )


def _insert_stage1(conn: sqlite3.Connection, rid: str, sid: str, ch: str, script: str,
                   strokes: list[dict], calligrapher: str = "测试书家") -> None:
    structural = {
        "aspect_ratio": 1.0, "zhonggong_ratio": 0.42, "ids_operator": "single",
        "component_slots": [], "benchmark_stroke_count": 4, "stroke_count_delta": len(strokes) - 4,
    }
    style = {
        "kangjian_deg": -4.0, "thick_thin_ratio": 2.0, "ligature_rate": 0.2,
        "corner_pause_index": 1.0, "ink_density": 0.22, "wavy_strokes_count": 0,
        "wobble_rms_px": 2.0, "has_horizontal_stroke": True,
    }
    conn.execute(
        """INSERT INTO corpus_stage1(record_id, source_id, dataset_id, char, script, calligrapher, status,
           quality_grade, ink_bbox_json, stroke_count, structural_json, style_json, stroke_keypoints_z, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (rid, sid, "test/ds", ch, script, calligrapher, "ok", "A", "[100,100,900,900]", len(strokes),
         json.dumps(structural, ensure_ascii=False), json.dumps(style, ensure_ascii=False),
         zlib.compress(json.dumps(strokes, ensure_ascii=False).encode("utf-8"), 6),
         "2026-01-01T00:00:00+00:00"),
    )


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


def test_stage01_native_lake_run_resume_and_migration(tmp_path: Path):
    cache = tmp_path / "cache"
    (cache / "images" / "callitrain").mkdir(parents=True)
    _draw_glyph(cache / "images" / "callitrain" / "row_00000.jpg")
    db = tmp_path / "index.sqlite"
    conn = init_db(db)
    sid, ds = "callitrain:row:0", "gtang666/CalliTrain"
    _insert_source(conn, sid, dataset_id=ds)
    _insert_char(conn, "r0", sid, "米", dataset_id=ds, bbox=[0.1, 0.05, 0.9, 0.95])
    _insert_image(conn, sid, ds, "images/callitrain/row_00000.jpg")
    conn.commit()
    conn.close()

    summary = run_stage01(db, cache, mode="stage01", workers=1, progress=False, stage_store="parquet")
    assert summary["coverage"]["stage0_rows"] == 1
    assert summary["coverage"]["stage1_rows"] == 1
    lake = db.parent / "lake"
    assert lh.resolve_stage_lake_dir(db, None, stage_store="auto") == lake.resolve()
    assert lh.query_lake_one(db, lake, "SELECT COUNT(*) AS n FROM corpus_stage0")[0] == 1
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM corpus_stage0").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM corpus_stage1").fetchone()[0] == 0
    con.close()

    # Resume on native Parquet must skip already-present records.
    again = run_stage01(db, cache, mode="stage01", workers=1, skip_existing=True, progress=False, stage_store="auto")
    assert again["run"]["characters_processed"] == 0
    assert lh.query_lake_one(db, lake, "SELECT COUNT(*) AS n FROM corpus_stage1")[0] == 1

    # Migration is idempotent even when SQLite already has empty placeholder
    # tables and the native base was written by a stage run.
    rep = migrate_stage_tables(db, lake, drop_sqlite=True, vacuum=False, progress=False)
    assert rep["status"] == "migrated"
    assert all(v["ok"] for v in rep["verification"].values())
    ver = verify_migration(db, lake)
    assert ver["ok"] and ver["native_lake_valid"]
    assert lh.resolve_stage_lake_dir(db, None, stage_store="auto") == lake.resolve()
    # summaries work in native mode
    assert summarize_stage01(db, cache, stage_store="auto")["coverage"]["stage1_rows"] == 1
    # bootstrap a summary should work even for empty native tables
    assert lh.query_lake_one(db, lake, "SELECT COUNT(*) AS n FROM corpus_stage3")[0] == 0


def test_migrated_corpus_native_stage2_stage3_bridge_and_incremental_l1_l2(tmp_cfg, tmp_repo):
    db = tmp_cfg.paths.db_path
    rep = tmp_repo
    # Three eligible Stage 0/1 rows across two scripts (kai: 永/十, running: 明).
    _insert_source(rep.conn, "s_kai", script="kai")
    _insert_source(rep.conn, "s_run", script="running")
    _insert_char(rep.conn, "r1", "s_kai", "永", script="kai", calligrapher="书家甲")
    _insert_char(rep.conn, "r2", "s_kai", "十", script="kai", calligrapher="书家甲")
    _insert_char(rep.conn, "r3", "s_run", "明", script="running", calligrapher="书家乙")
    for rid, sid, ch in (("r1", "s_kai", "永"), ("r2", "s_kai", "十"), ("r3", "s_run", "明")):
        _insert_stage0(rep.conn, rid, sid, ch)
    _insert_stage1(rep.conn, "r1", "s_kai", "永", "kai", [
        _line_stroke(0, 200, 200, 800, 200, "heng"), _line_stroke(1, 500, 100, 500, 900, "shu"),
        _line_stroke(2, 500, 300, 250, 800, "pie"),
    ], calligrapher="书家甲")
    _insert_stage1(rep.conn, "r2", "s_kai", "十", "kai", [
        _line_stroke(0, 150, 400, 850, 370, "heng"), _line_stroke(1, 500, 150, 500, 850, "shu"),
    ], calligrapher="书家甲")
    _insert_stage1(rep.conn, "r3", "s_run", "明", "running", [
        _line_stroke(0, 200, 300, 450, 300, "heng"), _line_stroke(1, 650, 200, 650, 800, "shu"),
        _line_stroke(2, 250, 600, 700, 750, "na"),
    ], calligrapher="书家乙")
    rep.conn.commit()

    lake = db.parent / "lake"
    # Partial migration without --keep-sqlite is refused.
    with pytest.raises(ValueError):
        migrate_stage_tables(db, lake, tables=["corpus_stage0"], drop_sqlite=True, progress=False)
    report = migrate_stage_tables(db, lake, vacuum=False, progress=False)
    assert report["status"] == "migrated"
    assert lh.resolve_stage_lake_dir(db, None, stage_store="auto") == lake.resolve()
    from mogu.cli import main as cli_main
    assert cli_main(["corpus", "migrate-stage-tables", "--db", str(db), "--lake-dir", str(lake), "--verify-only"]) == 0

    # Stage 2 reads native Stage 1 and writes native Stage 2.
    s2 = run_stage2(db, workers=1, progress=False, stage_store="auto")
    assert s2["coverage"]["stage2_rows"] == 3
    assert s2["stage2"]["by_status"].get("ok") == 3
    assert lh.query_lake_one(db, lake, "SELECT COUNT(*) FROM corpus_stage2 WHERE status='ok'")[0] == 3
    s2_again = run_stage2(db, workers=1, progress=False, skip_existing=True, stage_store="auto")
    assert s2_again["run"]["characters_processed"] == 0

    # Stage 3 reads native Stage 2/0 and atomically replaces the three native banks.
    chassis = _chassis_file(tmp_cfg.paths.root)
    export = tmp_cfg.paths.root / "export_native"
    s3 = run_stage3(db, chassis_path=chassis, export_dir=export, progress=False, stage_store="auto")
    assert s3["coverage"]["stage3_bank_rows"] == 15
    assert s3["coverage"]["category_masters"] == 5
    assert s3["coverage"]["master_assets"] == 2
    assert lh.query_lake_one(db, lake, "SELECT COUNT(*) FROM corpus_stage3")[0] == 15
    con = sqlite3.connect(db)
    tbl = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='corpus_stage3'").fetchone()
    assert tbl is None
    con.close()
    assert summarize_stage3(db, stage_store="auto")["coverage"]["stage3_bank_rows"] == 15

    # Another Stage 3 pass replaces rather than duplicates rows.
    s3b = run_stage3(db, chassis_path=chassis, export_dir=export, progress=False, stage_store="auto")
    assert s3b["coverage"]["stage3_bank_rows"] == 15
    assert lh.query_lake_one(db, lake, "SELECT COUNT(*) FROM corpus_stage3")[0] == 15

    # Bridge consumes native Stage 2 + Stage 0 and writes GlyphIR rows incrementally.
    repo = Repository(db, tmp_cfg.paths.os_v2)
    try:
        res1 = ingest_stage2_glyphs(tmp_cfg, repo, scripts=["kai"], progress=False, workers=1, batch_size=2)
        assert res1["persisted"] == 2 and res1["failed"] == 0
        assert res1["glyphs_table_total"] == 2
        h1 = repo.conn.execute("SELECT source_sha256 FROM glyphs").fetchall()
        assert all(r[0] for r in h1)
        res2 = ingest_stage2_glyphs(tmp_cfg, repo, scripts=["kai"], progress=False)
        assert res2["persisted"] == 0 and res2["skipped_existing"] == 2

        # L1 + L2 input fingerprints skip a no-op rebuild and rebuild on real changes.
        meta1 = build_category_skeleton(tmp_cfg, repo, script="kai", full_charset=False, skip_fresh=True)
        assert meta1["counts"]["mixed"] + meta1["counts"]["observed"] == 2
        meta2 = build_category_skeleton(tmp_cfg, repo, script="kai", full_charset=False, skip_fresh=True)
        assert meta2.get("skipped_fresh") is True
        assert meta2["input_fingerprint"] == meta1["input_fingerprint"]
        # Changing an IR hash invalidates the L1 fingerprint and forces a rebuild.
        repo.conn.execute("UPDATE glyphs SET ir_sha256 = 'changed-hash' WHERE rowid = (SELECT MIN(rowid) FROM glyphs)")
        repo.conn.commit()
        meta3 = build_category_skeleton(tmp_cfg, repo, script="kai", full_charset=False, skip_fresh=True)
        assert not meta3.get("skipped_fresh")
        assert meta3["input_fingerprint"] != meta1["input_fingerprint"]

        mid = master_key_for("书家甲", "kai")
        pack1 = build_master_style_pack(tmp_cfg, repo, mid, display_name="书家甲", skip_fresh=True)
        pack2 = build_master_style_pack(tmp_cfg, repo, mid, display_name="书家甲", skip_fresh=True)
        assert pack2.get("skipped_fresh") is True
        assert pack2["input_fingerprint"] == pack1["input_fingerprint"]
    finally:
        repo.close()


def test_native_stage01_stage2_morphology_pipeline(tmp_path: Path):
    from mogu.corpus.morphology import run_morphology, summarize_morphology

    cache = tmp_path / "cache"
    (cache / "images" / "callitrain").mkdir(parents=True)
    _draw_glyph(cache / "images" / "callitrain" / "row_00000.jpg")
    db = tmp_path / "index.sqlite"
    conn = init_db(db)
    sid, ds = "callitrain:row:0", "gtang666/CalliTrain"
    _insert_source(conn, sid, dataset_id=ds)
    _insert_char(conn, "r0", sid, "米", dataset_id=ds, bbox=[0.1, 0.05, 0.9, 0.95])
    _insert_image(conn, sid, ds, "images/callitrain/row_00000.jpg")
    conn.commit()
    conn.close()
    lake = db.parent / "lake"

    run_stage01(db, cache, mode="stage01", workers=1, progress=False, stage_store="parquet")
    s2 = run_stage2(db, workers=1, progress=False, stage_store="auto")
    assert s2["coverage"]["stage2_rows"] == 1
    assert s2["stage2"]["by_status"].get("ok") == 1
    assert lh.query_lake_one(db, lake, "SELECT COUNT(*) FROM corpus_stage2 WHERE status='ok'")[0] == 1

    mo = run_morphology(db, cache, workers=1, progress=False, stage_store="auto")
    assert mo["storage"] == "parquet-native"
    assert mo["coverage"]["morphology_rows_total"] == 1
    assert lh.query_lake_one(db, lake, "SELECT COUNT(*) FROM corpus_morphology")[0] == 1
    assert lh.query_lake_one(db, lake, "SELECT COUNT(*) FROM corpus_morphology_metrics")[0] == 1
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM corpus_morphology").fetchone()[0] == 0
    con.close()
    summary = summarize_morphology(db, stage_store="auto")
    assert summary["coverage"]["morphology_rows_total"] == 1


def test_native_yanshi_refine_reads_and_upserts_parquet_stage1(tmp_path: Path, tmp_cfg, monkeypatch):
    from mogu.corpus import yanshi_refine

    cache = tmp_path / "cache"
    (cache / "images" / "test" / "ds").mkdir(parents=True)
    _draw_glyph(cache / "images" / "test" / "ds" / "row_00000.jpg")
    db = tmp_path / "index.sqlite"
    conn = init_db(db)
    sid, ds = "refine-s", "test/ds"
    _insert_source(conn, sid, dataset_id=ds)
    _insert_char(conn, "r1", sid, "十", dataset_id=ds, calligrapher="测试书家", bbox=[0.1, 0.05, 0.9, 0.95])
    _insert_image(conn, sid, ds, "images/test/ds/row_00000.jpg")
    _insert_stage0(conn, "r1", sid, "十", dataset_id=ds)
    old_strokes = [{"stroke_class": "dian", "centerline_simplified": [[0, 0], [1, 0]]} for _ in range(8)]
    _insert_stage1(conn, "r1", sid, "十", "kai", old_strokes)
    conn.commit()
    conn.close()

    lake = db.parent / "lake"
    migrate_stage_tables(db, lake, vacuum=False, progress=False)
    assert lh.table_exists_native(lake, "corpus_stage1")

    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    cands = yanshi_refine.select_low_confidence_rows(
        conn, threshold=0.6, limit=5, scan_limit=100, lake_dir=lake, db_path=db,
    )
    conn.close()
    assert [c["record_id"] for c in cands] == ["r1"]
    assert cands[0]["_stage1_row"]["source_id"] == sid
    assert cands[0]["_stage1_row"]["calligrapher"] == "测试书家"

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
        tmp_cfg, db_path=db, cache_dir=cache, threshold=0.6, limit=2, write=True,
        run_dir=tmp_path / "refine", progress=False, lake_dir=lake,
    )
    assert summary["refined"] == 1 and summary["errors"] == 0
    assert summary["stage1_storage"] == "parquet-native"
    assert summary["written_rows"] == 1

    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='corpus_stage1'").fetchone()[0] == 0
    conn.close()
    row = lh.query_lake_one(
        db, lake,
        "SELECT stroke_count, stroke_keypoints_z, structural_json, calligrapher, quality_grade, ink_bbox_json "
        "FROM corpus_stage1 WHERE record_id='r1'",
    )
    assert row is not None
    assert row["stroke_count"] == 4
    raw = row["stroke_keypoints_z"]
    raw = raw.tobytes() if isinstance(raw, memoryview) else raw
    strokes = json.loads(zlib.decompress(raw).decode("utf-8"))
    assert len(strokes) == 4 and strokes[0]["yanshi_refined"] is True
    structural = json.loads(row["structural_json"])
    assert structural["yanshi_refine"]["source"] == "yanshi-fit fit-single"
    assert structural["geometry_confidence"]["score"] > 0.6
    # Full-row upsert preserved untouched Stage 1 fields.
    assert row["calligrapher"] == "测试书家" and row["quality_grade"] == "A" and row["ink_bbox_json"] == "[100,100,900,900]"
    feat = lh.query_lake_one(db, lake, "SELECT COUNT(*) AS n FROM corpus_stage1_features WHERE record_id='r1'")
    assert feat is not None and feat["n"] == 1


def test_native_page_enrichment_reads_and_backfills_parquet_stage2(tmp_path: Path):
    from mogu.corpus import page_enrichment

    db = tmp_path / "index.sqlite"
    conn = init_db(db)
    ds = "gtang666/CalliTrain"
    # Known author page: provides the author/dynasty prior lexicon.
    conn.execute(
        """INSERT INTO corpus_sources(source_id, dataset_id, source_kind, calligrapher, dynasty, script,
           script_label, image_filename, image_width, image_height, char_count_actual, metadata_json, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("s-known", ds, "test", "于右任", "民国", "running", "行书", "known.jpg", 100, 100, 1, "{}", "2026-01-01T00:00:00+00:00"),
    )
    _insert_char(conn, "r-known", "s-known", "右", script="running", dataset_id=ds, calligrapher="于右任")
    conn.execute("UPDATE corpus_characters SET dynasty='民国' WHERE record_id='r-known'")
    # Unknown-script page to enrich (author missing, s2 effective_script unknown).
    conn.execute(
        """INSERT INTO corpus_sources(source_id, dataset_id, source_kind, calligrapher, dynasty, script,
           script_label, image_filename, image_width, image_height, char_count_actual, metadata_json, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("s-unk", ds, "test", None, None, None, None, "unk.jpg", 100, 100, 1, "{}", "2026-01-01T00:00:00+00:00"),
    )
    _insert_char(conn, "r-unk", "s-unk", "不", script="unknown", dataset_id=ds, calligrapher=None)
    conn.execute(
        "UPDATE corpus_characters SET dynasty=NULL, line_text='不', ground_truth_text='右任' WHERE record_id='r-unk'"
    )
    strokes_blob = zlib.compress(json.dumps([{"stroke_class": "heng"}], ensure_ascii=False).encode("utf-8"), 6)
    conn.execute(
        """INSERT INTO corpus_stage2(record_id, source_id, dataset_id, char, script, effective_script,
           calligrapher, status, quality_grade, rule_mode, stroke_count, structural_json, style_json,
           strokes_z, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("r-known", "s-known", ds, "右", "running", "running", "于右任", "ok", "A", "strict", 1, "{}", "{}",
         strokes_blob, "2026-01-01T00:00:00+00:00"),
    )
    conn.execute(
        """INSERT INTO corpus_stage2(record_id, source_id, dataset_id, char, script, effective_script,
           calligrapher, status, quality_grade, rule_mode, stroke_count, structural_json, style_json,
           strokes_z, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("r-unk", "s-unk", ds, "不", None, "unknown", None, "ok", "B", "fallback", 1, "{}", "{}",
         strokes_blob, "2026-01-01T00:00:00+00:00"),
    )
    conn.commit()
    conn.close()

    lake = db.parent / "lake"
    migrate_stage_tables(db, lake, vacuum=False, progress=False)
    assert lh.table_exists_native(lake, "corpus_stage2")

    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    lexicon = page_enrichment.build_lexicon(conn, lake_dir=lake)
    assert lexicon["authors"]["于右任"] >= 1
    raw_rows = page_enrichment.collect_page_rows(conn, [ds], lake_dir=lake)
    assert [r["source_id"] for r in raw_rows] == ["s-unk"]
    rows = [page_enrichment.enrich_row(r, lexicon) for r in raw_rows]
    assert rows[0]["author"] == "于右任"
    assert rows[0]["author_source"] == "text_tail_alias"
    assert rows[0]["author_confidence"] >= 0.75

    summary = page_enrichment.write_enrichment(conn, rows, apply=True, lake_dir=lake)
    conn.commit()
    assert summary["stage2_storage"] == "parquet-native"
    assert summary["updated_stage2"] == 1
    assert summary["updated_sources"] == 1
    assert conn.execute("SELECT calligrapher FROM corpus_sources WHERE source_id='s-unk'").fetchone()[0] == "于右任"
    assert conn.execute("SELECT calligrapher FROM corpus_characters WHERE record_id='r-unk'").fetchone()[0] == "于右任"
    assert conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='corpus_stage2'").fetchone()[0] == 0
    conn.close()

    row = lh.query_lake_one(
        db, lake,
        "SELECT calligrapher, status, quality_grade, stroke_count, strokes_z FROM corpus_stage2 WHERE record_id='r-unk'",
    )
    assert row is not None
    assert row["calligrapher"] == "于右任"
    assert row["status"] == "ok" and row["quality_grade"] == "B" and row["stroke_count"] == 1
    raw = row["strokes_z"]
    raw = raw.tobytes() if isinstance(raw, memoryview) else raw
    assert json.loads(zlib.decompress(raw).decode("utf-8")) == [{"stroke_class": "heng"}]
    # Known row untouched; only the backfilled row got a new part.
    known = lh.query_lake_one(db, lake, "SELECT calligrapher FROM corpus_stage2 WHERE record_id='r-known'")
    assert known is not None and known["calligrapher"] == "于右任"
