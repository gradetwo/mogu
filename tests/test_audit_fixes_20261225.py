"""Regression tests for the 2026-12-25 audit fixes."""

from __future__ import annotations

import json
import sqlite3
import zlib
from pathlib import Path

import pytest

from mogu.config import load_config
from mogu.font.builder import build_ttf_font
from mogu.font.render import verify_ttf_raster_ink
from mogu.store import lakehouse as lh
from mogu.store.analytics import export_sqlite_to_parquet
from mogu.store.db import init_db
from mogu.store.migrate_stage_tables import migrate_stage_tables
from mogu.vision.queue import HumanReviewQueue

from .conftest import make_sample_ir


def _cfg(tmp_path: Path):
    root = tmp_path / "os_v2"
    cfg_path = tmp_path / "mogu.toml"
    cfg_path.write_text(f'[paths]\nroot = "{root.as_posix()}"\n', encoding="utf-8")
    cfg = load_config(cfg_path)
    cfg.ensure_dirs()
    return cfg


def test_migration_manifest_paths_and_legacy_cleanup(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    db = tmp_path / "index.sqlite"
    conn = init_db(db)
    conn.execute(
        """INSERT INTO corpus_sources(source_id, dataset_id, source_kind, calligrapher, dynasty, script,
           metadata_json, created_at) VALUES (?,?,?,?,?,?,?,?)""",
        ("s1", "ds", "test", "测试", "唐", "kai", "{}", "2026-01-01T00:00:00+00:00"),
    )
    conn.execute(
        """INSERT INTO corpus_characters(record_id, source_id, dataset_id, char, char_index, calligrapher,
           dynasty, script, ground_truth_text, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)""",
        ("r1", "s1", "ds", "永", 0, "测试", "唐", "kai", "永", "2026-01-01T00:00:00+00:00"),
    )
    conn.execute(
        """INSERT INTO corpus_stage1(record_id, source_id, dataset_id, char, script, calligrapher,
           status, quality_grade, ink_bbox_json, stroke_count, structural_json, style_json,
           stroke_keypoints_z, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("r1", "s1", "ds", "永", "kai", "测试", "ok", "A", "{}", 1, "{}", "{}",
         zlib.compress(b"[]"), "2026-01-01T00:00:00+00:00"),
    )
    conn.commit()
    conn.close()
    lake = tmp_path / "lake"
    export_sqlite_to_parquet(db, lake, quiet=True)
    legacy = lake / "tables" / "corpus_stage1.parquet"
    assert legacy.exists()
    old_manifest = json.loads((lake / "manifest.json").read_text(encoding="utf-8"))
    assert old_manifest["tables"]["corpus_stage1"]["parquet"] == str(legacy)

    migrate_stage_tables(db, lake, vacuum=False, progress=False)
    manifest = json.loads((lake / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["tables"]["corpus_stage1"]
    assert not legacy.exists()
    assert Path(entry["parquet"]).exists()
    assert Path(entry["parquet"]).name == "base.parquet"
    assert entry.get("native") is True
    assert entry.get("storage") == "parquet-native"
    assert entry["rows"] == 1
    assert manifest["total_rows"] >= 1
    assert manifest["generated_utc"] != old_manifest["generated_utc"]

    # Threshold compaction helper folds append-only parts into base and keeps rows.
    writer = lh.ParquetStageWriter(lake, db, "corpus_stage1", mode="upsert", primary_key=("record_id",))
    row = {
        "record_id": "r2", "source_id": "s1", "dataset_id": "ds", "char": "水", "script": "kai",
        "calligrapher": "测试", "status": "ok", "quality_grade": "A", "ink_bbox_json": "{}",
        "stroke_count": 1, "structural_json": "{}", "style_json": "{}",
        "stroke_keypoints_z": zlib.compress(b"[]"), "script_source": None,
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    writer.append([row])
    writer.append([{**row, "record_id": "r3"}])
    out = lh.maybe_compact_table(lake, "corpus_stage1", min_parts=2)
    assert out.get("compacted") is True
    meta = lh.read_table_meta(lake, "corpus_stage1")
    assert not meta.get("parts")
    assert lh.query_lake_one(db, lake, "SELECT COUNT(*) FROM corpus_stage1")[0] == 3


def test_font_fallback_recovers_invalid_primary_ir(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    bad = make_sample_ir(char="坏", glyph_id="m/w/坏/0")
    bad["strokes"][0]["centerline_em"] = [[5000.0, 5000.0], [5200.0, 5200.0]]
    good = make_sample_ir(char="坏", glyph_id="m/w/坏/fallback")
    res = build_ttf_font(
        cfg,
        master_id="m",
        glyph_irs=[bad],
        fallback_glyph_irs={"坏": good},
        charset="坏",
        script="kai",
        build_id="b_fallback",
    )
    assert res.compiled_count == 1
    assert res.failed_glyphs == []
    assert len(res.fallback_glyphs) == 1
    assert res.fallback_glyphs[0]["fallback_source"] == "l1_skeleton"
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["fallback_glyphs"][0]["char"] == "坏"
    assert manifest["failed_glyphs"] == []


def test_rasters_counter_collapse_is_script_aware(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    ir = make_sample_ir(char="口", glyph_id="v/w/口/0", master="v")
    ir["strokes"] = [
        {
            "stroke_id": idx + 1,
            "kind": "heng",
            "component_slot": 0,
            "centerline_em": [[280.0, y], [500.0, y], [720.0, y]],
            "width_profile": {
                "samples_s": [0.0, 0.5, 1.0],
                "width_left_em": [35.0, 35.0, 35.0],
                "width_right_em": [35.0, 35.0, 35.0],
                "mean_width_em": 70.0,
                "thick_thin_ratio": 1.0,
            },
        }
        for idx, y in enumerate([220.0, 280.0, 340.0, 400.0, 460.0, 520.0, 580.0, 640.0])
    ]
    res = build_ttf_font(cfg, master_id="v", glyph_irs=[ir], charset="口", build_id="b_dense", script="seal")
    kai_check = verify_ttf_raster_ink(res.ttf_path, chars=["口"], glyph_irs=None, script="kai")
    seal_check = verify_ttf_raster_ink(res.ttf_path, chars=["口"], glyph_irs=None, script="seal")
    assert seal_check["script"] == "seal"
    assert "counter_collapse_suspected" in kai_check["structural_issues"].get("口", [])
    # Dense seal/clerical baselines require high em-square ink, not bbox density alone.
    assert "counter_collapse_suspected" not in seal_check["structural_issues"].get("口", [])


def test_review_queue_triages_stale_builds_and_batches_font_items(tmp_cfg, tmp_repo) -> None:
    fonts = tmp_cfg.paths.fonts_dir
    for bid, ts, mid in [("b_old", "2026-12-22T00:00:00+00:00", "m1"), ("b_new", "2026-12-24T00:00:00+00:00", "m1")]:
        d = fonts / bid
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.json").write_text(json.dumps({"build_id": bid, "master_id": mid, "built_at": ts}), encoding="utf-8")
    q = HumanReviewQueue(tmp_cfg.paths.review_queue_path)
    q.enqueue(
        glyph_id="font_struct:m1:口", reason="font_raster_structural_issue:counter_collapse_suspected",
        evidence_paths=[str(fonts / "b_old")], metadata={"item_type": "font_raster_structural", "build_id": "b_old"},
    )
    q.enqueue(
        glyph_id="font_struct:m1:日", reason="font_raster_structural_issue:counter_collapse_suspected",
        evidence_paths=[str(fonts / "b_new")], metadata={"item_type": "font_raster_structural", "build_id": "b_new"},
    )
    tri = q.triage_stale_builds(fonts)
    assert tri["superseded"] == 1
    stats = q.stats()
    assert stats["by_status"].get("superseded") == 1
    assert stats["by_status"].get("pending") == 1
    res = q.apply_batch(
        verdict="pass", note="checked in batch", reason_contains="counter_collapse_suspected",
        repo=tmp_repo, dry_run=False,
    )
    assert res["resolved"] == 1
    stats2 = q.stats()
    assert stats2["by_status"].get("resolved") == 1
    assert stats2["by_status"].get("pending", 0) == 0


def test_infer_scripts_backfills_native_stage1_without_rerun(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    db = tmp_path / "index.sqlite"
    conn = init_db(db)
    conn.execute(
        """INSERT INTO corpus_sources(source_id, dataset_id, source_kind, calligrapher, dynasty, script,
           metadata_json, created_at) VALUES (?,?,?,?,?,?,?,?)""",
        ("s", "ds", "test", "甲", "唐", "running", "{}", "2026-01-01T00:00:00+00:00"),
    )
    conn.executemany(
        "INSERT INTO corpus_characters(record_id, source_id, dataset_id, char, char_index, calligrapher, script, script_source, created_at) "
        "VALUES (?,?,?,?,?,?,?,?,?)",
        [
            ("1", "s", "ds", "永", 0, "甲", "running", "dataset", "2026-01-01"),
            ("2", "s", "ds", "水", 0, "甲", "running", "dataset", "2026-01-01"),
            ("3", "s", "ds", "火", 0, "甲", "running", "dataset", "2026-01-01"),
            ("4", "s", "ds", "木", 0, "甲", None, None, "2026-01-01"),
            ("5", "s", "ds", "金", 0, "甲", None, None, "2026-01-01"),
        ],
    )
    for rid, ch in [("4", "木"), ("5", "金")]:
        conn.execute(
            """INSERT INTO corpus_stage1(record_id, source_id, dataset_id, char, script, calligrapher,
               status, quality_grade, ink_bbox_json, stroke_count, structural_json, style_json,
               stroke_keypoints_z, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (rid, "s", "ds", ch, None, "甲", "ok", "A", "{}", 1,
             json.dumps({"geometry_confidence": {"score": 0.9}, "marker": "keep"}),
             json.dumps({"ink_density": 0.2}), zlib.compress(b"[]"), "2026-01-01"),
        )
    conn.commit()
    lake = tmp_path / "lake"
    migrate_stage_tables(db, lake, vacuum=False, progress=False)
    conn.row_factory = sqlite3.Row
    from mogu.corpus.script_infer import infer_and_apply_scripts
    res = infer_and_apply_scripts(conn, min_support=3, purity=0.8, write=True, lake_dir=lake)
    assert res["stage1_rows_backfilled"] == 2
    assert res["stage1_rerun_required"] is False
    rows = lh.query_lake_rows(db, lake, "SELECT record_id, script, structural_json FROM corpus_stage1 ORDER BY record_id")
    assert [r[1] for r in rows] == ["running", "running"]
    assert '"marker": "keep"' in rows[0][2] or '"marker":"keep"' in rows[0][2]
    assert conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='corpus_stage1'").fetchone()[0] == 0
    conn.close()


def test_physics_prior_adaptive_limit_and_exemplar_cache(tmp_path: Path, monkeypatch) -> None:
    from mogu.stats import physics_style

    cfg = _cfg(tmp_path)
    mdir = cfg.paths.layer2_dir / "m_large"
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "style_pack.json").write_text(json.dumps({
        "master_id": "m_large",
        "sample_size_tier": "large",
        "scripts": ["kai"],
    }), encoding="utf-8")
    (mdir / "exemplars.jsonl").write_text(
        "\n".join(json.dumps({"record_id": f"r{i}", "char": "永"}) for i in range(1, 11)) + "\n",
        encoding="utf-8",
    )
    cache_dir = tmp_path / "imgcache"
    cache_dir.mkdir()
    for i in range(1, 11):
        (cache_dir / f"r{i}.jpg").write_bytes(b"fake")

    def fake_records(db_path, ids):
        return [
            {"record_id": rid, "char": "永", "script": "kai", "calligrapher": "甲",
             "bbox_norm_json": "[0,0,1,1]", "dataset_id": "ds", "local_relpath": f"{rid}.jpg"}
            for rid in ids
        ]

    calls = {"fit": 0}

    def fake_fit(*args, **kwargs):
        calls["fit"] += 1
        return {"fake": True}

    monkeypatch.setattr(physics_style, "_exemplar_records", fake_records)
    monkeypatch.setattr(physics_style, "load_gray_image", lambda p: __import__("numpy").zeros((8, 8), dtype="uint8"))
    monkeypatch.setattr(physics_style, "crop_with_bbox", lambda gray, bbox: (gray, None, {}))
    monkeypatch.setattr(physics_style, "run_fit_plate", fake_fit)
    monkeypatch.setattr(physics_style, "extract_physics_observation", lambda ir, char, record_id: {
        "record_id": record_id, "char": char, "stroke_count": 2, "material": {}, "quality": {},
    })
    monkeypatch.setattr(physics_style, "aggregate_physics_observations", lambda obs, master_id, script: {
        "schema_version": "physics-prior/1.0", "master_id": master_id, "script": script,
        "sources": {"sample_count": len(obs)}, "material_hints": {}, "material": {}, "kinematics": {},
        "styles": {}, "quality": {},
    })
    res1 = physics_style.build_physics_prior_for_style_pack(
        cfg, master_id="m_large", db_path=tmp_path / "x.sqlite", cache_dir=cache_dir,
        limit=12, write_style_pack=False, fit_bin="yanshi-fit", skip_fresh=False,
    )
    assert res1["effective_limit"] == 12
    assert res1["sample_count"] == 10
    assert res1["cache_hits"] == 0
    assert calls["fit"] == 10
    res2 = physics_style.build_physics_prior_for_style_pack(
        cfg, master_id="m_large", db_path=tmp_path / "x.sqlite", cache_dir=cache_dir,
        limit=12, write_style_pack=False, fit_bin="yanshi-fit", skip_fresh=False,
    )
    assert res2["sample_count"] == 10
    assert res2["cache_hits"] == 10
    assert calls["fit"] == 10


def test_font_all_masters_parser_and_lake_compact_parser() -> None:
    from mogu.cli import build_parser

    parser = build_parser()
    a = parser.parse_args(["pipeline", "font", "--all-masters", "--master-limit", "3"])
    assert a.all_masters is True and a.master is None and a.master_limit == 3
    b = parser.parse_args(["corpus", "lake-compact", "--tables", "corpus_stage1"])
    assert b.corpus_cmd == "lake-compact" and b.tables == "corpus_stage1"
    c = parser.parse_args(["review", "apply-batch", "--verdict", "pass", "--reason-code", "font_raster_structural_issue"])
    assert c.review_cmd == "apply-batch" and c.verdict == "pass"
