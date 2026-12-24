"""Tests for the SQLite -> Parquet + DuckDB analytics lake and follow-up fixes."""

from __future__ import annotations

import json
import sqlite3
import zlib
from pathlib import Path

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")

from mogu.cli import main
from mogu.corpus.active_select import select_golden_exemplars
from mogu.corpus.stage3 import (
    _build_input_weights_lake,
    _count_unlabeled_skipped_lake,
    _select_stage3_rows_lake,
)
from mogu.font.yanshi_qa import _evaluate_quality
from mogu.store.analytics import (
    export_sqlite_to_parquet,
    lake_is_fresh,
    lake_stats,
    query_lake,
    sqlite_fingerprint,
)
from mogu.store.db import init_db


def _seed_minimal_corpus(db: Path) -> None:
    conn = init_db(db)
    conn.execute(
        """INSERT INTO corpus_sources(source_id, dataset_id, source_kind, calligrapher, dynasty, script,
           metadata_json, created_at) VALUES (?,?,?,?,?,?,?,?)""",
        ("s_kai", "test/ds", "test", "书家甲", "唐", "kai", "{}", "2026-01-01T00:00:00+00:00"),
    )
    conn.execute(
        """INSERT INTO corpus_sources(source_id, dataset_id, source_kind, calligrapher, dynasty, script,
           metadata_json, created_at) VALUES (?,?,?,?,?,?,?,?)""",
        ("s_run", "test/ds", "test", "书家乙", "唐", "running", "{}", "2026-01-01T00:00:00+00:00"),
    )
    for rid, sid, ch, script, callig, grade, prod in (
        ("r1", "s_kai", "永", "kai", "书家甲", "A", 1),
        ("r2", "s_kai", "十", "kai", "书家甲", "A", 1),
        ("r3", "s_run", "明", "running", "书家乙", "A", 1),
        ("r4", "s_kai", "永", None, "书家丙", "A", 1),
    ):
        conn.execute(
            """INSERT INTO corpus_characters(record_id, source_id, dataset_id, char, char_index, calligrapher,
               dynasty, script, bbox_norm_json, ground_truth_text, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (rid, sid, "test/ds", ch, 0, callig, "唐", script, None, ch, "2026-01-01T00:00:00+00:00"),
        )
        conn.execute(
            """INSERT INTO corpus_stage0(record_id, source_id, dataset_id, char, provenance_class, quality_grade,
               visual_gate_status, production_eligible, reference_only, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (rid, sid, "test/ds", ch, "authentic", grade, "PASS", prod, 0, "2026-01-01T00:00:00+00:00"),
        )
        strokes = [{"stroke_class": "heng", "entry_pt": [100, 300], "exit_pt": [900, 300]}]
        structural = {
            "aspect_ratio": 1.0, "zhonggong_ratio": 0.42, "ids_operator": "single",
            "component_slots": [], "benchmark_stroke_count": 1, "stroke_count_delta": 0,
        }
        style = {
            "kangjian_deg": -3.0, "thick_thin_ratio": 2.0, "ligature_rate": 0.2,
            "corner_pause_index": 1.0, "ink_density": 0.22, "wavy_strokes_count": 0,
            "wobble_rms_px": 2.0, "has_horizontal_stroke": True,
        }
        conn.execute(
            """INSERT INTO corpus_stage2(record_id, source_id, dataset_id, char, script, effective_script,
               calligrapher, status, quality_grade, rule_mode, stroke_count, structural_json, style_json,
               strokes_z, prior_log_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                rid, sid, "test/ds", ch, script, script, callig, "ok", grade, "orthodox_hv_prior", 1,
                json.dumps(structural, ensure_ascii=False), json.dumps(style, ensure_ascii=False),
                zlib.compress(json.dumps(strokes, ensure_ascii=False).encode("utf-8"), 6),
                "{}", "2026-01-01T00:00:00+00:00",
            ),
        )
        conn.execute(
            """INSERT INTO corpus_morphology(record_id, source_id, dataset_id, char, effective_script,
               status, ink_status, morphology_json, created_at) VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                rid, sid, "test/ds", ch, script, "ok", "ok",
                json.dumps({"metrics": {"ink_tone_mean": 0.42, "zhonggong_ratio": 0.43}}, ensure_ascii=False),
                "2026-01-01T00:00:00+00:00",
            ),
        )
    conn.commit()
    conn.close()


def test_parquet_duckdb_lake_export_views_stats_and_freshness(tmp_path: Path) -> None:
    db = tmp_path / "index.sqlite"
    lake = tmp_path / "lake"
    _seed_minimal_corpus(db)

    summary = export_sqlite_to_parquet(db, lake, quiet=True)
    assert summary["table_count"] >= 4
    assert summary["engine"] in (
        "duckdb:sqlite_scan", "sqlite3:pyarrow", "mixed:duckdb_sqlite_scan+sqlite3_pyarrow",
    )
    assert summary["engines"]
    assert summary["total_rows"] >= 8
    assert Path(summary["duckdb_path"]).exists()
    assert (lake / "tables" / "corpus_stage2.parquet").exists()
    for meta in summary["tables"].values():
        assert Path(meta["parquet"]).exists() and meta["rows"] >= 0
    assert summary["tables"]["corpus_stage2"]["rows"] == 4
    assert summary["tables"]["corpus_stage0"]["rows"] == 4

    assert lake_is_fresh(lake, db) is True
    stats = lake_stats(lake, db)
    assert stats["fresh"] is True
    assert stats["table_count"] >= 4
    assert stats["total_rows"] == summary["total_rows"]
    assert "corpus_stage2_ok" in stats["duckdb_views"]

    res = query_lake(lake, "SELECT COALESCE(script,'unknown') AS script, COUNT(*) AS n FROM corpus_stage2_ok GROUP BY 1 ORDER BY script")
    assert res["columns"] == ["script", "n"]
    assert dict((row[0], row[1]) for row in res["rows"]) == {"kai": 2, "running": 1, "unknown": 1}

    # Stage 3 helper queries read the same data from Parquet/DuckDB.
    rows = _select_stage3_rows_lake(lake)
    assert {r["record_id"] for r in rows} == {"r1", "r2", "r3"}
    assert all(isinstance(r["morphology_metrics_json"], str) and r["morphology_metrics_json"] for r in rows)
    weights = _build_input_weights_lake(lake)
    assert weights["s_kai"] == pytest.approx(0.5)
    assert weights["s_run"] == pytest.approx(1.0)
    assert _count_unlabeled_skipped_lake(lake) == 1

    # Mutating SQLite makes the lake stale until re-exported.
    conn = sqlite3.connect(db)
    conn.execute("UPDATE corpus_stage2 SET calligrapher='书家甲改' WHERE record_id='r1'")
    conn.commit()
    conn.close()
    assert lake_is_fresh(lake, db) is False

    # Offline PyArrow fallback produces an equivalent lake.
    lake_pa = tmp_path / "lake_pa"
    summary_pa = export_sqlite_to_parquet(db, lake_pa, engine="pyarrow", quiet=True)
    assert summary_pa["engine"] == "sqlite3:pyarrow"
    assert summary_pa["tables"]["corpus_stage2"]["engine"] == "sqlite3:pyarrow"
    assert summary_pa["tables"]["corpus_stage2"]["rows"] == 4
    assert Path(summary_pa["duckdb_path"]).exists()
    pa_res = query_lake(lake_pa, "SELECT COUNT(*) AS n FROM corpus_stage2")
    assert pa_res["rows"][0][0] == 4


def test_lake_cli_roundtrip(tmp_path: Path, capsys) -> None:
    db = tmp_path / "index.sqlite"
    lake = tmp_path / "lake"
    _seed_minimal_corpus(db)
    assert main(["corpus", "lake-export", "--db", str(db), "--lake-dir", str(lake), "--quiet"]) == 0
    capsys.readouterr()
    assert main(["corpus", "lake-stats", "--db", str(db), "--lake-dir", str(lake), "--check-fresh"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["fresh"] is True
    assert main([
        "corpus", "lake-query", "--db", str(db), "--lake-dir", str(lake),
        "--sql", "SELECT COUNT(*) AS n FROM corpus_stage0_eligible",
    ]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["rows"][0][0] == 4


def test_exemplar_selector_reads_stroke_order_priors_roles() -> None:
    chassis = [
        {
            "char": "⺀", "structure_op": "single",
            "components": [{"slot": "single", "radical": "⺀"}],
            "stroke_count": 2,
            "stroke_order_priors": ["shu", "heng"],
            "stroke_roles": ["frame", "primary"],
        },
        {
            "char": "明", "structure_op": "⿰",
            "components": [{"slot": "left", "radical": "日"}, {"slot": "right", "radical": "月"}],
            "stroke_count": 8,
            "stroke_order_priors": ["shu", "zhe", "heng"],
            "stroke_roles": ["frame", "frame", "primary"],
        },
    ]
    sel = select_golden_exemplars(chassis, k=2)
    cov = sel["coverage"]
    assert cov["stroke_roles_covered"] >= 3
    assert cov["stroke_roles_total"] >= 3
    assert "stroke_roles_total" in cov and "radicals_total" in cov


def test_yanshi_qa_relaxes_only_running_cursive_count_prior(tmp_path: Path) -> None:
    quality = {
        "confidence": 0.9,
        "metrics": {
            "total_loss": 0.22,
            "soft_iou": 0.84,
            "width_rel_err": 0.2,
            "expected_strokes": 1,
            "actual_strokes": 6,
            "topology_ok": False,
            "topology_count_ok": False,
        },
    }
    kwargs = dict(max_loss=0.38, min_iou=0.78, min_confidence=0.62, max_width_err=0.45)
    cursive = _evaluate_quality(quality, script="cursive", **kwargs)
    assert cursive["flagged"] is False
    assert cursive["metrics"]["count_prior_relaxed"] is True
    assert cursive["metrics"]["raw_topology_count_ok"] is False
    assert any(f.startswith("script_count_prior_relaxed") for f in cursive["advisory_flags"])

    kai = _evaluate_quality(quality, script="kai", **kwargs)
    assert kai["flagged"] is True
    assert "topology_count_mismatch" in kai["flags"]

    # Weak visual fit must NOT be relaxed even for cursive.
    bad = {
        "confidence": 0.9,
        "metrics": {**quality["metrics"], "soft_iou": 0.55, "total_loss": 0.7},
    }
    cursive_bad = _evaluate_quality(bad, script="cursive", **kwargs)
    assert cursive_bad["flagged"] is True
    assert cursive_bad["metrics"]["count_prior_relaxed"] is False

def _font_pipeline_glyph_ir(master_id: str) -> dict:
    return {
        "schema_version": "callig-ir/2.0",
        "glyph_id": f"{master_id}/w1/永/0",
        "char": "永",
        "script": "kai",
        "provenance": {
            "master_id": master_id, "work_id": "w1", "calligrapher": "书家甲",
            "provenance_grade": "authentic",
        },
        "quality": {"confidence": 0.92, "accepted": True, "metrics": {"soft_iou": 0.9}},
        "strokes": [
            {
                "index": 1, "kind": "heng", "structural_role": "primary", "component_slot": 0,
                "entry_style": "square", "exit_style": "round",
                "centerline_em": [[180.0, 320.0], [500.0, 310.0], [820.0, 300.0]],
                "width_left_em": [24.0, 20.0, 22.0], "width_right_em": [22.0, 20.0, 22.0],
            },
            {
                "index": 2, "kind": "shu", "structural_role": "frame", "component_slot": 0,
                "entry_style": "square", "exit_style": "round",
                "centerline_em": [[500.0, 180.0], [502.0, 520.0], [500.0, 860.0]],
                "width_left_em": [22.0, 20.0, 22.0], "width_right_em": [22.0, 20.0, 22.0],
            },
        ],
    }


def test_font_pipeline_chains_yanshi_qa_and_unifies_status(tmp_path: Path, tmp_cfg, tmp_repo, monkeypatch) -> None:
    from mogu.font import yanshi_qa
    from mogu.orchestrator import pipelines

    master_id = "m_test_yanshi_chain"
    ir = _font_pipeline_glyph_ir(master_id)
    tmp_repo.insert_glyph(ir, tmp_cfg.paths.glyphs_dir / "test_永.json", validate=False)
    monkeypatch.setattr(pipelines, "_executable_available", lambda _bin: True)

    calls: list[dict] = []

    def fake_run_yanshi(ttf_path, **kwargs):
        calls.append({"ttf_path": str(ttf_path), **kwargs})
        out = Path(kwargs["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        return {
            "schema_version": "font-yanshi-qa/1.0", "ttf_path": str(ttf_path),
            "script": kwargs["script"], "status": "flagged", "failure_reason": "flagged_glyphs:1",
            "report_path": str(out / "yanshi_qa.json"),
            "sampled_count": 1, "scored_count": 1, "error_count": 0, "flagged_count": 1,
            "passed": False, "mean_score": 0.55,
            "results": [{"char": "永", "flagged": True, "flags": ["low_soft_iou:0.5"], "repair_hints": ["fix"]}],
        }

    monkeypatch.setattr(yanshi_qa, "run_yanshi_font_qa", fake_run_yanshi)
    res = pipelines.run_font_pipeline(
        tmp_cfg, tmp_repo, master_id=master_id, style="kai", charset="永",
        render_only=True, max_overview_pages=1, yanshi_qa=True, yanshi_qa_limit=1,
        yanshi_qa_fit_bin="/opt/yanshi-fit", yanshi_qa_workers=1,
    )
    assert calls and calls[0]["limit"] == 1 and calls[0]["script"] == "kai"
    assert res["yanshi_qa_status"] == "flagged"
    assert res["qa_status"] == "flagged" and res["overall_qa_status"] == "flagged"
    assert res["yanshi_qa_summary"]["flagged_chars"] == ["永"]
    manifest = json.loads(Path(res["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["yanshi_qa_status"] == "flagged"
    assert manifest["overall_qa_status"] == "flagged"
    assert manifest["qa_status"] == "flagged"


def test_stage3_checks_lake_freshness_before_init_db(tmp_path: Path, monkeypatch) -> None:
    """Regression: opening SQLite for write can touch -wal/mtime. Freshness must
    be decided before init_db so an explicit fresh lake is actually used."""
    from mogu.corpus import stage3 as stage3_mod

    db = tmp_path / "index.sqlite"
    db.write_bytes(b"db-before")
    lake = tmp_path / "lake"
    lake.mkdir()
    order: list[str] = []

    def fake_fresh(candidate, db_path):
        order.append("fresh")
        assert candidate == lake.resolve()
        return True

    def fake_init_db(path):
        order.append("init_db")
        # Emulate SQLite write-open creating WAL / touching the DB mtime.
        (path.parent / "index.sqlite-wal").write_bytes(b"wal")
        path.write_bytes(b"db-after")
        raise RuntimeError("stop-after-init")

    monkeypatch.setattr("mogu.store.analytics.lake_is_fresh", fake_fresh)
    monkeypatch.setattr(stage3_mod, "init_db", fake_init_db)
    with pytest.raises(RuntimeError, match="stop-after-init"):
        stage3_mod.run_stage3(db, lake_dir=lake, progress=False)
    assert order == ["fresh", "init_db"]


def test_lake_incremental_subset_merges_manifest_and_refreshes_dirty_table(tmp_path: Path) -> None:
    db = tmp_path / "index.sqlite"
    lake = tmp_path / "lake"
    _seed_minimal_corpus(db)
    full = export_sqlite_to_parquet(db, lake, quiet=True)
    assert full["table_count"] >= 4

    # A second incremental full pass reuses every unchanged table.
    again = export_sqlite_to_parquet(db, lake, incremental=True, quiet=True)
    assert again["exported_this_run"] == []
    assert set(again["tables"]) == set(full["tables"])
    assert lake_is_fresh(lake, db) is True

    # Mutate one table and refresh only that table: other tables stay in manifest,
    # and the lake is fresh again without re-exporting the world.
    conn = sqlite3.connect(db)
    conn.execute("UPDATE corpus_stage2 SET calligrapher='书家甲改' WHERE record_id='r1'")
    conn.commit()
    conn.close()
    assert lake_is_fresh(lake, db) is False

    partial = export_sqlite_to_parquet(
        db, lake, tables=["corpus_stage2"], incremental=True, quiet=True
    )
    assert partial["exported_this_run"] == ["corpus_stage2"]
    assert "corpus_stage2" in partial["reused_tables"] or "corpus_stage0" in partial["tables"]
    assert set(partial["tables"]) == set(full["tables"])
    assert partial["table_count"] == full["table_count"]
    assert lake_is_fresh(lake, db) is True
    res = query_lake(lake, "SELECT calligrapher FROM corpus_stage2 WHERE record_id='r1'")
    assert res["rows"][0][0] == "书家甲改"

    # Stream helper yields exactly the same rows as the list helper.
    from mogu.corpus.stage3 import _iter_stage3_rows_lake

    streamed = list(_iter_stage3_rows_lake(lake, batch_size=2))
    assert {r["record_id"] for r in streamed} == {"r1", "r2", "r3"}


def test_large_stage_created_at_watermark_detects_in_place_rewrite(tmp_path: Path) -> None:
    """Regression: full Stage0/1/2/Morphology reruns rewrite rows in place, keeping
    row count and rowid stable. Their created_at watermark must invalidate the lake."""
    from mogu.store.analytics import _table_signature

    db = tmp_path / "index.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE corpus_stage1(record_id TEXT PRIMARY KEY, created_at TEXT NOT NULL)")
    conn.executemany(
        "INSERT INTO corpus_stage1(record_id, created_at) VALUES (?, ?)",
        [(f"r{i}", "2026-12-24T04:00:00+00:00") for i in range(2100)],
    )
    conn.commit()
    sig1 = _table_signature(db, "corpus_stage1")
    assert sig1["created_at"] == "2026-12-24T04:00:00+00:00"

    conn.execute("UPDATE corpus_stage1 SET created_at='2026-12-24T05:00:00+00:00' WHERE record_id='r1'")
    conn.commit()
    conn.close()
    sig2 = _table_signature(db, "corpus_stage1")
    assert sig2["created_at"] == "2026-12-24T05:00:00+00:00"
    assert sig2 != sig1
