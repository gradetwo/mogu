"""Concurrency, crash-recovery, migration-safety, and performance tests for Parquet-native lakehouse."""

from __future__ import annotations

import concurrent.futures
import json
import sqlite3
import time
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from mogu.store import analytics as an
from mogu.store import db as db_mod
from mogu.store import lakehouse as lh
from mogu.store import migrate_stage_tables as mig


def _stage0_row(record_id: str, quality_grade: str = "A", ink_ratio: float = 0.25) -> dict:
    return {
        "record_id": record_id,
        "source_id": "src_1",
        "dataset_id": "ds_1",
        "char": "永",
        "provenance_class": "authentic",
        "quality_grade": quality_grade,
        "clarity_score": 0.9,
        "damage_score": 0.05,
        "visual_gate_status": "pass",
        "production_eligible": 1,
        "reference_only": 0,
        "defect_tags_json": "[]",
        "crop_px_w": 128,
        "crop_px_h": 128,
        "image_width": 1000,
        "image_height": 1000,
        "ink_ratio": ink_ratio,
        "edge_ink_ratio": 0.01,
        "blur_score": 120.0,
        "contrast": 0.8,
        "ink_components": 1,
        "bbox_clip_ratio": 0.0,
        "metrics_json": "{}",
        "created_at": "2026-12-25T00:00:00Z",
    }


def _mp_worker_append(args: tuple[str, str, int, int]) -> int:
    lake_s, db_s, worker_id, batches = args
    writer = lh.ParquetStageWriter(lake_s, db_s, "corpus_stage0", mode="upsert")
    written = 0
    for b in range(batches):
        rows = [
            _stage0_row(f"w{worker_id}_b{b}_r{i}", quality_grade=f"W{worker_id}")
            for i in range(10)
        ]
        written += writer.append(rows)
        if b == 1 and worker_id % 2 == 0:
            lh.compact_table(lake_s, "corpus_stage0", quiet=True)
    return written


def test_concurrent_multiprocess_writers_and_compaction_no_data_loss(tmp_path: Path) -> None:
    db = tmp_path / "mogu.db"
    lake = tmp_path / "lake"
    db_mod.init_db(db, include_stage_tables=False).close()
    lh.initialize_native_table(lake, "corpus_stage0", db_path=db)
    lh.update_lake_manifest(lake, db_path=db, native_tables=["corpus_stage0"])

    n_workers = 4
    batches = 4
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
        results = list(
            pool.map(
                _mp_worker_append,
                [(str(lake), str(db), wid, batches) for wid in range(n_workers)],
            )
        )
    assert sum(results) == n_workers * batches * 10

    lh.compact_table(lake, "corpus_stage0", quiet=True)
    rows = lh.query_lake_rows(db, lake, "SELECT record_id FROM corpus_stage0", include_sqlite=False)
    ids = {str(r["record_id"]) for r in rows}
    expected = {
        f"w{wid}_b{b}_r{i}"
        for wid in range(n_workers)
        for b in range(batches)
        for i in range(10)
    }
    assert ids == expected
    # No stray .tmp files left behind
    table_d = lh.table_dir(lake, "corpus_stage0")
    assert not list(table_d.glob("*.tmp"))


def test_orphan_uncommitted_part_is_ignored(tmp_path: Path) -> None:
    db = tmp_path / "mogu.db"
    lake = tmp_path / "lake"
    db_mod.init_db(db, include_stage_tables=False).close()
    writer = lh.ParquetStageWriter(lake, db, "corpus_stage0", mode="upsert")
    writer.append([_stage0_row("committed_1"), _stage0_row("committed_2")])
    lh.update_lake_manifest(lake, db_path=db, native_tables=["corpus_stage0"])

    # Simulate a crash after writing a part file but before updating meta.json
    orphan_path = lh.table_dir(lake, "corpus_stage0") / "part-999999.parquet"
    lh._write_part_file([_stage0_row("orphan_ghost")], writer.meta, orphan_path)
    assert orphan_path.exists()

    rows = lh.query_lake_rows(db, lake, "SELECT record_id FROM corpus_stage0 ORDER BY record_id", include_sqlite=False)
    assert [r["record_id"] for r in rows] == ["committed_1", "committed_2"]

    lh.compact_table(lake, "corpus_stage0", quiet=True)
    rows_after = lh.query_lake_rows(db, lake, "SELECT record_id FROM corpus_stage0 ORDER BY record_id", include_sqlite=False)
    assert [r["record_id"] for r in rows_after] == ["committed_1", "committed_2"]


def test_deterministic_intra_part_and_replace_deduplication(tmp_path: Path) -> None:
    db = tmp_path / "mogu.db"
    lake = tmp_path / "lake"
    db_mod.init_db(db, include_stage_tables=False).close()

    # Duplicate PKs within a single upsert batch: last row must win deterministically
    writer = lh.ParquetStageWriter(lake, db, "corpus_stage0", mode="upsert")
    writer.append([
        _stage0_row("dup_pk", quality_grade="C", ink_ratio=0.10),
        _stage0_row("dup_pk", quality_grade="B", ink_ratio=0.20),
        _stage0_row("dup_pk", quality_grade="A", ink_ratio=0.35),
    ])
    lh.update_lake_manifest(lake, db_path=db, native_tables=["corpus_stage0"])
    row = lh.query_lake_one(db, lake, "SELECT quality_grade, ink_ratio FROM corpus_stage0 WHERE record_id='dup_pk'")
    assert row is not None
    assert row["quality_grade"] == "A"
    assert abs(float(row["ink_ratio"]) - 0.35) < 1e-6

    # Duplicate PKs across replace mode batches: commit_replace must also deduplicate
    rwriter = lh.ParquetStageWriter(lake, db, "corpus_stage3_category_masters", mode="replace")
    base_doc = {
        "script_category": "kai",
        "glyph_count": 10,
        "work_count": 1,
        "master_count": 1,
        "observed_chars": 5,
        "confidence": 0.5,
        "macro_metrics_json": "{}",
        "stroke_atoms_json": "{}",
        "radical_bank_json": "{}",
        "exemplar_chars_json": "[]",
        "payload_json": "{}",
        "updated_at": "2026-12-25T00:00:00Z",
    }
    rwriter.append([dict(base_doc, glyph_count=10), dict(base_doc, glyph_count=42)])
    res = rwriter.commit_replace()
    assert res["rows"] == 1
    out = lh.query_lake_one(db, lake, "SELECT glyph_count FROM corpus_stage3_category_masters WHERE script_category='kai'")
    assert out is not None and int(out["glyph_count"]) == 42


def test_resolve_stage_lake_dir_honors_explicit_lake_mode(tmp_path: Path) -> None:
    db = tmp_path / "mogu.db"
    fresh_lake = tmp_path / "fresh_lake"
    assert lh.resolve_stage_lake_dir(db, fresh_lake, stage_store="auto") is None
    assert lh.resolve_stage_lake_dir(db, fresh_lake, stage_store="lake") == fresh_lake.resolve()
    assert lh.resolve_stage_lake_dir(db, fresh_lake, stage_store="parquet") == fresh_lake.resolve()
    assert lh.resolve_stage_lake_dir(db, fresh_lake, stage_store="sqlite") is None


def test_native_init_does_not_recreate_dropped_stage_tables(tmp_path: Path) -> None:
    db = tmp_path / "mogu.db"
    lake = tmp_path / "lake"
    conn = db_mod.init_db(db, include_stage_tables=False)
    try:
        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
    finally:
        conn.close()
    assert "glyphs" in tables
    assert "corpus_stage0" not in tables
    assert "corpus_stage3" not in tables

    # Initializing a native table must read canonical schema in-memory without recreating SQLite stage tables
    lh.initialize_native_table(lake, "corpus_stage0", db_path=db)
    con = sqlite3.connect(str(db))
    try:
        tables_after = {
            r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
    finally:
        con.close()
    assert "corpus_stage0" not in tables_after


def test_migration_preserves_legacy_parquet_during_base_write(tmp_path: Path) -> None:
    db = tmp_path / "mogu.db"
    lake = tmp_path / "lake"
    conn = db_mod.init_db(db, include_stage_tables=True)
    try:
        conn.execute("INSERT INTO corpus_sources (source_id, dataset_id) VALUES ('src_1', 'ds_1')")
        row = _stage0_row("r1")
        cols = list(row.keys())
        conn.execute(
            f"INSERT INTO corpus_stage0 ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})",
            [row[c] for c in cols],
        )
        conn.commit()
    finally:
        conn.close()

    # Export a matching legacy flat Parquet first
    an.export_sqlite_to_parquet(db, lake, tables=["corpus_stage0"])
    legacy_pq = lake / "tables" / "corpus_stage0.parquet"
    assert legacy_pq.exists()

    # Calling _write_migration_base must NOT destroy the legacy file prematurely
    mig._write_migration_base(db, lake, "corpus_stage0", reuse_legacy_parquet=True, progress=False)
    assert legacy_pq.exists()
    assert (lh.table_dir(lake, "corpus_stage0") / "base.parquet").exists()


def test_load_glyph_irs_predicate_pushdown_and_require_sha256(tmp_path: Path) -> None:
    lake = tmp_path / "lake"
    tables_dir = lake / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([
        ("glyph_id", pa.string()),
        ("master_id", pa.string()),
        ("script", pa.string()),
        ("char", pa.string()),
        ("provenance_grade", pa.string()),
        ("accepted", pa.int8()),
        ("ir_sha256", pa.string()),
        ("ir_json", pa.large_string()),
    ])
    tbl = pa.Table.from_pydict(
        {
            "glyph_id": ["g1", "g2", "g3"],
            "master_id": ["m1", "m1", "m2"],
            "script": ["kai", "kai", "kai"],
            "char": ["永", "和", "之"],
            "provenance_grade": ["A", "A", "A"],
            "accepted": [1, 1, 1],
            "ir_sha256": ["hash1", "hash2", ""],
            "ir_json": [
                json.dumps({"glyph_id": "g1", "char": "永"}),
                json.dumps({"glyph_id": "g2", "char": "和"}),
                json.dumps({"glyph_id": "g3", "char": "之"}),
            ],
        },
        schema=schema,
    )
    pq.write_table(tbl, str(tables_dir / "glyph_irs.parquet"), compression="zstd")

    # Subset query with matching hash
    out = an.load_glyph_irs_from_parquet(
        lake,
        ["g1", "g3"],
        expected_sha256={"g1": "hash1"},
        require_sha256=True,
    )
    assert set(out.keys()) == {"g1"}
    assert out["g1"]["char"] == "永"

    # Mismatched hash is rejected
    out_bad = an.load_glyph_irs_from_parquet(
        lake,
        ["g1"],
        expected_sha256={"g1": "stale_hash"},
        require_sha256=True,
    )
    assert out_bad == {}


def test_lakerow_shared_index_and_cached_query_connection(tmp_path: Path) -> None:
    db = tmp_path / "mogu.db"
    lake = tmp_path / "lake"
    db_mod.init_db(db, include_stage_tables=False).close()
    writer = lh.ParquetStageWriter(lake, db, "corpus_stage0", mode="upsert")
    writer.append([_stage0_row(f"r_{i}") for i in range(200)])
    lh.compact_table(lake, "corpus_stage0", quiet=True)
    lh.update_lake_manifest(lake, db_path=db, native_tables=["corpus_stage0"])

    rows = lh.query_lake_rows(db, lake, "SELECT record_id, char, ink_ratio FROM corpus_stage0", include_sqlite=False)
    assert len(rows) == 200
    # Shared _idx dict across all rows in the query result (zero per-row dict allocation)
    assert rows[0]._idx is rows[-1]._idx

    # Cached point queries should reuse the DuckDB connection and see new writes after invalidation
    t0 = time.perf_counter()
    for _ in range(15):
        r = lh.query_lake_one(db, lake, "SELECT COUNT(*) AS n FROM corpus_stage0")
        assert r is not None and int(r["n"]) == 200
    cached_elapsed = time.perf_counter() - t0
    assert cached_elapsed < 5.0

    # Append a new row -> write_table_meta invalidates cache -> next query sees 201
    writer.append([_stage0_row("r_new")])
    r2 = lh.query_lake_one(db, lake, "SELECT COUNT(*) AS n FROM corpus_stage0")
    assert r2 is not None and int(r2["n"]) == 201
    lh.close_cached_query_connections(lake)


def test_yanshi_refine_missing_local_relpath_does_not_crash(tmp_cfg, tmp_path: Path, monkeypatch) -> None:
    from mogu.corpus import yanshi_refine as yr

    cfg = tmp_cfg
    db = tmp_path / "mogu.db"
    db_mod.init_db(db, include_stage_tables=True).close()

    monkeypatch.setattr(
        yr,
        "select_low_confidence_rows",
        lambda *a, **kw: [{
            "record_id": "rec_missing_img",
            "char": "永",
            "script": "kai",
            "calligrapher": "欧阳询",
            "confidence": {"score": 0.2},
            "stroke_count": 5,
            "strokes": [],
            "structural": {},
            "local_relpath": None,
            "bbox_norm": None,
        }],
    )
    summary = yr.run_refine_low_confidence(
        cfg, db_path=db, cache_dir=tmp_path / "cache", progress=False, stage_store="sqlite"
    )
    assert summary["errors"] == 1
    assert summary["results"][0]["error"] == "image_missing"


def test_page_enrichment_streamed_backfill_and_lake_mode(tmp_path: Path) -> None:
    from mogu.corpus import page_enrichment as pe

    db = tmp_path / "mogu.db"
    lake = tmp_path / "lake"
    conn = db_mod.init_db(db, include_stage_tables=False)
    try:
        # 205 sources exercises >1 chunk in _backfill_native_stage2 (chunk size 200)
        writer = lh.ParquetStageWriter(lake, db, "corpus_stage2", mode="upsert")
        rows = [
            {
                "record_id": f"r_{i}",
                "source_id": f"s_{i}",
                "dataset_id": "ds_1",
                "char": "永",
                "script": "kai",
                "effective_script": "kai",
                "calligrapher": "",
                "status": "ok",
                "quality_grade": "A",
                "rule_mode": "kai",
                "stroke_count": 5,
                "direction_fixes": 0,
                "axis_adjusted": 0,
                "axis_jitter_before_deg": 0.0,
                "axis_jitter_after_deg": 0.0,
                "wobble_before": 0.0,
                "wobble_after": 0.0,
                "structural_json": "{}",
                "style_json": "{}",
                "strokes_z": b"",
                "prior_log_json": "{}",
                "created_at": "2026-12-25T00:00:00Z",
            }
            for i in range(205)
        ]
        writer.append(rows)
        lh.compact_table(lake, "corpus_stage2", quiet=True)
        lh.update_lake_manifest(lake, db_path=db, native_tables=["corpus_stage2"])

        assert pe._resolve_enrich_lake(conn, lake, stage_store="lake") == lake.resolve()

        author_map = {f"s_{i}": "颜真卿" for i in range(205)}
        updated = pe._backfill_native_stage2(lake, str(db), author_map)
        assert updated == 205
        cnt = lh.query_lake_one(db, lake, "SELECT COUNT(*) FROM corpus_stage2 WHERE calligrapher = '颜真卿'")
        assert cnt is not None and int(cnt[0]) == 205
    finally:
        conn.close()


def test_render_cell_topology_mask_fast_path_exact_equivalence() -> None:
    import numpy as np
    from mogu.font.render import _cell_topology

    # Hollow square ("口"): 1 ink component, 1 enclosed hole
    cell = np.full((64, 64), 255, dtype=np.uint8)
    cell[10:54, 10:54] = 0
    cell[20:44, 20:44] = 255
    assert _cell_topology(cell) == (1, 1)
    assert _cell_topology(cell, ink_mask=(cell < 200)) == (1, 1)

    # Two disjoint solid blocks: 2 ink components, 0 holes
    cell2 = np.full((64, 64), 255, dtype=np.uint8)
    cell2[10:25, 10:25] = 0
    cell2[35:50, 35:50] = 0
    assert _cell_topology(cell2) == (2, 0)
    assert _cell_topology(cell2, ink_mask=(cell2 < 200)) == (2, 0)


def test_atomic_write_json_concurrent_identical_payloads_no_collision(tmp_path: Path) -> None:
    from mogu.ir.canonical import atomic_write_json

    target = tmp_path / "manifest.json"
    payload = {"build_id": "b1", "qa_status": "passed", "glyph_count": 6763}

    def _write_many(_: int) -> list[str]:
        return [atomic_write_json(target, payload) for _ in range(25)]

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_write_many, range(8)))
    hashes = {h for sub in results for h in sub}
    assert len(hashes) == 1
    assert json.loads(target.read_text(encoding="utf-8")) == payload
    assert not list(tmp_path.glob("*.tmp"))
