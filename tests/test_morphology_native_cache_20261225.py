"""Regression tests for native-lake Morphology Stage 2 cache."""

from __future__ import annotations

import sqlite3

import pytest

from mogu.corpus import morphology as mo
from mogu.store import lakehouse as lh


class _FakeCursor:
    def __init__(self, rows):
        self._rows = list(rows)

    def fetchmany(self, n):
        out = self._rows[:n]
        self._rows = self._rows[n:]
        return out


class _FakeQueryConnection:
    def __init__(self, rows):
        self._rows = rows
        self.sql = ""
        self.params = []
        self.closed = False

    def execute(self, sql, params=None):
        self.sql = sql
        self.params = list(params or [])
        return _FakeCursor(self._rows)

    def close(self):
        self.closed = True


def test_build_stage2_cache_materializes_and_indexes(tmp_path, monkeypatch):
    rows = [
        ("r1", "s1", "ok", "kai", b"z1", "{}", "{}"),
        ("r2", "s2", "stage1_no_ink", "running", b"z2", None, None),
    ]
    fake = _FakeQueryConnection(rows)
    monkeypatch.setattr(lh, "open_query_connection", lambda *a, **k: fake)
    out = tmp_path / "cache.sqlite"
    copied = mo._build_stage2_cache(
        tmp_path / "db.sqlite", tmp_path / "lake", out, datasets=["gtang666/CalliTrain"], progress=False
    )
    assert copied == 2
    assert fake.closed
    assert "dataset_id IN (?)" in fake.sql
    assert fake.params == ["gtang666/CalliTrain"]
    con = sqlite3.connect(out)
    try:
        assert con.execute("SELECT COUNT(*) FROM stage2_cache").fetchone()[0] == 2
        idx = con.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_stage2_cache_source'"
        ).fetchone()
        assert idx is not None
    finally:
        con.close()


def test_worker_process_source_merges_stage2_cache(tmp_path, monkeypatch):
    db = tmp_path / "control.sqlite"
    c = sqlite3.connect(db)
    c.execute(
        """CREATE TABLE corpus_characters(
               record_id TEXT, source_id TEXT, dataset_id TEXT, char TEXT,
               bbox_norm_json TEXT, line_index INTEGER, char_index INTEGER)"""
    )
    c.execute(
        """CREATE TABLE corpus_images(
               source_id TEXT, local_relpath TEXT, status TEXT,
               image_width INTEGER, image_height INTEGER)"""
    )
    c.execute(
        "INSERT INTO corpus_characters VALUES ('r1','s1','d1','一','{}',0,0),('r2','s1','d1','二','{}',0,1)"
    )
    c.commit()
    c.close()

    cache = tmp_path / "cache.sqlite"
    s2 = sqlite3.connect(cache)
    s2.execute(
        """CREATE TABLE stage2_cache(
               record_id TEXT PRIMARY KEY, source_id TEXT, status TEXT, effective_script TEXT,
               strokes_z BLOB, structural_json TEXT, style_json TEXT)"""
    )
    s2.execute("INSERT INTO stage2_cache VALUES ('r1','s1','stage1_no_ink','kai',NULL,NULL,NULL)")
    s2.execute("INSERT INTO stage2_cache VALUES ('r2','s1','ok','kai',NULL,NULL,NULL)")
    s2.commit()
    s2.close()

    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    s2conn = sqlite3.connect(f"file:{cache}?mode=ro", uri=True)
    s2conn.row_factory = sqlite3.Row
    monkeypatch.setitem(
        mo._WORKER,
        "conn",
        conn,
    )
    monkeypatch.setitem(mo._WORKER, "cache_dir", tmp_path)
    monkeypatch.setitem(mo._WORKER, "stage2_conn", s2conn)
    try:
        res = mo._process_source("s1")
        by_id = {r["record_id"]: r for r in res["rows"]}
        assert by_id["r1"]["status"] == "stage2_stage1_no_ink"
        assert by_id["r2"]["status"] == "stage2_ok"
        assert res["processed"] == 2
    finally:
        conn.close()
        s2conn.close()