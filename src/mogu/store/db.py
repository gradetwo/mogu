"""SQLite schema initialization and connection management for Mogu v2."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  status TEXT NOT NULL,
  yanshi_version TEXT,
  config_hash TEXT,
  seed INTEGER,
  started_at TEXT,
  finished_at TEXT,
  params_json TEXT,
  error TEXT
);

CREATE TABLE IF NOT EXISTS glyphs (
  glyph_id TEXT PRIMARY KEY,
  master_id TEXT,
  work_id TEXT,
  char TEXT,
  script TEXT,
  variant TEXT,
  provenance_grade TEXT,
  ir_path TEXT NOT NULL,
  ir_sha256 TEXT,
  crop_sha256 TEXT,
  confidence REAL,
  accepted INTEGER,
  source_plate_id TEXT,
  fit_run_id TEXT,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS verdicts (
  verdict_id TEXT PRIMARY KEY,
  glyph_id TEXT,
  role TEXT,
  round INTEGER,
  verdict TEXT,
  overall_score REAL,
  hard_veto_json TEXT,
  evidence_dir TEXT,
  vlm_provider TEXT,
  vlm_model TEXT,
  prompt_version TEXT,
  raw_response_path TEXT,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS fonts (
  build_id TEXT PRIMARY KEY,
  master_id TEXT,
  style TEXT,
  weight TEXT,
  ttf_path TEXT,
  glyph_count INTEGER,
  gb2312_coverage INTEGER,
  qa_status TEXT,
  manifest_path TEXT,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS events (
  event_id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT,
  entity_id TEXT,
  state TEXT NOT NULL,
  detail_json TEXT,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_glyphs_master_char ON glyphs(master_id, char);
CREATE INDEX IF NOT EXISTS idx_glyphs_accepted ON glyphs(accepted);
CREATE INDEX IF NOT EXISTS idx_glyphs_dedup ON glyphs(master_id, work_id, char, crop_sha256);
CREATE INDEX IF NOT EXISTS idx_verdicts_glyph ON verdicts(glyph_id);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path) -> sqlite3.Connection:
    conn = connect(db_path)
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn
