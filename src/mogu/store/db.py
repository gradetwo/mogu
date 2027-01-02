"""SQLite schema initialization and connection management for Mogu v2."""

from __future__ import annotations

import sqlite3
from pathlib import Path

CONTROL_SCHEMA_SQL = """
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
  created_at TEXT,
  source_sha256 TEXT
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
CREATE INDEX IF NOT EXISTS idx_verdicts_role_created ON verdicts(role, created_at);
CREATE INDEX IF NOT EXISTS idx_glyphs_master_script_acc ON glyphs(master_id, script, accepted);
CREATE INDEX IF NOT EXISTS idx_glyphs_acc_script_conf ON glyphs(accepted, script, confidence);
CREATE INDEX IF NOT EXISTS idx_glyphs_char_script_acc_conf_mid ON glyphs(char, script, accepted, confidence DESC, master_id ASC);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id);

-- External corpus metadata registry (images are referenced by URL/path, never stored in-repo).
CREATE TABLE IF NOT EXISTS corpus_sources (
  source_id TEXT PRIMARY KEY,
  dataset_id TEXT,
  dataset_url TEXT,
  source_kind TEXT,
  work_title TEXT,
  calligrapher TEXT,
  dynasty TEXT,
  script TEXT,
  script_label TEXT,
  medium TEXT,
  layout TEXT,
  license TEXT,
  license_url TEXT,
  commercial_use_allowed INTEGER,
  image_url TEXT,
  source_file_url TEXT,
  source_path TEXT,
  image_filename TEXT,
  source_row_index INTEGER,
  source_order INTEGER,
  char_count_actual INTEGER,
  image_width INTEGER,
  image_height INTEGER,
  metadata_json TEXT,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS corpus_characters (
  record_id TEXT PRIMARY KEY,
  source_id TEXT NOT NULL,
  dataset_id TEXT,
  char TEXT NOT NULL,
  codepoint TEXT,
  char_index INTEGER,
  line_index INTEGER,
  line_text TEXT,
  ground_truth_text TEXT,
  bbox_norm_json TEXT,
  bbox_px_json TEXT,
  polygon_norm_json TEXT,
  col INTEGER,
  turn INTEGER,
  calligrapher TEXT,
  dynasty TEXT,
  script TEXT,
  script_label TEXT,
  work_title TEXT,
  license TEXT,
  commercial_use_allowed INTEGER,
  image_url TEXT,
  source_file_url TEXT,
  source_path TEXT,
  image_filename TEXT,
  image_width INTEGER,
  image_height INTEGER,
  metadata_confidence REAL,
  calligrapher_source TEXT,
  dynasty_source TEXT,
  script_source TEXT,
  extraction_method TEXT,
  raw_shape_json TEXT,
  created_at TEXT,
  FOREIGN KEY(source_id) REFERENCES corpus_sources(source_id)
);

CREATE INDEX IF NOT EXISTS idx_corpus_chars_char ON corpus_characters(char);
CREATE INDEX IF NOT EXISTS idx_corpus_chars_source ON corpus_characters(source_id);
CREATE INDEX IF NOT EXISTS idx_corpus_chars_calligrapher ON corpus_characters(calligrapher);
CREATE INDEX IF NOT EXISTS idx_corpus_chars_dynasty ON corpus_characters(dynasty);
CREATE INDEX IF NOT EXISTS idx_corpus_chars_script ON corpus_characters(script);
CREATE INDEX IF NOT EXISTS idx_corpus_chars_license ON corpus_characters(license);
CREATE INDEX IF NOT EXISTS idx_corpus_chars_safe ON corpus_characters(commercial_use_allowed);
CREATE TABLE IF NOT EXISTS corpus_annotations (
  annotation_id TEXT PRIMARY KEY,
  source_id TEXT,
  dataset_id TEXT,
  config TEXT,
  page_id TEXT,
  question TEXT,
  answer TEXT,
  answer_raw TEXT,
  target_label TEXT,
  image_url TEXT,
  source_file_url TEXT,
  source_path TEXT,
  image_filename TEXT,
  license TEXT,
  license_url TEXT,
  commercial_use_allowed INTEGER,
  annotation_json TEXT,
  source_row_index INTEGER,
  created_at TEXT,
  FOREIGN KEY(source_id) REFERENCES corpus_sources(source_id)
);

CREATE INDEX IF NOT EXISTS idx_corpus_sources_dataset ON corpus_sources(dataset_id);
CREATE INDEX IF NOT EXISTS idx_corpus_sources_author ON corpus_sources(calligrapher);
CREATE INDEX IF NOT EXISTS idx_corpus_annotations_config ON corpus_annotations(config);
CREATE INDEX IF NOT EXISTS idx_corpus_annotations_page ON corpus_annotations(page_id);
CREATE INDEX IF NOT EXISTS idx_corpus_annotations_source ON corpus_annotations(source_id);
CREATE INDEX IF NOT EXISTS idx_corpus_annotations_dataset ON corpus_annotations(dataset_id);

-- Cache registry for original corpus images (binaries stay outside the repo).
CREATE TABLE IF NOT EXISTS corpus_images (
  source_id TEXT PRIMARY KEY,
  dataset_id TEXT,
  row_index INTEGER,
  image_filename TEXT,
  local_relpath TEXT NOT NULL,
  image_width INTEGER,
  image_height INTEGER,
  file_bytes INTEGER,
  sha256 TEXT,
  status TEXT NOT NULL,
  fetched_at TEXT,
  FOREIGN KEY(source_id) REFERENCES corpus_sources(source_id)
);
CREATE INDEX IF NOT EXISTS idx_corpus_images_dataset ON corpus_images(dataset_id, status);
CREATE INDEX IF NOT EXISTS idx_corpus_characters_created ON corpus_characters(created_at);
CREATE INDEX IF NOT EXISTS idx_corpus_sources_created ON corpus_sources(created_at);
CREATE INDEX IF NOT EXISTS idx_corpus_annotations_created ON corpus_annotations(created_at);
CREATE INDEX IF NOT EXISTS idx_glyphs_created ON glyphs(created_at);
"""

STAGE_SCHEMA_SQL = """
-- Stage 0: visual/provenance screening for every harvested character.
CREATE TABLE IF NOT EXISTS corpus_stage0 (
  record_id TEXT PRIMARY KEY,
  source_id TEXT,
  dataset_id TEXT,
  char TEXT,
  provenance_class TEXT,
  quality_grade TEXT NOT NULL,
  clarity_score REAL,
  damage_score REAL,
  visual_gate_status TEXT,
  production_eligible INTEGER NOT NULL DEFAULT 0,
  reference_only INTEGER NOT NULL DEFAULT 0,
  defect_tags_json TEXT,
  crop_px_w INTEGER,
  crop_px_h INTEGER,
  image_width INTEGER,
  image_height INTEGER,
  ink_ratio REAL,
  edge_ink_ratio REAL,
  blur_score REAL,
  contrast REAL,
  ink_components INTEGER,
  bbox_clip_ratio REAL,
  metrics_json TEXT,
  created_at TEXT NOT NULL,
  FOREIGN KEY(source_id) REFERENCES corpus_sources(source_id)
);
CREATE INDEX IF NOT EXISTS idx_corpus_stage0_source ON corpus_stage0(source_id);
CREATE INDEX IF NOT EXISTS idx_corpus_stage0_dataset ON corpus_stage0(dataset_id, quality_grade);
CREATE INDEX IF NOT EXISTS idx_corpus_stage0_gate ON corpus_stage0(visual_gate_status);
CREATE INDEX IF NOT EXISTS idx_corpus_stage0_grade ON corpus_stage0(quality_grade);
CREATE INDEX IF NOT EXISTS idx_corpus_stage0_created ON corpus_stage0(created_at);

-- Stage 1: image-derived structural/stroke/style feature points for every decodable character.
CREATE TABLE IF NOT EXISTS corpus_stage1 (
  record_id TEXT PRIMARY KEY,
  source_id TEXT,
  dataset_id TEXT,
  char TEXT,
  script TEXT,
  calligrapher TEXT,
  status TEXT NOT NULL,
  quality_grade TEXT,
  ink_bbox_json TEXT,
  stroke_count INTEGER,
  structural_json TEXT,
  style_json TEXT,
  stroke_keypoints_z BLOB,
  created_at TEXT NOT NULL,
  FOREIGN KEY(source_id) REFERENCES corpus_sources(source_id)
);
CREATE INDEX IF NOT EXISTS idx_corpus_stage1_source ON corpus_stage1(source_id);
CREATE INDEX IF NOT EXISTS idx_corpus_stage1_dataset ON corpus_stage1(dataset_id, status);
CREATE INDEX IF NOT EXISTS idx_corpus_stage1_script ON corpus_stage1(script, status);
CREATE INDEX IF NOT EXISTS idx_corpus_stage1_created ON corpus_stage1(created_at);

-- Stage 2: script-specific prior optimisation over Stage 1 stroke keypoints.
CREATE TABLE IF NOT EXISTS corpus_stage2 (
  record_id TEXT PRIMARY KEY,
  source_id TEXT,
  dataset_id TEXT,
  char TEXT,
  script TEXT,
  effective_script TEXT,
  calligrapher TEXT,
  status TEXT NOT NULL,
  quality_grade TEXT,
  rule_mode TEXT,
  stroke_count INTEGER,
  direction_fixes INTEGER DEFAULT 0,
  axis_adjusted INTEGER DEFAULT 0,
  axis_jitter_before_deg REAL,
  axis_jitter_after_deg REAL,
  wobble_before REAL,
  wobble_after REAL,
  structural_json TEXT,
  style_json TEXT,
  strokes_z BLOB,
  prior_log_json TEXT,
  created_at TEXT NOT NULL,
  FOREIGN KEY(source_id) REFERENCES corpus_sources(source_id)
);
CREATE INDEX IF NOT EXISTS idx_corpus_stage2_source ON corpus_stage2(source_id);
CREATE INDEX IF NOT EXISTS idx_corpus_stage2_dataset ON corpus_stage2(dataset_id, status);
CREATE INDEX IF NOT EXISTS idx_corpus_stage2_script ON corpus_stage2(effective_script, status);
CREATE INDEX IF NOT EXISTS idx_corpus_stage2_status_source ON corpus_stage2(status, source_id);
CREATE INDEX IF NOT EXISTS idx_corpus_stage2_created ON corpus_stage2(created_at);

-- Stage 2B / morphology: expert-dimension profiles per character (stroke action, topology,
-- page layout, grayscale ink tone).  Derived from Stage 2 stroke keypoints plus the
-- external original-image cache and page bbox metadata; no image bytes are stored.
CREATE TABLE IF NOT EXISTS corpus_morphology (
  record_id TEXT PRIMARY KEY,
  source_id TEXT,
  dataset_id TEXT,
  char TEXT,
  effective_script TEXT,
  status TEXT NOT NULL,
  ink_status TEXT,
  morphology_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  FOREIGN KEY(source_id) REFERENCES corpus_sources(source_id)
);
CREATE INDEX IF NOT EXISTS idx_corpus_morphology_source ON corpus_morphology(source_id);
CREATE INDEX IF NOT EXISTS idx_corpus_morphology_script ON corpus_morphology(effective_script, status);
CREATE INDEX IF NOT EXISTS idx_corpus_morphology_ink ON corpus_morphology(ink_status);
CREATE INDEX IF NOT EXISTS idx_corpus_morphology_created ON corpus_morphology(created_at);

-- Stage 3: 5-category full-charset statistical skeleton bank (5 x 10,200 records).
CREATE TABLE IF NOT EXISTS corpus_stage3 (
  script_category TEXT NOT NULL,
  char TEXT NOT NULL,
  in_gb2312 INTEGER NOT NULL DEFAULT 0,
  ids TEXT,
  ids_operator TEXT,
  components_json TEXT,
  source TEXT NOT NULL,
  support_count INTEGER NOT NULL DEFAULT 0,
  work_count INTEGER NOT NULL DEFAULT 0,
  master_count INTEGER NOT NULL DEFAULT 0,
  confidence REAL NOT NULL DEFAULT 0,
  stroke_count_prior_json TEXT,
  proportion_stats_json TEXT,
  component_slots_json TEXT,
  stroke_order_priors_json TEXT,
  stroke_stats_json TEXT,
  top_masters_json TEXT,
  record_json TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (script_category, char)
);
CREATE INDEX IF NOT EXISTS idx_corpus_stage3_source ON corpus_stage3(source);
CREATE INDEX IF NOT EXISTS idx_corpus_stage3_char ON corpus_stage3(char);
CREATE INDEX IF NOT EXISTS idx_corpus_stage3_updated ON corpus_stage3(updated_at);

CREATE TABLE IF NOT EXISTS corpus_stage3_category_masters (
  script_category TEXT PRIMARY KEY,
  glyph_count INTEGER NOT NULL DEFAULT 0,
  work_count INTEGER NOT NULL DEFAULT 0,
  master_count INTEGER NOT NULL DEFAULT 0,
  observed_chars INTEGER NOT NULL DEFAULT 0,
  confidence REAL NOT NULL DEFAULT 0,
  macro_metrics_json TEXT,
  stroke_atoms_json TEXT,
  radical_bank_json TEXT,
  exemplar_chars_json TEXT,
  payload_json TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS corpus_stage3_master_assets (
  master_key TEXT PRIMARY KEY,
  calligrapher TEXT NOT NULL,
  script_category TEXT NOT NULL,
  glyph_count INTEGER NOT NULL DEFAULT 0,
  work_count INTEGER NOT NULL DEFAULT 0,
  support_chars INTEGER NOT NULL DEFAULT 0,
  confidence REAL NOT NULL DEFAULT 0,
  asset_json TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_corpus_stage3_master_author ON corpus_stage3_master_assets(calligrapher, script_category);
"""

SCHEMA_SQL = CONTROL_SCHEMA_SQL + "\n" + STAGE_SCHEMA_SQL


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def ensure_glyph_columns(conn: sqlite3.Connection) -> None:
    """Additive migrations for the ``glyphs`` table (idempotent)."""
    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(glyphs)").fetchall()}
    if cols and "source_sha256" not in cols:
        conn.execute("ALTER TABLE glyphs ADD COLUMN source_sha256 TEXT")
        conn.commit()


def init_db(db_path: Path, *, include_stage_tables: bool = True) -> sqlite3.Connection:
    conn = connect(db_path)
    conn.executescript(SCHEMA_SQL if include_stage_tables else CONTROL_SCHEMA_SQL)
    ensure_glyph_columns(conn)
    conn.commit()
    return conn
