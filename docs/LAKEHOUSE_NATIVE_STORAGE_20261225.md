# Mogu Parquet-native lakehouse: data layer, incremental builds and SQLite cutover

Date: 2026-12-25
Scope: `mogu` only (`yanshi` unchanged). Delivered as an independent git patch; no GitHub push.

## 1. Why

The full corpus is 390,347 records across Stage 0/1/2/Morphology plus 51,000 Stage 3 bank rows.
Keeping all bulk stage tables in SQLite made three classes of work expensive:

1. **Aggregation / joins across JSON-heavy numeric fields** required full SQLite scans and JSON parsing in Python.
2. **Incremental reruns** reprocessed unchanged GlyphIRs, L1 skeletons and L2 style packs.
3. **SQLite file size** (~12 GB) and VACUUM/index maintenance dominated one-shot data operations.

This patch implements the three agreed optimizations:

1. Parquet-native bulk stage tables with DuckDB views and strong-typed numeric projections.
2. Hash/skip-based incremental processing in Stage 0/1, Stage 2, GlyphIR bridge, L1 and L2.
3. A migration path (`migrate-stage-tables`) that moves all bulk stage tables to Parquet and
   leaves only the lightweight control plane in SQLite.

## 2. Storage layout

```
os/v2/
├── index.sqlite                      # control plane only after cutover:
│                                     # corpus_sources / corpus_characters / corpus_images /
│                                     # corpus_annotations / corpus_source_enrichment /
│                                     # glyphs / fonts / runs / events / verdicts
└── lake/
    ├── manifest.json                 # stage_storage="parquet", native_stage_tables=[...]
    ├── lake.duckdb                   # persistent DuckDB views (rebuilt from table dirs)
    ├── migration_report.json         # latest migration/verification report
    └── tables/
        ├── corpus_stage0/            # base.parquet + part-NNNNNN.parquet + meta.json
        ├── corpus_stage1/
        ├── corpus_stage2/
        ├── corpus_morphology/
        ├── corpus_stage1_features/   # typed projection derived from corpus_stage1
        ├── corpus_morphology_metrics/# typed projection (51 numeric metrics) from corpus_morphology
        ├── corpus_stage3/            # replace-mode banks: base is atomically swapped
        ├── corpus_stage3_category_masters/
        ├── corpus_stage3_master_assets/
        └── <legacy *.parquet>        # corpus_characters, glyphs, fonts, ... (control/read-only mirrors)
```

### 2.1 Native table properties

* **Stage/upsert tables** (`corpus_stage0/1/2`, `corpus_morphology`):
  * each worker batch is appended as `part-NNNNNN.parquet`; `meta.json` tracks parts and rows;
  * DuckDB reads `tables/<name>/*.parquet` with `filename=true`, extracts part sequence from the
    file name and applies `ROW_NUMBER() OVER (PARTITION BY pk ORDER BY seq DESC) = 1`, so the
    latest row per primary key always wins even before compaction;
  * each stage run folds base + parts into a single `base.parquet` at the end (`compact`).
* **Replace tables** (`corpus_stage3`, `corpus_stage3_category_masters`,
  `corpus_stage3_master_assets`):
  * Stage 3 rebuilds them wholesale; new rows are written under `tables/<name>/.replace/`;
  * `commit_replace()` atomically swaps the new Parquet base in only after the full run succeeds,
    so a failed Stage 3 run never exposes a half-overwritten skeleton bank.
* **Derived typed projections**:
  * `corpus_stage1_features`: numeric/typed columns extracted once from `structural_json`/`style_json`
    (`zhonggong_ratio`, `ink_density`, `has_horizontal_stroke`, ...);
  * `corpus_morphology_metrics`: all 51 `MORPHOLOGY_KEYS` as `DOUBLE` columns. Built by a
    bounded-memory PyArrow streaming pass (DuckDB's single 51-way `JSON_EXTRACT` projection OOMs at
    the 3 GB DuckDB limit on the 4 GB host);
  * Stage 3 consumes `corpus_morphology_metrics` instead of parsing `morphology_json` per row, and
    Stage 1 summaries read `corpus_stage1_features`.

### 2.2 Activation and backward compatibility

`resolve_stage_lake_dir(db, lake_dir, stage_store)`:

* `stage_store="sqlite"` forces the old SQLite path;
* `stage_store="parquet"` forces the lake dir (Stage 3 raises if it does not exist);
* `stage_store="auto"` activates Parquet-native mode **only** when `manifest.json` has
  `stage_storage="parquet"` and a non-empty `native_stage_tables` list.

`--stage-store auto|sqlite|parquet` and `--lake-dir` are available on:
`corpus stage01`, `corpus stage2`, `corpus stage23`, `corpus stage3`, `corpus morphology`,
`corpus stage-summary`, `corpus stage2-summary`, `corpus stage3-summary`,
`corpus morphology-summary`, `corpus yanshi-refine`, and `scripts/enrich_page_metadata.py`.

Without migration, all existing SQLite workflows and tests behave exactly as before.

## 3. Incremental processing

| Area | Change |
|---|---|
| Stage 0/1 (`stage01.py`) | In native mode, parent preloads existing `source_id -> record_id` sets from lake, skips fully-processed sources without spawning work, and passes only per-source remaining IDs to workers. Workers keep using read-only SQLite for control tables (`corpus_sources/characters/images`). Writes go through `ParquetStageWriter`. |
| Stage 2 (`stage2.py`) | Native mode streams `corpus_stage1 LEFT JOIN corpus_stage2` through DuckDB in bounded chunks; `skip_existing` anti-join is evaluated by DuckDB, not empty SQLite. Writes through `ParquetStageWriter`. |
| Morphology (`morphology.py`) | Workers open one read-only DuckDB connection joining SQLite control tables (`sqlite_scan`) with native Stage 2. Source selection and resume detection run in DuckDB. Writes through `ParquetStageWriter`; typed projection refresh is limited to `corpus_morphology_metrics`. |
| Stage 1 refine (`yanshi_refine.py`, `corpus yanshi-refine`) | In native mode candidate selection joins DuckDB `corpus_stage1` with SQLite `corpus_characters`/`corpus_images`; accepted refinements upsert complete Stage 1 rows through `ParquetStageWriter` (append-only part), then refresh `corpus_stage1_features` and `lake.duckdb`. SQLite mode is unchanged. |
| Page enrichment (`page_enrichment.py`, `scripts/enrich_page_metadata.py`) | Lexicon statistics and unknown-script page aggregation run in DuckDB joining SQLite source/character control tables with native Stage 2 (`GROUP BY ALL` in DuckDB). High-confidence author backfills upsert complete Stage 2 rows (blank `calligrapher` only) through `ParquetStageWriter` (append-only part) and refresh `lake.duckdb`; enrichment control tables stay in SQLite. |
| Stage 3 (`stage3.py`) | Native DuckDB reader; prefers typed `corpus_morphology_metrics` (`to_json` of numeric row); replace-mode writers + atomic commit. |
| GlyphIR bridge (`bridge.py`) | `glyphs.source_sha256` stores SHA256 of the Stage 2/Stage 0 inputs that produced the IR. Re-ingest skips unchanged glyphs (`skipped_unchanged`), records `source_hash_changed`, and regenerates changed rows. Old DBs get the column via idempotent `ALTER TABLE`. `glyph_irs.parquet` exports `ir_sha256`; the Parquet IR cache validates expected hashes and falls back to files on mismatch. |
| L1 category skeleton (`stats/category.py`) | Optional `skip_fresh` (CLI default on) computes an input fingerprint (version, charset, gates, provenance weights, feature keys, chassis stat, per-glyph `glyph_id/ir_sha256/provenance/script`). Unchanged builds return the existing meta with `skipped_fresh=true`. |
| L2 style pack (`stats/master_style.py`) | Optional `skip_fresh` (CLI default on) fingerprints master/version/tracing flag/scripts/gates/weights + eligible glyph identities/IR hashes/provenance + L1 meta and chassis mtimes. Unchanged masters return the validated existing pack with `skipped_fresh=true`; `--all-corpus` passes the flag to worker jobs. |
| Typed projection refresh | Stage runs refresh only what they changed: Stage 0/1 → `corpus_stage1_features`; Morphology → `corpus_morphology_metrics`; Stage 2/Stage 3 do not rescan unrelated projections. |

CLI switches: `stats build-category --skip-fresh/--no-skip-fresh` and
`stats build-style --skip-fresh/--no-skip-fresh` (default: skip).

## 4. Migration (`migrate-stage-tables`)

Script: `scripts/migrate_stage_tables_to_parquet.py` (also included in the patch).
Python API: `mogu.store.migrate_stage_tables.migrate_stage_tables(...)`, `verify_migration(...)`.

```bash
# Full cutover: export -> verify -> drop SQLite bulk tables -> VACUUM
python scripts/migrate_stage_tables_to_parquet.py \
  --db os/v2/index.sqlite --lake os/v2/lake

# Dry / rollback-copy run: keep SQLite tables, do not drop/VACUUM
python scripts/migrate_stage_tables_to_parquet.py \
  --db os/v2/index.sqlite --lake os/v2/lake --keep-sqlite

# Verify an existing migration without modifying anything
python scripts/migrate_stage_tables_to_parquet.py \
  --db os/v2/index.sqlite --lake os/v2/lake --verify-only

# Same via CLI
python -m mogu.cli corpus migrate-stage-tables --db os/v2/index.sqlite --lake-dir os/v2/lake
```

Behavior:

1. Migrates the 7 bulk stage tables: `corpus_stage0`, `corpus_stage1`, `corpus_stage2`,
   `corpus_morphology`, `corpus_stage3`, `corpus_stage3_category_masters`,
   `corpus_stage3_master_assets`.
2. Reuses an existing legacy `<lake>/tables/<table>.parquet` only when row count, column names and
   the SQLite per-table source signature (`rows/max_rowid/updated_at/created_at`, small-table
   content digest) all match; otherwise exports from SQLite (DuckDB `sqlite_scan` for small/Stage 3
   tables, bounded-memory `sqlite3 -> PyArrow` for 390k-row tables).
3. Builds native table meta, typed projections and DuckDB views.
4. Verifies every native table's `COUNT(*)` through its DuckDB view against the cached SQLite counts
   (SQLite `COUNT(*)` is taken once per table during export, never repeated during verification).
5. Switches `manifest.json` to native Parquet only after verification succeeds.
6. Drops the SQLite bulk tables and VACUUMs:
   * Default fast path (vacuum on): unlinks dropped tables/indexes from `sqlite_master` under
     `PRAGMA writable_schema`, then VACUUM rebuilds a clean control-plane DB without walking the
     multi-GB dropped blob pages. (Plain `DROP TABLE` on a 12 GB SQLite DB was measured at >10 min
     on this host because SQLite traverses every overflow page; the fast path finishes in seconds
     and VACUUM only reads live pages.)
   * `--no-vacuum`: uses normal `DROP TABLE` (so freed pages are returned to SQLite freelist).
   * `--keep-sqlite`: exports/verifies but leaves SQLite untouched; native mode still activates if all
     7 tables have native bases, so this is also the rollback-copy mode.
   * Partial `--tables` subset is allowed only with `--keep-sqlite`; without `--keep-sqlite` the
     script refuses a half-SQLite/half-Parquet cutover.
7. Writes `lake/migration_report.json`. Re-running the migration is idempotent: tables already
   dropped/native are reported as `already_in_parquet`, native bases written directly by stage runs
   are kept (SQLite empty placeholder tables are not treated as a source of truth).

## 5. Real-corpus migration outcome

Validated on a full copy of the production corpus (`index.sqlite` 12,526,149,632 bytes, 390,347
Stage 0/1/2/Morphology rows, 51,000 Stage 3 rows, 654 master assets). Environment: same 2 vCPU /
4 GiB VM as the earlier performance baselines (DuckDB 2.0.1, PyArrow 27.0.0).

| Item | Result |
|---|---|
| Migrated tables | all 7 (`corpus_stage0/1/2`, `corpus_morphology`, `corpus_stage3`, `category_masters`, `master_assets`) |
| Reuse legacy Parquet | 7/7 reused after row count + column + source-signature checks |
| Typed projections | `corpus_stage1_features` 390,347 rows; `corpus_morphology_metrics` 390,347 rows × 51 metrics (stream build 16.7 s, 77 MB) |
| Projections + 23 DuckDB views ready | 71.3 s after export |
| Verification | all 7 tables: native DuckDB `COUNT(*)` == cached SQLite count |
| SQLite size | 12,526,149,632 bytes → 858,783,744 bytes (~12.5 GB → 819 MiB, −93%) after VACUUM |
| SQLite integrity_check | `ok` after fast unlink + VACUUM |
| Total migration wall time | 373.3 s (≈6.2 min); VACUUM of the compact control-plane DB took most of it on this slow-disk VM |
| Native Stage 2 resume (`skip_existing=True`) | 32.2 s, `characters_processed=0` (full Stage 2 baseline ≈390 s) |
| Native summaries | Stage 2 18.0 s; Morphology 9.7 s; Stage 3 9.6 s (all via DuckDB Parquet/typed views) |
| Native Stage 3 full rerun | 244.3 s total, 357,077 eligible rows streamed/decoded/aggregated (199.1 s aggregation);
5 script banks × 10,200 chars = 51,000 rows, 5 category masters, 654 master assets; export summary 10.5 s.
Previous SQLite Stage 3 baseline: ≈673.6 s (≈2.76× speedup). Compared with the pre-migration Stage 3 bank:
same 51,000 (script, char) keys, 0 differences in source/support_count/work_count/master_count, 0 confidence differences >1e-9,
identical stroke/proportion/slot/order JSON for all rows; only tie-ordered `top_masters`/`record_json` ordering differed (tie sort is now alphabetical/deterministic). |

The copy remained fully readable after migration; control-plane counts were unchanged
(`corpus_characters` 390,347; `corpus_sources` 17,712; `corpus_images` 17,568; `glyphs` 357,077).

## 6. Validation

* Full pytest suite: `238` passed, 2 skipped (240 collected; existing skips).
* New tests in `tests/test_lakehouse_native.py`:
  * native Stage 0/1 run + resume + migration verification + native summary;
  * native Stage 0/1 → Stage 2 → Morphology chain;
  * SQLite → Parquet cutover followed by native Stage 2 (including `skip_existing`), native Stage 3
    (replace idempotency), native GlyphIR bridge (incremental skip), L1/L2 `skip_fresh` reuse and
    fingerprint invalidation on changed IR hash;
  * CLI `corpus migrate-stage-tables --verify-only`;
  * native `yanshi-refine`: DuckDB candidate selection, full-row Parquet Stage 1 upsert preserving untouched fields, typed projection refresh;
  * native page enrichment: DuckDB lexicon/page aggregation and blank-author Stage 2 Parquet backfill while SQLite control tables remain authoritative.

## 7. Known boundaries / follow-ups

* `corpus yanshi-refine` now supports native Parquet Stage 1. Accepted refinements are appended as a
  small upsert part without rewriting/compacting the full base table, so repeated refinement runs
  should be followed by a periodic lake compaction/rebuild to bound part count.
* `corpus infer-scripts` reads native `corpus_stage1` via DuckDB for counts; with `--write` it
  updates `corpus_characters` only and reports `stage1_rerun_required=true` in native mode (Stage 1
  rows pick up the inferred script on the next Stage 1 run).
* `scripts/enrich_page_metadata.py` (`page_enrichment.py`) now reads native Stage 2 through DuckDB,
  keeps enrichment metadata/source/character updates in SQLite control tables, and backfills missing
  Stage 2 calligrapher values via an append-only Parquet upsert part. `--stage-store sqlite` still
  forces the legacy SQLite Stage 2 path (requires the SQLite `corpus_stage2` table).
* Migration is one-way for SQLite rows unless `--keep-sqlite` was used; keep a copy of `index.sqlite`
  if you want a SQLite rollback after a full cutover. Native Parquet tables can always be read via
  the DuckDB views to reconstruct SQLite if needed.
* `build-physics-prior` and other asset builders that read L1/L2 export directories are unaffected;
  builders that query `corpus_stage3_master_assets` via CLI (`build-style --all-corpus` / `--master`)
  were updated to read the native lake view.