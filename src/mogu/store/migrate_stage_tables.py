"""One-shot migration of bulk SQLite stage tables to the Parquet lakehouse.

The migration is idempotent:

1. export each bulk stage table (Stage 0/1/2, morphology, Stage 3 banks/assets)
   from SQLite into ``<lake>/tables/<table>/base.parquet`` (reusing an existing
   fresh legacy Parquet export or an already-migrated native base when counts
   and source signatures match);
2. rebuild DuckDB views + typed numeric projections;
3. verify every table's row count through the new DuckDB view against SQLite;
4. drop the migrated tables from SQLite and VACUUM so SQLite shrinks to the
   lightweight control plane (runs/events/fonts/verdicts/corpus registry/glyphs).

If a later step fails, SQLite tables are not dropped, so the legacy database
remains usable and the migration can simply be re-run.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable

from mogu.store import lakehouse as lh
from mogu.store.analytics import (
    _export_with_duckdb,
    _export_with_pyarrow_fallback,
    _parquet_row_count,
    _table_signature,
    read_manifest,
)

SCHEMA_VERSION = "mogu-stage-migration/1.0"


def _sqlite_row_count(db_path: Path, table: str) -> int:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()
        return int(row[0] or 0) if row else 0
    finally:
        con.close()


def _sqlite_exists(db_path: Path, table: str) -> bool:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return bool(con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone())
    finally:
        con.close()


def _legacy_parquet_matches(lake_dir: Path, table: str, db_path: Path, row_count: int) -> bool:
    """True when the old ``tables/<table>.parquet`` export is provably current."""
    p = lake_dir / "tables" / f"{table}.parquet"
    if not p.exists():
        return False
    if _parquet_row_count(p) != row_count:
        return False
    old_manifest = read_manifest(lake_dir)
    old_meta = (old_manifest.get("tables") or {}).get(table) or {}
    old_sig = old_meta.get("source_signature")
    if not old_sig:
        return False
    try:
        cur_sig = _table_signature(db_path, table)
    except Exception:
        return False
    if old_sig != cur_sig:
        return False
    # Column names must stay exact, otherwise reuse would silently drop fields.
    try:
        import pyarrow.parquet as pq
        pq_cols = [str(f.name) for f in pq.ParquetFile(str(p)).schema_arrow]
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            db_cols = [str(r[1]) for r in con.execute(f'PRAGMA table_info("{table}")').fetchall()]
        finally:
            con.close()
        return pq_cols == db_cols
    except Exception:
        return False


def _write_migration_base(
    db_path: Path,
    lake: Path,
    table: str,
    *,
    batch_size: int = 5000,
    reuse_legacy_parquet: bool = True,
    progress: bool = True,
) -> dict[str, Any]:
    """Export one SQLite stage table into ``tables/<table>/base.parquet`` if needed."""
    t0 = time.perf_counter()
    d = lh.table_dir(lake, table)
    d.mkdir(parents=True, exist_ok=True)
    base = d / "base.parquet"
    meta = lh.read_table_meta(lake, table)
    sqlite_rows = _sqlite_row_count(db_path, table) if _sqlite_exists(db_path, table) else 0
    reused = False
    if meta and base.exists() and int(meta.get("rows") or 0) == sqlite_rows and int(meta.get("parts") and len(meta["parts"]) or 0) == 0:
        reused = True
        rows = int(meta.get("rows") or sqlite_rows)
    elif sqlite_rows == 0 and base.exists() and meta:
        reused = True
        rows = int(meta.get("rows") or 0)
    else:
        tmp = lh._unique_tmp_path(base)
        if reuse_legacy_parquet and _legacy_parquet_matches(lake, table, db_path, sqlite_rows):
            legacy = lake / "tables" / f"{table}.parquet"
            try:
                tmp.unlink()
            except OSError:
                pass
            try:
                os.link(legacy, tmp)
            except OSError:
                shutil.copy2(legacy, tmp)
            engine = "legacy-parquet-reuse"
            reused = True
        else:
            if sqlite_rows < 5000 or table in ("corpus_stage3",):
                engine = "duckdb:sqlite_scan"
                try:
                    _export_with_duckdb(db_path, tmp, table)
                except Exception:
                    if tmp.exists():
                        tmp.unlink()
                    engine = "sqlite3:pyarrow"
                    _export_with_pyarrow_fallback(db_path, tmp, table, batch_size=batch_size)
            else:
                engine = "sqlite3:pyarrow"
                _export_with_pyarrow_fallback(db_path, tmp, table, batch_size=batch_size)
        # Build/refresh table meta from the canonical SQLite schema, then swap
        # the exported file into the base slot (initialize writes an empty base first).
        meta = lh.initialize_native_table(
            lake, table, db_path=db_path, columns=None,
            primary_key=lh.TABLE_PRIMARY_KEYS.get(table, ("record_id",)), force=True,
        )
        rows = _parquet_row_count(tmp)
        os.replace(tmp, base)
        meta.update({
            "base_rows": rows,
            "rows": rows,
            "parts": [],
            "next_seq": 1,
            "storage": "parquet-native",
            "migrated_at": lh.utc_now(),
            "updated_at": lh.utc_now(),
            "migration_engine": engine,
        })
        lh.write_table_meta(lake, table, meta)
    elapsed = round(time.perf_counter() - t0, 3)
    if progress:
        print(f"[migrate] {table}: rows={rows} reused={reused} elapsed={elapsed}s", flush=True)
    return {
        "table": table,
        "rows": rows,
        "sqlite_rows": int(sqlite_rows),
        "bytes": int(base.stat().st_size) if base.exists() else 0,
        "reused": reused,
        "elapsed_sec": elapsed,
    }


def migrate_stage_tables(
    db_path: str | Path,
    lake_dir: str | Path,
    *,
    tables: Iterable[str] | None = None,
    drop_sqlite: bool = True,
    vacuum: bool = True,
    batch_size: int = 5000,
    reuse_legacy_parquet: bool = True,
    verify: bool = True,
    progress: bool = True,
) -> dict[str, Any]:
    """Migrate bulk stage tables from SQLite to Parquet and trim SQLite.

    Parameters
    ----------
    drop_sqlite:
        Drop migrated bulk tables from SQLite after verification so SQLite only
        keeps control-plane tables.  Set ``False`` to keep a rollback copy.
    vacuum:
        Run ``VACUUM`` on SQLite after dropping tables to reclaim disk space.
    reuse_legacy_parquet:
        Reuse a provably fresh legacy ``tables/<table>.parquet`` file instead of
        re-exporting from SQLite.
    """
    t0 = time.perf_counter()
    db = Path(db_path).resolve()
    lake = Path(lake_dir).resolve()
    if not db.exists():
        raise FileNotFoundError(f"SQLite database not found: {db}")
    lake.mkdir(parents=True, exist_ok=True)
    selected = [str(t) for t in (tables if tables is not None else lh.STAGE_TABLES)]
    unknown = [t for t in selected if t not in lh.STAGE_TABLES]
    if unknown:
        raise ValueError(f"Unsupported stage table(s): {unknown}")
    if drop_sqlite and set(selected) != set(lh.STAGE_TABLES):
        raise ValueError(
            "Partial migration (--tables subset) must use --keep-sqlite; dropping a subset "
            "would leave the pipeline half-SQLite/half-Parquet. Run without --tables for a full cutover."
        )

    sqlite_size_before = int(db.stat().st_size)
    table_reports: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for table in selected:
        if not _sqlite_exists(db, table):
            # Already dropped in a previous migration run; reuse native table.
            if lh.table_exists_native(lake, table):
                meta = lh.read_table_meta(lake, table)
                table_reports.append({
                    "table": table, "rows": int(meta.get("rows") or 0),
                    "bytes": int((lh.table_dir(lake, table) / "base.parquet").stat().st_size),
                    "reused": True, "already_in_parquet": True,
                })
                continue
            errors.append({"table": table, "error": "missing_in_sqlite_and_lake"})
            continue
        try:
            rep = _write_migration_base(
                db, lake, table, batch_size=batch_size,
                reuse_legacy_parquet=reuse_legacy_parquet, progress=progress,
            )
            table_reports.append(rep)
        except Exception as exc:  # noqa: BLE001
            errors.append({"table": table, "error": f"{type(exc).__name__}: {exc}"})
            if progress:
                print(f"[migrate] FAILED {table}: {errors[-1]['error']}", flush=True)

    if errors:
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "failed",
            "db_path": str(db),
            "lake_dir": str(lake),
            "tables": table_reports,
            "errors": errors,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    # Native mode only activates once every bulk stage table has a native base;
    # a --keep-sqlite partial migration leaves the manifest untouched so stages
    # keep reading/writing SQLite until the final cutover.
    native_tables = sorted(set(lh.STAGE_TABLES) & set(lh.native_table_names(lake)))
    full_cutover = set(native_tables) == set(lh.STAGE_TABLES)
    typed = lh.refresh_typed_projections(lake, db_path=db)
    views = lh.refresh_lake_duckdb(lake, db_path=None)
    if progress:
        print(
            f"[migrate] projections+views ready (typed={list(typed)} views={len(views)}) "
            f"elapsed={round(time.perf_counter() - t0, 1)}s",
            flush=True,
        )

    verification: dict[str, Any] = {}
    verify_errors: list[dict[str, str]] = []
    if verify:
        if progress:
            print("[migrate] verifying native row counts against SQLite...", flush=True)
        # Reuse the SQLite counts already taken while exporting each table;
        # COUNT(*) on four 390k-row multi-GB SQLite tables is an expensive full
        # B-tree scan and must not be repeated during verification.
        sqlite_counts = {
            str(r["table"]): r.get("sqlite_rows")
            for r in table_reports
            if r.get("sqlite_rows") is not None
        }
        for table in selected:
            if table in sqlite_counts:
                sqlite_rows = sqlite_counts[table]
            else:
                sqlite_rows = _sqlite_row_count(db, table) if _sqlite_exists(db, table) else None
            try:
                row = lh.query_lake_one(None, lake, f'SELECT COUNT(*) AS n FROM "{table}"')
                lake_rows = int(row["n"] if row is not None else 0)
            except Exception as exc:  # noqa: BLE001
                verify_errors.append({"table": table, "error": f"{type(exc).__name__}: {exc}"})
                continue
            # sqlite_rows == 0 while the native base has rows is expected when a
            # table was written directly by a native stage run (SQLite only keeps
            # an empty placeholder schema); any non-zero SQLite count must match.
            ok = sqlite_rows is None or int(sqlite_rows) == 0 or lake_rows == int(sqlite_rows)
            verification[table] = {"sqlite_rows": sqlite_rows, "lake_rows": lake_rows, "ok": ok}
            if not ok:
                verify_errors.append({
                    "table": table,
                    "error": f"row_count_mismatch sqlite={sqlite_rows} lake={lake_rows}",
                })
    if verify_errors:
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "verification_failed",
            "db_path": str(db),
            "lake_dir": str(lake),
            "tables": table_reports,
            "verification": verification,
            "errors": verify_errors,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    if verify and progress:
        print("[migrate] verification passed; switching manifest to native Parquet", flush=True)
    if full_cutover:
        # Once every stage table has a verified native base, stale legacy flat
        # files must not shadow it or keep old manifest paths alive.
        removed_legacy: list[str] = []
        legacy_dir = lake / "tables"
        for table in selected:
            legacy_file = legacy_dir / f"{table}.parquet"
            if legacy_file.exists() and (legacy_dir / table / "base.parquet").exists():
                try:
                    legacy_file.unlink()
                    removed_legacy.append(table)
                except OSError:
                    pass
        lh.update_lake_manifest(lake, db_path=db, native_tables=native_tables)

    dropped: list[str] = []
    sqlite_size_after_drop = sqlite_size_before
    sqlite_size_after_vacuum = sqlite_size_before
    vacuum_ran = False
    if drop_sqlite:
        existing_to_drop = [t for t in selected if _sqlite_exists(db, t)]
        if progress:
            print(f"[migrate] dropping {len(existing_to_drop)} SQLite bulk tables "
                  f"({'schema-unlink+VACUUM fast path' if vacuum else 'DROP TABLE'})...", flush=True)
        lh.close_cached_query_connections(lake)
        use_fast_unlink = bool(vacuum)
        vacuum_skipped_reason: str | None = None
        if use_fast_unlink:
            try:
                free_bytes = int(shutil.disk_usage(db.parent).free)
                if free_bytes < int(sqlite_size_before * 1.15):
                    use_fast_unlink = False
                    vacuum_skipped_reason = "low_disk_space"
                    if progress:
                        print(
                            f"[migrate] WARN low disk space ({free_bytes} bytes free vs "
                            f"{sqlite_size_before} bytes DB); falling back to standard DROP TABLE",
                            flush=True,
                        )
            except OSError:
                pass
        if use_fast_unlink:
            # DROP TABLE on multi-GB blob tables walks every overflow page and took
            # >10 minutes on the 12GB corpus DB.  Unlinking the table/index entries
            # from sqlite_master leaves their pages unreferenced (integrity_check
            # reports only harmless 'never used' pages) and the following VACUUM
            # rebuilds a clean DB from live tables only, never touching those pages.
            con = sqlite3.connect(str(db), timeout=60.0, isolation_level=None)
            try:
                con.execute("PRAGMA busy_timeout=60000")
                con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                if existing_to_drop:
                    qs = ",".join("?" for _ in existing_to_drop)
                    con.execute("PRAGMA writable_schema=ON")
                    try:
                        con.execute(
                            f"DELETE FROM sqlite_master WHERE name IN ({qs}) "
                            f"OR (tbl_name IN ({qs}) AND type IN ('index','trigger','view'))",
                            existing_to_drop + existing_to_drop,
                        )
                        try:
                            con.execute(f"DELETE FROM sqlite_sequence WHERE name IN ({qs})", existing_to_drop)
                        except sqlite3.DatabaseError:
                            pass
                        try:
                            con.execute(f"DELETE FROM sqlite_stat1 WHERE tbl IN ({qs})", existing_to_drop)
                        except sqlite3.DatabaseError:
                            pass
                    finally:
                        con.execute("PRAGMA writable_schema=RESET")
                    dropped = list(existing_to_drop)
            finally:
                con.close()
            sqlite_size_after_drop = int(db.stat().st_size)
            if progress:
                print(f"[migrate] schema entries unlinked ({sqlite_size_after_drop} bytes before VACUUM)", flush=True)
            print("[migrate] VACUUM SQLite to rebuild a compact control-plane DB...", flush=True) if progress else None
            con = sqlite3.connect(str(db), timeout=300.0, isolation_level=None)
            try:
                con.execute("PRAGMA busy_timeout=300000")
                con.execute("VACUUM")
                con.execute("PRAGMA optimize")
                vacuum_ran = True
            finally:
                con.close()
            sqlite_size_after_vacuum = int(db.stat().st_size)
        else:
            con = sqlite3.connect(str(db), timeout=60.0, isolation_level=None)
            try:
                con.execute("PRAGMA busy_timeout=60000")
                con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                for table in existing_to_drop:
                    con.execute(f'DROP TABLE IF EXISTS "{table}"')
                    dropped.append(table)
                # The tables are intentionally left absent; init_db() recreates only
                # their empty schema if a legacy helper still asks for it, without data.
            finally:
                con.close()
            sqlite_size_after_drop = int(db.stat().st_size)
            if progress:
                print(f"[migrate] tables dropped ({sqlite_size_after_drop} bytes); vacuum={bool(vacuum)}", flush=True)

    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "migrated" if full_cutover else "partial_kept_sqlite",
        "db_path": str(db),
        "lake_dir": str(lake),
        "native_stage_tables": native_tables,
        "tables": table_reports,
        "typed_projections": typed,
        "duckdb_views": views,
        "verification": verification,
        "sqlite_dropped_tables": dropped,
        "sqlite_drop_sqlite": bool(drop_sqlite),
        "sqlite_vacuum": bool(vacuum_ran),
        "sqlite_vacuum_skipped_reason": locals().get("vacuum_skipped_reason"),
        "sqlite_size_bytes_before": sqlite_size_before,
        "sqlite_size_bytes_after_drop": sqlite_size_after_drop,
        "sqlite_size_bytes_after_vacuum": sqlite_size_after_vacuum,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "generated_utc": lh.utc_now(),
    }
    report_path = lake / "migration_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_rep = report_path.with_suffix(".json.tmp")
    tmp_rep.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_rep, report_path)
    return report


def verify_migration(db_path: str | Path, lake_dir: str | Path) -> dict[str, Any]:
    """Verify native lake tables, projections and views without modifying anything."""
    db = Path(db_path).resolve()
    lake = Path(lake_dir).resolve()
    result: dict[str, Any] = {
        "db_path": str(db),
        "lake_dir": str(lake),
        "stage_storage": lh.read_lake_manifest(lake).get("stage_storage"),
        "native_lake_valid": lh.native_lake_valid(lake),
        "tables": {},
        "ok": True,
    }
    for table in lh.STAGE_TABLES:
        meta = lh.read_table_meta(lake, table)
        if not meta:
            continue
        try:
            row = lh.query_lake_one(None, lake, f'SELECT COUNT(*) AS n FROM "{table}"')
            lake_rows = int(row["n"] if row is not None else 0)
        except Exception as exc:  # noqa: BLE001
            result["tables"][table] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            result["ok"] = False
            continue
        sqlite_exists = _sqlite_exists(db, table)
        sqlite_rows = _sqlite_row_count(db, table) if sqlite_exists else None
        ok = sqlite_rows is None or int(sqlite_rows) == 0 or lake_rows == int(sqlite_rows)
        if not ok:
            result["ok"] = False
        result["tables"][table] = {
            "ok": ok, "lake_rows": lake_rows, "sqlite_rows": sqlite_rows,
            "bytes": int((lh.table_dir(lake, table) / "base.parquet").stat().st_size),
            "parts": len(meta.get("parts") or []),
        }
    return result