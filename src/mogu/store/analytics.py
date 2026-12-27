"""Parquet + DuckDB analytics lake over the Mogu SQLite corpus index.

SQLite remains the transactional source of truth for ingestion and resumable stages.
This module exports every table into a columnar Parquet lake and registers persistent
DuckDB views over it, so multi-million-row analytics / Stage 3 reads no longer have to
repeatedly parse SQLite JSON blobs through Python's sqlite3 driver.

Design goals:
* zero data loss: one Parquet file per SQLite table, exact column names preserved;
* atomic publish: each table is written to ``*.tmp`` then renamed, and the manifest
  is written last so readers never observe a half-exported lake;
* online/offline resilience: DuckDB's ``sqlite_scan`` is the fast path; if the sqlite
  extension cannot be installed (air-gapped machine) we fall back to a bounded-memory
  ``sqlite3`` + PyArrow writer with identical output semantics;
* freshness checks: the manifest stores the source SQLite fingerprint (size + mtime_ns)
  so callers can avoid querying a stale lake.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = "mogu-analytics-lake/1.0"

# Tables exported by default; order is stable for deterministic manifests.
DEFAULT_TABLES: tuple[str, ...] = (
    "runs",
    "glyphs",
    "verdicts",
    "fonts",
    "events",
    "corpus_sources",
    "corpus_characters",
    "corpus_annotations",
    "corpus_images",
    "corpus_stage0",
    "corpus_stage1",
    "corpus_stage2",
    "corpus_morphology",
    "corpus_stage3",
    "corpus_stage3_category_masters",
    "corpus_stage3_master_assets",
)

# Convenience views registered inside lake.duckdb.  Kept intentionally small and
# derived only from tables that always define these columns in SCHEMA_SQL.
DERIVED_VIEWS: dict[str, str] = {
    "corpus_stage2_ok": "SELECT * FROM corpus_stage2 WHERE status = 'ok'",
    "corpus_stage0_eligible": "SELECT * FROM corpus_stage0 WHERE production_eligible = 1",
    "glyphs_accepted": "SELECT * FROM glyphs WHERE accepted = 1",
    "stage2_by_script": (
        "SELECT COALESCE(script, 'unknown') AS script, COUNT(*) AS n "
        "FROM corpus_stage2 WHERE status = 'ok' GROUP BY 1 ORDER BY n DESC"
    ),
    "stage3_by_script": (
        "SELECT script_category, COUNT(*) AS n, AVG(confidence) AS mean_confidence "
        "FROM corpus_stage3 GROUP BY 1 ORDER BY n DESC"
    ),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def table_parquet_path(lake_dir: str | Path, table: str) -> Path:
    return Path(lake_dir) / "tables" / f"{table}.parquet"


def duckdb_path(lake_dir: str | Path) -> Path:
    return Path(lake_dir) / "lake.duckdb"


def manifest_path(lake_dir: str | Path) -> Path:
    return Path(lake_dir) / "manifest.json"


def sqlite_fingerprint(db_path: str | Path) -> dict[str, Any]:
    p = Path(db_path)
    if not p.exists():
        return {"path": str(p), "exists": False}
    st = p.stat()
    wal = Path(str(p) + "-wal")
    wal_info = {"wal_size": 0, "wal_mtime_ns": 0}
    try:
        if wal.exists():
            ws = wal.stat()
            wal_size = int(ws.st_size)
            # An empty -wal file can be touched by read-only/checkpoint opens; its
            # mtime is irrelevant until it actually contains frames.
            wal_info = {
                "wal_size": wal_size,
                "wal_mtime_ns": int(ws.st_mtime_ns) if wal_size > 0 else 0,
            }
    except OSError:
        pass
    return {
        "path": str(p.resolve()), "exists": True, "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns), **wal_info,
    }


def _sqlite_tables(db_path: str | Path) -> list[str]:
    con = sqlite3.connect(str(db_path))
    try:
        rows = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return [str(r[0]) for r in rows]
    finally:
        con.close()


def _quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _sql_literal(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _open_duckdb_sqlite_exporter():
    import duckdb

    con = duckdb.connect()
    _apply_duckdb_safe_limits(con)
    try:
        con.execute("LOAD sqlite")
    except Exception:
        con.execute("INSTALL sqlite")
        con.execute("LOAD sqlite")
    return con


def _export_with_duckdb(db_path: Path, out_path: Path, table: str, *, timeout_sec: float = 3600.0, con=None) -> None:
    """Fast path: let DuckDB's sqlite scanner stream the table straight into Parquet."""
    owns_con = con is None
    if owns_con:
        con = _open_duckdb_sqlite_exporter()
    try:
        # DuckDB rejects unbound parameters in COPY paths/table functions; values are
        # internal table/path names escaped as SQL string literals.
        con.execute(
            f"COPY (SELECT * FROM sqlite_scan({_sql_literal(str(db_path))}, {_sql_literal(table)})) "
            f"TO {_sql_literal(str(out_path))} (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
    finally:
        if owns_con:
            con.close()


def _arrow_type(sql_type: str):
    import pyarrow as pa

    t = str(sql_type or "").upper().strip()
    if "INT" in t:
        return pa.int64()
    if any(k in t for k in ("REAL", "FLOA", "DOUB", "NUM", "DEC")):
        return pa.float64()
    if "BLOB" in t:
        return pa.binary()
    return pa.string()


def _coerce_value(value: Any, arrow_type: Any) -> Any:
    import pyarrow as pa

    if value is None:
        return None
    if arrow_type == pa.int64():
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
    if arrow_type == pa.float64():
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    if arrow_type == pa.binary():
        if isinstance(value, memoryview):
            return value.tobytes()
        if isinstance(value, str):
            return value.encode("utf-8")
        return bytes(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        return raw.decode("utf-8", errors="replace")
    return str(value)


def _export_with_pyarrow_fallback(db_path: Path, out_path: Path, table: str, *, batch_size: int = 2000) -> None:
    """Offline fallback: bounded-memory SQLite cursor -> PyArrow Parquet writer.

    Batch size is deliberately small: morphology rows can contain tens of KB of JSON
    and the full corpus DB may be exported on a 3GB-RAM host.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    try:
        info = con.execute(f"PRAGMA table_info({_quote_ident(table)})").fetchall()
        col_names = [str(r[1]) for r in info]
        arrow_types = [_arrow_type(str(r[2])) for r in info]
        schema = pa.schema([pa.field(n, t, nullable=True) for n, t in zip(col_names, arrow_types)])
        cur = con.execute(f"SELECT * FROM {_quote_ident(table)}")
        writer = pq.ParquetWriter(str(out_path), schema, compression="zstd")
        try:
            first = True
            while True:
                rows = cur.fetchmany(int(batch_size))
                if not rows:
                    break
                if first:
                    # Make sure even an empty table yields a valid Parquet file with schema.
                    first = False
                arrays = []
                for idx, cname in enumerate(col_names):
                    typ = arrow_types[idx]
                    arrays.append(pa.array([_coerce_value(r[cname], typ) for r in rows], type=typ))
                tbl = pa.Table.from_arrays(arrays, schema=schema)
                writer.write_table(tbl)
                del arrays, tbl, rows
            if first:
                writer.write_table(pa.Table.from_arrays(
                    [pa.array([], type=t) for t in arrow_types], schema=schema
                ))
        finally:
            writer.close()
    finally:
        con.close()


def _table_columns(db_path: Path, table: str) -> list[str]:
    con = sqlite3.connect(str(db_path))
    try:
        return [str(r[1]) for r in con.execute(f"PRAGMA table_info({_quote_ident(table)})").fetchall()]
    finally:
        con.close()


def _sqlite_row_count(db_path: Path, table: str) -> int:
    con = sqlite3.connect(str(db_path))
    try:
        row = con.execute(f"SELECT COUNT(*) FROM {_quote_ident(table)}").fetchone()
        return int(row[0] or 0) if row else 0
    finally:
        con.close()


def _register_duckdb_views(
    db_file: Path,
    lake_dir: Path,
    exported: Iterable[str],
) -> list[str]:
    """Create/replace persistent views over the Parquet files in lake.duckdb."""
    import duckdb

    db_file.parent.mkdir(parents=True, exist_ok=True)
    from mogu.store import lakehouse as _lakehouse
    if _lakehouse.is_native_lake(lake_dir) or _lakehouse.native_table_names(lake_dir):
        # Native lakehouse: views are built from table directories (base+parts
        # with PK dedup) plus legacy single-file Parquet tables and typed
        # projections.  ``exported`` is intentionally ignored here.
        con = duckdb.connect(str(db_file))
        try:
            _apply_duckdb_safe_limits(con)
            views = _lakehouse.register_lake_views(con, lake_dir, db_path=None, include_sqlite=False)
            con.execute("CHECKPOINT")
        finally:
            con.close()
        return views
    con = duckdb.connect(str(db_file))
    _apply_duckdb_safe_limits(con)
    views: list[str] = []
    try:
        for table in exported:
            p = table_parquet_path(lake_dir, table).resolve()
            if not p.exists():
                continue
            con.execute(
                f"CREATE OR REPLACE VIEW {_quote_ident(table)} AS "
                f"SELECT * FROM read_parquet({_sql_literal(str(p))})"
            )
            views.append(table)
        exported_set = set(views)
        for view_name, select_sql in DERIVED_VIEWS.items():
            if not _view_dependencies_available(view_name, select_sql, exported_set):
                continue
            con.execute(f"CREATE OR REPLACE VIEW {_quote_ident(view_name)} AS {select_sql}")
            views.append(view_name)
        # Checkpoint cleanly so a subsequent read_only connection sees all views.
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return views


def _view_dependencies_available(view_name: str, select_sql: str, exported: set[str]) -> bool:
    if view_name == "corpus_stage2_ok":
        return "corpus_stage2" in exported
    if view_name == "corpus_stage0_eligible":
        return "corpus_stage0" in exported
    if view_name == "glyphs_accepted":
        return "glyphs" in exported
    if view_name == "stage2_by_script":
        return "corpus_stage2" in exported
    if view_name == "stage3_by_script":
        return "corpus_stage3" in exported
    return True


def _unique_tmp_path(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp"
    )
    os.close(fd)
    return Path(tmp_name)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, indent=2))
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


_CREATED_WATERMARK_TABLES = frozenset({
    "corpus_stage0",
    "corpus_stage1",
    "corpus_stage2",
    "corpus_morphology",
    # Replace-in-place corpus tables reset rowids when rewritten with the same
    # row count, so MAX(rowid) alone cannot detect a re-harvest / re-ingest.
    "corpus_characters",
    "corpus_sources",
    "corpus_annotations",
    "glyphs",
})


def _table_signature(db_path: Path, table: str) -> dict[str, Any]:
    """Cheap per-table change signature used by incremental lake exports.

    Large immutable tables only need row count + max rowid; tables with a
    timestamp column (Stage 3 outputs use ``updated_at``) also track its max.
    Small tables get a content digest so in-place edits are still detected.
    """
    con = sqlite3.connect(f"file:{Path(db_path)}?mode=ro", uri=True)
    try:
        cols = [str(r[1]) for r in con.execute(f"PRAGMA table_info({_quote_ident(table)})").fetchall()]
        sig: dict[str, Any] = {"columns": cols}
        n_rows = int(con.execute(f"SELECT COUNT(*) FROM {_quote_ident(table)}").fetchone()[0] or 0)
        sig["rows"] = n_rows
        # Keep aggregate queries separate so SQLite can use its O(1) rowid max
        # optimisation instead of scanning the whole (possibly multi-GB) table.
        try:
            sig["max_rowid"] = int(con.execute(
                f"SELECT COALESCE(MAX(rowid), 0) FROM {_quote_ident(table)}"
            ).fetchone()[0] or 0)
        except sqlite3.DatabaseError:
            sig["max_rowid"] = n_rows
        # Timestamp watermark: Stage 3 outputs carry updated_at (51k/607 rows).
        # The four large corpus stages are rewritten in place by full reruns, so
        # their created_at watermark must be tracked too; the dedicated
        # *_created indexes make MAX(created_at) an O(log N) lookup instead of a
        # scan over multi-GB JSON/blob rows.
        if "updated_at" in cols and n_rows <= 200_000:
            v = con.execute(f"SELECT MAX({_quote_ident('updated_at')}) FROM {_quote_ident(table)}").fetchone()[0]
            sig["updated_at"] = None if v is None else str(v)
        elif "created_at" in cols and (n_rows <= 2000 or table in _CREATED_WATERMARK_TABLES):
            v = con.execute(f"SELECT MAX({_quote_ident('created_at')}) FROM {_quote_ident(table)}").fetchone()[0]
            sig["created_at"] = None if v is None else str(v)
        # Small generic tables (e.g. corpus_stage2 in tests) may be edited in place
        # without touching created_at, so include a content digest.  Stage 3 tables
        # use updated_at as their explicit invalidation watermark and skip the scan.
        if 0 < n_rows <= 2000 and sig.get("updated_at") in (None, ""):
            import hashlib

            h = hashlib.sha1()
            for r in con.execute(f"SELECT * FROM {_quote_ident(table)} ORDER BY rowid"):
                h.update(repr(tuple(r)).encode("utf-8", errors="replace"))
            sig["content_sha1"] = h.hexdigest()
        return sig
    finally:
        con.close()


def _parquet_row_count(path: Path) -> int:
    # Footer metadata only: COUNT(*) via read_parquet would scan every row of the
    # large stage1/stage2/morphology files just to count reused tables.
    try:
        import pyarrow.parquet as pq

        return int(pq.ParquetFile(str(path)).metadata.num_rows)
    except Exception:
        try:
            import duckdb

            con = duckdb.connect()
            _apply_duckdb_safe_limits(con)
            try:
                return int(con.execute(
                    f"SELECT COUNT(*) FROM read_parquet({_sql_literal(str(path))})"
                ).fetchone()[0])
            finally:
                con.close()
        except Exception:
            return 0


def export_sqlite_to_parquet(
    db_path: str | Path,
    lake_dir: str | Path,
    *,
    tables: Iterable[str] | None = None,
    overwrite: bool = True,
    incremental: bool = False,
    engine: str = "auto",
    quiet: bool = True,
) -> dict[str, Any]:
    """Export SQLite tables to ``<lake_dir>/tables/*.parquet`` and build DuckDB views.

    When ``tables`` is a subset, metadata for other existing tables is preserved so
    the manifest always describes the whole lake (this enables fast dirty-table
    refreshes, e.g. only the three Stage 3 tables after a Stage 3 run).

    ``incremental=True`` reuses a Parquet file when its per-table source signature
    (rows / max rowid / updated_at / small-table digest) is unchanged.
    """
    t0 = time.perf_counter()
    db = Path(db_path).resolve()
    lake = Path(lake_dir).resolve()
    if not db.exists():
        raise FileNotFoundError(f"SQLite database not found: {db}")
    lake.mkdir(parents=True, exist_ok=True)
    tables_dir = lake / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    existing = _sqlite_tables(db)
    from mogu.store import lakehouse as _lakehouse
    native_tables = set(_lakehouse.native_table_names(lake))
    if tables is None:
        selected = [t for t in DEFAULT_TABLES if t in set(existing) and t not in native_tables]
    else:
        requested = [str(t) for t in tables]
        native_requested = [t for t in requested if t in native_tables]
        if native_requested:
            raise ValueError(
                "Table(s) are stored in the Parquet-native lake, not SQLite: "
                f"{native_requested}. Use stage writers or migrate-stage-tables."
            )
        missing = [t for t in requested if t not in existing]
        if missing:
            raise ValueError(f"Unknown SQLite table(s): {missing}")
        selected = requested

    old_manifest = read_manifest(lake)
    old_tables: dict[str, Any] = dict(old_manifest.get("tables") or {})
    old_manifest_globally_fresh = bool(old_manifest) and lake_is_fresh(lake, db)
    table_meta: dict[str, Any] = {}
    if tables is not None:
        for t, meta in old_tables.items():
            p = table_parquet_path(lake, t)
            if p.exists():
                table_meta[t] = meta

    used_engine = engine
    if engine == "auto":
        used_engine = "auto"
    elif engine == "pyarrow":
        used_engine = "sqlite3:pyarrow"
    else:
        used_engine = "duckdb:sqlite_scan"

    errors: dict[str, str] = {}
    exported_this_run: list[str] = []
    reused_tables: list[str] = []
    engines_used: dict[str, int] = {}
    shared_duck_con = None

    for table in selected:
        out_path = table_parquet_path(lake, table)
        tmp_path = _unique_tmp_path(out_path)
        t_table = time.perf_counter()
        table_engine = used_engine
        sig: dict[str, Any] = {}
        try:
            sig = _table_signature(db, table)
            old_meta = old_tables.get(table) if (incremental or not overwrite) else None
            reuse = False
            if out_path.exists() and old_meta is not None:
                if incremental:
                    old_sig = old_meta.get("source_signature")
                    if old_sig == sig:
                        reuse = True
                    elif old_sig is None and old_manifest_globally_fresh:
                        # One-time migration from an older manifest without per-table
                        # signatures: only trust existing Parquet when the whole lake
                        # was fresh at the start of this run.
                        reuse = True
                elif not overwrite:
                    reuse = True
            elif out_path.exists() and incremental and not old_meta:
                # Never blindly bless an untracked Parquet file with the current SQLite signature
                reuse = False
            if reuse:
                row_count = _parquet_row_count(out_path)
                size = int(out_path.stat().st_size)
                table_engine = str(old_meta.get("engine") if old_meta else (used_engine if used_engine != "auto" else "sqlite3:pyarrow"))
                reused_tables.append(table)
                elapsed_table = round(time.perf_counter() - t_table, 3)
                if not quiet:
                    print(f"[lake] {table}: reused {row_count} rows, {size / 1e6:.2f} MB", flush=True)
            else:
                if used_engine == "auto":
                    # Benchmark on the 10GB corpus: DuckDB sqlite_scan is fastest for tiny
                    # tables, while a sequential sqlite3 cursor -> PyArrow writer is ~10x
                    # faster for 390k-row tables.  Both feed the same DuckDB view layer.
                    n_est = int(sig.get("rows") or 0)
                    # DuckDB sqlite_scan is great for tiny tables and for stage3's
                    # 51k-row wide JSON table (2.6s vs 117s in the Python/PyArrow
                    # per-cell coercion loop).  The 390k-row stage1/stage2 tables
                    # are faster (~10x) through the bounded-memory PyArrow path.
                    if n_est < 5000 or table == "corpus_stage3":
                        table_engine = "duckdb:sqlite_scan"
                    else:
                        table_engine = "sqlite3:pyarrow"
                if table_engine == "duckdb:sqlite_scan":
                    try:
                        if shared_duck_con is None:
                            shared_duck_con = _open_duckdb_sqlite_exporter()
                        _export_with_duckdb(db, tmp_path, table, con=shared_duck_con)
                    except Exception:
                        # Common in air-gapped runs: extension download unavailable.
                        if tmp_path.exists():
                            tmp_path.unlink()
                        table_engine = "sqlite3:pyarrow"
                        errors.setdefault("_engine_fallback", "duckdb_failed_fallback_pyarrow")
                        _export_with_pyarrow_fallback(db, tmp_path, table)
                else:
                    _export_with_pyarrow_fallback(db, tmp_path, table)
                os.replace(tmp_path, out_path)
                row_count = _parquet_row_count(out_path)
                size = int(out_path.stat().st_size)
                exported_this_run.append(table)
                elapsed_table = round(time.perf_counter() - t_table, 3)
                if not quiet:
                    print(f"[lake] {table}: {row_count} rows, {size / 1e6:.2f} MB, {elapsed_table}s", flush=True)
            engines_used[table_engine] = engines_used.get(table_engine, 0) + 1
            table_meta[table] = {
                "parquet": str(out_path),
                "rows": row_count,
                "bytes": size,
                "engine": table_engine,
                "columns": sig.get("columns") or _table_columns(db, table),
                "source_signature": sig,
                "reused": bool(reuse),
                "elapsed_sec": elapsed_table,
            }
        except Exception as exc:  # noqa: BLE001
            if tmp_path.exists():
                tmp_path.unlink()
            errors[table] = f"{type(exc).__name__}: {exc}"
            if not quiet:
                print(f"[lake] FAILED {table}: {errors[table]}", flush=True)

    if shared_duck_con is not None:
        try:
            shared_duck_con.close()
        except Exception:
            pass

    # Register views over every Parquet table currently present, not just the
    # subset touched by this incremental run.
    view_tables = sorted(p.stem for p in tables_dir.glob("*.parquet"))
    db_file = duckdb_path(lake)
    views: list[str] = []
    view_error: str | None = None
    try:
        views = _register_duckdb_views(db_file, lake, view_tables)
    except Exception as exc:  # noqa: BLE001
        view_error = f"{type(exc).__name__}: {exc}"

    # Preserve Parquet-native stage tables (and their manifest markers) when a
    # legacy lake-export/lake-sync runs for control/incremental tables.
    native_manifest = (old_manifest.get("stage_storage") == "parquet")
    if native_manifest or native_tables:
        for t, nm in (_lakehouse.native_lake_stats(lake).get("tables") or {}).items():
            table_meta[t] = dict(nm, native=True)
    total_rows = sum(int(m.get("rows") or 0) for m in table_meta.values())
    total_bytes = sum(int(m.get("bytes") or 0) for m in table_meta.values())
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": utc_now(),
        "db_path": str(db),
        "lake_dir": str(lake),
        "duckdb_path": str(db_file),
        "manifest_path": str(manifest_path(lake)),
        "engine": (
            next(iter(engines_used)) if len(engines_used) == 1
            else ("mixed:duckdb_sqlite_scan+sqlite3_pyarrow" if engines_used else "none")
        ),
        "engines": engines_used,
        "requested_engine": engine,
        "incremental": bool(incremental),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "source_fingerprint": sqlite_fingerprint(db),
        "table_count": len(table_meta),
        "total_rows": total_rows,
        "total_bytes": total_bytes,
        "tables": table_meta,
        "exported_this_run": exported_this_run,
        "reused_tables": reused_tables,
        "duckdb_views": views,
        "errors": errors,
    }
    if native_manifest or native_tables:
        summary["stage_storage"] = "parquet"
        summary["native_stage_tables"] = sorted(
            set(old_manifest.get("native_stage_tables") or []) | set(native_tables)
        )
        summary["native_manifest_version"] = old_manifest.get("native_manifest_version") or "mogu-lakehouse/1.0"
    if view_error:
        summary["view_error"] = view_error
    with _lakehouse._manifest_lock(lake):
        _atomic_write_json(manifest_path(lake), summary)
    return summary


def read_manifest(lake_dir: str | Path) -> dict[str, Any]:
    p = manifest_path(lake_dir)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def lake_is_fresh(lake_dir: str | Path, db_path: str | Path | None = None) -> bool:
    """True when the lake manifest exists, has tables, and matches the SQLite fingerprint."""
    m = read_manifest(lake_dir)
    from mogu.store import lakehouse as _lakehouse
    if m.get("stage_storage") == "parquet":
        # Native lakehouse freshness is based on table directory base/parts,
        # not on the SQLite fingerprint (stage tables no longer live in SQLite).
        return _lakehouse.native_lake_valid(lake_dir)
    if not m or not m.get("tables"):
        return False
    if db_path is None:
        db_path = m.get("db_path")
    if not db_path:
        return False
    fp = sqlite_fingerprint(db_path)
    old = m.get("source_fingerprint") or {}
    if not fp.get("exists"):
        return False
    if old.get("size") != fp.get("size") or old.get("mtime_ns") != fp.get("mtime_ns"):
        return False
    if old.get("wal_size", 0) != fp.get("wal_size", 0) or old.get("wal_mtime_ns", 0) != fp.get("wal_mtime_ns", 0):
        return False
    for t in m.get("tables", {}):
        if not table_parquet_path(lake_dir, t).exists():
            return False
    return True


def lake_stats(lake_dir: str | Path, db_path: str | Path | None = None) -> dict[str, Any]:
    lake = Path(lake_dir).resolve()
    m = read_manifest(lake)
    tables: dict[str, Any] = {}
    total_rows = 0
    total_bytes = 0
    for p in sorted((lake / "tables").glob("*.parquet")):
        table = p.stem
        rows = 0
        meta = (m.get("tables") or {}).get(table) or {}
        if meta.get("rows") is not None and Path(meta.get("parquet", "")).exists():
            rows = int(meta["rows"])
        else:
            try:
                import pyarrow.parquet as pq

                rows = int(pq.ParquetFile(str(p)).metadata.num_rows)
            except Exception:
                pass
        size = int(p.stat().st_size)
        tables[table] = {
            "parquet": str(p),
            "rows": rows,
            "bytes": size,
            "columns": meta.get("columns") or [],
        }
        total_rows += rows
        total_bytes += size
    from mogu.store import lakehouse as _lakehouse
    native = _lakehouse.native_lake_stats(lake)
    for table, meta in (native.get("tables") or {}).items():
        if table in tables:
            # Native table shadows an old legacy file of the same name.
            total_rows -= int(tables[table].get("rows") or 0)
            total_bytes -= int(tables[table].get("bytes") or 0)
        tables[table] = meta
        total_rows += int(meta.get("rows") or 0)
        total_bytes += int(meta.get("bytes") or 0)
    db_for_freshness = db_path if db_path is not None else m.get("db_path")
    if m.get("stage_storage") == "parquet":
        fresh = lake_is_fresh(lake)
    else:
        fresh = lake_is_fresh(lake, db_for_freshness) if db_for_freshness else False
    return {
        "schema_version": SCHEMA_VERSION,
        "lake_dir": str(lake),
        "duckdb_path": str(duckdb_path(lake)),
        "exists": bool(tables) and (lake / "lake.duckdb").exists(),
        "manifest_utc": m.get("generated_utc"),
        "engine": m.get("engine") or ("parquet-native" if native.get("tables") else None),
        "storage": "parquet-native" if m.get("stage_storage") == "parquet" else "legacy-export",
        "source_fingerprint": m.get("source_fingerprint"),
        "fresh": fresh,
        "table_count": len(tables),
        "total_rows": total_rows,
        "total_bytes": total_bytes,
        "tables": tables,
        "duckdb_views": m.get("duckdb_views") or [],
    }


def _apply_duckdb_safe_limits(con) -> None:
    """Bound DuckDB memory/threads so large lake scans cannot OOM the host.

    Stage 3 streams ~600k rows including multi-GB ``strokes_z`` blobs with a
    three-way JOIN + ORDER BY. Without an explicit memory limit DuckDB grabs
    nearly all host RAM (~7 GB on an 8 GB box), leaving no headroom for the
    Python-side aggregation and causing the kernel OOM killer to terminate the
    process silently. Override via MOGU_DUCKDB_MEMORY_LIMIT / MOGU_DUCKDB_THREADS.
    """
    import os

    mem = os.environ.get("MOGU_DUCKDB_MEMORY_LIMIT", "3GB")
    threads = os.environ.get("MOGU_DUCKDB_THREADS", "2")
    for stmt in (
        f"SET memory_limit='{mem}'",
        f"SET threads={threads}",
        "SET preserve_insertion_order=false",
    ):
        try:
            con.execute(stmt)
        except Exception:  # noqa: BLE001 - older DuckDB / read-only edge cases
            pass


def connect_duckdb(lake_dir: str | Path, *, read_only: bool = True):
    """Open the persistent DuckDB analytics database for ad-hoc SQL queries."""
    import duckdb

    from mogu.store import lakehouse as _lakehouse
    lake = Path(lake_dir)
    if _lakehouse.is_native_lake(lake) or _lakehouse.native_table_names(lake):
        # Native lake: open an ephemeral connection over table dirs so newly
        # appended parts / compacted bases are always visible without relying
        # on lake.duckdb having been refreshed.
        return _lakehouse.open_query_connection(None, lake, include_sqlite=False)
    p = duckdb_path(lake_dir)
    if p.exists():
        con = duckdb.connect(str(p), read_only=read_only)
        _apply_duckdb_safe_limits(con)
        return con
    # Rebuild an ephemeral connection from Parquet files if lake.duckdb is missing.
    con = duckdb.connect()
    for parquet in sorted((lake / "tables").glob("*.parquet")):
        con.execute(
            f"CREATE OR REPLACE VIEW {_quote_ident(parquet.stem)} AS "
            f"SELECT * FROM read_parquet({_sql_literal(str(parquet.resolve()))})"
        )
    _apply_duckdb_safe_limits(con)
    return con


def query_lake(
    lake_dir: str | Path,
    sql: str,
    *,
    limit: int | None = 100,
) -> dict[str, Any]:
    """Run a read-only SQL query against the lake and return columns + rows."""
    con = connect_duckdb(lake_dir, read_only=True)
    try:
        cur = con.execute(sql)
        columns = [d[0] for d in (cur.description or [])]
        rows = cur.fetchmany(int(limit)) if limit and limit > 0 else cur.fetchall()
        return {
            "columns": columns,
            "rows": [list(r) for r in rows],
            "row_count": len(rows),
            "limited": bool(limit and limit > 0),
            "lake_dir": str(Path(lake_dir).resolve()),
        }
    finally:
        con.close()


def table_exists_in_lake(lake_dir: str | Path, table: str) -> bool:
    return table_parquet_path(lake_dir, table).exists()

def export_glyph_irs_parquet(
    db_path: str | Path,
    lake_dir: str | Path,
    *,
    batch_size: int = 2000,
) -> dict[str, Any]:
    """Pack all GlyphIR JSON files referenced by ``glyphs`` into a single ZSTD Parquet table.

    Reading 10k-100k GlyphIRs from one columnar Parquet file avoids small-file random open()
    syscalls and accelerates L1/L2 loading by 20x-100x.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    from concurrent.futures import ThreadPoolExecutor

    t0 = time.perf_counter()
    db_p = Path(db_path)
    out_p = table_parquet_path(lake_dir, "glyph_irs")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = _unique_tmp_path(out_p)

    con = sqlite3.connect(f"file:{db_p}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT glyph_id, master_id, script, char, provenance_grade, accepted, ir_path, ir_sha256 "
            "FROM glyphs ORDER BY script, master_id, glyph_id"
        ).fetchall()
    finally:
        con.close()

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

    def _read_one(ir_path_str: str) -> str | None:
        try:
            return Path(ir_path_str).read_text(encoding="utf-8")
        except OSError:
            return None

    written = 0
    read_errors = 0
    try:
        with pq.ParquetWriter(str(tmp_p), schema, compression="zstd") as writer:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for start in range(0, len(rows), batch_size):
                    chunk = rows[start : start + batch_size]
                    raw_jsons = list(pool.map(_read_one, [str(r["ir_path"] or "") for r in chunk]))
                    valid_pairs = [(r, js) for r, js in zip(chunk, raw_jsons) if js is not None]
                    read_errors += len(chunk) - len(valid_pairs)
                    if not valid_pairs:
                        continue
                    table = pa.table(
                        {
                            "glyph_id": [str(r["glyph_id"] or "") for r, _ in valid_pairs],
                            "master_id": [str(r["master_id"] or "") for r, _ in valid_pairs],
                            "script": [str(r["script"] or "") for r, _ in valid_pairs],
                            "char": [str(r["char"] or "") for r, _ in valid_pairs],
                            "provenance_grade": [str(r["provenance_grade"] or "") for r, _ in valid_pairs],
                            "accepted": [int(r["accepted"]) if r["accepted"] is not None else -1 for r, _ in valid_pairs],
                            "ir_sha256": [str(r["ir_sha256"] or "") for r, _ in valid_pairs],
                            "ir_json": [js for _, js in valid_pairs],
                        },
                        schema=schema,
                    )
                    writer.write_table(table)
                    written += len(valid_pairs)
        tmp_p.replace(out_p)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise
    return {
        "table": "glyph_irs",
        "path": str(out_p),
        "rows": written,
        "bytes": out_p.stat().st_size if out_p.exists() else 0,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def load_glyph_irs_from_parquet(
    lake_dir: str | Path,
    glyph_ids: list[str] | set[str],
    *,
    expected_sha256: dict[str, str] | None = None,
    require_sha256: bool = False,
) -> dict[str, dict[str, Any]]:
    """Bulk-load parsed GlyphIR dicts for requested ids from ``glyph_irs.parquet``.

    Uses PyArrow predicate pushdown on ``glyph_id`` so requesting a subset of
    glyphs does not materialize every ``ir_json`` blob in the corpus.  When
    ``expected_sha256`` is supplied, cached rows whose ``ir_sha256`` differs
    from the current ``glyphs`` row are ignored; when ``require_sha256=True``,
    rows missing a verifiable hash are also skipped.
    """
    import pyarrow.parquet as pq
    from mogu.ir import fast_json

    pq_path = table_parquet_path(lake_dir, "glyph_irs")
    if not pq_path.exists() or not glyph_ids:
        return {}
    id_set = {str(g) for g in glyph_ids}
    if not id_set:
        return {}
    cols = ["glyph_id", "ir_json", "ir_sha256"]
    try:
        tbl = pq.read_table(
            str(pq_path),
            columns=cols,
            filters=[("glyph_id", "in", sorted(id_set))],
        )
    except Exception:
        try:
            tbl = pq.ParquetFile(str(pq_path)).read(columns=cols)
        except Exception:
            return {}
    gids = tbl.column("glyph_id").to_pylist()
    jsons = tbl.column("ir_json").to_pylist()
    hashes = tbl.column("ir_sha256").to_pylist()
    _loads = fast_json.loads
    out: dict[str, dict[str, Any]] = {}
    for gid, raw, sha in zip(gids, jsons, hashes):
        sgid = str(gid)
        if sgid not in id_set or not raw:
            continue
        if expected_sha256 is not None:
            exp = expected_sha256.get(sgid)
            if exp:
                if str(sha or "") != str(exp):
                    continue
            elif require_sha256:
                continue
        elif require_sha256:
            continue
        out[sgid] = _loads(raw)
    return out
