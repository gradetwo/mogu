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
            wal_info = {"wal_size": int(ws.st_size), "wal_mtime_ns": int(ws.st_mtime_ns)}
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


def _export_with_duckdb(db_path: Path, out_path: Path, table: str, *, timeout_sec: float = 3600.0) -> None:
    """Fast path: let DuckDB's sqlite scanner stream the table straight into Parquet."""
    import duckdb

    con = duckdb.connect()
    try:
        try:
            con.execute("LOAD sqlite")
        except Exception:
            con.execute("INSTALL sqlite")
            con.execute("LOAD sqlite")
        # DuckDB rejects unbound parameters in COPY paths/table functions; values are
        # internal table/path names escaped as SQL string literals.
        con.execute(
            f"COPY (SELECT * FROM sqlite_scan({_sql_literal(str(db_path))}, {_sql_literal(table)})) "
            f"TO {_sql_literal(str(out_path))} (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
    finally:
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
    con = duckdb.connect(str(db_file))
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


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def export_sqlite_to_parquet(
    db_path: str | Path,
    lake_dir: str | Path,
    *,
    tables: Iterable[str] | None = None,
    overwrite: bool = True,
    engine: str = "auto",
    quiet: bool = True,
) -> dict[str, Any]:
    """Export SQLite tables to ``<lake_dir>/tables/*.parquet`` and build DuckDB views.

    Returns a summary dict which is also persisted as ``<lake_dir>/manifest.json``.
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
    if tables is None:
        selected = [t for t in DEFAULT_TABLES if t in set(existing)]
    else:
        requested = [str(t) for t in tables]
        missing = [t for t in requested if t not in existing]
        if missing:
            raise ValueError(f"Unknown SQLite table(s): {missing}")
        selected = requested

    used_engine = engine
    if engine == "auto":
        used_engine = "auto"
    elif engine == "pyarrow":
        used_engine = "sqlite3:pyarrow"
    else:
        used_engine = "duckdb:sqlite_scan"

    table_meta: dict[str, Any] = {}
    total_rows = 0
    total_bytes = 0
    errors: dict[str, str] = {}
    exported: list[str] = []
    engines_used: dict[str, int] = {}

    for table in selected:
        out_path = table_parquet_path(lake, table)
        tmp_path = out_path.with_suffix(".parquet.tmp")
        if tmp_path.exists():
            tmp_path.unlink()
        t_table = time.perf_counter()
        row_count = 0
        table_engine = used_engine
        if used_engine == "auto":
            # Benchmark on the 10GB corpus: DuckDB sqlite_scan is fastest for tiny
            # tables, while a sequential sqlite3 cursor -> PyArrow writer is ~10x
            # faster for 390k-row tables.  Both feed the same DuckDB view layer.
            n_est = _sqlite_row_count(db, table)
            table_engine = "duckdb:sqlite_scan" if n_est < 5000 else "sqlite3:pyarrow"
        try:
            if overwrite or not out_path.exists():
                if table_engine == "duckdb:sqlite_scan":
                    try:
                        _export_with_duckdb(db, tmp_path, table)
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
            engines_used[table_engine] = engines_used.get(table_engine, 0) + 1
            # Count rows via DuckDB when available (fast metadata + footer), else pyarrow.
            try:
                import duckdb

                con = duckdb.connect()
                try:
                    row_count = int(con.execute(
                        f"SELECT COUNT(*) FROM read_parquet({_sql_literal(str(out_path))})"
                    ).fetchone()[0])
                finally:
                    con.close()
            except Exception:
                import pyarrow.parquet as pq

                row_count = int(pq.ParquetFile(str(out_path)).metadata.num_rows)
            size = int(out_path.stat().st_size)
            total_rows += row_count
            total_bytes += size
            exported.append(table)
            table_meta[table] = {
                "parquet": str(out_path),
                "rows": row_count,
                "bytes": size,
                "engine": table_engine,
                "columns": _table_columns(db, table),
                "elapsed_sec": round(time.perf_counter() - t_table, 3),
            }
            if not quiet:
                print(f"[lake] {table}: {row_count} rows, {size / 1e6:.2f} MB, {table_meta[table]['elapsed_sec']}s", flush=True)
        except Exception as exc:  # noqa: BLE001
            if tmp_path.exists():
                tmp_path.unlink()
            errors[table] = f"{type(exc).__name__}: {exc}"
            if not quiet:
                print(f"[lake] FAILED {table}: {errors[table]}", flush=True)

    db_file = duckdb_path(lake)
    views: list[str] = []
    view_error: str | None = None
    try:
        views = _register_duckdb_views(db_file, lake, exported)
    except Exception as exc:  # noqa: BLE001
        view_error = f"{type(exc).__name__}: {exc}"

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
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "source_fingerprint": sqlite_fingerprint(db),
        "table_count": len(exported),
        "total_rows": total_rows,
        "total_bytes": total_bytes,
        "tables": table_meta,
        "duckdb_views": views,
        "errors": errors,
    }
    if view_error:
        summary["view_error"] = view_error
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
    db_for_freshness = db_path if db_path is not None else m.get("db_path")
    fresh = lake_is_fresh(lake, db_for_freshness) if db_for_freshness else False
    return {
        "schema_version": SCHEMA_VERSION,
        "lake_dir": str(lake),
        "duckdb_path": str(duckdb_path(lake)),
        "exists": bool(tables) and (lake / "lake.duckdb").exists(),
        "manifest_utc": m.get("generated_utc"),
        "engine": m.get("engine"),
        "source_fingerprint": m.get("source_fingerprint"),
        "fresh": fresh,
        "table_count": len(tables),
        "total_rows": total_rows,
        "total_bytes": total_bytes,
        "tables": tables,
        "duckdb_views": m.get("duckdb_views") or [],
    }


def connect_duckdb(lake_dir: str | Path, *, read_only: bool = True):
    """Open the persistent DuckDB analytics database for ad-hoc SQL queries."""
    import duckdb

    p = duckdb_path(lake_dir)
    if p.exists():
        con = duckdb.connect(str(p), read_only=read_only)
        return con
    # Rebuild an ephemeral connection from Parquet files if lake.duckdb is missing.
    lake = Path(lake_dir)
    con = duckdb.connect()
    for parquet in sorted((lake / "tables").glob("*.parquet")):
        con.execute(
            f"CREATE OR REPLACE VIEW {_quote_ident(parquet.stem)} AS "
            f"SELECT * FROM read_parquet({_sql_literal(str(parquet.resolve()))})"
        )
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