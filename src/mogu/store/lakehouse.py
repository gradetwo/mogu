"""Parquet-native lakehouse storage for large corpus stage tables.

SQLite remains the transactional control plane (corpus registry, runs, events,
fonts, verdicts, glyph index).  Bulk stage outputs (Stage 0/1/2, morphology,
Stage 3 banks/assets) live in Parquet directories managed here:

``<lake>/tables/<table>/base.parquet``
    Compacted snapshot of the table.
``<lake>/tables/<table>/part-000001.parquet``
    Incremental batch parts; newer parts override older rows with the same
    primary key in the DuckDB view (append-only upsert, batch-friendly).
``<lake>/tables/<table>/meta.json``
    Column list, primary key, batch/part manifest and row counts.
``<lake>/tables/<table>_features|_metrics/base.parquet``
    Derived typed projections (numeric columns extracted from JSON) so
    downstream aggregation never has to parse multi-hundred-MB JSON.

The top-level ``manifest.json`` carries ``stage_storage = "parquet"`` once a
database has been migrated with ``migrate_stage_tables``.  Stages resolve
``stage_store="auto"`` to this lake when the marker is present, otherwise they
keep the legacy SQLite path for backwards compatibility and small unit tests.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # pragma: no cover - non-Windows fallback
    msvcrt = None  # type: ignore[assignment]

SCHEMA_VERSION = "mogu-lakehouse/1.0"
STAGE_TABLES: tuple[str, ...] = (
    "corpus_stage0",
    "corpus_stage1",
    "corpus_stage2",
    "corpus_morphology",
    "corpus_stage3",
    "corpus_stage3_category_masters",
    "corpus_stage3_master_assets",
)
TABLE_PRIMARY_KEYS: dict[str, tuple[str, ...]] = {
    "corpus_stage0": ("record_id",),
    "corpus_stage1": ("record_id",),
    "corpus_stage2": ("record_id",),
    "corpus_morphology": ("record_id",),
    "corpus_stage3": ("script_category", "char"),
    "corpus_stage3_category_masters": ("script_category",),
    "corpus_stage3_master_assets": ("master_key",),
}
DERIVED_PROJECTIONS: dict[str, str] = {
    "corpus_stage1_features": "corpus_stage1",
    "corpus_morphology_metrics": "corpus_morphology",
}
# Replace-only tables are rebuilt wholesale by Stage 3; keeping this explicit
# avoids accidentally appending a second generation of skeleton rows.
REPLACE_TABLES: tuple[str, ...] = (
    "corpus_stage3",
    "corpus_stage3_category_masters",
    "corpus_stage3_master_assets",
)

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


_FILE_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: dict[str, threading.Lock] = {}


def _get_thread_lock(lock_path: Path) -> threading.Lock:
    key = str(lock_path.resolve())
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _FILE_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def _path_lock(lock_path: Path) -> Iterator[None]:
    """Acquire intra-process threading lock and cross-process file lock."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    tlock = _get_thread_lock(lock_path)
    with tlock:
        if fcntl is not None:
            with lock_path.open("a+", encoding="utf-8") as lfh:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
            return
        if msvcrt is not None:
            with lock_path.open("a+b") as lfh:
                lfh.seek(0, os.SEEK_END)
                if lfh.tell() == 0:
                    lfh.write(b"0")
                    lfh.flush()
                lfh.seek(0)
                while True:
                    try:
                        msvcrt.locking(lfh.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        time.sleep(0.02)
                try:
                    yield
                finally:
                    lfh.seek(0)
                    msvcrt.locking(lfh.fileno(), msvcrt.LK_UNLCK, 1)
            return
        yield


@contextlib.contextmanager
def _table_lock(lake_dir: str | Path, table: str) -> Iterator[None]:
    d = table_dir(lake_dir, table)
    with _path_lock(d / ".lock"):
        yield


@contextlib.contextmanager
def _manifest_lock(lake_dir: str | Path) -> Iterator[None]:
    with _path_lock(Path(lake_dir) / ".manifest.lock"):
        yield


def _unique_tmp_path(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    return Path(tmp_name)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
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


def _quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _sql_literal(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def lake_manifest_path(lake_dir: str | Path) -> Path:
    return Path(lake_dir) / "manifest.json"


def table_dir(lake_dir: str | Path, table: str) -> Path:
    return Path(lake_dir) / "tables" / table


def table_meta_path(lake_dir: str | Path, table: str) -> Path:
    return table_dir(lake_dir, table) / "meta.json"


def read_lake_manifest(lake_dir: str | Path) -> dict[str, Any]:
    p = lake_manifest_path(lake_dir)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def is_native_lake(lake_dir: str | Path | None) -> bool:
    if lake_dir is None:
        return False
    m = read_lake_manifest(lake_dir)
    return m.get("stage_storage") == "parquet" and bool(m.get("native_stage_tables"))


def default_lake_dir(db_path: str | Path) -> Path:
    return Path(db_path).resolve().parent / "lake"


def resolve_stage_lake_dir(
    db_path: str | Path,
    lake_dir: str | Path | None = None,
    stage_store: str = "auto",
) -> Path | None:
    """Return the Parquet lake dir when stages should use lakehouse storage."""
    mode = str(stage_store or "auto").lower()
    if mode == "sqlite":
        return None
    cand = Path(lake_dir).resolve() if lake_dir else default_lake_dir(db_path)
    if mode in ("parquet", "lake"):
        return cand
    if mode != "auto":
        raise ValueError(f"Unknown stage_store mode: {stage_store}")
    return cand if is_native_lake(cand) else None


def read_table_meta(lake_dir: str | Path, table: str) -> dict[str, Any]:
    p = table_meta_path(lake_dir, table)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def write_table_meta(lake_dir: str | Path, table: str, meta: dict[str, Any]) -> None:
    _atomic_write_json(table_meta_path(lake_dir, table), meta)
    close_cached_query_connections(lake_dir)


def native_table_names(lake_dir: str | Path | None) -> list[str]:
    if lake_dir is None:
        return []
    root = Path(lake_dir) / "tables"
    if not root.exists():
        return []
    return sorted(
        p.name for p in root.iterdir()
        if p.is_dir() and (p / "meta.json").exists()
    )


def native_lake_valid(lake_dir: str | Path) -> bool:
    lake = Path(lake_dir)
    if not is_native_lake(lake):
        return False
    for table in read_lake_manifest(lake).get("native_stage_tables") or []:
        meta = read_table_meta(lake, table)
        if not meta:
            return False
        d = table_dir(lake, table)
        if not (d / "base.parquet").exists():
            return False
        for part in meta.get("parts") or []:
            if not (d / str(part.get("file"))).exists():
                return False
    return True


def _sqlite_table_schema(db_path: str | Path, table: str) -> list[tuple[str, str]]:
    """Return [(column, sqlite_type)] for a table without recreating dropped SQLite stage tables."""
    p = Path(db_path)
    info: list[Any] = []
    if p.exists():
        con = sqlite3.connect(str(p), timeout=30.0)
        con.execute("PRAGMA busy_timeout=30000;")
        try:
            info = con.execute(f"PRAGMA table_info({_quote_ident(table)})").fetchall()
        finally:
            con.close()
    if not info:
        # Inspect canonical schema in an ephemeral in-memory DB so migrated
        # control-plane SQLite files never get empty stage tables recreated.
        from mogu.store.db import SCHEMA_SQL

        mem = sqlite3.connect(":memory:")
        try:
            mem.executescript(SCHEMA_SQL)
            info = mem.execute(f"PRAGMA table_info({_quote_ident(table)})").fetchall()
        finally:
            mem.close()
    return [(str(r[1]), str(r[2] or "TEXT")) for r in info]


def _arrow_type_for(sql_type: str):
    from mogu.store.analytics import _arrow_type

    return _arrow_type(sql_type)


def _coerce(value: Any, typ: Any) -> Any:
    from mogu.store.analytics import _coerce_value

    return _coerce_value(value, typ)


def _schema_from_meta(meta: dict[str, Any]):
    import pyarrow as pa

    sqlite_types = meta.get("sqlite_types") or {}
    cols = list(meta.get("columns") or [])
    fields = []
    for c in cols:
        typ = _arrow_type_for(str(sqlite_types.get(c, "TEXT")))
        fields.append(pa.field(c, typ, nullable=True))
    return pa.schema(fields), [f.type for f in fields]


def _write_empty_base(lake_dir: str | Path, table: str, meta: dict[str, Any]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema, types = _schema_from_meta(meta)
    d = table_dir(lake_dir, table)
    d.mkdir(parents=True, exist_ok=True)
    base = d / "base.parquet"
    tmp = _unique_tmp_path(base)
    try:
        tbl = pa.Table.from_arrays([pa.array([], type=t) for t in types], schema=schema)
        pq.write_table(tbl, str(tmp), compression="zstd")
        os.replace(tmp, base)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def initialize_native_table(
    lake_dir: str | Path,
    table: str,
    *,
    db_path: str | Path,
    columns: Iterable[str] | None = None,
    primary_key: Iterable[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Create the table directory + empty base + meta if not already present."""
    existing = read_table_meta(lake_dir, table)
    if existing and not force:
        if not (table_dir(lake_dir, table) / "base.parquet").exists():
            _write_empty_base(lake_dir, table, existing)
        return existing
    schema = _sqlite_table_schema(db_path, table)
    all_cols = [c for c, _ in schema]
    cols = [str(c) for c in columns] if columns is not None else all_cols
    missing = [c for c in cols if c not in all_cols]
    if missing:
        raise ValueError(f"Unknown column(s) for {table}: {missing}")
    pk = tuple(primary_key) if primary_key is not None else TABLE_PRIMARY_KEYS.get(table, ("record_id",))
    meta: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "table": table,
        "kind": "stage",
        "columns": cols,
        "sqlite_types": {c: typ for c, typ in schema if c in cols},
        "primary_key": list(pk),
        "base": "base.parquet",
        "base_rows": 0,
        "parts": [],
        "rows": 0,
        "next_seq": 1,
        "storage": "parquet-native",
        "created_at": utc_now(),
        "updated_at": utc_now(),
    }
    d = table_dir(lake_dir, table)
    d.mkdir(parents=True, exist_ok=True)
    _write_empty_base(lake_dir, table, meta)
    write_table_meta(lake_dir, table, meta)
    return meta


def _rows_to_table(rows: list[dict[str, Any]], meta: dict[str, Any]):
    import pyarrow as pa

    schema, types = _schema_from_meta(meta)
    cols = list(meta.get("columns") or [])
    arrays = []
    for c, typ in zip(cols, types):
        if pa.types.is_string(typ) or pa.types.is_large_string(typ):
            vals = [
                None if (v := r.get(c)) is None else (v if type(v) is str else _coerce(v, typ))
                for r in rows
            ]
        elif pa.types.is_integer(typ):
            vals = [
                None if (v := r.get(c)) is None else (v if type(v) is int else _coerce(v, typ))
                for r in rows
            ]
        elif pa.types.is_floating(typ):
            vals = [
                None if (v := r.get(c)) is None else (
                    v if type(v) is float else (float(v) if type(v) is int else _coerce(v, typ))
                )
                for r in rows
            ]
        elif pa.types.is_binary(typ) or pa.types.is_large_binary(typ):
            vals = [
                None if (v := r.get(c)) is None else (v if type(v) is bytes else _coerce(v, typ))
                for r in rows
            ]
        else:
            vals = [_coerce(r.get(c), typ) for r in rows]
        arrays.append(pa.array(vals, type=typ))
    return pa.Table.from_arrays(arrays, schema=schema)


def _write_part_file(rows: list[dict[str, Any]], meta: dict[str, Any], path: Path) -> None:
    import pyarrow.parquet as pq

    tbl = _rows_to_table(rows, meta)
    tmp = _unique_tmp_path(path)
    try:
        pq.write_table(tbl, str(tmp), compression="zstd")
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _view_columns_sql(meta: dict[str, Any]) -> str:
    return ", ".join(_quote_ident(c) for c in (meta.get("columns") or []))


def _committed_parquet_files(lake_dir: str | Path, table: str, meta: dict[str, Any]) -> list[Path]:
    """Return only committed Parquet files referenced by meta.json (ignores orphan parts)."""
    d = table_dir(lake_dir, table).resolve()
    files: list[Path] = []
    base = d / str(meta.get("base") or "base.parquet")
    if base.exists():
        files.append(base)
    seen = {base.name}
    for part in meta.get("parts") or []:
        fname = str(part.get("file") or "")
        if not fname or fname in seen:
            continue
        p = d / fname
        if p.exists():
            files.append(p)
            seen.add(fname)
    return files


def _dedupe_select_sql(lake_dir: str | Path, table: str, meta: dict[str, Any]) -> str:
    cols_sql = _view_columns_sql(meta)
    files = _committed_parquet_files(lake_dir, table, meta)
    if not files:
        base = table_dir(lake_dir, table).resolve() / str(meta.get("base") or "base.parquet")
        return f"SELECT {cols_sql} FROM read_parquet({_sql_literal(str(base))}, union_by_name=true)"
    files_sql = "[" + ", ".join(_sql_literal(str(f)) for f in files) + "]"
    pk = meta.get("primary_key") or []
    parts = meta.get("parts") or []
    if meta.get("dedupe", True) and pk and parts:
        inner = (
            f"SELECT *, filename, file_row_number, "
            f"COALESCE(TRY_CAST(regexp_extract(filename, 'part-([0-9]+)\\.parquet$', 1) AS BIGINT), 0) AS __seq "
            f"FROM read_parquet({files_sql}, union_by_name=true, filename=true, file_row_number=true)"
        )
        pk_sql = ", ".join(_quote_ident(c) for c in pk)
        return (
            f"SELECT {cols_sql} FROM ({inner}) "
            f"QUALIFY ROW_NUMBER() OVER ("
            f"PARTITION BY {pk_sql} ORDER BY __seq DESC, filename DESC, file_row_number DESC"
            f") = 1"
        )
    if len(files) == 1:
        return f"SELECT {cols_sql} FROM read_parquet({_sql_literal(str(files[0]))}, union_by_name=true)"
    return f"SELECT {cols_sql} FROM read_parquet({files_sql}, union_by_name=true)"


def _parquet_rows(path: Path) -> int:
    try:
        import pyarrow.parquet as pq

        return int(pq.ParquetFile(str(path)).metadata.num_rows)
    except Exception:
        return 0


def compact_table(lake_dir: str | Path, table: str, *, quiet: bool = True) -> dict[str, Any]:
    """Merge base + parts with PK-dedup into a fresh single base Parquet file."""
    import duckdb

    lake = Path(lake_dir).resolve()
    with _table_lock(lake, table):
        meta = read_table_meta(lake, table)
        if not meta:
            raise KeyError(f"Unknown native lake table: {table}")
        parts = list(meta.get("parts") or [])
        if not parts:
            return {"table": table, "compacted": False, "rows": int(meta.get("rows") or 0), "parts": 0}
        d = table_dir(lake, table)
        base = d / "base.parquet"
        tmp = _unique_tmp_path(base)
        con = duckdb.connect()
        try:
            from mogu.store.analytics import _apply_duckdb_safe_limits
            _apply_duckdb_safe_limits(con)
            select_sql = _dedupe_select_sql(lake, table, meta)
            copy_sql = (
                f"COPY ({select_sql}) TO {_sql_literal(str(tmp))} "
                f"(FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            try:
                con.execute(copy_sql)
            except Exception as exc:  # retry OOM with single-threaded higher memory ceiling
                if "OutOfMemory" not in type(exc).__name__ and "Out of Memory" not in str(exc):
                    raise
                try:
                    tmp.unlink()
                except OSError:
                    pass
                con.close()
                con = duckdb.connect()
                try:
                    mem_lim = os.environ.get("MOGU_DUCKDB_MEMORY_LIMIT", "").strip() or "4GB"
                    con.execute(f"SET memory_limit='{mem_lim}'")
                    con.execute("SET threads=1")
                    con.execute("SET preserve_insertion_order=false")
                except Exception:
                    pass
                con.execute(copy_sql)
            rows = _parquet_rows(tmp)
            os.replace(tmp, base)
        except Exception:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
        finally:
            con.close()
        removed = 0
        for part in parts:
            p = d / str(part.get("file") or "")
            if p.exists() and p.name != base.name:
                try:
                    p.unlink()
                    removed += 1
                except OSError:
                    pass
        meta["parts"] = []
        meta["base_rows"] = rows
        meta["rows"] = rows
        meta["next_seq"] = 1
        meta["updated_at"] = utc_now()
        meta["last_compacted_at"] = meta["updated_at"]
        write_table_meta(lake, table, meta)
    if not quiet:
        print(f"[lakehouse] compacted {table}: {rows} rows, removed {removed} parts", flush=True)
    return {"table": table, "compacted": True, "rows": rows, "removed_parts": removed}


def maybe_compact_table(
    lake_dir: str | Path,
    table: str,
    *,
    min_parts: int = 8,
    quiet: bool = True,
) -> dict[str, Any]:
    """Compact a native table only when append-only part count crosses a threshold.

    Small incremental upserts stay cheap as parts; unbounded part growth slows
    DuckDB scans and bloats view planning, so callers invoke this after writes.
    """
    lake = Path(lake_dir).resolve()
    meta = read_table_meta(lake, table)
    if not meta:
        return {"table": table, "compacted": False, "parts": 0, "rows": 0}
    parts = len(meta.get("parts") or [])
    if parts < max(1, int(min_parts)):
        return {"table": table, "compacted": False, "parts": parts, "rows": int(meta.get("rows") or 0)}
    out = compact_table(lake, table, quiet=quiet)
    out["skipped"] = False
    return out


class ParquetStageWriter:
    """Batch writer for a native Parquet stage table.

    ``mode='upsert'`` writes each batch as a new part file; DuckDB views dedupe
    by primary key (latest part wins).  Call :meth:`compact` at the end of a
    stage run to fold parts into a single compacted base file.
    ``mode='replace'`` stages batches under ``.replace/`` and swaps the base
    atomically on :meth:`commit_replace`, so a failed Stage 3 run never leaves a
    half-overwritten skeleton bank visible.
    """

    def __init__(
        self,
        lake_dir: str | Path,
        db_path: str | Path,
        table: str,
        columns: Iterable[str] | None = None,
        *,
        primary_key: Iterable[str] | None = None,
        mode: str = "upsert",
    ) -> None:
        self.lake_dir = Path(lake_dir).resolve()
        self.db_path = Path(db_path).resolve()
        self.table = table
        self.mode = mode
        if mode not in ("upsert", "replace"):
            raise ValueError(f"Unknown writer mode: {mode}")
        with _table_lock(self.lake_dir, table):
            self.meta = initialize_native_table(
                self.lake_dir, table, db_path=self.db_path,
                columns=columns, primary_key=primary_key,
            )
        self._dir = table_dir(self.lake_dir, table)
        self._staging = self._dir / f".replace.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        self._staged: list[dict[str, Any]] = []
        self._staged_rows = 0
        if mode == "replace":
            self._staging.mkdir(parents=True, exist_ok=True)

    @property
    def rows_written(self) -> int:
        return self._staged_rows

    def append(self, rows: list[dict[str, Any]] | Iterable[dict[str, Any]]) -> int:
        rows_list = rows if isinstance(rows, list) else list(rows)
        if not rows_list:
            return 0
        if self.mode == "replace":
            seq = len(self._staged) + 1
            path = self._staging / f"part-{seq:06d}.parquet"
            _write_part_file(rows_list, self.meta, path)
            self._staged.append({
                "file": f".replace/{path.name}",
                "rows": len(rows_list),
                "bytes": int(path.stat().st_size),
                "seq": seq,
                "written_at": utc_now(),
            })
            self._staged_rows += len(rows_list)
            return len(rows_list)
        with _table_lock(self.lake_dir, self.table):
            meta = read_table_meta(self.lake_dir, self.table) or self.meta
            seq = int(meta.get("next_seq") or 1)
            path = self._dir / f"part-{seq:06d}.parquet"
            _write_part_file(rows_list, meta, path)
            meta.setdefault("parts", []).append({
                "file": path.name, "rows": len(rows_list),
                "bytes": int(path.stat().st_size), "seq": seq,
                "written_at": utc_now(),
            })
            meta["next_seq"] = seq + 1
            meta["rows"] = int(meta.get("base_rows") or 0) + sum(
                int(p.get("rows") or 0) for p in meta["parts"]
            )
            meta["updated_at"] = utc_now()
            write_table_meta(self.lake_dir, self.table, meta)
            self.meta = meta
        self._staged_rows += len(rows_list)
        return len(rows_list)

    def commit_replace(self) -> dict[str, Any]:
        """Atomically publish staged replace batches as the new base file."""
        import duckdb

        with _table_lock(self.lake_dir, self.table):
            meta = read_table_meta(self.lake_dir, self.table) or self.meta
            d = self._dir
            base = d / "base.parquet"
            old_parts = [p for p in d.glob("part-*.parquet")]
            if self._staged_rows == 0:
                _write_empty_base(self.lake_dir, self.table, meta)
            else:
                tmp = _unique_tmp_path(base)
                staged_files = [
                    str(self._staging / Path(str(s["file"])).name)
                    for s in self._staged
                    if (self._staging / Path(str(s["file"])).name).exists()
                ]
                files_sql = "[" + ", ".join(_sql_literal(f) for f in staged_files) + "]"
                cols_sql = _view_columns_sql(meta)
                pk = meta.get("primary_key") or []
                if meta.get("dedupe", True) and pk:
                    pk_sql = ", ".join(_quote_ident(c) for c in pk)
                    select_sql = (
                        f"SELECT {cols_sql} FROM ("
                        f"SELECT *, filename, file_row_number "
                        f"FROM read_parquet({files_sql}, union_by_name=true, filename=true, file_row_number=true)"
                        f") QUALIFY ROW_NUMBER() OVER ("
                        f"PARTITION BY {pk_sql} ORDER BY filename DESC, file_row_number DESC"
                        f") = 1"
                    )
                else:
                    select_sql = f"SELECT {cols_sql} FROM read_parquet({files_sql}, union_by_name=true)"
                con = duckdb.connect()
                try:
                    from mogu.store.analytics import _apply_duckdb_safe_limits
                    _apply_duckdb_safe_limits(con)
                    copy_sql = (
                        f"COPY ({select_sql}) TO "
                        f"{_sql_literal(str(tmp))} (FORMAT PARQUET, COMPRESSION ZSTD)"
                    )
                    try:
                        con.execute(copy_sql)
                    except Exception as exc:
                        if "out of memory" in str(exc).lower():
                            con.execute("SET threads=1;")
                            con.execute("SET preserve_insertion_order=false;")
                            con.execute(copy_sql)
                        else:
                            raise
                    os.replace(tmp, base)
                except Exception:
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                    shutil.rmtree(self._staging, ignore_errors=True)
                    raise
                finally:
                    con.close()
            for p in old_parts:
                try:
                    p.unlink()
                except OSError:
                    pass
            shutil.rmtree(self._staging, ignore_errors=True)
            rows = _parquet_rows(base) if self._staged_rows else 0
            meta.update({
                "parts": [],
                "base_rows": rows,
                "rows": rows,
                "next_seq": 1,
                "updated_at": utc_now(),
                "last_compacted_at": utc_now(),
            })
            write_table_meta(self.lake_dir, self.table, meta)
            self.meta = meta
            return {"table": self.table, "rows": rows, "bytes": int(base.stat().st_size)}

    def compact(self) -> dict[str, Any]:
        if self.mode == "replace":
            return {"table": self.table, "compacted": False, "rows": self._staged_rows, "parts": 0}
        out = compact_table(self.lake_dir, self.table)
        self.meta = read_table_meta(self.lake_dir, self.table)
        return out


# ---------------------------------------------------------------------------
# DuckDB view registration / query helpers
# ---------------------------------------------------------------------------

def _load_sqlite_extension(con) -> None:
    try:
        con.execute("LOAD sqlite")
    except Exception:
        con.execute("INSTALL sqlite")
        con.execute("LOAD sqlite")


def register_lake_views(
    con,
    lake_dir: str | Path,
    *,
    db_path: str | Path | None = None,
    include_sqlite: bool = False,
) -> list[str]:
    """Register native stage directories + legacy lake files as DuckDB views."""
    lake = Path(lake_dir).resolve()
    views: list[str] = []
    native_names: set[str] = set()
    tables_root = lake / "tables"
    if tables_root.exists():
        for d in sorted(p for p in tables_root.iterdir() if p.is_dir()):
            meta = read_table_meta(lake, d.name)
            if not meta:
                continue
            base = d / "base.parquet"
            if not base.exists() and not (meta.get("parts") or []):
                continue
            native_names.add(d.name)
            if meta.get("kind") == "derived" or not meta.get("dedupe", True):
                cols_sql = _view_columns_sql(meta)
                sql = (
                    f"SELECT {cols_sql} FROM read_parquet("
                    f"{_sql_literal(str(base.resolve()))}, union_by_name=true)"
                )
            else:
                sql = _dedupe_select_sql(lake, d.name, meta)
            con.execute(f"CREATE OR REPLACE VIEW {_quote_ident(d.name)} AS {sql}")
            views.append(d.name)
        for p in sorted(tables_root.glob("*.parquet")):
            if p.stem in native_names:
                continue
            con.execute(
                f"CREATE OR REPLACE VIEW {_quote_ident(p.stem)} AS "
                f"SELECT * FROM read_parquet({_sql_literal(str(p.resolve()))})"
            )
            views.append(p.stem)
    exported = set(views)
    for view_name, select_sql in DERIVED_VIEWS.items():
        deps = _derived_view_deps(view_name)
        if not deps or deps <= exported:
            try:
                con.execute(f"CREATE OR REPLACE VIEW {_quote_ident(view_name)} AS {select_sql}")
                views.append(view_name)
            except Exception:
                pass
    if include_sqlite and db_path is not None and Path(db_path).exists():
        _load_sqlite_extension(con)
        db_p = Path(db_path).resolve()
        db = str(db_p)
        sqlite_tables = _cached_sqlite_tables(db_p)
        for t in sqlite_tables:
            if t in exported or t in native_names:
                continue
            try:
                con.execute(
                    f"CREATE OR REPLACE VIEW {_quote_ident(t)} AS "
                    f"SELECT * FROM sqlite_scan({_sql_literal(db)}, {_sql_literal(t)})"
                )
                views.append(t)
            except Exception:
                # A malformed/empty control table should not break stage queries.
                continue
    return views


def _derived_view_deps(view_name: str) -> set[str]:
    return {
        "corpus_stage2_ok": {"corpus_stage2"},
        "corpus_stage0_eligible": {"corpus_stage0"},
        "glyphs_accepted": {"glyphs"},
        "stage2_by_script": {"corpus_stage2"},
        "stage3_by_script": {"corpus_stage3"},
    }.get(view_name, set())


def refresh_lake_duckdb(lake_dir: str | Path, *, db_path: str | Path | None = None) -> list[str]:
    """Rebuild persistent lake.duckdb views from the current lake layout."""
    import duckdb

    lake = Path(lake_dir).resolve()
    lake.mkdir(parents=True, exist_ok=True)
    db_file = lake / "lake.duckdb"
    con = duckdb.connect(str(db_file))
    try:
        from mogu.store.analytics import _apply_duckdb_safe_limits
        _apply_duckdb_safe_limits(con)
        views = register_lake_views(con, lake, db_path=db_path, include_sqlite=False)
        con.execute("CHECKPOINT")
        return views
    finally:
        con.close()


def refresh_typed_projections(
    lake_dir: str | Path,
    *,
    db_path: str | Path | None = None,
    tables: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Rebuild numeric/typed Parquet projections from JSON-heavy stage tables.

    ``tables`` restricts which projections are rebuilt (e.g. only
    ``corpus_morphology_metrics`` after a Morphology run), avoiding repeated
    full scans of unrelated 390k-row stage tables.
    """
    import duckdb

    lake = Path(lake_dir).resolve()
    results: dict[str, Any] = {}
    if not is_native_lake(lake) and not native_table_names(lake):
        return results
    wanted = set(str(t).lower() for t in tables) if tables is not None else None
    con = duckdb.connect()
    try:
        from mogu.store.analytics import _apply_duckdb_safe_limits
        _apply_duckdb_safe_limits(con)
        register_lake_views(con, lake, db_path=db_path, include_sqlite=False)
        native = set(native_table_names(lake))
        if "corpus_stage1" in native and (wanted is None or "corpus_stage1_features" in wanted):
            sql = (
                "SELECT record_id, source_id, dataset_id, char, script, status, quality_grade, stroke_count, "
                "CASE WHEN json_valid(structural_json) THEN TRY_CAST(json_extract_string(structural_json, '$.zhonggong_ratio') AS DOUBLE) END AS zhonggong_ratio, "
                "CASE WHEN json_valid(structural_json) THEN TRY_CAST(json_extract_string(structural_json, '$.stroke_count_delta') AS BIGINT) END AS stroke_count_delta, "
                "CASE WHEN json_valid(structural_json) THEN json_extract_string(structural_json, '$.resolution.resolution_tier') END AS resolution_tier, "
                "CASE WHEN json_valid(structural_json) THEN TRY_CAST(json_extract_string(structural_json, '$.resolution.native_max_side') AS BIGINT) END AS resolution_native_max_side, "
                "CASE WHEN json_valid(structural_json) THEN TRY_CAST(json_extract_string(structural_json, '$.resolution.native_min_side') AS BIGINT) END AS resolution_native_min_side, "
                "CASE WHEN json_valid(structural_json) THEN TRY_CAST(json_extract_string(structural_json, '$.resolution.native_stroke_px') AS DOUBLE) END AS resolution_native_stroke_px, "
                "CASE WHEN json_valid(structural_json) THEN TRY_CAST(json_extract_string(structural_json, '$.resolution.resolution_weight') AS DOUBLE) END AS resolution_weight, "
                "CASE WHEN json_valid(structural_json) THEN TRY_CAST(json_extract_string(structural_json, '$.resolution.detail_confidence') AS DOUBLE) END AS resolution_detail_confidence, "
                "CASE WHEN json_valid(structural_json) THEN TRY_CAST(json_extract_string(structural_json, '$.resolution.upscale_factor') AS DOUBLE) END AS resolution_upscale_factor, "
                "CASE WHEN json_valid(style_json) THEN TRY_CAST(json_extract_string(style_json, '$.ink_density') AS DOUBLE) END AS ink_density, "
                "CASE WHEN json_valid(style_json) THEN TRY_CAST(json_extract_string(style_json, '$.thick_thin_ratio') AS DOUBLE) END AS thick_thin_ratio, "
                "CASE WHEN json_valid(style_json) THEN TRY_CAST(json_extract_string(style_json, '$.ligature_rate') AS DOUBLE) END AS ligature_rate, "
                "CASE WHEN json_valid(style_json) THEN TRY_CAST(json_extract_string(style_json, '$.kangjian_deg') AS DOUBLE) END AS kangjian_deg, "
                "CASE WHEN json_valid(style_json) THEN TRY_CAST(json_extract_string(style_json, '$.arch_ratio') AS DOUBLE) END AS arch_ratio, "
                "CASE WHEN json_valid(style_json) AND lower(COALESCE(json_extract_string(style_json, '$.has_horizontal_stroke'), 'false')) = 'true' THEN TRUE ELSE FALSE END AS has_horizontal_stroke "
                "FROM corpus_stage1"
            )
            results["corpus_stage1_features"] = _write_derived_projection(con, lake, "corpus_stage1_features", sql, "corpus_stage1")
    finally:
        con.close()
    if "corpus_morphology" in set(native_table_names(lake)) and (
        wanted is None or "corpus_morphology_metrics" in wanted
    ):
        # 51 metrics * 390k JSON rows in one DuckDB JSON_EXTRACT projection
        # exceeds the bounded 3GB DuckDB memory limit on 4GB hosts.  Stream the
        # rows in batches and parse each metrics object once in Python instead.
        results["corpus_morphology_metrics"] = _build_morphology_metrics_projection(lake)
    return results


def _build_morphology_metrics_projection(lake: Path) -> dict[str, Any]:
    """Bounded-memory streaming build of ``corpus_morphology_metrics``."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from mogu.corpus.morphology import MORPHOLOGY_KEYS
    from mogu.ir import fast_json

    t0 = time.perf_counter()
    base_cols = ["record_id", "source_id", "dataset_id", "char", "effective_script", "status", "ink_status"]
    n_base = len(base_cols)
    fields = [pa.field(c, pa.string(), nullable=True) for c in base_cols]
    fields += [pa.field(str(k), pa.float64(), nullable=True) for k in MORPHOLOGY_KEYS]
    schema = pa.schema(fields)
    keys = [str(k) for k in MORPHOLOGY_KEYS]
    key_indices = list(enumerate(keys))
    n_keys = len(keys)
    _loads = fast_json.loads
    d = table_dir(lake, "corpus_morphology_metrics")
    d.mkdir(parents=True, exist_ok=True)
    base = d / "base.parquet"
    tmp = _unique_tmp_path(base)
    con = open_query_connection(None, lake, include_sqlite=False)
    writer = None
    rows = 0
    try:
        cur = con.execute(
            "SELECT record_id, source_id, dataset_id, char, effective_script, status, ink_status, "
            "CASE WHEN json_valid(morphology_json) THEN json_extract_string(morphology_json, '$.metrics') END AS metrics_json "
            "FROM corpus_morphology"
        )
        while True:
            batch = cur.fetchmany(5000)
            if not batch:
                break
            b_lists: list[list[str | None]] = [[] for _ in range(n_base)]
            m_lists: list[list[float | None]] = [[] for _ in range(n_keys)]
            for r in batch:
                for i in range(n_base):
                    v = r[i]
                    b_lists[i].append(None if v is None else (v if type(v) is str else str(v)))
                mj_raw = r[7]
                if mj_raw:
                    try:
                        parsed = _loads(mj_raw)
                        mj = parsed if type(parsed) is dict else None
                    except Exception:
                        mj = None
                else:
                    mj = None
                if mj:
                    _get = mj.get
                    for j, k in key_indices:
                        v = _get(k)
                        tv = type(v)
                        if tv is float:
                            m_lists[j].append(v)
                        elif tv is int:
                            m_lists[j].append(float(v))
                        elif v is None or tv is bool or tv is dict or tv is list:
                            m_lists[j].append(None)
                        else:
                            try:
                                m_lists[j].append(float(v))
                            except (TypeError, ValueError):
                                m_lists[j].append(None)
                else:
                    for j in range(n_keys):
                        m_lists[j].append(None)
            arrays = [pa.array(b_lists[i], type=pa.string()) for i in range(n_base)]
            arrays += [pa.array(m_lists[j], type=pa.float64()) for j in range(n_keys)]
            tbl = pa.Table.from_arrays(arrays, schema=schema)
            if writer is None:
                writer = pq.ParquetWriter(str(tmp), schema, compression="zstd")
            writer.write_table(tbl)
            rows += len(batch)
        if writer is not None:
            writer.close()
            writer = None
        else:
            pq.write_table(
                pa.Table.from_arrays([pa.array([], type=f.type) for f in schema], schema=schema),
                str(tmp),
                compression="zstd",
            )
        os.replace(tmp, base)
    except Exception:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    finally:
        con.close()
    meta = {
        "schema_version": SCHEMA_VERSION,
        "table": "corpus_morphology_metrics",
        "kind": "derived",
        "derived_from": "corpus_morphology",
        "columns": [f.name for f in schema],
        "rows": rows,
        "base": "base.parquet",
        "base_rows": rows,
        "parts": [],
        "next_seq": 1,
        "dedupe": False,
        "storage": "parquet-native",
        "updated_at": utc_now(),
    }
    write_table_meta(lake, "corpus_morphology_metrics", meta)
    return {"table": "corpus_morphology_metrics", "rows": rows, "bytes": int(base.stat().st_size),
            "elapsed_sec": round(time.perf_counter() - t0, 3), "engine": "pyarrow-stream"}


def _write_derived_projection(con, lake: Path, name: str, select_sql: str, source_table: str) -> dict[str, Any]:
    d = table_dir(lake, name)
    d.mkdir(parents=True, exist_ok=True)
    base = d / "base.parquet"
    tmp = _unique_tmp_path(base)
    try:
        con.execute(
            f"COPY ({select_sql}) TO {_sql_literal(str(tmp))} "
            f"(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        # Derive column names from DuckDB description without scanning the Parquet file.
        cur = con.execute(f"SELECT * FROM ({select_sql}) LIMIT 0")
        cols = [str(x[0]) for x in (cur.description or [])]
        os.replace(tmp, base)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    rows = _parquet_rows(base)
    meta = {
        "schema_version": SCHEMA_VERSION,
        "table": name,
        "kind": "derived",
        "derived_from": source_table,
        "columns": cols,
        "primary_key": ["record_id"],
        "dedupe": False,
        "base": "base.parquet",
        "base_rows": rows,
        "parts": [],
        "rows": rows,
        "storage": "parquet-derived",
        "updated_at": utc_now(),
    }
    write_table_meta(lake, name, meta)
    return {"table": name, "rows": rows, "bytes": int(base.stat().st_size)}


def open_query_connection(
    db_path: str | Path | None,
    lake_dir: str | Path | None = None,
    *,
    include_sqlite: bool = True,
):
    """Open an ephemeral DuckDB connection viewing lake tables + SQLite control tables."""
    import duckdb

    con = duckdb.connect()
    try:
        from mogu.store.analytics import _apply_duckdb_safe_limits
        _apply_duckdb_safe_limits(con)
    except Exception:
        pass
    lake = Path(lake_dir).resolve() if lake_dir else None
    if lake is not None and lake.exists():
        register_lake_views(con, lake, db_path=db_path, include_sqlite=False)
    if include_sqlite and db_path is not None and Path(db_path).exists():
        _load_sqlite_extension(con)
        db_p = Path(db_path).resolve()
        db = str(db_p)
        sqlite_tables = _cached_sqlite_tables(db_p)
        native = set(native_table_names(lake)) if lake else set()
        for t in sqlite_tables:
            if t in native:
                continue
            try:
                con.execute(
                    f"CREATE OR REPLACE VIEW {_quote_ident(t)} AS "
                    f"SELECT * FROM sqlite_scan({_sql_literal(db)}, {_sql_literal(t)})"
                )
            except Exception:
                continue
    return con


_QUERY_CACHE = threading.local()
_QUERY_CACHE_MAX = 4
_QUERY_CACHE_LOCK = threading.Lock()
_QUERY_CACHE_GEN: dict[str, int] = {"*": 0}
_SQLITE_TABLES_CACHE: dict[tuple[str, int, int, int, int], list[str]] = {}


def _sqlite_stat_key(db_p: Path) -> tuple[str, int, int, int, int]:
    try:
        st = db_p.stat()
    except OSError:
        return (str(db_p), 0, 0, 0, 0)
    wal = Path(f"{db_p}-wal")
    try:
        wst = wal.stat()
        return (str(db_p), st.st_mtime_ns, st.st_size, wst.st_mtime_ns, wst.st_size)
    except OSError:
        return (str(db_p), st.st_mtime_ns, st.st_size, 0, 0)


def _cached_sqlite_tables(db_p: Path) -> list[str]:
    key = _sqlite_stat_key(db_p)
    with _QUERY_CACHE_LOCK:
        cached = _SQLITE_TABLES_CACHE.get(key)
        if cached is not None:
            return list(cached)
    con_r = sqlite3.connect(f"{db_p.resolve().as_uri()}?mode=ro", uri=True, timeout=30.0)
    con_r.execute("PRAGMA busy_timeout=30000;")
    try:
        tables = [
            str(r[0]) for r in con_r.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]
    finally:
        con_r.close()
    with _QUERY_CACHE_LOCK:
        if len(_SQLITE_TABLES_CACHE) > 32:
            _SQLITE_TABLES_CACHE.clear()
        _SQLITE_TABLES_CACHE[key] = list(tables)
    return tables


def _lake_cache_signature(
    lake: Path | None,
    db_path: Path | None,
    include_sqlite: bool,
) -> tuple[Any, ...]:
    items: list[Any] = []
    if lake is not None:
        mp = lake_manifest_path(lake)
        try:
            st = mp.stat()
            items.append(("manifest", st.st_mtime_ns, st.st_size))
        except OSError:
            pass
        root = lake / "tables"
        try:
            children = sorted(root.iterdir())
        except OSError:
            children = []
        for child in children:
            try:
                if child.is_dir():
                    tm = child / "meta.json"
                    st = tm.stat()
                    items.append((child.name, st.st_mtime_ns, st.st_size))
                elif child.suffix == ".parquet":
                    st = child.stat()
                    items.append((child.name, st.st_mtime_ns, st.st_size))
            except OSError:
                continue
    if include_sqlite and db_path is not None:
        try:
            st = db_path.stat()
            wal = Path(f"{db_path}-wal")
            try:
                wst = wal.stat()
                items.append(("sqlite", st.st_mtime_ns, st.st_size, wst.st_mtime_ns, wst.st_size))
            except OSError:
                items.append(("sqlite", st.st_mtime_ns, st.st_size, 0, 0))
        except OSError:
            pass
    lake_key = str(lake) if lake is not None else ""
    with _QUERY_CACHE_LOCK:
        items.append(("gen", _QUERY_CACHE_GEN.get("*", 0), _QUERY_CACHE_GEN.get(lake_key, 0)))
    return tuple(items)


def _get_cached_query_connection(
    db_path: str | Path | None,
    lake_dir: str | Path,
    *,
    include_sqlite: bool = True,
):
    lake = Path(lake_dir).resolve()
    db = Path(db_path).resolve() if db_path is not None else None
    key = (str(lake), str(db) if db is not None else "", bool(include_sqlite))
    sig = _lake_cache_signature(lake, db, include_sqlite)
    cache: dict[tuple[str, str, bool], tuple[tuple[Any, ...], Any]] | None = getattr(_QUERY_CACHE, "conns", None)
    if cache is None:
        cache = {}
        _QUERY_CACHE.conns = cache
    entry = cache.get(key)
    if entry is not None:
        old_sig, con = entry
        if old_sig == sig:
            return con
        try:
            con.close()
        except Exception:
            pass
        cache.pop(key, None)
    while len(cache) >= _QUERY_CACHE_MAX:
        oldest_key = next(iter(cache))
        _, old_con = cache.pop(oldest_key)
        try:
            old_con.close()
        except Exception:
            pass
    con = open_query_connection(db, lake, include_sqlite=include_sqlite)
    cache[key] = (sig, con)
    with _QUERY_CACHE_LOCK:
        _ALL_THREAD_CACHES[threading.get_ident()] = cache
    return con


_ALL_THREAD_CACHES: dict[int, dict[tuple[str, str, bool], tuple[tuple[Any, ...], Any]]] = {}


def close_cached_query_connections(lake_dir: str | Path | None = None) -> None:
    """Close cached DuckDB query connections across threads and bump cross-thread generation."""
    target = str(Path(lake_dir).resolve()) if lake_dir is not None else None
    to_close: list[Any] = []
    with _QUERY_CACHE_LOCK:
        if target is None:
            _QUERY_CACHE_GEN["*"] = _QUERY_CACHE_GEN.get("*", 0) + 1
        else:
            _QUERY_CACHE_GEN[target] = _QUERY_CACHE_GEN.get(target, 0) + 1
        cur_tid = threading.get_ident()
        cur_cache = getattr(_QUERY_CACHE, "conns", None)
        if cur_cache is not None:
            _ALL_THREAD_CACHES[cur_tid] = cur_cache
        live_tids = {t.ident for t in threading.enumerate() if t.ident is not None}
        for tid in list(_ALL_THREAD_CACHES.keys()):
            cdict = _ALL_THREAD_CACHES.get(tid)
            if not cdict:
                if tid not in live_tids:
                    _ALL_THREAD_CACHES.pop(tid, None)
                continue
            # Always clean up dead threads; for target/global close, close matching connections
            if target is None or tid == cur_tid or tid not in live_tids:
                for k in list(cdict.keys()):
                    if target is None or k[0] == target or tid not in live_tids:
                        _, con = cdict.pop(k, (None, None))
                        if con is not None:
                            to_close.append(con)
                if not cdict and tid not in live_tids:
                    _ALL_THREAD_CACHES.pop(tid, None)
    for con in to_close:
        try:
            con.close()
        except Exception:
            pass


atexit.register(close_cached_query_connections)


class LakeQuerySession:
    """Context manager reusing a single DuckDB connection across multiple queries."""

    def __init__(
        self,
        db_path: str | Path | None,
        lake_dir: str | Path,
        *,
        include_sqlite: bool = True,
    ) -> None:
        self._db_path = db_path
        self._lake_dir = lake_dir
        self._include_sqlite = include_sqlite
        self.con = None

    def __enter__(self) -> "LakeQuerySession":
        self.con = open_query_connection(
            self._db_path, self._lake_dir, include_sqlite=self._include_sqlite
        )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.con is not None:
            try:
                self.con.close()
            finally:
                self.con = None

    def query_rows(self, sql: str, params: Iterable[Any] | None = None) -> list["LakeRow"]:
        assert self.con is not None
        cur = self.con.execute(sql, list(params or []))
        cols = [str(d[0]) for d in (cur.description or [])]
        col_idx = {c: i for i, c in enumerate(cols)}
        return [LakeRow(cols, tuple(r), col_idx=col_idx) for r in cur.fetchall()]

    def query_tuples(self, sql: str, params: Iterable[Any] | None = None) -> tuple[list[str], list[tuple[Any, ...]]]:
        assert self.con is not None
        cur = self.con.execute(sql, list(params or []))
        cols = [str(d[0]) for d in (cur.description or [])]
        return cols, [tuple(r) for r in cur.fetchall()]

    def query_one(self, sql: str, params: Iterable[Any] | None = None) -> tuple[Any, ...] | None:
        assert self.con is not None
        cur = self.con.execute(sql, list(params or []))
        row = cur.fetchone()
        return tuple(row) if row is not None else None

    def query_one(self, sql: str, params: Iterable[Any] | None = None) -> "LakeRow | None":
        rows = self.query_rows(sql, params)
        return rows[0] if rows else None


class LakeRow:
    """sqlite3.Row-like wrapper for DuckDB tuples (supports int and str indexing)."""

    __slots__ = ("_cols", "_vals", "_idx")

    def __init__(
        self,
        cols: list[str],
        vals: tuple[Any, ...],
        *,
        col_idx: dict[str, int] | None = None,
    ) -> None:
        self._cols = cols
        self._vals = vals
        self._idx = col_idx if col_idx is not None else {c: i for i, c in enumerate(cols)}

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            return self._vals[key]
        return self._vals[self._idx[str(key)]]

    def __iter__(self):
        return iter(self._vals)

    def __len__(self) -> int:
        return len(self._vals)

    def keys(self) -> list[str]:
        return list(self._cols)

    def values(self) -> list[Any]:
        return list(self._vals)

    def get(self, key: str, default: Any = None) -> Any:
        i = self._idx.get(str(key))
        return self._vals[i] if i is not None else default

    def as_dict(self) -> dict[str, Any]:
        return dict(zip(self._cols, self._vals))


def query_lake_tuples(
    db_path: str | Path | None,
    lake_dir: str | Path,
    sql: str,
    params: Iterable[Any] | None = None,
    *,
    include_sqlite: bool = True,
) -> tuple[list[str], list[tuple[Any, ...]]]:
    con = _get_cached_query_connection(db_path, lake_dir, include_sqlite=include_sqlite)
    cur = con.execute(sql, list(params or []))
    cols = [str(d[0]) for d in (cur.description or [])]
    return cols, [tuple(r) for r in cur.fetchall()]


def query_lake_rows(
    db_path: str | Path | None,
    lake_dir: str | Path,
    sql: str,
    params: Iterable[Any] | None = None,
    *,
    include_sqlite: bool = True,
) -> list[LakeRow]:
    cols, tuples = query_lake_tuples(db_path, lake_dir, sql, params, include_sqlite=include_sqlite)
    col_idx = {c: i for i, c in enumerate(cols)}
    return [LakeRow(cols, r, col_idx=col_idx) for r in tuples]


def query_lake_one(
    db_path: str | Path | None,
    lake_dir: str | Path,
    sql: str,
    params: Iterable[Any] | None = None,
) -> LakeRow | None:
    rows = query_lake_rows(db_path, lake_dir, sql, params)
    return rows[0] if rows else None


def iter_lake_rows(
    db_path: str | Path | None,
    lake_dir: str | Path,
    sql: str,
    params: Iterable[Any] | None = None,
    *,
    batch_size: int = 2000,
    include_sqlite: bool = True,
) -> Iterator[LakeRow]:
    con = open_query_connection(db_path, lake_dir, include_sqlite=include_sqlite)
    try:
        cur = con.execute(sql, list(params or []))
        cols = [str(d[0]) for d in (cur.description or [])]
        col_idx = {c: i for i, c in enumerate(cols)}
        while True:
            batch = cur.fetchmany(max(1, int(batch_size)))
            if not batch:
                break
            for r in batch:
                yield LakeRow(cols, tuple(r), col_idx=col_idx)
    finally:
        con.close()


def query_stage_rows(
    db_path: str | Path,
    sql: str,
    params: Iterable[Any] | None = None,
    *,
    lake_dir: str | Path | None = None,
    stage_store: str = "auto",
) -> list[LakeRow]:
    """Query a SQLite control DB with native Parquet stage tables overlaid.

    In legacy mode this simply returns sqlite3.Row-compatible rows from SQLite;
    in native lake mode DuckDB views replace the migrated stage tables while
    control tables are read through sqlite_scan.
    """
    lake = resolve_stage_lake_dir(db_path, lake_dir, stage_store=stage_store)
    if lake is not None:
        return query_lake_rows(db_path, lake, sql, params)
    con = sqlite3.connect(str(db_path), timeout=30.0)
    con.execute("PRAGMA busy_timeout=30000;")
    con.row_factory = sqlite3.Row
    try:
        cur = con.execute(sql, list(params or []))
        cols = [str(d[0]) for d in (cur.description or [])]
        col_idx = {c: i for i, c in enumerate(cols)}
        return [LakeRow(cols, tuple(r), col_idx=col_idx) for r in cur.fetchall()]
    finally:
        con.close()


def iter_stage_rows(
    db_path: str | Path,
    sql: str,
    params: Iterable[Any] | None = None,
    *,
    lake_dir: str | Path | None = None,
    stage_store: str = "auto",
    batch_size: int = 2000,
) -> Iterator[LakeRow]:
    lake = resolve_stage_lake_dir(db_path, lake_dir, stage_store=stage_store)
    if lake is not None:
        yield from iter_lake_rows(db_path, lake, sql, params, batch_size=batch_size)
        return
    con = sqlite3.connect(str(db_path), timeout=30.0)
    con.execute("PRAGMA busy_timeout=30000;")
    con.row_factory = sqlite3.Row
    try:
        cur = con.execute(sql, list(params or []))
        cols = [str(d[0]) for d in (cur.description or [])]
        col_idx = {c: i for i, c in enumerate(cols)}
        while True:
            batch = cur.fetchmany(max(1, int(batch_size)))
            if not batch:
                break
            for r in batch:
                yield LakeRow(cols, tuple(r), col_idx=col_idx)
    finally:
        con.close()


def native_lake_stats(lake_dir: str | Path) -> dict[str, Any]:
    lake = Path(lake_dir).resolve()
    tables: dict[str, Any] = {}
    total_rows = 0
    total_bytes = 0
    for name in native_table_names(lake):
        meta = read_table_meta(lake, name)
        d = table_dir(lake, name)
        files = [d / "base.parquet"] + [d / str(p.get("file")) for p in (meta.get("parts") or [])]
        size = sum(int(f.stat().st_size) for f in files if f.exists())
        rows = int(meta.get("rows") or 0)
        tables[name] = {
            "parquet": str(d / "base.parquet"),
            "rows": rows,
            "bytes": size,
            "columns": meta.get("columns") or [],
            "storage": meta.get("storage") or "parquet-native",
            "kind": meta.get("kind") or "stage",
            "parts": len(meta.get("parts") or []),
        }
        total_rows += rows
        total_bytes += size
    return {"tables": tables, "total_rows": total_rows, "total_bytes": total_bytes}


def update_lake_manifest(
    lake_dir: str | Path,
    *,
    db_path: str | Path | None = None,
    native_tables: Iterable[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Refresh the lake manifest after native Parquet tables are created/updated.

    Migration moves legacy ``tables/<table>.parquet`` files into the native
    ``tables/<table>/base.parquet`` layout.  Updating only ``native_stage_tables``
    leaves stale legacy paths and totals in ``manifest["tables"]``; keep both
    views in sync so tooling that reads either representation sees valid paths.
    """
    lake = Path(lake_dir).resolve()
    with _manifest_lock(lake):
        return _update_lake_manifest_locked(
            lake, db_path=db_path, native_tables=native_tables, extra=extra
        )


def _update_lake_manifest_locked(
    lake: Path,
    *,
    db_path: str | Path | None = None,
    native_tables: Iterable[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    m = read_lake_manifest(lake)
    if db_path is not None:
        m["db_path"] = str(Path(db_path).resolve())
    m["lake_dir"] = str(lake)
    m["schema_version"] = m.get("schema_version") or SCHEMA_VERSION
    m["stage_storage"] = "parquet"
    tables = sorted(set(native_tables if native_tables is not None else native_table_names(lake)))
    m["native_stage_tables"] = tables
    m["native_manifest_version"] = SCHEMA_VERSION

    # Reconcile legacy per-table entries with the native layout.  Control-plane
    # tables remain in the legacy flat layout; stage tables point at base.parquet.
    legacy_tables = dict(m.get("tables") or {})
    native_stats = native_lake_stats(lake).get("tables") or {}
    for name in sorted(set(tables) | set(native_stats)):
        nm = dict(native_stats.get(name) or {})
        if not nm and name in legacy_tables:
            continue
        prev = dict(legacy_tables.get(name) or {})
        prev.update(nm)
        if nm:
            prev["parquet"] = str(table_dir(lake, name) / "base.parquet")
            prev["storage"] = nm.get("storage") or "parquet-native"
            prev["kind"] = nm.get("kind") or "stage"
            prev["engine"] = "parquet-native"
            prev["native"] = True
            # A legacy source signature no longer describes the native base.
            prev.pop("source_signature", None)
        legacy_tables[name] = prev
    m["tables"] = legacy_tables
    m["table_count"] = len(legacy_tables)
    m["total_rows"] = sum(int(v.get("rows") or 0) for v in legacy_tables.values())
    m["total_bytes"] = sum(int(v.get("bytes") or 0) for v in legacy_tables.values())
    m["generated_utc"] = utc_now()
    if tables and set(tables) >= set(native_stats):
        non_native = set(legacy_tables) - set(tables)
        m["engine"] = "mixed:parquet-native+legacy" if non_native else "parquet-native"
    m["updated_utc"] = utc_now()
    if extra:
        m.update(extra)
    _atomic_write_json(lake_manifest_path(lake), m)
    close_cached_query_connections(lake)
    return m


def sync_lake_after_stage(
    db_path: str | Path,
    lake_dir: str | Path,
    *,
    typed: bool = True,
    duckdb_views: bool = True,
) -> dict[str, Any]:
    lake = Path(lake_dir).resolve()
    out: dict[str, Any] = {}
    if typed:
        out["typed_projections"] = refresh_typed_projections(lake, db_path=db_path)
    if duckdb_views:
        out["views"] = refresh_lake_duckdb(lake, db_path=None)
    tables = sorted(set(read_lake_manifest(lake).get("native_stage_tables") or []) | set(native_table_names(lake)))
    update_lake_manifest(lake, db_path=db_path, native_tables=tables)
    return out


def table_exists_native(lake_dir: str | Path, table: str) -> bool:
    meta = read_table_meta(lake_dir, table)
    return bool(meta) and (table_dir(lake_dir, table) / "base.parquet").exists()