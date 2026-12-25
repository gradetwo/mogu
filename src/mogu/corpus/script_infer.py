"""Conservative, provenance-preserving script inference for unlabeled corpus rows.

The corpus contains a large fraction of rows whose source metadata has no script label
(e.g. OCR exports from CalliTrain/CalliBench).  We must not guess randomly.  This module
only propagates a script from a calligrapher's *well-supported, dominant* labeled script
when the evidence is consistent; ambiguous masters and rows without a calligrapher stay
unlabeled and continue to be counted as ``unlabeled_skipped`` downstream.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from collections import defaultdict
from typing import Any

CANONICAL = ("kai", "running", "cursive", "clerical", "seal")


def infer_script_candidates(
    conn: sqlite3.Connection,
    *,
    min_support: int = 3,
    purity: float = 0.8,
    masters: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return inferred ``{calligrapher, script, support, total, purity, rows}`` records."""
    conn.row_factory = sqlite3.Row
    where = ["script IS NOT NULL", "script != ''", "calligrapher IS NOT NULL", "calligrapher != ''"]
    params: list[Any] = []
    if masters:
        where.append("calligrapher IN (%s)" % ",".join("?" for _ in masters))
        params.extend(masters)
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in conn.execute(
        "SELECT calligrapher, script, COUNT(*) n FROM corpus_characters WHERE "
        + " AND ".join(where)
        + " GROUP BY calligrapher, script",
        params,
    ):
        sc = str(r["script"]).strip().lower()
        if sc in CANONICAL:
            counts[str(r["calligrapher"])][sc] += int(r["n"])
    out: list[dict[str, Any]] = []
    for callig, by_script in counts.items():
        total = sum(by_script.values())
        if total < int(min_support):
            continue
        best, best_n = max(by_script.items(), key=lambda kv: (kv[1], kv[0]))
        ratio = best_n / max(1, total)
        if best_n >= int(min_support) and ratio >= float(purity):
            out.append({
                "calligrapher": callig,
                "script": best,
                "support": int(best_n),
                "total": int(total),
                "purity": round(ratio, 4),
                "distribution": dict(sorted(by_script.items())),
            })
    out.sort(key=lambda x: (-x["support"], x["calligrapher"]))
    return out


def infer_and_apply_scripts(
    conn: sqlite3.Connection,
    *,
    min_support: int = 3,
    purity: float = 0.8,
    masters: list[str] | None = None,
    write: bool = False,
    lake_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Find unlabeled rows whose master has a dominant script; optionally UPDATE DB.

    In native Parquet-lake mode ``corpus_stage1`` lives in Parquet; ``--write``
    updates ``corpus_characters`` and upserts affected native Stage 1 rows in
    place through :class:`ParquetStageWriter`, preserving all other Stage 1
    columns.  A full Stage 1 rerun is no longer required for label propagation.
    """
    from mogu.store import lakehouse as _lh

    candidates = infer_script_candidates(conn, min_support=min_support, purity=purity, masters=masters)
    conn.row_factory = sqlite3.Row
    lake = Path(lake_dir).resolve() if lake_dir else None
    native_stage1 = bool(lake is not None and _lh.table_exists_native(lake, "corpus_stage1"))
    has_stage1 = native_stage1 or bool(conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='corpus_stage1'"
    ).fetchone())
    unlabeled_char_counts = {
        str(r[0]): int(r[1] or 0)
        for r in conn.execute(
            "SELECT calligrapher, COUNT(*) FROM corpus_characters "
            "WHERE script IS NULL OR script = '' GROUP BY calligrapher"
        )
        if r[0] is not None
    }
    if native_stage1:
        assert lake is not None
        unlabeled_s1_counts = {
            str(r[0]): int(r[1] or 0)
            for r in _lh.query_lake_rows(
                None, lake,
                "SELECT calligrapher, COUNT(*) FROM corpus_stage1 "
                "WHERE script IS NULL OR script = '' GROUP BY calligrapher",
                include_sqlite=False,
            )
            if r[0] is not None
        }
    elif has_stage1:
        unlabeled_s1_counts = {
            str(r[0]): int(r[1] or 0)
            for r in conn.execute(
                "SELECT calligrapher, COUNT(*) FROM corpus_stage1 "
                "WHERE script IS NULL OR script = '' GROUP BY calligrapher"
            )
            if r[0] is not None
        }
    else:
        unlabeled_s1_counts = {}
    details: list[dict[str, Any]] = []
    total_rows = 0
    stage1_rows = 0
    for cand in candidates:
        n = unlabeled_char_counts.get(cand["calligrapher"], 0)
        if n <= 0:
            continue
        cand["unlabeled_rows"] = n
        if has_stage1:
            n1 = unlabeled_s1_counts.get(cand["calligrapher"], 0)
            cand["stage1_unlabeled_rows"] = n1
            stage1_rows += n1
        total_rows += n
        details.append(cand)
    native_backfilled = 0
    if write and details:
        char_updates = [
            (d["script"], f"inferred_calligrapher_majority({d['support']}/{d['total']})", d["calligrapher"])
            for d in details
        ]
        conn.executemany(
            "UPDATE corpus_characters SET script = ?, script_source = ? "
            "WHERE calligrapher = ? AND (script IS NULL OR script = '')",
            char_updates,
        )
        if has_stage1 and not native_stage1:
            s1_updates = [(d["script"], d["calligrapher"]) for d in details]
            conn.executemany(
                "UPDATE corpus_stage1 SET script = ? "
                "WHERE calligrapher = ? AND (script IS NULL OR script = '')",
                s1_updates,
            )
        elif native_stage1:
            assert lake is not None
            native_backfilled = _write_back_native_stage1(
                conn, lake, details,
                source_label="inferred_calligrapher_majority",
            )
        conn.commit()
    remaining = int(conn.execute(
        "SELECT COUNT(*) FROM corpus_characters WHERE script IS NULL OR script = ''"
    ).fetchone()[0] or 0)
    stage1_backfilled = native_backfilled if (write and native_stage1) else (stage1_rows if (write and has_stage1) else 0)
    stage1_unresolved = max(0, stage1_rows - stage1_backfilled)
    return {
        "schema_version": "script-inference/1.0",
        "write": bool(write),
        "min_support": int(min_support),
        "purity": float(purity),
        "masters_evaluated": len(candidates),
        "masters_with_unlabeled": len(details),
        "rows_inferred": total_rows,
        "stage1_rows_backfilled": int(stage1_backfilled),
        "stage1_rows_to_backfill": stage1_rows,
        "stage1_storage": "parquet-native" if native_stage1 else "sqlite",
        "stage1_rerun_required": bool(write and stage1_unresolved > 0),
        "stage2_requires_rerun": bool(total_rows > 0),
        "unlabeled_remaining": remaining,
        "details": details[:100],
    }


def _write_back_native_stage1(
    conn: sqlite3.Connection,
    lake: Path,
    details: list[dict[str, Any]],
    *,
    source_label: str,
) -> int:
    """Upsert inferred script labels into native Parquet ``corpus_stage1``.

    Reads only affected calligraphers through DuckDB, preserves every existing
    Stage 1 column, and writes complete rows as upsert parts so the PK dedupe
    view never loses JSON fields.  Returns the number of actual rows updated.
    """
    from mogu.store import lakehouse as _lh

    db_row = conn.execute("PRAGMA database_list").fetchone()
    db_path = Path(db_row[2]).resolve() if db_row and db_row[2] else None
    if db_path is None:
        return 0
    label_map = {
        str(d["calligrapher"]): (
            str(d["script"]),
            f"{source_label}({d['support']}/{d['total']})",
        )
        for d in details
    }
    if not label_map:
        return 0
    meta = _lh.read_table_meta(lake, "corpus_stage1")
    if not meta:
        return 0
    writer = _lh.ParquetStageWriter(
        lake, db_path, "corpus_stage1", mode="upsert", primary_key=("record_id",),
    )
    updated_rows = 0
    names = sorted(label_map)
    con = _lh.open_query_connection(None, lake, include_sqlite=False)
    try:
        for i in range(0, len(names), 200):
            chunk = names[i:i + 200]
            ph = ",".join("?" for _ in chunk)
            cur = con.execute(
                f"SELECT * FROM corpus_stage1 WHERE calligrapher IN ({ph}) "
                "AND (script IS NULL OR script = '')",
                chunk,
            )
            cols = [str(x[0]) for x in cur.description]
            has_source = "script_source" in cols
            while True:
                batch = cur.fetchmany(5000)
                if not batch:
                    break
                rows: list[dict[str, Any]] = []
                for raw in batch:
                    row = dict(zip(cols, raw))
                    script, source = label_map[str(row.get("calligrapher") or "")]
                    row["script"] = script
                    if has_source:
                        row["script_source"] = source
                    rows.append(row)
                updated_rows += writer.append(rows)
    finally:
        try:
            con.close()
        except Exception:
            pass
    if updated_rows:
        for label, fn in (
            ("maybe_compact_table", lambda: _lh.maybe_compact_table(lake, "corpus_stage1", min_parts=8)),
            ("refresh_typed_projections", lambda: _lh.refresh_typed_projections(lake, db_path=db_path, tables=("corpus_stage1_features",))),
            ("refresh_lake_duckdb", lambda: _lh.refresh_lake_duckdb(lake, db_path=None)),
            ("update_lake_manifest", lambda: _lh.update_lake_manifest(lake, db_path=db_path, native_tables=_lh.native_table_names(lake))),
        ):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                print(f"[script-infer] WARN {label} failed: {exc}", file=sys.stderr, flush=True)
    return int(updated_rows)
