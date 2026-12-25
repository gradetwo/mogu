"""Conservative, provenance-preserving script inference for unlabeled corpus rows.

The corpus contains a large fraction of rows whose source metadata has no script label
(e.g. OCR exports from CalliTrain/CalliBench).  We must not guess randomly.  This module
only propagates a script from a calligrapher's *well-supported, dominant* labeled script
when the evidence is consistent; ambiguous masters and rows without a calligrapher stay
unlabeled and continue to be counted as ``unlabeled_skipped`` downstream.
"""

from __future__ import annotations

import sqlite3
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

    In native Parquet-lake mode ``corpus_stage1`` lives in Parquet, so the read-only
    counters come from the lake view and ``--write`` updates ``corpus_characters``
    only; native Stage 1 rows pick up the inferred script on the next Stage 1 run.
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
        conn.commit()
    remaining = int(conn.execute(
        "SELECT COUNT(*) FROM corpus_characters WHERE script IS NULL OR script = ''"
    ).fetchone()[0] or 0)
    return {
        "schema_version": "script-inference/1.0",
        "write": bool(write),
        "min_support": int(min_support),
        "purity": float(purity),
        "masters_evaluated": len(candidates),
        "masters_with_unlabeled": len(details),
        "rows_inferred": total_rows,
        "stage1_rows_backfilled": (stage1_rows if (write and not native_stage1) else 0),
        "stage1_rows_to_backfill": stage1_rows,
        "stage1_storage": "parquet-native" if native_stage1 else "sqlite",
        "stage1_rerun_required": bool(native_stage1 and write and stage1_rows > 0),
        "stage2_requires_rerun": bool(total_rows > 0),
        "unlabeled_remaining": remaining,
        "details": details[:100],
    }