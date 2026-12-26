"""Assemble a frozen ``char_prior_snapshot.jsonl`` for character-prior mask cleaning.

The snapshot carries an *exogenous* stroke-count anchor from the L0 chassis plus
reference component-slot boxes / statistical priors from Stage 3.  Stage-3
stroke-count distributions are copied only into ``stat_stroke_prior`` and flagged
``stat_prior_polluted=true``: the cleaner must never use them as hard bounds.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable


def _load_chassis(path: str | Path | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path:
        return out
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        ch = str(r.get("char") or "")
        if ch:
            out[ch] = r
    return out


def _iter_stage3(stage3_path: str | Path | None, limit: int | None = None) -> Iterable[dict[str, Any]]:
    if not stage3_path:
        return
    p = Path(stage3_path)
    if not p.exists():
        return
    if p.is_file() and p.suffix.lower() in (".jsonl", ".ndjson"):
        emitted = 0
        for row in _iter_jsonl(p):
            yield row
            emitted += 1
            if limit is not None and int(limit) > 0 and emitted >= int(limit):
                break
        return
    try:
        import duckdb
    except Exception:
        if p.suffix == ".parquet" or p.is_dir():
            raise RuntimeError("duckdb is required to read Stage 3 parquet inputs")
        for row in _iter_jsonl(p):
            yield row
        return
    con = duckdb.connect()
    try:
        if os.environ.get("MOGU_DUCKDB_MEMORY_LIMIT"):
            con.execute(f"SET memory_limit='{os.environ['MOGU_DUCKDB_MEMORY_LIMIT']}'")
        if os.environ.get("MOGU_DUCKDB_THREADS"):
            con.execute(f"SET threads={int(os.environ['MOGU_DUCKDB_THREADS'])}")
        src = str(p / "**" / "*.parquet") if p.is_dir() else str(p)
        sql = (
            "SELECT char, script_category, component_slots_json, stroke_count_prior_json "
            f"FROM read_parquet('{src}', union_by_name=true) "
            "WHERE char IS NOT NULL ORDER BY script_category, char"
        )
        if limit is not None and int(limit) > 0:
            sql += f" LIMIT {int(limit)}"
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description]
        for tup in cur.fetchall():
            yield dict(zip(cols, tup))
    finally:
        con.close()


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                row = json.loads(line)
                if isinstance(row, dict):
                    yield row
            except json.JSONDecodeError:
                continue


def build_char_prior_snapshot(
    *,
    chassis_path: str | Path | None,
    stage3_path: str | Path | None,
    out_path: str | Path,
    limit: int | None = None,
) -> dict[str, Any]:
    """Write snapshot JSONL and return summary counts."""
    chassis = _load_chassis(chassis_path)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[str, str]] = set()
    seen_chars: set[str] = set()
    n_stage3 = 0
    n_chassis_only = 0
    with out_p.open("w", encoding="utf-8") as fh:
        for row in _iter_stage3(stage3_path, limit=limit):
            ch = str(row.get("char") or "")
            sc = str(row.get("script_category") or "").strip().lower()
            if not ch:
                continue
            key = (ch, sc)
            if key in seen:
                continue
            seen.add(key)
            seen_chars.add(ch)
            ch_row = chassis.get(ch) or {}
            slots_raw = row.get("component_slots_json")
            stats_raw = row.get("stroke_count_prior_json")
            try:
                slots = json.loads(slots_raw) if isinstance(slots_raw, str) else (slots_raw or [])
            except json.JSONDecodeError:
                slots = []
            try:
                stats = json.loads(stats_raw) if isinstance(stats_raw, str) else (stats_raw or None)
            except json.JSONDecodeError:
                stats = None
            rec = {
                "char": ch,
                "script": sc,
                "stroke_count": ch_row.get("stroke_count"),
                "source": "chassis_anchor+stage3_component_slots",
                "component_slots": slots if isinstance(slots, list) else [],
                "stat_stroke_prior": stats if isinstance(stats, dict) else None,
                "stat_prior_polluted": True,
            }
            fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            n_stage3 += 1
        for ch, ch_row in chassis.items():
            if limit is not None and int(limit) > 0 and (n_stage3 + n_chassis_only) >= int(limit):
                break
            if ch in seen_chars:
                continue
            rec = {
                "char": ch,
                "script": "",
                "stroke_count": ch_row.get("stroke_count"),
                "source": "chassis_only",
                "component_slots": [],
                "stat_stroke_prior": None,
                "stat_prior_polluted": True,
            }
            fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            n_chassis_only += 1
    return {
        "out": str(out_p),
        "rows_stage3": n_stage3,
        "rows_chassis_only": n_chassis_only,
        "chars_in_snapshot": len(seen_chars),
        "chassis_chars": len(chassis),
    }