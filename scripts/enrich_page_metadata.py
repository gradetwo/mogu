#!/usr/bin/env python3
"""Fill page-level metadata gaps and export one row per source image."""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mogu.corpus.page_enrichment import (  # noqa: E402
    apply_visual_labels,
    build_lexicon,
    collect_page_rows,
    enrich_row,
    export_enrichment,
    load_visual_script_labels,
    write_enrichment,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=str(ROOT / "os" / "v2" / "index.sqlite"))
    ap.add_argument("--out-dir", default=str(ROOT / "os" / "v2" / "enrichment"))
    ap.add_argument("--dataset", action="append", default=None)
    ap.add_argument("--apply", action="store_true", help="write enrichment table and backfill high-confidence source fields")
    ap.add_argument("--visual-labels", default=None, help="JSON map source_id -> script from visual review (fills only missing scripts)")
    ap.add_argument("--no-export", action="store_true")
    args = ap.parse_args()

    dataset_ids = args.dataset or ["gtang666/CalliTrain", "gtang666/CalliBench"]
    from mogu.store import lakehouse as _lh
    if _lh.resolve_stage_lake_dir(args.db, None, stage_store="auto") is not None:
        print(
            "ERROR: page enrichment joins corpus_stage2 in SQLite, but this database has been "
            "migrated to the Parquet-native stage lake. Run it before the cutover, or extend "
            "collect_page_rows to query DuckDB lake views.",
            file=sys.stderr,
        )
        return 2
    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    lexicon = build_lexicon(conn)
    raw_rows = collect_page_rows(conn, dataset_ids)
    visual_applied = 0
    if args.visual_labels:
        visual_applied = apply_visual_labels(raw_rows, load_visual_script_labels(args.visual_labels))
    rows = [enrich_row(r, lexicon) for r in raw_rows]
    summary = {
        "dataset_ids": dataset_ids,
        "pages": len(rows),
        "author_filled": sum(bool(r.get("author")) for r in rows),
        "author_existing": sum(r.get("author_source") == "existing" for r in rows),
        "author_from_text": sum(str(r.get("author_source") or "").startswith("text_") for r in rows),
        "author_guess_candidates": sum(bool(r.get("author_guess")) for r in rows),
        "dynasty_filled": sum(bool(r.get("dynasty")) for r in rows),
        "work_title_filled": sum(bool(r.get("work_title")) for r in rows),
        "script_filled": sum(bool(r.get("script")) for r in rows),
        "script_visual_review": sum(r.get("script_source") == "visual_review" for r in rows),
        "visual_labels_applied": visual_applied,
        "layout_filled": sum(bool(r.get("layout")) for r in rows),
    }
    if args.apply:
        summary.update(write_enrichment(conn, rows, apply=True))
        conn.commit()
    if not args.no_export:
        summary["exports"] = export_enrichment(rows, Path(args.out_dir))
        (Path(args.out_dir) / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    conn.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
