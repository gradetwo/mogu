#!/usr/bin/env python3
"""Migrate mogu bulk stage tables from SQLite to Parquet-native lake storage.

Example::

    python scripts/migrate_stage_tables_to_parquet.py \
        --db os/v2/index.sqlite --lake os/v2/lake

The script is idempotent and safe to re-run.  By default it drops the migrated
tables from SQLite after verifying row counts and VACUUMs the database; pass
``--keep-sqlite`` to keep a rollback copy instead.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mogu.store import lakehouse as lh  # noqa: E402
from mogu.store.migrate_stage_tables import migrate_stage_tables, verify_migration  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", required=True, help="Path to os/v2/index.sqlite")
    p.add_argument("--lake", default=None, help="Lake directory (default: <db dir>/lake)")
    p.add_argument("--tables", nargs="*", default=None, help="Subset of stage tables (default: all)")
    p.add_argument("--keep-sqlite", action="store_true", help="Do not drop migrated tables from SQLite")
    p.add_argument("--no-vacuum", action="store_true", help="Skip VACUUM after dropping SQLite tables")
    p.add_argument("--no-reuse-legacy", action="store_true", help="Do not reuse fresh legacy tables/<t>.parquet")
    p.add_argument("--no-verify", action="store_true", help="Skip row-count verification")
    p.add_argument("--batch-size", type=int, default=5000)
    p.add_argument("--json", action="store_true", help="Print full JSON report")
    p.add_argument("--verify-only", action="store_true", help="Only verify an existing migration")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    db = Path(args.db).resolve()
    lake = Path(args.lake).resolve() if args.lake else lh.default_lake_dir(db)
    if args.verify_only:
        rep = verify_migration(db, lake)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0 if rep.get("ok") else 1
    rep = migrate_stage_tables(
        db, lake,
        tables=args.tables or None,
        drop_sqlite=not args.keep_sqlite,
        vacuum=not args.no_vacuum,
        batch_size=args.batch_size,
        reuse_legacy_parquet=not args.no_reuse_legacy,
        verify=not args.no_verify,
    )
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print(f"status={rep.get('status')} native_tables={len(rep.get('native_stage_tables') or [])} "
              f"elapsed={rep.get('elapsed_sec')}s")
        for t in rep.get("tables") or []:
            print(f"  {t['table']}: rows={t.get('rows')} bytes={t.get('bytes')} reused={t.get('reused')}")
        for err in rep.get("errors") or []:
            print(f"  ERROR {err}")
        if rep.get("sqlite_size_bytes_before") is not None:
            print(f"sqlite: {rep.get('sqlite_size_bytes_before')} -> "
                  f"{rep.get('sqlite_size_bytes_after_drop')} -> {rep.get('sqlite_size_bytes_after_vacuum')} bytes")
        print(f"report: {lake / 'migration_report.json'}")
    return 0 if rep.get("status") in ("migrated", "partial_kept_sqlite") else 1


if __name__ == "__main__":
    raise SystemExit(main())