"""Operational diagnostic metrics (auxiliary to visual acceptance)."""

from __future__ import annotations

from typing import Any

from mogu.store.repository import Repository


def compute_pipeline_diagnostics(repo: Repository) -> dict[str, Any]:
    """Summarize glyph acceptance, verdict distribution, and review queue stats from SQLite."""
    cur = repo.conn.cursor()
    total_glyphs = cur.execute("SELECT COUNT(*) FROM glyphs").fetchone()[0]
    accepted_glyphs = cur.execute("SELECT COUNT(*) FROM glyphs WHERE accepted = 1").fetchone()[0]
    verdict_rows = cur.execute(
        "SELECT role, verdict, COUNT(*) AS cnt FROM verdicts GROUP BY role, verdict"
    ).fetchall()
    verdict_breakdown: dict[str, dict[str, int]] = {}
    for row in verdict_rows:
        verdict_breakdown.setdefault(str(row["role"]), {})[str(row["verdict"])] = int(row["cnt"])

    return {
        "total_glyphs": int(total_glyphs),
        "accepted_glyphs": int(accepted_glyphs),
        "acceptance_rate": round(accepted_glyphs / max(1, total_glyphs), 4),
        "verdict_breakdown": verdict_breakdown,
    }
