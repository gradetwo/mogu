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
        "visual_refine_loop": compute_visual_loop_metrics(repo),
    }


def compute_visual_loop_metrics(repo: Repository) -> dict[str, Any]:
    """Summarize fit_critic multi-round visual refinement outcomes (pass@round, score gains)."""
    cur = repo.conn.cursor()
    rows = cur.execute(
        "SELECT glyph_id, round, verdict, overall_score FROM verdicts "
        "WHERE role IN ('fit_critic','style_auditor','blind_rank') ORDER BY glyph_id, round, created_at"
    ).fetchall()
    by_round: dict[int, dict[str, Any]] = {}
    first_seen: dict[str, int] = {}
    first_pass: dict[str, int] = {}
    score_by_glyph_round: dict[str, list[tuple[int, float]]] = {}
    for r in rows:
        gid = str(r["glyph_id"] or "")
        rnd = int(r["round"] or 1)
        verdict = str(r["verdict"] or "").lower()
        bucket = by_round.setdefault(rnd, {"verdicts": 0, "passes": 0, "score_sum": 0.0, "score_n": 0})
        bucket["verdicts"] += 1
        if verdict == "pass":
            bucket["passes"] += 1
        if r["overall_score"] is not None:
            bucket["score_sum"] += float(r["overall_score"])
            bucket["score_n"] += 1
        first_seen[gid] = max(first_seen.get(gid, rnd), rnd)
        if verdict == "pass" and gid not in first_pass:
            first_pass[gid] = rnd
        if r["overall_score"] is not None:
            score_by_glyph_round.setdefault(gid, []).append((rnd, float(r["overall_score"])))
    rounds_summary = {
        str(rnd): {
            "verdicts": b["verdicts"],
            "passes": b["passes"],
            "pass_rate": round(b["passes"] / max(1, b["verdicts"]), 4),
            "avg_overall": round(b["score_sum"] / b["score_n"], 2) if b["score_n"] else None,
        }
        for rnd, b in sorted(by_round.items())
    }
    gains: list[float] = []
    for pts in score_by_glyph_round.values():
        if len(pts) >= 2:
            pts_sorted = sorted(pts, key=lambda x: x[0])
            gains.append(pts_sorted[-1][1] - pts_sorted[0][1])
    return {
        "verdict_rows": len(rows),
        "rounds": rounds_summary,
        "avg_rounds_to_pass": round(sum(first_pass.values()) / len(first_pass), 3) if first_pass else None,
        "avg_score_gain_first_to_last": round(sum(gains) / len(gains), 2) if gains else 0.0,
        "glyphs_with_iterations": len(gains),
    }
