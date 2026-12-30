"""Per-glyph visual grading at the *source* layer.

Automatic pixel gates (Stage 0) can only say "pass/review/fail"; a visually
audited glyph needs a richer, explicit decision about what may be reused.
This module defines that vocabulary and the registry sidecar consumed by the
corpus bridge and Stage 0 apply pass.

Tiers (ordered best -> worst):

* ``full_clean``    — visually verified, whole glyph is usable.
* ``full_minor``    — small noise/crop artifact, whole glyph is usable.
* ``partial_stroke``— only a subset of strokes/parts can be extracted after
                      repair; whole-glyph topology MUST NOT be used.
* ``partial_detail``— topology is unusable; only brush details (stroke width,
                      pressure, ink texture, local stroke fragments) may be
                      used as style/statistics evidence.
* ``unusable``      — beyond repair and not useful at all: register and drop.

Partial records carry an explicit ``usable_parts`` / ``usable_features`` list
so downstream stages consume *only* the declared usable portion instead of
silently feeding a corrupted glyph into medians, skeletons or font fallback.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

VISUAL_SOURCE_GRADES = (
    "full_clean",
    "full_minor",
    "partial_stroke",
    "partial_detail",
    "unusable",
)
GRADE_RANK = {g: i for i, g in enumerate(VISUAL_SOURCE_GRADES)}
FULL_GRADES = frozenset({"full_clean", "full_minor"})
PARTIAL_GRADES = frozenset({"partial_stroke", "partial_detail"})
UNUSABLE_GRADES = frozenset({"unusable"})
# Features that are meaningful even when the glyph topology is damaged.
DEFAULT_PARTIAL_FEATURES = {
    "partial_stroke": ("stroke_centerline", "stroke_width", "pressure", "local_stroke_fragment"),
    "partial_detail": ("stroke_width", "pressure", "ink_texture", "brush_detail"),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_visual_grade(record: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize one visual-grade registry record.

    Lookup keys accepted (at least one): ``glyph_id``, ``record_id``,
    ``source_id`` (optionally combined with ``char`` / ``script``).
    """
    rec = dict(record)
    grade = str(rec.get("visual_grade") or "").strip()
    if grade not in GRADE_RANK:
        raise ValueError(
            f"invalid visual_grade {grade!r}; expected one of {list(VISUAL_SOURCE_GRADES)}"
        )
    if not any(str(rec.get(k) or "").strip() for k in ("glyph_id", "record_id", "source_id")):
        raise ValueError("visual grade record requires glyph_id, record_id or source_id")
    rec["visual_grade"] = grade
    if rec.get("usable_stroke_ids") is not None:
        ids = rec.get("usable_stroke_ids")
        clean_ids: list[int] = []
        if isinstance(ids, list):
            for v in ids:
                if isinstance(v, bool):
                    continue
                try:
                    iv = int(v)
                except (TypeError, ValueError):
                    continue
                if iv >= 0 and iv not in clean_ids:
                    clean_ids.append(iv)
        rec["usable_stroke_ids"] = clean_ids
    if rec.get("usable_bboxes_em") is not None:
        bxs = rec.get("usable_bboxes_em")
        clean_b: list[list[float]] = []
        if isinstance(bxs, list):
            for b in bxs:
                if isinstance(b, (list, tuple)) and len(b) == 4:
                    try:
                        clean_b.append([float(x) for x in b])
                    except (TypeError, ValueError):
                        pass
        rec["usable_bboxes_em"] = clean_b
    if grade in FULL_GRADES:
        rec.setdefault("usable_scope", "full")
        rec.setdefault("usable_parts", [])
        rec.setdefault("usable_features", [])
    elif grade in PARTIAL_GRADES:
        rec.setdefault("usable_scope", "partial")
        rec.setdefault("usable_features", list(DEFAULT_PARTIAL_FEATURES[grade]))
        parts = rec.get("usable_parts")
        rec["usable_parts"] = list(parts) if isinstance(parts, list) else []
    else:
        rec.setdefault("usable_scope", "none")
        rec.setdefault("usable_parts", [])
        rec.setdefault("usable_features", [])
    rec.setdefault("reviewed_by", "visual_agent")
    rec.setdefault("reviewed_at", utc_now())
    return rec


def load_visual_grades(path: str | Path | None) -> list[dict[str, Any]]:
    """Load a JSONL registry, ignoring blank lines. Missing path -> empty list."""
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        out.append(normalize_visual_grade(json.loads(line)))
    return out


def _key_variants(row: dict[str, Any]) -> Iterable[tuple[str, str]]:
    gid = str(row.get("glyph_id") or "").strip()
    rid = str(row.get("record_id") or "").strip()
    sid = str(row.get("source_id") or "").strip()
    ch = str(row.get("char") or "").strip()
    sc = str(row.get("script") or row.get("effective_script") or "").strip().lower()
    if gid:
        yield ("glyph_id", gid)
    if rid:
        yield ("record_id", rid)
    if sid:
        if ch and sc:
            yield ("source_id_char_script", f"{sid}|{ch}|{sc}")
        if ch:
            yield ("source_id_char", f"{sid}|{ch}")
        yield ("source_id", sid)


def build_visual_grade_index(records: Iterable[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for raw in records:
        rec = normalize_visual_grade(raw)
        if rec.get("glyph_id"):
            index[("glyph_id", str(rec["glyph_id"]).strip())] = rec
        if rec.get("record_id"):
            index[("record_id", str(rec["record_id"]).strip())] = rec
        if rec.get("source_id"):
            sid = str(rec["source_id"]).strip()
            ch = str(rec.get("char") or "").strip()
            sc = str(rec.get("script") or "").strip().lower()
            if not ch:
                index[("source_id", sid)] = rec
            elif sc:
                index[("source_id_char_script", f"{sid}|{ch}|{sc}")] = rec
            else:
                index[("source_id_char", f"{sid}|{ch}")] = rec
    return index


def lookup_visual_grade(row: dict[str, Any], index: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any] | None:
    for key in _key_variants(row):
        hit = index.get(key)
        if hit is not None:
            return hit
    return None


def is_whole_glyph_usable(grade: str | None) -> bool:
    return grade in FULL_GRADES


def is_partial_usable(grade: str | None) -> bool:
    return grade in PARTIAL_GRADES


def is_unusable(grade: str | None) -> bool:
    return grade in UNUSABLE_GRADES


def apply_visual_grade_to_stage0_row(row: dict[str, Any], grade_record: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a Stage 0 row with visual-grade eligibility applied.

    * ``unusable`` -> production_eligible=0, reference_only=0, gate=FAIL, grade=C
      and ``visual_unusable:*`` defect tags; the record stays registered.
    * ``partial_*`` -> production_eligible=0, reference_only=1, gate=REVIEW and
      partial metadata; only the declared parts/features may be consumed.
    * ``full_*`` -> clears reference_only for provenance-eligible rows and marks
      visual gate PASS when there is no automatic fatal defect.
    """
    rec = normalize_visual_grade(grade_record)
    out = dict(row)
    grade = rec["visual_grade"]
    try:
        defects = json.loads(out.get("defect_tags_json") or "[]")
        if not isinstance(defects, list):
            defects = []
    except Exception:  # noqa: BLE001
        defects = []
    metrics: dict[str, Any] = {}
    try:
        raw_metrics = json.loads(out.get("metrics_json") or "{}")
        if isinstance(raw_metrics, dict):
            metrics = raw_metrics
    except Exception:  # noqa: BLE001
        pass
    metrics["visual_source_grade"] = {
        "visual_grade": grade,
        "usable_scope": rec.get("usable_scope", "none"),
        "usable_parts": rec.get("usable_parts", []),
        "usable_features": rec.get("usable_features", []),
        "usable_stroke_ids": rec.get("usable_stroke_ids"),
        "usable_bboxes_em": rec.get("usable_bboxes_em"),
        "discard_reasons": rec.get("discard_reasons", []),
        "reviewed_by": rec.get("reviewed_by"),
        "reviewed_at": rec.get("reviewed_at"),
        "evidence": rec.get("evidence", []),
    }
    out["metrics_json"] = json.dumps(metrics, ensure_ascii=False, separators=(",", ":"))
    if grade == "unusable":
        out["production_eligible"] = 0
        out["reference_only"] = 0
        out["visual_gate_status"] = "FAIL"
        out["quality_grade"] = "C"
        reasons = rec.get("discard_reasons") or ["visual_unreviewable"]
        for reason in reasons:
            tag = f"visual_unusable:{reason}"
            if tag not in defects:
                defects.append(tag)
    elif grade in PARTIAL_GRADES:
        out["production_eligible"] = 0
        out["reference_only"] = 1
        out["visual_gate_status"] = "REVIEW"
        tag = f"visual_{grade}"
        if tag not in defects:
            defects.append(tag)
    else:
        # Human/visual review confirmed the whole glyph; trust it over a soft
        # automatic REVIEW, but never override a hard automatic C/FAIL.
        if out.get("visual_gate_status") != "FAIL":
            out["visual_gate_status"] = "PASS"
            out["reference_only"] = 0
            if str(out.get("provenance_class") or "") in {
                "authentic", "copy_A", "copy_B", "imitation_A"
            }:
                out["production_eligible"] = 1
    out["defect_tags_json"] = json.dumps(defects, ensure_ascii=False, separators=(",", ":"))
    return out


def summarize_visual_grades(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    by_script: dict[str, Counter[str]] = {}
    by_char: dict[str, Counter[str]] = {}
    for raw in records:
        rec = normalize_visual_grade(raw)
        g = rec["visual_grade"]
        counts[g] += 1
        sc = str(rec.get("script") or "unknown")
        ch = str(rec.get("char") or "?")
        by_script.setdefault(sc, Counter())[g] += 1
        by_char.setdefault(ch, Counter())[g] += 1
    return {
        "total": sum(counts.values()),
        "by_grade": dict(counts),
        "by_script": {k: dict(v) for k, v in by_script.items()},
        "by_char": {k: dict(v) for k, v in sorted(by_char.items())},
    }


def write_visual_grade_registry(path: str | Path, records: Iterable[dict[str, Any]]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(normalize_visual_grade(r), ensure_ascii=False, separators=(",", ":")) for r in records]
    p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return p


def apply_visual_grades_to_stage0(
    conn: Any,
    records: Iterable[dict[str, Any]],
    *,
    commit: bool = True,
) -> dict[str, Any]:
    """Apply a visual-grade registry to existing SQLite ``corpus_stage0`` rows.

    ``conn`` is a sqlite3 connection with ``Row`` factory.  Only rows explicitly
    present in the registry are touched; unmatched registry records are counted
    so an operator can detect stale/mis-keyed identifiers.
    """
    recs = [normalize_visual_grade(r) for r in records]
    index = build_visual_grade_index(recs)
    counts: Counter[str] = Counter()
    rows = conn.execute("SELECT * FROM corpus_stage0").fetchall()
    for raw in rows:
        row = dict(raw)
        hit = lookup_visual_grade(row, index)
        if hit is None:
            continue
        updated = apply_visual_grade_to_stage0_row(row, hit)
        conn.execute(
            """UPDATE corpus_stage0
               SET quality_grade = ?, visual_gate_status = ?, production_eligible = ?,
                   reference_only = ?, defect_tags_json = ?, metrics_json = ?
               WHERE record_id = ?""",
            (
                updated.get("quality_grade"),
                updated.get("visual_gate_status"),
                int(updated.get("production_eligible") or 0),
                int(updated.get("reference_only") or 0),
                updated.get("defect_tags_json"),
                updated.get("metrics_json"),
                row.get("record_id"),
            ),
        )
        counts[hit["visual_grade"]] += 1
    matched_ids = {str(r["record_id"]) for r in recs if r.get("record_id")}
    # Count registry records that did not match any Stage 0 row.
    matched_count = sum(counts.values())
    counts["unmatched_registry_records"] = max(0, len(recs) - matched_count) if matched_ids else max(0, len(recs) - matched_count)
    if commit:
        conn.commit()
    return dict(counts)
