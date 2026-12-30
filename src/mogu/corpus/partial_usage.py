"""Concrete consumption scopes for visually partial source glyphs.

Visual grading distinguishes:
* ``partial_stroke``: only a subset of strokes is reliable; downstream topology
  must run on the listed ``usable_stroke_ids`` (derived deterministically from
  Stage 1 geometry when not explicitly supplied).
* ``partial_detail``: topology is unusable, but brush details (width samples,
  pressure, ink tone/texture) remain valid for style priors.

This module derives auditable per-record scopes and aggregates statistics.  It
never promotes partial rows into whole-glyph production eligibility.
"""
from __future__ import annotations

import json
import math
import sqlite3
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

PARTIAL_GRADES = frozenset({"partial_stroke", "partial_detail"})
DETAIL_FIELDS = ("ink_tone", "width_samples", "pressure_profile", "brush_detail")
STROKE_FIELDS = ("stroke_centerline", "stroke_width", "pressure", "stroke_atoms", "style_delta")


def _load_json(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(str(raw))
    except Exception:
        return default


def _decode_strokes(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    try:
        if isinstance(raw, memoryview):
            raw = raw.tobytes()
        if isinstance(raw, str):
            raw = raw.encode("latin1")
        if isinstance(raw, (bytes, bytearray)):
            raw = zlib.decompress(bytes(raw))
        doc = json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw))
        return doc if isinstance(doc, list) else []
    except Exception:
        return []


def _stroke_points(st: dict[str, Any]) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for key in ("centerline_fine", "centerline_simplified", "body_samples", "turn_pts", "centerline_bezier"):
        seq = st.get(key)
        if isinstance(seq, list):
            for p in seq:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    try:
                        x, y = float(p[0]), float(p[1])
                        if math.isfinite(x) and math.isfinite(y):
                            pts.append((x, y))
                    except (TypeError, ValueError):
                        pass
    for key in ("entry_pt", "exit_pt"):
        p = st.get(key)
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            try:
                pts.append((float(p[0]), float(p[1])))
            except (TypeError, ValueError):
                pass
    return pts


def _bbox(pts: list[tuple[float, float]]) -> list[float] | None:
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [round(min(xs), 3), round(min(ys), 3), round(max(xs), 3), round(max(ys), 3)]


def _stroke_arc_len(pts: list[tuple[float, float]]) -> float:
    if len(pts) < 2:
        return 0.0
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def _valid_stroke_ids(strokes: list[dict[str, Any]]) -> list[int]:
    all_pts = [_stroke_points(st) for st in strokes]
    lens = [_stroke_arc_len(p) for p in all_pts]
    max_len = max(lens) if lens else 0.0
    if max_len <= 0:
        return []
    keep: list[int] = []
    for i, (pts, ln) in enumerate(zip(all_pts, lens)):
        if len(pts) < 2 or ln <= 0:
            continue
        # drop obvious specks/fragments: tiny arc span relative to the largest stroke
        if ln < max(1.5, max_len * 0.025):
            continue
        keep.append(i)
    return keep or [i for i, pts in enumerate(all_pts) if len(pts) >= 2]


def derive_usable_scope(
    record_id: str,
    *,
    char: str,
    script: str | None,
    visual_grade: str,
    strokes: list[dict[str, Any]],
    style_json: dict[str, Any] | None = None,
    explicit_stroke_ids: Iterable[int] | None = None,
    explicit_bboxes: Iterable[Any] | None = None,
) -> dict[str, Any]:
    grade = str(visual_grade or "").strip()
    n_strokes = len(strokes or [])
    base = {
        "record_id": record_id,
        "char": char,
        "script": script or "unknown",
        "visual_grade": grade,
        "total_strokes": n_strokes,
        "source": "derived_from_stage1",
    }
    if grade == "unusable":
        base.update({"usage_mode": "unusable", "usable_stroke_ids": [], "usable_bboxes_em": [],
                     "usable_fields": [], "detail_samples": {}})
        return base
    if grade not in PARTIAL_GRADES:
        # full glyph: every stroke usable, plus details
        all_ids = list(range(n_strokes))
        base.update({
            "usage_mode": "full",
            "usable_stroke_ids": all_ids,
            "usable_bboxes_em": [b for b in (_bbox(_stroke_points(st)) for st in (strokes or [])) if b],
            "usable_fields": list(STROKE_FIELDS) + list(DETAIL_FIELDS),
            "detail_samples": _detail_samples(strokes, style_json),
        })
        return base
    if grade == "partial_detail":
        if explicit_bboxes:
            bxs = []
            for b in explicit_bboxes:
                if isinstance(b, (list, tuple)) and len(b) == 4:
                    bxs.append([round(float(v), 3) for v in b])
        else:
            bxs = []
        base.update({
            "usage_mode": "detail_only",
            "usable_stroke_ids": [],
            "usable_bboxes_em": bxs,
            "usable_fields": list(DETAIL_FIELDS),
            "detail_samples": _detail_samples(strokes, style_json),
        })
        return base
    # partial_stroke
    explicit: list[int] = []
    for v in explicit_stroke_ids or []:
        try:
            iv = int(v)
        except (TypeError, ValueError):
            continue
        if 0 <= iv < n_strokes and iv not in explicit:
            explicit.append(iv)
    if explicit:
        ids = explicit
        source = "explicit"
    else:
        ids = _valid_stroke_ids(strokes or [])
        source = "derived_stage1_geometry"
    bxs: list[list[float]] = []
    for i in ids:
        if 0 <= i < n_strokes:
            b = _bbox(_stroke_points(strokes[i]))
            if b:
                bxs.append(b)
    if explicit_bboxes:
        for b in explicit_bboxes:
            if isinstance(b, (list, tuple)) and len(b) == 4:
                bxs.append([round(float(v), 3) for v in b])
    base.update({
        "usage_mode": "stroke_subset",
        "usable_stroke_ids": ids,
        "usable_bboxes_em": bxs,
        "usable_fields": list(STROKE_FIELDS) + ["ink_tone"],
        "detail_samples": _detail_samples(strokes, style_json, ids=ids),
        "scope_source": source,
    })
    return base


def _detail_samples(strokes: list[dict[str, Any]], style_json: dict[str, Any] | None, *, ids: list[int] | None = None) -> dict[str, Any]:
    sel = strokes if ids is None else [strokes[i] for i in ids if 0 <= i < len(strokes)]
    widths: list[float] = []
    pressures: list[float] = []
    for st in sel:
        if not isinstance(st, dict):
            continue
        for v in st.get("width_samples_em") or []:
            try:
                fv = float(v)
                if math.isfinite(fv) and fv > 0:
                    widths.append(fv)
            except (TypeError, ValueError):
                pass
        for v in st.get("pressure_envelope") or []:
            try:
                fv = float(v)
                if math.isfinite(fv):
                    pressures.append(fv)
            except (TypeError, ValueError):
                pass
    sj = style_json or {}
    ink_tone = {}
    for k in (
        "ink_density", "ink_tone_mean", "ink_tone_std", "ink_tone_contrast",
        "flying_white_ratio", "dry_brush_ratio", "thick_thin_ratio",
        "dryness_mean", "flying_silk_mean",
    ):
        if sj.get(k) is not None:
            try:
                ink_tone[k] = round(float(sj[k]), 5)
            except (TypeError, ValueError):
                pass
    out: dict[str, Any] = {"ink_tone": ink_tone, "n_width_samples": len(widths), "n_pressure_samples": len(pressures)}
    if widths:
        arr = np.asarray(widths, dtype=float)
        out["width_samples"] = {
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std()), 4),
            "p10": round(float(np.percentile(arr, 10)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
            "n": int(arr.size),
        }
    if pressures:
        arr = np.asarray(pressures, dtype=float)
        out["pressure_profile"] = {
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std()), 4),
            "n": int(arr.size),
        }
    return out


def summarize_scopes(scopes: Iterable[dict[str, Any]]) -> dict[str, Any]:
    total = 0
    by_grade: Counter = Counter()
    by_script: Counter = Counter()
    by_mode: Counter = Counter()
    partial_by_script: dict[str, Counter] = defaultdict(Counter)
    usable_stroke_counts: list[int] = []
    n_detail_samples = 0
    n_partial_with_usable_strokes = 0
    n_partial_detail_samples = 0
    for sc in scopes:
        total += 1
        g = str(sc.get("visual_grade") or "unknown")
        scri = str(sc.get("script") or "unknown")
        mode = str(sc.get("usage_mode") or "unknown")
        by_grade[g] += 1
        by_script[scri] += 1
        by_mode[mode] += 1
        if g in PARTIAL_GRADES:
            partial_by_script[scri][g] += 1
            if mode == "stroke_subset" and sc.get("usable_stroke_ids"):
                n_partial_with_usable_strokes += 1
                usable_stroke_counts.append(len(sc["usable_stroke_ids"]))
            if mode == "detail_only" and sc.get("detail_samples", {}).get("n_width_samples", 0) > 0:
                n_partial_detail_samples += 1
            if sc.get("detail_samples", {}).get("n_width_samples", 0) > 0:
                n_detail_samples += 1
    out = {
        "total_records": total,
        "by_visual_grade": dict(by_grade),
        "by_script": dict(by_script),
        "by_usage_mode": dict(by_mode),
        "partial_by_script": {k: dict(v) for k, v in sorted(partial_by_script.items())},
        "partial_stroke_with_usable_ids": n_partial_with_usable_strokes,
        "partial_with_width_detail_samples": n_detail_samples,
        "partial_detail_with_width_samples": n_partial_detail_samples,
    }
    if usable_stroke_counts:
        arr = np.asarray(usable_stroke_counts, dtype=float)
        out["partial_usable_stroke_ids"] = {
            "n": int(arr.size), "mean": round(float(arr.mean()), 3),
            "median": round(float(np.median(arr)), 3), "max": int(arr.max()),
        }
    return out


def _sqlite_row_stream(conn: sqlite3.Connection):
    conn.row_factory = sqlite3.Row
    cur = conn.execute(
        """SELECT s1.record_id, s1.char, s1.script, s1.stroke_keypoints_z, s1.style_json,
                  s0.metrics_json
           FROM corpus_stage1 s1 JOIN corpus_stage0 s0 ON s0.record_id = s1.record_id
           WHERE s1.status = 'ok' AND s0.metrics_json LIKE '%visual_source_grade%'"""
    )
    for r in cur:
        yield dict(r)


def _duckdb_row_stream(lake_dir: Path, *, batch_size: int = 2000):
    from mogu.store.analytics import connect_duckdb
    con = connect_duckdb(lake_dir, read_only=True)
    try:
        # Load only the compact visual-grade map for partial/unusable rows first,
        # then stream Stage 1 without a wide-row join (which can exhaust DuckDB's
        # memory limit because stroke_keypoints_z blobs are large).
        con.execute("SET preserve_insertion_order=false")
        con.execute("SET threads=2")
        grade_rows = con.execute(
            """SELECT record_id, metrics_json FROM corpus_stage0
               WHERE metrics_json LIKE '%visual_source_grade%'"""
        ).fetchall()
        grade_map: dict[str, str] = {}
        for rid, mjs in grade_rows:
            metrics = _load_json(mjs, {})
            vsg = metrics.get("visual_source_grade") if isinstance(metrics, dict) else None
            if isinstance(vsg, dict) and str(vsg.get("visual_grade") or "") in (PARTIAL_GRADES | {"unusable"}):
                grade_map[str(rid)] = str(mjs)
        del grade_rows
        cur = con.execute(
            """SELECT record_id, char, script, stroke_keypoints_z, style_json
               FROM corpus_stage1 WHERE status = 'ok'"""
        )
        cols = [d[0] for d in (cur.description or [])]
        while True:
            batch = cur.fetchmany(max(1, int(batch_size)))
            if not batch:
                break
            for r in batch:
                d = dict(zip(cols, r))
                rid = str(d.get("record_id"))
                if rid not in grade_map:
                    continue
                d["metrics_json"] = grade_map[rid]
                yield d
    finally:
        con.close()


def build_partial_scopes(
    db_path: str | Path,
    *,
    lake_dir: str | Path | None = None,
    stage_store: str = "auto",
    out_scopes: str | Path | None = None,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    db = Path(db_path)
    from mogu.store import lakehouse as _lh
    lake = _lh.resolve_stage_lake_dir(db, lake_dir, stage_store=stage_store)
    storage = "sqlite"
    conn_sqlite = None
    if lake is not None:
        lake = Path(lake).resolve()
        if _lh.table_exists_native(lake, "corpus_stage1"):
            row_iter = _duckdb_row_stream(lake)
            storage = "parquet-native"
        else:
            raise FileNotFoundError(f"native corpus_stage1 missing in {lake}")
    else:
        conn_sqlite = sqlite3.connect(str(db))
        row_iter = _sqlite_row_stream(conn_sqlite)
    scopes: list[dict[str, Any]] = []
    scopes_path = Path(out_scopes) if out_scopes else None
    fh = open(scopes_path, "w", encoding="utf-8") if scopes_path else None
    try:
        for r in row_iter:
            metrics = _load_json(r.get("metrics_json"), {})
            vsg = metrics.get("visual_source_grade") if isinstance(metrics, dict) else None
            if not isinstance(vsg, dict):
                continue
            grade = str(vsg.get("visual_grade") or "")
            if grade not in (PARTIAL_GRADES | {"unusable"}):
                continue
            scope = derive_usable_scope(
                str(r["record_id"]),
                char=str(r.get("char") or ""),
                script=r.get("script"),
                visual_grade=grade,
                strokes=_decode_strokes(r.get("stroke_keypoints_z")),
                style_json=_load_json(r.get("style_json"), {}),
                explicit_stroke_ids=vsg.get("usable_stroke_ids"),
                explicit_bboxes=vsg.get("usable_bboxes_em"),
            )
            scopes.append(scope)
            if fh:
                fh.write(json.dumps(scope, ensure_ascii=False, separators=(",", ":")) + "\n")
    finally:
        if fh:
            fh.close()
        if conn_sqlite is not None:
            conn_sqlite.close()
    summary = summarize_scopes(scopes)
    summary.update({
        "storage": storage,
        "scopes_written": len(scopes),
        "scopes_path": str(scopes_path) if scopes_path else None,
    })
    if out_json:
        Path(out_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
