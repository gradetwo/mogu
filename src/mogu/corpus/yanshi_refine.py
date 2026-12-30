"""Optional yanshi-fit refinement for low-confidence Stage 1 skeletons.

The deterministic Stage 1 graph/merge/RDP/Bezier path stays the corpus-scale default.
This module identifies ambiguous or noisy records by geometry confidence and routes only
those samples through ``yanshi-fit fit-single``.  The refined IR is converted back to the
same Stage 1 stroke schema so Stage 2 / bridge / font consumers need no special case.
"""

from __future__ import annotations

import json
import math
import sqlite3
from mogu.store.db import connect as _db_connect
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from mogu.config import MoguConfig
from mogu.corpus.bridge import safe_filename
from mogu.corpus.geometry_confidence import score_stage1_geometry
from mogu.corpus.stage01 import crop_with_bbox, load_gray_image
from mogu.corpus.stroke_geometry import simplify_and_fit_em
from mogu.orchestrator.yanshi_cli import YanshiFitError, run_fit_single
from mogu.compose.constraints import build_agent_constraints, translate_constraints_for_yanshi
from mogu.vision.roles.stroke_repair_critic import run_stroke_repair_critic

_SCRIPT_CURVE_PARAMS = {
    "kai": (10.0, 16.0),
    "clerical": (10.0, 16.0),
    "seal": (10.0, 16.0),
    "running": (11.0, 18.0),
    "cursive": (12.0, 20.0),
}


def _script_params(script: str | None) -> tuple[float, float]:
    return _SCRIPT_CURVE_PARAMS.get(str(script or "kai").lower(), (10.0, 16.0))


def _resample_pts(pts: list[list[float]], n: int) -> list[list[float]]:
    if len(pts) <= 1 or n <= 1:
        return [list(pts[0])] if pts else []
    arr = np.asarray(pts, dtype=float)
    d = np.sqrt(((arr[1:] - arr[:-1]) ** 2).sum(axis=1))
    s = np.concatenate([[0.0], np.cumsum(d)])
    total = float(s[-1])
    if total <= 1e-9:
        return [list(pts[0]) for _ in range(n)]
    out: list[list[float]] = []
    for frac in np.linspace(0.0, 1.0, n):
        target = frac * total
        j = int(np.searchsorted(s, target, side="right") - 1)
        j = max(0, min(len(pts) - 2, j))
        seg = max(1e-9, float(s[j + 1] - s[j]))
        t = (target - float(s[j])) / seg
        p = arr[j] * (1.0 - t) + arr[j + 1] * t
        out.append([round(float(p[0]), 2), round(float(p[1]), 2)])
    return out


def _corner_points(pts: list[list[float]], angle_deg: float = 55.0) -> list[list[float]]:
    corners: list[list[float]] = []
    for i in range(1, len(pts) - 1):
        ax, ay = pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]
        bx, by = pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]
        na, nb = math.hypot(ax, ay), math.hypot(bx, by)
        if na < 1e-6 or nb < 1e-6:
            continue
        cosang = max(-1.0, min(1.0, (ax * bx + ay * by) / (na * nb)))
        if math.degrees(math.acos(cosang)) >= angle_deg:
            corners.append([round(float(pts[i][0]), 2), round(float(pts[i][1]), 2)])
    return corners


def yanshi_ir_to_stage1_strokes(ir_doc: dict[str, Any], *, script: str = "kai") -> list[dict[str, Any]]:
    """Convert a yanshi ``fit-single`` IR document into Stage 1 stroke keypoints."""
    glyphs = ir_doc.get("glyphs") if isinstance(ir_doc, dict) else None
    glyph = glyphs[0] if isinstance(glyphs, list) and glyphs else ir_doc
    strokes = (glyph or {}).get("strokes") or []
    rdp_eps, bez_tol = _script_params(script)
    out: list[dict[str, Any]] = []
    for idx, st in enumerate(strokes):
        if not isinstance(st, dict):
            continue
        center = st.get("centerline") or {}
        knots = center.get("knots") or []
        pts: list[list[float]] = []
        widths_l: list[float] = []
        widths_r: list[float] = []
        pressures: list[float] = []
        for k in knots:
            if not isinstance(k, dict):
                continue
            x, y = float(k.get("x_em", 0.0)), float(k.get("y_em", 0.0))
            pts.append([round(x, 2), round(y, 2)])
            widths_l.append(max(0.0, float(k.get("width_left_em", 0.0))))
            widths_r.append(max(0.0, float(k.get("width_right_em", 0.0))))
            pressures.append(max(0.0, float(k.get("pressure", 0.0))))
        if len(pts) < 2:
            # Fallback to flattened centerline fields if knots are absent.
            flat = st.get("centerline_em") or []
            pts = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in flat if isinstance(p, (list, tuple)) and len(p) >= 2]
        if len(pts) < 2:
            continue
        fit = simplify_and_fit_em(
            pts,
            rdp_epsilon_em=rdp_eps,
            bezier_error_em=bez_tol,
            corner_angle_deg=55.0,
        )
        simplified = fit.get("points") or pts
        bezier = fit.get("bezier") or []
        widths_all = [l + r for l, r in zip(widths_l, widths_r)]
        if len(widths_all) != len(pts):
            widths_all = [float(v) for v in (st.get("widths_em") or [])] or [20.0] * len(pts)
        # Sample width / pressure on the simplified centerline by arc-length fraction.
        if len(pts) >= 2 and len(widths_all) == len(pts):
            widths_s = _resample_values(pts, widths_all, max(2, min(12, len(simplified))))
            pressure_s = _resample_values(pts, pressures if len(pressures) == len(pts) else [1.0] * len(pts), 12)
        else:
            widths_s = [20.0] * max(2, len(simplified))
            pressure_s = [1.0] * 12
        pmean = float(np.mean(pressure_s)) if pressure_s else 1.0
        if not math.isfinite(pmean) or pmean <= 1e-6:
            pressure_s = [1.0] * 12
        else:
            pressure_s = [round(max(0.2, min(3.0, p / pmean)), 3) for p in pressure_s]
        chord = max(1e-6, math.hypot(simplified[-1][0] - simplified[0][0], simplified[-1][1] - simplified[0][1]))
        arc = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(simplified, simplified[1:]))
        out.append({
            "stroke_idx": idx,
            "stroke_class": str(st.get("kind") or "unknown"),
            "entry_pt": [round(float(simplified[0][0]), 2), round(float(simplified[0][1]), 2)],
            "body_samples": _resample_pts(simplified, 8),
            "turn_pts": fit.get("turn_pts") or _corner_points(simplified),
            "exit_pt": [round(float(simplified[-1][0]), 2), round(float(simplified[-1][1]), 2)],
            "pressure_envelope": [round(float(v), 3) for v in pressure_s[:12]],
            "r_left_mean": round(float(np.mean(widths_l)) if widths_l else float(np.mean(widths_s)) / 2.0, 2),
            "r_right_mean": round(float(np.mean(widths_r)) if widths_r else float(np.mean(widths_s)) / 2.0, 2),
            "chord_angle_deg": round(math.degrees(math.atan2(simplified[-1][1] - simplified[0][1], simplified[-1][0] - simplified[0][0])), 2),
            "arc_chord_ratio": round(arc / chord, 4),
            "width_samples_em": [round(float(v), 2) for v in widths_s],
            "centerline_simplified": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in simplified],
            "centerline_bezier": bezier,
            "centerline_fit": fit.get("fit") or {},
            "yanshi_refined": True,
        })
    return out


def _resample_values(pts: list[list[float]], vals: list[float], n: int) -> list[float]:
    if not vals:
        return [1.0] * n
    arr = np.asarray(vals, dtype=float)
    if len(arr) == 1:
        return [float(arr[0])] * n
    src = np.asarray(pts, dtype=float)
    d = np.sqrt(((src[1:] - src[:-1]) ** 2).sum(axis=1))
    s = np.concatenate([[0.0], np.cumsum(d)])
    total = float(s[-1])
    if total <= 1e-9:
        return [float(arr[0])] * n
    u = s / total
    xs = np.linspace(0.0, 1.0, n)
    return [float(v) for v in np.interp(xs, u, arr)]


def refine_stage1_with_yanshi(
    stroke_keypoints: list[dict[str, Any]],
    *,
    crop_image: str | Path,
    char: str,
    script: str,
    out_dir: str | Path,
    fit_bin: str = "yanshi-fit",
    work_size: int = 128,
    passes: int | None = 4,
    timeout_sec: int = 180,
    constraints_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run fit-single and return converted Stage 1 strokes + quality metadata."""
    ir_doc = run_fit_single(
        crop_image,
        char,
        script,
        out_dir,
        fit_bin=fit_bin,
        work_size=work_size,
        passes=passes,
        timeout_sec=timeout_sec,
        constraints_path=constraints_path,
    )
    new_strokes = yanshi_ir_to_stage1_strokes(ir_doc, script=script)
    glyphs = ir_doc.get("glyphs") if isinstance(ir_doc, dict) else None
    glyph = glyphs[0] if isinstance(glyphs, list) and glyphs else {}
    quality = glyph.get("quality") or {}
    return {
        "strokes": new_strokes,
        "ir_doc": ir_doc,
        "quality": quality,
        "ir_path": str(Path(out_dir) / "ir.json"),
    }


def _sqlite_main_path(conn: sqlite3.Connection) -> str:
    try:
        for _seq, name, fname in conn.execute("PRAGMA database_list").fetchall():
            if str(name) == "main" and fname:
                return str(fname)
    except Exception:
        pass
    return ""


def select_low_confidence_rows(
    conn: sqlite3.Connection,
    *,
    threshold: float = 0.58,
    limit: int = 8,
    chars: Iterable[str] | None = None,
    datasets: Iterable[str] | None = None,
    calligrapher: str | None = None,
    scan_limit: int = 20000,
    lake_dir: str | Path | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Scan Stage 1 rows, score geometry confidence, return worst ``limit`` below threshold.

    When ``lake_dir`` points at a native Parquet lake with ``corpus_stage1``, the
    join runs in DuckDB (native Stage 1 + SQLite control tables) and each
    candidate carries its full ``_stage1_row`` so ``--write`` can upsert the
    complete row back into Parquet.
    """
    where = ["s1.status = 'ok'", "s1.stroke_keypoints_z IS NOT NULL"]
    params: list[Any] = []
    chars = [str(c) for c in (chars or []) if str(c)]
    datasets = [str(d) for d in (datasets or []) if str(d)]
    if chars:
        where.append("s1.char IN (%s)" % ",".join("?" for _ in chars))
        params.extend(chars)
    if datasets:
        where.append("s1.dataset_id IN (%s)" % ",".join("?" for _ in datasets))
        params.extend(datasets)
    if calligrapher:
        where.append("s1.calligrapher = ?")
        params.append(str(calligrapher))
    native_rows = None
    if lake_dir is not None:
        from mogu.store import lakehouse as _lh
        lake = Path(lake_dir).resolve()
        if _lh.table_exists_native(lake, "corpus_stage1"):
            dbp = str(db_path or _sqlite_main_path(conn))
            if not dbp:
                raise RuntimeError("select_low_confidence_rows native mode needs db_path or a file-backed SQLite connection")
            qcon = _lh.open_query_connection(None, lake, include_sqlite=False)
            try:
                # Scan only Stage 1 scoring columns with no SQLite control-table
                # joins; controls (bbox/image path) and full Stage 1 rows are
                # hydrated for the few returned candidates only.  Joining
                # corpus_characters/images before ORDER BY + LIMIT forced DuckDB
                # to materialize the controls for every scanned row.
                sql_native = (
                    "SELECT s1.record_id, s1.source_id, s1.dataset_id, s1.char, s1.script, "
                    "s1.calligrapher, s1.stroke_count, s1.structural_json, s1.style_json, "
                    "s1.stroke_keypoints_z "
                    "FROM corpus_stage1 s1 "
                    "WHERE " + " AND ".join(where) + " ORDER BY s1.record_id LIMIT ?"
                )
                cur = qcon.execute(sql_native, params + [int(scan_limit)])
                cols = [str(d[0]) for d in (cur.description or [])]
                native_rows = [dict(zip(cols, r)) for r in cur.fetchall()]
            finally:
                qcon.close()
    if native_rows is None:
        conn.row_factory = sqlite3.Row
        sql = (
            "SELECT s1.record_id, s1.source_id, s1.dataset_id, s1.char, s1.script, s1.calligrapher, "
            "s1.stroke_count, s1.structural_json, s1.style_json, s1.stroke_keypoints_z, "
            "c.bbox_norm_json, im.local_relpath "
            "FROM corpus_stage1 s1 "
            "JOIN corpus_characters c ON c.record_id = s1.record_id "
            "JOIN corpus_images im ON im.source_id = s1.source_id "
            "WHERE " + " AND ".join(where) + " LIMIT ?"
        )
        native_rows = conn.execute(sql, params + [int(scan_limit)])
    stage1_cols: list[str] = []
    if lake_dir is not None:
        from mogu.store import lakehouse as _lh_cols
        stage1_cols = list(_lh_cols.read_table_meta(Path(lake_dir).resolve(), "corpus_stage1").get("columns") or [])
    candidates: list[dict[str, Any]] = []
    for row in native_rows:
        try:
            structural = json.loads(row["structural_json"]) if row["structural_json"] else {}
        except Exception:
            continue
        conf = structural.get("geometry_confidence") if isinstance(structural, dict) else None
        if isinstance(conf, dict) and "score" in conf:
            if float(conf.get("score", 0.0)) >= float(threshold):
                continue
        try:
            raw_z = row["stroke_keypoints_z"]
            if isinstance(raw_z, memoryview):
                raw_z = raw_z.tobytes()
            elif isinstance(raw_z, str):
                raw_z = raw_z.encode("latin1")
            strokes = json.loads(zlib.decompress(raw_z).decode("utf-8"))
        except Exception:
            continue
        if not isinstance(strokes, list) or not strokes:
            continue
        if not isinstance(conf, dict) or "score" not in conf:
            conf = score_stage1_geometry(strokes, structural)
        score = float(conf.get("score", 0.0))
        row_keys = set(row.keys())
        if score < float(threshold):
            candidates.append({
                "record_id": row["record_id"],
                "source_id": row["source_id"],
                "dataset_id": row["dataset_id"],
                "char": row["char"],
                "script": row["script"],
                "calligrapher": row["calligrapher"],
                "stroke_count": int(row["stroke_count"] or len(strokes)),
                "strokes": strokes,
                "structural": structural,
                "style_json": row["style_json"],
                "bbox_norm": json.loads(row["bbox_norm_json"]) if ("bbox_norm_json" in row_keys and row["bbox_norm_json"]) else None,
                "local_relpath": row["local_relpath"] if ("local_relpath" in row_keys) else None,
                "confidence": conf,
            })
    candidates.sort(key=lambda c: (float(c["confidence"].get("score", 0.0)), c["record_id"]))
    selected = candidates[: max(1, int(limit))]
    if lake_dir is not None and stage1_cols and selected:
        from mogu.store import lakehouse as _lh_hydrate
        lake_h = Path(lake_dir).resolve()
        if _lh_hydrate.table_exists_native(lake_h, "corpus_stage1"):
            dbp_h = str(db_path or _sqlite_main_path(conn))
            if dbp_h:
                qcon_h = _lh_hydrate.open_query_connection(dbp_h, lake_h, include_sqlite=True)
                try:
                    rids = [str(c["record_id"]) for c in selected]
                    full_rows: dict[str, dict[str, Any]] = {}
                    for i in range(0, len(rids), 500):
                        chunk_ids = rids[i:i + 500]
                        ph = ",".join("?" for _ in chunk_ids)
                        cur = qcon_h.execute(
                            "SELECT s1.*, c.bbox_norm_json AS _ctrl_bbox, im.local_relpath AS _ctrl_relpath "
                            "FROM corpus_stage1 s1 "
                            "JOIN corpus_characters c ON c.record_id = s1.record_id "
                            "JOIN corpus_images im ON im.source_id = s1.source_id "
                            f"WHERE s1.record_id IN ({ph})",
                            chunk_ids,
                        )
                        cols = [str(d[0]) for d in (cur.description or [])]
                        for r in cur.fetchall():
                            d = dict(zip(cols, r))
                            full_rows[str(d.get("record_id") or r[0])] = d
                    for c in selected:
                        full = full_rows.get(str(c["record_id"]))
                        if not full:
                            continue
                        c["_stage1_row"] = {k: full.get(k) for k in stage1_cols}
                        if full.get("_ctrl_bbox"):
                            c["bbox_norm"] = json.loads(full["_ctrl_bbox"])
                        if full.get("_ctrl_relpath") is not None:
                            c["local_relpath"] = full["_ctrl_relpath"]
                finally:
                    qcon_h.close()
    return selected


def run_refine_low_confidence(
    cfg: MoguConfig,
    *,
    db_path: str | Path,
    cache_dir: str | Path,
    threshold: float = 0.58,
    limit: int = 8,
    chars: Iterable[str] | None = None,
    datasets: Iterable[str] | None = None,
    calligrapher: str | None = None,
    scan_limit: int = 20000,
    write: bool = False,
    fit_bin: str | None = None,
    work_size: int = 128,
    passes: int | None = 4,
    run_dir: str | Path | None = None,
    progress: bool = True,
    lake_dir: str | Path | None = None,
    stage_store: str = "auto",
    agent_provider: Any | None = None,
    agent_rounds: int = 2,
) -> dict[str, Any]:
    """Run yanshi-fit on low-confidence Stage 1 rows; optionally update ``corpus_stage1``.

    In native Parquet-lake mode, Stage 1 is read through DuckDB (joined with
    SQLite control tables) and accepted refinements are upserted as complete
    Stage 1 rows into the native table, followed by a typed-projection refresh.
    """
    db = Path(db_path)
    from mogu.store import lakehouse as _lh
    lake = _lh.resolve_stage_lake_dir(db, lake_dir, stage_store=stage_store)
    native_mode = False
    if lake is not None:
        lake = Path(lake).resolve()
        if _lh.table_exists_native(lake, "corpus_stage1"):
            native_mode = True
        else:
            raise FileNotFoundError(
                f"stage_store requested native lake at {lake} but native corpus_stage1 is missing"
            )
    cache = Path(cache_dir)
    fit_bin = fit_bin or cfg.yanshi.fit_bin
    out_root = Path(run_dir) if run_dir else (cfg.paths.runs / "stage1_yanshi_refine")
    out_root.mkdir(parents=True, exist_ok=True)
    conn = _db_connect(db)
    try:
        rows = select_low_confidence_rows(
            conn,
            threshold=threshold,
            limit=limit,
            chars=chars,
            datasets=datasets,
            calligrapher=calligrapher,
            scan_limit=scan_limit,
            lake_dir=lake if native_mode else None,
            db_path=db,
        )
        results: list[dict[str, Any]] = []
        native_updates: list[dict[str, Any]] = []
        page_cache: dict[str, Any] = {}
        page_order: list[str] = []
        # Group rows by source image path to maximize full-page decode reuse
        rows = sorted(rows, key=lambda r: str(r.get("local_relpath") or ""))
        for row in rows:
            rec = row["record_id"]
            entry: dict[str, Any] = {
                "record_id": rec,
                "char": row["char"],
                "script": row["script"],
                "calligrapher": row["calligrapher"],
                "confidence_before": row["confidence"],
                "stroke_count_before": row["stroke_count"],
                "status": "skipped",
            }
            if progress:
                print(f"[yanshi-refine] {rec} {row['char']} score={row['confidence']['score']} strokes={row['stroke_count']}", flush=True)
            relpath = row.get("local_relpath")
            if not relpath:
                entry["error"] = "image_missing"
                results.append(entry)
                continue
            rel_key = str(relpath)
            if rel_key in page_cache:
                gray = page_cache[rel_key]
            else:
                gray = load_gray_image(cache / relpath)
                page_cache[rel_key] = gray
                page_order.append(rel_key)
                if len(page_order) > 4:
                    evict = page_order.pop(0)
                    page_cache.pop(evict, None)
            if gray is None:
                entry["error"] = "image_missing"
                results.append(entry)
                continue
            crop, _clip, _meta = crop_with_bbox(gray, row.get("bbox_norm"))
            if crop is None or getattr(crop, "size", 0) == 0:
                entry["error"] = "crop_invalid"
                results.append(entry)
                continue
            crop_path = out_root / f"{safe_filename(str(rec))}_crop.png"
            Image.fromarray(crop).convert("RGB").save(crop_path)
            rdir = out_root / safe_filename(str(rec))
            agent_meta: dict[str, Any] = {"enabled": bool(agent_provider is not None), "rounds": []}
            cur_strokes = list(row["strokes"])
            cur_conf = row["confidence"]
            cur_struct = dict(row["structural"] or {})
            refined: dict[str, Any] | None = None
            new_strokes: list[dict[str, Any]] = []
            conf_new: dict[str, Any] | None = None
            structural_new: dict[str, Any] = {}
            accept = False
            rejected_reason: str | None = None
            max_rounds = max(1, int(agent_rounds)) if agent_provider is not None else 1
            for _round in range(1, max_rounds + 1):
                constraints_path: Path | None = None
                propose_verdict: dict[str, Any] | None = None
                try:
                    if agent_provider is not None:
                        propose_verdict = run_stroke_repair_critic(
                            agent_provider,
                            crop_path=crop_path,
                            strokes=cur_strokes,
                            char=row["char"],
                            script=row["script"],
                            mode="propose",
                            out_dir=rdir / "agent",
                            glyph_id=str(rec),
                            metrics_before=cur_conf,
                            round_num=_round,
                        )
                        ir_min = {
                            "char": row["char"], "script": row["script"],
                            "strokes": [{"stroke_index": i} for i in range(len(cur_strokes))],
                        }
                        wm_path = rdir / f"agent_weight_map_r{_round}.png"
                        c_doc, _needs_review = build_agent_constraints(
                            propose_verdict, ir_min, wm_path, global_hints={}
                        )
                        y_doc, dropped_c = translate_constraints_for_yanshi(c_doc, ir_doc=ir_min)
                        has_action = bool(c_doc.get("stroke_constraints") or c_doc.get("topology_actions"))
                        agent_meta["rounds"].append({
                            "round": _round,
                            "propose_verdict_id": propose_verdict.get("verdict_id"),
                            "propose_verdict": propose_verdict.get("verdict"),
                            "n_defects": len(propose_verdict.get("defects") or []),
                            "n_stroke_constraints": len(c_doc.get("stroke_constraints") or []),
                            "n_topology_actions": len(c_doc.get("topology_actions") or []),
                            "dropped_constraints": dropped_c,
                        })
                        if not has_action:
                            rejected_reason = "agent_no_valid_constraint"
                            break
                        constraints_path = rdir / f"agent_constraints_r{_round}.json"
                        constraints_path.write_text(
                            json.dumps(y_doc, ensure_ascii=False, indent=2), encoding="utf-8"
                        )
                    refined = refine_stage1_with_yanshi(
                        cur_strokes,
                        crop_image=crop_path,
                        char=row["char"],
                        script=row["script"],
                        out_dir=rdir if agent_provider is None else (rdir / f"round_{_round}"),
                        fit_bin=fit_bin,
                        work_size=work_size,
                        passes=passes,
                        constraints_path=constraints_path,
                    )
                except (YanshiFitError, Exception) as exc:
                    entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
                    results.append(entry)
                    break
                new_strokes = [dict(st, yanshi_refined=True) for st in (refined.get("strokes") or [])]
                structural_new = dict(cur_struct or {})
                conf_new = score_stage1_geometry(
                    new_strokes,
                    structural_new,
                    skeleton_stats={"stroke_geometry": {
                        "expected_stroke_count": cur_conf.get("expected_strokes"),
                        "chains_before_normalize": len(new_strokes),
                        "merges": 0,
                        "drops": 0,
                        "spurs_pruned": 0,
                    }},
                )
                structural_new["geometry_confidence"] = conf_new
                structural_new["yanshi_refine"] = {
                    "source": "yanshi-fit fit-single",
                    "refined_at": datetime.now(timezone.utc).isoformat(),
                    "ir_path": refined["ir_path"],
                    "confidence_before": cur_conf.get("score"),
                    "confidence_after": conf_new.get("score"),
                    "quality": (refined.get("quality") or {}).get("metrics") or {},
                    "agent": {
                        "propose_verdict_id": (propose_verdict or {}).get("verdict_id"),
                        "rounds": agent_meta["rounds"],
                    },
                }
                if "benchmark_stroke_count" in structural_new and structural_new.get("benchmark_stroke_count") is not None:
                    structural_new["stroke_count_delta"] = len(new_strokes) - int(structural_new["benchmark_stroke_count"])
                exp_n = conf_new.get("expected_strokes") or cur_conf.get("expected_strokes")
                old_err = abs(len(cur_strokes) - int(exp_n)) if exp_n else 0
                new_err = abs(len(new_strokes) - int(exp_n)) if exp_n else 0
                count_not_worse = new_err <= old_err
                conf_before_neutral = score_stage1_geometry(
                    cur_strokes,
                    cur_struct,
                    skeleton_stats={"stroke_geometry": {
                        "expected_stroke_count": cur_conf.get("expected_strokes"),
                        "chains_before_normalize": len(cur_strokes),
                        "merges": 0,
                        "drops": 0,
                        "spurs_pruned": 0,
                    }},
                )
                score_improved = float(conf_new.get("score", 0.0)) > float(conf_before_neutral.get("score", 0.0)) + 1e-4
                accept = bool(new_strokes) and score_improved and count_not_worse
                rejected_reason = None
                if not accept:
                    rejected_reason = (
                        f"stroke_count_worse:{len(cur_strokes)}->{len(new_strokes)} vs expected {exp_n}"
                        if not count_not_worse else "no_confidence_gain"
                    )
                if agent_provider is not None and accept:
                    review = run_stroke_repair_critic(
                        agent_provider,
                        crop_path=crop_path,
                        strokes=cur_strokes,
                        char=row["char"],
                        script=row["script"],
                        mode="review",
                        out_dir=rdir / "agent",
                        glyph_id=str(rec),
                        candidate_strokes=new_strokes,
                        metrics_before=cur_conf,
                        metrics_after=conf_new,
                        round_num=_round,
                    )
                    structural_new.setdefault("yanshi_refine", {})["agent"]["review_verdict_id"] = review.get("verdict_id")
                    structural_new["yanshi_refine"]["agent"]["review_verdict"] = review.get("verdict")
                    agent_meta["rounds"][-1]["review_verdict_id"] = review.get("verdict_id")
                    agent_meta["rounds"][-1]["review_verdict"] = review.get("verdict")
                    agent_meta["rounds"][-1]["review_reason"] = review.get("reason")
                    if str(review.get("verdict") or "").lower() != "accept":
                        accept = False
                        rejected_reason = f"agent_review_{review.get('verdict')}"
                if accept:
                    break
                if _round < max_rounds and agent_provider is not None and rejected_reason != "agent_no_valid_constraint":
                    # Carry the improved-but-not-yet-accepted skeleton into the next
                    # bounded round so the agent can repair remaining defects.
                    if new_strokes and conf_new and float(conf_new.get("score", 0.0)) >= float(cur_conf.get("score", 0.0)):
                        cur_strokes = new_strokes
                        cur_conf = conf_new
                        cur_struct = structural_new
                    continue
                if structural_new.get("yanshi_refine") is not None:
                    structural_new["yanshi_refine"]["rejected_reason"] = rejected_reason
                break
            else:
                pass
            if entry.get("error"):
                continue
            if refined is None or conf_new is None:
                if rejected_reason:
                    entry["status"] = "rejected_no_gain"
                    entry["rejected_reason"] = rejected_reason
                else:
                    entry["error"] = "agent_no_candidate"
                results.append(entry)
                continue
            entry.update({
                "status": "refined" if accept else "rejected_no_gain",
                "confidence_after": conf_new,
                "stroke_count_after": len(new_strokes),
                "ir_path": (refined or {}).get("ir_path"),
                "quality": ((refined or {}).get("quality") or {}).get("metrics") or {},
                "agent": agent_meta if agent_provider is not None else None,
            })
            if rejected_reason:
                entry["rejected_reason"] = rejected_reason
            if accept:
                compressed_strokes = zlib.compress(
                    json.dumps(new_strokes, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), 6
                )
                structural_text = json.dumps(structural_new, ensure_ascii=False, separators=(",", ":"))
                entry["_new_row"] = {
                    "record_id": rec,
                    "stroke_count": len(new_strokes),
                    "stroke_keypoints_z": compressed_strokes,
                    "structural_json": structural_text,
                }
                if native_mode and write:
                    hydrated = row.get("_stage1_row")
                    if not isinstance(hydrated, dict) or not hydrated:
                        entry["status"] = "error"
                        entry["error"] = "stage1_row_hydration_missing"
                    else:
                        base = dict(hydrated)
                        base.update({
                            "record_id": rec,
                            "stroke_count": len(new_strokes),
                            "stroke_keypoints_z": compressed_strokes,
                            "structural_json": structural_text,
                        })
                        native_updates.append(base)
            results.append(entry)
        written_rows = 0
        if write:
            if native_mode:
                if native_updates and lake is not None:
                    writer = _lh.ParquetStageWriter(
                        lake, db, "corpus_stage1", mode="upsert", primary_key=("record_id",),
                    )
                    for i in range(0, len(native_updates), 500):
                        writer.append(native_updates[i:i + 500])
                    written_rows = len(native_updates)
                    # Append-only parts keep small refinements cheap; compact once
                    # part count crosses the threshold and refresh derived views.
                    try:
                        _lh.maybe_compact_table(lake, "corpus_stage1", min_parts=8)
                    except Exception:
                        pass
                    _lh.refresh_typed_projections(lake, db_path=db, tables=("corpus_stage1_features",))
                    _lh.refresh_lake_duckdb(lake, db_path=None)
                    _lh.update_lake_manifest(lake, db_path=db, native_tables=_lh.native_table_names(lake))
                for e in results:
                    e.pop("_new_row", None)
            else:
                for e in results:
                    nr = e.pop("_new_row", None)
                    if not nr:
                        continue
                    conn.execute(
                        "UPDATE corpus_stage1 SET stroke_count=?, stroke_keypoints_z=?, structural_json=? WHERE record_id=?",
                        (nr["stroke_count"], nr["stroke_keypoints_z"], nr["structural_json"], nr["record_id"]),
                    )
                    written_rows += 1
                conn.commit()
        else:
            for e in results:
                e.pop("_new_row", None)
    finally:
        conn.close()
    summary = {
        "threshold": threshold,
        "limit": limit,
        "scanned_scope": "corpus_stage1",
        "write": bool(write),
        "written_rows": written_rows,
        "stage1_storage": "parquet-native" if native_mode else "sqlite",
        "candidates": len(rows),
        "refined": sum(1 for r in results if r.get("status") == "refined"),
        "rejected": sum(1 for r in results if r.get("status") == "rejected_no_gain"),
        "errors": sum(1 for r in results if r.get("error")),
        "run_dir": str(out_root),
        "results": results,
    }
    out_json = out_root / "summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary