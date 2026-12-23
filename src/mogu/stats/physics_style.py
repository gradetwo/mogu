"""L2 master physics-prior enhancement via yanshi-fit plate fitting.

Image-space statistics in ``style_pack.json`` capture geometry/ink appearance; this module
adds a small, reproducible sample of ``yanshi-fit fit-plate`` runs on master exemplars to
estimate brush physics that pixels alone do not expose directly:
  - nib angle / nib aspect ratio / side-brush ratio;
  - pressure, speed, dwell and roll distributions;
  - water load, dry-edge crispness, tip/belly ink;
  - fitted entry/exit/corner style frequencies and fit quality.
The resulting ``physics_prior`` is persisted in ``physics_prior.json`` and optionally
embedded in the L2 style pack.  ``build_style_fit_request`` consumes it through material
bounds so yanshi-fit's material solver and candidate ranking use real fitted physics.
"""

from __future__ import annotations

import json
import math
import sqlite3
from mogu.store.db import connect as _db_connect
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from mogu.config import MoguConfig
from mogu.corpus.stage01 import crop_with_bbox, load_gray_image
from mogu.orchestrator.yanshi_cli import YanshiFitError, run_fit_plate
from mogu.stats.robust import robust_summary

SCHEMA_VERSION = "physics-prior/1.0"


def _finite(v: Any) -> float | None:
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _bump(counter: Counter, key: Any, weight: float = 1.0) -> None:
    k = str(key or "").strip()
    if k:
        counter[k] += float(weight)


def _distribution(counter: Counter) -> dict[str, dict[str, float]]:
    total = sum(counter.values())
    if total <= 0:
        return {}
    return {
        k: {"count": int(v), "ratio": round(float(v) / total, 4)}
        for k, v in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    }


def extract_physics_observation(ir_doc: dict[str, Any], *, char: str = "", record_id: str = "") -> dict[str, Any]:
    """Extract one fit-plate/fit-single IR document into a flat observation bundle."""
    glyphs = ir_doc.get("glyphs") if isinstance(ir_doc, dict) else None
    glyph_list = [g for g in glyphs if isinstance(g, dict)] if isinstance(glyphs, list) else []
    if not glyph_list and isinstance(ir_doc, dict):
        glyph_list = [ir_doc]

    obs: dict[str, Any] = {
        "record_id": record_id,
        "char": char,
        "glyph_count": len(glyph_list),
        "material": {},
        "kinematics": {},
        "quality": {},
        "styles": {"entry": {}, "exit": {}, "corner": {}, "connection": {}},
        "stroke_count": 0,
    }
    mat = ir_doc.get("material") if isinstance(ir_doc, dict) else None
    mat_sources: list[dict[str, Any]] = []
    if isinstance(mat, dict):
        mat_sources.append(mat)
    for g in glyph_list:
        gm = g.get("material") if isinstance(g, dict) else None
        if isinstance(gm, dict):
            mat_sources.append(gm)
    material_out: dict[str, list[float]] = {}
    brush_names: Counter = Counter()
    for m in mat_sources:
        fm = m.get("fitted_material") if isinstance(m.get("fitted_material"), dict) else None
        sources = (m, fm) if (fm is not None and fm is not m) else (m,)
        for src in sources:
            if not isinstance(src, dict):
                continue
            for key, dst in (
                ("fitted_nib_angle_deg", "nib_angle_deg"),
                ("fitted_nib_ar", "nib_ar"),
                ("side_brush_ratio", "side_brush_ratio"),
                ("water_load", "water_load"),
                ("dry_edge_crispness", "dry_edge_crispness"),
                ("tip_ink", "tip_ink"),
                ("belly_ink", "belly_ink"),
                ("size_scale", "size_scale"),
            ):
                val = _finite(src.get(key))
                if val is not None:
                    material_out.setdefault(dst, []).append(val)
            if src.get("brush_name"):
                brush_names[str(src["brush_name"])] += 1.0
    obs["material"] = material_out
    obs["brush_names"] = dict(brush_names)

    kin_keys = ("pressure", "speed_em_s", "dwell_ms", "roll_deg", "z", "width_asymmetry")
    kin: dict[str, list[float]] = {k: [] for k in kin_keys}
    entry_c: Counter = Counter()
    exit_c: Counter = Counter()
    corner_c: Counter = Counter()
    conn_c: Counter = Counter()
    quality_metrics: list[dict[str, Any]] = []
    total_strokes = 0
    for g in glyph_list:
        q = g.get("quality") if isinstance(g, dict) else None
        if isinstance(q, dict):
            qm = q.get("metrics") if isinstance(q.get("metrics"), dict) else {}
            if qm:
                quality_metrics.append(qm)
        for st in (g.get("strokes") or []) if isinstance(g, dict) else []:
            if not isinstance(st, dict):
                continue
            total_strokes += 1
            for skey, dkey in (("opacity", "stroke_opacity"), ("water", "stroke_water"), ("dry_brush", "stroke_dry_brush")):
                sval = _finite(st.get(skey))
                if sval is not None:
                    material_out.setdefault(dkey, []).append(sval)
            _bump(entry_c, st.get("entry_style"))
            _bump(exit_c, st.get("exit_style"))
            _bump(corner_c, st.get("corner_style"))
            conn = st.get("connection") if isinstance(st.get("connection"), dict) else {}
            _bump(conn_c, conn.get("from_prev"))
            _bump(conn_c, conn.get("to_next"))
            knots = (st.get("centerline") or {}).get("knots") or []
            for k in knots:
                if not isinstance(k, dict):
                    continue
                for key, out_key in (
                    ("pressure", "pressure"),
                    ("speed_em_s", "speed_em_s"),
                    ("dwell_ms", "dwell_ms"),
                    ("roll_deg", "roll_deg"),
                    ("z", "z"),
                ):
                    val = _finite(k.get(key))
                    if val is not None:
                        kin[out_key].append(val)
                wl, wr = _finite(k.get("width_left_em")), _finite(k.get("width_right_em"))
                if wl is not None and wr is not None and (wl + wr) > 1e-6:
                    kin["width_asymmetry"].append((wl - wr) / (wl + wr))
    obs["kinematics"] = kin
    obs["stroke_count"] = total_strokes
    obs["styles"] = {
        "entry": dict(entry_c),
        "exit": dict(exit_c),
        "corner": dict(corner_c),
        "connection": dict(conn_c),
    }
    q_out: dict[str, float] = {}
    for key in ("soft_iou", "total_loss", "width_rel_err", "skeleton_dist_em", "edge_chamfer_em", "l1_fine"):
        vals = [_finite(m.get(key)) for m in quality_metrics]
        vals = [v for v in vals if v is not None]
        if vals:
            q_out[key] = float(np.mean(vals))
    if quality_metrics:
        topo = [1.0 if bool(m.get("topology_ok")) else 0.0 for m in quality_metrics]
        q_out["topology_ok_ratio"] = float(np.mean(topo))
    obs["quality"] = q_out
    return obs


def _collect_scalar(obs_list: list[dict[str, Any]], section: str, key: str) -> list[float]:
    vals: list[float] = []
    for o in obs_list:
        v = (o.get(section) or {}).get(key)
        if isinstance(v, list):
            vals.extend(float(x) for x in v if _finite(x) is not None)
        else:
            x = _finite(v)
            if x is not None:
                vals.append(x)
    return vals


def aggregate_physics_observations(
    obs_list: Iterable[dict[str, Any]],
    *,
    master_id: str | None = None,
    script: str | None = None,
) -> dict[str, Any]:
    """Aggregate observations into a compact robust physics prior payload."""
    obs = [o for o in obs_list if isinstance(o, dict)]
    material: dict[str, Any] = {}
    for key in ("nib_angle_deg", "nib_ar", "side_brush_ratio", "water_load", "dry_edge_crispness", "tip_ink", "belly_ink", "size_scale"):
        vals = _collect_scalar(obs, "material", key)
        if vals:
            material[key] = robust_summary(vals)
    brushes: Counter = Counter()
    for o in obs:
        for k, v in (o.get("brush_names") or {}).items():
            brushes[k] += float(v)
    if brushes:
        material["brush_names"] = _distribution(brushes)

    kinematics: dict[str, Any] = {}
    for key in ("pressure", "speed_em_s", "dwell_ms", "roll_deg", "z", "width_asymmetry"):
        vals = _collect_scalar(obs, "kinematics", key)
        if vals:
            kinematics[key] = robust_summary(vals)

    styles: dict[str, Any] = {}
    for key in ("entry", "exit", "corner", "connection"):
        c: Counter = Counter()
        for o in obs:
            for name, count in ((o.get("styles") or {}).get(key) or {}).items():
                c[name] += float(count)
        if c:
            styles[key] = _distribution(c)

    quality: dict[str, Any] = {}
    for key in ("soft_iou", "total_loss", "width_rel_err", "skeleton_dist_em", "edge_chamfer_em", "l1_fine", "topology_ok_ratio"):
        vals = [_finite((o.get("quality") or {}).get(key)) for o in obs]
        vals = [v for v in vals if v is not None]
        if vals:
            # Quality is a mean over fitted glyphs; robust stats still expose spread.
            quality[key] = robust_summary(vals)
    # Material hints use the same key names as Stage 2B morphology so request_builder can
    # feed them into yanshi's existing `material_bounds` consumption path.
    hints: dict[str, float] = {}
    for key, lo, hi in (
        ("water_load", 0.05, 1.0),
        ("dry_edge_crispness", 0.0, 1.0),
        ("tip_ink", 0.1, 1.0),
        ("belly_ink", 0.1, 1.0),
        ("size_scale", 0.4, 2.0),
    ):
        stat = material.get(key)
        if isinstance(stat, dict) and stat.get("n", 0) > 0:
            hints[key] = round(max(lo, min(hi, float(stat.get("median", 0.0)))), 4)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "master_id": master_id,
        "script": script,
        "sources": {
            "method": "yanshi-fit fit-plate",
            "sample_count": len(obs),
            "total_strokes": int(sum(int(o.get("stroke_count") or 0) for o in obs)),
            "sample_records": [o.get("record_id") for o in obs if o.get("record_id")],
            "sample_chars": [o.get("char") for o in obs if o.get("char")],
        },
        "material": material,
        "kinematics": kinematics,
        "styles": styles,
        "quality": quality,
        "material_hints": hints,
    }


def _load_style_pack(cfg: MoguConfig, master_id: str) -> tuple[Path, dict[str, Any]]:
    p = Path(cfg.paths.layer2_dir) / master_id / "style_pack.json"
    if not p.exists():
        raise FileNotFoundError(f"style_pack.json not found for master '{master_id}': {p}")
    return p, json.loads(p.read_text(encoding="utf-8"))


def _exemplar_records(db_path: Path, ids: list[str]) -> list[sqlite3.Row]:
    """Resolve exemplar ids (record_id or glyph_id) to corpus character + image rows."""
    if not ids:
        return []
    conn = _db_connect(Path(db_path))
    conn.row_factory = sqlite3.Row
    try:
        # First try direct corpus record IDs.
        sql = (
            "SELECT c.record_id, c.char, c.script, c.calligrapher, c.bbox_norm_json, c.dataset_id, im.local_relpath "
            "FROM corpus_characters c JOIN corpus_images im ON im.source_id = c.source_id "
            "WHERE c.record_id IN (%s)" % ",".join("?" for _ in ids)
        )
        rows = {r["record_id"]: r for r in conn.execute(sql, ids)}
        # Exemplar JSONL written by older style packs contains glyph_id; map via glyphs.source_plate_id.
        unresolved = [x for x in ids if x not in rows]
        if unresolved:
            try:
                gsql = "SELECT glyph_id, source_plate_id FROM glyphs WHERE glyph_id IN (%s)" % ",".join("?" for _ in unresolved)
                gmap = {r["glyph_id"]: r["source_plate_id"] for r in conn.execute(gsql, unresolved) if r["source_plate_id"]}
            except sqlite3.Error:
                gmap = {}
            rec_ids = sorted(set(gmap.values()))
            if rec_ids:
                sql2 = (
                    "SELECT c.record_id, c.char, c.script, c.calligrapher, c.bbox_norm_json, c.dataset_id, im.local_relpath "
                    "FROM corpus_characters c JOIN corpus_images im ON im.source_id = c.source_id "
                    "WHERE c.record_id IN (%s)" % ",".join("?" for _ in rec_ids)
                )
                for r in conn.execute(sql2, rec_ids):
                    rows[r["record_id"]] = r
                for gid, rid in gmap.items():
                    if rid in rows:
                        rows[gid] = rows[rid]
        return [rows[x] for x in ids if x in rows]
    finally:
        conn.close()


def build_physics_prior_for_style_pack(
    cfg: MoguConfig,
    *,
    master_id: str,
    db_path: str | Path,
    cache_dir: str | Path,
    limit: int = 6,
    write_style_pack: bool = False,
    fit_bin: str | None = None,
    work_size: int = 128,
    passes: int | None = 4,
    run_dir: str | Path | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    """Fit representative master exemplars and write/embed ``physics_prior``."""
    _, style_pack = _load_style_pack(cfg, master_id)
    exemplars = style_pack.get("exemplars") if isinstance(style_pack.get("exemplars"), list) else []
    record_ids = [str(e.get("record_id")) for e in exemplars if isinstance(e, dict) and e.get("record_id")][: max(1, int(limit))]
    # If embedded exemplars are absent, fall back to top scored glyphs in the pack dir.
    if not record_ids:
        ex_path = Path(cfg.paths.layer2_dir) / master_id / "exemplars.jsonl"
        if ex_path.exists():
            for line in ex_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        ex = json.loads(line)
                        gid = ex.get("record_id") or ex.get("glyph_id")
                        if gid:
                            record_ids.append(str(gid))
                    except Exception:
                        pass
        record_ids = record_ids[: max(1, int(limit))]
    rows = _exemplar_records(Path(db_path), record_ids)
    if not rows:
        raise ValueError(f"no exemplar records with images found for master '{master_id}' in {db_path}")
    cache = Path(cache_dir)
    out_root = Path(run_dir) if run_dir else (Path(cfg.paths.layer2_dir) / master_id / "physics_prior_runs")
    out_root.mkdir(parents=True, exist_ok=True)
    fit_bin = fit_bin or cfg.yanshi.fit_bin
    observations: list[dict[str, Any]] = []
    run_summaries: list[dict[str, Any]] = []
    for r in rows:
        rec = str(r["record_id"])
        entry: dict[str, Any] = {"record_id": rec, "char": r["char"], "script": r["script"], "status": "skipped"}
        gray = load_gray_image(cache / r["local_relpath"])
        if gray is None:
            entry["error"] = "image_missing"
            run_summaries.append(entry)
            continue
        bbox = json.loads(r["bbox_norm_json"]) if r["bbox_norm_json"] else None
        crop, _clip, _meta = crop_with_bbox(gray, bbox)
        if crop is None or getattr(crop, "size", 0) == 0:
            entry["error"] = "crop_invalid"
            run_summaries.append(entry)
            continue
        crop_path = out_root / f"{safe_filename(str(rec))}_crop.png"
        Image.fromarray(crop).convert("RGB").save(crop_path)
        rdir = out_root / safe_filename(str(rec))
        if progress:
            print(f"[physics-prior] {master_id} {rec} {r['char']} ({r['script']})", flush=True)
        try:
            ir_doc = run_fit_plate(
                crop_path,
                str(r["char"]),
                str(r["script"]),
                rdir,
                fit_bin=fit_bin,
                work_size=work_size,
                passes=passes,
                master=r["calligrapher"] if "calligrapher" in r.keys() else master_id,
            )
        except (YanshiFitError, Exception) as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
            run_summaries.append(entry)
            continue
        obs = extract_physics_observation(ir_doc, char=str(r["char"]), record_id=rec)
        observations.append(obs)
        entry.update({
            "status": "ok",
            "ir_path": str(rdir / "plate_ir.json"),
            "material": {k: (v if not isinstance(v, list) else len(v)) for k, v in obs.get("material", {}).items()},
            "stroke_count": obs.get("stroke_count", 0),
        })
        run_summaries.append(entry)
    if not observations:
        raise ValueError(f"all yanshi-fit plate runs failed for master '{master_id}'")
    script = str(style_pack.get("scripts", [style_pack.get("script", "kai")])[0] if isinstance(style_pack.get("scripts"), list) else style_pack.get("script", "kai"))
    prior = aggregate_physics_observations(observations, master_id=master_id, script=script)
    prior["sources"]["runs"] = run_summaries
    prior_path = out_root / "physics_prior.json"
    prior_path.write_text(json.dumps(prior, ensure_ascii=False, indent=2), encoding="utf-8")
    if write_style_pack:
        sp_path, sp = _load_style_pack(cfg, master_id)
        sp["physics_prior"] = prior
        sp["physics_prior_ref"] = str(prior_path)
        from mogu.ir.validate import validate_style_pack

        validate_style_pack(sp)
        sp_path.write_text(json.dumps(sp, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "master_id": master_id,
        "prior_path": str(prior_path),
        "write_style_pack": bool(write_style_pack),
        "sample_count": len(observations),
        "failed_runs": sum(1 for x in run_summaries if x.get("status") != "ok"),
        "material_hints": prior.get("material_hints", {}),
        "prior": prior,
    }