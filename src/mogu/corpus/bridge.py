"""Bridge corpus Stage 2 vector strokes into canonical ``callig-ir/2.0`` GlyphIR.

The external corpus pipeline (Stage 0 → Stage 1 → Stage 2 → morphology → Stage 3)
stores one compressed stroke list per character in ``corpus_stage2.strokes_z``.
L1 category skeletons, L2 master style packs, style-fit requests and TTF compilation
consume the legacy ``glyphs`` table + canonical GlyphIR JSON files.  Before this
module there was no code path connecting the two planes, so ``stats build-category``
and ``font build`` returned empty/degenerate results on a freshly harvested corpus.

The conversion here is deliberately lossless for the fields the downstream builders
actually use: stroke class, oriented centerline, pressure envelope scaled to the
0..1000 em canvas, per-side brush radius (when present), Stage 0 provenance grade,
quality/confidence, master/work/char identity and source references.  No synthetic
strokes or style values are invented.
"""

from __future__ import annotations

import copy
import hashlib
import re
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing
from mogu.parallel import resolve_workers
from mogu.stats.skeleton_quality import skeleton_row_quality_issue


def safe_filename(raw: str, max_len: int = 96) -> str:
    """Convert an arbitrary record_id into a deterministic, path-safe filename stem."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw or "")).strip("._")
    digest = hashlib.sha1(str(raw or "").encode("utf-8")).hexdigest()[:12]
    if not cleaned:
        return digest
    if len(cleaned) > max_len or cleaned != str(raw):
        return f"{cleaned[:max_len]}_{digest}"
    return cleaned


def _write_ir_file(item: tuple[Any, ...]) -> tuple[dict[str, Any], Path, str]:
    """Serialize + write one GlyphIR file and return its sha256 (thread-safe)."""
    ir, ir_path = item[0], item[1]
    data = json.dumps(ir, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ir_path.write_bytes(data)
    return ir, ir_path, hashlib.sha256(data).hexdigest()


def _convert_stage2_row_worker(payload: tuple[dict[str, Any], bool, float, float]) -> tuple[dict[str, Any] | None, str | None]:
    """Top-level picklable worker for parallel Stage2 row -> GlyphIR conversion."""
    row, validate, min_conf, min_geom = payload
    return stage2_row_to_glyph_ir(
        row,
        validate=bool(validate),
        min_confidence=float(min_conf),
        min_geometry_score=float(min_geom),
    )


def _stage2_source_sha256(row: dict[str, Any]) -> str:
    """Content hash of every Stage 2/Stage 0 input that influences the GlyphIR.

    Used by incremental re-ingest: unchanged records are skipped without
    re-running IR conversion or rewriting small JSON files.
    """
    h = hashlib.sha256()
    for key in (
        "record_id", "source_id", "dataset_id", "char", "script", "calligrapher",
        "quality_grade", "structural_json", "prior_log_json", "strokes_z",
        "provenance_class", "stage0_quality_grade", "clarity_score",
    ):
        h.update(key.encode("utf-8"))
        h.update(b"\x00")
        v = row.get(key)
        if isinstance(v, (bytes, bytearray, memoryview)):
            h.update(memoryview(v))
        elif v is not None:
            h.update(str(v).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()
import json
import math
import time
import zlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from typing import Any, Iterable

from mogu.config import MoguConfig
from mogu.ir.geometry_quality import (
    DEFAULT_MIN_GEOMETRY_SCORE,
    effective_confidence,
    geometry_metrics_from_structural,
    is_geometry_acceptable,
)
from mogu.ir.validate import ValidationError, validate_ir
from mogu.store.db import ensure_glyph_columns
from mogu.store.repository import Repository

SCHEMA_VERSION = "mogu-corpus-glyph-bridge/1.0"
BRIDGE_RUN_ID = "corpus_bridge_v1"
CANONICAL_SCRIPTS = ("kai", "running", "cursive", "clerical", "seal", "shoujin")
_INNER_CANVAS = 108.0  # Stage 1 normalizes its 128px canvas's 108px inner box to 0..1000.
_CONF_BY_GRADE = {"A": 0.92, "B": 0.84, "C": 0.72}
_PROV_GRADE_MAP = {
    "authentic": "authentic",
    "copy_A": "tracing_copy",
    "copy_B": "later_copy",
    "imitation_A": "imitation_A",
    "synthetic": "synthetic",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def master_key_for(calligrapher: str, script: str) -> str:
    """Stable master identity shared with Stage 3 master assets (``m_<sha1>_<script>``)."""
    callig = str(calligrapher or "").strip()
    cat = str(script or "").strip().lower()
    digest = hashlib.sha1(f"{callig}|{cat}".encode("utf-8")).hexdigest()[:12]
    return f"m_{digest}_{cat}"


def _resample(vals: list[float], n: int) -> list[float]:
    if n <= 0:
        return []
    if not vals:
        return [1.0] * n
    if len(vals) == 1:
        return [float(vals[0])] * n
    out: list[float] = []
    last = len(vals) - 1
    for i in range(n):
        pos = i * last / max(1, n - 1)
        lo = int(math.floor(pos))
        hi = min(last, lo + 1)
        frac = pos - lo
        out.append(float(vals[lo]) * (1.0 - frac) + float(vals[hi]) * frac)
    return out


def _finite_xy(p: Any) -> tuple[float, float] | None:
    if not isinstance(p, (list, tuple)) or len(p) < 2:
        return None
    try:
        x, y = float(p[0]), float(p[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return x, y


def _clip_profile(raw: Any, n: int, low: float, high: float) -> list[float] | None:
    """Clean/resample an optional per-sample profile to length ``n`` within [low, high]."""
    vals: list[float] = []
    if isinstance(raw, list):
        for v in raw:
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(f):
                vals.append(max(low, min(high, f)))
    if len(vals) < 2:
        return None
    if len(vals) == n:
        return [round(v, 4) for v in vals]
    src = np.linspace(0.0, 1.0, len(vals))
    dst = np.linspace(0.0, 1.0, n)
    return [round(float(max(low, min(high, v))), 4) for v in np.interp(dst, src, vals)]


def _stroke_ir(stroke: dict[str, Any], index: int) -> dict[str, Any] | None:
    """Convert one Stage 2 stroke feature dict into a canonical StrokeIR.

    Uses the simplified centreline produced by Stage 1/2 when present, and the measured
    per-point width samples (`width_samples_em`) so simplification does not flatten the
    brush pressure profile.  Cubic Bézier segments travel alongside `centerline_em` for
    smooth outline rendering and future editing.
    """
    # 优先使用保真稠密中心线 centerline_fine，缺失时回退 centerline_simplified。
    def _collect_xy(seq: Any) -> list[list[float]]:
        out: list[list[float]] = []
        if isinstance(seq, list):
            for p in seq:
                xy = _finite_xy(p)
                if xy is not None:
                    out.append([xy[0], xy[1]])
        return out

    raw_pts = _collect_xy(stroke.get("centerline_fine"))
    used_fine = len(raw_pts) >= 2
    if not used_fine:
        raw_pts = _collect_xy(stroke.get("centerline_simplified"))
    if len(raw_pts) < 2:
        for key in ("entry_pt",):
            xy = _finite_xy(stroke.get(key))
            if xy is not None:
                raw_pts.append([xy[0], xy[1]])
        for p in stroke.get("body_samples") or []:
            xy = _finite_xy(p)
            if xy is not None:
                raw_pts.append([xy[0], xy[1]])
        xy = _finite_xy(stroke.get("exit_pt"))
        if xy is not None:
            raw_pts.append([xy[0], xy[1]])
    if len(raw_pts) < 2:
        return None

    width_em_raw: list[float] = []
    ws = stroke.get("width_samples_em")
    if isinstance(ws, list):
        for v in ws:
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(f) and f > 0.0:
                width_em_raw.append(f)
    width_em: list[float] = []
    if len(width_em_raw) >= 2:
        if len(width_em_raw) == len(raw_pts):
            width_em = width_em_raw
        else:
            # Resample width profile by arc fraction when point counts differ.
            src = np.linspace(0.0, 1.0, len(width_em_raw))
            dst = np.linspace(0.0, 1.0, len(raw_pts))
            width_em = np.interp(dst, src, width_em_raw).tolist()

    def _pos_float(v: Any, default: float = 3.0) -> float:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return default
        return f if math.isfinite(f) and f > 0.0 else default

    env_raw = stroke.get("pressure_envelope")
    env: list[float] = []
    if isinstance(env_raw, list):
        for v in env_raw:
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(f):
                env.append(f)
    presses = _resample(env or [1.0], len(raw_pts))
    base_l = max(0.5, _pos_float(stroke.get("r_left_mean", stroke.get("r_right_mean")))) * (1000.0 / _INNER_CANVAS)
    base_r = max(0.5, _pos_float(stroke.get("r_right_mean", stroke.get("r_left_mean")))) * (1000.0 / _INNER_CANVAS)

    def _resample_widths(raw: Any, n: int) -> list[float] | None:
        vals: list[float] = []
        if isinstance(raw, list):
            for v in raw:
                try:
                    f = float(v)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(f) and f > 0.0:
                    vals.append(f)
        if len(vals) < 2:
            return None
        if len(vals) == n:
            return vals
        src = np.linspace(0.0, 1.0, len(vals))
        dst = np.linspace(0.0, 1.0, n)
        return np.interp(dst, src, vals).tolist()

    w_left_pts = _resample_widths(stroke.get("width_left_samples_em"), len(raw_pts))
    w_right_pts = _resample_widths(stroke.get("width_right_samples_em"), len(raw_pts))
    pts: list[list[float]] = []
    widths_l: list[float] = []
    widths_r: list[float] = []
    kept_idx: list[int] = []
    kept_press: list[float] = []
    for idx, ((x, y), pressure) in enumerate(zip(raw_pts, presses)):
        if pts and math.hypot(x - pts[-1][0], y - pts[-1][1]) < 0.25:
            continue
        p = max(0.25, min(2.5, float(pressure)))
        if w_left_pts is not None and w_right_pts is not None:
            wl = max(1.5, w_left_pts[idx])
            wr = max(1.5, w_right_pts[idx])
            total = wl + wr
            if total > 220.0:
                k = 220.0 / total
                wl, wr = wl * k, wr * k
        elif width_em:
            total = max(3.0, min(220.0, float(width_em[min(idx, len(width_em) - 1)])))
            wl = wr = total * 0.5
        else:
            wl = base_l * p
            wr = base_r * p
            total = wl + wr
            if total < 3.0:
                k = 3.0 / max(1e-6, total)
                wl, wr = wl * k, wr * k
            elif total > 220.0:
                k = 220.0 / max(1e-6, total)
                wl, wr = wl * k, wr * k
        pts.append([round(x, 1), round(y, 1)])
        widths_l.append(round(wl, 2))
        widths_r.append(round(wr, 2))
        kept_idx.append(idx)
        kept_press.append(p)
    if len(pts) < 2:
        return None

    # Only attach the legacy Bézier/fit metadata when it was fitted to the same
    # simplified centerline that we actually emit.  If dense centerline_fine was
    # selected, carrying the old simplified-fit Bézier made outlines._sample_bezier_centerline
    # silently ignore centerline_fine, so the fidelity fix never reached glyph contours.
    bezier: list[dict[str, Any]] = []
    if not used_fine:
        for seg in stroke.get("centerline_bezier") or []:
            if not isinstance(seg, dict):
                continue
            seg_ok = True
            clean: dict[str, Any] = {}
            for key in ("p0", "c1", "c2", "p1"):
                xy = _finite_xy(seg.get(key))
                if xy is None:
                    seg_ok = False
                    break
                clean[key] = [round(xy[0], 1), round(xy[1], 1)]
            if seg_ok:
                bezier.append(clean)

    kind = str(stroke.get("stroke_class") or stroke.get("kind") or "dian").strip() or "dian"
    out = {
        "stroke_index": int(index),
        "kind": kind,
        "centerline_em": pts,
        "widths_em": [round(l + r, 2) for l, r in zip(widths_l, widths_r)],
        "width_left_em": widths_l,
        "width_right_em": widths_r,
    }
    if bezier:
        out["centerline_bezier"] = bezier
    if not used_fine and isinstance(stroke.get("centerline_fit"), dict) and stroke["centerline_fit"]:
        out["curve_fit"] = dict(stroke["centerline_fit"])
    if stroke.get("turn_pts"):
        turns = []
        for p in stroke.get("turn_pts") or []:
            xy = _finite_xy(p)
            if xy is not None:
                turns.append([round(xy[0], 1), round(xy[1], 1)])
        if turns:
            out["turn_points_em"] = turns

    # Preserve brush-tip, corner-pivot, and nib metadata from Stage 1/2 so
    # font/outlines.py reconstructs crisp calligraphic caps and outer ridges.
    for style_key in ("entry_style", "exit_style", "corner_style", "edge_mode"):
        val = stroke.get(style_key)
        if isinstance(val, str) and val.strip():
            out[style_key] = val.strip()
    # Preserve Stage 1 ink-based side-brush classification and asymmetry.  Previously
    # only the medial-axis width profile reached L2/fonts, so real 侧锋 measurements
    # were dropped at the Bridge boundary.
    fstate = stroke.get("face_state")
    if isinstance(fstate, str) and fstate.strip().lower() in ("zhongfeng", "cefeng"):
        out["face_state"] = fstate.strip().lower()
    face_asym = stroke.get("face_asymmetry")
    if isinstance(face_asym, (int, float)) and not isinstance(face_asym, bool) and math.isfinite(float(face_asym)):
        out["face_asymmetry"] = round(max(-1.0, min(1.0, float(face_asym))), 4)
    for num_key in ("nib_angle_deg", "tilt_roll"):
        val = stroke.get(num_key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            out[num_key] = float(val)
    nib_ar = stroke.get("nib_ar")
    if isinstance(nib_ar, (int, float)) and not isinstance(nib_ar, bool) and math.isfinite(float(nib_ar)):
        if 0.25 <= float(nib_ar) <= 1.0:
            out["nib_ar"] = float(nib_ar)
    tips = stroke.get("tips")
    if isinstance(tips, dict) and tips:
        out["tips"] = {k: (dict(v) if isinstance(v, dict) else v) for k, v in tips.items()}
    pivots = stroke.get("corner_pivots")
    if isinstance(pivots, list) and pivots:
        clean_pivots = [dict(pv) for pv in pivots if isinstance(pv, dict)]
        if clean_pivots:
            out["corner_pivots"] = clean_pivots

    # --- per-sample brush-texture priors for outline-level style transfer ---
    n_raw = len(raw_pts)
    profile_specs = (
        ("dryness_profile", ("dryness_profile", "dryness_envelope"), 0.0, 1.0),
        ("speed_profile", ("speed_profile", "speed_envelope"), 0.0, 1.0),
        ("pressure_profile", ("pressure_profile", "pressure_envelope"), 0.0, 2.5),
        ("nib_flatness_profile", ("nib_flatness_profile", "flatness_profile"), 0.0, 1.0),
        ("nib_angle_profile", ("nib_angle_profile", "angle_profile"), 0.0, 360.0),
    )
    for out_key, src_keys, lo, hi in profile_specs:
        found = None
        for key in src_keys:
            if key in stroke:
                vals = _clip_profile(stroke.get(key), n_raw, lo, hi)
                if vals is not None:
                    found = vals
                    break
        if found is not None:
            # pressure_profile is schema-bounded to [0, 1]. Stage 1
            # pressure_envelope (or an explicit list) is relative width and can
            # exceed 1.0 slightly (1.005..1.043 observed); normalise whenever
            # max > 1.0 instead of leaving invalid >1 samples to fail bridge.
            if out_key == "pressure_profile":
                mx = max(found) or 1.0
                if mx > 1.0:
                    found = [round(max(0.0, min(1.0, v / mx)), 4) for v in found]
            sampled = [found[idx] for idx in kept_idx]
            if len(sampled) == len(pts):
                out[out_key] = sampled
    # If no explicit pressure_profile but pressure_envelope existed, keep normalized envelope.
    if "pressure_profile" not in out and kept_press:
        out["pressure_profile"] = [round(max(0.0, min(1.0, v / 2.5)), 4) for v in kept_press]
    # Side-brush (侧锋) prior: left/right width asymmetry gives per-sample shape;
    # when Stage 1 measured an ink-based face_asymmetry, blend its mean offset so the
    # real 侧锋 measurement is not overwritten by width-estimation noise.
    face_prof = [
        max(-1.0, min(1.0, (wl - wr) / max(1e-6, wl + wr)))
        for wl, wr in zip(widths_l, widths_r)
    ]
    ink_face = out.get("face_asymmetry")
    if isinstance(ink_face, (int, float)) and not isinstance(ink_face, bool):
        try:
            ink_f = float(ink_face)
            if math.isfinite(ink_f) and face_prof:
                delta = max(-1.0, min(1.0, ink_f)) - (sum(face_prof) / len(face_prof))
                face_prof = [
                    max(-1.0, min(1.0, v + 0.5 * delta)) for v in face_prof
                ]
        except (TypeError, ValueError):
            pass
    out["brush_face_profile"] = [round(v, 4) for v in face_prof]
    # A flattened nib (nib_ar < 1) implies a flatter contact patch when no explicit
    # per-sample flatness profile exists; keep this conservative and optional.
    if "nib_flatness_profile" not in out and isinstance(out.get("nib_ar"), (int, float)):
        flat = max(0.0, min(1.0, 1.0 - float(out["nib_ar"])))
        out["nib_flatness_profile"] = [round(flat, 4)] * len(pts)
    # Copy explicit flying-silk strength and scalar dryness when upstream measured
    # them (even if the per-sample profile was unavailable on a short stroke).
    fs = stroke.get("flying_silk_strength")
    if isinstance(fs, (int, float)) and not isinstance(fs, bool) and math.isfinite(float(fs)):
        out["flying_silk_strength"] = round(max(0.0, min(1.0, float(fs))), 4)
    dm = stroke.get("dryness_mean")
    if isinstance(dm, (int, float)) and not isinstance(dm, bool) and math.isfinite(float(dm)):
        out["dryness_mean"] = round(max(0.0, min(1.0, float(dm))), 4)
    return out


def build_stage2_glyph_id(master_id: str, source_id: Any, char: str, record_id: Any) -> str:
    """Build deterministic canonical glyph_id shared by converter and ingest pruning."""
    src_clean = str(source_id or "").strip() or "unknown_source"
    rec_clean = str(record_id or "").strip()
    rec_key = hashlib.sha1(rec_clean.encode("utf-8")).hexdigest()[:16]
    return f"{master_id}/{src_clean}/{char}/{rec_key}"


def stage2_row_to_glyph_ir(
    row: dict[str, Any],
    *,
    confidence: float | None = None,
    validate: bool = True,
    min_confidence: float = 0.65,
    min_geometry_score: float = DEFAULT_MIN_GEOMETRY_SCORE,
) -> tuple[dict[str, Any] | None, str | None]:
    """Convert one joined Stage 0+Stage 2 row into a validated canonical GlyphIR.

    Returns ``(ir, None)`` on success or ``(None, reason)`` when the record cannot
    form a valid glyph (non-single char, empty stroke data, schema failure).
    """
    ch = str(row.get("char") or "")
    if len(ch) != 1 or ch.isspace():
        return None, "non_single_char"
    script = str(row.get("script") or row.get("effective_script") or "").strip().lower()
    if script not in CANONICAL_SCRIPTS:
        return None, "non_canonical_script"
    callig = str(row.get("calligrapher") or "").strip()
    master_id = master_key_for(callig, script) if callig else f"unattributed_{script}"
    source_id = str(row.get("source_id") or "").strip() or "unknown_source"
    record_id = str(row.get("record_id") or "").strip()
    if not record_id:
        return None, "missing_record_id"

    raw_strokes_z = row.get("strokes_z")
    try:
        if raw_strokes_z is None or (isinstance(raw_strokes_z, (bytes, bytearray)) and len(raw_strokes_z) < 8):
            return None, "empty_strokes"
        if isinstance(raw_strokes_z, memoryview):
            raw_strokes_z = raw_strokes_z.tobytes()
        decoded = zlib.decompress(raw_strokes_z).decode("utf-8") if isinstance(raw_strokes_z, (bytes, bytearray)) else str(raw_strokes_z)
        raw_strokes = json.loads(decoded)
    except Exception:
        return None, "invalid_strokes_blob"
    if not isinstance(raw_strokes, list) or not raw_strokes:
        return None, "empty_strokes"

    strokes: list[dict[str, Any]] = []
    for st in raw_strokes:
        if not isinstance(st, dict):
            continue
        s = _stroke_ir(st, len(strokes))
        if s is not None:
            strokes.append(s)
    if not strokes:
        return None, "no_valid_strokes"

    prov_class = str(row.get("provenance_class") or "authentic")
    prov_grade = _PROV_GRADE_MAP.get(prov_class, "later_copy")
    q_grade = str(row.get("quality_grade") or row.get("stage0_quality_grade") or "A")
    grade_conf = float(confidence) if confidence is not None else _CONF_BY_GRADE.get(q_grade.upper(), 0.80)

    structural: dict[str, Any] = {}
    prior_log: dict[str, Any] = {}
    try:
        if row.get("structural_json"):
            structural = json.loads(row["structural_json"]) or {}
        if row.get("prior_log_json"):
            prior_log = json.loads(row["prior_log_json"]) or {}
    except Exception:
        structural, prior_log = {}, {}

    # Stage-1 geometry confidence gates and ranks the bridged glyph.  Legacy rows
    # without that block keep the previous grade-only confidence and accepted=True.
    geom_metrics = geometry_metrics_from_structural(structural)
    conf = grade_conf
    accepted = True
    quality_metrics: dict[str, Any] = {}
    if geom_metrics:
        if confidence is None:
            conf = effective_confidence(grade_conf, geom_metrics)
        quality_metrics.update(geom_metrics)
        quality_metrics["grade_confidence"] = round(max(0.0, min(1.0, grade_conf)), 4)
        quality_metrics["geometry_gate_min_score"] = round(float(min_geometry_score), 4)
        accepted = bool(
            is_geometry_acceptable(
                {"quality": {"metrics": geom_metrics}},
                min_score=float(min_geometry_score),
            )
            and conf >= float(min_confidence)
        )
        if str(geom_metrics.get("resolution_tier") or "").lower() == "coarse_only":
            # Coarse crops remain in Stage 1 for topology/retrieval only; they do not
            # enter Stage 2/GlyphIR fine geometry.
            accepted = False
    if detect_traditional_in_simplified(ch, len(strokes)):
        quality_metrics["variant_mismatch"] = True
        accepted = False

    glyph_id = build_stage2_glyph_id(master_id, source_id, ch, record_id)
    ir: dict[str, Any] = {
        "schema_version": "callig-ir/2.0",
        "glyph_id": glyph_id,
        "char": ch,
        "script": script,
        "variant": "traditional",
        "em_size": 1000,
        # Stage 1 already normalizes the traced skeleton into a 0..1000 em frame.
        "source_to_em": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "source": {
            "plate_id": record_id,
            "crop_sha256": str(row.get("crop_sha256") or row.get("image_sha256") or hashlib.sha256(record_id.encode("utf-8")).hexdigest()),
            "dataset_id": str(row.get("dataset_id") or ""),
            "source_id": source_id,
            "record_id": record_id,
        },
        "provenance": {
            "master_id": master_id,
            "work_id": source_id,
            "provenance_grade": prov_grade,
            "generated_from": "mogu_corpus_stage2",
            "ingest_run_id": BRIDGE_RUN_ID,
            "calligrapher": callig,
            "script_category": script,
            "dataset_id": str(row.get("dataset_id") or ""),
            "record_id": record_id,
            "source_quality_grade": q_grade,
        },
        "strokes": strokes,
        "metrics": {
            "stroke_count": len(strokes),
            "stage2_rule_mode": str(prior_log.get("rule_mode") or ""),
            "axis_jitter_after_deg": float(prior_log.get("axis_jitter_after_deg", 0.0) or 0.0),
            "wobble_after": float(prior_log.get("wobble_after", 0.0) or 0.0),
            "ink_bbox": structural.get("ink_bbox"),
        },
        "quality": {
            "accepted": bool(accepted),
            "confidence": round(max(0.0, min(1.0, conf)), 4),
            **({"metrics": quality_metrics} if quality_metrics else {}),
        },
    }
    if validate:
        try:
            validate_ir(ir)
        except (ValidationError, ValueError, TypeError) as exc:
            return None, f"schema_invalid:{str(exc)[:120]}"
    return ir, None



# High-delta Simplified -> (simplified_strokes, traditional_strokes) guard table.
# Blocks ancient Traditional rubbings/exemplars from silently occupying Simplified
# Unicode codepoints when stroke count matches the Traditional form instead.
SIMPLIFIED_TRADITIONAL_STROKE_DELTAS: dict[str, tuple[int, int]] = {
    "国": (8, 11), "临": (9, 17), "闻": (9, 14), "韩": (12, 17), "围": (7, 12),
    "赠": (16, 19), "图": (8, 14), "专": (4, 11), "东": (5, 8), "梦": (11, 14),
    "锁": (12, 18), "颈": (11, 16), "铜": (11, 14), "励": (7, 17), "酝": (11, 17),
    "点": (9, 17), "弥": (8, 17), "馆": (11, 16), "书": (4, 10), "长": (4, 8),
    "门": (3, 8), "马": (3, 10), "鸟": (5, 11), "鱼": (8, 11), "贝": (4, 7),
    "见": (4, 7), "车": (4, 7), "风": (4, 9), "飞": (3, 9), "龙": (5, 16),
    "电": (5, 13), "乐": (5, 15), "实": (8, 14), "学": (8, 16), "发": (5, 12),
    "华": (6, 12), "广": (3, 15), "开": (4, 12), "关": (6, 19), "头": (5, 16),
    "买": (6, 12), "卖": (8, 15), "读": (10, 22), "说": (9, 14), "话": (8, 13),
    "语": (9, 14), "请": (10, 15), "让": (5, 24), "议": (5, 20), "论": (6, 15),
    "证": (7, 19), "识": (7, 19), "记": (5, 10), "许": (6, 11), "设": (6, 11),
    "访": (6, 11), "评": (7, 12), "词": (7, 12), "译": (7, 20), "诗": (8, 13),
    "试": (8, 13), "诚": (8, 13), "该": (8, 13), "详": (8, 13), "调": (10, 15),
    "谈": (10, 15), "谋": (11, 16), "谓": (11, 16), "谢": (12, 17), "谨": (13, 18),
    "谱": (14, 19), "钱": (10, 16), "铁": (10, 21), "银": (11, 14), "镜": (16, 19),
    "钟": (9, 20), "钢": (9, 16), "错": (13, 16), "锦": (13, 16), "镇": (15, 18),
    "键": (13, 17), "链": (12, 19), "销": (12, 15), "锋": (12, 15), "锐": (12, 15),
    "锻": (14, 17), "镀": (14, 17), "锡": (13, 16), "锤": (13, 16), "锅": (12, 17),
    "录": (8, 16),
}


def detect_traditional_in_simplified(ch: str, stroke_count: int) -> bool:
    """Return True when a Simplified codepoint appears to carry a Traditional glyph."""
    pair = SIMPLIFIED_TRADITIONAL_STROKE_DELTAS.get(ch)
    if pair is None:
        try:
            from mogu.stats.canonical_medians import simplified_traditional_stroke_deltas

            pair = simplified_traditional_stroke_deltas().get(ch)
        except Exception:  # noqa: BLE001 - guard is additive
            pair = None
    if not pair or stroke_count <= 0:
        return False
    simp_n, trad_n = pair
    if trad_n - simp_n < 3:
        return False
    # Closer to Traditional stroke count and at least 3 strokes above Simplified
    return stroke_count >= simp_n + 3 and abs(stroke_count - trad_n) < abs(stroke_count - simp_n)


def _is_hanzi(ch: str) -> bool:
    if len(ch) != 1:
        return False
    cp = ord(ch)
    return 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2FA1F


def _skeleton_density_width_scale(
    parsed: list[tuple[list[list[float]], float, str, int]], sc: str
) -> float:
    """Adapt canonical seal skeleton stroke widths to local ink density.

    Canonical MakeMeAHanzi medians are structure-exact but uniformly weighted.  In
    Small Seal (篆书), tightly packed multi-stroke skeletons (e.g. 髑/酮/翮) then
    fuse into an ink blob at QA raster resolution, while four-dot skeletons (灬)
    fall below the minimum ink threshold.  Rescaling the ribbon width by the
    estimated ink density keeps both extremes inside the QA ink band without
    changing centerline topology.
    """
    if sc != "seal" or not parsed:
        return 1.0
    all_pts = [p for pts, _, _, _ in parsed for p in pts]
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    bw = max(1.0, max(xs) - min(xs)) + 60.0
    bh = max(1.0, max(ys) - min(ys)) + 60.0
    total_ink = 0.0
    for pts, wid, _, _ in parsed:
        seg_len = sum(
            math.hypot(b[0] - a[0], b[1] - a[1])
            for a, b in zip(pts, pts[1:])
        )
        total_ink += seg_len * wid
    density = total_ink / (bw * bh)
    em_est = total_ink / 1_000_000.0
    if density > 0.38:
        return max(0.42, min(1.0, 0.38 / density))
    if em_est < 0.055:
        return min(2.0, max(1.0, 0.055 / em_est))
    return 1.0


def skeleton_row_to_glyph_ir(
    row: dict[str, Any], *, script: str | None = None, validate: bool = True
) -> tuple[dict[str, Any] | None, str | None]:
    """Convert one L1 category-skeleton row into a synthetic canonical GlyphIR.

    L1 skeletons cover the full 10,200-character GB2312/compatibility inventory, while
    the ``glyphs`` table only holds accepted real observations.  Bridging the skeleton
    lets font compilation consume assembled/mixed skeletons for characters lacking an
    observed glyph instead of silently dropping them.  Provenance is explicitly
    synthetic so QA/authentic-only paths can tell them apart from observed glyphs.
    """
    ch = str(row.get("char") or "")
    if not _is_hanzi(ch):
        return None, "non_hanzi"
    sc = str(script or row.get("script") or "").strip().lower()
    if sc not in CANONICAL_SCRIPTS:
        return None, "non_canonical_script"
    source = str(row.get("source") or "assembled").strip().lower()
    raw_strokes = row.get("strokes")
    if not isinstance(raw_strokes, list) or not raw_strokes:
        return None, "empty_strokes"
    _ev = row.get("evidence") if isinstance(row.get("evidence"), dict) else {}
    _cm_ev = _ev.get("canonical_medians") if isinstance(_ev.get("canonical_medians"), dict) else {}
    _canonical_row = isinstance(_ev.get("canonical_medians"), dict)
    # L1 build stores the topology record inside canonical_medians.script_topology;
    # builder canonical fallbacks pass it at evidence.script_topology.  Honour both,
    # otherwise L1 rows get the script topology pass applied a second time in bridge
    # (double rounding/merging thins seal/cursive fallback glyphs).
    _topo_ev = _ev.get("script_topology")
    if not isinstance(_topo_ev, dict):
        _topo_ev = _cm_ev.get("script_topology")
    _topo_ev = _topo_ev if isinstance(_topo_ev, dict) else None
    _topo_applied = bool(_topo_ev and _topo_ev.get("applied"))
    _bridge_topo_ev: dict[str, Any] | None = None
    if _canonical_row and sc != "kai" and not _topo_applied:
        # The row still carries MakeMeAHanzi Kai topology.  Synthesize this
        # script's topology on the L1-style stroke dicts *before* converting to
        # GlyphIR strokes, so new ligature/merged strokes receive proper widths.
        try:
            from mogu.stats.script_topology import apply_script_topology_grammar

            _topo_row = {
                "char": ch,
                "script": sc,
                "source": source,
                "strokes": copy.deepcopy(raw_strokes),
                "layout": copy.deepcopy(row.get("layout") or {}),
                "evidence": {},
            }
            apply_script_topology_grammar(_topo_row, force=True)
            raw_strokes = _topo_row.get("strokes") or raw_strokes
            _bridge_topo_ev = (_topo_row.get("evidence") or {}).get("script_topology")
        except Exception:  # noqa: BLE001 - additive prior only
            _bridge_topo_ev = None
    parsed: list[tuple[list[list[float]], float, str, int]] = []
    for st in raw_strokes:
        if not isinstance(st, dict):
            continue
        pts: list[list[float]] = []
        for p in st.get("centerline_mean_em") or []:
            xy = _finite_xy(p)
            if xy is not None:
                pts.append([max(-50.0, min(1050.0, xy[0])), max(-50.0, min(1050.0, xy[1]))])
        if len(pts) < 2:
            continue
        try:
            wid = float(st.get("width_mean_em") or 70.0)
        except (TypeError, ValueError):
            wid = 70.0
        wid = wid if math.isfinite(wid) and wid > 0 else 70.0
        parsed.append((pts, wid, str(st.get("kind") or "unknown"), int(st.get("slot") or 0)))
    if not parsed:
        return None, "no_valid_strokes"
    density_scale = _skeleton_density_width_scale(parsed, sc)
    strokes: list[dict[str, Any]] = []
    for pts, raw_wid, kind, slot in parsed:
        wid = raw_wid * density_scale
        # centerline_mean_em is already in the 0..1000 em frame (Stage 1 normalized).
        width_em = [round(wid, 2)] * len(pts)
        radius = round(wid * 0.5, 2)
        strokes.append({
            "stroke_index": len(strokes),
            "kind": kind,
            "slot": slot,
            "centerline_em": [[round(x, 2), round(y, 2)] for x, y in pts],
            "widths_em": width_em,
            "width_left_em": [radius] * len(pts),
            "width_right_em": [radius] * len(pts),
            "pressure_profile": [1.0] * len(pts),
        })
    if not strokes:
        return None, "no_valid_strokes"
    conf = float(row.get("confidence") or (0.55 if source == "assembled" else 0.72))
    conf = max(0.05, min(1.0, conf))
    master_id = f"category_{sc}"
    digest = hashlib.sha1(f"{sc}:{ch}:{row.get('builder_version','')}".encode("utf-8")).hexdigest()[:12]
    ir: dict[str, Any] = {
        "schema_version": "callig-ir/2.0",
        "glyph_id": f"{master_id}/skeleton/{ch}/{digest}",
        "char": ch,
        "script": sc,
        "variant": "traditional",
        "em_size": 1000,
        "source_to_em": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "source": {
            "plate_id": f"l1_skeleton:{sc}:{ch}",
            "crop_sha256": digest,
            "dataset_id": "l1_category_skeleton",
            "source_id": f"l1:{sc}",
            "record_id": f"{sc}:{ch}",
        },
        "provenance": {
            "master_id": master_id,
            "work_id": f"l1:{sc}",
            "provenance_grade": "synthetic",
            "generated_from": "mogu_l1_category_skeleton",
            "ingest_run_id": "l1_skeleton_bridge_v1",
            "script_category": sc,
            "calligrapher": "",
            "skeleton_source": source,
            "n_observed_glyphs": int(row.get("n_observed_glyphs") or 0),
            "n_observed_masters": int(row.get("n_observed_masters") or 0),
            "builder_version": str(row.get("builder_version") or ""),
            **(
                {"skeleton_quality_issue": _sq_issue}
                if (_sq_issue := skeleton_row_quality_issue(row))
                else {}
            ),
        },
        "strokes": strokes,
        "metrics": {
            "stroke_count": len(strokes),
            "skeleton_source": source,
            "layout": row.get("layout") if isinstance(row.get("layout"), dict) else {},
        },
        "quality": {"accepted": True, "confidence": round(conf, 4)},
    }
    # Canonical-median rows skipping the L1 grammar pass (source=observed replaced
    # by canonical scaffold, or scripts without legacy aspect bounds) still carry
    # Kai proportions.  The script topology transform was applied above to the L1
    # stroke dicts; apply the script-specific geometry prior once here so the
    # bridged L1 fallback never looks like a Kai glyph in non-Kai scripts.
    _ev = row.get("evidence") if isinstance(row.get("evidence"), dict) else {}
    _is_canonical_row = isinstance(_ev.get("canonical_medians"), dict)
    if _is_canonical_row and not isinstance(_ev.get("script_grammar"), dict):
        try:
            from mogu.stats.script_grammar import apply_script_geometry_grammar

            _tmp = {
                "char": ch,
                "script": sc,
                "source": source,
                "strokes": copy.deepcopy(ir["strokes"]),
                "layout": copy.deepcopy(ir.get("metrics", {}).get("layout") or {}),
                "evidence": {},
            }
            apply_script_geometry_grammar(_tmp, force=True)
            ir["strokes"] = _tmp["strokes"]
            if _tmp.get("layout"):
                ir.setdefault("metrics", {})["layout"] = _tmp["layout"]
            _gram = (_tmp.get("evidence") or {}).get("script_grammar")
            if _gram:
                ir["provenance"]["script_geometry_grammar"] = _gram
        except Exception:  # noqa: BLE001 - grammar is an additive geometry prior
            pass
    if _bridge_topo_ev:
        ir["provenance"]["script_topology_grammar"] = _bridge_topo_ev
    elif _topo_applied and _topo_ev:
        ir["provenance"]["script_topology_grammar"] = _topo_ev
    if validate:
        try:
            validate_ir(ir)
        except (ValidationError, ValueError, TypeError) as exc:
            return None, f"schema_invalid:{str(exc)[:120]}"
    return ir, None


def load_category_skeleton_irs(
    skeleton_path: str | Path,
    *,
    script: str | None = None,
    exclude_chars: Iterable[str] = (),
    include_observed: bool = True,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load L1 category skeletons as GlyphIRs, skipping chars already covered (unless requested)."""
    excluded = {str(c) for c in exclude_chars}
    out: list[dict[str, Any]] = []
    path = Path(skeleton_path)
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            ch = str(row.get("char") or "")
            if ch in excluded:
                continue
            if not include_observed and str(row.get("source") or "") == "observed":
                continue
            ir, _reason = skeleton_row_to_glyph_ir(row, script=script)
            if ir is None:
                continue
            out.append(ir)
            if limit is not None and len(out) >= limit:
                break
    return out


def _resolve_master_filter(
    repo: Repository,
    master: str,
    lake: Path | None = None,
) -> tuple[str | None, str | None]:
    """Resolve a Stage 3 master_key (or raw calligrapher name) to SQL filter values."""
    m = str(master or "").strip()
    if not m:
        return None, None
    row = None
    if lake is not None:
        from mogu.store import lakehouse as _lh
        rows = _lh.query_lake_rows(
            None, lake,
            "SELECT calligrapher, script_category FROM corpus_stage3_master_assets WHERE master_key = ? LIMIT 1",
            [m],
            include_sqlite=False,
        )
        row = rows[0] if rows else None
    else:
        row = repo.conn.execute(
            "SELECT calligrapher, script_category FROM corpus_stage3_master_assets WHERE master_key = ? LIMIT 1",
            (m,),
        ).fetchone()
    if row is not None:
        return str(row["calligrapher"] or ""), str(row["script_category"] or "")
    if m.startswith("unattributed_"):
        return "", m.split("_", 1)[1]
    return m, None


def ingest_stage2_glyphs(
    cfg: MoguConfig,
    repo: Repository,
    *,
    scripts: Iterable[str] | None = None,
    master: str | None = None,
    limit: int | None = None,
    force: bool = False,
    progress: bool = True,
    batch_size: int = 1000,
    workers: int | None = None,
    visual_grades_path: str | Path | None = None,
) -> dict[str, Any]:
    """Convert production-eligible Stage 2 corpus rows into GlyphIR files + ``glyphs`` table rows.

    Idempotent by deterministic ``glyph_id`` (record id encoded); existing rows are
    skipped unless ``force=True``.  Only Stage 0 production-eligible, canonical-script
    rows are bridged, matching Stage 3's exact eligibility predicate.
    """
    t0 = time.time()
    cfg.ensure_dirs()
    from mogu.store import lakehouse as _lh
    lake = _lh.resolve_stage_lake_dir(cfg.paths.db_path, None, stage_store="auto")
    script_list = [str(s).strip().lower() for s in (scripts or []) if str(s).strip()]
    for s in script_list:
        if s not in CANONICAL_SCRIPTS:
            raise ValueError(f"Unsupported script '{s}'; expected one of {list(CANONICAL_SCRIPTS)}")

    clauses = [
        "s2.status = 'ok'",
        "s0.production_eligible = 1",
        "s2.effective_script IN ('kai','running','cursive','clerical','seal')",
    ]
    params: list[Any] = []
    if script_list:
        clauses.append("s2.effective_script IN (" + ",".join("?" for _ in script_list) + ")")
        params.extend(script_list)
    master_callig, master_script = _resolve_master_filter(repo, master or "", lake=lake)
    if master_script:
        clauses.append("s2.effective_script = ?")
        params.append(master_script)
    if master_callig is not None:
        if master_callig == "":
            clauses.append("(s2.calligrapher IS NULL OR trim(s2.calligrapher) = '')")
        else:
            clauses.append("s2.calligrapher = ?")
            params.append(master_callig)
    where = " AND ".join(clauses)
    from_sql = (
        "FROM corpus_stage2 s2 JOIN corpus_stage0 s0 ON s0.record_id = s2.record_id "
        f"WHERE {where}"
    )
    if lake is not None:
        _rows = _lh.query_lake_rows(
            None, lake, f"SELECT COUNT(*) AS n {from_sql}", params, include_sqlite=False
        )
        _row = _rows[0] if _rows else None
        total_candidates = int(_row[0] or 0) if _row is not None else 0
    else:
        total_candidates = int(repo.conn.execute(f"SELECT COUNT(*) {from_sql}", params).fetchone()[0] or 0)
    # Deliberately no ORDER BY: sorting large compressed stroke blobs on a 9GB corpus DB
    # forces a full temp B-tree scan; deterministic glyph_id makes ingestion idempotent
    # regardless of scan order.
    sql = (
        "SELECT s2.record_id, s2.source_id, s2.dataset_id, s2.char, "
        "s2.effective_script AS script, s2.calligrapher, s2.quality_grade, "
        "s2.structural_json, s2.prior_log_json, s2.strokes_z, "
        "s0.provenance_class, s0.quality_grade AS stage0_quality_grade, s0.clarity_score "
        + from_sql
    )
    query_params = list(params)
    if limit is not None and int(limit) > 0:
        sql += " LIMIT ?"
        query_params.append(int(limit))
    existing_hashes: dict[str, str] = {}
    if not force:
        ensure_glyph_columns(repo.conn)
        existing_hashes = {
            str(r[0]): str(r[1] or "")
            for r in repo.conn.execute("SELECT glyph_id, source_sha256 FROM glyphs").fetchall()
        }

    counts: Counter[str] = Counter()
    by_script: Counter[str] = Counter()
    by_master: Counter[str] = Counter()
    failed_reasons: Counter[str] = Counter()
    sample_glyphs: list[dict[str, str]] = []
    seen = 0
    persisted = 0
    master_clean = str(master or "").strip() or None
    full_refresh = bool(
        force
        and master_clean is None
        and limit is None
        and (not script_list or set(script_list) == set(CANONICAL_SCRIPTS))
    )
    candidate_gids: set[str] = set()

    # Optional per-glyph visual source-grade registry.  Whole-glyph ingestion is
    # blocked for unusable and partial-usable glyphs: partial records are
    # reserved for declared stroke/details-only consumers and must never enter
    # medians, skeletons or font fallback.  Unusable records stay registered and
    # are deactivated (accepted=0) if a previous ingestion already emitted them.
    from mogu.corpus.source_grading import (
        FULL_GRADES,
        lookup_visual_grade,
        build_visual_grade_index,
        load_visual_grades,
    )
    vg_path = Path(visual_grades_path) if visual_grades_path else (Path(cfg.paths.os_v2) / "visual_source_grades.jsonl")
    visual_index = build_visual_grade_index(load_visual_grades(vg_path))

    fetch_n = max(1, int(batch_size))
    cursor = None if lake is not None else repo.conn.execute(sql, query_params)
    lake_iter = (
        _lh.iter_lake_rows(None, lake, sql, query_params, batch_size=fetch_n, include_sqlite=False)
        if lake is not None else None
    )
    try:
        while True:
            if lake_iter is not None:
                raw_rows = []
                for _ in range(fetch_n):
                    try:
                        raw_rows.append(next(lake_iter))
                    except StopIteration:
                        break
            else:
                raw_rows = cursor.fetchmany(fetch_n)
            if not raw_rows:
                break
            pending: list[tuple[dict[str, Any], Path, str]] = []
            convert_jobs: list[tuple[dict[str, Any], bool, float, float, str]] = []
            for raw in raw_rows:
                if limit is not None and seen >= int(limit):
                    break
                seen += 1
                # Force a plain dict even if the sqlite connection has a custom row_factory.
                row = raw.as_dict() if hasattr(raw, "as_dict") else dict(zip(raw.keys(), tuple(raw)))
                # Re-query calligrapher? row has it; compute deterministic target master_id to skip early.
                ch = str(row.get("char") or "")
                script = str(row.get("script") or "").strip().lower()
                callig = str(row.get("calligrapher") or "").strip()
                master_id = master_key_for(callig, script) if callig else f"unattributed_{script}"
                gid = ""
                vg = lookup_visual_grade(row, visual_index) if visual_index else None
                if len(ch) == 1:
                    gid = build_stage2_glyph_id(master_id, row.get("source_id"), ch, row.get("record_id"))
                if vg is not None and vg["visual_grade"] not in FULL_GRADES:
                    vg_key = "skipped_visual_unusable" if vg["visual_grade"] == "unusable" else "skipped_visual_partial"
                    counts[vg_key] += 1
                    if gid and gid in existing_hashes:
                        repo.conn.execute("UPDATE glyphs SET accepted = 0 WHERE glyph_id = ?", (gid,))
                        existing_hashes.pop(gid, None)
                        counts["deactivated_visual_downgraded"] += 1
                    continue
                source_sha = _stage2_source_sha256(row)
                if len(ch) == 1:
                    if not force and gid in existing_hashes:
                        if existing_hashes[gid] == source_sha:
                            counts["skipped_existing"] += 1
                            counts["skipped_unchanged"] += 1
                            continue
                        counts["source_hash_changed"] += 1
                # Full JSON-Schema validation is CPU-heavy on 58k records; validate the
                # first rows plus a deterministic 1/500 sample, while inline structural
                # invariants (non-empty strokes, matching point/width lengths) are enforced
                # for every row by the converter itself.
                check_schema = seen <= 20 or seen % 500 == 0
                convert_jobs.append((
                    row, check_schema,
                    float(cfg.gates.skeleton_min_confidence),
                    float(cfg.gates.font_min_geometry_score),
                    source_sha,
                ))

            n_workers = resolve_workers(workers)
            if convert_jobs:
                if n_workers > 1 and len(convert_jobs) >= 4:
                    payloads = [job[:4] for job in convert_jobs]
                    try:
                        mp_ctx = multiprocessing.get_context("spawn")
                        with ProcessPoolExecutor(
                            max_workers=min(n_workers, len(payloads)),
                            mp_context=mp_ctx,
                        ) as pool:
                            converted = list(pool.map(_convert_stage2_row_worker, payloads, chunksize=8))
                    except Exception:
                        converted = [_convert_stage2_row_worker(p) for p in payloads]
                else:
                    converted = [
                        stage2_row_to_glyph_ir(
                            job[0], validate=job[1], min_confidence=job[2], min_geometry_score=job[3]
                        )
                        for job in convert_jobs
                    ]
                for job, (ir, reason) in zip(convert_jobs, converted):
                    row, source_sha = job[0], job[4]
                    if ir is None:
                        counts["failed"] += 1
                        failed_reasons[str(reason or "unknown")] += 1
                        continue
                    if full_refresh:
                        candidate_gids.add(str(ir["glyph_id"]))
                    script = str(ir["script"])
                    ir_path = cfg.paths.glyphs_dir / "corpus" / script / f"{safe_filename(str(row['record_id']))}.json"
                    pending.append((ir, ir_path, source_sha))

            if pending:
                # Bulk path: write compact IR files directly (parallelized: JSON
                # serialization + small-file writes + SHA256 dominate ingestion),
                # then executemany the exact glyphs-table row schema in one transaction.
                created = _utc_now()
                db_rows: list[tuple[Any, ...]] = []
                written_paths: list[Path] = []
                existed_before_write = {ir_path for _ir, ir_path, _sha in pending if ir_path.exists()}
                ensured_dirs: set[Path] = set()
                for _ir, ir_path, _sha in pending:
                    if ir_path.parent not in ensured_dirs:
                        ir_path.parent.mkdir(parents=True, exist_ok=True)
                        ensured_dirs.add(ir_path.parent)
                io_workers = min(n_workers, 16)
                if io_workers > 1 and len(pending) > 1:
                    with ThreadPoolExecutor(max_workers=min(io_workers, len(pending))) as ex:
                        written = list(ex.map(_write_ir_file, pending))
                else:
                    written = [_write_ir_file(item) for item in pending]
                pending_hash = {str(item[0]["glyph_id"]): str(item[2]) for item in pending}
                for ir, ir_path, ir_sha in written:
                    written_paths.append(ir_path)
                    prov = ir["provenance"]
                    src = ir.get("source") or {}
                    qual = ir.get("quality") or {}
                    db_rows.append(
                        (
                            ir["glyph_id"],
                            prov["master_id"],
                            prov["work_id"],
                            ir["char"],
                            ir["script"],
                            ir.get("variant", "traditional"),
                            prov["provenance_grade"],
                            str(ir_path),
                            ir_sha,
                            str(src.get("crop_sha256", "")),
                            float(qual.get("confidence", 0.0)),
                            1 if bool(qual.get("accepted", True)) else 0,
                            str(src.get("plate_id", "")),
                            BRIDGE_RUN_ID,
                            created,
                            pending_hash.get(str(ir["glyph_id"]), ""),
                        )
                    )
                try:
                    with repo.transaction():
                        repo.conn.executemany(
                            """INSERT OR REPLACE INTO glyphs
                               (glyph_id, master_id, work_id, char, script, variant, provenance_grade,
                                ir_path, ir_sha256, crop_sha256, confidence, accepted, source_plate_id,
                                fit_run_id, created_at, source_sha256)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                            db_rows,
                        )
                except Exception:
                    for wp in written_paths:
                        if wp not in existed_before_write:
                            wp.unlink(missing_ok=True)
                    raise
                for ir, ir_path, _sha in pending:
                    persisted += 1
                    script = str(ir["script"])
                    master_id = str(ir["provenance"]["master_id"])
                    by_script[script] += 1
                    by_master[master_id] += 1
                    if len(sample_glyphs) < 12:
                        sample_glyphs.append(
                            {
                                "glyph_id": ir["glyph_id"],
                                "char": ir["char"],
                                "script": script,
                                "calligrapher": str(ir["provenance"].get("calligrapher") or ""),
                                "master_id": master_id,
                                "ir_path": str(ir_path),
                            }
                        )
            if progress and (seen % max(2000, fetch_n * 4) == 0 or seen >= total_candidates):
                print(
                    f"[corpus bridge] scanned={seen}/{total_candidates} persisted={persisted} "
                    f"skipped={counts['skipped_existing']} failed={counts['failed']} "
                    f"elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
            if limit is not None and seen >= int(limit):
                break
    finally:
        if cursor is not None:
            cursor.close()
        if lake_iter is not None:
            try:
                lake_iter.close()
            except Exception:
                pass

    pruned_stale = 0
    if full_refresh and candidate_gids:
        # A full forced rebuild must not leave corpus-bridge GlyphIR rows from older
        # runs whose source records are now below the Stage 0 production-eligibility
        # gate, while never touching non-corpus (fit_ingest/curated) rows or wiping
        # the table on an unexpectedly empty query.
        with repo.transaction():
            repo.conn.execute("DROP TABLE IF EXISTS temp._ingest_keep_glyphs")
            repo.conn.execute(
                "CREATE TEMP TABLE _ingest_keep_glyphs (glyph_id TEXT PRIMARY KEY)"
            )
            batch = list(candidate_gids)
            for i in range(0, len(batch), 5000):
                repo.conn.executemany(
                    "INSERT OR IGNORE INTO temp._ingest_keep_glyphs VALUES (?)",
                    [(g,) for g in batch[i:i + 5000]],
                )
            stale_paths = [
                Path(str(r[0]))
                for r in repo.conn.execute(
                    "SELECT ir_path FROM glyphs WHERE fit_run_id = ? AND glyph_id NOT IN (SELECT glyph_id FROM temp._ingest_keep_glyphs)",
                    (BRIDGE_RUN_ID,),
                ).fetchall()
                if r and r[0]
            ]
            cur = repo.conn.execute(
                "DELETE FROM glyphs WHERE fit_run_id = ? AND glyph_id NOT IN (SELECT glyph_id FROM temp._ingest_keep_glyphs)",
                (BRIDGE_RUN_ID,),
            )
            pruned_stale = int(cur.rowcount if cur.rowcount is not None else 0)
            repo.conn.execute("DROP TABLE temp._ingest_keep_glyphs")
        for sp in stale_paths:
            try:
                sp.unlink(missing_ok=True)
            except OSError:
                pass

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": _utc_now(),
        "eligibility": "stage2_ok AND stage0_production_eligible AND canonical_5_script",
        "target": {"scripts": script_list or list(CANONICAL_SCRIPTS), "master": master or None, "limit": limit, "force": force, "batch_size": batch_size, "workers": resolve_workers(workers)},
        "candidates": total_candidates,
        "scanned": seen,
        "persisted": persisted,
        "skipped_existing": int(counts["skipped_existing"]),
        "skipped_unchanged": int(counts["skipped_unchanged"]),
        "source_hash_changed": int(counts["source_hash_changed"]),
        "failed": int(counts["failed"]),
        "failed_reasons": dict(failed_reasons.most_common(20)),
        "by_script": dict(sorted(by_script.items())),
        "distinct_masters_persisted": len(by_master),
        "top_masters_persisted": [
            {"master_id": k, "count": int(v)} for k, v in by_master.most_common(20)
        ],
        "sample_glyphs": sample_glyphs,
        "pruned_stale": pruned_stale,
        "glyphs_table_total": int(repo.conn.execute("SELECT COUNT(*) FROM glyphs").fetchone()[0] or 0),
        "accepted_glyphs_total": int(
            repo.conn.execute("SELECT COUNT(*) FROM glyphs WHERE accepted = 1").fetchone()[0] or 0
        ),
        "elapsed_sec": round(time.time() - t0, 2),
    }
