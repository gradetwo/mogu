"""Corpus Stage 3 — five-category full-charset statistical skeletons & master assets.

Stage 3 consumes Stage 2 optimised glyphs (explicit script only, production-eligible
Stage 0 A rows by default) and builds two complementary assets:

1. **Five canonical category statistical skeleton banks** (kai, running, cursive,
   clerical, seal) over the 10,200-character Layer-0 chassis.  Every record carries
   IDS topology, component slots, stroke-count prior, proportion statistics, and a
   confidence value.  Observed corpus glyphs are aggregated with page-balanced
   weights and empirical-Bayes shrunk toward the category prior; unseen characters
   are explicitly marked ``source="chassis_prior"`` instead of pretending to be
   observed.
2. **Category master skeletons and calligrapher master assets**: work/page-balanced
   macro statistics, six-class stroke atom summaries (angle, arc, pressure envelope,
   radius), radical/component banks built from the Layer-0 chassis decomposition,
   and exemplar glyph references.

No image bytes are written here: assets live in SQLite and in gitignored
``os/v2/layer1_categories/corpus_stage3`` / ``os/v2/layer2_masters/corpus_stage3``
exports (or a caller-supplied ``--export-dir``).
"""

from __future__ import annotations

import hashlib
import json
from mogu.ir import fast_json
import math
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor
import time
import zlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from mogu.store.db import connect, init_db
from mogu.stats.category import OP_SLOT_LAYOUTS
from mogu.corpus.morphology import MORPHOLOGY_KEYS, flatten_morphology_metrics

SCHEMA_VERSION = "mogu-corpus-stage3/1.0"
CANONICAL_SCRIPT_5 = ("kai", "running", "cursive", "clerical", "seal")
STROKE_CLASSES = ("heng", "shu", "pie", "na", "dian", "ti")
PRIOR_STRENGTH = 25.0
CHAR_SHRINK_N = 6.0
SLOT_NAMES = {
    "⿰": ("left", "right"),
    "⿱": ("top", "bottom"),
    "⿲": ("left", "middle", "right"),
    "⿳": ("top", "middle", "bottom"),
    "⿴": ("outer", "inner"),
    "⿵": ("outer", "inner"),
    "⿶": ("outer", "inner"),
    "⿷": ("outer", "inner"),
    "⿸": ("outer", "inner"),
    "⿹": ("outer", "inner"),
    "⿺": ("outer", "inner"),
    "⿻": ("outer", "inner"),
    "single": ("single",),
}

SCRIPT_STROKE_RULES = {
    "kai": {"mean_scale": 1.00, "var_base": 0.12, "min_ratio": 0.90, "max_ratio": 1.15},
    "clerical": {"mean_scale": 0.98, "var_base": 0.20, "min_ratio": 0.85, "max_ratio": 1.15},
    "seal": {"mean_scale": 1.04, "var_base": 0.35, "min_ratio": 0.82, "max_ratio": 1.25},
    "running": {"mean_scale": 0.86, "var_base": 0.65, "min_ratio": 0.60, "max_ratio": 1.10},
    "cursive": {"mean_scale": 0.54, "var_base": 1.40, "min_ratio": 0.25, "max_ratio": 1.00},
}

DEFAULT_CAT_PRIOR = {
    "aspect_mean": 1.0, "aspect_var": 0.08,
    "kangjian_mean": -3.0, "kangjian_var": 30.0,
    "zhonggong_mean": 0.40, "zhonggong_var": 0.015,
    "stroke_count_mean": 10.0, "stroke_count_var": 12.0,
    "thick_thin_mean": 2.0, "thick_thin_var": 0.5,
    "ink_density_mean": 0.22, "ink_density_var": 0.01,
    "arch_mean": 0.04, "arch_var": 0.002,
    "ligature_mean": 0.32, "ligature_var": 0.04,
    "wobble_mean": 5.0, "wobble_var": 20.0,
    "stroke_radius_mean": 4.0, "stroke_radius_var": 1.5,
    "stroke_len_mean": 110.0, "stroke_len_var": 900.0,
}

_METRIC_KEYS = (
    "aspect", "zhonggong", "kangjian", "stroke_count", "thick_thin",
    "ink_density", "arch", "ligature", "wobble", "stroke_radius", "stroke_len",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_compact(obj: Any) -> str:
    return fast_json.dumps(obj)


def _f(v: Any) -> float | None:
    try:
        if v is None:
            return None
        x = float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None


class WStat:
    """Weighted online mean/variance accumulator (weights = inverse page size)."""

    __slots__ = ("n", "sw", "sw2", "swx", "swx2")

    def __init__(self) -> None:
        self.n = 0
        self.sw = 0.0
        self.sw2 = 0.0
        self.swx = 0.0
        self.swx2 = 0.0

    def add(self, x: float | None, w: float) -> None:
        if x is None or not math.isfinite(x) or w <= 0.0:
            return
        self.n += 1
        self.sw += w
        self.sw2 += w * w
        self.swx += w * x
        self.swx2 += w * x * x

    def to_dict(self) -> dict[str, Any]:
        if self.n == 0 or self.sw <= 0.0:
            return {"mean": 0.0, "var": 0.0, "n": 0, "n_eff": 0.0}
        mean = self.swx / self.sw
        var = max(0.0, self.swx2 / self.sw - mean * mean)
        n_eff = (self.sw * self.sw) / self.sw2 if self.sw2 > 0 else 0.0
        return {
            "mean": round(mean, 4),
            "var": round(var, 4),
            "n": int(self.n),
            "n_eff": round(n_eff, 3),
        }


class StrokeAtomAcc:
    """Weighted six-class stroke atom accumulator (no per-stroke point storage)."""

    __slots__ = (
        "n", "sw", "sw_ang", "sw_ang2", "sw_arc", "sw_arc2",
        "sw_len", "sw_len2", "sw_rad", "sw_rad2", "sw_p", "sw_p2", "p_n", "p_sw",
    )

    def __init__(self) -> None:
        self.n = 0
        self.sw = 0.0
        self.sw_ang = 0.0
        self.sw_ang2 = 0.0
        self.sw_arc = 0.0
        self.sw_arc2 = 0.0
        self.sw_len = 0.0
        self.sw_len2 = 0.0
        self.sw_rad = 0.0
        self.sw_rad2 = 0.0
        self.sw_p = [0.0] * 12
        self.sw_p2 = [0.0] * 12
        self.p_n = 0
        self.p_sw = 0.0

    def add(self, angle: float, arc: float, length: float, radius: float, pressure: list[float] | None, w: float) -> None:
        if (
            not math.isfinite(w)
            or w <= 0.0
            or not (math.isfinite(angle) and math.isfinite(arc) and math.isfinite(length) and math.isfinite(radius))
        ):
            return
        self.n += 1
        self.sw += w
        self.sw_ang += w * angle
        self.sw_ang2 += w * angle * angle
        self.sw_arc += w * arc
        self.sw_arc2 += w * arc * arc
        self.sw_len += w * length
        self.sw_len2 += w * length * length
        self.sw_rad += w * radius
        self.sw_rad2 += w * radius * radius
        if pressure:
            p = [float(x) for x in pressure[:12]]
            if p and all(math.isfinite(v) for v in p):
                if len(p) < 12:
                    p.extend([p[-1]] * (12 - len(p)))
                for i in range(12):
                    pi = p[i]
                    self.sw_p[i] += w * pi
                    self.sw_p2[i] += w * pi * pi
                self.p_n += 1
                self.p_sw += w

    def to_dict(self) -> dict[str, Any]:
        if self.n == 0 or self.sw <= 0.0:
            return {
                "sample_count": 0,
                "angle_mean_deg": 0.0,
                "angle_var_deg": 0.0,
                "arc_chord_ratio_mean": 1.0,
                "arc_chord_ratio_var": 0.0,
                "chord_len_mean": 0.0,
                "chord_len_var": 0.0,
                "radius_mean_px": 0.0,
                "radius_var": 0.0,
                "pressure_envelope_mean": [1.0] * 12,
                "pressure_envelope_std": [0.0] * 12,
            }
        sw = self.sw
        ang_m = self.sw_ang / sw
        arc_m = self.sw_arc / sw
        len_m = self.sw_len / sw
        rad_m = self.sw_rad / sw
        p_mean, p_std = [], []
        if self.p_n > 0 and self.p_sw > 0.0:
            psw = self.p_sw
            for i in range(12):
                pm = self.sw_p[i] / psw
                pv = max(0.0, self.sw_p2[i] / psw - pm * pm)
                p_mean.append(round(pm, 4))
                p_std.append(round(math.sqrt(pv), 4))
        else:
            p_mean = [1.0] * 12
            p_std = [0.0] * 12
        return {
            "sample_count": int(self.n),
            "weight_sum": round(sw, 3),
            "angle_mean_deg": round(ang_m, 2),
            "angle_var_deg": round(max(0.0, self.sw_ang2 / sw - ang_m * ang_m), 3),
            "arc_chord_ratio_mean": round(arc_m, 4),
            "arc_chord_ratio_var": round(max(0.0, self.sw_arc2 / sw - arc_m * arc_m), 5),
            "chord_len_mean": round(len_m, 2),
            "chord_len_var": round(max(0.0, self.sw_len2 / sw - len_m * len_m), 2),
            "radius_mean_px": round(rad_m, 3),
            "radius_var": round(max(0.0, self.sw_rad2 / sw - rad_m * rad_m), 4),
            "pressure_envelope_mean": p_mean,
            "pressure_envelope_std": p_std,
        }


def _stroke_class(classes: Iterable[str]) -> list[str]:
    return [c for c in STROKE_CLASSES if c in classes]


def _shrink_mean_var(obs_mean: float, obs_var: float, prior_mean: float, prior_var: float, alpha: float) -> tuple[float, float]:
    a = max(0.0, min(1.0, alpha))
    mean = a * obs_mean + (1.0 - a) * prior_mean
    var = a * obs_var + (1.0 - a) * prior_var + a * (1.0 - a) * ((obs_mean - prior_mean) ** 2)
    return round(mean, 4), round(max(0.0, var), 4)


def _metric_stats(metrics: dict[str, WStat]) -> dict[str, dict[str, Any]]:
    return {k: (metrics[k].to_dict() if k in metrics else {"mean": 0.0, "var": 0.0, "n": 0, "n_eff": 0.0}) for k in _METRIC_KEYS}


def _blank_partial_evidence() -> dict[str, Any]:
    return {
        "partial_stroke_glyphs": 0,
        "partial_detail_glyphs": 0,
        "usable_strokes": 0,
        "metrics": defaultdict(WStat),
        "stroke_class": Counter(),
        "entry_style": Counter(),
        "exit_style": Counter(),
        "face_state": Counter(),
        "fields_consumed": set(),
    }


def _partial_evidence_to_dict(ev: dict[str, Any] | None) -> dict[str, Any]:
    if not ev:
        return {}
    metrics = {k: v.to_dict() for k, v in (ev.get("metrics") or {}).items() if getattr(v, "n", 0) > 0}
    used = sorted(ev.get("fields_consumed") or [])
    if not (ev.get("partial_stroke_glyphs") or ev.get("partial_detail_glyphs")):
        return {}
    return {
        "schema_version": SCHEMA_VERSION,
        "consumption_mode": "style_evidence_only_excluded_from_topology",
        "partial_stroke_glyphs": int(ev.get("partial_stroke_glyphs", 0)),
        "partial_detail_glyphs": int(ev.get("partial_detail_glyphs", 0)),
        "usable_strokes": int(ev.get("usable_strokes", 0)),
        "fields_consumed": used,
        "metrics": metrics,
        "stroke_class_counts": dict(ev.get("stroke_class") or {}),
        "entry_style_counts": dict(ev.get("entry_style") or {}),
        "exit_style_counts": dict(ev.get("exit_style") or {}),
        "face_state_counts": dict(ev.get("face_state") or {}),
    }


def _accumulate_partial_evidence(
    cat_aggs: dict[str, dict[str, Any]],
    master_aggs: dict[tuple[str, str], dict[str, Any]],
    *,
    cat: str,
    callig: str,
    src: str,
    style: dict[str, Any],
    strokes: list[dict[str, Any]],
    vsg: dict[str, Any],
    w: float,
) -> tuple[str, int]:
    """Consume declared partial usable fields without touching topology aggregates."""
    from mogu.corpus.partial_usage import derive_usable_scope
    grade = str(vsg.get("visual_grade") or "")
    if grade not in ("partial_stroke", "partial_detail"):
        return grade, 0
    scope = derive_usable_scope(
        str(vsg.get("record_id") or ""),
        char=str(vsg.get("char") or ""),
        script=vsg.get("script") or cat,
        visual_grade=grade,
        strokes=strokes,
        style_json=style,
        explicit_stroke_ids=vsg.get("usable_stroke_ids"),
        explicit_bboxes=vsg.get("usable_bboxes_em"),
    )
    targets = [cat_aggs.get(cat)]
    if callig:
        targets.append(master_aggs.get((callig, cat)))
    used_n = 0
    detail = scope.get("detail_samples") or {}
    usable_ids = scope.get("usable_stroke_ids") or []
    # Numeric detail measurements declared usable for both partial grades.
    # Dedup by metric name: detail.ink_tone is copied from style_json, so appending
    # both sources would count partial_ink_density/dryness twice (observed n=88 for
    # 44 partial glyphs before this guard).
    detail_metric_map: dict[str, float] = {}
    wm = (detail.get("width_samples") or {}).get("mean")
    ws_std = (detail.get("width_samples") or {}).get("std")
    if wm is not None:
        detail_metric_map["partial_width_mean"] = float(wm)
    if ws_std is not None:
        detail_metric_map["partial_width_std"] = float(ws_std)
    pm = (detail.get("pressure_profile") or {}).get("mean")
    if pm is not None:
        detail_metric_map["partial_pressure_mean"] = float(pm)
    ink_tone = detail.get("ink_tone") or {}
    for key in (
        "ink_density", "ink_tone_mean", "ink_tone_std", "ink_tone_contrast",
        "flying_white_ratio", "dry_brush_ratio", "dryness_mean", "flying_silk_mean",
    ):
        if ink_tone.get(key) is not None:
            detail_metric_map[f"partial_{key}"] = float(ink_tone[key])
    for key in ("dryness_mean", "flying_silk_mean", "ink_density", "flying_white_ratio", "dry_brush_ratio"):
        if style.get(key) is not None:
            detail_metric_map.setdefault(f"partial_{key}", float(style[key]))
    detail_metrics: list[tuple[str, float]] = list(detail_metric_map.items())
    # Partial-stroke usable geometry: centerline/width/pressure only for declared ids.
    stroke_metrics: dict[str, list[float]] = {
        "partial_stroke_width_mean": [],
        "partial_stroke_pressure_mean": [],
        "partial_stroke_length": [],
    }
    labels: dict[str, Counter] = {k: Counter() for k in ("stroke_class", "entry_style", "exit_style", "face_state")}
    for idx in usable_ids:
        if not isinstance(idx, int) or idx < 0 or idx >= len(strokes):
            continue
        st = strokes[idx]
        if not isinstance(st, dict):
            continue
        used_n += 1
        for k, c in labels.items():
            val = str(st.get(k) or "")
            if val:
                c[val] += 1
        widths = [float(x) for x in (st.get("width_samples_em") or []) if isinstance(x, (int, float)) and x > 0]
        if widths:
            stroke_metrics["partial_stroke_width_mean"].append(sum(widths) / len(widths))
        pres = [float(x) for x in (st.get("pressure_envelope") or []) if isinstance(x, (int, float))]
        if pres:
            stroke_metrics["partial_stroke_pressure_mean"].append(sum(pres) / len(pres))
        try:
            e = st.get("entry_pt") or []; x = st.get("exit_pt") or []
            stroke_metrics["partial_stroke_length"].append(math.hypot(float(x[0]) - float(e[0]), float(x[1]) - float(e[1])))
        except Exception:
            pass
        for key, field in (("dryness_mean", "partial_dryness_mean"), ("flying_silk_strength", "partial_flying_silk_mean")):
            if st.get(key) is not None:
                try:
                    detail_metrics.append((field, float(st[key])))
                except (TypeError, ValueError):
                    pass
    if grade == "partial_stroke" and not usable_ids:
        # No usable stroke ids declared: only detail fields may be consumed.
        grade_for_fields = "partial_detail"
    else:
        grade_for_fields = grade
    for target in targets:
        if target is None:
            continue
        ev = target.get("partial_evidence")
        if ev is None:
            ev = _blank_partial_evidence()
            target["partial_evidence"] = ev
        if grade == "partial_stroke":
            ev["partial_stroke_glyphs"] += 1
            if usable_ids:
                ev["fields_consumed"].update({"stroke_centerline", "stroke_width", "pressure"})
        else:
            ev["partial_detail_glyphs"] += 1
        ev["usable_strokes"] += used_n
        for k, c in labels.items():
            ev[k].update(c)
        for name, val in detail_metrics:
            if math.isfinite(val):
                ev["metrics"][name].add(val, w)
                if name.startswith("partial_width") or name.startswith("partial_pressure") or name in {"partial_ink_density", "partial_flying_white_ratio", "partial_dry_brush_ratio"}:
                    ev["fields_consumed"].add(name.removeprefix("partial_").split("_mean")[0])
        for name, vals in stroke_metrics.items():
            for val in vals:
                if math.isfinite(val):
                    ev["metrics"][name].add(val, w)
                    ev["fields_consumed"].add(name.removeprefix("partial_").split("_mean")[0].split("_stress")[0])
    return grade, used_n


def _iter_partial_rows_sqlite(conn: sqlite3.Connection):
    cur = conn.execute(
        """SELECT s2.record_id, s2.source_id, s2.char, s2.effective_script, s2.calligrapher,
                  s2.style_json, s2.strokes_z, s0.metrics_json
           FROM corpus_stage2 s2 JOIN corpus_stage0 s0 ON s0.record_id = s2.record_id
           WHERE s2.status='ok'
             AND s2.effective_script IN ('kai','running','cursive','clerical','seal')
             AND json_extract(s0.metrics_json, '$.visual_source_grade.visual_grade')
                 IN ('partial_stroke','partial_detail')"""
    )
    cols = [d[0] for d in (cur.description or [])]
    for row in cur:
        yield dict(zip(cols, row))


def _iter_partial_rows_lake(lake_dir: Path):
    from mogu.store.analytics import connect_duckdb
    con = connect_duckdb(lake_dir, read_only=True)
    try:
        cur = con.execute(
            """SELECT s2.record_id, s2.source_id, s2.char, s2.effective_script, s2.calligrapher,
                      s2.style_json, s2.strokes_z, s0.metrics_json
               FROM corpus_stage2 s2 JOIN corpus_stage0 s0 ON s0.record_id = s2.record_id
               WHERE s2.status='ok'
                 AND s2.effective_script IN ('kai','running','cursive','clerical','seal')
                 AND json_extract_string(s0.metrics_json, '$.visual_source_grade.visual_grade')
                     IN ('partial_stroke','partial_detail')"""
        )
        cols = [d[0] for d in (cur.description or [])]
        while True:
            batch = cur.fetchmany(1000)
            if not batch:
                break
            for row in batch:
                yield dict(zip(cols, row))
    finally:
        con.close()


def _all_metric_stats(metrics: dict[str, WStat]) -> dict[str, dict[str, Any]]:
    """Generic WStat summary for expert-morphology keys (outside the 11 base metrics)."""
    return {str(k): (v.to_dict() if v is not None else {"mean": 0.0, "var": 0.0, "n": 0, "n_eff": 0.0}) for k, v in (metrics or {}).items()}


def _macro_from_stats(stats: dict[str, dict[str, Any]]) -> dict[str, Any]:
    def mv(k: str, suffix_m: str = "mean", suffix_v: str = "var") -> tuple[float, float]:
        s = stats.get(k) or {}
        return float(s.get("mean", 0.0) or 0.0), float(s.get("var", 0.0) or 0.0)

    out: dict[str, Any] = {}
    for k in _METRIC_KEYS:
        m, v = mv(k)
        out[f"{k}_mean"] = round(m, 4)
        out[f"{k}_var"] = round(v, 4)
    return out


def _weighted_confidence(n_eff: float, n_works: int) -> float:
    if n_eff <= 0.0:
        return 0.0
    return round(min(0.98, 0.30 + 0.65 * (1.0 - math.exp(-n_eff / 120.0))), 3)


def _cat_prior_from_macro(macro: dict[str, Any]) -> dict[str, float]:
    out = {}
    for k in _METRIC_KEYS:
        out[f"{k}_mean"] = float(macro.get(f"{k}_mean", DEFAULT_CAT_PRIOR.get(f"{k}_mean", 0.0)) or 0.0)
        out[f"{k}_var"] = float(macro.get(f"{k}_var", DEFAULT_CAT_PRIOR.get(f"{k}_var", 0.0)) or 0.0)
    # fill missing with defaults
    for k, v in DEFAULT_CAT_PRIOR.items():
        out.setdefault(k, v)
    return out


def _in_gb2312(ch: str) -> bool:
    if len(ch) != 1:
        return False
    try:
        ch.encode("gb2312")
        return True
    except Exception:
        return False


def load_chassis(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("char"):
                continue
            comps = []
            for c in r.get("components") or []:
                if isinstance(c, dict):
                    s = str(c.get("radical") or c.get("char") or "")
                else:
                    s = str(c)
                if s:
                    comps.append(s)
            rows.append(
                {
                    "char": str(r["char"]),
                    "ids": str(r.get("ids") or r["char"]),
                    "ids_operator": str(r.get("ids_operator") or "single"),
                    "components": comps or [str(r["char"])],
                    "stroke_count": int(r.get("stroke_count") or 1),
                    "stroke_order_priors": [str(x) for x in (r.get("stroke_order_priors") or [])],
                    "in_gb2312": _in_gb2312(str(r["char"])),
                }
            )
    return rows


def _push_exemplar(lst: list[dict[str, Any]], item: dict[str, Any], limit: int, unique_key: str = "char") -> None:
    if any(x.get(unique_key) == item.get(unique_key) for x in lst):
        # Keep only the best occurrence for the same key.
        idx = next(i for i, x in enumerate(lst) if x.get(unique_key) == item.get(unique_key))
        if item.get("score", 0.0) <= lst[idx].get("score", 0.0):
            return
        lst.pop(idx)
    lst.append(item)
    lst.sort(key=lambda x: (-float(x.get("score", 0.0)), str(x.get("char", ""))))
    if len(lst) > limit:
        del lst[limit:]


def _exemplar_score(chassis_sc: int, stroke_count: int, style: dict[str, Any], structural: dict[str, Any]) -> float:
    """Rank an exemplar using topology fit AND measured geometry/style reliability.

    Previously only stroke-count/ink-density/zhonggong deviations from hardcoded
    defaults were scored, so a low-geometry-confidence, heavily-wobbled glyph with
    an average ink density could outrank a clean glyph.  Stage 1 already records
    geometry_confidence.score/level and wobble_rms_px; consume them here so the
    exemplar chosen for a character is the most geometrically trustworthy one.
    """
    sc_pen = abs(stroke_count - max(1, chassis_sc)) / max(3.0, float(max(1, chassis_sc)))
    ink = _f(style.get("ink_density"))
    ink_pen = abs((ink if ink is not None else 0.22) - 0.22)
    zg = _f(structural.get("zhonggong_ratio"))
    zg_pen = abs((zg if zg is not None else 0.42) - 0.42)
    gc = structural.get("geometry_confidence") if isinstance(structural.get("geometry_confidence"), dict) else {}
    gc_score = _f(gc.get("score"))
    if gc_score is None:
        gc_pen = 0.45
    else:
        gc_pen = max(0.0, min(1.0, 1.0 - gc_score))
    level = str(gc.get("level") or "").strip().lower()
    level_pen = 0.0 if level == "high" else (0.32 if level == "medium" else (0.85 if level == "low" else 0.45))
    wobble = _f(style.get("wobble_rms_px"))
    wobble_pen = max(0.0, min(1.0, (wobble if wobble is not None else 0.0) / 15.0))
    score = (
        1.0
        - 0.22 * min(1.0, sc_pen)
        - 0.15 * min(1.0, ink_pen)
        - 0.12 * min(1.0, zg_pen)
        - 0.24 * gc_pen
        - 0.10 * level_pen
        - 0.06 * wobble_pen
    )
    return round(max(0.0, min(1.0, score)), 4)


def _stroke_geom(stroke: dict[str, Any]) -> tuple[float, float, float, float, list[float] | None]:
    cls = str(stroke.get("stroke_class") or "")
    ang = float(_f(stroke.get("chord_angle_deg")) or 0.0)
    arc = float(_f(stroke.get("arc_chord_ratio")) or 1.0)
    entry = stroke.get("entry_pt") or [0.0, 0.0]
    exitp = stroke.get("exit_pt") or [0.0, 0.0]
    try:
        length = math.hypot(float(exitp[0]) - float(entry[0]), float(exitp[1]) - float(entry[1]))
    except Exception:
        length = 0.0
    rl = _f(stroke.get("r_left_mean")) or 0.0
    rr = _f(stroke.get("r_right_mean")) or rl
    radius = 0.5 * (rl + rr)
    pressure = stroke.get("pressure_envelope")
    if not isinstance(pressure, list):
        pressure = None
    return ang, arc, length, radius, pressure


def _blank_cat_agg() -> dict[str, Any]:
    return {
        "glyph_count": 0,
        "works": set(),
        "masters": set(),
        "metrics": defaultdict(WStat),
        "by_char": {},
        "stroke_atoms": defaultdict(StrokeAtomAcc),
        "morphology": defaultdict(WStat),
        "radicals": defaultdict(lambda: {"weight": 0.0, "count": 0, "chars": set()}),
    }


def _blank_master_agg() -> dict[str, Any]:
    return {
        "glyph_count": 0,
        "works": set(),
        "chars": set(),
        "metrics": defaultdict(WStat),
        "stroke_atoms": defaultdict(StrokeAtomAcc),
        "morphology": defaultdict(WStat),
        "radicals": defaultdict(lambda: {"weight": 0.0, "count": 0, "chars": set()}),
        "exemplars": [],
    }


def _geometry_gate_sql(dialect: str, include_low_geometry: bool) -> str:
    if include_low_geometry:
        return "1=1"
    expr = (
        "COALESCE(json_extract_string(s2.structural_json, '$.geometry_confidence.level'), '')"
        if dialect == "duckdb"
        else "COALESCE(json_extract(s2.structural_json, '$.geometry_confidence.level'), '')"
    )
    return f"{expr} != 'low'"


def _count_low_geometry_skipped(conn: sqlite3.Connection, *, include_reference: bool = False) -> int:
    base = "s2.status='ok'"
    base += " AND s0.provenance_class IN ('authentic','copy_A')" if include_reference else " AND s0.production_eligible=1"
    row = conn.execute(
        f"""SELECT COUNT(*) FROM corpus_stage2 s2 JOIN corpus_stage0 s0 ON s0.record_id = s2.record_id
            WHERE {base} AND s2.effective_script IN ('kai','running','cursive','clerical','seal')
              AND COALESCE(json_extract(s2.structural_json, '$.geometry_confidence.level'), '') = 'low'"""
    ).fetchone()
    return int(row[0] or 0)


def _select_stage3_rows(conn: sqlite3.Connection, *, include_reference: bool = False, include_low_geometry: bool = False) -> list[sqlite3.Row]:
    script_filter = "s2.effective_script IN ('kai','running','cursive','clerical','seal')"
    if include_reference:
        where = f"s2.status='ok' AND s0.provenance_class IN ('authentic','copy_A') AND {script_filter}"
    else:
        where = f"s2.status='ok' AND s0.production_eligible=1 AND {script_filter}"
    where += f" AND {_geometry_gate_sql('sqlite', include_low_geometry)}"
    return conn.execute(
        f"""SELECT s2.record_id, s2.source_id, s2.dataset_id, s2.char, s2.effective_script,
                   s2.calligrapher, s2.quality_grade, s2.stroke_count, s2.structural_json,
                   s2.style_json, s2.strokes_z,
                   json_extract(m.morphology_json, '$.metrics') AS morphology_metrics_json
            FROM corpus_stage2 s2 JOIN corpus_stage0 s0 ON s0.record_id = s2.record_id
            LEFT JOIN corpus_morphology m ON m.record_id = s2.record_id
            WHERE {where}
            ORDER BY s2.effective_script, s2.char, s2.record_id"""
    ).fetchall()


def _build_input_weights(conn: sqlite3.Connection, include_reference: bool = False, include_low_geometry: bool = False) -> dict[str, float]:
    where = (
        "s2.status='ok' AND s0.provenance_class IN ('authentic','copy_A')"
        if include_reference else
        "s2.status='ok' AND s0.production_eligible=1"
    )
    where += f" AND {_geometry_gate_sql('sqlite', include_low_geometry)}"
    rows = conn.execute(
        f"""SELECT s2.source_id, COUNT(*) FROM corpus_stage2 s2
            JOIN corpus_stage0 s0 ON s0.record_id = s2.record_id
            WHERE {where} AND s2.effective_script IN ('kai','running','cursive','clerical','seal')
            GROUP BY s2.source_id"""
    ).fetchall()
    return {str(r[0]): 1.0 / max(1, int(r[1])) for r in rows}


def _duckdb_rows_dicts(lake_dir: Path, sql: str) -> list[dict[str, Any]]:
    """Run a read-only query over the Parquet lake and materialise dict rows."""
    from mogu.store.analytics import connect_duckdb

    con = connect_duckdb(lake_dir, read_only=True)
    try:
        cur = con.execute(sql)
        cols = [d[0] for d in (cur.description or [])]
        return [dict(zip(cols, r)) for r in cur.fetchall()]
    finally:
        con.close()


def _duckdb_rows_iter(lake_dir: Path, sql: str, *, batch_size: int = 2000, deterministic_stream: bool = False):
    """Stream dict rows from DuckDB in bounded batches instead of fetchall()."""
    from mogu.store.analytics import connect_duckdb

    con = connect_duckdb(lake_dir, read_only=True)
    try:
        if deterministic_stream:
            # Single-thread scan with insertion-order preservation gives a stable
            # row order across runs without an in-memory wide-row ORDER BY.
            con.execute("SET threads=1")
            con.execute("SET preserve_insertion_order=true")
        cur = con.execute(sql)
        cols = [d[0] for d in (cur.description or [])]
        while True:
            batch = cur.fetchmany(max(1, int(batch_size)))
            if not batch:
                break
            for r in batch:
                yield dict(zip(cols, r))
    finally:
        con.close()


def _stage3_rows_sql(*, include_reference: bool, typed_morphology: bool = False, native_stream: bool = False, include_low_geometry: bool = False) -> str:
    script_filter = "s2.effective_script IN ('kai','running','cursive','clerical','seal')"
    if include_reference:
        where = f"s2.status='ok' AND s0.provenance_class IN ('authentic','copy_A') AND {script_filter}"
    else:
        where = f"s2.status='ok' AND s0.production_eligible=1 AND {script_filter}"
    where += f" AND {_geometry_gate_sql('duckdb', include_low_geometry)}"
    if typed_morphology:
        # Typed numeric projection: serialize the already-extracted float columns
        # instead of parsing the large morphology_json per row.
        morph_select = "to_json(m) AS morphology_metrics_json"
        morph_join = "LEFT JOIN corpus_morphology_metrics m ON m.record_id = s2.record_id"
    else:
        morph_select = "json_extract_string(m.morphology_json, '$.metrics') AS morphology_metrics_json"
        morph_join = "LEFT JOIN corpus_morphology m ON m.record_id = s2.record_id"
    # Native Parquet streaming avoids DuckDB's in-memory wide-row ORDER BY, which
    # exceeds the 2.7GB DuckDB limit on 390k rows with strokes_z blobs.  Rows are
    # sorted deterministically in Python after canonical extraction instead.
    order = "" if native_stream else " ORDER BY s2.effective_script, s2.char, s2.record_id"
    return f"""SELECT s2.record_id, s2.source_id, s2.dataset_id, s2.char, s2.effective_script,
                   s2.calligrapher, s2.quality_grade, s2.stroke_count, s2.structural_json,
                   s2.style_json, s2.strokes_z,
                   {morph_select}
            FROM corpus_stage2 s2 JOIN corpus_stage0 s0 ON s0.record_id = s2.record_id
            {morph_join}
            WHERE {where}{order}"""


def _select_stage3_rows_lake(lake_dir: Path, *, include_reference: bool = False, typed_morphology: bool = False, include_low_geometry: bool = False) -> list[dict[str, Any]]:
    return _duckdb_rows_dicts(
        lake_dir,
        _stage3_rows_sql(include_reference=include_reference, typed_morphology=typed_morphology, include_low_geometry=include_low_geometry),
    )


def _iter_stage3_rows_lake(
    lake_dir: Path,
    *,
    include_reference: bool = False,
    batch_size: int = 2000,
    typed_morphology: bool = False,
    include_low_geometry: bool = False,
):
    return _duckdb_rows_iter(
        lake_dir,
        _stage3_rows_sql(include_reference=include_reference, typed_morphology=typed_morphology, native_stream=True, include_low_geometry=include_low_geometry),
        batch_size=batch_size,
        deterministic_stream=True,
    )


def _build_input_weights_lake(lake_dir: Path, *, include_reference: bool = False, include_low_geometry: bool = False) -> dict[str, float]:
    where = (
        "s2.status='ok' AND s0.provenance_class IN ('authentic','copy_A')"
        if include_reference else
        "s2.status='ok' AND s0.production_eligible=1"
    )
    where += f" AND {_geometry_gate_sql('duckdb', include_low_geometry)}"
    sql = f"""SELECT s2.source_id, COUNT(*) AS n FROM corpus_stage2 s2
              JOIN corpus_stage0 s0 ON s0.record_id = s2.record_id
              WHERE {where} AND s2.effective_script IN ('kai','running','cursive','clerical','seal')
              GROUP BY s2.source_id"""
    rows = _duckdb_rows_dicts(lake_dir, sql)
    return {str(r["source_id"]): 1.0 / max(1, int(r["n"])) for r in rows}


def _count_low_geometry_skipped_lake(lake_dir: Path, *, include_reference: bool = False) -> int:
    eligible_pred = (
        "s2.status='ok' AND s0.provenance_class IN ('authentic','copy_A')"
        if include_reference else "s2.status='ok' AND s0.production_eligible=1"
    )
    rows = _duckdb_rows_dicts(
        lake_dir,
        f"""SELECT COUNT(*) AS n FROM corpus_stage2 s2 JOIN corpus_stage0 s0 ON s0.record_id=s2.record_id
            WHERE {eligible_pred} AND s2.effective_script IN ('kai','running','cursive','clerical','seal')
              AND COALESCE(json_extract_string(s2.structural_json, '$.geometry_confidence.level'), '') = 'low'""",
    )
    return int(rows[0]["n"] or 0) if rows else 0


def _count_unlabeled_skipped_lake(lake_dir: Path, *, include_reference: bool = False) -> int:
    eligible_pred = (
        "s2.status='ok' AND s0.provenance_class IN ('authentic','copy_A')"
        if include_reference else "s2.status='ok' AND s0.production_eligible=1"
    )
    rows = _duckdb_rows_dicts(
        lake_dir,
        f"""SELECT COUNT(*) AS n FROM corpus_stage2 s2 JOIN corpus_stage0 s0 ON s0.record_id=s2.record_id
            WHERE {eligible_pred} AND (s2.effective_script IS NULL OR s2.effective_script NOT IN ('kai','running','cursive','clerical','seal'))""",
    )
    return int(rows[0]["n"] or 0) if rows else 0


def _update_metrics(metrics: dict[str, WStat], values: dict[str, float | None], w: float) -> None:
    for k, v in values.items():
        if v is None:
            continue
        metrics[k].add(v, w)


def _resample_scalar_list(vals: list[float], k: int) -> list[float]:
    if not vals:
        return [1.0] * k
    if len(vals) == 1:
        return [vals[0]] * k
    out: list[float] = []
    n = len(vals)
    for i in range(k):
        pos = i * (n - 1) / max(1, k - 1)
        lo = int(math.floor(pos))
        hi = min(n - 1, lo + 1)
        frac = pos - lo
        out.append(vals[lo] * (1.0 - frac) + vals[hi] * frac)
    return out


def _semantic_slot_boxes(operator: str, components: list[str]) -> list[list[float]]:
    boxes = OP_SLOT_LAYOUTS.get(operator, OP_SLOT_LAYOUTS["single"])
    if not components:
        return []
    return [list(boxes[min(i, len(boxes) - 1)]) for i in range(len(components))]


def _assign_strokes_to_semantic_slots(
    strokes: list[dict[str, Any]],
    slot_boxes: list[list[float]],
    operator: str | None = None,
) -> list[list[dict[str, Any]]]:
    """Assign each stroke to one semantic IDS slot (left/right/top/bottom/outer/inner...).

    Stage 2 strokes do not carry a component id.  For simple two-part left/right and
    top/bottom operators the split boundary is adapted from the largest whitespace gap
    in stroke midpoint coordinates (regularised toward the canonical OP_SLOT_LAYOUTS
    boundary), because real exemplars shift/scale inside the template.  For other
    operators the stroke midpoint is matched against the canonical slot boxes; when
    enclosing boxes overlap, the smaller (inner) box wins and outer-frame strokes remain
    in the outer slot.
    """
    assigned: list[list[dict[str, Any]]] = [[] for _ in slot_boxes]
    if not slot_boxes:
        return assigned
    if len(slot_boxes) == 1:
        return [list(strokes)]
    stroke_info: list[tuple[dict[str, Any], float, float]] = []
    for st in strokes:
        if not isinstance(st, dict):
            continue
        pts: list[tuple[float, float]] = []
        for key in ("entry_pt", "exit_pt"):
            p = st.get(key)
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                pts.append((float(p[0]), float(p[1])))
        for p in st.get("body_samples") or []:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                pts.append((float(p[0]), float(p[1])))
        if not pts:
            continue
        cx = (min(p[0] for p in pts) + max(p[0] for p in pts)) * 0.5
        cy = (min(p[1] for p in pts) + max(p[1] for p in pts)) * 0.5
        stroke_info.append((st, cx, cy))
    if len(slot_boxes) == 2 and operator in ("⿰", "⿱") and len(stroke_info) >= 2:
        axis = 0 if operator == "⿰" else 1
        coords = sorted((cx if axis == 0 else cy) for _st, cx, cy in stroke_info)
        span = max(1.0, coords[-1] - coords[0])
        b0, b1 = slot_boxes
        if axis == 0:
            canonical = 0.5 * ((b0[0] + b0[2]) * 0.5 + (b1[0] + b1[2]) * 0.5)
        else:
            canonical = 0.5 * ((b0[1] + b0[3]) * 0.5 + (b1[1] + b1[3]) * 0.5)
        best_gap, best_boundary = -1.0, canonical
        for a, b in zip(coords, coords[1:]):
            gap = b - a
            if gap <= 1e-6:
                continue
            boundary = (a + b) * 0.5
            # Stay away from the extreme tails where an outlier stroke would dominate.
            if boundary < coords[0] + 0.12 * span or boundary > coords[-1] - 0.12 * span:
                continue
            score = gap - 0.30 * abs(boundary - canonical)
            if score > best_gap:
                best_gap, best_boundary = score, boundary
        if best_gap < 0.025 * span:
            best_boundary = canonical
        for st, cx, cy in stroke_info:
            c = cx if axis == 0 else cy
            assigned[0 if c <= best_boundary else 1].append(st)
        if assigned[0] and assigned[1]:
            return assigned
        assigned = [[] for _ in slot_boxes]
    expanded: list[tuple[float, float, float, float]] = []
    for b in slot_boxes:
        w, h = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
        mx, my = max(45.0, 0.08 * w), max(45.0, 0.08 * h)
        expanded.append((b[0] - mx, b[1] - my, b[2] + mx, b[3] + my))
    areas = [max(1.0, (b[2] - b[0]) * (b[3] - b[1])) for b in slot_boxes]
    for st, cx, cy in stroke_info:
        inside = [
            i for i, (x0, y0, x1, y1) in enumerate(expanded) if x0 <= cx <= x1 and y0 <= cy <= y1
        ]
        if inside:
            # Prefer the most specific (smallest) slot box when boxes overlap (enclosure).
            best = min(inside, key=lambda i: (areas[i], i))
        else:
            def _edge_dist(i: int) -> float:
                x0, y0, x1, y1 = slot_boxes[i]
                dx = x0 - cx if cx < x0 else (cx - x1 if cx > x1 else 0.0)
                dy = y0 - cy if cy < y0 else (cy - y1 if cy > y1 else 0.0)
                return math.hypot(dx, dy) / max(1.0, math.sqrt(areas[i]))
            best = min(range(len(slot_boxes)), key=lambda i: (_edge_dist(i), i))
        assigned[best].append(st)
    return assigned


def _stage3_radical_geometry(
    strokes: list[dict[str, Any]],
    structural: dict[str, Any],
    *,
    slot: str = "single",
    slot_box: list[float] | None = None,
) -> dict[str, Any] | None:
    """Build compact 0..1000 vector geometry from the exemplar strokes of ONE radical.

    Stage 3 previously stored only component weights/exemplar chars; this makes the
    corpus skeleton itself usable by ``retrieve_for_char`` without requiring legacy L2
    style-pack radical banks.  Callers pass the strokes assigned to a semantic slot so
    the prototype is a real component (e.g. 木 on the left) rather than the whole glyph.
    Coordinates stay in the full-glyph 0..1000 frame so morphology position metrics and
    absolute placement remain meaningful; ``bbox_em``/ratios describe the component.
    """
    geom_strokes: list[dict[str, Any]] = []
    sig: list[str] = []
    for st in strokes:
        if not isinstance(st, dict):
            continue
        pts: list[list[float]] = []
        entry = st.get("entry_pt")
        exitp = st.get("exit_pt")
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            pts.append([float(entry[0]), float(entry[1])])
        for bp in st.get("body_samples") or []:
            if isinstance(bp, (list, tuple)) and len(bp) >= 2:
                pts.append([float(bp[0]), float(bp[1])])
        if isinstance(exitp, (list, tuple)) and len(exitp) >= 2:
            pts.append([float(exitp[0]), float(exitp[1])])
        if len(pts) < 2:
            continue
        cls = str(st.get("stroke_class") or "dian")
        env_raw = st.get("pressure_envelope")
        env = [float(x) for x in env_raw] if isinstance(env_raw, list) and env_raw else [1.0] * 12
        env = _resample_scalar_list(env, len(pts))
        rl = _f(st.get("r_left_mean"))
        rr = _f(st.get("r_right_mean"))
        radii = [v for v in (rl, rr) if v is not None]
        r_avg = (sum(radii) / len(radii)) if radii else 3.0
        # Stage 1 pressure envelope is relative to mean skeleton radius; convert px on the
        # 108-unit canvas into 0..1000 em-space width units.
        base_width_em = max(4.0, 2.0 * max(0.5, r_avg) * (1000.0 / 108.0))
        widths = [max(3.0, min(220.0, w * base_width_em)) for w in env]
        geom_strokes.append({
            "kind": cls,
            "centerline_em": [[round(p[0], 1), round(p[1], 1)] for p in pts],
            "widths_em": [round(w, 2) for w in widths],
        })
        sig.append(cls)
    if not geom_strokes:
        return None
    xs = [p[0] for st in geom_strokes for p in st["centerline_em"]]
    ys = [p[1] for st in geom_strokes for p in st["centerline_em"]]
    b: list[float] = [min(xs), min(ys), max(xs), max(ys)]
    bw = max(1.0, b[2] - b[0])
    bh = max(1.0, b[3] - b[1])
    return {
        "strokes": geom_strokes,
        "stroke_kind_signature": sig,
        "stroke_count": len(geom_strokes),
        "slot": slot,
        "bbox_em": [round(v, 1) for v in b],
        "width_ratio": round(bw / 1000.0, 4),
        "height_ratio": round(bh / 1000.0, 4),
        "aspect_ratio": round(bw / bh, 4),
    }


def _radical_inc(
    container: dict[str, Any],
    comps: list[str],
    ch: str,
    w: float,
    *,
    geometries: list[dict[str, Any] | None] | None = None,
    geometry: dict[str, Any] | None = None,
    slots: list[str] | None = None,
    score: float = 0.0,
    info: dict[str, Any] | None = None,
) -> None:
    for i, c in enumerate(comps):
        slot = (slots[i] if slots and i < len(slots) else "single")
        key = f"{c}\u0000{slot}"
        item = container.setdefault(
            key,
            {"weight": 0.0, "count": 0, "chars": set(), "best_geometry": None,
             "best_score": -1e9, "best_info": {}, "component": c, "slot": slot},
        )
        item["weight"] += w
        item["count"] += 1
        if len(item["chars"]) < 6:
            item["chars"].add(ch)
        g = geometries[i] if geometries is not None and i < len(geometries) else geometry
        if g and (item.get("best_geometry") is None or score > float(item.get("best_score", -1e9))):
            item["best_geometry"] = g
            item["best_score"] = float(score)
            item["best_info"] = dict(info or {})
            item["slot"] = g.get("slot") or slot


def _radical_list(container: dict[str, Any], limit: int, *, confidence: float = 0.5) -> list[dict[str, Any]]:
    items = sorted(container.items(), key=lambda kv: (-kv[1]["weight"], -kv[1]["count"], kv[0]))[:limit]
    out = []
    for comp_key, d in items:
        comp = str(d.get("component") or comp_key.split("\u0000", 1)[0])
        entry: dict[str, Any] = {
            "component": comp,
            "weight": round(float(d["weight"]), 3),
            "count": int(d["count"]),
            "exemplar_chars": sorted(d["chars"])[:6],
        }
        geom = d.get("best_geometry")
        if isinstance(geom, dict) and geom.get("strokes"):
            info = d.get("best_info") or {}
            entry.update({
                "schema_version": "radical-proto/2.0",
                "source_glyph_id": info.get("record_id") or f"stage3:{comp}",
                "source_record_id": info.get("record_id"),
                "calligrapher": info.get("calligrapher"),
                "stroke_count": int(geom.get("stroke_count") or info.get("stroke_count") or 0),
                "slot": str(geom.get("slot") or d.get("slot") or "single"),
                "provenance_grade": "authentic",
                "migrated": False,
                "confidence": round(float(confidence), 3),
                "stroke_kind_signature": list(geom.get("stroke_kind_signature") or []),
                "bbox_em": geom.get("bbox_em"),
                "width_ratio": geom.get("width_ratio"),
                "height_ratio": geom.get("height_ratio"),
                "aspect_ratio": geom.get("aspect_ratio"),
                "strokes": geom.get("strokes"),
            })
        out.append(entry)
    return out


def _shrink_atom(raw: dict[str, Any], prior: dict[str, Any] | None, alpha: float) -> dict[str, Any]:
    out = dict(raw)
    if not prior or int(raw.get("sample_count", 0)) == 0:
        if prior:
            out = dict(prior)
            out["sample_count"] = int(raw.get("sample_count", 0))
            out["prior_fallback"] = True
        return out
    a = max(0.0, min(1.0, alpha))
    for mk, vk in (
        ("angle_mean_deg", "angle_var_deg"),
        ("arc_chord_ratio_mean", "arc_chord_ratio_var"),
        ("chord_len_mean", "chord_len_var"),
        ("radius_mean_px", "radius_var"),
    ):
        om = float(raw.get(mk, 0.0) or 0.0)
        ov = float(raw.get(vk, 0.0) or 0.0)
        pm = float(prior.get(mk, om) or 0.0)
        pv = float(prior.get(vk, ov) or 0.0)
        m, v = _shrink_mean_var(om, ov, pm, pv, a)
        out[mk] = m
        out[vk] = v
    p_raw = raw.get("pressure_envelope_mean") or [1.0] * 12
    p_prior = prior.get("pressure_envelope_mean") or [1.0] * 12
    out["pressure_envelope_mean"] = [round(a * float(x) + (1 - a) * float(y), 4) for x, y in zip(p_raw, p_prior)]
    out["shrunk_toward_category"] = True
    return out


def _piecewise_prior(cat_prior: dict[str, float], chassis_sc: int, rule: dict[str, float]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Fallback prior for characters never observed in a category."""
    sc_mean = max(1.0, chassis_sc * float(rule["mean_scale"]))
    sc_var = float(rule["var_base"])
    sc_prior = {
        "mean": round(sc_mean, 3),
        "var": round(sc_var, 3),
        "min_allowed": max(1, int(math.floor(sc_mean * float(rule["min_ratio"])))),
        "max_allowed": max(1, int(math.ceil(sc_mean * float(rule["max_ratio"])))),
    }
    sc_prior["max_allowed"] = max(sc_prior["min_allowed"], sc_prior["max_allowed"])
    prop = {
        "aspect_mean": cat_prior["aspect_mean"], "aspect_var": cat_prior["aspect_var"],
        "kangjian_mean": cat_prior["kangjian_mean"], "kangjian_var": cat_prior["kangjian_var"],
        "zhonggong_mean": cat_prior["zhonggong_mean"], "zhonggong_var": cat_prior["zhonggong_var"],
    }
    stroke_stats = {
        "thick_thin_mean": cat_prior["thick_thin_mean"], "thick_thin_var": cat_prior["thick_thin_var"],
        "ink_density_mean": cat_prior["ink_density_mean"], "ink_density_var": cat_prior["ink_density_var"],
        "arch_mean": cat_prior["arch_mean"], "arch_var": cat_prior["arch_var"],
        "ligature_mean": cat_prior["ligature_mean"], "ligature_var": cat_prior["ligature_var"],
        "wobble_mean": cat_prior["wobble_mean"], "wobble_var": cat_prior["wobble_var"],
        "stroke_radius_mean": cat_prior["stroke_radius_mean"], "stroke_radius_var": cat_prior["stroke_radius_var"],
    }
    return sc_prior, prop, stroke_stats


def _shrink_morph_stats(
    raw: dict[str, Any],
    prior: dict[str, dict[str, float]] | None,
    alpha: float,
) -> dict[str, Any]:
    """Empirical-Bayes shrink expert-morphology metrics for one character."""
    stats = _all_metric_stats(raw or {})
    out: dict[str, Any] = {}
    prior = prior or {}
    for k in MORPHOLOGY_KEYS:
        st = stats.get(k)
        if not st or not st.get("n"):
            continue
        om = float(st.get("mean", 0.0) or 0.0)
        ov = float(st.get("var", 0.0) or 0.0)
        pr = prior.get(k) or {}
        if "mean" in pr and "var" in pr:
            m, v = _shrink_mean_var(om, ov, float(pr["mean"]), float(pr["var"]), alpha)
            src = "shrunk_to_category"
        else:
            m, v = om, ov
            src = "raw"
        out[k] = {
            "mean": round(m, 4), "var": round(v, 4), "n": int(st.get("n", 0) or 0),
            "sample_count": int(st.get("count", 0) or 0), "source": src,
        }
    return out


def _observed_char_record(
    cat: str,
    chassis: dict[str, Any],
    group: dict[str, Any],
    cat_prior: dict[str, float],
    cat_conf: float,
    rule: dict[str, float],
    now: str,
    morph_prior: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    stats = _metric_stats(group["metrics"])
    n = int(group["n"])
    n_eff = float(stats.get("aspect", {}).get("n_eff", 0.0) or 0.0)
    # Empirical-Bayes weight from raw support (bounded), independent of page weights.
    alpha = min(0.95, n / (n + CHAR_SHRINK_N))
    def blended(key: str, prior_key: str) -> tuple[float, float]:
        obs_m = float(stats.get(key, {}).get("mean", 0.0) or 0.0)
        obs_v = float(stats.get(key, {}).get("var", 0.0) or 0.0)
        pm = float(cat_prior.get(prior_key + "_mean", DEFAULT_CAT_PRIOR.get(prior_key + "_mean", 0.0)) or 0.0)
        pv = float(cat_prior.get(prior_key + "_var", DEFAULT_CAT_PRIOR.get(prior_key + "_var", 0.0)) or 0.0)
        return _shrink_mean_var(obs_m, obs_v, pm, pv, alpha)

    aspect_m, aspect_v = blended("aspect", "aspect")
    zg_m, zg_v = blended("zhonggong", "zhonggong")
    kj_m, kj_v = blended("kangjian", "kangjian")
    sc_m, sc_v = blended("stroke_count", "stroke_count")
    tt_m, tt_v = blended("thick_thin", "thick_thin")
    ink_m, ink_v = blended("ink_density", "ink_density")
    arch_m, arch_v = blended("arch", "arch")
    lig_m, lig_v = blended("ligature", "ligature")
    wob_m, wob_v = blended("wobble", "wobble")
    rad_m, rad_v = blended("stroke_radius", "stroke_radius")
    len_m, len_v = blended("stroke_len", "stroke_len")

    sc_mean = max(1.0, sc_m)
    sc_std = math.sqrt(max(0.25, sc_v))
    if n >= 3:
        min_allowed = max(1, int(math.floor(sc_mean - 1.5 * sc_std)))
        max_allowed = max(min_allowed, int(math.ceil(sc_mean + 1.5 * sc_std)))
    else:
        min_allowed = max(1, int(math.floor(sc_mean * float(rule["min_ratio"]))))
        max_allowed = max(min_allowed, int(math.ceil(sc_mean * float(rule["max_ratio"]))))

    comp_var = round(18.0 + 24.0 * (1.0 - alpha), 1)
    boxes = OP_SLOT_LAYOUTS.get(chassis["ids_operator"], OP_SLOT_LAYOUTS["single"])
    comp_slots = []
    for i, comp in enumerate(chassis["components"]):
        slot_box = boxes[min(i, len(boxes) - 1)]
        comp_slots.append(
            {
                "component": comp,
                "box_mean": [round(float(x), 1) for x in slot_box],
                "box_var": [comp_var] * 4,
            }
        )
    source = "observed" if (n >= 3 and len(group["works"]) >= 2) else "mixed"
    confidence = round(min(0.98, cat_conf * (0.35 + 0.65 * alpha)), 3)
    top_masters = [
        {"calligrapher": str(a), "count": int(c)}
        for a, c in sorted(group["masters"].items(), key=lambda kv: (-int(kv[1]), str(kv[0])))[:5]
    ]
    best = group.get("best") or {}
    return {
        "schema_version": SCHEMA_VERSION,
        "char": chassis["char"],
        "script_category": cat,
        "in_gb2312": bool(chassis["in_gb2312"]),
        "ids": chassis["ids"],
        "ids_operator": chassis["ids_operator"],
        "components": list(chassis["components"]),
        "component_slots": comp_slots,
        "stroke_count_prior": {
            "mean": round(sc_mean, 3),
            "var": round(sc_v, 3),
            "min_allowed": int(min_allowed),
            "max_allowed": int(max_allowed),
        },
        "stroke_order_priors": list(chassis["stroke_order_priors"]),
        "proportion_stats": {
            "aspect_mean": round(aspect_m, 4), "aspect_var": round(aspect_v, 4),
            "kangjian_mean": round(kj_m, 4), "kangjian_var": round(kj_v, 4),
            "zhonggong_mean": round(zg_m, 4), "zhonggong_var": round(zg_v, 4),
        },
        "stroke_stats": {
            "thick_thin_mean": round(tt_m, 4), "thick_thin_var": round(tt_v, 4),
            "ink_density_mean": round(ink_m, 4), "ink_density_var": round(ink_v, 4),
            "arch_mean": round(arch_m, 4), "arch_var": round(arch_v, 4),
            "ligature_mean": round(lig_m, 4), "ligature_var": round(lig_v, 4),
            "wobble_mean": round(wob_m, 4), "wobble_var": round(wob_v, 4),
            "stroke_radius_mean": round(rad_m, 4), "stroke_radius_var": round(rad_v, 4),
            "stroke_len_mean": round(len_m, 4), "stroke_len_var": round(len_v, 4),
        },
        "morphology_stats": _shrink_morph_stats(group.get("morphology", {}), morph_prior, alpha),
        "exemplar_support_count": int(n),
        "work_count": int(len(group["works"])),
        "master_count": int(len(group["masters"])),
        "n_eff": round(n_eff, 3),
        "shrink_weight": round(alpha, 4),
        "source": source,
        "confidence": confidence,
        "weighting_mode": "page_balanced_mean_var",
        "top_masters": top_masters,
        "exemplar_record_id": best.get("record_id"),
        "exemplar_source_id": best.get("source_id"),
        "exemplar_strokes": list(best.get("exemplar_strokes") or []),
        "updated_at": now,
    }


def _build_unseen_template(
    cat: str,
    cat_prior: dict[str, float],
    cat_conf: float,
    rule: dict[str, float],
    morph_prior: dict[str, dict[str, float]] | None,
    now: str,
) -> dict[str, Any]:
    """Category-constant parts of chassis-prior records, built once per script.

    Most of the 51k full-charset bank rows are unseen chassis priors; previously every row
    re-rounded ~50 morphology dimensions and re-serialized identical stats columns.  Sharing
    the template cuts millions of round() calls and ~4 JSON dumps per row.
    """
    prop_stats = {
        "aspect_mean": cat_prior["aspect_mean"], "aspect_var": cat_prior["aspect_var"],
        "kangjian_mean": cat_prior["kangjian_mean"], "kangjian_var": cat_prior["kangjian_var"],
        "zhonggong_mean": cat_prior["zhonggong_mean"], "zhonggong_var": cat_prior["zhonggong_var"],
    }
    stroke_stats = {
        "thick_thin_mean": cat_prior["thick_thin_mean"], "thick_thin_var": cat_prior["thick_thin_var"],
        "ink_density_mean": cat_prior["ink_density_mean"], "ink_density_var": cat_prior["ink_density_var"],
        "arch_mean": cat_prior["arch_mean"], "arch_var": cat_prior["arch_var"],
        "ligature_mean": cat_prior["ligature_mean"], "ligature_var": cat_prior["ligature_var"],
        "wobble_mean": cat_prior["wobble_mean"], "wobble_var": cat_prior["wobble_var"],
        "stroke_radius_mean": cat_prior["stroke_radius_mean"], "stroke_radius_var": cat_prior["stroke_radius_var"],
        "stroke_len_mean": cat_prior["stroke_len_mean"], "stroke_len_var": cat_prior["stroke_len_var"],
    }
    morph_stats = {
        k: {"mean": round(float(v["mean"]), 4), "var": round(float(v["var"]), 4), "n": 0, "source": "category_prior"}
        for k, v in (morph_prior or {}).items()
        if "mean" in v and "var" in v
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "script_category": cat,
        "proportion_stats": prop_stats,
        "stroke_stats": stroke_stats,
        "morphology_stats": morph_stats,
        "confidence": round(0.30 * cat_conf, 3),
        "weighting_mode": "page_balanced_mean_var",
        "updated_at": now,
        "_prop_json": _json_compact(prop_stats),
        "_stroke_json": _json_compact(stroke_stats),
        "_morph_json": _json_compact(morph_stats),
        "_sc_json_by_count": {},
        "_const_tail_json": (
            f'"proportion_stats":{_json_compact(prop_stats)},'
            f'"stroke_stats":{_json_compact(stroke_stats)},'
            f'"morphology_stats":{_json_compact(morph_stats)},'
            f'"exemplar_support_count":0,"work_count":0,"master_count":0,'
            f'"n_eff":0.0,"shrink_weight":0.0,"source":"chassis_prior",'
            f'"confidence":{round(0.30 * cat_conf, 3)},'
            f'"weighting_mode":"page_balanced_mean_var",'
            f'"top_masters":[],"exemplar_record_id":null,"exemplar_source_id":null,'
            f'"exemplar_strokes":[],"updated_at":{_json_compact(now)}'
        ),
    }


def _unseen_char_record(
    cat: str,
    chassis: dict[str, Any],
    cat_prior: dict[str, float],
    cat_conf: float,
    rule: dict[str, float],
    now: str,
    morph_prior: dict[str, dict[str, float]] | None = None,
    *,
    template: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if template is None:
        template = _build_unseen_template(cat, cat_prior, cat_conf, rule, morph_prior, now)
    sc_mean = max(1.0, chassis["stroke_count"] * float(rule["mean_scale"]))
    sc_var = float(rule["var_base"])
    sc_prior = {
        "mean": round(sc_mean, 3),
        "var": round(sc_var, 3),
        "min_allowed": max(1, int(math.floor(sc_mean * float(rule["min_ratio"])))),
        "max_allowed": max(1, int(math.ceil(sc_mean * float(rule["max_ratio"])))),
    }
    sc_prior["max_allowed"] = max(sc_prior["min_allowed"], sc_prior["max_allowed"])
    # The stroke-count prior depends only on (script rule, chassis stroke_count); cache its
    # serialized form on the template so 51k rows share a few hundred JSON strings.
    sc_json = template.get("_sc_json_by_count")
    if sc_json is not None:
        sc_key = int(chassis["stroke_count"])
        cached_sc = sc_json.get(sc_key)
        if cached_sc is None:
            cached_sc = _json_compact(sc_prior)
            sc_json[sc_key] = cached_sc
        sc_json[str(chassis["char"])] = cached_sc
    comp_slots = chassis.get("_unseen_component_slots")
    if comp_slots is None:
        boxes = OP_SLOT_LAYOUTS.get(chassis["ids_operator"], OP_SLOT_LAYOUTS["single"])
        comp_slots = [
            {
                "component": comp,
                "box_mean": [round(float(x), 1) for x in boxes[min(i, len(boxes) - 1)]],
                "box_var": [42.0] * 4,
            }
            for i, comp in enumerate(chassis["components"])
        ]
        chassis["_unseen_component_slots"] = comp_slots
    return {
        "schema_version": template["schema_version"],
        "char": chassis["char"],
        "script_category": cat,
        "in_gb2312": bool(chassis["in_gb2312"]),
        "ids": chassis["ids"],
        "ids_operator": chassis["ids_operator"],
        "components": list(chassis["components"]),
        "component_slots": comp_slots,
        "stroke_count_prior": sc_prior,
        "stroke_order_priors": list(chassis["stroke_order_priors"]),
        "proportion_stats": template["proportion_stats"],
        "stroke_stats": template["stroke_stats"],
        "morphology_stats": template["morphology_stats"],
        "exemplar_support_count": 0,
        "work_count": 0,
        "master_count": 0,
        "n_eff": 0.0,
        "shrink_weight": 0.0,
        "source": "chassis_prior",
        "confidence": template["confidence"],
        "weighting_mode": template["weighting_mode"],
        "top_masters": [],
        "exemplar_record_id": None,
        "exemplar_source_id": None,
        "exemplar_strokes": [],
        "updated_at": template["updated_at"],
    }


_STAGE3_COLS = [
    "script_category", "char", "in_gb2312", "ids", "ids_operator", "components_json",
    "source", "support_count", "work_count", "master_count", "confidence",
    "stroke_count_prior_json", "proportion_stats_json", "component_slots_json",
    "stroke_order_priors_json", "stroke_stats_json", "top_masters_json",
    "record_json", "updated_at",
]

_CAT_MASTER_COLS = [
    "script_category", "glyph_count", "work_count", "master_count", "observed_chars",
    "confidence", "macro_metrics_json", "stroke_atoms_json", "radical_bank_json",
    "exemplar_chars_json", "payload_json", "updated_at",
]

_MASTER_ASSET_COLS = [
    "master_key", "calligrapher", "script_category", "glyph_count", "work_count",
    "support_chars", "confidence", "asset_json", "updated_at",
]


def _upsert_rows(conn: sqlite3.Connection, table: str, cols: list[str], rows: list[dict[str, Any]], conflict_cols: tuple[str, ...]) -> None:
    if not rows:
        return
    placeholders = ",".join("?" for _ in cols)
    updates = ",".join(f"{c}=excluded.{c}" for c in cols if c not in conflict_cols)
    sql = f"INSERT INTO {table} ({','.join(cols)}) VALUES ({placeholders}) ON CONFLICT({','.join(conflict_cols)}) DO UPDATE SET {updates}"
    conn.executemany(sql, [tuple(r.get(c) for c in cols) for r in rows])


def _write_json(path: Path, obj: Any, *, pretty: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, indent=2 if pretty else None, separators=None if pretty else (",", ":"))
    path.write_text(text, encoding="utf-8")


def _build_category_master(
    cat: str,
    agg: dict[str, Any],
    now: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, float], float]:
    stats = _metric_stats(agg["metrics"])
    macro_raw = _macro_from_stats(stats)
    n = int(agg["glyph_count"])
    n_eff = max((float(stats[k].get("n_eff", 0.0) or 0.0) for k in _METRIC_KEYS), default=0.0)
    n_works = len(agg["works"])
    n_masters = len(agg["masters"])
    conf = _weighted_confidence(n_eff, n_works) if n > 0 else 0.0
    macro = dict(macro_raw)
    macro.update(
        {
            "glyph_count": n,
            "work_count": n_works,
            "master_count": n_masters,
            "observed_chars": len(agg["by_char"]),
            "weighting_mode": "page_balanced_mean_var",
            "confidence": conf,
        }
    )
    cat_prior = _cat_prior_from_macro(macro)
    stroke_atoms: dict[str, Any] = {}
    all_classes = set(agg["stroke_atoms"].keys()) | set(STROKE_CLASSES)
    for cls in _stroke_class(all_classes):
        acc = agg["stroke_atoms"].get(cls)
        d = acc.to_dict() if acc is not None else StrokeAtomAcc().to_dict()
        d["availability"] = bool(int(d.get("sample_count", 0)) > 0)
        d["confidence"] = round(min(0.98, conf * (0.35 + 0.65 * min(1.0, int(d.get("sample_count", 0)) / 500.0))), 3)
        stroke_atoms[cls] = d
    macros = macro
    morph_stats = _all_metric_stats(agg.get("morphology", {}))
    morphology_macro: dict[str, Any] = {}
    for k in MORPHOLOGY_KEYS:
        st = morph_stats.get(k) or {}
        if st.get("n"):
            morphology_macro[k] = {
                "mean": round(float(st.get("mean", 0.0) or 0.0), 4),
                "var": round(float(st.get("var", 0.0) or 0.0), 4),
                "n": int(st.get("n", 0) or 0),
                "sample_count": int(st.get("count", 0) or 0),
                "n_eff": round(float(st.get("n_eff", 0.0) or 0.0), 4),
                "availability": True,
            }
    radical_bank = _radical_list(agg["radicals"], 50, confidence=conf)
    exemplars = []
    for ch, g in agg["by_char"].items():
        best = g.get("best") or {}
        exemplars.append(
            {
                "char": ch,
                "support_count": int(g["n"]),
                "work_count": len(g["works"]),
                "master_count": len(g["masters"]),
                "score": float(best.get("score", 0.0) or 0.0),
                "record_id": best.get("record_id"),
                "source_id": best.get("source_id"),
                "calligrapher": best.get("calligrapher"),
                "stroke_count": best.get("stroke_count"),
            }
        )
    exemplars.sort(key=lambda x: (-x["support_count"], -x["work_count"], -x["score"], x["char"]))
    exemplars = exemplars[:32]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "script_category": cat,
        "is_top_level_category": True,
        "canonical_5_categories": list(CANONICAL_SCRIPT_5),
        "weighting_mode": "page_balanced_mean_var",
        "generated_utc": now,
        "macro_metrics": macros,
        "morphology_macro": morphology_macro,
        "morphology_dimensions": len(morphology_macro),
        "stroke_atoms": stroke_atoms,
        "radical_bank": radical_bank,
        "exemplars": exemplars,
        "source_stats": {
            "production_eligible_glyphs": n,
            "observed_chars": len(agg["by_char"]),
            "work_count": n_works,
            "master_count": n_masters,
        },
    }
    _pe = _partial_evidence_to_dict(agg.get("partial_evidence"))
    if _pe:
        payload["partial_evidence"] = _pe
        payload["source_stats"]["partial_glyphs_consumed"] = int(_pe.get("partial_stroke_glyphs", 0)) + int(_pe.get("partial_detail_glyphs", 0))
    row = {
        "script_category": cat,
        "glyph_count": n,
        "work_count": n_works,
        "master_count": n_masters,
        "observed_chars": len(agg["by_char"]),
        "confidence": conf,
        "macro_metrics_json": _json_compact(macro),
        "stroke_atoms_json": _json_compact(stroke_atoms),
        "radical_bank_json": _json_compact(radical_bank),
        "exemplar_chars_json": _json_compact(exemplars),
        "payload_json": _json_compact(payload),
        "updated_at": now,
    }
    return row, payload, stroke_atoms, cat_prior, conf



_STAGE3_WORKER_CHASSIS: dict[str, dict[str, Any]] = {}


def _stage3_worker_init(chassis_map: dict[str, dict[str, Any]]) -> None:
    global _STAGE3_WORKER_CHASSIS
    _STAGE3_WORKER_CHASSIS = chassis_map


def _row_quality_weight(structural: dict[str, Any] | None) -> float:
    """Per-glyph reliability multiplier for Stage 3 statistical aggregation.

    Page-balanced weights prevent prolific works from dominating, but they ignore
    crop resolution and geometry-confidence differences inside a page.  Down-weight
    low-resolution or weakly-fit glyphs conservatively (never below 0.40) so L1/L2
    medians and style tokens favour the cleanest real observations while retaining
    every eligible sample.
    """
    if not isinstance(structural, dict):
        return 1.0
    gc = structural.get("geometry_confidence")
    gc_score = 0.75
    if isinstance(gc, dict):
        try:
            gc_score = float(gc.get("score"))
        except (TypeError, ValueError):
            gc_score = 0.75
    res = structural.get("resolution")
    res_w = 1.0
    if isinstance(res, dict):
        try:
            res_w = float(res.get("resolution_weight"))
        except (TypeError, ValueError):
            res_w = 1.0
    gc_score = max(0.0, min(1.0, gc_score if math.isfinite(gc_score) else 0.75))
    res_w = max(0.0, min(1.0, res_w if math.isfinite(res_w) else 1.0))
    q = (0.45 + 0.55 * math.sqrt(gc_score)) * (0.55 + 0.45 * res_w)
    return round(max(0.40, min(1.0, q)), 4)


def _stage3_decode_row_tuple(
    row_t: tuple[Any, ...],
    chassis_map: dict[str, dict[str, Any]],
) -> tuple[Any, ...]:
    """Decode & compute per-row geometry/morphology/slots for a single Stage 3 row."""
    (
        record_id, cat, src, callig, ch, stroke_count,
        structural_json, style_json, strokes_z, morphology_metrics_json,
    ) = row_t
    try:
        structural = json.loads(structural_json) if structural_json else {}
        style = json.loads(style_json) if style_json else {}
        strokes = json.loads(zlib.decompress(strokes_z).decode("utf-8")) if strokes_z else []
    except Exception:
        strokes = []
        structural = {}
        style = {}
    if not isinstance(strokes, list):
        strokes = []
    morph_metrics = None
    try:
        if morphology_metrics_json:
            morph_metrics = json.loads(morphology_metrics_json)
    except Exception:
        morph_metrics = None
    mvals = flatten_morphology_metrics({"metrics": morph_metrics} if isinstance(morph_metrics, dict) else None)
    arc_r = _f(structural.get("aspect_ratio"))
    zg = _f(structural.get("zhonggong_ratio"))
    has_heng = bool(style.get("has_horizontal_stroke"))
    kj = _f(style.get("kangjian_deg")) if has_heng else None
    sc = float(stroke_count or 0)
    radii, lens = [], []
    stroke_atoms_rows: list[tuple[str, float, float, float, float, list[float]]] = []
    for st in strokes:
        if not isinstance(st, dict):
            continue
        ang, arc, length, radius, pressure = _stroke_geom(st)
        radii.append(radius)
        lens.append(length)
        cls = str(st.get("stroke_class") or "")
        if cls in STROKE_CLASSES:
            stroke_atoms_rows.append((cls, ang, arc, length, radius, pressure))
    avg_radius = (sum(radii) / len(radii)) if radii else None
    avg_len = (sum(lens) / len(lens)) if lens else None
    vals = {
        "aspect": arc_r,
        "zhonggong": zg,
        "kangjian": kj,
        "stroke_count": sc if sc > 0 else None,
        "thick_thin": _f(style.get("thick_thin_ratio")),
        "ink_density": _f(style.get("ink_density")),
        "arch": _f(style.get("arch_ratio")),
        "ligature": _f(style.get("ligature_rate")),
        "wobble": _f(style.get("wobble_rms_px")),
        "stroke_radius": avg_radius,
        "stroke_len": avg_len,
    }
    chassis_row = chassis_map.get(ch) or {
        "char": ch, "ids": ch, "ids_operator": "single", "components": [ch],
        "stroke_count": max(1, int(sc or 1)), "stroke_order_priors": [], "in_gb2312": _in_gb2312(ch),
    }
    score = _exemplar_score(chassis_row["stroke_count"], int(sc or 0), style, structural)
    comps_row = list(chassis_row.get("components") or [])
    op_row = str(chassis_row.get("ids_operator") or "single")
    slot_boxes = _semantic_slot_boxes(op_row, comps_row)
    slot_names_all = SLOT_NAMES.get(op_row, ("single",))
    slots_row = [
        slot_names_all[min(i, len(slot_names_all) - 1)] if len(comps_row) > 1 else "single"
        for i in range(len(comps_row))
    ]
    assigned_strokes = _assign_strokes_to_semantic_slots(strokes, slot_boxes, operator=op_row)
    comp_geoms = [
        _stage3_radical_geometry(
            assigned_strokes[i], structural, slot=slots_row[i], slot_box=slot_boxes[i]
        )
        for i in range(len(comps_row))
    ]
    if len(comps_row) == 1 and slots_row[0] == "single" and len(assigned_strokes[0]) == len(strokes):
        all_geom = comp_geoms[0]
    else:
        all_geom = _stage3_radical_geometry(strokes, structural)
    exemplar_strokes = list((all_geom or {}).get("strokes") or [])
    quality_weight = _row_quality_weight(structural)
    return (
        record_id, cat, src, callig, ch, int(sc or 0),
        mvals, vals, score, comps_row, slots_row, comp_geoms, exemplar_strokes, stroke_atoms_rows,
        quality_weight,
    )


def _stage3_decode_chunk(chunk: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    cmap = _STAGE3_WORKER_CHASSIS
    return [_stage3_decode_row_tuple(rt, cmap) for rt in chunk]


def run_stage3(
    db_path: str | Path,
    *,
    chassis_path: str | Path | None = None,
    export_dir: str | Path | None = None,
    include_reference: bool = False,
    progress: bool = True,
    lake_dir: str | Path | None = None,
    workers: int | None = None,
    stage_store: str = "auto",
    include_low_geometry: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    db_path = Path(db_path)
    from mogu.store import lakehouse as _lh
    # Resolve lake freshness BEFORE opening/initialising SQLite for write: init_db
    # may touch -wal / mtime and would otherwise make a fresh lake look stale.
    lake_used: dict[str, Any] | None = None
    lake_path: Path | None = None
    native_lake = _lh.resolve_stage_lake_dir(db_path, lake_dir, stage_store=stage_store)
    if native_lake is not None:
        lake_path = native_lake
        lake_used = {"lake_dir": str(native_lake), "reader": "duckdb_parquet_native"}
        if progress:
            print(f"[Stage 3] using native Parquet lake: {native_lake}", flush=True)
    elif lake_dir is not None:
        from mogu.store.analytics import lake_is_fresh

        candidate = Path(lake_dir).resolve()
        if stage_store == "parquet" or lake_is_fresh(candidate, db_path):
            lake_path = candidate
            lake_used = {"lake_dir": str(candidate), "reader": "duckdb_parquet"}
            if progress:
                print(f"[Stage 3] using fresh Parquet+DuckDB lake: {candidate}", flush=True)
        elif progress:
            print(f"[Stage 3] lake stale/missing at {candidate}; falling back to SQLite reader", flush=True)
    elif stage_store == "parquet":
        raise FileNotFoundError(f"stage_store=parquet requested but no native lake at {lake_dir or _lh.default_lake_dir(db_path)}")
    native_stage = bool(lake_used and lake_used.get("reader") == "duckdb_parquet_native")
    conn = init_db(db_path, include_stage_tables=False) if native_stage else init_db(db_path)
    try:
        if chassis_path is None:
            chassis_path = db_path.parent / "layer0_structural" / "chassis_10k.jsonl"
        chassis_path = Path(chassis_path)
        if not chassis_path.exists():
            raise FileNotFoundError(f"Layer-0 chassis not found: {chassis_path}")
        chassis_rows = load_chassis(chassis_path)
        chassis_map = {r["char"]: r for r in chassis_rows}
        if progress:
            print(f"[Stage 3] chassis={len(chassis_rows)} chars, loading Stage 2 rows...", flush=True)

        eligible_pred = (
            "s2.status='ok' AND s0.provenance_class IN ('authentic','copy_A')"
            if include_reference else "s2.status='ok' AND s0.production_eligible=1"
        )

        native_mode = bool(lake_used and lake_used.get("reader") == "duckdb_parquet_native")
        if lake_path is not None:
            weights = _build_input_weights_lake(lake_path, include_reference=include_reference, include_low_geometry=include_low_geometry)
            typed_morph = native_mode and _lh.table_exists_native(lake_path, "corpus_morphology_metrics")
            rows_iter = _iter_stage3_rows_lake(
                lake_path, include_reference=include_reference, typed_morphology=typed_morph,
                include_low_geometry=include_low_geometry,
            )
            unlabeled_skipped = _count_unlabeled_skipped_lake(lake_path, include_reference=include_reference)
            low_geom_skipped = 0 if include_low_geometry else _count_low_geometry_skipped_lake(lake_path, include_reference=include_reference)
        else:
            weights = _build_input_weights(conn, include_reference=include_reference, include_low_geometry=include_low_geometry)
            rows_list = _select_stage3_rows(conn, include_reference=include_reference, include_low_geometry=include_low_geometry)
            rows_iter = iter(rows_list)
            unlabeled_skipped = int(conn.execute(
                f"""SELECT COUNT(*) FROM corpus_stage2 s2 JOIN corpus_stage0 s0 ON s0.record_id=s2.record_id
                    WHERE {eligible_pred} AND (s2.effective_script IS NULL OR s2.effective_script NOT IN ('kai','running','cursive','clerical','seal'))"""
            ).fetchone()[0] or 0)
            low_geom_skipped = 0 if include_low_geometry else _count_low_geometry_skipped(conn, include_reference=include_reference)
        cat_aggs: dict[str, dict[str, Any]] = {cat: _blank_cat_agg() for cat in CANONICAL_SCRIPT_5}
        master_aggs: dict[tuple[str, str], dict[str, Any]] = {}
        input_counts = {"rows": 0, "by_script": Counter(), "unlabeled_skipped": unlabeled_skipped, "low_geometry_skipped": low_geom_skipped, "low_geometry_gate_enabled": not include_low_geometry, "non_canonical_skipped": 0, "rows_with_morphology": 0, "quality_downweighted_rows": 0}

        def _merge_decoded_row(decoded: tuple[Any, ...]) -> None:
            (
                record_id, cat, src, callig, ch, sc_int,
                mvals, vals, score, comps_row, slots_row, comp_geoms, exemplar_strokes, stroke_atoms_rows,
                quality_weight,
            ) = decoded
            input_counts["by_script"][cat] += 1
            agg = cat_aggs[cat]
            agg["glyph_count"] += 1
            agg["works"].add(src)
            if callig:
                agg["masters"].add(callig)
            qw = float(quality_weight or 1.0)
            w = float(weights.get(src, 1.0)) * qw
            if qw < 0.999:
                input_counts["quality_downweighted_rows"] = int(input_counts.get("quality_downweighted_rows", 0)) + 1
            if mvals:
                input_counts["rows_with_morphology"] += 1
                _update_metrics(agg["morphology"], mvals, w)
            _update_metrics(agg["metrics"], vals, w)

            cg = agg["by_char"].get(ch)
            if cg is None:
                cg = {"n": 0, "works": set(), "masters": Counter(), "metrics": defaultdict(WStat),
                      "morphology": defaultdict(WStat), "best": None}
                agg["by_char"][ch] = cg
            cg["n"] += 1
            cg["works"].add(src)
            if callig:
                cg["masters"][callig] += 1
            _update_metrics(cg["metrics"], vals, w)
            if mvals:
                _update_metrics(cg["morphology"], mvals, w)
            if cg["best"] is None or score > float(cg["best"].get("score", 0.0)):
                cg["best"] = {
                    "record_id": record_id, "source_id": src, "calligrapher": callig or None,
                    "char": ch, "stroke_count": sc_int, "score": score,
                    "exemplar_strokes": exemplar_strokes,
                }
            geom_info = {
                "record_id": str(record_id or ""),
                "calligrapher": callig or None,
                "stroke_count": sc_int,
            }
            _radical_inc(
                agg["radicals"], comps_row, ch, w,
                geometries=comp_geoms, slots=slots_row, score=score, info=geom_info,
            )

            # master asset aggregation
            if callig:
                mkey = (callig, cat)
                mg = master_aggs.get(mkey)
                if mg is None:
                    mg = _blank_master_agg()
                    master_aggs[mkey] = mg
                mg["glyph_count"] += 1
                mg["works"].add(src)
                mg["chars"].add(ch)
                _update_metrics(mg["metrics"], vals, w)
                if mvals:
                    _update_metrics(mg["morphology"], mvals, w)
                _radical_inc(
                    mg["radicals"], comps_row, ch, w,
                    geometries=comp_geoms, slots=slots_row, score=score, info=geom_info,
                )
                _push_exemplar(
                    mg["exemplars"],
                    {
                        "record_id": record_id, "source_id": src, "calligrapher": callig or None,
                        "char": ch, "stroke_count": sc_int, "score": score,
                    },
                    8,
                )
                _mg_atoms = mg["stroke_atoms"]
            else:
                _mg_atoms = None
            _agg_atoms = agg["stroke_atoms"]
            for cls, ang, arc, length, radius, pressure in stroke_atoms_rows:
                _agg_atoms[cls].add(ang, arc, length, radius, pressure, w)
                if _mg_atoms is not None:
                    _mg_atoms[cls].add(ang, arc, length, radius, pressure, w)

        def _canonical_tuple(r: dict[str, Any]) -> tuple[Any, ...] | None:
            input_counts["rows"] += 1
            cat = str(r["effective_script"] or "unknown")
            if cat not in cat_aggs:
                if cat != "unknown":
                    input_counts["non_canonical_skipped"] += 1
                return None
            return (
                r["record_id"],
                cat,
                str(r["source_id"] or ""),
                str(r["calligrapher"] or ""),
                str(r["char"] or ""),
                r["stroke_count"],
                r["structural_json"],
                r["style_json"],
                r["strokes_z"],
                r["morphology_metrics_json"],
            )

        n_workers = max(1, min(8, os.cpu_count() or 1)) if workers is None else max(1, int(workers))
        # Stream the DuckDB cursor directly into bounded windows.  The previous
        # implementation collected all ~357k wide rows (strokes_z blobs + JSON)
        # in a Python list (5.5 GB peak RSS) and then forked workers, which
        # OOM-killed the 8GB host.  Now only one window of decoded rows lives in
        # memory at a time; the DuckDB stream supplies the next one.
        window = 2048
        chunk_size = max(1, min(256, max(1, window // max(1, n_workers))))
        use_pool = n_workers > 1
        pool = None
        if use_pool:
            try:
                import gc
                gc.collect()
                try:
                    import ctypes
                    ctypes.CDLL("libc.so.6").malloc_trim(0)
                except Exception:
                    pass
                pool = ProcessPoolExecutor(
                    max_workers=n_workers,
                    initializer=_stage3_worker_init,
                    initargs=(chassis_map,),
                )
            except Exception:
                pool = None
        decoded_rows = 0
        try:
            buf: list[tuple[Any, ...]] = []
            stream_exhausted = False
            while not stream_exhausted:
                while len(buf) < window:
                    try:
                        r = next(rows_iter)
                    except StopIteration:
                        stream_exhausted = True
                        break
                    rt = _canonical_tuple(r)
                    if rt is not None:
                        buf.append(rt)
                if not buf:
                    break
                done_window = False
                if pool is not None and len(buf) >= 2:
                    sub_chunks = [buf[i:i + chunk_size] for i in range(0, len(buf), chunk_size)]
                    try:
                        for decoded_chunk in pool.map(_stage3_decode_chunk, sub_chunks):
                            for decoded in decoded_chunk:
                                _merge_decoded_row(decoded)
                                decoded_rows += 1
                        done_window = True
                    except Exception as exc:
                        print(f"[Stage 3] worker pool failed ({exc}); falling back to single-threaded decode", file=sys.stderr, flush=True)
                        try:
                            pool.shutdown(wait=False)
                        except Exception:
                            pass
                        pool = None
                    del sub_chunks
                if not done_window:
                    for rt in buf:
                        _merge_decoded_row(_stage3_decode_row_tuple(rt, chassis_map))
                        decoded_rows += 1
                buf = []
                if progress and decoded_rows and decoded_rows % (window * 10) < window:
                    print(f"[Stage 3] decoded {decoded_rows} rows...", flush=True)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

        if progress:
            print(f"[Stage 3] aggregated {input_counts['rows']} eligible rows in {time.time() - t0:.1f}s", flush=True)

        # Consume visually graded partial glyphs as style/brush evidence only.  They
        # never enter topology/morphology/exemplar aggregates above, but their declared
        # usable strokes/details (width, pressure, ink tone, dryness, entry/exit tags,
        # stroke class counts) are aggregated per category and master at reduced weight.
        partial_counts: Counter[str] = Counter()
        partial_consumed = {"glyphs": 0, "usable_strokes": 0, "detail_only_glyphs": 0, "stroke_subset_glyphs": 0}
        partial_error: str | None = None
        try:
            if lake_path is not None:
                _p_iter = _iter_partial_rows_lake(lake_path)
            else:
                _p_iter = _iter_partial_rows_sqlite(conn)
            for pr in _p_iter:
                try:
                    p_cat = str(pr.get("effective_script") or "")
                    if p_cat not in cat_aggs:
                        continue
                    p_style = json.loads(pr.get("style_json") or "{}") if pr.get("style_json") else {}
                    p_strokes = json.loads(zlib.decompress(pr["strokes_z"]).decode("utf-8")) if pr.get("strokes_z") else []
                    p_metrics = json.loads(pr.get("metrics_json") or "{}") if pr.get("metrics_json") else {}
                    p_vsg = p_metrics.get("visual_source_grade") if isinstance(p_metrics, dict) else None
                    if not isinstance(p_vsg, dict):
                        continue
                    p_vsg = dict(p_vsg)
                    p_vsg.setdefault("record_id", pr.get("record_id"))
                    p_vsg.setdefault("char", pr.get("char"))
                    p_vsg.setdefault("script", p_cat)
                    p_callig = str(pr.get("calligrapher") or "").strip()
                    # Reduced weight: page-balanced base weight x 0.35 evidence factor.
                    p_w = float(weights.get(str(pr.get("source_id") or ""), 1.0)) * 0.35
                    p_grade, p_used = _accumulate_partial_evidence(
                        cat_aggs, master_aggs,
                        cat=p_cat, callig=p_callig, src=str(pr.get("source_id") or ""),
                        style=p_style, strokes=p_strokes if isinstance(p_strokes, list) else [],
                        vsg=p_vsg, w=p_w,
                    )
                    partial_counts[p_grade] += 1
                    partial_consumed["glyphs"] += 1
                    partial_consumed["usable_strokes"] += int(p_used)
                    if p_grade == "partial_stroke" and p_used > 0:
                        partial_consumed["stroke_subset_glyphs"] += 1
                    else:
                        partial_consumed["detail_only_glyphs"] += 1
                except Exception:
                    partial_counts["decode_error"] += 1
                    continue
        except Exception as exc:  # noqa: BLE001
            partial_error = f"{type(exc).__name__}: {exc}"[:200]
            if progress:
                print(f"[Stage 3] WARN partial evidence pass failed: {partial_error}", flush=True)
        input_counts["partial_evidence"] = {
            "by_grade": dict(partial_counts),
            **partial_consumed,
            "error": partial_error,
        }
        if progress:
            print(
                f"[Stage 3] partial evidence consumed: {partial_consumed} by_grade={dict(partial_counts)}",
                flush=True,
            )

        # Resolve export locations: default to gitignored layer1/layer2 dirs next to the DB.
        if export_dir is None:
            export_root = db_path.parent
            export_l1 = export_root / "layer1_categories" / "corpus_stage3"
            export_l2 = export_root / "layer2_masters" / "corpus_stage3"
        else:
            export_root = Path(export_dir)
            export_l1 = export_root / "layer1_categories"
            export_l2 = export_root / "layer2_masters"
        export_l1.mkdir(parents=True, exist_ok=True)
        export_l2.mkdir(parents=True, exist_ok=True)

        now = _utc_now()
        native_writers: dict[str, Any] | None = None
        if native_stage:
            assert lake_path is not None
            # Stage 3 rebuilds its banks wholesale: stage into .replace/ parts and
            # atomically swap bases on commit, so a failed run never exposes a
            # half-overwritten skeleton bank.
            native_writers = {
                "corpus_stage3_category_masters": _lh.ParquetStageWriter(
                    lake_path, db_path, "corpus_stage3_category_masters", _CAT_MASTER_COLS, mode="replace",
                ),
                "corpus_stage3": _lh.ParquetStageWriter(
                    lake_path, db_path, "corpus_stage3", _STAGE3_COLS, mode="replace",
                ),
                "corpus_stage3_master_assets": _lh.ParquetStageWriter(
                    lake_path, db_path, "corpus_stage3_master_assets", _MASTER_ASSET_COLS, mode="replace",
                ),
            }
        else:
            # Keep delete + rebuild in a single SQLite transaction so a failure
            # mid-rebuild never leaves the three Stage 3 tables truncated.
            conn.execute("DELETE FROM corpus_stage3")
            conn.execute("DELETE FROM corpus_stage3_category_masters")
            conn.execute("DELETE FROM corpus_stage3_master_assets")

        def _write_stage_rows(table: str, cols: list[str], rows: list[dict[str, Any]], conflict: tuple[str, ...]) -> None:
            if native_writers is not None:
                native_writers[table].append(rows)
            else:
                _upsert_rows(conn, table, cols, rows, conflict)

        cat_master_rows: list[dict[str, Any]] = []
        cat_payloads: dict[str, dict[str, Any]] = {}
        cat_priors: dict[str, dict[str, float]] = {}
        cat_confs: dict[str, float] = {}
        cat_atom_priors: dict[str, dict[str, Any]] = {}
        cat_morph_priors: dict[str, dict[str, dict[str, float]]] = {}
        cat_macro: dict[str, dict[str, Any]] = {}
        for cat in CANONICAL_SCRIPT_5:
            agg = cat_aggs[cat]
            row, payload, atoms, prior, conf = _build_category_master(cat, agg, now)
            cat_master_rows.append(row)
            cat_payloads[cat] = payload
            cat_priors[cat] = prior
            cat_confs[cat] = conf
            cat_atom_priors[cat] = atoms
            cat_macro[cat] = payload["macro_metrics"]
            cat_morph_priors[cat] = {
                k: {"mean": float(v["mean"]), "var": float(v["var"])}
                for k, v in (payload.get("morphology_macro") or {}).items()
                if v.get("availability")
            }
        _write_stage_rows("corpus_stage3_category_masters", _CAT_MASTER_COLS, cat_master_rows, ("script_category",))

        # Build the 5 x 10,200 full-charset statistical banks.
        bank_summary: dict[str, Any] = {}
        total_bank_rows = 0
        total_by_source = Counter()
        for cat in CANONICAL_SCRIPT_5:
            cat_dir = export_l1 / cat
            cat_dir.mkdir(parents=True, exist_ok=True)
            _write_json(cat_dir / "master_skeleton.json", cat_payloads[cat], pretty=True)
            bank_file = cat_dir / "full_charset.jsonl"
            prior = cat_priors[cat]
            conf = cat_confs[cat]
            rule = SCRIPT_STROKE_RULES[cat]
            char_groups = cat_aggs[cat]["by_char"]
            unseen_template = _build_unseen_template(
                cat, prior, conf, rule, cat_morph_priors.get(cat), now
            )
            bank_rows: list[dict[str, Any]] = []
            counts = Counter()
            conf_sum = 0.0
            gb_hits = 0
            with bank_file.open("w", encoding="utf-8") as fh:
                for chassis in chassis_rows:
                    ch = chassis["char"]
                    if chassis["in_gb2312"]:
                        gb_hits += 1
                    group = char_groups.get(ch)
                    if group is not None and int(group["n"]) > 0:
                        rec = _observed_char_record(
                            cat, chassis, group, prior, conf, rule, now,
                            morph_prior=cat_morph_priors.get(cat),
                        )
                    else:
                        rec = _unseen_char_record(
                            cat, chassis, prior, conf, rule, now,
                            morph_prior=cat_morph_priors.get(cat),
                            template=unseen_template,
                        )
                    is_unseen = rec["source"] == "chassis_prior"
                    prop_json = unseen_template["_prop_json"] if is_unseen else _json_compact(rec["proportion_stats"])
                    stroke_json = unseen_template["_stroke_json"] if is_unseen else _json_compact(rec["stroke_stats"])
                    if is_unseen:
                        cj = chassis.get("_components_json")
                        if cj is None:
                            cj = _json_compact(rec["components"])
                            chassis["_components_json"] = cj
                        slots_j = chassis.get("_unseen_component_slots_json")
                        if slots_j is None:
                            slots_j = _json_compact(rec["component_slots"])
                            chassis["_unseen_component_slots_json"] = slots_j
                        order_j = chassis.get("_stroke_order_priors_json")
                        if order_j is None:
                            order_j = _json_compact(rec["stroke_order_priors"])
                            chassis["_stroke_order_priors_json"] = order_j
                        sc_json = unseen_template["_sc_json_by_count"][int(chassis["stroke_count"])]
                        top_json = "[]"
                        rec_json = (
                            f'{{"schema_version":{_json_compact(unseen_template["schema_version"])},'
                            f'"char":{_json_compact(ch)},'
                            f'"script_category":{_json_compact(cat)},'
                            f'"in_gb2312":{"true" if chassis["in_gb2312"] else "false"},'
                            f'"ids":{_json_compact(rec["ids"])},'
                            f'"ids_operator":{_json_compact(rec["ids_operator"])},'
                            f'"components":{cj},'
                            f'"component_slots":{slots_j},'
                            f'"stroke_count_prior":{sc_json},'
                            f'"stroke_order_priors":{order_j},'
                            f'{unseen_template["_const_tail_json"]}}}'
                        )
                    else:
                        rec_json = _json_compact(rec)
                        cj = _json_compact(rec["components"])
                        slots_j = _json_compact(rec["component_slots"])
                        order_j = _json_compact(rec["stroke_order_priors"])
                        sc_json = _json_compact(rec["stroke_count_prior"])
                        top_json = _json_compact(rec["top_masters"])
                    counts[rec["source"]] += 1
                    total_by_source[rec["source"]] += 1
                    conf_sum += float(rec["confidence"])
                    fh.write(rec_json + "\n")
                    bank_rows.append(
                        {
                            "script_category": cat,
                            "char": ch,
                            "in_gb2312": 1 if chassis["in_gb2312"] else 0,
                            "ids": rec["ids"],
                            "ids_operator": rec["ids_operator"],
                            "components_json": cj,
                            "source": rec["source"],
                            "support_count": int(rec["exemplar_support_count"]),
                            "work_count": int(rec["work_count"]),
                            "master_count": int(rec["master_count"]),
                            "confidence": float(rec["confidence"]),
                            "stroke_count_prior_json": sc_json,
                            "proportion_stats_json": prop_json,
                            "component_slots_json": slots_j,
                            "stroke_order_priors_json": order_j,
                            "stroke_stats_json": stroke_json,
                            "top_masters_json": top_json,
                            "record_json": rec_json,
                            "updated_at": now,
                        }
                    )
                    if len(bank_rows) >= 5000:
                        _write_stage_rows("corpus_stage3", _STAGE3_COLS, bank_rows, ("script_category", "char"))
                        bank_rows.clear()
            if bank_rows:
                _write_stage_rows("corpus_stage3", _STAGE3_COLS, bank_rows, ("script_category", "char"))
            if native_writers is not None:
                conn.commit()
            total_bank_rows += len(chassis_rows)
            bank_summary[cat] = {
                "total_chars": len(chassis_rows),
                "gb2312_chars": gb_hits,
                "observed": counts.get("observed", 0),
                "mixed": counts.get("mixed", 0),
                "chassis_prior": counts.get("chassis_prior", 0),
                "direct_observed_hits": counts.get("observed", 0) + counts.get("mixed", 0),
                "mean_confidence": round(conf_sum / max(1, len(chassis_rows)), 4),
                "file": str(bank_file),
                "category_confidence": conf,
                "morphology_metrics_available": int(cat_payloads[cat].get("morphology_dimensions", 0)),
            }
            if progress:
                print(
                    f"[Stage 3] {cat}: bank={len(chassis_rows)} observed={counts.get('observed',0)} "
                    f"mixed={counts.get('mixed',0)} prior={counts.get('chassis_prior',0)} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        # Build calligrapher master assets (empirical-Bayes shrunk toward category prior).
        master_rows: list[dict[str, Any]] = []
        master_summaries: list[dict[str, Any]] = []
        master_dir = export_l2
        master_dir.mkdir(parents=True, exist_ok=True)
        for (callig, cat), mg in sorted(master_aggs.items(), key=lambda kv: (-kv[1]["glyph_count"], kv[0])):
            n = int(mg["glyph_count"])
            alpha = min(0.95, n / (n + PRIOR_STRENGTH))
            raw_stats = _metric_stats(mg["metrics"])
            raw_macro = _macro_from_stats(raw_stats)
            prior = cat_priors[cat]
            shrunk: dict[str, Any] = {}
            for k in _METRIC_KEYS:
                om = float(raw_stats[k].get("mean", 0.0) or 0.0)
                ov = float(raw_stats[k].get("var", 0.0) or 0.0)
                pm = float(prior.get(f"{k}_mean", DEFAULT_CAT_PRIOR.get(f"{k}_mean", 0.0)) or 0.0)
                pv = float(prior.get(f"{k}_var", DEFAULT_CAT_PRIOR.get(f"{k}_var", 0.0)) or 0.0)
                m, v = _shrink_mean_var(om, ov, pm, pv, alpha)
                shrunk[f"{k}_mean"] = m
                shrunk[f"{k}_var"] = v
            cat_conf = cat_confs[cat]
            mconf = round(min(0.98, alpha * cat_conf), 3)
            raw_atoms: dict[str, Any] = {}
            atoms: dict[str, Any] = {}
            for cls in STROKE_CLASSES:
                acc = mg["stroke_atoms"].get(cls)
                d = acc.to_dict() if acc is not None else StrokeAtomAcc().to_dict()
                raw_atoms[cls] = d
                atoms[cls] = _shrink_atom(d, cat_atom_priors[cat].get(cls), alpha)
            raw_morph_stats = _all_metric_stats(mg.get("morphology", {}))
            morph_prior = cat_morph_priors.get(cat) or {}
            morph_macro: dict[str, Any] = {}
            for k in MORPHOLOGY_KEYS:
                st = raw_morph_stats.get(k) or {}
                if not st.get("n"):
                    continue
                om = float(st.get("mean", 0.0) or 0.0)
                ov = float(st.get("var", 0.0) or 0.0)
                pr = morph_prior.get(k) or {}
                if "mean" in pr and "var" in pr:
                    m, v = _shrink_mean_var(om, ov, float(pr["mean"]), float(pr["var"]), alpha)
                else:
                    m, v = om, ov
                morph_macro[k] = {
                    "raw_mean": round(om, 4), "raw_var": round(ov, 4),
                    "mean": round(m, 4), "var": round(v, 4),
                    "n": int(st.get("n", 0) or 0),
                }
            asset = {
                "schema_version": SCHEMA_VERSION,
                "calligrapher": callig,
                "script_category": cat,
                "glyph_count": n,
                "work_count": len(mg["works"]),
                "support_chars": len(mg["chars"]),
                "confidence": mconf,
                "shrink_weight": round(alpha, 4),
                "prior_strength": PRIOR_STRENGTH,
                "weighting_mode": "page_balanced_mean_var",
                "generated_utc": now,
                "macro_metrics": shrunk,
                "raw_macro_metrics": raw_macro,
                "morphology_macro": morph_macro,
                "stroke_atoms": atoms,
                "raw_stroke_atoms": raw_atoms,
                "radical_bank": _radical_list(mg["radicals"], 30, confidence=mconf),
                "exemplars": mg["exemplars"][:8],
            }
            _mpe = _partial_evidence_to_dict(mg.get("partial_evidence"))
            if _mpe:
                asset["partial_evidence"] = _mpe
            master_key = "m_" + hashlib.sha1(f"{callig}|{cat}".encode("utf-8")).hexdigest()[:12] + "_" + cat
            asset["master_key"] = master_key
            row = {
                "master_key": master_key,
                "calligrapher": callig,
                "script_category": cat,
                "glyph_count": n,
                "work_count": len(mg["works"]),
                "support_chars": len(mg["chars"]),
                "confidence": mconf,
                "asset_json": _json_compact(asset),
                "updated_at": now,
            }
            master_rows.append(row)
            master_summaries.append(
                {
                    "master_key": master_key,
                    "calligrapher": callig,
                    "script_category": cat,
                    "glyph_count": n,
                    "work_count": len(mg["works"]),
                    "support_chars": len(mg["chars"]),
                    "confidence": mconf,
                }
            )
            if len(master_rows) >= 500:
                _write_stage_rows("corpus_stage3_master_assets", _MASTER_ASSET_COLS, master_rows, ("master_key",))
                master_rows.clear()
            _write_json(master_dir / cat / f"{master_key}.json", asset)
        if master_rows:
            _write_stage_rows("corpus_stage3_master_assets", _MASTER_ASSET_COLS, master_rows, ("master_key",))
        conn.commit()

        if native_writers is not None:
            assert lake_path is not None
            for table_name in ("corpus_stage3_category_masters", "corpus_stage3", "corpus_stage3_master_assets"):
                native_writers[table_name].commit_replace()
            _lh.refresh_lake_duckdb(lake_path, db_path=None)
            tables = sorted(
                set(_lh.read_lake_manifest(lake_path).get("native_stage_tables") or [])
                | set(_lh.native_table_names(lake_path))
            )
            _lh.update_lake_manifest(lake_path, db_path=db_path, native_tables=tables)
            if progress:
                print("[Stage 3] committed native Parquet banks: corpus_stage3, "
                      "corpus_stage3_category_masters, corpus_stage3_master_assets", flush=True)

        # Export indexes.
        index_summary = {
            "schema_version": SCHEMA_VERSION,
            "generated_utc": now,
            "canonical_5_categories": list(CANONICAL_SCRIPT_5),
            "weighting_mode": "page_balanced_mean_var",
            "eligibility": "stage2_ok AND stage0_production_eligible" if not include_reference else "stage2_ok AND provenance authentic/copy_A",
            "full_charset_banks": bank_summary,
        }
        _write_json(export_l1 / "index_summary.json", index_summary, pretty=True)
        master_index = {
            "schema_version": SCHEMA_VERSION,
            "generated_utc": now,
            "total_master_assets": len(master_summaries),
            "distinct_calligraphers": len({m["calligrapher"] for m in master_summaries}),
            "top_masters": master_summaries[:100],
        }
        _write_json(export_l2 / "index.json", master_index, pretty=True)

        elapsed = round(time.time() - t0, 2)
        summary = _build_stage3_summary(
            conn, db_path=db_path, chassis_path=chassis_path, export_l1=export_l1, export_l2=export_l2,
            input_counts=input_counts, bank_summary=bank_summary, total_bank_rows=total_bank_rows,
            total_by_source=total_by_source, master_summaries=master_summaries, cat_macro=cat_macro,
            elapsed_sec=elapsed, include_reference=include_reference, lake_used=lake_used,
            native_lake=lake_path if native_stage else None,
        )
        return summary
    finally:
        conn.close()


def _build_stage3_summary(
    conn: sqlite3.Connection,
    *,
    db_path: Path,
    chassis_path: Path,
    export_l1: Path,
    export_l2: Path,
    input_counts: dict[str, Any],
    bank_summary: dict[str, Any],
    total_bank_rows: int,
    total_by_source: Counter,
    master_summaries: list[dict[str, Any]],
    cat_macro: dict[str, Any],
    elapsed_sec: float,
    include_reference: bool,
    lake_used: dict[str, Any] | None = None,
    native_lake: Path | None = None,
) -> dict[str, Any]:
    from mogu.store import lakehouse as _lh

    if native_lake is not None:
        def scalar(sql: str) -> int:
            row = _lh.query_lake_one(db_path, native_lake, sql)
            return int(row[0]) if row is not None and row[0] is not None else 0

        _cols, by_cat_rows = _lh.query_lake_tuples(
            db_path, native_lake,
            """SELECT script_category, COUNT(*), SUM(CASE WHEN source!='chassis_prior' THEN 1 ELSE 0 END),
                      SUM(CASE WHEN source='chassis_prior' THEN 1 ELSE 0 END), AVG(confidence)
               FROM corpus_stage3 GROUP BY script_category ORDER BY script_category""",
        )
    else:
        def scalar(sql: str) -> int:
            row = conn.execute(sql).fetchone()
            return int(row[0]) if row and row[0] is not None else 0

        by_cat_rows = conn.execute(
            """SELECT script_category, COUNT(*), SUM(source!='chassis_prior'), SUM(source='chassis_prior'), AVG(confidence)
               FROM corpus_stage3 GROUP BY script_category ORDER BY script_category"""
        ).fetchall()

    stage3_rows = scalar("SELECT COUNT(*) FROM corpus_stage3")
    cat_rows = scalar("SELECT COUNT(*) FROM corpus_stage3_category_masters")
    master_rows = scalar("SELECT COUNT(*) FROM corpus_stage3_master_assets")
    stage2_rows = scalar("SELECT COUNT(*) FROM corpus_stage2")
    stage2_ok = scalar("SELECT COUNT(*) FROM corpus_stage2 WHERE status='ok'")
    by_cat_bank = {
        str(r[0]): {
            "total": int(r[1]), "observed_or_mixed": int(r[2] or 0),
            "chassis_prior": int(r[3] or 0), "mean_confidence": round(float(r[4] or 0.0), 4),
        }
        for r in by_cat_rows
    }
    masters_by_cat = Counter(m["script_category"] for m in master_summaries)
    cats = {}
    for cat in CANONICAL_SCRIPT_5:
        macro = cat_macro.get(cat, {})
        cats[cat] = {
            "macro_metrics": macro,
            "bank": bank_summary.get(cat, {}),
            "bank_db": by_cat_bank.get(cat, {}),
            "master_assets": int(masters_by_cat.get(cat, 0)),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _utc_now(),
        "db_path": str(db_path),
        "chassis_path": str(chassis_path),
        "export_dirs": {"layer1_categories": str(export_l1), "layer2_masters": str(export_l2)},
        "eligibility": "stage2_ok AND stage0_production_eligible" if not include_reference else "stage2_ok AND provenance authentic/copy_A",
        "weighting_mode": "page_balanced_mean_var",
        "elapsed_sec": elapsed_sec,
        "reader": (lake_used or {}).get("reader", "sqlite"),
        "storage": "parquet-native" if native_lake is not None else "sqlite",
        "lake": lake_used,
        "input": {
            "stage2_rows": stage2_rows,
            "stage2_ok_rows": stage2_ok,
            "eligible_rows_considered": input_counts["rows"],
            "eligible_by_script": dict(input_counts["by_script"]),
            "rows_with_morphology": int(input_counts.get("rows_with_morphology", 0)),
            "unlabeled_skipped": int(input_counts["unlabeled_skipped"]),
            "non_canonical_skipped": int(input_counts["non_canonical_skipped"]),
            "partial_evidence": input_counts.get("partial_evidence"),
        },
        "coverage": {
            "stage3_bank_rows": stage3_rows,
            "expected_bank_rows": total_bank_rows,
            "category_masters": cat_rows,
            "master_assets": master_rows,
            "bank_by_source": dict(total_by_source),
        },
        "categories": cats,
        "master_assets": {
            "total": master_rows,
            "distinct_calligraphers": len({m["calligrapher"] for m in master_summaries}),
            "top_10": master_summaries[:10],
        },
    }


def summarize_stage3(
    db_path: str | Path,
    *,
    lake_dir: str | Path | None = None,
    stage_store: str = "auto",
) -> dict[str, Any]:
    db = Path(db_path)
    from mogu.store import lakehouse as _lh
    lake = _lh.resolve_stage_lake_dir(db, lake_dir, stage_store=stage_store)
    if lake is not None:
        def scalar(sql: str) -> int:
            row = _lh.query_lake_one(db, lake, sql)
            return int(row[0]) if row is not None and row[0] is not None else 0

        def rows(sql: str) -> list[tuple[Any, ...]]:
            _cols, vals = _lh.query_lake_tuples(db, lake, sql)
            return vals

        cats = {}
        for r in rows(
            """SELECT script_category, glyph_count, work_count, master_count, observed_chars,
                      confidence, macro_metrics_json
               FROM corpus_stage3_category_masters ORDER BY script_category"""
        ):
            cats[str(r[0])] = {
                "glyph_count": int(r[1] or 0),
                "work_count": int(r[2] or 0),
                "master_count": int(r[3] or 0),
                "observed_chars": int(r[4] or 0),
                "confidence": round(float(r[5] or 0.0), 4),
                "macro_metrics": json.loads(r[6]) if r[6] else {},
            }
        b: dict[str, Counter] = defaultdict(Counter)
        for r in rows("SELECT script_category, source, COUNT(*) AS n FROM corpus_stage3 GROUP BY 1,2"):
            b[str(r[0])][str(r[1])] = int(r[2])
        bank = {cat: {"total": sum(c.values()), "by_source": dict(c)} for cat, c in b.items()}
        masters = {
            str(r[0]): int(r[1])
            for r in rows("SELECT script_category, COUNT(*) AS n FROM corpus_stage3_master_assets GROUP BY 1")
        }
        return {
            "schema_version": SCHEMA_VERSION,
            "db_path": str(db_path),
            "storage": "parquet-native",
            "coverage": {
                "stage2_rows": scalar("SELECT COUNT(*) FROM corpus_stage2"),
                "stage3_bank_rows": scalar("SELECT COUNT(*) FROM corpus_stage3"),
                "category_masters": scalar("SELECT COUNT(*) FROM corpus_stage3_category_masters"),
                "master_assets": scalar("SELECT COUNT(*) FROM corpus_stage3_master_assets"),
            },
            "categories": cats,
            "bank": bank,
            "master_assets_by_category": masters,
        }
    conn = connect(Path(db_path))
    try:
        def scalar(sql: str) -> int:
            row = conn.execute(sql).fetchone()
            return int(row[0]) if row and row[0] is not None else 0

        cats = {}
        for r in conn.execute(
            """SELECT script_category, glyph_count, work_count, master_count, observed_chars,
                      confidence, macro_metrics_json
               FROM corpus_stage3_category_masters ORDER BY script_category"""
        ):
            cats[str(r[0])] = {
                "glyph_count": int(r[1] or 0),
                "work_count": int(r[2] or 0),
                "master_count": int(r[3] or 0),
                "observed_chars": int(r[4] or 0),
                "confidence": round(float(r[5] or 0.0), 4),
                "macro_metrics": json.loads(r[6]) if r[6] else {},
            }
        # Group source counts per category.
        b: dict[str, Counter] = defaultdict(Counter)
        for r in conn.execute("SELECT script_category, source, COUNT(*) FROM corpus_stage3 GROUP BY 1,2"):
            b[str(r[0])][str(r[1])] = int(r[2])
        bank = {cat: {"total": sum(c.values()), "by_source": dict(c)} for cat, c in b.items()}
        masters = {
            str(r[0]): int(r[1])
            for r in conn.execute("SELECT script_category, COUNT(*) FROM corpus_stage3_master_assets GROUP BY 1")
        }
        return {
            "schema_version": SCHEMA_VERSION,
            "db_path": str(db_path),
            "coverage": {
                "stage2_rows": scalar("SELECT COUNT(*) FROM corpus_stage2"),
                "stage3_bank_rows": scalar("SELECT COUNT(*) FROM corpus_stage3"),
                "category_masters": scalar("SELECT COUNT(*) FROM corpus_stage3_category_masters"),
                "master_assets": scalar("SELECT COUNT(*) FROM corpus_stage3_master_assets"),
            },
            "categories": cats,
            "bank": bank,
            "master_assets_by_category": masters,
        }
    finally:
        conn.close()
