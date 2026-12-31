"""Corpus morphology — expert calligraphy dimensions between Stage 2 and Stage 3.

The legacy Stage 1/2 pipeline captured geometric structure, stroke keypoints and a
small set of style scalars.  This module adds the higher-level dimensions from the
expert review that can be measured deterministically from those stroke keypoints,
page-level bbox metadata, and the cached grayscale crop:

* stroke action: entry/exit angle & taper, pressure peak rhythm, turn shape
  (square vs round), normalized length ratios and main-stroke rank;
* stroke topology: stroke-class distribution/transitions, endpoint proximity graph,
  ligature length/turn angle, broken/isolated stroke ratio;
* structural balance: component area entropy / imbalance / centroid offset;
* page layout: glyph size relative to page, intra-line gap, line pitch, line-axis
  slope and sway (vertical writing columns assumed; bbox from ``corpus_characters``);
* ink tone: grayscale ink darkness distribution, contrast, small-gap flying white
  and dry-brush patch ratio (needs the external original-image cache).

All values are derived features; no image bytes are stored in SQLite or git.
"""

from __future__ import annotations

from mogu.parallel import resolve_workers
import json
import math
import numpy as np
import os
import shutil
import sqlite3
from mogu.store.db import connect as _db_connect
import tempfile
import time
import zlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from mogu.store.db import connect, init_db

SCHEMA_VERSION = "mogu-corpus-morphology/1.0"

MORPHOLOGY_KEYS: tuple[str, ...] = (
    # stroke action / topology
    "stroke_class_entropy",
    "class_heng_ratio", "class_shu_ratio", "class_pie_ratio",
    "class_na_ratio", "class_dian_ratio", "class_ti_ratio",
    "transition_pair_count",
    "length_ratio_cv", "max_stroke_ratio", "main_stroke_position", "main_stroke_y_norm",
    "entry_angle_abs_mean_deg", "exit_angle_abs_mean_deg",
    "entry_tip_ratio_mean", "exit_tip_ratio_mean", "pointed_tip_ratio",
    "pressure_peak_index_mean", "pressure_peak_count_mean",
    "pressure_rise_ratio_mean", "pressure_asymmetry_mean",
    "turn_max_angle_mean_deg", "turn_mean_angle_deg",
    "square_turn_ratio", "round_turn_ratio", "curvature_deg_per_1000",
    "connected_pair_count", "mean_degree", "isolated_stroke_ratio",
    "ligature_length_mean", "ligature_turn_angle_mean_deg",
    "component_count", "component_area_entropy", "max_component_area_ratio",
    "centroid_offset_x", "centroid_offset_y",
    # page layout
    "glyph_area_norm", "glyph_height_norm", "glyph_width_norm",
    "char_gap_ratio", "line_pitch_ratio", "line_axis_slope_abs_deg",
    "line_axis_sway_norm", "page_glyph_size_cv",
    # grayscale ink tone
    "ink_tone_mean", "ink_tone_std", "ink_tone_p10", "ink_tone_p90",
    "ink_tone_contrast", "flying_white_ratio", "dry_brush_ratio",
)

MORPHOLOGY_KEY_DESCRIPTIONS: dict[str, str] = {
    "stroke_class_entropy": "Entropy of the six stroke-class proportions (0 = one class only)",
    "class_*_ratio": "Share of heng/shu/pie/na/dian/ti strokes",
    "transition_pair_count": "Number of adjacent stroke-class transitions in heuristic order",
    "length_ratio_cv": "Coefficient of variation of per-stroke chord lengths",
    "max_stroke_ratio": "Longest stroke chord / sum of stroke chords",
    "main_stroke_position": "Normalized stroke index of the main (longest) stroke",
    "main_stroke_y_norm": "Main-stroke midpoint y in normalized 0..1 glyph coordinates",
    "entry_angle_abs_mean_deg": "Mean |entry direction - chord direction| in degrees",
    "exit_angle_abs_mean_deg": "Mean |exit direction - chord direction| in degrees",
    "entry_tip_ratio_mean": "Mean entry pressure / stroke median pressure",
    "exit_tip_ratio_mean": "Mean exit pressure / stroke median pressure",
    "pointed_tip_ratio": "Share of entry+exit tips with pressure ratio <= 0.70 (sharp/露锋)",
    "pressure_peak_index_mean": "Mean normalized argmax position of the 12-point pressure envelope",
    "pressure_peak_count_mean": "Mean number of pressure local maxima above mean*1.05",
    "pressure_rise_ratio_mean": "Mean (second-half pressure mean / first-half mean)",
    "pressure_asymmetry_mean": "Mean (last-4 minus first-4 pressure) / stroke mean pressure",
    "turn_max_angle_mean_deg": "Maximum turning angle between connected stroke pairs (deg), junction-based 方折/圆转 proxy",
    "turn_mean_angle_deg": "Mean turning angle over connected stroke pairs with turn >= 20 deg",
    "square_turn_ratio": "Share of connected-pair turns >= 20 deg that are sharp (>= 45 deg) — 方折代理",
    "round_turn_ratio": "Share of connected-pair turns >= 20 deg that are smooth (20..45 deg) — 圆转代理",
    "curvature_deg_per_1000": "Total absolute turning angle per 1000 normalized length",
    "connected_pair_count": "Stroke pairs whose nearest entry/mid/exit points are within 40 units",
    "mean_degree": "Mean degree of the endpoint-proximity stroke graph",
    "isolated_stroke_ratio": "Share of strokes with no neighbour within 40 units",
    "ligature_length_mean": "Mean nearest-point distance over connected stroke pairs",
    "ligature_turn_angle_mean_deg": "Mean acute angle between connected stroke chord directions",
    "component_count": "Number of IDS component slots available from Stage 1 structural data",
    "component_area_entropy": "Normalized entropy of component slot areas",
    "max_component_area_ratio": "Largest component slot area / total slot area",
    "centroid_offset_x": "Optical centroid x - 0.5 (bbox coordinates, + = right)",
    "centroid_offset_y": "Optical centroid y - 0.5 (bbox coordinates, + = down)",
    "glyph_area_norm": "Character bbox area / page area (bbox_norm)",
    "glyph_height_norm": "Character bbox height / page height",
    "glyph_width_norm": "Character bbox width / page width",
    "char_gap_ratio": "Gap to next/previous character in the same column / median glyph height",
    "line_pitch_ratio": "Median distance between adjacent column centers / median glyph width",
    "line_axis_slope_abs_deg": "Median |column x-vs-y slope angle| in degrees",
    "line_axis_sway_norm": "Mean residual std of column centers / median glyph width",
    "page_glyph_size_cv": "Coefficient of variation of glyph heights on the page",
    "ink_tone_mean": "Mean normalized ink darkness inside the cleaned ink mask (0..1)",
    "ink_tone_std": "Std of normalized ink darkness",
    "ink_tone_p10": "10th percentile of normalized ink darkness",
    "ink_tone_p90": "90th percentile of normalized ink darkness",
    "ink_tone_contrast": "Mean ink darkness minus mean background darkness",
    "flying_white_ratio": "Small internal gaps (3x3 closing holes) / ink mask area — 飞白代理",
    "dry_brush_ratio": "Share of filled ink-silhouette pixels lighter than 0.60 * p90 darkness — 枯笔/淡墨代理",
}

AXIS_PRIOR_NOTE = (
    "stroke order is heuristic Hough spine order from Stage 1, not recovered calligraphic "
    "stroke order; page layout assumes vertical writing columns and uses corpus_characters "
    "bbox_norm (HCSU isolated glyphs have no page bbox)"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _f(v: Any) -> float | None:
    tv = type(v)
    if tv is float:
        return v if math.isfinite(v) else None
    if tv is int:
        return float(v)
    if v is None:
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def _round(v: float | None, nd: int = 4) -> float | None:
    if v is None:
        return None
    if type(v) is float:
        return round(v, nd) if math.isfinite(v) else None
    if not math.isfinite(v):
        return None
    return round(float(v), nd)


def _mean(vals: list[float]) -> float | None:
    return sum(vals) / len(vals) if vals else None


def _std(vals: list[float]) -> float | None:
    if len(vals) < 2:
        return 0.0 if vals else None
    m = sum(vals) / len(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))


def _entropy(counts: Iterable[float]) -> float | None:
    xs = [float(x) for x in counts if x > 0]
    total = sum(xs)
    if total <= 0:
        return None
    e = -sum((x / total) * math.log(x / total) for x in xs)
    return e if math.isfinite(e) else None


def _norm_entropy(counts: Iterable[float], k: int) -> float | None:
    e = _entropy(counts)
    if e is None or k <= 1:
        return 0.0 if e is not None else None
    return e / math.log(k)


def _ang(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(dy, dx))


def _signed_ang_diff(a: float, b: float) -> float:
    d = (a - b + 180.0) % 360.0 - 180.0
    return d


def _abs_ang_diff_180(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _dist(a: list[float] | tuple[float, float], b: list[float] | tuple[float, float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _pt(v: Any) -> list[float] | None:
    if isinstance(v, (list, tuple)) and len(v) >= 2:
        x, y = _f(v[0]), _f(v[1])
        if x is not None and y is not None:
            return [x, y]
    return None


def _stroke_points_compact(st: dict[str, Any]) -> tuple[list[list[float]], list[float]]:
    """Return the best available ordered centreline for morphology metrics.

    Stage 1 emits both a 2-4 point RDP ``centerline_simplified`` (exposed as
    entry/body/exit) and a dense 32-point ``centerline_fine``.  Reading only
    entry+body_samples+exit collapsed curvature/turn angles to 2-3 segments and
    massively distorted curvature, turn counts and entry/exit angles.  Prefer the
    dense fine centreline whenever present; fall back to simplified then legacy
    entry/body/exit.  Returned body is the interior polyline used by angle checks.
    """
    for key in ("centerline_fine", "centerline_simplified"):
        raw = st.get(key)
        if isinstance(raw, list) and len(raw) >= 2:
            pts = [_pt(p) for p in raw]
            pts = [p for p in pts if p is not None]
            if len(pts) >= 2:
                if key == "centerline_fine" and len(pts) >= 8:
                    pts = _smooth_polyline_tri5(pts)
                body = pts[1:-1] if len(pts) >= 3 else []
                return pts, body
    entry = _pt(st.get("entry_pt"))
    exit_ = _pt(st.get("exit_pt"))
    body = [_pt(p) for p in (st.get("body_samples") or [])]
    body = [p for p in body if p is not None]
    pts: list[list[float]] = []
    if entry is not None:
        pts.append(entry)
    pts.extend(body)
    if exit_ is not None:
        pts.append(exit_)
    return pts, body


def _smooth_polyline_tri5(pts: list[list[float]]) -> list[list[float]]:
    """Light triangular [1,2,3,2,1]/9 smoothing for dense skeleton centreline.

    512px Zhang-Suen skeletons carry 1px staircase jitter; differentiating a
    32-point dense trace directly inflated curvature ~6x vs the true stroke arc.
    Endpoints are preserved because entry/exit/tip metrics depend on them.
    """
    n = len(pts)
    if n < 5:
        return pts
    k = (1.0, 2.0, 3.0, 2.0, 1.0)
    denom = 9.0
    # Preserve exact endpoints; smooth only interior samples.
    out = [list(p) for p in pts]
    for i in range(2, n - 2):
        x = 0.0
        y = 0.0
        for j, w in enumerate(k):
            q = pts[i - 2 + j]
            x += w * q[0]
            y += w * q[1]
        out[i] = [x / denom, y / denom]
    return out


def _pressure_env(st: dict[str, Any]) -> list[float]:
    raw = st.get("pressure_envelope") or []
    vals: list[float] = []
    for x in raw[:12]:
        f = _f(x)
        vals.append(f if f is not None else 0.0)
    if not vals:
        return []
    return vals


def _turn_angles(pts: list[list[float]]) -> list[float]:
    out: list[float] = []
    for i in range(1, len(pts) - 1):
        x0, y0 = pts[i - 1]
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        a1 = _ang(x1 - x0, y1 - y0)
        a2 = _ang(x2 - x1, y2 - y1)
        out.append(abs(_signed_ang_diff(a2, a1)))
    return out


def _stroke_tip_type(ratio: float | None) -> str:
    if ratio is None:
        return "unknown"
    if ratio <= 0.70:
        return "pointed"
    if ratio >= 1.30:
        return "swollen"
    return "neutral"


def extract_stroke_morphology(
    strokes: list[dict[str, Any]] | None,
    structural: dict[str, Any] | None = None,
    style: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically derive expert action/topology dimensions from Stage 2 strokes."""
    structural = structural or {}
    style = style or {}
    clean = [s for s in (strokes or []) if isinstance(s, dict)]
    clean.sort(key=lambda s: (int(s.get("stroke_idx") or 0), id(s)))
    if not clean:
        return {
            "available": False,
            "reason": "no_strokes",
            "metrics": {},
            "stroke_details": [],
            "entry_exit": {"available": False},
            "pressure_rhythm": {"available": False},
            "turn_shape": {"available": False},
            "connection_topology": {"available": False},
            "structural_morphology": {"available": False},
            "order_source": "hough_spine_order",
        }

    class_seq: list[str] = []
    class_counts: Counter[str] = Counter()
    transition_pairs: Counter[str] = Counter()
    stroke_details: list[dict[str, Any]] = []
    chords: list[float] = []
    main_idx = 0
    main_len = -1.0
    entry_rel: list[float] = []
    exit_rel: list[float] = []
    entry_ratios: list[float] = []
    exit_ratios: list[float] = []
    pointed = 0
    tip_total = 0
    pressure_peaks: list[float] = []
    pressure_peak_counts: list[float] = []
    pressure_rises: list[float] = []
    pressure_asyms: list[float] = []
    turn_max: list[float] = []
    turn_means: list[float] = []
    square_ratios: list[float] = []
    round_ratios: list[float] = []
    curvatures: list[float] = []
    turn_tot_20 = 0
    turn_tot_45 = 0

    try:
        from mogu._native import stroke_morphology_metrics_native as _nat_morph_metrics
    except Exception:
        _nat_morph_metrics = None

    for i, st in enumerate(clean):
        cls = str(st.get("stroke_class") or "unknown")
        class_seq.append(cls)
        class_counts[cls] += 1
        pts, body = _stroke_points_compact(st)
        entry = _pt(st.get("entry_pt")) or (pts[0] if pts else [0.0, 0.0])
        exit_ = _pt(st.get("exit_pt")) or (pts[-1] if pts else entry)
        chord = _dist(entry, exit_)
        chords.append(chord)
        if chord > main_len:
            main_len = chord
            main_idx = i
        chord_ang = _f(st.get("chord_angle_deg"))
        if chord_ang is None:
            chord_ang = _ang(exit_[0] - entry[0], exit_[1] - entry[1]) if chord > 1e-9 else 0.0

        # Entry / exit action relative to the stroke chord; straight stroke -> ~0 deg.
        if body:
            e_ang = _ang(body[0][0] - entry[0], body[0][1] - entry[1])
            x_ang = _ang(exit_[0] - body[-1][0], exit_[1] - body[-1][1])
            e_rel = _signed_ang_diff(e_ang, chord_ang)
            x_rel = _signed_ang_diff(x_ang, chord_ang)
        else:
            e_rel = x_rel = 0.0
        entry_rel.append(abs(e_rel))
        exit_rel.append(abs(x_rel))

        env = _pressure_env(st)
        nat_m = None
        if _nat_morph_metrics is not None:
            try:
                nat_m = _nat_morph_metrics(pts, env)
            except Exception:
                nat_m = None
        if nat_m is not None:
            (
                poly_len, n20, n45, max_turn, mean_turn, curv,
                e_ratio, x_ratio, peak_pos, peak_count, rise, asym,
            ) = nat_m
            if e_ratio is not None and x_ratio is not None:
                entry_ratios.append(e_ratio)
                exit_ratios.append(x_ratio)
                for r in (e_ratio, x_ratio):
                    tip_total += 1
                    if r <= 0.70:
                        pointed += 1
                pressure_peaks.append(peak_pos)
                pressure_peak_counts.append(float(peak_count))
                pressure_rises.append(rise)
                pressure_asyms.append(asym)
            turn_tot_20 += n20
            turn_tot_45 += n45
        else:
            if env:
                srt = sorted(env)
                med = srt[len(srt) // 2]
                med = med if med > 1e-9 else 1.0
                mean_env = sum(env) / len(env)
                mean_env = mean_env if mean_env > 1e-9 else 1.0
                e_ratio = env[0] / med
                x_ratio = env[-1] / med
                entry_ratios.append(e_ratio)
                exit_ratios.append(x_ratio)
                for r in (e_ratio, x_ratio):
                    tip_total += 1
                    if r <= 0.70:
                        pointed += 1
                peak_pos = max(range(len(env)), key=lambda j: env[j]) / max(1, len(env) - 1)
                peak_count = 0
                for j in range(1, len(env) - 1):
                    if env[j] >= env[j - 1] and env[j] > env[j + 1] and env[j] > mean_env * 1.05:
                        peak_count += 1
                half = max(1, len(env) // 2)
                first = sum(env[:half]) / half
                second = sum(env[half:]) / max(1, len(env) - half)
                rise = second / first if first > 1e-9 else 1.0
                asym = (sum(env[-4:]) / min(4, len(env)) - sum(env[:4]) / min(4, len(env))) / mean_env
                pressure_peaks.append(peak_pos)
                pressure_peak_counts.append(float(peak_count))
                pressure_rises.append(rise)
                pressure_asyms.append(asym)
            else:
                e_ratio = x_ratio = None
                peak_pos = None
                peak_count = 0
                rise = asym = None

            turns = _turn_angles(pts)
            sharp_turns = [t for t in turns if t >= 20.0]
            n20 = len(sharp_turns)
            n45 = sum(1 for t in sharp_turns if t >= 45.0)
            turn_tot_20 += n20
            turn_tot_45 += n45
            max_turn = max(turns) if turns else 0.0
            mean_turn = _mean(sharp_turns) or 0.0
            poly_len = 0.0
            for a, b in zip(pts, pts[1:]):
                poly_len += _dist(a, b)
            curv = (sum(turns) / poly_len * 1000.0) if poly_len > 1e-9 else 0.0
        turn_max.append(max_turn)
        if n20 > 0:
            turn_means.append(mean_turn)
        sq_ratio = (n45 / n20) if n20 > 0 else 0.0
        square_ratios.append(sq_ratio)
        round_ratios.append((1.0 - sq_ratio) if n20 > 0 else 1.0)
        curvatures.append(curv)

        stroke_details.append(
            {
                "stroke_idx": int(st.get("stroke_idx") or i),
                "stroke_class": cls,
                "chord_len": _round(chord, 2),
                "entry_angle_rel_deg": _round(e_rel, 2),
                "exit_angle_rel_deg": _round(x_rel, 2),
                "entry_tip_ratio": _round(e_ratio, 3),
                "exit_tip_ratio": _round(x_ratio, 3),
                "entry_tip_type": _stroke_tip_type(e_ratio),
                "exit_tip_type": _stroke_tip_type(x_ratio),
                "pressure_peak_pos": _round(peak_pos, 3),
                "pressure_peak_count": int(peak_count),
                "pressure_rise_ratio": _round(rise, 3),
                "pressure_asymmetry": _round(asym, 3),
                "turn_count_20": int(n20),
                "turn_count_45": int(n45),
                "max_turn_deg": _round(max_turn, 2),
                "mean_turn_deg": _round(mean_turn, 2) if n20 > 0 else None,
                "curvature_deg_per_1000": _round(curv, 2),
                "arc_chord_ratio": _round(_f(st.get("arc_chord_ratio")), 3),
            }
        )

    for a, b in zip(class_seq, class_seq[1:]):
        transition_pairs[f"{a}>{b}"] += 1

    # Normalized length ratios / main stroke.
    total_len = sum(chords) if chords else 0.0
    ratios = [(c / total_len if total_len > 1e-9 else 0.0) for c in chords]
    len_mean = _mean(ratios) or 0.0
    len_cv = ((_std(ratios) or 0.0) / len_mean) if len_mean > 1e-9 else None
    main_stroke = None
    if 0 <= main_idx < len(clean):
        main_stroke = dict(stroke_details[main_idx])
        main_stroke["length_ratio"] = _round(ratios[main_idx], 4)
        main_stroke["order_position"] = _round(main_idx / max(1, len(clean) - 1), 4)
        entry = _pt(clean[main_idx].get("entry_pt")) or [0.0, 0.0]
        exit_ = _pt(clean[main_idx].get("exit_pt")) or entry
        main_stroke["mid_x_norm"] = _round(((entry[0] + exit_[0]) / 2.0) / 1000.0, 4)
        main_stroke["mid_y_norm"] = _round(((entry[1] + exit_[1]) / 2.0) / 1000.0, 4)

    # Endpoint proximity graph (entry, midpoint, exit per stroke; threshold 4% canvas).
    n_clean = len(clean)
    nodes: list[list[list[float]]] = []
    chord_angs: list[float] = []
    stroke_idxs: list[int] = []
    for i, st in enumerate(clean):
        entry = _pt(st.get("entry_pt")) or [0.0, 0.0]
        exit_ = _pt(st.get("exit_pt")) or entry
        mid = [(entry[0] + exit_[0]) * 0.5, (entry[1] + exit_[1]) * 0.5]
        nodes.append([entry, mid, exit_])
        chord_angs.append(_f(st.get("chord_angle_deg")) or 0.0)
        stroke_idxs.append(int(st.get("stroke_idx") or i))
    THRESH = 40.0
    THRESH_SQ = THRESH * THRESH
    degrees = [0] * n_clean
    edges: list[dict[str, Any]] = []
    best_dists = [float("inf")] * n_clean
    if n_clean > 1:
        node_arr = np.asarray(nodes, dtype=np.float64)
        diff = node_arr[:, None, :, None, :] - node_arr[None, :, None, :, :]
        d2_mat = np.min(diff[..., 0] ** 2 + diff[..., 1] ** 2, axis=(2, 3))
        np.fill_diagonal(d2_mat, np.inf)
        d_mat = np.sqrt(d2_mat)
        best_dists = np.min(d_mat, axis=1).tolist()
        ii, jj = np.where(np.triu(d2_mat <= THRESH_SQ, k=1))
        for i_idx, j_idx in zip(ii.tolist(), jj.tolist()):
            degrees[i_idx] += 1
            degrees[j_idx] += 1
            edges.append(
                {
                    "a": stroke_idxs[i_idx],
                    "b": stroke_idxs[j_idx],
                    "dist": round(float(d_mat[i_idx, j_idx]), 2),
                    "turn_angle_deg": round(_abs_ang_diff_180(chord_angs[i_idx], chord_angs[j_idx]), 2),
                }
            )
    min_dists = [d for d in best_dists if math.isfinite(d)] if n_clean > 1 else []
    isolated = sum(1 for d in degrees if d == 0)
    topology = {
        "available": True,
        "threshold_norm": THRESH,
        "node_count": len(clean),
        "edges": edges,
        "connected_pair_count": len(edges),
        "mean_degree": _round(_mean([float(d) for d in degrees]) or 0.0, 4),
        "isolated_strokes": isolated,
        "isolated_stroke_ratio": _round(isolated / max(1, len(clean)), 4),
        "nearest_distance_mean": _round(_mean(min_dists), 2),
        "ligature_length_mean": _round(_mean([float(e["dist"]) for e in edges]), 2),
        "ligature_turn_angle_mean_deg": _round(_mean([float(e["turn_angle_deg"]) for e in edges]), 2),
        "order_source": "hough_spine_order",
    }

    # Turn shape from connected stroke-pair junctions. Stage 2 strokes are Hough
    # straight segments (turn_pts is empty), so intra-segment polyline turning
    # angles are ~0; the calligraphic 横折 corner lives at the junction between
    # a 横 segment and a 竖 segment. Keep intra-segment curvature separately.
    intra_turn_max_mean = _mean(turn_max)
    intra_turn_count_ge_20 = turn_tot_20
    edge_turns = [float(e["turn_angle_deg"]) for e in edges]
    junction_turns = [t for t in edge_turns if t >= 20.0]
    sharp_junction_turns = [t for t in junction_turns if t >= 45.0]
    turn_tot_20 = len(junction_turns)
    turn_tot_45 = len(sharp_junction_turns)
    square_turn_ratio = (turn_tot_45 / turn_tot_20) if turn_tot_20 else None
    round_turn_ratio = ((turn_tot_20 - turn_tot_45) / turn_tot_20) if turn_tot_20 else None
    junction_turn_max_mean = max(junction_turns) if junction_turns else None
    junction_turn_mean = _mean(junction_turns)
    topology["junction_turn_count_ge_20"] = turn_tot_20
    topology["junction_sharp_count_ge_45"] = turn_tot_45
    topology["junction_square_ratio"] = _round(square_turn_ratio, 4)

    # Structural balance from Stage 1 component slots.
    slots = [s for s in (structural.get("component_slots") or []) if isinstance(s, dict)]
    areas = [_f(s.get("area_ratio")) for s in slots]
    areas = [a for a in areas if a is not None and a > 0]
    comp_count = len(slots) if slots else len(structural.get("components") or [])
    centroid = _pt(structural.get("optical_centroid"))
    c_off_x = (centroid[0] / 1000.0 - 0.5) if centroid else None
    c_off_y = (centroid[1] / 1000.0 - 0.5) if centroid else None
    total_area = sum(areas) if areas else 0.0
    comp_entropy = _norm_entropy(areas, max(1, len(areas))) if areas else None
    max_comp = (max(areas) / total_area) if total_area > 1e-9 else None
    structural_m = {
        "available": bool(slots or centroid),
        "component_count": int(comp_count),
        "component_area_entropy": _round(comp_entropy, 4),
        "max_component_area_ratio": _round(max_comp, 4),
        "slot_centroids": [
            {"slot_id": s.get("slot_id"), "centroid": s.get("centroid"), "area_ratio": s.get("area_ratio")}
            for s in slots[:8]
        ],
        "optical_centroid": centroid,
        "centroid_offset_x": _round(c_off_x, 4),
        "centroid_offset_y": _round(c_off_y, 4),
        "ids_operator": structural.get("ids_operator"),
        "stroke_count_delta": structural.get("stroke_count_delta"),
    }

    # Metrics for Stage 3 aggregation.
    metrics: dict[str, float] = {
        "connected_pair_count": float(len(edges)),
        "mean_degree": float(topology["mean_degree"] or 0.0),
        "isolated_stroke_ratio": float(topology["isolated_stroke_ratio"] or 0.0),
        "component_count": float(comp_count),
        "stroke_class_entropy": _round(_norm_entropy(list(class_counts.values()), 6), 4),
    }
    for cls in ("heng", "shu", "pie", "na", "dian", "ti"):
        metrics[f"class_{cls}_ratio"] = _round(class_counts.get(cls, 0) / max(1, len(clean)), 4)
    for k, v in {
        "transition_pair_count": float(sum(transition_pairs.values())),
        "length_ratio_cv": len_cv,
        "max_stroke_ratio": max(ratios) if ratios else None,
        "main_stroke_position": (main_idx / max(1, len(clean) - 1)) if clean else None,
        "main_stroke_y_norm": (main_stroke or {}).get("mid_y_norm"),
        "entry_angle_abs_mean_deg": _mean(entry_rel),
        "exit_angle_abs_mean_deg": _mean(exit_rel),
        "entry_tip_ratio_mean": _mean(entry_ratios),
        "exit_tip_ratio_mean": _mean(exit_ratios),
        "pointed_tip_ratio": (pointed / tip_total) if tip_total else None,
        "pressure_peak_index_mean": _mean(pressure_peaks),
        "pressure_peak_count_mean": _mean(pressure_peak_counts),
        "pressure_rise_ratio_mean": _mean(pressure_rises),
        "pressure_asymmetry_mean": _mean(pressure_asyms),
        "turn_max_angle_mean_deg": junction_turn_max_mean,
        "turn_mean_angle_deg": junction_turn_mean,
        "square_turn_ratio": square_turn_ratio,
        "round_turn_ratio": round_turn_ratio,
        "curvature_deg_per_1000": _mean(curvatures),
        "ligature_length_mean": topology.get("ligature_length_mean"),
        "ligature_turn_angle_mean_deg": topology.get("ligature_turn_angle_mean_deg"),
        "component_area_entropy": comp_entropy,
        "max_component_area_ratio": max_comp,
        "centroid_offset_x": c_off_x,
        "centroid_offset_y": c_off_y,
    }.items():
        if v is not None:
            f = _f(v)
            if f is not None:
                metrics[k] = f

    return {
        "available": True,
        "order_source": "hough_spine_order",
        "quality_meta": {
            "n_strokes": len(clean),
            "has_structural": bool(structural),
            "has_style": bool(style),
        },
        "stroke_class_distribution": {
            "counts": dict(class_counts),
            "proportions": {k: round(v / max(1, len(clean)), 4) for k, v in class_counts.items()},
            "entropy": _round(_norm_entropy(list(class_counts.values()), 6), 4),
        },
        "stroke_class_transitions": {
            "pairs": dict(transition_pairs),
            "pair_count": int(sum(transition_pairs.values())),
            "transition_matrix_order": ["heng", "shu", "pie", "na", "dian", "ti"],
        },
        "length_profile": {
            "stroke_chords": [_round(c, 2) for c in chords],
            "length_ratios": [_round(r, 4) for r in ratios],
            "length_ratio_cv": _round(len_cv, 4),
            "max_stroke_ratio": _round(max(ratios) if ratios else None, 4),
            "main_stroke": main_stroke,
        },
        "entry_exit_profile": {
            "available": bool(entry_rel),
            "entry_angle_abs_mean_deg": _round(_mean(entry_rel), 3),
            "exit_angle_abs_mean_deg": _round(_mean(exit_rel), 3),
            "entry_tip_ratio_mean": _round(_mean(entry_ratios), 4),
            "exit_tip_ratio_mean": _round(_mean(exit_ratios), 4),
            "pointed_tip_ratio": _round((pointed / tip_total) if tip_total else None, 4),
            "swollen_tip_ratio": _round(
                (sum(1 for r in entry_ratios + exit_ratios if r >= 1.30) / tip_total) if tip_total else None, 4
            ),
            "tip_rule": "pointed<=0.70, swollen>=1.30, else neutral (tip pressure / stroke median)",
        },
        "pressure_rhythm": {
            "available": bool(pressure_peaks),
            "peak_index_mean": _round(_mean(pressure_peaks), 4),
            "peak_count_mean": _round(_mean(pressure_peak_counts), 4),
            "rise_ratio_mean": _round(_mean(pressure_rises), 4),
            "asymmetry_mean": _round(_mean(pressure_asyms), 4),
            "envelope_points": 12,
        },
        "turn_shape": {
            "available": True,
            "turn_basis": "connected_stroke_pair_junctions",
            "turn_count_ge_20": turn_tot_20,
            "sharp_turn_count_ge_45": turn_tot_45,
            "max_turn_angle_mean_deg": _round(junction_turn_max_mean, 3),
            "mean_turn_angle_deg": _round(junction_turn_mean, 3),
            "square_turn_ratio": _round(square_turn_ratio, 4),
            "round_turn_ratio": _round(round_turn_ratio, 4),
            "intra_stroke_turn_count_ge_20": intra_turn_count_ge_20,
            "intra_stroke_max_turn_deg_mean": _round(intra_turn_max_mean, 3),
            "curvature_deg_per_1000": _round(_mean(curvatures), 3),
            "rule": "connected stroke-pair angle: >=45 deg square (方折 proxy), 20..45 deg round (圆转 proxy); Stage 2 Hough segments have empty turn_pts so intra-stroke turns are ~0",
        },
        "connection_topology": topology,
        "structural_morphology": structural_m,
        "stroke_details": stroke_details,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# Page-level layout (from corpus_characters.bbox_norm, no image needed)
# ---------------------------------------------------------------------------
def _parse_bbox(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    try:
        v = json.loads(raw) if isinstance(raw, str) else raw
        if isinstance(v, list) and len(v) == 4:
            x0, y0, x1, y1 = [float(x) for x in v]
            if x1 > x0 and y1 > y0:
                return [x0, y0, x1, y1]
    except Exception:
        return None
    return None


def _median(vals: list[float]) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def extract_page_layout(
    rows: list[dict[str, Any]],
    *,
    assume_vertical_columns: bool = True,
) -> dict[str, dict[str, Any]]:
    """Compute page/line layout features for every character record of one page.

    ``rows`` items need ``record_id``, ``bbox_norm`` (list or JSON string),
    optional ``line_index`` and ``char_index``.  Characters without bbox (HCSU
    isolated glyphs) receive ``available=False`` and are excluded from statistics.
    """
    boxes: list[dict[str, Any]] = []
    for r in rows:
        bb = r.get("bbox_norm")
        if isinstance(bb, str):
            bb = _parse_bbox(bb)
        elif isinstance(bb, list) and len(bb) == 4:
            bb = [float(x) for x in bb] if all(_f(x) is not None for x in bb) else None
        else:
            bb = None
        if bb is None or bb[2] <= bb[0] or bb[3] <= bb[1]:
            continue
        x0, y0, x1, y1 = bb
        boxes.append(
            {
                "rid": str(r["record_id"]),
                "bbox": [x0, y0, x1, y1],
                "w": x1 - x0,
                "h": y1 - y0,
                "xc": (x0 + x1) / 2.0,
                "yc": (y0 + y1) / 2.0,
                "line_index": r.get("line_index"),
                "char_index": r.get("char_index"),
            }
        )
    if not boxes:
        return {}

    med_w = _median([b["w"] for b in boxes]) or 0.1
    med_h = _median([b["h"] for b in boxes]) or 0.1
    med_w = med_w if med_w > 1e-6 else 0.1
    med_h = med_h if med_h > 1e-6 else 0.1

    # Group into vertical writing columns ("lines").  Use explicit line_index when present.
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    has_line_index = sum(1 for b in boxes if b["line_index"] is not None) >= max(1, int(0.8 * len(boxes)))
    if has_line_index:
        for b in boxes:
            key = ("idx", b["line_index"]) if b["line_index"] is not None else ("auto", round(b["xc"] / max(med_w, 0.05)))
            groups[key].append(b)
    else:
        # Greedy x-center clustering; tolerant to mild skew inside a column.
        cluster_x = None
        cluster = []
        gap_thresh = max(0.45 * med_w, 0.06)
        for b in sorted(boxes, key=lambda z: z["xc"]):
            if cluster_x is None:
                cluster = [b]
                cluster_x = b["xc"]
            elif abs(b["xc"] - cluster_x) <= gap_thresh:
                cluster.append(b)
                cluster_x = sum(z["xc"] for z in cluster) / len(cluster)
            else:
                groups[f"auto_{len(groups)}"] = cluster
                cluster = [b]
                cluster_x = b["xc"]
        if cluster:
            groups[f"auto_{len(groups)}"] = cluster

    columns: list[list[dict[str, Any]]] = []
    for _, g in groups.items():
        g2 = sorted(g, key=lambda z: (z["yc"], z["xc"]))
        columns.append(g2)
    columns.sort(key=lambda col: (sum(z["xc"] for z in col) / len(col)))

    col_centers = []
    slopes: list[float] = []
    sways: list[float] = []
    page_char_gaps: list[float] = []
    page_char_pitches: list[float] = []
    col_chars = 0
    per_record: dict[str, dict[str, Any]] = {}

    for col in columns:
        col_chars += len(col)
        xs = [z["xc"] for z in col]
        ys = [z["yc"] for z in col]
        col_centers.append(sum(xs) / len(xs))
        # Fit x = a*y + b (vertical writing axis).
        slope = 0.0
        intercept = sum(xs) / len(xs)
        if len(col) >= 2:
            my = sum(ys) / len(ys)
            mx = sum(xs) / len(xs)
            den = sum((y - my) ** 2 for y in ys)
            if den > 1e-12:
                slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
                intercept = mx - slope * my
        angle = math.degrees(math.atan(slope))
        resid = [abs(x - (slope * y + intercept)) for x, y in zip(xs, ys)]
        sway = math.sqrt(sum(r * r for r in resid) / len(resid)) if resid else 0.0
        slopes.append(abs(angle))
        sways.append(sway / med_w)

        gaps: list[float | None] = []
        pitches: list[float | None] = []
        for i in range(len(col)):
            if i + 1 < len(col):
                gap = max(0.0, col[i + 1]["bbox"][1] - col[i]["bbox"][3])
                pitch = col[i + 1]["yc"] - col[i]["yc"]
            else:
                gap = None
                pitch = None
            gaps.append(gap)
            pitches.append(pitch)
        valid_gaps = [g for g in gaps if g is not None]
        valid_pitches = [p for p in pitches if p is not None]
        fallback_gap = _median(valid_gaps) or 0.0
        fallback_pitch = _median(valid_pitches) or med_h
        for i, z in enumerate(col):
            gap = gaps[i] if gaps[i] is not None else fallback_gap
            pitch = pitches[i] if pitches[i] is not None else fallback_pitch
            ga = gap / med_h
            pi = pitch / med_h
            page_char_gaps.append(ga)
            page_char_pitches.append(pi)
            per_record[z["rid"]] = {
                "available": True,
                "glyph_area_norm": (z["w"] * z["h"]),
                "glyph_height_norm": z["h"],
                "glyph_width_norm": z["w"],
                "char_gap_ratio": ga,
                "char_pitch_ratio": pi,
                "relative_position_in_line": (i / max(1, len(col) - 1)) if len(col) > 1 else 0.5,
                "line_index": z["line_index"],
                "column_chars": len(col),
            }

    page_line_pitch = None
    if len(col_centers) >= 2:
        diffs = [abs(b - a) for a, b in zip(col_centers, col_centers[1:])]
        page_line_pitch = (_median(diffs) or 0.0) / med_w
    heights = [b["h"] for b in boxes]
    h_mean = _mean(heights) or 0.0
    h_std = _std(heights) or 0.0
    size_cv = (h_std / h_mean) if h_mean > 1e-9 else None
    page_common = {
        "line_count": len(columns),
        "chars_per_line_mean": _round(col_chars / max(1, len(columns)), 3),
        "line_pitch_ratio": _round(page_line_pitch, 4),
        "line_axis_slope_abs_deg": _round(_mean(slopes), 3),
        "line_axis_sway_norm": _round(_mean(sways), 4),
        "page_glyph_size_cv": _round(size_cv, 4),
        "writing_orientation_assumed": "vertical_columns" if assume_vertical_columns else "unknown",
        "has_explicit_line_index": bool(has_line_index),
    }
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        rid = str(r["record_id"])
        item = per_record.get(rid)
        if item is None:
            out[rid] = {
                "available": False,
                "reason": "no_bbox",
                "metrics": {},
                "page": page_common,
            }
            continue
        metrics = {
            "glyph_area_norm": _round(item["glyph_area_norm"], 6),
            "glyph_height_norm": _round(item["glyph_height_norm"], 5),
            "glyph_width_norm": _round(item["glyph_width_norm"], 5),
            "char_gap_ratio": _round(item["char_gap_ratio"], 4),
            "line_pitch_ratio": page_common["line_pitch_ratio"],
            "line_axis_slope_abs_deg": page_common["line_axis_slope_abs_deg"],
            "line_axis_sway_norm": page_common["line_axis_sway_norm"],
            "page_glyph_size_cv": page_common["page_glyph_size_cv"],
        }
        out[rid] = {
            **item,
            "page": page_common,
            "metrics": {k: float(v) for k, v in metrics.items() if v is not None},
        }
    return out


# ---------------------------------------------------------------------------
# Grayscale ink tone (from original cached crop)
# ---------------------------------------------------------------------------
def extract_ink_tone_from_crop(gray: Any, bbox_norm: list[float] | None = None) -> dict[str, Any]:
    """Grayscale ink darkness / dry-brush / flying-white proxies from a page or crop."""
    import cv2
    import numpy as np
    from mogu.corpus.stage01 import _cleanup_mask, _select_ink_mask, crop_with_bbox

    if gray is None or getattr(gray, "size", 0) == 0:
        return {"available": False, "status": "no_image", "metrics": {}}
    if bbox_norm is not None:
        crop, clip_ratio, _ = crop_with_bbox(gray, bbox_norm)
        if crop is None or getattr(crop, "ndim", 0) != 2 or crop.size == 0:
            return {"available": False, "status": "crop_invalid", "metrics": {}, "clip_ratio": clip_ratio}
    else:
        crop = gray
        clip_ratio = 0.0
    h, w = crop.shape[:2]
    if max(h, w) > 160:
        sc = 160.0 / max(h, w)
        crop = cv2.resize(crop, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
    mg, mask_raw, blur, contrast, polarity = _select_ink_mask(crop)
    if polarity == "flat":
        return {"available": False, "status": "flat_image", "metrics": {}, "clip_ratio": clip_ratio}
    mask, total_comps, sig_comps, largest_ratio = _cleanup_mask(mask_raw)
    ink_px = int(mask.sum())
    if ink_px < 4:
        return {"available": False, "status": "no_ink", "metrics": {}, "polarity": polarity, "clip_ratio": clip_ratio}

    g = mg.astype(np.float32) / 255.0
    darkness = (1.0 - g) if polarity == "dark_ink" else g
    ink_vals = darkness[mask]
    bg_vals = darkness[~mask] if (~mask).any() else ink_vals
    p10, p50, p90 = [float(x) for x in np.percentile(ink_vals, [10, 50, 90])]
    mean_ink = float(ink_vals.mean())
    std_ink = float(ink_vals.std())
    contrast_tone = mean_ink - float(bg_vals.mean())

    # Small internal holes closed by a 3x3 kernel: dry gaps inside ink strokes (飞白代理).
    m8 = mask.astype(np.uint8)
    closed = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    small_holes = int(((closed > 0) & (m8 == 0)).sum())
    denom_closed = max(1, int((closed > 0).sum()))
    flying_white_ratio = small_holes / denom_closed
    # Lighter pixels inside the filled ink silhouette (external contours): includes
    # dry-brush patches and small gaps; enclosed counters contribute as well, which is
    # documented as a deliberate silhouette-level proxy.
    contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m8)
    if contours:
        cv2.drawContours(filled, contours, -1, 1, thickness=-1)
    filled_bool = filled > 0
    filled_vals = darkness[filled_bool] if filled_bool.any() else ink_vals
    dry_brush_ratio = float((filled_vals < 0.60 * max(p90, 1e-6)).mean())

    metrics = {
        "ink_tone_mean": mean_ink,
        "ink_tone_std": std_ink,
        "ink_tone_p10": p10,
        "ink_tone_p90": p90,
        "ink_tone_contrast": contrast_tone,
        "flying_white_ratio": flying_white_ratio,
        "dry_brush_ratio": dry_brush_ratio,
    }
    return {
        "available": True,
        "status": "ok",
        "polarity": polarity,
        "clip_ratio": clip_ratio,
        "ink_mask_px": ink_px,
        "blur_score": _round(blur, 2),
        "contrast_gray": _round(contrast, 2),
        "metrics": {k: _round(v, 5) for k, v in metrics.items() if v is not None},
        "definitions": {
            "darkness": "1-gray for dark_ink, gray for light_ink, inside cleaned ink mask",
            "flying_white_ratio": "3x3-closing holes / closed mask area",
            "dry_brush_ratio": "filled ink-silhouette pixels with darkness < 0.60*p90",
        },
    }


def assemble_morphology(
    stroke_m: dict[str, Any] | None,
    layout: dict[str, Any] | None,
    ink: dict[str, Any] | None,
) -> dict[str, Any]:
    stroke_m = stroke_m or {"available": False, "metrics": {}}
    layout = layout or {"available": False, "reason": "no_bbox", "metrics": {}}
    ink = ink or {"available": False, "status": "not_processed", "metrics": {}}
    metrics: dict[str, float] = {}
    for part in (stroke_m, layout, ink):
        for k, v in (part.get("metrics") or {}).items():
            f = _f(v)
            if f is not None and k in MORPHOLOGY_KEYS:
                metrics[k] = f
    return {
        "schema_version": SCHEMA_VERSION,
        "stroke_morphology": stroke_m,
        "page_layout": layout,
        "ink_tone": ink,
        "metrics": metrics,
        "extraction_notes": {"stroke_order": AXIS_PRIOR_NOTE},
    }


def flatten_morphology_metrics(morph: dict[str, Any] | None) -> dict[str, float]:
    """Return only numeric aggregate metrics for Stage 3 WStat aggregation."""
    if not isinstance(morph, dict):
        return {}
    src = morph.get("metrics") or {}
    out: dict[str, float] = {}
    for k in MORPHOLOGY_KEYS:
        f = _f(src.get(k))
        if f is not None:
            out[k] = f
    return out


# ---------------------------------------------------------------------------
# Full run: one worker task per source page (decode image once, reuse all crops)
# ---------------------------------------------------------------------------
_WORKER: dict[str, Any] = {}


def _build_stage2_cache(
    db_path: str | Path,
    lake: str | Path,
    out_path: Path,
    *,
    datasets: list[str] | None = None,
    progress: bool = True,
) -> int:
    """Materialize the exact Stage 2 columns used by Morphology once.

    Native Parquet Stage 2 lives in one 390k-row / ~1.3 GB table.  Querying it
    through DuckDB once per source page (17.5k pages) rescans the full file
    every time, turning a ~9 min pass into many hours.  Copying the needed
    columns into a temporary indexed SQLite lookup lets workers answer each
    source query in milliseconds while keeping the lake as the source of truth.
    """
    t0 = time.time()
    from mogu.store import lakehouse as _lh

    where = ""
    params: list[Any] = []
    if datasets:
        ph = ",".join("?" for _ in datasets)
        where = f" WHERE dataset_id IN ({ph})"
        params.extend(datasets)
    q = (
        "SELECT record_id, source_id, status, effective_script, strokes_z, "
        "structural_json, style_json FROM corpus_stage2" + where
    )
    qcon = _lh.open_query_connection(db_path, lake, include_sqlite=False)
    cache_conn = sqlite3.connect(str(out_path))
    try:
        cache_conn.execute("PRAGMA journal_mode=OFF")
        cache_conn.execute("PRAGMA synchronous=OFF")
        cache_conn.execute("PRAGMA temp_store=MEMORY")
        cache_conn.execute(
            """CREATE TABLE stage2_cache(
                   record_id TEXT PRIMARY KEY,
                   source_id TEXT,
                   status TEXT,
                   effective_script TEXT,
                   strokes_z BLOB,
                   structural_json TEXT,
                   style_json TEXT)"""
        )
        cur = qcon.execute(q, params)
        copied = 0
        insert_sql = "INSERT OR REPLACE INTO stage2_cache VALUES (?,?,?,?,?,?,?)"
        while True:
            batch = cur.fetchmany(2000)
            if not batch:
                break
            cache_conn.executemany(insert_sql, [tuple(r) for r in batch])
            copied += len(batch)
        cache_conn.execute("CREATE INDEX idx_stage2_cache_source ON stage2_cache(source_id)")
        cache_conn.commit()
        if progress:
            print(
                f"[Morphology] staged native Stage2 cache: {copied} rows "
                f"in {time.time()-t0:.1f}s",
                flush=True,
            )
        return copied
    finally:
        cache_conn.close()
        qcon.close()


def _worker_init(db_path: str, cache_dir: str, stage2_cache_path: str | None = None) -> None:
    # Keep OpenCV single-threaded inside forked workers: importing the full CLI can
    # initialise external thread pools, which otherwise make forked workers crawl.
    try:
        import cv2  # type: ignore
        cv2.setNumThreads(1)
    except Exception:
        pass
    conn = _db_connect(Path(db_path))
    conn.row_factory = sqlite3.Row
    _WORKER["db_path"] = str(db_path)
    _WORKER["cache_dir"] = Path(cache_dir)
    _WORKER["conn"] = conn
    _WORKER["stage2_conn"] = None
    if stage2_cache_path:
        # Read-only, indexed lookup over a per-run materialization of Stage 2:
        # no worker touches the full native Parquet table.
        s2conn = sqlite3.connect(f"file:{stage2_cache_path}?mode=ro", uri=True)
        s2conn.row_factory = sqlite3.Row
        _WORKER["stage2_conn"] = s2conn


def _process_source(source_id: str) -> dict[str, Any]:
    st = _WORKER
    conn: sqlite3.Connection = st["conn"]
    cache_dir: Path = st["cache_dir"]
    now = _utc_now()
    query_sql = """SELECT c.record_id, c.source_id, c.dataset_id, c.char, c.bbox_norm_json, c.line_index, c.char_index,
                  s2.status AS s2_status, s2.effective_script, s2.strokes_z, s2.structural_json, s2.style_json
           FROM corpus_characters c
           LEFT JOIN corpus_stage2 s2 ON s2.record_id = c.record_id
           WHERE c.source_id = ? ORDER BY COALESCE(c.char_index, 0), c.record_id"""
    stage2_conn: sqlite3.Connection | None = st.get("stage2_conn")
    if stage2_conn is not None:
        s2_map = {
            str(r["record_id"]): r
            for r in stage2_conn.execute(
                "SELECT record_id, status, effective_script, strokes_z, structural_json, style_json "
                "FROM stage2_cache WHERE source_id = ?",
                (source_id,),
            )
        }
        chars = []
        for r in conn.execute(
            """SELECT record_id, source_id, dataset_id, char, bbox_norm_json, line_index, char_index
               FROM corpus_characters WHERE source_id = ?
               ORDER BY COALESCE(char_index, 0), record_id""",
            (source_id,),
        ):
            d = dict(r)
            s2 = s2_map.get(str(d["record_id"]))
            d["s2_status"] = s2["status"] if s2 is not None else None
            d["effective_script"] = s2["effective_script"] if s2 is not None else None
            d["strokes_z"] = s2["strokes_z"] if s2 is not None else None
            d["structural_json"] = s2["structural_json"] if s2 is not None else None
            d["style_json"] = s2["style_json"] if s2 is not None else None
            chars.append(d)
    else:
        chars = conn.execute(query_sql, (source_id,)).fetchall()
    if not chars:
        return {"source_id": source_id, "rows": [], "processed": 0, "errors": 0, "ink_ok": 0}

    layout_rows = [
        {
            "record_id": c["record_id"],
            "bbox_norm": c["bbox_norm_json"],
            "line_index": c["line_index"],
            "char_index": c["char_index"],
        }
        for c in chars
    ]
    try:
        layout_map = extract_page_layout(layout_rows)
    except Exception:
        layout_map = {}

    image = conn.execute(
        "SELECT local_relpath, status, image_width, image_height FROM corpus_images WHERE source_id = ?",
        (source_id,),
    ).fetchone()
    gray = None
    kernel_available = False
    if image is not None and str(image["status"]) == "ok":
        try:
            from mogu.corpus.stage01 import load_gray_image
            gray = load_gray_image(cache_dir / str(image["local_relpath"]))
            kernel_available = gray is not None
        except Exception:
            gray = None

    out_rows: list[dict[str, Any]] = []
    errors = 0
    ink_ok = 0
    for c in chars:
        rid = str(c["record_id"])
        s2_status = c["s2_status"]
        layout = layout_map.get(rid) or {"available": False, "reason": "no_bbox", "metrics": {}}
        if s2_status != "ok" or not c["strokes_z"]:
            row = {
                "record_id": rid,
                "source_id": source_id,
                "dataset_id": c["dataset_id"],
                "char": c["char"],
                "effective_script": c["effective_script"],
                "status": f"stage2_{s2_status}" if s2_status else "stage2_missing",
                "ink_status": "not_processed_stage2_non_ok",
                "morphology_json": _json_compact({"schema_version": SCHEMA_VERSION, "metrics": {}}),
                "metrics": {},
                "created_at": now,
            }
            out_rows.append(row)
            continue
        try:
            strokes = json.loads(zlib.decompress(c["strokes_z"]).decode("utf-8"))
            structural = json.loads(c["structural_json"]) if c["structural_json"] else {}
            style = json.loads(c["style_json"]) if c["style_json"] else {}
            if not isinstance(strokes, list):
                strokes = []
            stroke_m = extract_stroke_morphology(strokes, structural, style)
            ink = {"available": False, "status": "image_missing", "metrics": {}}
            if kernel_available:
                bbox = _parse_bbox(c["bbox_norm_json"])
                ink = extract_ink_tone_from_crop(gray, bbox)
                if ink.get("status") == "ok":
                    ink_ok += 1
            combined = assemble_morphology(stroke_m, layout, ink)
            row = {
                "record_id": rid,
                "source_id": source_id,
                "dataset_id": c["dataset_id"],
                "char": c["char"],
                "effective_script": c["effective_script"],
                "status": "ok",
                "ink_status": ink.get("status") or "unknown",
                "morphology_json": _json_compact(combined),
                "metrics": combined.get("metrics") or {},
                "created_at": now,
            }
        except Exception as exc:  # preserve row instead of dropping records
            errors += 1
            row = {
                "record_id": rid,
                "source_id": source_id,
                "dataset_id": c["dataset_id"],
                "char": c["char"],
                "effective_script": c["effective_script"],
                "status": "morphology_error",
                "ink_status": "error",
                "morphology_json": _json_compact({"schema_version": SCHEMA_VERSION, "error": str(exc)[:300], "metrics": {}}),
                "metrics": {},
                "created_at": now,
            }
        out_rows.append(row)
    return {"source_id": source_id, "rows": out_rows, "processed": len(out_rows), "errors": errors, "ink_ok": ink_ok}


_MORPH_COLS = [
    "record_id", "source_id", "dataset_id", "char", "effective_script",
    "status", "ink_status", "morphology_json", "created_at",
]


def _upsert_rows(conn: sqlite3.Connection, table: str, cols: list[str], rows: list[dict[str, Any]], conflict_cols: tuple[str, ...]) -> None:
    if not rows:
        return
    placeholders = ",".join("?" for _ in cols)
    updates = ",".join(f"{c}=excluded.{c}" for c in cols if c not in conflict_cols)
    sql = f"INSERT INTO {table} ({','.join(cols)}) VALUES ({placeholders}) ON CONFLICT({','.join(conflict_cols)}) DO UPDATE SET {updates}"
    conn.executemany(sql, [tuple(r.get(c) for c in cols) for r in rows])


def _select_sources(conn: sqlite3.Connection, *, datasets: list[str] | None = None, limit: int | None = None) -> list[str]:
    where = ["s2.status = 'ok'"]
    params: list[Any] = []
    if datasets:
        ph = ",".join("?" for _ in datasets)
        where.append(f"s2.dataset_id IN ({ph})")
        params.extend(datasets)
    sql = f"SELECT DISTINCT s2.source_id FROM corpus_stage2 s2 WHERE {' AND '.join(where)} ORDER BY s2.source_id"
    ids = [str(r[0]) for r in conn.execute(sql, params)]
    return ids[:limit] if limit else ids


def run_morphology(
    db_path: str | Path,
    cache_dir: str | Path | None = None,
    *,
    datasets: list[str] | None = None,
    workers: int | None = None,
    limit_sources: int | None = None,
    skip_existing: bool = False,
    progress: bool = True,
    lake_dir: str | Path | None = None,
    stage_store: str = "auto",
) -> dict[str, Any]:
    t0 = time.time()
    db_path = Path(db_path)
    if workers is None:
        workers = resolve_workers()
    cache_dir = Path(cache_dir) if cache_dir else (Path.home() / ".cache" / "mogu_corpus_images")
    from mogu.store import lakehouse as _lh
    lake = _lh.resolve_stage_lake_dir(db_path, lake_dir, stage_store=stage_store)
    conn = init_db(db_path, include_stage_tables=(lake is None))
    pwriter = None
    stage2_cache_dir: Path | None = None
    stage2_cache_path: Path | None = None
    try:
        if lake is not None:
            qcon = _lh.open_query_connection(db_path, lake, include_sqlite=True)
            try:
                where = ["s2.status = 'ok'"]
                params: list[Any] = []
                if datasets:
                    ph = ",".join("?" for _ in datasets)
                    where.append(f"s2.dataset_id IN ({ph})")
                    params.extend(datasets)
                sql = f"SELECT DISTINCT s2.source_id FROM corpus_stage2 s2 WHERE {' AND '.join(where)} ORDER BY s2.source_id"
                source_ids = [str(r[0]) for r in qcon.execute(sql, params).fetchall()]
                if limit_sources:
                    source_ids = source_ids[:int(limit_sources)]
                if skip_existing and source_ids:
                    done_rows = qcon.execute(
                        """SELECT s2.source_id FROM corpus_stage2 s2
                           LEFT JOIN corpus_morphology m ON m.record_id = s2.record_id AND m.status != 'morphology_error'
                           WHERE s2.status='ok'
                           GROUP BY s2.source_id
                           HAVING COUNT(m.record_id) >= COUNT(*)"""
                    ).fetchall()
                    done = {str(r[0]) for r in done_rows}
                    source_ids = [s for s in source_ids if s not in done]
            finally:
                qcon.close()
            pwriter = _lh.ParquetStageWriter(lake, db_path, "corpus_morphology", _MORPH_COLS, mode="upsert")
        else:
            source_ids = _select_sources(conn, datasets=datasets, limit=limit_sources)
            if skip_existing and source_ids:
                done = {
                    str(r[0])
                    for r in conn.execute(
                        """SELECT s2.source_id FROM corpus_stage2 s2
                           LEFT JOIN corpus_morphology m ON m.record_id = s2.record_id AND m.status != 'morphology_error'
                           WHERE s2.status='ok'
                           GROUP BY s2.source_id
                           HAVING COUNT(m.record_id) >= COUNT(*)"""
                    )
                }
                source_ids = [s for s in source_ids if s not in done]
        if progress:
            print(f"[Morphology] sources={len(source_ids)}, workers={workers}", flush=True)
        if lake is not None and source_ids:
            stage2_cache_dir = Path(tempfile.mkdtemp(prefix="mogu_morph_stage2_"))
            stage2_cache_path = stage2_cache_dir / "stage2_cache.sqlite"
            _build_stage2_cache(
                db_path, lake, stage2_cache_path, datasets=datasets, progress=progress
            )

        status_counts: Counter[str] = Counter()
        ink_counts: Counter[str] = Counter()
        metric_sums: defaultdict[str, float] = defaultdict(float)
        metric_counts: defaultdict[str, int] = defaultdict(int)
        processed = 0
        next_log_at = 50000
        errors = 0
        buffer: list[dict[str, Any]] = []
        if not source_ids:
            total_seconds = time.time() - t0
        else:
            workers = max(1, int(workers))
            from concurrent.futures import ProcessPoolExecutor
            try:
                import cv2
                cv2.setNumThreads(1)
            except Exception:
                pass

            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_worker_init,
                initargs=(
                    str(db_path),
                    str(cache_dir),
                    str(stage2_cache_path) if stage2_cache_path is not None else None,
                ),
            ) as ex:
                for res in ex.map(_process_source, source_ids, chunksize=8):
                    rows = res.get("rows") or []
                    for row in rows:
                        status_counts[row["status"]] += 1
                        ink_counts[row.get("ink_status") or "unknown"] += 1
                        if row["status"] == "ok":
                            # Workers already return the numeric metrics dict; only
                            # fall back to parsing morphology_json for legacy callers.
                            m = row.get("metrics")
                            if m is None:
                                try:
                                    m = json.loads(row["morphology_json"]).get("metrics") or {}
                                except Exception:
                                    m = {}
                            for k, v in (m or {}).items():
                                f = _f(v)
                                if f is not None:
                                    metric_sums[k] += f
                                    metric_counts[k] += 1
                    processed += int(res.get("processed", 0))
                    errors += int(res.get("errors", 0))
                    buffer.extend(rows)
                    if len(buffer) >= 2000:
                        if lake is not None:
                            assert pwriter is not None
                            pwriter.append(buffer)
                        else:
                            _upsert_rows(conn, "corpus_morphology", _MORPH_COLS, buffer, ("record_id",))
                            conn.commit()
                        buffer.clear()
                    if progress and processed >= next_log_at:
                        next_log_at = ((processed // 50000) + 1) * 50000
                        print(f"[Morphology] {processed} rows ({time.time()-t0:.1f}s)", flush=True)
            if buffer:
                if lake is not None:
                    assert pwriter is not None
                    pwriter.append(buffer)
                else:
                    _upsert_rows(conn, "corpus_morphology", _MORPH_COLS, buffer, ("record_id",))
                    conn.commit()
                buffer.clear()
            total_seconds = time.time() - t0
        if lake is not None:
            assert pwriter is not None
            pwriter.compact()
            _lh.refresh_typed_projections(lake, db_path=db_path, tables=("corpus_morphology_metrics",))
            _lh.refresh_lake_duckdb(lake, db_path=None)
            tables = sorted(
                set(_lh.read_lake_manifest(lake).get("native_stage_tables") or [])
                | set(_lh.native_table_names(lake))
            )
            _lh.update_lake_manifest(lake, db_path=db_path, native_tables=tables)

            with _lh.LakeQuerySession(db_path, lake, include_sqlite=False) as qs:
                def _count(sql: str) -> int:
                    row = qs.query_one(sql)
                    return int(row[0]) if row is not None and row[0] is not None else 0

                total_rows = _count("SELECT COUNT(*) FROM corpus_morphology")
                coverage = {
                    "stage2_ok_rows": _count("SELECT COUNT(*) FROM corpus_stage2 WHERE status='ok'"),
                    "morphology_rows_total": total_rows,
                    "morphology_ok_rows": _count("SELECT COUNT(*) FROM corpus_morphology WHERE status='ok'"),
                    "ink_ok_rows": _count("SELECT COUNT(*) FROM corpus_morphology WHERE ink_status='ok'"),
                }
        else:
            total_rows = int(conn.execute("SELECT COUNT(*) FROM corpus_morphology").fetchone()[0])
            coverage = {
                "stage2_ok_rows": int(conn.execute("SELECT COUNT(*) FROM corpus_stage2 WHERE status='ok'").fetchone()[0]),
                "morphology_rows_total": total_rows,
                "morphology_ok_rows": int(conn.execute("SELECT COUNT(*) FROM corpus_morphology WHERE status='ok'").fetchone()[0]),
                "ink_ok_rows": int(conn.execute("SELECT COUNT(*) FROM corpus_morphology WHERE ink_status='ok'").fetchone()[0]),
            }
        summary = {
            "schema_version": SCHEMA_VERSION,
            "db_path": str(db_path),
            "storage": "parquet-native" if lake is not None else "sqlite",
            "cache_dir": str(cache_dir),
            "coverage": coverage,
            "run": {
                "sources_selected": len(source_ids),
                "rows_processed_this_run": processed,
                "errors": errors,
                "workers": workers,
                "elapsed_sec": round(total_seconds, 2),
                "rows_per_sec": round(processed / max(0.001, total_seconds), 1),
            },
            "elapsed_sec": round(total_seconds, 2),
            "status_counts_this_run": dict(status_counts),
            "ink_status_counts_this_run": dict(ink_counts),
            "metrics_this_run": {
                k: {
                    "count": metric_counts[k],
                    "mean": round(metric_sums[k] / max(1, metric_counts[k]), 4),
                }
                for k in sorted(MORPHOLOGY_KEYS)
                if metric_counts.get(k)
            },
            "metric_definitions": MORPHOLOGY_KEY_DESCRIPTIONS,
            "extraction_notes": {"stroke_order": AXIS_PRIOR_NOTE},
            "generated_at": _utc_now(),
        }
        return summary
    finally:
        conn.close()
        if stage2_cache_dir is not None:
            shutil.rmtree(stage2_cache_dir, ignore_errors=True)


def summarize_morphology(
    db_path: str | Path,
    *,
    lake_dir: str | Path | None = None,
    stage_store: str = "auto",
) -> dict[str, Any]:
    db = Path(db_path)
    from mogu.store import lakehouse as _lh
    lake = _lh.resolve_stage_lake_dir(db, lake_dir, stage_store=stage_store)
    if lake is not None:
        with _lh.LakeQuerySession(db, lake) as sess:
            def rows(sql: str) -> list[tuple[Any, ...]]:
                _cols, vals = sess.query_tuples(sql)
                return vals

            def one(sql: str) -> int:
                r = sess.query_one(sql)
                return int(r[0]) if r is not None and r[0] is not None else 0

            by_status = {str(r[0]): int(r[1]) for r in rows("SELECT status, COUNT(*) AS n FROM corpus_morphology GROUP BY 1 ORDER BY n DESC")}
            by_ink = {str(r[0]): int(r[1]) for r in rows("SELECT ink_status, COUNT(*) AS n FROM corpus_morphology GROUP BY 1 ORDER BY n DESC")}
            by_script = {str(r[0]): int(r[1]) for r in rows("SELECT COALESCE(effective_script,'unknown') AS s, COUNT(*) AS n FROM corpus_morphology WHERE status='ok' GROUP BY 1 ORDER BY n DESC")}
            return {
                "schema_version": SCHEMA_VERSION,
                "storage": "parquet-native",
                "coverage": {
                    "stage2_ok_rows": one("SELECT COUNT(*) FROM corpus_stage2 WHERE status='ok'"),
                    "morphology_rows_total": one("SELECT COUNT(*) FROM corpus_morphology"),
                    "morphology_ok_rows": one("SELECT COUNT(*) FROM corpus_morphology WHERE status='ok'"),
                    "ink_ok_rows": one("SELECT COUNT(*) FROM corpus_morphology WHERE ink_status='ok'"),
                },
                "by_status": by_status,
                "by_ink_status": by_ink,
                "ok_by_effective_script": by_script,
                "metric_count": len(MORPHOLOGY_KEYS),
                "metrics": list(MORPHOLOGY_KEYS),
                "metric_definitions": MORPHOLOGY_KEY_DESCRIPTIONS,
            }
    conn = connect(Path(db_path))
    try:
        by_status = {str(r[0]): int(r[1]) for r in conn.execute("SELECT status, COUNT(*) FROM corpus_morphology GROUP BY 1 ORDER BY 2 DESC")}
        by_ink = {str(r[0]): int(r[1]) for r in conn.execute("SELECT ink_status, COUNT(*) FROM corpus_morphology GROUP BY 1 ORDER BY 2 DESC")}
        by_script = {str(r[0]): int(r[1]) for r in conn.execute("SELECT COALESCE(effective_script,'unknown'), COUNT(*) FROM corpus_morphology WHERE status='ok' GROUP BY 1 ORDER BY 2 DESC")}
        return {
            "schema_version": SCHEMA_VERSION,
            "coverage": {
                "stage2_ok_rows": int(conn.execute("SELECT COUNT(*) FROM corpus_stage2 WHERE status='ok'").fetchone()[0]),
                "morphology_rows_total": int(conn.execute("SELECT COUNT(*) FROM corpus_morphology").fetchone()[0]),
                "morphology_ok_rows": int(conn.execute("SELECT COUNT(*) FROM corpus_morphology WHERE status='ok'").fetchone()[0]),
                "ink_ok_rows": int(conn.execute("SELECT COUNT(*) FROM corpus_morphology WHERE ink_status='ok'").fetchone()[0]),
            },
            "by_status": by_status,
            "by_ink_status": by_ink,
            "ok_by_effective_script": by_script,
            "metric_count": len(MORPHOLOGY_KEYS),
            "metrics": list(MORPHOLOGY_KEYS),
            "metric_definitions": MORPHOLOGY_KEY_DESCRIPTIONS,
        }
    finally:
        conn.close()
