"""Chassis-driven component normalization and reusable radical stroke templates.

Real plates often contain characters outside the deterministic built-in skeleton table.  The
Rust fitter then falls back to medial-axis extraction, which historically emitted generic
stroke kinds / slot 255.  This module repairs those statistics from observable geometry and
L0 IDS chassis information, derives per-character component stroke templates, and replays
those templates when assembling unseen characters in L1.
"""

from __future__ import annotations

import json
from functools import lru_cache
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from mogu._native import tps_eval_native
from mogu.stats.skeleton_quality import is_degenerate_skeleton_strokes, is_placeholder_radical

# Kept local to avoid importing category.py (which imports this module).
OP_SLOT_LAYOUTS: dict[str, list[list[float]]] = {
    "single": [[120.0, 110.0, 880.0, 890.0]],
    "⿰": [[95.0, 110.0, 465.0, 890.0], [495.0, 110.0, 905.0, 890.0]],
    "⿱": [[120.0, 95.0, 880.0, 465.0], [120.0, 495.0, 880.0, 905.0]],
    "⿲": [[80.0, 115.0, 340.0, 885.0], [365.0, 115.0, 635.0, 885.0], [660.0, 115.0, 920.0, 885.0]],
    "⿳": [[120.0, 85.0, 880.0, 340.0], [120.0, 365.0, 880.0, 635.0], [120.0, 660.0, 880.0, 915.0]],
    "⿴": [[100.0, 100.0, 900.0, 900.0], [260.0, 260.0, 740.0, 740.0]],
    "⿵": [[100.0, 100.0, 900.0, 900.0], [250.0, 290.0, 750.0, 860.0]],
    "⿶": [[100.0, 100.0, 900.0, 900.0], [250.0, 140.0, 750.0, 720.0]],
    "⿷": [[100.0, 100.0, 900.0, 900.0], [290.0, 240.0, 860.0, 760.0]],
    "⿸": [[100.0, 100.0, 900.0, 900.0], [310.0, 310.0, 870.0, 870.0]],
    "⿹": [[100.0, 100.0, 900.0, 900.0], [130.0, 310.0, 690.0, 870.0]],
    "⿺": [[100.0, 100.0, 900.0, 900.0], [320.0, 140.0, 870.0, 700.0]],
    "⿻": [[120.0, 120.0, 880.0, 880.0], [180.0, 180.0, 820.0, 820.0]],
}

SLOT_FALLBACK_BOXES: dict[str, list[float]] = {
    "left": [95.0, 110.0, 465.0, 890.0],
    "right": [495.0, 110.0, 905.0, 890.0],
    "top": [120.0, 95.0, 880.0, 465.0],
    "bottom": [120.0, 495.0, 880.0, 905.0],
    "middle": [365.0, 115.0, 635.0, 885.0],
    "center": [260.0, 260.0, 740.0, 740.0],
}


def load_chassis_map(cfg: Any) -> dict[str, dict[str, Any]]:
    """Load L0 chassis rows keyed by character (empty map if chassis is unavailable)."""
    chassis_path = Path(cfg.paths.layer0_dir) / "chassis_10k.jsonl"
    if not chassis_path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with chassis_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            ch = row.get("char")
            if ch:
                out[str(ch)] = row
    return out


def _stroke_points(stroke: dict[str, Any]) -> list[list[float]]:
    pts = stroke.get("centerline_em") or []
    out: list[list[float]] = []
    for p in pts:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            try:
                out.append([float(p[0]), float(p[1])])
            except (TypeError, ValueError):
                continue
    return out


def infer_stroke_kind(centerline: list[list[float]]) -> str:
    """Mirror the deterministic geometric stroke classifier used by yanshi.

    Only used to repair obviously degenerate IRs (e.g. all strokes tagged ``heng`` from the
    medial-axis fallback); well-formed IR stroke kinds are never overwritten.
    """
    pts = [np.asarray(p, dtype=np.float64) for p in centerline]
    if len(pts) < 2:
        return "dian"
    seg = [pts[i + 1] - pts[i] for i in range(len(pts) - 1)]
    seg_len = [float(np.hypot(s[0], s[1])) for s in seg]
    total_len = float(sum(seg_len)) / 1000.0
    dx = float(pts[-1][0] - pts[0][0])
    dy = float(pts[-1][1] - pts[0][1])
    chord = float(math.hypot(dx, dy)) / 1000.0
    if total_len < 0.16:
        return "ti" if dy < -20.0 and dx > 40.0 else "dian"

    max_turn = 0.0
    sharp_turns = 0
    for i in range(len(seg) - 1):
        a, b = seg[i], seg[i + 1]
        la, lb = seg_len[i], seg_len[i + 1]
        if la < 1e-3 or lb < 1e-3:
            continue
        cos_v = float(np.clip((a[0] * b[0] + a[1] * b[1]) / (la * lb), -1.0, 1.0))
        turn = math.degrees(math.acos(cos_v))
        max_turn = max(max_turn, turn)
        if turn > 58.0:
            sharp_turns += 1
    if sharp_turns >= 1 and max_turn > 58.0:
        if chord < total_len * 0.72 and dy > 150.0:
            return "wan"
        return "zhe"
    angle = math.degrees(math.atan2(dy, dx))
    if -38.0 <= angle <= -8.0 and dx > 60.0:
        return "ti"
    if -22.0 <= angle <= 22.0 and dx > 80.0:
        return "heng"
    if 68.0 <= angle <= 112.0 and dy > 80.0:
        return "shu"
    if 112.0 <= angle <= 168.0:
        return "pie"
    if 22.0 <= angle <= 68.0:
        return "na"
    if total_len < 0.24:
        return "dian"
    return "wan"


def _box_distance(px: float, py: float, box: list[float]) -> float:
    x0, y0, x1, y1 = box
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    return math.hypot(dx, dy)


def _box_for_component(comps: list[dict[str, Any]], op: str, idx: int) -> list[float]:
    layout = OP_SLOT_LAYOUTS.get(op)
    if layout and idx < len(layout):
        return layout[idx]
    slot_name = str((comps[idx] or {}).get("slot", "")).lower()
    if slot_name in SLOT_FALLBACK_BOXES:
        return SLOT_FALLBACK_BOXES[slot_name]
    n = max(1, len(comps))
    if op in ("⿰", "⿲") or n in (2, 3) and slot_name in ("left", "right", "middle"):
        x0 = 70.0 + idx * (860.0 / n)
        x1 = 70.0 + (idx + 1) * (860.0 / n) - 25.0
        return [x0, 110.0, x1, 890.0]
    y0 = 80.0 + idx * (840.0 / n)
    y1 = 80.0 + (idx + 1) * (840.0 / n) - 25.0
    return [120.0, y0, 880.0, y1]


def assign_component_indices(strokes: list[dict[str, Any]], comps: list[dict[str, Any]], op: str) -> list[int]:
    """Assign each stroke to a chassis component from geometric compatibility.

    Geometry is used instead of trusting IR component_slot because the medial-axis fallback
    labels every stroke as slot 255 while IDS component order/boxes are stable.
    """
    n_comp = len(comps)
    if n_comp <= 1:
        return [0] * len(strokes)
    boxes = [_box_for_component(comps, op, i) for i in range(n_comp)]
    assigned: list[int] = []
    for st in strokes:
        pts = _stroke_points(st)
        if not pts:
            assigned.append(0)
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        # 1) Prefer the smallest component box that contains the stroke centroid: this keeps
        # inner-counter strokes out of enclosing outer frames (⿴/⿵/⿸...).
        containing = [
            i for i, b in enumerate(boxes)
            if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]
        ]
        if containing:
            best = min(
                containing,
                key=lambda i: (
                    (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]),
                    _box_distance(cx, cy, boxes[i]),
                ),
            )
            assigned.append(int(best))
            continue
        # 2) Otherwise nearest box by centroid distance (tie broken by bbox overlap).
        def score(i: int) -> float:
            b = boxes[i]
            ix0, iy0 = max(min(xs), b[0]), max(min(ys), b[1])
            ix1, iy1 = min(max(xs), b[2]), min(max(ys), b[3])
            overlap = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            return _box_distance(cx, cy, b) - overlap * 0.002
        assigned.append(int(min(range(n_comp), key=score)))
    return assigned


def normalize_ir_for_components(ir: dict[str, Any], chassis_row: dict[str, Any] | None) -> dict[str, Any]:
    """Return a stats-safe shallow copy of ``ir`` with repaired kinds and real component ids."""
    # Shallow-copy the envelope and each stroke dict: this function only writes
    # scalar fields on strokes and private metadata keys on the envelope; nested
    # geometry lists are read-only downstream.  Deep-copying the full IR was a major
    # per-glyph cost on L1's 176k-glyph running-script pass (large nested evidence).
    out = dict(ir)
    strokes = [dict(st) for st in (ir.get("strokes") or [])]
    out["strokes"] = strokes
    if not strokes:
        return out
    kinds = [str(st.get("kind") or "") for st in strokes]
    # Repair degenerate kind collapse (all identical) from real centerline geometry.
    if len(strokes) >= 2 and len(set(kinds)) == 1:
        for st in strokes:
            pts = _stroke_points(st)
            if len(pts) >= 2:
                st["kind"] = infer_stroke_kind(pts)

    comps = list((chassis_row or {}).get("components") or [])
    op = str((chassis_row or {}).get("structure_op") or (chassis_row or {}).get("ids_operator") or "single")
    # Preserve explicit component metadata (legacy labels like "left"/"single" or already
    # canonical numeric slots).  The chassis remap exists to repair missing / sentinel-255
    # labels from medial-axis fallback, and must not rewrite well-labelled IRs because their
    # style tokens and prototypes are keyed by the caller's existing slot labels.
    existing_slots = [st.get("component_slot") for st in strokes]
    explicit_valid = all(
        slot not in (None, "", 255, "255")
        and str(st.get("component_id") or "").strip()
        for st, slot in zip(strokes, existing_slots)
    )
    if comps and not explicit_valid:
        ci_list = assign_component_indices(strokes, comps, op)
        for st, ci in zip(strokes, ci_list):
            c = comps[ci] or {}
            radical = str(c.get("radical") or c.get("component") or "")
            slot_name = str(c.get("slot") or ("single" if len(comps) == 1 else ci))
            st["component_index"] = int(ci)
            st["component_id"] = radical or str(st.get("component_id") or "")
            st["component_radical"] = radical
            st["component_slot"] = int(ci)
            st["component_slot_name"] = slot_name
        out["_chassis_components"] = comps
        out["_chassis_op"] = op
    elif explicit_valid:
        # Keep caller labels (possibly legacy strings) exactly as-is.
        pass
    else:
        # No chassis and no valid explicit labels: at least canonicalize numeric slots.
        for st in strokes:
            try:
                st["component_slot"] = int(st.get("component_slot", 0))
            except (TypeError, ValueError):
                st["component_slot"] = 0
    out["strokes"] = strokes
    return out


def resample_points(points: list[list[float]], k: int = 9) -> list[list[float]]:
    arr = np.asarray(points, dtype=np.float64)
    if len(arr) == 0:
        return []
    if len(arr) == 1:
        return [[round(float(arr[0, 0]), 2), round(float(arr[0, 1]), 2)] for _ in range(k)]
    seg = np.diff(arr, axis=0)
    d = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(d)])
    total = float(cum[-1])
    if total <= 1e-6:
        return [[round(float(arr[0, 0]), 2), round(float(arr[0, 1]), 2)] for _ in range(k)]
    targets = np.linspace(0.0, total, k)
    out: list[list[float]] = []
    for t in targets:
        idx = int(np.searchsorted(cum, t, side="right") - 1)
        idx = max(0, min(idx, len(arr) - 2))
        span = max(1e-9, float(cum[idx + 1] - cum[idx]))
        u = (t - float(cum[idx])) / span
        x = float(arr[idx, 0] * (1.0 - u) + arr[idx + 1, 0] * u)
        y = float(arr[idx, 1] * (1.0 - u) + arr[idx + 1, 1] * u)
        out.append([round(x, 2), round(y, 2)])
    return out


def extract_component_templates(
    ir_norm: dict[str, Any],
    chassis_row: dict[str, Any] | None,
    *,
    weight: float = 1.0,
    confidence: float = 0.8,
) -> list[dict[str, Any]]:
    """Extract one reusable normalized template per observed component of a glyph."""
    comps = list((chassis_row or {}).get("components") or [])
    char = str(ir_norm.get("char") or "")
    op = str((chassis_row or {}).get("structure_op") or (chassis_row or {}).get("ids_operator") or "single")
    strokes = list(ir_norm.get("strokes") or [])
    explicit_slots = [st.get("component_slot") for st in strokes]
    # If chassis is absent, or explicit legacy labels were intentionally preserved, group
    # strokes by their own (radical, slot) labels instead of requiring chassis components.
    legacy_labels = (
        not comps
        or any(isinstance(sl, str) and not str(sl).isdigit() for sl in explicit_slots)
    )
    groups: list[tuple[Any, str, str, list[dict[str, Any]]]] = []
    if legacy_labels:
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        order: list[tuple[str, str]] = []
        for st in strokes:
            rad = str(st.get("component_id") or st.get("component_radical") or char)
            raw_slot = st.get("component_slot", "single")
            slot_label = str(st.get("component_slot_name") or raw_slot)
            key = (rad, slot_label)
            if key not in grouped:
                grouped[key] = []
                order.append(key)
            grouped[key].append(st)
        for idx, (rad, slot_label) in enumerate(order):
            slot_val: Any = slot_label
            try:
                slot_val = int(slot_label)
            except (TypeError, ValueError):
                pass
            groups.append((slot_val, slot_label, rad, grouped[(rad, slot_label)]))
    else:
        by_ci: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for st in strokes:
            try:
                ci = int(st.get("component_slot", 0))
            except (TypeError, ValueError):
                ci = 0
            by_ci[min(max(0, ci), len(comps) - 1)].append(st)
        for ci, cobj in enumerate(comps):
            sts = by_ci.get(ci) or []
            if not sts:
                continue
            rad = str((cobj or {}).get("radical") or (cobj or {}).get("component") or char)
            slot_name = str((cobj or {}).get("slot") or ci)
            groups.append((ci, slot_name, rad, sts))

    templates: list[dict[str, Any]] = []
    for slot_val, slot_label, radical, sts in groups:
        if not sts:
            continue
        # Placeholder component keys (e.g. {24}) and tiny disconnected fragments
        # (e.g. a poisoned cursive 犭 template) must never enter the template bank.
        if is_placeholder_radical(radical) or is_degenerate_skeleton_strokes(sts):
            continue
        all_pts = [p for st in sts for p in _stroke_points(st)]
        if not all_pts:
            continue
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
        span = max(bw, bh)
        centerlines_norm: list[list[list[float]]] = []
        stroke_kinds: list[str] = []
        widths_norm: list[float] = []
        widths_em: list[float] = []
        for st in sts:
            pts = _stroke_points(st)
            if len(pts) < 2:
                continue
            rs = resample_points(pts, k=9)
            norm_pts = [
                [round((p[0] - x0) / bw, 5), round((p[1] - y0) / bh, 5)]
                for p in rs
            ]
            ws = [float(w) for w in (st.get("widths_em") or []) if isinstance(w, (int, float))]
            wmean = float(np.mean(ws)) if ws else float(st.get("width_mean_em") or 32.0)
            centerlines_norm.append(norm_pts)
            stroke_kinds.append(str(st.get("kind") or "heng"))
            widths_em.append(round(wmean, 2))
            widths_norm.append(round(float(max(6.0, wmean)) / span, 5))
        if not centerlines_norm:
            continue
        templates.append(
            {
                "char": char,
                "radical": radical,
                "component_slot": slot_val,
                "component_slot_name": slot_label,
                "structure_op": op,
                "bbox_em": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                "stroke_count": len(centerlines_norm),
                "stroke_kinds": stroke_kinds,
                "centerlines_norm": centerlines_norm,
                "widths_norm": widths_norm,
                "widths_em": widths_em,
                "weight": round(float(weight), 4),
                "confidence": round(float(confidence), 4),
            }
        )
    return templates



def extract_whole_char_template(
    ir_norm: dict[str, Any],
    *,
    weight: float = 1.0,
    confidence: float = 0.8,
) -> dict[str, Any] | None:
    """Build a reusable standalone-character template keyed by the character itself.

    Chassis component keys are radicals (e.g. ``囗``/``⿰丿㇄``), so a character such as
    ``四`` never appears as a template even when glyphs of ``四`` are observed.  Later
    assembly of ``驷``/``泗`` needs the whole ``四`` glyph; this helper makes it
    available for cross-slot adaptation without changing the chassis key space.
    """
    char = str(ir_norm.get("char") or "")
    if not char:
        return None
    strokes = list(ir_norm.get("strokes") or [])
    if is_degenerate_skeleton_strokes(strokes):
        return None
    all_pts = [p for st in strokes for p in _stroke_points(st)]
    if not all_pts:
        return None
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    span = max(bw, bh)
    centerlines_norm: list[list[list[float]]] = []
    stroke_kinds: list[str] = []
    widths_norm: list[float] = []
    widths_em: list[float] = []
    for st in strokes:
        pts = _stroke_points(st)
        if len(pts) < 2:
            continue
        rs = resample_points(pts, k=9)
        centerlines_norm.append([
            [round((p[0] - x0) / bw, 5), round((p[1] - y0) / bh, 5)]
            for p in rs
        ])
        ws = [
            float(w) for w in (st.get("widths_em") or [])
            if not isinstance(w, bool) and isinstance(w, (int, float)) and math.isfinite(float(w)) and float(w) > 0.0
        ]
        raw_wm = st.get("width_mean_em")
        fb_wm = (
            float(raw_wm)
            if (not isinstance(raw_wm, bool) and isinstance(raw_wm, (int, float)) and math.isfinite(float(raw_wm)) and float(raw_wm) > 0.0)
            else 32.0
        )
        wmean = float(np.mean(ws)) if ws else fb_wm
        stroke_kinds.append(str(st.get("kind") or "heng"))
        widths_em.append(round(wmean, 2))
        widths_norm.append(round(float(max(6.0, wmean)) / span, 5))
    if not centerlines_norm:
        return None
    return {
        "char": char,
        "radical": char,
        "component_slot": 0,
        "component_slot_name": "single",
        "structure_op": "single",
        "bbox_em": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
        "stroke_count": len(centerlines_norm),
        "stroke_kinds": stroke_kinds,
        "centerlines_norm": centerlines_norm,
        "widths_norm": widths_norm,
        "widths_em": widths_em,
        "weight": round(float(weight), 4),
        "confidence": round(float(confidence), 4),
        "_whole_char": True,
    }

def extract_skeleton_record_template(
    rec: dict[str, Any],
    *,
    weight: float = 0.5,
    confidence: float = 0.6,
    source_script: str = "",
    width_scale_by_kind: dict[str, float] | None = None,
) -> dict[str, Any] | None:
    """Convert an already-aggregated L1 skeleton record into a standalone template.

    Used for cross-script structural fallback: when a script has no observed glyph for
    a single-character radical (e.g. clerical 鼠, seal 段), borrow the normalized
    structure of that character from another script's clean L1 skeleton instead of
    leaving the component blank.  The template is marked with its source script and
    gets a lower weight so same-script templates always win.
    """
    ch = str(rec.get("char") or "")
    if not ch:
        return None
    strokes: list[dict[str, Any]] = []
    for st in rec.get("strokes") or []:
        pts = st.get("centerline_mean_em") or st.get("centerline_em") or []
        if not isinstance(pts, (list, tuple)) or len(pts) < 2:
            continue
        raw_w = st.get("width_mean_em")
        w: float | None = None
        if raw_w is not None and not isinstance(raw_w, bool):
            try:
                wv = float(raw_w)
                if math.isfinite(wv) and wv > 0.0:
                    w = wv
            except (TypeError, ValueError):
                w = None
        if w is None:
            ws = [
                float(x) for x in (st.get("widths_em") or [])
                if not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x)) and float(x) > 0.0
            ]
            w = float(np.mean(ws)) if ws else 32.0
        if width_scale_by_kind:
            try:
                scale = float(width_scale_by_kind.get(str(st.get("kind") or "heng"), 1.0))
                if math.isfinite(scale) and scale > 0.0:
                    w = w * max(0.35, min(1.60, scale))
            except (TypeError, ValueError):
                pass
        strokes.append({
            "kind": str(st.get("kind") or "heng"),
            "centerline_em": pts,
            "widths_em": [float(w)] * len(pts),
        })
    if not strokes:
        return None
    tpl = extract_whole_char_template(
        {"char": ch, "strokes": strokes},
        weight=weight,
        confidence=confidence,
    )
    if tpl is None:
        return None
    tpl["_cross_script_source"] = str(source_script or "")
    tpl["_cross_script"] = True
    return tpl


def select_component_template(
    candidates: list[dict[str, Any]], *, slot_name: str, op: str
) -> dict[str, Any] | None:
    """Choose the most compatible observed template for a target component."""
    if not candidates:
        return None

    def key(t: dict[str, Any]) -> tuple[Any, ...]:
        return (
            1 if str(t.get("component_slot_name")) == slot_name else 0,
            1 if str(t.get("structure_op")) == op else 0,
            float(t.get("weight", 1.0)) * float(t.get("confidence", 0.8)),
            int(t.get("stroke_count", 0)),
        )

    return max(candidates, key=key)


# Radicals whose bottom horizontal lifts into a rising `ti` when adapted into `@left` slot.
LEFT_SLOT_HENG_TO_TI_RADICALS: frozenset[str] = frozenset(
    "土王耳车牛木禾米火又示衣足舌舟月贝见马鱼鸟金食言子工止山石田目口日白田豆酉"
)
# Radicals whose right-falling `na` compresses into a `dian` when adapted into `@left` slot.
LEFT_SLOT_NA_TO_DIAN_RADICALS: frozenset[str] = frozenset(
    "木禾米火又人入大丈天夫太史吏更文交父支攴攵欠止足走走金食"
)


def _tps_kernel(r2: np.ndarray) -> np.ndarray:
    out = np.zeros_like(r2, dtype=np.float64)
    mask = r2 > 1e-12
    out[mask] = r2[mask] * np.log(r2[mask])
    return out


@lru_cache(maxsize=64)
def _solve_tps_weights_cached(
    src_bytes: bytes,
    dst_bytes: bytes,
    k: int,
    reg: float,
) -> np.ndarray:
    src_ctrl = np.frombuffer(src_bytes, dtype=np.float64).reshape(k, 2)
    dst_ctrl = np.frombuffer(dst_bytes, dtype=np.float64).reshape(k, 2)
    diff = src_ctrl[:, None, :] - src_ctrl[None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    K = _tps_kernel(r2) + np.eye(k, dtype=np.float64) * reg
    P = np.empty((k, 3), dtype=np.float64)
    P[:, 0] = 1.0
    P[:, 1:] = src_ctrl
    L = np.zeros((k + 3, k + 3), dtype=np.float64)
    L[:k, :k] = K
    L[:k, k:] = P
    L[k:, :k] = P.T
    Y = np.zeros((k + 3, 2), dtype=np.float64)
    Y[:k] = dst_ctrl
    try:
        return np.linalg.solve(L, Y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(L, Y, rcond=None)[0]


_UNIT_GRID_9: np.ndarray = np.ascontiguousarray(
    [[u, v] for v in (0.0, 0.5, 1.0) for u in (0.0, 0.5, 1.0)],
    dtype=np.float64,
)
_DST_GRID_LEFT_9: np.ndarray = np.ascontiguousarray(
    np.column_stack([
        np.where(
            np.isclose(_UNIT_GRID_9[:, 0], 0.5),
            0.62,
            np.where(np.isclose(_UNIT_GRID_9[:, 0], 1.0), 0.92, _UNIT_GRID_9[:, 0]),
        ),
        _UNIT_GRID_9[:, 1],
    ]),
    dtype=np.float64,
)
_DST_GRID_TOP_9: np.ndarray = np.ascontiguousarray(
    np.column_stack([_UNIT_GRID_9[:, 0], _UNIT_GRID_9[:, 1] * 0.92 + 0.04]),
    dtype=np.float64,
)


def _tps_apply_array(q: np.ndarray, src_ctrl: np.ndarray, W: np.ndarray) -> np.ndarray:
    res = tps_eval_native(q, src_ctrl, W)
    if res is not None:
        return res
    k = src_ctrl.shape[0]
    dx = q[:, 0:1] - src_ctrl[None, :, 0]
    dy = q[:, 1:2] - src_ctrl[None, :, 1]
    U = _tps_kernel(dx * dx + dy * dy)
    mapped = U @ W[:k]
    mapped += W[k] + q @ W[k + 1 :]
    return mapped


def tps_warp_points(
    pts: list[list[float]],
    src_ctrl: np.ndarray,
    dst_ctrl: np.ndarray,
    *,
    reg: float = 1e-4,
) -> list[list[float]]:
    """2D Thin-Plate Spline warp mapping normalized points via cached control cage."""
    if not pts or len(src_ctrl) < 3 or len(src_ctrl) != len(dst_ctrl):
        return pts
    src_c = np.ascontiguousarray(src_ctrl, dtype=np.float64)
    dst_c = np.ascontiguousarray(dst_ctrl, dtype=np.float64)
    W = _solve_tps_weights_cached(src_c.tobytes(), dst_c.tobytes(), src_c.shape[0], float(reg))
    q = np.asarray(pts, dtype=np.float64)
    mapped = _tps_apply_array(q, src_c, W)
    return np.round(mapped, 5).tolist()


def tps_warp_batch(
    strokes_pts: list[list[list[float]]],
    src_ctrl: np.ndarray,
    dst_ctrl: np.ndarray,
    *,
    reg: float = 1e-4,
) -> list[list[list[float]]]:
    """Warp all strokes of a component in a single vectorized TPS matrix multiplication."""
    if not strokes_pts or len(src_ctrl) < 3 or len(src_ctrl) != len(dst_ctrl):
        return strokes_pts
    lengths = [len(cl) for cl in strokes_pts]
    total = sum(lengths)
    if total == 0:
        return strokes_pts
    src_c = np.ascontiguousarray(src_ctrl, dtype=np.float64)
    dst_c = np.ascontiguousarray(dst_ctrl, dtype=np.float64)
    W = _solve_tps_weights_cached(src_c.tobytes(), dst_c.tobytes(), src_c.shape[0], float(reg))
    flat = np.empty((total, 2), dtype=np.float64)
    pos = 0
    for cl, ln in zip(strokes_pts, lengths):
        if ln > 0:
            flat[pos : pos + ln] = cl
            pos += ln
    mapped = np.round(_tps_apply_array(flat, src_c, W), 5).tolist()
    out: list[list[list[float]]] = []
    pos = 0
    for ln in lengths:
        out.append(mapped[pos : pos + ln])
        pos += ln
    return out


def adapt_component_cross_slot(
    template: dict[str, Any],
    *,
    target_slot_name: str,
) -> dict[str, Any]:
    """Apply deterministic calligraphic yielding rules + 9-point TPS cage warp for cross-slot transfer.

    Only warps normalized centerlines; stroke widths remain decoupled and conserved.
    """
    src_slot = str(template.get("component_slot_name") or "single").lower()
    tgt_slot = str(target_slot_name or "single").lower()
    if src_slot == tgt_slot:
        return template

    out = dict(template)
    radical = str(out.get("radical") or "")
    kinds = list(out.get("stroke_kinds") or [])
    cls_norm = [list(cl) for cl in (out.get("centerlines_norm") or [])]

    grid = _UNIT_GRID_9
    dst_grid = _UNIT_GRID_9

    if tgt_slot == "left":
        dst_grid = _DST_GRID_LEFT_9
        # Apply topological yielding rules
        heng_indices = [i for i, k in enumerate(kinds) if k == "heng"]
        bottom_heng = max(heng_indices, key=lambda i: max(p[1] for p in cls_norm[i])) if heng_indices else None
        for i, (k, cl) in enumerate(zip(kinds, cls_norm)):
            if k == "na" and (radical in LEFT_SLOT_NA_TO_DIAN_RADICALS or len(kinds) >= 3):
                # Compress right-falling na into compact yielding dian
                p0 = cl[0]
                p_end = cl[-1]
                dx = (p_end[0] - p0[0]) * 0.45
                dy = (p_end[1] - p0[1]) * 0.45
                cls_norm[i] = [
                    [round(p0[0] + dx * (t / max(1, len(cl) - 1)), 5), round(p0[1] + dy * (t / max(1, len(cl) - 1)), 5)]
                    for t in range(len(cl))
                ]
                kinds[i] = "dian"
            elif i == bottom_heng and radical in LEFT_SLOT_HENG_TO_TI_RADICALS:
                # Lift bottom horizontal into rising `ti` (+20 deg counterclockwise)
                p0 = cl[0]
                p_end = cl[-1]
                lift = 0.22 * max(0.15, abs(p_end[0] - p0[0]))
                n_pts = max(2, len(cl))
                cls_norm[i] = [
                    [
                        round(float(p[0]), 5),
                        round(max(0.02, float(p[1]) - lift * (t / (n_pts - 1))), 5),
                    ]
                    for t, p in enumerate(cl)
                ]
                kinds[i] = "ti"
    elif tgt_slot == "top":
        dst_grid = _DST_GRID_TOP_9

    warped_cls = cls_norm if dst_grid is grid else tps_warp_batch(cls_norm, grid, dst_grid)
    out["stroke_kinds"] = kinds
    out["centerlines_norm"] = warped_cls
    out["component_slot_name"] = tgt_slot
    out["_cross_slot_adapted"] = f"{src_slot}->{tgt_slot}"
    return out


def map_template_to_box(
    template: dict[str, Any],
    box: list[float],
    slot_index: int,
    width_mul: float = 1.0,
    *,
    target_slot_name: str | None = None,
    min_clearance_em: float = 18.0,
) -> list[dict[str, Any]]:
    """Place a normalized component template into the target bbox with radius conservation.

    Centerlines are warped to the target slot (with cross-slot TPS adaptation when requested),
    while stroke widths stay decoupled from the spatial Jacobian and are gently reduced only
    when adjacent parallel strokes would drop below ``min_clearance_em``.
    """
    tpl = (
        adapt_component_cross_slot(template, target_slot_name=target_slot_name)
        if target_slot_name
        else template
    )
    x0, y0, x1, y1 = [float(v) for v in box]
    bw, bh = max(8.0, x1 - x0), max(8.0, y1 - y0)
    span = max(bw, bh)
    widths_em_raw = list(tpl.get("widths_em") or [])
    widths_norm_raw = list(tpl.get("widths_norm") or [])
    # When a standalone-char template is shrunk into a component slot (e.g. 四 -> 驷 right),
    # conserve relative ink thickness rather than keeping the full-glyph em width, and
    # hard-cap thickness against the target box so fallback/template strokes cannot
    # collapse into solid bars or blobs.
    src_bbox = tpl.get("bbox_em")
    width_scale = 1.0
    if isinstance(src_bbox, (list, tuple)) and len(src_bbox) == 4:
        try:
            src_w = max(40.0, float(src_bbox[2]) - float(src_bbox[0]))
            src_h = max(40.0, float(src_bbox[3]) - float(src_bbox[1]))
            area_scale = math.sqrt((bw * bh) / max(1.0, src_w * src_h))
            axis_scale = min(bw / src_w, bh / src_h)
            width_scale = min(1.0, max(0.25, min(area_scale, max(axis_scale, 0.5 * area_scale))))
        except (TypeError, ValueError):
            width_scale = 1.0
    max_w_em = max(12.0, 0.18 * min(bw, bh))
    out: list[dict[str, Any]] = []
    for idx, (kind, cl) in enumerate(
        zip(
            tpl.get("stroke_kinds") or [],
            tpl.get("centerlines_norm") or [],
        )
    ):
        pts = [
            [
                round(min(1000.0, max(0.0, x0 + float(p[0]) * bw)), 2),
                round(min(1000.0, max(0.0, y0 + float(p[1]) * bh)), 2),
            ]
            for p in cl
        ]
        if len(pts) < 2:
            continue
        # Radius conservation: prefer original observed em width instead of scaling by box Jacobian
        raw_wem = widths_em_raw[idx] if idx < len(widths_em_raw) else None
        raw_wnorm = widths_norm_raw[idx] if idx < len(widths_norm_raw) else None
        if (
            raw_wem is not None
            and not isinstance(raw_wem, bool)
            and isinstance(raw_wem, (int, float))
            and math.isfinite(float(raw_wem))
            and float(raw_wem) > 0.0
        ):
            base_w = float(raw_wem) * width_scale * width_mul
        elif (
            raw_wnorm is not None
            and not isinstance(raw_wnorm, bool)
            and isinstance(raw_wnorm, (int, float))
            and math.isfinite(float(raw_wnorm))
            and float(raw_wnorm) > 0.0
        ):
            base_w = float(raw_wnorm) * span * width_mul
        else:
            base_w = 32.0 * width_mul
        w_em = max(8.0, min(180.0, max_w_em, base_w))
        out.append(
            {
                "index": idx + 1,
                "kind": str(kind),
                "slot": int(slot_index),
                "centerline_mean_em": pts,
                "centerline_std_em": 6.0,
                "width_mean_em": round(w_em, 2),
                "_template_char": tpl.get("char"),
                "_template_radical": tpl.get("radical"),
            }
        )

    # Anti-choking clearance guard: if parallel strokes in a tight slot would collide (< min_clearance_em),
    # scale widths down gently as a uniform ratio.
    if len(out) >= 2 and min_clearance_em > 0.0:
        min_center_dist = float("inf")
        max_pair_w = 0.0
        for i in range(len(out)):
            ci = out[i]["centerline_mean_em"]
            mi = ci[len(ci) // 2]
            for j in range(i + 1, len(out)):
                if out[i]["kind"] != out[j]["kind"]:
                    continue
                cj = out[j]["centerline_mean_em"]
                mj = cj[len(cj) // 2]
                d = math.hypot(mi[0] - mj[0], mi[1] - mj[1])
                if d > 4.0 and d < min_center_dist:
                    min_center_dist = d
                    max_pair_w = 0.5 * (out[i]["width_mean_em"] + out[j]["width_mean_em"])
        if math.isfinite(min_center_dist) and max_pair_w > 0.0:
            avail = min_center_dist - min_clearance_em
            if avail < max_pair_w:
                ratio = max(0.55, avail / max(1.0, max_pair_w))
                for item in out:
                    item["width_mean_em"] = round(max(8.0, item["width_mean_em"] * ratio), 2)
    return out
