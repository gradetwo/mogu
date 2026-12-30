"""Script-specific fallback geometry grammar for L1 skeletons and font fallbacks.

Canonical MakeMeAHanzi medians provide clean stroke topology (9,574 CJK glyphs)
but their *proportions* are Kai/regular-script.  Using raw canonical medians as
the last fallback for every script made Kai/Running/Cursive/Clerical/Seal
fallbacks converge to the same Kai skeleton.  The values below are measured from
the real L2 category style packs (``style_tokens.global.aspect_ratio``,
``zhonggong_ratio`` and per-kind widths); callers that have a style pack nearby
can pass a live profile derived from it via :func:`profile_from_style_pack`.
"""

from __future__ import annotations

import math
from typing import Any

# target bounds for ink bounding-box aspect (width / height)
SCRIPT_ASPECT_BOUNDS: dict[str, tuple[float, float]] = {
    "kai": (0.82, 1.24),
    "running": (0.70, 1.22),
    "cursive": (0.58, 1.04),
    "clerical": (1.10, 1.55),
    "seal": (0.62, 0.88),
    "shoujin": (0.74, 1.16),
}

# Median aspect ratios observed in os_v2/layer2_masters/*/style_pack.json.
# They are the target for final fallback synthesis (unseen / rejected glyphs).
SCRIPT_FALLBACK_PROFILES: dict[str, dict[str, Any]] = {
    "kai": {
        "script": "kai", "aspect_target": 1.028, "zhonggong": 0.409,
        "center_pull": 0.0, "width_scale": 0.92, "tip_floor": 0.72,
    },
    "running": {
        "script": "running", "aspect_target": 0.950, "zhonggong": 0.447,
        "center_pull": 0.03, "width_scale": 0.88, "tip_floor": 0.66,
    },
    "cursive": {
        "script": "cursive", "aspect_target": 0.780, "zhonggong": 0.393,
        "center_pull": 0.05, "width_scale": 0.84, "tip_floor": 0.60,
    },
    "clerical": {
        "script": "clerical", "aspect_target": 1.316, "zhonggong": 0.446,
        "center_pull": 0.0, "width_scale": 0.96, "tip_floor": 0.78,
    },
    "seal": {
        "script": "seal", "aspect_target": 0.687, "zhonggong": 0.513,
        "center_pull": 0.35, "width_scale": 0.86, "tip_floor": 0.88,
    },
    # Shoujin: measured from 1040 authentic Huizong records (qianziwen+nongfang):
    # ink bbox aspect median 0.943 (q10=0.774, q90=1.135); very thin thread body
    # (~26-31 UPM total) and sharp exposed/hidden terminals.
    "shoujin": {
        "script": "shoujin", "aspect_target": 0.943, "zhonggong": 0.42,
        "center_pull": 0.0, "width_scale": 0.46, "tip_floor": 0.42,
    },
}
SCRIPT_CENTER_WEIGHT: dict[str, float] = {
    s: float(p["center_pull"]) for s, p in SCRIPT_FALLBACK_PROFILES.items()
}
MIN_POINT = 40.0
MAX_POINT = 960.0


def _median(value: Any) -> float | None:
    if isinstance(value, dict):
        try:
            v = float(value.get("median"))
            return v if math.isfinite(v) else None
        except (TypeError, ValueError):
            return None
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def profile_from_style_pack(style_pack: dict[str, Any] | None, script: str | None) -> dict[str, Any]:
    """Derive a script fallback profile from a real L2 style pack when available."""
    sc = str(script or "kai").strip().lower()
    base = dict(SCRIPT_FALLBACK_PROFILES.get(sc, SCRIPT_FALLBACK_PROFILES["kai"]))
    tokens = (style_pack or {}).get("style_tokens") if isinstance(style_pack, dict) else None
    if not isinstance(tokens, dict):
        return base
    glob = tokens.get("global") if isinstance(tokens.get("global"), dict) else {}
    aspect = _median(glob.get("aspect_ratio"))
    if aspect and 0.45 <= aspect <= 1.9:
        base["aspect_target"] = round(aspect, 4)
    zg = _median(glob.get("zhonggong_ratio"))
    if zg and 0.15 <= zg <= 0.8:
        base["zhonggong"] = round(zg, 4)
        base["zhonggong_measured"] = True
    # Posture cage carries the master's global lean.  Only trust it when enough
    # real glyphs contributed and the angle is calligraphically plausible.
    cage = style_pack.get("posture_cage") if isinstance(style_pack, dict) else None
    if isinstance(cage, dict):
        try:
            tilt = float(cage.get("global_tilt_deg"))
            cage_n = int(cage.get("sample_count") or 0)
        except (TypeError, ValueError):
            tilt = None
            cage_n = 0
        if tilt is not None and math.isfinite(tilt) and abs(tilt) <= 12.0 and cage_n >= 3:
            base["tilt_deg"] = round(tilt, 3)
    # Use the measured thick/thin contrast to decide how strongly the fallback
    # narrows stroke tips (running/cursive are more tapered than Kai/Seal).
    kinds = tokens.get("by_stroke_kind") if isinstance(tokens.get("by_stroke_kind"), dict) else {}
    kind_aliases = {
        "wan": "zhe", "gou": "zhe", "heng_zhe": "zhe", "zhe_gou": "zhe",
        "heng_zhe_gou": "zhe", "shu_wan_gou": "zhe", "shu_gou": "zhe",
        "heng_gou": "zhe", "lian": "heng",
    }
    ratios = []
    widths = []
    seen_kinds: set[str] = set()
    for raw_kind, kind_tok in kinds.items():
        if not isinstance(kind_tok, dict):
            continue
        canonical_kind = kind_aliases.get(str(raw_kind).strip().lower(), str(raw_kind).strip().lower())
        if canonical_kind in seen_kinds:
            continue
        seen_kinds.add(canonical_kind)
        r = _median(kind_tok.get("thick_thin_ratio"))
        if r and 0.05 <= r <= 1.2:
            ratios.append(r)
        w = _median(kind_tok.get("width_mean_em"))
        if w and 8.0 <= w <= 220.0:
            widths.append(w)
    if ratios:
        mean_ratio = sum(ratios) / len(ratios)
        base["thick_thin_ratio"] = round(mean_ratio, 4)
        if sc in ("running", "cursive"):
            base["tip_floor"] = round(max(0.48, min(0.78, 0.42 + 0.9 * mean_ratio)), 4)
    if widths:
        base["mean_width_em"] = round(sum(widths) / len(widths), 2)
    return base


def _stroke_points(st: dict[str, Any]) -> list[list[float]]:
    pts = []
    for p in st.get("centerline_mean_em") or st.get("centerline_em") or st.get("centerline") or []:
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            pts.append([x, y])
    return pts


def _scale_width_fields(st: dict[str, Any], factor_w: float) -> None:
    for key in ("widths_em", "width_left_em", "width_right_em"):
        arr = st.get(key)
        if isinstance(arr, list) and arr:
            st[key] = [
                round(max(1.0, float(x) * factor_w), 2) if isinstance(x, (int, float)) else x
                for x in arr
            ]
    for key in ("width_mean_em", "width_em"):
        v = st.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            st[key] = round(max(1.0, float(v) * factor_w), 2)


def _zhonggong_ratio(points: list[tuple[float, float]]) -> float:
    if not points:
        return 0.0
    inside = sum(1 for x, y in points if 250.0 <= x <= 750.0 and 250.0 <= y <= 750.0)
    return inside / float(len(points))


def _center_compaction_gamma(
    points: list[tuple[float, float]],
    bbox: tuple[float, float, float, float],
    target: float,
) -> float | None:
    """Solve radial compaction gamma so central-zone point share matches target.

    x' = center + sign(dx) * half * (|dx|/half)^gamma keeps the bounding box
    extremes fixed while tightening (gamma > 1) or loosening (gamma < 1) the
    middle of the glyph, which is exactly what zhonggong_ratio measures.
    """
    if not points or len(points) < 4:
        return None
    x0, y0, x1, y1 = bbox
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    hw, hh = max(1.0, 0.5 * (x1 - x0)), max(1.0, 0.5 * (y1 - y0))

    def _warp(gamma: float) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for x, y in points:
            dx = (x - cx) / hw
            dy = (y - cy) / hh
            nx = cx + math.copysign(hw * (abs(dx) ** gamma), dx)
            ny = cy + math.copysign(hh * (abs(dy) ** gamma), dy)
            out.append((nx, ny))
        return out

    lo, hi = 0.75, 1.40
    r_lo = _zhonggong_ratio(_warp(lo))
    r_hi = _zhonggong_ratio(_warp(hi))
    if target >= r_hi:
        return hi
    if target <= r_lo:
        return lo
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        r_mid = _zhonggong_ratio(_warp(mid))
        if r_mid < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def apply_script_geometry_grammar(
    rec: dict[str, Any],
    *,
    profile: dict[str, Any] | None = None,
    force: bool = False,
    apply_script_width_scale: bool = True,
    apply_aspect_force: bool = True,
) -> dict[str, Any]:
    """Apply script-specific aspect/center geometry grammar in place and return ``rec``.

    ``force=True`` is used for final fallback synthesis: the glyph is scaled to the
    script's measured aspect target instead of merely clamping into bounds.
    Ordinary observed skeletons are left untouched unless they were replaced by the
    canonical-median scaffold (``evidence.canonical_medians`` present).
    """
    script = str(rec.get("script") or "").strip().lower()
    source = str(rec.get("source") or "").strip().lower()
    if script not in SCRIPT_ASPECT_BOUNDS:
        return rec
    ev = rec.get("evidence") if isinstance(rec.get("evidence"), dict) else {}
    has_canonical = isinstance(ev.get("canonical_medians"), dict)
    if not force and source not in ("assembled", "mixed") and not has_canonical:
        return rec
    prof = dict(SCRIPT_FALLBACK_PROFILES.get(script, {}))
    if isinstance(profile, dict):
        prof.update({k: v for k, v in profile.items() if v is not None})
    strokes = rec.get("strokes") or []
    xs: list[float] = []
    ys: list[float] = []
    for st in strokes:
        for x, y in _stroke_points(st):
            xs.append(x)
            ys.append(y)
    if len(xs) < 2 or len(strokes) < 2:
        return rec
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if (x1 - x0) < 40.0 or (y1 - y0) < 40.0:
        return rec
    w = max(1.0, x1 - x0)
    h = max(1.0, y1 - y0)
    aspect = w / h
    lo, hi = SCRIPT_ASPECT_BOUNDS[script]
    if force and apply_aspect_force:
        target_aspect = float(prof.get("aspect_target", aspect))
        target_aspect = max(lo, min(hi, target_aspect))
    elif force:
        # Character-specific L1 skeletons already carry natural proportions
        # (wide 地 / narrow 日): never force or clamp them to the master's
        # average aspect; only measured zhonggong/tilt priors may act.
        target_aspect = aspect
    else:
        target_aspect = min(hi, max(lo, aspect))
    aspect_changed = abs(target_aspect - aspect) >= 1e-3
    factor = max(0.55, min(1.70, target_aspect / aspect)) if aspect_changed else 1.0
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    cw = float(prof.get("center_pull", SCRIPT_CENTER_WEIGHT.get(script, 0.0)))
    factor_w = 1.0 + 0.35 * (factor - 1.0)

    def _aspect_point(x: float, y: float) -> tuple[float, float]:
        nx = cx + (x - cx) * factor
        if cw > 0:
            nx = nx + (500.0 - nx) * cw
        return nx, y

    for st in strokes:
        pts = _stroke_points(st)
        if not pts:
            continue
        key = (
            "centerline_mean_em"
            if "centerline_mean_em" in st
            else ("centerline_em" if "centerline_em" in st else "centerline")
        )
        new_pts = []
        for x, y in pts:
            if aspect_changed:
                nx, ny = _aspect_point(x, y)
                nx = max(MIN_POINT, min(MAX_POINT, nx))
                ny = max(MIN_POINT, min(MAX_POINT, ny))
            else:
                nx, ny = x, y
            new_pts.append([round(nx, 2), round(ny, 2)])
        st[key] = new_pts
        if aspect_changed:
            _scale_width_fields(st, factor_w)
    layout = rec.setdefault("layout", {})
    boxes = layout.get("component_boxes_em")
    if isinstance(boxes, list) and aspect_changed:
        new_boxes = []
        for b in boxes:
            if not isinstance(b, (list, tuple)) or len(b) < 4:
                continue
            try:
                bx0, by0, bx1, by1 = map(float, b[:4])
            except (TypeError, ValueError):
                new_boxes.append(b)
                continue
            nbx0 = cx + (bx0 - cx) * factor
            nbx1 = cx + (bx1 - cx) * factor
            if cw > 0:
                nbx0 = nbx0 + (500.0 - nbx0) * cw
                nbx1 = nbx1 + (500.0 - nbx1) * cw
            new_boxes.append([round(nbx0, 2), round(by0, 2), round(nbx1, 2), round(by1, 2)])
        layout["component_boxes_em"] = new_boxes

    # Master-measured zhonggong (central-zone mass) and posture lean.  These only
    # act on forced fallback synthesis with a live style-pack profile; category-wide
    # L1 building keeps static script defaults untouched.
    zg_before = zg_after = zg_target = zg_gamma = None
    tilt_deg = tilt_applied = None
    extra_changed = False
    if force and prof.get("zhonggong_measured"):
        try:
            zg_target = float(prof.get("zhonggong"))
        except (TypeError, ValueError):
            zg_target = None
        if zg_target is not None and 0.15 <= zg_target <= 0.85:
            cur_pts: list[tuple[float, float]] = []
            for st in strokes:
                for x, y in _stroke_points(st):
                    cur_pts.append((x, y))
            zg_before = _zhonggong_ratio(cur_pts)
            if abs(zg_target - zg_before) >= 0.04:
                xs2 = [p[0] for p in cur_pts]
                ys2 = [p[1] for p in cur_pts]
                bbox2 = (min(xs2), min(ys2), max(xs2), max(ys2))
                gamma = _center_compaction_gamma(cur_pts, bbox2, zg_target)
                if gamma is not None and abs(gamma - 1.0) >= 1e-3:
                    gamma = 1.0 + 0.75 * (gamma - 1.0)
                    zg_gamma = round(gamma, 4)
                    bx0, by0, bx1, by1 = bbox2
                    bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
                    bhw, bhh = max(1.0, 0.5 * (bx1 - bx0)), max(1.0, 0.5 * (by1 - by0))

                    def _zg_pt(x: float, y: float) -> tuple[float, float]:
                        dx = (x - bcx) / bhw
                        dy = (y - bcy) / bhh
                        nx = bcx + math.copysign(bhw * (abs(dx) ** gamma), dx)
                        ny = bcy + math.copysign(bhh * (abs(dy) ** gamma), dy)
                        return max(MIN_POINT, min(MAX_POINT, nx)), max(MIN_POINT, min(MAX_POINT, ny))

                    for st in strokes:
                        pts = _stroke_points(st)
                        if not pts:
                            continue
                        key = (
                            "centerline_mean_em"
                            if "centerline_mean_em" in st
                            else ("centerline_em" if "centerline_em" in st else "centerline")
                        )
                        st[key] = [[round(a, 2), round(b, 2)] for a, b in (_zg_pt(x, y) for x, y in pts)]
                    if isinstance(layout.get("component_boxes_em"), list):
                        nbs = []
                        for b in layout["component_boxes_em"]:
                            if not isinstance(b, (list, tuple)) or len(b) < 4:
                                continue
                            try:
                                bx0, by0, bx1, by1 = map(float, b[:4])
                            except (TypeError, ValueError):
                                nbs.append(b)
                                continue
                            corners = [_zg_pt(bx0, by0), _zg_pt(bx1, by0), _zg_pt(bx0, by1), _zg_pt(bx1, by1)]
                            nbs.append([
                                round(min(c[0] for c in corners), 2), round(min(c[1] for c in corners), 2),
                                round(max(c[0] for c in corners), 2), round(max(c[1] for c in corners), 2),
                            ])
                        layout["component_boxes_em"] = nbs
                    all_after = []
                    for st in strokes:
                        for x, y in _stroke_points(st):
                            all_after.append((x, y))
                    zg_after = _zhonggong_ratio(all_after)
                    extra_changed = True
    if force and prof.get("tilt_deg") is not None:
        try:
            tilt_deg = float(prof.get("tilt_deg"))
        except (TypeError, ValueError):
            tilt_deg = None
        if tilt_deg is not None and math.isfinite(tilt_deg) and 0.05 <= abs(tilt_deg) <= 12.0:
            tslope = math.tan(math.radians(tilt_deg))
            tx_ref = 0.5 * (cx + 500.0)

            def _tilt_pt(x: float, y: float) -> tuple[float, float]:
                ny = y + tslope * (x - tx_ref)
                return max(MIN_POINT, min(MAX_POINT, x)), max(MIN_POINT, min(MAX_POINT, ny))

            for st in strokes:
                pts = _stroke_points(st)
                if not pts:
                    continue
                key = (
                    "centerline_mean_em"
                    if "centerline_mean_em" in st
                    else ("centerline_em" if "centerline_em" in st else "centerline")
                )
                st[key] = [[round(a, 2), round(b, 2)] for a, b in (_tilt_pt(x, y) for x, y in pts)]
            if isinstance(layout.get("component_boxes_em"), list):
                nbs = []
                for b in layout["component_boxes_em"]:
                    if not isinstance(b, (list, tuple)) or len(b) < 4:
                        continue
                    try:
                        bx0, by0, bx1, by1 = map(float, b[:4])
                    except (TypeError, ValueError):
                        nbs.append(b)
                        continue
                    corners = [_tilt_pt(bx0, by0), _tilt_pt(bx1, by0), _tilt_pt(bx0, by1), _tilt_pt(bx1, by1)]
                    nbs.append([
                        round(min(c[0] for c in corners), 2), round(min(c[1] for c in corners), 2),
                        round(max(c[0] for c in corners), 2), round(max(c[1] for c in corners), 2),
                    ])
                layout["component_boxes_em"] = nbs
            tilt_applied = round(tilt_deg, 3)
            extra_changed = True
    if not (aspect_changed or extra_changed):
        return rec
    if script == "shoujin" and force and apply_script_width_scale:
        # canonical MakeMeAHanzi skeletons carry ~70 UPM Kai weights; Shoujin's
        # measured thread body is ~26-31 UPM.  Scale widths only for the final
        # forced canonical fallback.  Already Shoujin-weighted raw L1 skeletons
        # must keep their measured body weight (the brush prior consumes it).
        for st in strokes:
            _scale_width_fields(st, float(prof.get("width_scale", 0.46)))
    if not isinstance(rec.get("evidence"), dict):
        rec["evidence"] = {}
    rec["evidence"]["script_grammar"] = {
        "script": script,
        "aspect_before": round(aspect, 4),
        "aspect_after": round(target_aspect, 4) if aspect_changed else round(aspect, 4),
        "x_scale": round(factor, 4),
        "center_pull": cw,
        "forced": bool(force),
        **({"zhonggong_target": round(zg_target, 4), "zhonggong_before": round(zg_before, 4),
            "zhonggong_after": round(zg_after if zg_after is not None else zg_before, 4),
            "zhonggong_gamma": zg_gamma} if zg_before is not None else {}),
        **({"tilt_deg": tilt_applied} if tilt_applied is not None else {}),
    }
    return rec
    # Scale around bbox center; seal also pulls the whole glyph mildly toward the em center.
    factor = target_aspect / aspect
    factor = max(0.55, min(1.70, factor))
    cx = 0.5 * (x0 + x1)
    cw = float(prof.get("center_pull", SCRIPT_CENTER_WEIGHT.get(script, 0.0)))
    factor_w = 1.0 + 0.35 * (factor - 1.0)
    for st in strokes:
        pts = _stroke_points(st)
        if not pts:
            continue
        key = (
            "centerline_mean_em"
            if "centerline_mean_em" in st
            else ("centerline_em" if "centerline_em" in st else "centerline")
        )
        new_pts = []
        for x, y in pts:
            nx = cx + (x - cx) * factor
            if cw > 0:
                nx = nx + (500.0 - nx) * cw
            nx = max(MIN_POINT, min(MAX_POINT, nx))
            new_pts.append([round(nx, 2), round(max(MIN_POINT, min(MAX_POINT, y)), 2)])
        st[key] = new_pts
        _scale_width_fields(st, factor_w)
    layout = rec.setdefault("layout", {})
    boxes = layout.get("component_boxes_em")
    if isinstance(boxes, list):
        new_boxes = []
        for b in boxes:
            if not isinstance(b, (list, tuple)) or len(b) < 4:
                continue
            try:
                bx0, by0, bx1, by1 = map(float, b[:4])
            except (TypeError, ValueError):
                new_boxes.append(b)
                continue
            nbx0 = cx + (bx0 - cx) * factor
            nbx1 = cx + (bx1 - cx) * factor
            if cw > 0:
                nbx0 = nbx0 + (500.0 - nbx0) * cw
                nbx1 = nbx1 + (500.0 - nbx1) * cw
            new_boxes.append([round(nbx0, 2), round(by0, 2), round(nbx1, 2), round(by1, 2)])
        layout["component_boxes_em"] = new_boxes
    if script == "shoujin" and force and apply_script_width_scale:
        # canonical MakeMeAHanzi skeletons carry ~70 UPM Kai weights; Shoujin's
        # measured thread body is ~26-31 UPM.  Scale widths only for the final
        # forced canonical fallback.  Already Shoujin-weighted raw L1 skeletons
        # must keep their measured body weight (the brush prior consumes it).
        for st in strokes:
            _scale_width_fields(st, float(prof.get("width_scale", 0.46)))
    if not isinstance(rec.get("evidence"), dict):
        rec["evidence"] = {}
    rec["evidence"]["script_grammar"] = {
        "script": script,
        "aspect_before": round(aspect, 4),
        "aspect_after": round(target_aspect, 4),
        "x_scale": round(factor, 4),
        "center_pull": cw,
        "forced": bool(force),
    }
    return rec
