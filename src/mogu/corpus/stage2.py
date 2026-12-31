"""Corpus Stage 2 — script-specific prior optimisation over Stage 1 stroke keypoints.

Stage 1 produces undirected geometric skeleton spines (Hough segments).  Stage 2
turns them into writing-direction aware, script-routed strokes:

* **Direction normalisation (all scripts)**: horizontals left->right, verticals
  top->bottom, pie top-right->bottom-left, na top-left->bottom-right, ti
  bottom-left->top-right; dian prefers downward.  When endpoints are reversed
  the body/pressure samples are reversed too and r_left/r_right are swapped.
* **Orthodox H/V axis stabilisation (kai / clerical / seal only)**: straight
  horizontal/vertical spines are gently pulled toward the glyph-level robust
  axis median (or a tiny script prior when a glyph has a single candidate),
  with bounded correction.  This damps angle jitter while keeping natural
  kangjian tilt and seal curvature; no flattening to a hard 0/90 degree grid.
* **Adaptive preservation (running / cursive / unknown)**: direction is
  canonicalised, geometry and ligatures/arcs are left untouched.  Unknown
  script rows never receive orthodox H/V priors (no fabricated script).
* Stage 2 never invents stroke-order or turn points; ``turn_pts`` stays ``[]``
  and ``reversed_strokes_count`` is reset to zero after direction repair.
"""

from __future__ import annotations

from mogu.parallel import resolve_workers
import concurrent.futures
import json
import math

import numpy as np
import os
import sqlite3
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from mogu.store.db import connect, init_db
from mogu.corpus.stroke_geometry import simplify_and_fit_em

SCHEMA_VERSION = "mogu-corpus-stage2/1.0"
CANONICAL_SCRIPT_5 = ("kai", "running", "cursive", "clerical", "seal")
ORTHODOX_SCRIPTS = ("kai", "clerical", "seal")
ADAPTIVE_SCRIPTS = ("running", "cursive")

# Target orientation in image coordinates (x right, y down), degrees.
TARGET_ANGLE_DEG = {
    "heng": 0.0,
    "shu": 90.0,
    "pie": 135.0,
    "na": 45.0,
    "ti": -35.0,
}
# Small fallback axis priors only for orthodox glyphs with a single H/V spine.
AXIS_PRIOR_DEG = {
    "kai": {"heng": -3.5, "shu": 90.0},
    "clerical": {"heng": -1.5, "shu": 90.0},
    "seal": {"heng": 0.0, "shu": 90.0},
}
AXIS_CLASSES = ("heng", "shu")
MIN_AXIS_CHORD = 70.0
MAX_AXIS_DELTA = 25.0
MAX_AXIS_ARC_RATIO = 1.15


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _round1(v: float) -> float:
    return round(float(v), 1)


def _round3(v: float) -> float:
    return round(float(v), 3)


def canonical_script(script: str | None) -> str:
    s = (script or "").strip().lower()
    return s if s in CANONICAL_SCRIPT_5 else "unknown"


def _ang_diff(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def _stroke_points(stroke: dict[str, Any]) -> list[list[float]]:
    pts: list[list[float]] = []
    if stroke.get("entry_pt"):
        pts.append([float(stroke["entry_pt"][0]), float(stroke["entry_pt"][1])])
    for p in stroke.get("body_samples") or []:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            pts.append([float(p[0]), float(p[1])])
    if stroke.get("exit_pt"):
        pts.append([float(stroke["exit_pt"][0]), float(stroke["exit_pt"][1])])
    return pts


def _chord_and_angle(pts: list[list[float]]) -> tuple[float, float, float, float]:
    if len(pts) < 2:
        return 0.0, 0.0, 0.0, 0.0
    dx = pts[-1][0] - pts[0][0]
    dy = pts[-1][1] - pts[0][1]
    chord = math.hypot(dx, dy)
    ang = math.degrees(math.atan2(dy, dx)) if chord > 1e-6 else 0.0
    return dx, dy, chord, ang


_EXIT_TO_ENTRY_STYLE = {
    "chufeng": "lufeng",
    "chuilu": "lufeng",
    "xuanzhen": "lufeng",
    "huifeng": "cangfeng",
    "yanwei": "lufeng",
    "zhuan_round": "cangfeng",
}
_ENTRY_TO_EXIT_STYLE = {
    "lufeng": "chufeng",
    "cangfeng": "huifeng",
    "cantou": "huifeng",
    "zhufeng": "huifeng",
    "xuanzhen": "xuanzhen",
    "chuilu": "chufeng",
}


def _map_reversed_style(label: Any, *, to_entry: bool) -> Any:
    """Translate a terminal style label into the opposite endpoint's vocabulary.

    Entry and exit labels were previously swapped verbatim (e.g. an old exit
    ``huifeng`` became ``entry_style='huifeng'``), polluting Stage 2/3 style-token
    distributions with cross-domain labels and masking the dominant real entry
    style.  Keep valid labels in the destination domain and map the rest to the
    closest physical equivalent so downstream font/style-fit consumers receive a
    clean, well-defined terminal vocabulary.
    """
    raw = str(label or "").strip().lower()
    if not raw:
        return label
    entry_valid = {"lufeng", "cangfeng", "cantou", "zhufeng", "xuanzhen", "chuilu"}
    exit_valid = {"chufeng", "huifeng", "chuilu", "xuanzhen", "yanwei", "zhuan_round", "dunbi"}
    if to_entry:
        if raw in entry_valid:
            return raw
        return _EXIT_TO_ENTRY_STYLE.get(raw, raw)
    if raw in exit_valid:
        return raw
    return _ENTRY_TO_EXIT_STYLE.get(raw, raw)


def _mirror_reversed_micro(micro: Any) -> Any:
    """Mirror left/right geometry of a TipMicroContourIr when travel direction flips.

    Reversing a stroke negates the local left normal, so an apex offset or chisel
    cut angle on the old left side must move to the new right side (sign flip) and
    the asymmetric shoulder bulges swap.  Swapping the entry/exit dicts alone left
    these scalar fields attached to the wrong side of every reversed Stage 2 stroke.
    """
    if not isinstance(micro, dict):
        return micro
    out = dict(micro)
    for key in ("apex_lateral_offset", "cut_angle_deg"):
        val = out.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            out[key] = -float(val)
    for lk, rk in (("shoulder_bulge_left", "shoulder_bulge_right"),
                   ("left_shoulder_bulge", "right_shoulder_bulge")):
        if lk in out or rk in out:
            lv, rv = out.get(lk), out.get(rk)
            if lv is not None:
                out[rk] = lv
            else:
                out.pop(rk, None)
            if rv is not None:
                out[lk] = rv
            else:
                out.pop(lk, None)
    return out


def _reverse_stroke(stroke: dict[str, Any]) -> dict[str, Any]:
    out = dict(stroke)
    entry = stroke.get("entry_pt")
    exitp = stroke.get("exit_pt")
    if entry is not None and exitp is not None:
        out["entry_pt"] = list(exitp)
        out["exit_pt"] = list(entry)
    body = stroke.get("body_samples") or []
    out["body_samples"] = [list(p) for p in reversed(body)]
    env = stroke.get("pressure_envelope") or []
    out["pressure_envelope"] = list(reversed(env))
    for prof_key in (
        "dryness_profile", "pressure_profile", "speed_profile",
        "nib_flatness_profile", "nib_angle_profile", "dryness_envelope", "speed_envelope",
    ):
        prof = stroke.get(prof_key)
        if isinstance(prof, list):
            out[prof_key] = list(reversed(prof))
    if "entry_width_ratio" in out or "exit_width_ratio" in out:
        out["entry_width_ratio"], out["exit_width_ratio"] = (
            out.get("exit_width_ratio"), out.get("entry_width_ratio")
        )
    for face_key in ("face_asymmetry", "face_ink_asymmetry", "face_width_asymmetry"):
        fv = out.get(face_key)
        if isinstance(fv, (int, float)) and not isinstance(fv, bool):
            out[face_key] = -float(fv)
    bfp = out.get("brush_face_profile")
    if isinstance(bfp, list):
        out["brush_face_profile"] = [
            -float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
            for v in reversed(bfp)
        ]
    rl = stroke.get("r_left_mean")
    rr = stroke.get("r_right_mean")
    if rl is not None or rr is not None:
        out["r_left_mean"] = rr if rr is not None else rl
        out["r_right_mean"] = rl if rl is not None else rr
    # Keep the simplified/Bezier fields consistent with stroke direction.
    if isinstance(out.get("turn_pts"), list):
        out["turn_pts"] = [list(p) for p in reversed(out["turn_pts"])]
    if isinstance(out.get("centerline_simplified"), list):
        out["centerline_simplified"] = [list(p) for p in reversed(out["centerline_simplified"])]
    # bridge._stroke_ir prefers centerline_fine; keep it in sync with the reversed direction.
    if isinstance(out.get("centerline_fine"), list):
        out["centerline_fine"] = [list(p) for p in reversed(out["centerline_fine"])]
    if isinstance(out.get("width_samples_em"), list):
        out["width_samples_em"] = list(reversed(out["width_samples_em"]))
    if isinstance(out.get("widths_em"), list):
        out["widths_em"] = list(reversed(out["widths_em"]))
    # Reversing travel direction flips the local normal by 180 degrees, so the ink
    # previously measured on the left is now on the right: swap left/right widths.
    wl = out.get("width_left_samples_em")
    wr = out.get("width_right_samples_em")
    if isinstance(wl, list) and isinstance(wr, list):
        out["width_left_samples_em"] = list(reversed(wr))
        out["width_right_samples_em"] = list(reversed(wl))
    elif isinstance(wl, list):
        out["width_left_samples_em"] = list(reversed(wl))
    elif isinstance(wr, list):
        out["width_right_samples_em"] = list(reversed(wr))
    bez = out.get("centerline_bezier")
    if isinstance(bez, list) and bez:
        rev_bez = []
        for seg in reversed(bez):
            if not isinstance(seg, dict):
                continue
            rev_bez.append({
                "p0": list(seg.get("p1") or []),
                "c1": list(seg.get("c2") or []),
                "c2": list(seg.get("c1") or []),
                "p1": list(seg.get("p0") or []),
            })
        out["centerline_bezier"] = rev_bez
    # 2.1 micro-contour fields are direction-dependent too: swap entry/exit styles and
    # tips, and mirror corner_pivots' arc-length positions (s_norm -> 1 - s_norm).
    old_entry_style = out.get("entry_style")
    old_exit_style = out.get("exit_style")
    if old_entry_style is not None or old_exit_style is not None:
        if old_exit_style is not None:
            out["entry_style"] = _map_reversed_style(old_exit_style, to_entry=True)
        else:
            out.pop("entry_style", None)
        if old_entry_style is not None:
            out["exit_style"] = _map_reversed_style(old_entry_style, to_entry=False)
        else:
            out.pop("exit_style", None)
    tips = out.get("tips")
    if isinstance(tips, dict):
        rev_tips = dict(tips)
        for a, b in (("entry_micro", "exit_micro"), ("entry", "exit")):
            if a in tips and b in tips:
                rev_tips[a], rev_tips[b] = tips.get(b), tips.get(a)
            elif a in tips:
                rev_tips[b] = rev_tips.pop(a)
            elif b in tips:
                rev_tips[a] = rev_tips.pop(b)
        for key in ("entry_micro", "exit_micro"):
            if key in rev_tips:
                rev_tips[key] = _mirror_reversed_micro(rev_tips.get(key))
        for key, to_entry in (("entry", True), ("exit", False)):
            sub = rev_tips.get(key)
            if isinstance(sub, dict):
                sub2 = _mirror_reversed_micro(sub) if key in ("entry", "exit") and (
                    "entry_micro" in sub or "exit_micro" in sub
                ) else dict(sub)
                if sub.get("style") is not None:
                    sub2["style"] = _map_reversed_style(sub.get("style"), to_entry=to_entry)
                # Nested micro contours attached to a tip entry/exit must mirror too.
                for mk in ("entry_micro", "exit_micro"):
                    if mk in sub2 and mk not in rev_tips:
                        sub2[mk] = _mirror_reversed_micro(sub2.get(mk))
                rev_tips[key] = sub2
        out["tips"] = rev_tips
    for top_key in ("entry_micro", "exit_micro"):
        if top_key in out:
            out[top_key] = _mirror_reversed_micro(out.get(top_key))
    pivots = out.get("corner_pivots")
    if isinstance(pivots, list) and pivots:
        rev_pivots = []
        for pv in pivots:
            if not isinstance(pv, dict):
                rev_pivots.append(pv)
                continue
            pv2 = dict(pv)
            sn = pv2.get("s_norm")
            if isinstance(sn, (int, float)):
                pv2["s_norm"] = round(max(0.0, min(1.0, 1.0 - float(sn))), 4)
            rev_pivots.append(pv2)
        out["corner_pivots"] = rev_pivots
    return out


def canonicalize_stroke_direction(stroke: dict[str, Any]) -> tuple[dict[str, Any], bool, dict[str, Any]]:
    """Orient one stroke into the conventional writing direction when unambiguous."""
    out = dict(stroke)
    pts = _stroke_points(out)
    if len(pts) < 2:
        return out, False, {"direction_changed": False}
    dx, dy, chord, ang = _chord_and_angle(pts)
    if chord < 1e-6:
        return out, False, {"direction_changed": False}
    scls = str(out.get("stroke_class") or "complex")
    reverse = False
    if scls in TARGET_ANGLE_DEG:
        target = TARGET_ANGLE_DEG[scls]
        d_fwd = abs(_ang_diff(ang, target))
        d_rev = abs(_ang_diff(ang + 180.0, target))
        reverse = d_rev + 1e-6 < d_fwd
    elif scls == "dian":
        # A dot normally travels downward; for near-horizontal dots prefer rightward.
        if dy < -max(4.0, 0.08 * chord):
            reverse = True
        elif abs(dy) <= max(4.0, 0.08 * chord) and dx < 0.0:
            reverse = True
    if reverse:
        out = _reverse_stroke(out)
        pts = _stroke_points(out)
        dx, dy, chord, ang = _chord_and_angle(pts)
    out["entry_pt"] = [_round1(pts[0][0]), _round1(pts[0][1])] if pts else out.get("entry_pt")
    out["exit_pt"] = [_round1(pts[-1][0]), _round1(pts[-1][1])] if pts else out.get("exit_pt")
    out["body_samples"] = [[_round1(p[0]), _round1(p[1])] for p in pts[1:-1]]
    out["chord_angle_deg"] = round(ang, 2)
    out["stage2_direction_normalized"] = True
    out["stage2_reversed"] = bool(reverse)
    return out, reverse, {"direction_changed": reverse, "chord": round(chord, 2), "angle_deg": round(ang, 2)}


def _rotate_xy(points: list[list[float]], cx: float, cy: float, delta_deg: float) -> list[list[float]]:
    if not points or abs(delta_deg) < 1e-6:
        return [list(p) for p in points]
    rad = math.radians(delta_deg)
    c, sn = math.cos(rad), math.sin(rad)
    out = []
    for p in points:
        vx, vy = float(p[0]) - cx, float(p[1]) - cy
        out.append([cx + vx * c - vy * sn, cy + vx * sn + vy * c])
    return out


def _apply_axis_rotation(stroke: dict[str, Any], delta_deg: float) -> dict[str, Any]:
    out = dict(stroke)
    pts = _stroke_points(out)
    n_pts = len(pts)
    if n_pts < 2:
        return out
    cx = sum(p[0] for p in pts) / n_pts
    cy = sum(p[1] for p in pts) / n_pts
    rad = math.radians(delta_deg)
    c, sn = math.cos(rad), math.sin(rad)
    do_rot = abs(delta_deg) >= 1e-6

    def _rot_list_r1(arr: list[list[float]]) -> list[list[float]]:
        if not arr:
            return []
        if not do_rot:
            return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in arr]
        res = []
        for p in arr:
            vx = float(p[0]) - cx
            vy = float(p[1]) - cy
            res.append([round(cx + vx * c - vy * sn, 1), round(cy + vx * sn + vy * c, 1)])
        return res

    rpts = _rotate_xy(pts, cx, cy, delta_deg)
    out["entry_pt"] = [round(rpts[0][0], 1), round(rpts[0][1], 1)]
    out["body_samples"] = [[round(p[0], 1), round(p[1], 1)] for p in rpts[1:-1]]
    out["exit_pt"] = [round(rpts[-1][0], 1), round(rpts[-1][1], 1)]
    _, _, chord, ang = _chord_and_angle(rpts)
    out["chord_angle_deg"] = round(ang, 2)
    out["stage2_axis_correction_deg"] = round(delta_deg, 2)
    raw_nib = out.get("nib_angle_deg")
    if do_rot and not isinstance(raw_nib, bool) and isinstance(raw_nib, (int, float)) and math.isfinite(float(raw_nib)):
        rot_nib = ((float(raw_nib) + delta_deg + 90.0) % 180.0) - 90.0
        out["nib_angle_deg"] = round(rot_nib, 2)
    if isinstance(out.get("centerline_simplified"), list):
        out["centerline_simplified"] = _rot_list_r1(out["centerline_simplified"])
    # bridge._stroke_ir prefers centerline_fine; rotate it with the same pivot/angle.
    if isinstance(out.get("centerline_fine"), list):
        out["centerline_fine"] = _rot_list_r1(out["centerline_fine"])
    if isinstance(out.get("turn_pts"), list):
        out["turn_pts"] = _rot_list_r1(out["turn_pts"])
    bez = out.get("centerline_bezier")
    if isinstance(bez, list):
        new_bez = []
        for seg in bez:
            if not isinstance(seg, dict):
                continue
            ns = dict(seg)
            for key in ("p0", "c1", "c2", "p1"):
                pt_v = seg.get(key)
                if isinstance(pt_v, list) and len(pt_v) >= 2:
                    if do_rot:
                        vx = float(pt_v[0]) - cx
                        vy = float(pt_v[1]) - cy
                        ns[key] = [round(cx + vx * c - vy * sn, 1), round(cy + vx * sn + vy * c, 1)]
                    else:
                        ns[key] = [round(float(pt_v[0]), 1), round(float(pt_v[1]), 1)]
            new_bez.append(ns)
        out["centerline_bezier"] = new_bez
    # corner_pivots.outer_ridge_offset_em is a world-space offset vector, so it must
    # rotate with the stroke; leaving it unrotated shifts the ridge to the wrong side.
    pivots = out.get("corner_pivots")
    if isinstance(pivots, list) and pivots and abs(delta_deg) > 1e-9:
        rot_pivots = []
        for pv in pivots:
            if not isinstance(pv, dict):
                rot_pivots.append(pv)
                continue
            pv2 = dict(pv)
            ridge = pv2.get("outer_ridge_offset_em")
            if isinstance(ridge, (list, tuple)) and len(ridge) >= 2:
                rx, ry = float(ridge[0]), float(ridge[1])
                pv2["outer_ridge_offset_em"] = [
                    round(rx * c - ry * sn, 2),
                    round(rx * sn + ry * c, 2),
                ]
            rot_pivots.append(pv2)
        out["corner_pivots"] = rot_pivots
    return out


def _refit_stroke_geometry(
    stroke: dict[str, Any],
    script: str | None,
    *,
    update_samples: bool,
) -> dict[str, Any]:
    """Recompute simplified centreline + cubic Béziers after orientation/axis changes."""
    out = dict(stroke)
    fine = out.get("centerline_fine")
    if isinstance(fine, list) and len(fine) >= 2 and all(isinstance(p, (list, tuple)) and len(p) >= 2 for p in fine):
        pts = [(float(p[0]), float(p[1])) for p in fine]
    else:
        pts = _stroke_points(out)
    if len(pts) < 2:
        return out
    eff = canonical_script(script)
    rdp_eps = {"kai": 10.0, "clerical": 10.0, "seal": 10.0, "running": 11.0, "cursive": 12.0}.get(eff, 10.0)
    bez_err = {"kai": 16.0, "clerical": 16.0, "seal": 16.0, "running": 18.0, "cursive": 20.0}.get(eff, 16.0)
    fit = simplify_and_fit_em(
        [(float(p[0]), float(p[1])) for p in pts],
        rdp_epsilon_em=rdp_eps,
        bezier_error_em=bez_err,
    )
    simp = fit.get("points") or []
    out["centerline_simplified"] = simp
    out["centerline_bezier"] = fit.get("bezier") or []
    out["centerline_fit"] = fit.get("fit") or {}
    out["turn_pts"] = fit.get("turn_pts") or []
    if update_samples and len(simp) >= 2:
        out["entry_pt"] = [round(float(simp[0][0]), 1), round(float(simp[0][1]), 1)]
        out["exit_pt"] = [round(float(simp[-1][0]), 1), round(float(simp[-1][1]), 1)]
        out["body_samples"] = [
            [round(float(q[0]), 1), round(float(q[1]), 1)] for q in simp[1:-1]
        ]
        target_n = len(simp)
        for _arr_key in ("width_samples_em", "pressure_envelope"):
            _orig = out.get(_arr_key)
            if isinstance(_orig, list) and len(_orig) >= 2 and len(_orig) != target_n:
                _xs = np.linspace(0.0, 1.0, len(_orig))
                _xq = np.linspace(0.0, 1.0, target_n)
                out[_arr_key] = [round(float(v), 3) for v in np.interp(_xq, _xs, np.asarray(_orig, dtype=np.float64)).tolist()]
        _, _, chord, ang = _chord_and_angle(simp)
        if chord > 1e-6:
            out["chord_angle_deg"] = round(ang, 2)
    return out


def _axis_jitter(angles: list[float]) -> float:
    if len(angles) < 2:
        return 0.0
    # Robust median axis; wrap-safe because H/V candidates are within a narrow sector.
    s = sorted(angles)
    med = s[len(s) // 2] if len(s) % 2 else 0.5 * (s[len(s) // 2 - 1] + s[len(s) // 2])
    return round(math.sqrt(sum((a - med) ** 2 for a in angles) / len(angles)), 3)


def _recompute_kangjian(strokes: list[dict[str, Any]]) -> tuple[float, bool]:
    long_angles: list[float] = []
    short_angles: list[float] = []
    has_heng = False
    for st in strokes:
        if st.get("stroke_class") != "heng":
            continue
        has_heng = True
        pts = _stroke_points(st)
        _, _, chord, ang = _chord_and_angle(pts)
        if ang > 90.0:
            ang -= 180.0
        elif ang < -90.0:
            ang += 180.0
        if chord >= 110.0:
            long_angles.append(ang)
        elif chord >= 60.0:
            short_angles.append(ang)
    vals = long_angles or short_angles
    if not vals:
        return 0.0, has_heng
    vals = sorted(vals)
    med = vals[len(vals) // 2] if len(vals) % 2 else 0.5 * (vals[len(vals) // 2 - 1] + vals[len(vals) // 2])
    return round(med, 2), has_heng


def optimize_stage1_features(
    char: str,
    script: str | None,
    structural: dict[str, Any] | None,
    style: dict[str, Any] | None,
    strokes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Apply Stage 2 script-specific priors to one glyph's Stage 1 features."""
    eff = canonical_script(script)
    is_orthodox = eff in ORTHODOX_SCRIPTS
    if is_orthodox:
        rule_mode = "orthodox_hv_prior"
    elif eff in ADAPTIVE_SCRIPTS:
        rule_mode = "running_cursive_adaptive"
    else:
        rule_mode = "unknown_adaptive"

    working: list[dict[str, Any]] = []
    changed_flags: list[bool] = []
    direction_fixes = 0
    for st in strokes:
        if not isinstance(st, dict):
            continue
        oriented, rev, _log = canonicalize_stroke_direction(st)
        direction_fixes += int(rev)
        working.append(oriented)
        changed_flags.append(bool(rev))

    axis_adjusted = 0
    axis_candidates = 0
    jitter_before = 0.0
    jitter_after = 0.0

    if working:
        # Orthodox scripts follow a strict horizontal/vertical prior; running/cursive
        # (and unknown) scripts use a gentler adaptive correction toward the glyph's
        # own median axis so their natural slant is reduced without being flattened.
        prior = AXIS_PRIOR_DEG.get(eff, {"heng": 0.0, "shu": 90.0})
        is_adaptive = not is_orthodox
        heng_tol = 35.0 if is_adaptive else 28.0
        shu_tol = 28.0 if is_adaptive else 18.0
        arc_cap = 1.45 if is_adaptive else MAX_AXIS_ARC_RATIO
        delta_cap = 14.0 if is_adaptive else MAX_AXIS_DELTA
        for cls in AXIS_CLASSES:
            idxs: list[int] = []
            angles: list[float] = []
            for i, st in enumerate(working):
                if st.get("stroke_class") != cls:
                    continue
                pts = _stroke_points(st)
                _, _, chord, ang = _chord_and_angle(pts)
                arc = float(st.get("arc_chord_ratio") or 1.0)
                if chord < MIN_AXIS_CHORD or arc > arc_cap:
                    continue
                if cls == "heng" and abs(ang) > heng_tol:
                    continue
                if cls == "shu" and abs(_ang_diff(ang, 90.0)) > shu_tol:
                    continue
                idxs.append(i)
                angles.append(ang)
            if not idxs:
                continue
            axis_candidates += len(idxs)
            jitter_before += _axis_jitter(angles)
            sorted_a = sorted(angles)
            if len(sorted_a) >= 2:
                med = sorted_a[len(sorted_a) // 2] if len(sorted_a) % 2 else 0.5 * (
                    sorted_a[len(sorted_a) // 2 - 1] + sorted_a[len(sorted_a) // 2]
                )
                target = med
            else:
                target = prior[cls]
            for i, ang in zip(idxs, angles):
                delta = _ang_diff(target, ang)
                if abs(delta) > delta_cap:
                    continue
                if is_adaptive:
                    if len(idxs) >= 2:
                        factor = 0.12 if abs(delta) <= 10.0 else 0.20
                        max_adj = 4.0
                    else:
                        factor = 0.06
                        max_adj = 1.5
                elif len(idxs) >= 2:
                    factor = 0.22 if abs(delta) <= 10.0 else 0.35
                    max_adj = 6.0
                else:
                    factor = 0.10
                    max_adj = 2.0
                adj = max(-max_adj, min(max_adj, delta * factor))
                if abs(adj) < 0.2:
                    continue
                working[i] = _apply_axis_rotation(working[i], adj)
                changed_flags[i] = True
                axis_adjusted += 1
            after_angles = []
            for i in idxs:
                _, _, _, ang2 = _chord_and_angle(_stroke_points(working[i]))
                after_angles.append(ang2)
            jitter_after += _axis_jitter(after_angles)

    # Re-simplify and re-fit geometry after orientation/axis changes.  Legacy strokes
    # that already carry simplified geometry are always refreshed; untouched adaptive
    # legacy samples keep their original dense samples for backward compatibility.
    beziers_fitted = 0
    cubic_segments = 0
    points_in = 0
    points_out = 0
    for i, st in enumerate(working):
        points_in += len(_stroke_points(st))
        has_fit = bool(st.get("centerline_fit") and st.get("centerline_simplified") and st.get("centerline_bezier"))
        if changed_flags[i] or not has_fit:
            update_samples = bool(changed_flags[i] or st.get("centerline_fit") or st.get("centerline_simplified"))
            st = _refit_stroke_geometry(st, eff, update_samples=update_samples)
        if st.get("centerline_bezier"):
            beziers_fitted += 1
            cubic_segments += len(st["centerline_bezier"])
        points_out += len(st.get("centerline_simplified") or [])
        st["stroke_idx"] = i
        working[i] = st

    new_kang, has_heng = _recompute_kangjian(working)
    new_style = dict(style or {})
    wobble_before = float(new_style.get("wobble_rms_px") or 0.0)
    # Straight Stage-1 spines have no high-frequency sub-segment wobble; axis rotation
    # preserves stroke geometry, so the geometric wobble value is unchanged and reported
    # honestly as before == after. The useful improvement is in axis_jitter_*.
    wobble_after = wobble_before
    log = {
        "schema_version": SCHEMA_VERSION,
        "rule_mode": rule_mode,
        "script": eff,
        "stroke_count_before": len(strokes),
        "stroke_count_after": len(working),
        "direction_fixes": direction_fixes,
        "axis_adjusted": axis_adjusted,
        "axis_candidates": axis_candidates,
        "axis_jitter_before_deg": round(jitter_before, 3),
        "axis_jitter_after_deg": round(jitter_after, 3),
        "wobble_before": round(wobble_before, 3),
        "wobble_after": round(wobble_after, 3),
        "fragments_pruned": 0,
        "ligatures_preserved": 1 if eff in ADAPTIVE_SCRIPTS else 0,
        "writing_direction_prior": "canonical_entry_exit",
        "geometry_fit": {
            "beziers_fitted": beziers_fitted,
            "cubic_segments": cubic_segments,
            "centerline_points_in": points_in,
            "centerline_points_out": points_out,
        },
    }
    new_style["kangjian_deg"] = new_kang
    new_style["kangjian_deg_raw"] = new_kang if has_heng else None
    new_style["has_horizontal_stroke"] = bool(has_heng or new_style.get("has_horizontal_stroke"))
    new_style["reversed_strokes_count"] = 0
    new_style["stage2"] = log
    return {
        "rule_mode": rule_mode,
        "effective_script": eff,
        "structural_keypoints": structural or {},
        "style_keypoints": new_style,
        "stroke_keypoints": working,
        "prior_log": log,
    }


def _stage2_stub_row(record: sqlite3.Row | dict[str, Any], status: str, script: str | None, now: str, detail: str | None = None) -> dict[str, Any]:
    rec = dict(record)
    grade = rec.get("quality_grade")
    structural_json = rec.get("structural_json")
    style_json = rec.get("style_json")
    return {
        "record_id": rec["record_id"],
        "source_id": rec.get("source_id"),
        "dataset_id": rec.get("dataset_id"),
        "char": rec.get("char"),
        "script": rec.get("script"),
        "effective_script": canonical_script(script),
        "calligrapher": rec.get("calligrapher"),
        "status": status,
        "quality_grade": grade,
        "rule_mode": "upstream_unavailable",
        "stroke_count": int(rec.get("stroke_count") or 0),
        "direction_fixes": 0,
        "axis_adjusted": 0,
        "axis_jitter_before_deg": 0.0,
        "axis_jitter_after_deg": 0.0,
        "wobble_before": 0.0,
        "wobble_after": 0.0,
        "structural_json": structural_json if status.startswith("stage1_") else None,
        "style_json": style_json if status.startswith("stage1_") else None,
        "strokes_z": None,
        "prior_log_json": _json_compact({"detail": detail}) if detail else None,
        "created_at": now,
    }


def _stage2_ok_row(record: dict[str, Any], optimized: dict[str, Any], now: str) -> dict[str, Any]:
    strokes = optimized["stroke_keypoints"]
    log = optimized["prior_log"]
    comp = zlib.compress(_json_compact(strokes).encode("utf-8"), 6)
    return {
        "record_id": record["record_id"],
        "source_id": record.get("source_id"),
        "dataset_id": record.get("dataset_id"),
        "char": record.get("char"),
        "script": record.get("script"),
        "effective_script": optimized["effective_script"],
        "calligrapher": record.get("calligrapher"),
        "status": "ok",
        "quality_grade": record.get("quality_grade"),
        "rule_mode": optimized["rule_mode"],
        "stroke_count": len(strokes),
        "direction_fixes": int(log["direction_fixes"]),
        "axis_adjusted": int(log["axis_adjusted"]),
        "axis_jitter_before_deg": float(log["axis_jitter_before_deg"]),
        "axis_jitter_after_deg": float(log["axis_jitter_after_deg"]),
        "wobble_before": float(log["wobble_before"]),
        "wobble_after": float(log["wobble_after"]),
        "structural_json": _json_compact(optimized["structural_keypoints"]),
        "style_json": _json_compact(optimized["style_keypoints"]),
        "strokes_z": comp,
        "prior_log_json": _json_compact(log),
        "created_at": now,
    }


def _stage2_one(record: dict[str, Any], now: str) -> dict[str, Any]:
    status1 = str(record.get("status") or "")
    script = record.get("script")
    if status1 != "ok":
        return _stage2_stub_row(record, f"stage1_{status1 or 'missing'}", script, now)
    raw = record.get("stroke_keypoints_z")
    if raw is None:
        return _stage2_stub_row(record, "stage1_empty_strokes", script, now)
    try:
        strokes = json.loads(zlib.decompress(raw).decode("utf-8"))
        if not isinstance(strokes, list):
            raise ValueError("stroke_keypoints is not a list")
        structural = json.loads(record["structural_json"]) if record.get("structural_json") else {}
        style = json.loads(record["style_json"]) if record.get("style_json") else {}
        optimized = optimize_stage1_features(
            str(record.get("char") or ""), script, structural, style, strokes
        )
        return _stage2_ok_row(record, optimized, now)
    except Exception as exc:  # noqa: BLE001
        return _stage2_stub_row(record, "stage2_extract_error", script, now, f"{type(exc).__name__}: {exc}"[:180])


def _stage2_batch(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    now = _utc_now()
    return [_stage2_one(r, now) for r in batch]


_STAGE2_COLS = [
    "record_id", "source_id", "dataset_id", "char", "script", "effective_script",
    "calligrapher", "status", "quality_grade", "rule_mode", "stroke_count",
    "direction_fixes", "axis_adjusted", "axis_jitter_before_deg",
    "axis_jitter_after_deg", "wobble_before", "wobble_after", "structural_json",
    "style_json", "strokes_z", "prior_log_json", "created_at",
]


def _upsert_rows(conn: sqlite3.Connection, table: str, cols: list[str], rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    placeholders = ",".join("?" for _ in cols)
    updates = ",".join(f"{c}=excluded.{c}" for c in cols if c not in ("record_id",))
    sql = f"INSERT INTO {table} ({','.join(cols)}) VALUES ({placeholders}) ON CONFLICT(record_id) DO UPDATE SET {updates}"
    conn.executemany(sql, [tuple(r.get(c) for c in cols) for r in rows])


def _stage1_query(
    *,
    datasets: list[str] | None,
    limit: int | None,
    skip_existing: bool,
) -> tuple[str, list[Any]]:
    sql = "SELECT s1.* FROM corpus_stage1 s1"
    where: list[str] = []
    params: list[Any] = []
    if skip_existing:
        sql += " LEFT JOIN corpus_stage2 s2 ON s2.record_id = s1.record_id"
        where.append("s2.record_id IS NULL")
    if datasets:
        where.append("s1.dataset_id IN (" + ",".join("?" for _ in datasets) + ")")
        params.extend(datasets)
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY s1.source_id, s1.record_id"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(int(limit))
    return sql, params


def run_stage2(
    db_path: str | Path,
    *,
    datasets: list[str] | None = None,
    workers: int | None = None,
    limit: int | None = None,
    skip_existing: bool = False,
    batch_size: int = 2048,
    progress: bool = True,
    lake_dir: str | Path | None = None,
    stage_store: str = "auto",
) -> dict[str, Any]:
    t0 = time.time()
    db = Path(db_path)
    from mogu.store import lakehouse as _lh
    lake = _lh.resolve_stage_lake_dir(db, lake_dir, stage_store=stage_store)
    conn = init_db(db, include_stage_tables=(lake is None))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        sql, params = _stage1_query(datasets=datasets, limit=limit, skip_existing=skip_existing)
        cur = None if lake is not None else conn.execute(sql, params)
        if lake is not None:
            row_iter = _lh.iter_lake_rows(db, lake, sql, params, batch_size=max(1, int(batch_size)))
            pwriter = _lh.ParquetStageWriter(lake, db, "corpus_stage2", _STAGE2_COLS, mode="upsert")
        else:
            row_iter = None
            pwriter = None
        if workers is None:
            workers = resolve_workers()
        workers = max(1, int(workers))
        processed = 0
        errors = 0
        executor = None
        if workers > 1:
            executor = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
        try:
            if lake is not None:
                def _chunks():
                    buf: list[dict[str, Any]] = []
                    for r in row_iter:
                        buf.append(r.as_dict())
                        if len(buf) >= max(1, batch_size):
                            yield buf
                            buf = []
                    if buf:
                        yield buf
                chunk_stream = _chunks()
            else:
                def _chunks_sqlite():
                    while True:
                        chunk_rows = cur.fetchmany(max(1, batch_size))
                        if not chunk_rows:
                            break
                        yield [dict(r) for r in chunk_rows]
                chunk_stream = _chunks_sqlite()
            for chunk in chunk_stream:
                if executor is not None:
                    out = list(executor.map(_stage2_batch, _chunk_list(chunk), chunksize=1))
                    out_rows = [r for sub in out for r in sub]
                else:
                    out_rows = _stage2_batch(chunk)
                if lake is not None:
                    assert pwriter is not None
                    pwriter.append(out_rows)
                else:
                    _upsert_rows(conn, "corpus_stage2", _STAGE2_COLS, out_rows)
                    conn.commit()
                processed += len(out_rows)
                errors += sum(1 for r in out_rows if r["status"] not in ("ok",) and not str(r["status"]).startswith("stage1_"))
                if progress and (processed % max(1, 10 * batch_size) < len(chunk)):
                    print(f"[Stage 2] {processed} rows ({time.time() - t0:.1f}s)", flush=True)
            if lake is not None:
                assert pwriter is not None
                pwriter.compact()
                _lh.refresh_lake_duckdb(lake, db_path=None)
                tables = sorted(
                    set(_lh.read_lake_manifest(lake).get("native_stage_tables") or [])
                    | set(_lh.native_table_names(lake))
                )
                _lh.update_lake_manifest(lake, db_path=db, native_tables=tables)
        finally:
            if executor is not None:
                executor.shutdown(wait=True)
            if lake is not None and pwriter is not None:
                # Ensure appended parts are folded even if processing raised.
                try:
                    if pwriter.meta.get("parts"):
                        pwriter.compact()
                except Exception:
                    pass
        elapsed = round(time.time() - t0, 2)
        summary = summarize_stage2(db_path, lake_dir=lake_dir, stage_store=stage_store)
        summary["run"] = {
            "rows_selected": processed,
            "characters_processed": processed,
            "characters_with_error": errors,
            "workers": workers,
            "elapsed_sec": elapsed,
            "rows_per_sec": round(processed / max(0.001, elapsed), 1),
        }
        summary["elapsed_sec"] = elapsed
        summary["generated_at"] = _utc_now()
        return summary
    finally:
        conn.close()


def _chunk_list(chunk: list[dict[str, Any]], size: int = 512) -> list[list[dict[str, Any]]]:
    return [chunk[i:i + size] for i in range(0, len(chunk), size)]


def summarize_stage2(
    db_path: str | Path,
    *,
    lake_dir: str | Path | None = None,
    stage_store: str = "auto",
) -> dict[str, Any]:
    db = Path(db_path)
    from mogu.store import lakehouse as _lh
    lake = _lh.resolve_stage_lake_dir(db, lake_dir, stage_store=stage_store)
    if lake is not None:
        with _lh.LakeQuerySession(db, lake) as _sess:
            def scalar(sql: str) -> int:
                row = _sess.query_one(sql)
                return int(row[0]) if row is not None and row[0] is not None else 0
    
            def rows(sql: str) -> list[tuple[Any, ...]]:
                _cols, vals = _sess.query_tuples(sql)
                return vals
    
            total_chars = scalar("SELECT COUNT(*) FROM corpus_characters")
            s1_rows = scalar("SELECT COUNT(*) FROM corpus_stage1")
            s2_rows = scalar("SELECT COUNT(*) FROM corpus_stage2")
            by_status = {str(r[0]): int(r[1]) for r in rows("SELECT status, COUNT(*) AS n FROM corpus_stage2 GROUP BY status ORDER BY n DESC")}
            by_rule = {str(r[0]): int(r[1]) for r in rows("SELECT rule_mode, COUNT(*) AS n FROM corpus_stage2 GROUP BY rule_mode ORDER BY n DESC")}
            by_script = {str(r[0]): int(r[1]) for r in rows("SELECT effective_script, COUNT(*) AS n FROM corpus_stage2 GROUP BY effective_script ORDER BY n DESC")}
            by_dataset = {str(r[0]): int(r[1]) for r in rows("SELECT dataset_id, COUNT(*) AS n FROM corpus_stage2 GROUP BY dataset_id ORDER BY n DESC")}
            agg_rows = rows(
                """SELECT COUNT(*), COALESCE(SUM(direction_fixes),0), COALESCE(SUM(axis_adjusted),0),
                          AVG(axis_jitter_before_deg), AVG(axis_jitter_after_deg),
                          AVG(wobble_before), AVG(wobble_after), AVG(stroke_count)
                   FROM corpus_stage2 WHERE status='ok'"""
            )
            agg = agg_rows[0] if agg_rows else (0, 0, 0, None, None, None, None, None)
            ok = int(agg[0] or 0)
            ok_stats = {
                "ok_rows": ok,
                "total_direction_fixes": int(agg[1] or 0),
                "total_axis_adjusted": int(agg[2] or 0),
                "mean_axis_jitter_before_deg": round(float(agg[3] or 0.0), 4),
                "mean_axis_jitter_after_deg": round(float(agg[4] or 0.0), 4),
                "mean_wobble_before": round(float(agg[5] or 0.0), 4),
                "mean_wobble_after": round(float(agg[6] or 0.0), 4),
                "mean_stroke_count": round(float(agg[7] or 0.0), 4),
            }
            by_rule_ok = {str(r[0]): int(r[1]) for r in rows("SELECT rule_mode, COUNT(*) AS n FROM corpus_stage2 WHERE status='ok' GROUP BY rule_mode ORDER BY n DESC")}
            by_rule_stats: dict[str, Any] = {}
            for r in rows(
                """SELECT rule_mode, COUNT(*) AS n, COALESCE(SUM(axis_adjusted),0), COALESCE(SUM(direction_fixes),0),
                          AVG(axis_jitter_before_deg), AVG(axis_jitter_after_deg), AVG(stroke_count)
                   FROM corpus_stage2 WHERE status='ok' GROUP BY rule_mode ORDER BY n DESC"""
            ):
                jb = float(r[4] or 0.0)
                ja = float(r[5] or 0.0)
                by_rule_stats[str(r[0])] = {
                    "rows": int(r[1] or 0),
                    "total_axis_adjusted": int(r[2] or 0),
                    "total_direction_fixes": int(r[3] or 0),
                    "mean_axis_jitter_before_deg": round(jb, 4),
                    "mean_axis_jitter_after_deg": round(ja, 4),
                    "axis_jitter_reduction_pct": round((jb - ja) / jb * 100.0, 2) if jb > 1e-9 else 0.0,
                    "mean_stroke_count": round(float(r[6] or 0.0), 4),
                }
            return {
                "schema_version": SCHEMA_VERSION,
                "db_path": str(db_path),
                "storage": "parquet-native",
                "coverage": {
                    "characters_total": total_chars,
                    "stage1_rows": s1_rows,
                    "stage2_rows": s2_rows,
                    "stage2_coverage": round(s2_rows / total_chars, 6) if total_chars else 0.0,
                },
                "stage2": {
                    "records": s2_rows,
                    "by_status": by_status,
                    "by_rule": by_rule,
                    "by_rule_ok": by_rule_ok,
                    "by_rule_stats": by_rule_stats,
                    "by_effective_script": by_script,
                    "by_dataset": by_dataset,
                    **ok_stats,
                },
            }
    
    conn = connect(Path(db_path))
    try:
        def scalar(sql: str, params: tuple = ()) -> int:
            row = conn.execute(sql, params).fetchone()
            return int(row[0]) if row and row[0] is not None else 0

        total_chars = scalar("SELECT COUNT(*) FROM corpus_characters")
        s1_rows = scalar("SELECT COUNT(*) FROM corpus_stage1")
        s2_rows = scalar("SELECT COUNT(*) FROM corpus_stage2")
        by_status = {str(r[0]): int(r[1]) for r in conn.execute("SELECT status, COUNT(*) FROM corpus_stage2 GROUP BY status ORDER BY 2 DESC")}
        by_rule = {str(r[0]): int(r[1]) for r in conn.execute("SELECT rule_mode, COUNT(*) FROM corpus_stage2 GROUP BY rule_mode ORDER BY 2 DESC")}
        by_script = {str(r[0]): int(r[1]) for r in conn.execute("SELECT effective_script, COUNT(*) FROM corpus_stage2 GROUP BY effective_script ORDER BY 2 DESC")}
        by_dataset = {str(r[0]): int(r[1]) for r in conn.execute("SELECT dataset_id, COUNT(*) FROM corpus_stage2 GROUP BY dataset_id ORDER BY 2 DESC")}
        agg = conn.execute(
            """SELECT COUNT(*), COALESCE(SUM(direction_fixes),0), COALESCE(SUM(axis_adjusted),0),
                      AVG(axis_jitter_before_deg), AVG(axis_jitter_after_deg),
                      AVG(wobble_before), AVG(wobble_after), AVG(stroke_count)
               FROM corpus_stage2 WHERE status='ok'"""
        ).fetchone()
        ok = int(agg[0] or 0)
        ok_stats = {
            "ok_rows": ok,
            "total_direction_fixes": int(agg[1] or 0),
            "total_axis_adjusted": int(agg[2] or 0),
            "mean_axis_jitter_before_deg": round(float(agg[3] or 0.0), 4),
            "mean_axis_jitter_after_deg": round(float(agg[4] or 0.0), 4),
            "mean_wobble_before": round(float(agg[5] or 0.0), 4),
            "mean_wobble_after": round(float(agg[6] or 0.0), 4),
            "mean_stroke_count": round(float(agg[7] or 0.0), 4),
        }
        by_rule_ok = {str(r[0]): int(r[1]) for r in conn.execute("SELECT rule_mode, COUNT(*) FROM corpus_stage2 WHERE status='ok' GROUP BY rule_mode ORDER BY 2 DESC")}
        by_rule_stats: dict[str, Any] = {}
        for r in conn.execute(
            """SELECT rule_mode, COUNT(*), COALESCE(SUM(axis_adjusted),0), COALESCE(SUM(direction_fixes),0),
                      AVG(axis_jitter_before_deg), AVG(axis_jitter_after_deg), AVG(stroke_count)
               FROM corpus_stage2 WHERE status='ok' GROUP BY rule_mode ORDER BY COUNT(*) DESC"""
        ):
            jb = float(r[4] or 0.0)
            ja = float(r[5] or 0.0)
            by_rule_stats[str(r[0])] = {
                "rows": int(r[1] or 0),
                "total_axis_adjusted": int(r[2] or 0),
                "total_direction_fixes": int(r[3] or 0),
                "mean_axis_jitter_before_deg": round(jb, 4),
                "mean_axis_jitter_after_deg": round(ja, 4),
                "axis_jitter_reduction_pct": round((jb - ja) / jb * 100.0, 2) if jb > 1e-9 else 0.0,
                "mean_stroke_count": round(float(r[6] or 0.0), 4),
            }
        return {
            "schema_version": SCHEMA_VERSION,
            "db_path": str(db_path),
            "coverage": {
                "characters_total": total_chars,
                "stage1_rows": s1_rows,
                "stage2_rows": s2_rows,
                "stage2_coverage": round(s2_rows / total_chars, 6) if total_chars else 0.0,
            },
            "stage2": {
                "records": s2_rows,
                "by_status": by_status,
                "by_rule": by_rule,
                "by_rule_ok": by_rule_ok,
                "by_rule_stats": by_rule_stats,
                "by_effective_script": by_script,
                "by_dataset": by_dataset,
                **ok_stats,
            },
        }
    finally:
        conn.close()
