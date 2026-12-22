#!/usr/bin/env python3
"""
Mogu Stage 1 & 2 — Explicit 3-Layer Feature-Point Library, Writing-Direction & Waviness Prior Optimization
Extracts and persists explicit structural, stroke, and style keypoints for all production glyphs:
  - os/layer1/feature_points/<cid>.keypoints.json
  - os/layer1/master_strokes/<cid>.strokes.json
  - registry/stage2_prior_report.json
  - artifacts/visual_qa/stage1_2_keypoints_and_prior_gate.jpg
  - artifacts/visual_qa/stage2_prior_before_after_zoom.jpg

Stage 2 Script-Specific Prior Rules (applied persistently before harvesting production banks):
  - Rule A (Writing Direction): Reverses unambiguous backwards horizontals (R->L) and verticals (B->T)
    while preserving lawful pie (top-right -> bottom-left) and hooks/ligatures.
  - Rule B (Orthodox H/V Waviness Damping — kai / clerical / seal): Fits low-order quadratic arch to
    preserve natural kangjian & camber while damping high-frequency wobble (also stabilizes sub-segments
    around verified corners without rounding corners).
  - Rule C (Adaptive Running / Cursive): Bypasses H/V flattening and preserves ligatures & expressive arcs.
  - Rule D (Stroke-Count Benchmark): Prunes tiny detached noise fragments (<20px) on orthodox glyphs
    only when stroke count exceeds canonical Layer 0 chassis benchmark.
"""

import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT if (ROOT / "corpus").exists() else ROOT.parent
CORPUS_DIR = DATA_ROOT / "corpus"
FP_DIR = ROOT / "os" / "layer1" / "feature_points"
MS_DIR = ROOT / "os" / "layer1" / "master_strokes"
REG_DIR = DATA_ROOT / "registry"
VIS_DIR = ROOT / "artifacts" / "visual_qa"
CHASSIS_PATH = ROOT / "os" / "layer0" / "topology_chassis_10k.jsonl"

for d in (FP_DIR, MS_DIR, REG_DIR, VIS_DIR):
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts"))
import mogu_os_synthesize as syn
import mogu_stage0_provenance as s0
import mogu_native_accel as acc

_CHASSIS_IDS_OP = None


def load_chassis_ids_ops():
    global _CHASSIS_IDS_OP
    if _CHASSIS_IDS_OP is not None:
        return _CHASSIS_IDS_OP
    ops = {}
    if CHASSIS_PATH.exists():
        with CHASSIS_PATH.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                ch = r.get("char", "")
                ids = r.get("ids", "")
                if ch and ids:
                    ops[ch] = ids[0]
    _CHASSIS_IDS_OP = ops
    return ops


def resample_profile_full(pr, k=32):
    xs = np.array([float(p["x"]) for p in pr], dtype=float)
    ys = np.array([float(p["y"]) for p in pr], dtype=float)
    rs = np.array([float(p.get("r", 15.0)) for p in pr], dtype=float)
    rls = np.array([float(p.get("r_left", p.get("r", 15.0))) for p in pr], dtype=float)
    rrs = np.array([float(p.get("r_right", p.get("r", 15.0))) for p in pr], dtype=float)
    lens = np.hypot(np.diff(xs), np.diff(ys))
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    tot = float(cum[-1])
    if tot < 1e-6:
        return None
    ts = np.linspace(0.0, tot, k)
    return (
        np.interp(ts, cum, xs),
        np.interp(ts, cum, ys),
        np.interp(ts, cum, rs),
        np.interp(ts, cum, rls),
        np.interp(ts, cum, rrs),
        tot,
    )


def detect_turn_points(xs, ys, rs, script_category="kai"):
    """
    Multi-scale chord-angle corner detector with local-maximum NMS.
    Operates cleanly on k=32 resampled polylines, avoiding 1-step jitter false positives.
    Returns (turn_pts, turn_indices, corner_pause_index).
    """
    n = len(xs)
    if n < 9:
        return [], [], 1.0
    win = max(2, n // 10)  # ~3 on k=32
    if script_category in ("running", "cursive"):
        angle_thresh = 50.0
    elif script_category == "seal":
        angle_thresh = 48.0
    else:
        angle_thresh = 42.0
    angles = np.zeros(n, dtype=float)
    for i in range(win, n - win):
        v1x, v1y = xs[i] - xs[i - win], ys[i] - ys[i - win]
        v2x, v2y = xs[i + win] - xs[i], ys[i + win] - ys[i]
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if l1 < 22.0 or l2 < 22.0:
            continue
        cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
        angles[i] = math.degrees(math.acos(cos_a))

    # Local-maximum NMS with radius=win
    cands = []
    for i in range(win, n - win):
        if angles[i] < angle_thresh:
            continue
        lo = max(win, i - win)
        hi = min(n - win, i + win + 1)
        if angles[i] >= float(np.max(angles[lo:hi])) - 1e-6:
            cands.append((angles[i], i))
    cands.sort(key=lambda x: -x[0])

    selected_idx = []
    for ang, idx in cands:
        if all(abs(idx - s) >= win * 2 for s in selected_idx):
            selected_idx.append(idx)
        if len(selected_idx) >= 4:
            break
    selected_idx.sort()

    mean_r = float(np.mean(rs)) if len(rs) else 15.0
    turns = [[round(float(xs[i]), 1), round(float(ys[i]), 1)] for i in selected_idx]
    boosts = [float(rs[i]) / max(1.0, mean_r) for i in selected_idx]
    pause_idx = float(np.mean(boosts)) if boosts else 1.0
    return turns, selected_idx, round(pause_idx, 3)


def is_reversed_stroke(xs, ys, turns, rs=None, strict_adaptive=False, script_category="kai"):
    """
    Detect truly reversed writing direction without false-positiving lawful pie / flat-pie (平撇) or ti (提).
    Returns 'rev_h' | 'rev_v' | 'rev_pie' | None.
    """
    if len(turns) > 0:
        return None
    dx = float(xs[-1] - xs[0])
    dy = float(ys[-1] - ys[0])
    chord = math.hypot(dx, dy)
    if chord < 75.0:
        return None
    arc = float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))
    max_ratio = 1.12 if strict_adaptive else 1.24
    if arc / max(1.0, chord) > max_ratio:
        return None
    ang = math.degrees(math.atan2(dy, dx))
    if dx < -70.0 and abs(dy) / abs(dx) < 0.24:
        tapers_left = (rs is not None and len(rs) >= 6 and float(np.mean(rs[:3])) > float(np.mean(rs[-3:])) * 1.10)
        if dy > 8.0 and (chord < 310.0 or tapers_left):
            return None
        return "rev_h"
    if dy < -80.0 and abs(dx) / abs(dy) < 0.25:
        return "rev_v"
    if script_category == "seal" and -68.0 <= ang < -18.0 and chord >= 80.0:
        return "rev_pie"
    if script_category in ("kai", "clerical") and -68.0 <= ang < -30.0 and chord >= 150.0 and rs is not None and len(rs) >= 6:
        if float(np.mean(rs[-3:])) > float(np.mean(rs[:3])) * 1.15:
            return "rev_pie"
    return None


def compute_straight_wobble_rms(xs, ys):
    """Compute high-frequency perpendicular wobble RMS after removing low-order quadratic calligraphic arch."""
    dx, dy = float(xs[-1] - xs[0]), float(ys[-1] - ys[0])
    chord = math.hypot(dx, dy)
    if chord < 60.0 or len(xs) < 6:
        return 0.0
    ux, uy = dx / chord, dy / chord
    nx, ny = -uy, ux
    perp = (xs - xs[0]) * nx + (ys - ys[0]) * ny
    t = np.linspace(0.0, 1.0, len(xs))
    basis = t * (1.0 - t)
    denom = float(np.dot(basis, basis))
    a = float(np.dot(perp, basis) / denom) if denom > 1e-9 else 0.0
    # Cap arch coefficient so pathological S-curves don't hide as arch
    a = max(-0.22 * chord, min(0.22 * chord, a))
    resid = perp - a * basis
    return float(np.sqrt(np.mean(resid ** 2)))


def _end_tangent_bend_deg(xs, ys):
    """Signed angular sweep (degrees) from entry third to exit third; positive = sweeps leftward/clockwise in screen coords."""
    n = len(xs)
    if n < 6:
        return 0.0
    k = max(2, n // 3)
    a1 = math.degrees(math.atan2(float(ys[k] - ys[0]), float(xs[k] - xs[0])))
    a2 = math.degrees(math.atan2(float(ys[-1] - ys[-1 - k]), float(xs[-1] - xs[-1 - k])))
    diff = (a2 - a1 + 180.0) % 360.0 - 180.0
    return diff


def classify_stroke_rich(xs, ys, turns):
    dx, dy = float(xs[-1] - xs[0]), float(ys[-1] - ys[0])
    chord = math.hypot(dx, dy)
    arc = float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))
    if chord < 14.0:
        return "dian"
    ac = arc / max(1.0, chord)
    ang = math.degrees(math.atan2(dy, dx))
    bend = _end_tangent_bend_deg(xs, ys)
    if len(turns) >= 1 and ac > 1.22:
        if -35.0 <= ang <= 135.0:
            return "zhe"
        return "gou"
    if chord < 105.0 and 15.0 <= ang <= 80.0 and ac < 1.35:
        return "dian"
    if ac < 1.22 and abs(bend) <= 30.0 and ((-25.0 <= ang <= 16.0 and chord >= 220.0) or (-18.0 <= ang <= 16.0 and chord >= 75.0)):
        return "heng"
    if ac < 1.28 and ((-68.0 <= ang < -14.0 and chord < 145.0) or (-68.0 <= ang < -18.0 and 45.0 <= chord < 220.0) or (-68.0 <= ang < -25.0 and chord >= 220.0)):
        return "ti"
    if 94.0 <= ang <= 114.0 and bend > 20.0 and dx < -25.0 and chord >= 75.0:
        return "pie"
    if 78.0 <= ang <= 102.0 and ac < 1.22 and abs(bend) <= 24.0 and chord >= 75.0:
        return "shu"
    if 102.0 < ang <= 168.0 and chord >= 68.0:
        return "pie"
    if 16.0 < ang < 78.0 and chord >= 95.0:
        return "na"
    return "complex"


def _stabilize_straight_segment(xs, ys, damp=0.72):
    """
    Damp high-frequency perpendicular wobble on a straight stroke segment while
    preserving endpoints, natural kangjian tilt, and low-order quadratic calligraphic arch.
    """
    n = len(xs)
    if n < 5:
        return xs.copy(), ys.copy()
    dx, dy = float(xs[-1] - xs[0]), float(ys[-1] - ys[0])
    chord = math.hypot(dx, dy)
    if chord < 65.0:
        return xs.copy(), ys.copy()
    ux, uy = dx / chord, dy / chord
    nx, ny = -uy, ux

    # Project into (along-chord, perp) coordinates
    along = (xs - xs[0]) * ux + (ys - ys[0]) * uy
    perp = (xs - xs[0]) * nx + (ys - ys[0]) * ny

    t = np.linspace(0.0, 1.0, n)
    basis = t * (1.0 - t)
    denom = float(np.dot(basis, basis))
    a = float(np.dot(perp, basis) / denom) if denom > 1e-9 else 0.0
    a = max(-0.14 * chord, min(0.14 * chord, a))
    arch = a * basis
    resid = perp - arch

    # Smooth residual and damp high-frequency wobble
    new_perp = arch + resid * (1.0 - damp)
    # Keep monotonic along-chord progression to avoid micro-backtracks
    smooth_along = along.copy()
    for i in range(1, n - 1):
        smooth_along[i] = 0.25 * along[i - 1] + 0.50 * along[i] + 0.25 * along[i + 1]

    nx_arr = xs[0] + smooth_along * ux + new_perp * nx
    ny_arr = ys[0] + smooth_along * uy + new_perp * ny
    nx_arr[0], ny_arr[0] = xs[0], ys[0]
    nx_arr[-1], ny_arr[-1] = xs[-1], ys[-1]
    return nx_arr, ny_arr


def apply_stage2_script_prior(glyph, script_category):
    """
    Stage 2 Script-Specific Prior Optimization:
      - Rule A: Writing-direction normalization (R->L heng, B->T shu) with r_left/r_right swap.
      - Rule B: Orthodox (kai/clerical/seal) high-frequency waviness damping preserving natural
                kangjian & quadratic arch, plus corner-pinned sub-segment stabilization.
      - Rule C: Running/Cursive adaptive preservation (no H/V flattening; preserves ligatures).
      - Rule D: Benchmark stroke-count micro-fragment pruning on orthodox excess-stroke glyphs.
    Returns (optimized_glyph, prior_log).
    """
    is_orthodox = script_category in ("kai", "clerical", "seal")
    damp_map = {"kai": 0.76, "clerical": 0.68, "seal": 0.62}
    damp = damp_map.get(script_category, 0.0)

    raw_strokes = glyph.get("strokes", [])
    ch = glyph.get("char", "")
    ref_sc = s0.load_benchmark_stroke_counts().get(ch)

    # Rule D: If orthodox glyph has excess strokes vs benchmark, identify tiny noise fragments (<20px)
    pruned_frags = 0
    working_strokes = list(raw_strokes)
    if is_orthodox and ref_sc is not None and len(working_strokes) > ref_sc:
        kept = []
        for st in working_strokes:
            pr = st.get("profile", [])
            if len(pr) >= 2:
                arc = sum(
                    math.hypot(float(pr[i]["x"]) - float(pr[i - 1]["x"]), float(pr[i]["y"]) - float(pr[i - 1]["y"]))
                    for i in range(1, len(pr))
                )
            else:
                arc = 0.0
            if arc < 20.0 and (len(working_strokes) - pruned_frags) > ref_sc:
                pruned_frags += 1
                continue
            kept.append(st)
        working_strokes = kept

    new_strokes = []
    rev_fixed = 0
    hv_stabilized = 0
    subseg_stabilized = 0
    ligatures_preserved = 0
    wobble_before_list = []
    wobble_after_list = []
    prev_end = None

    for st in working_strokes:
        pr = st.get("profile", [])
        if len(pr) < 3:
            new_strokes.append(dict(st))
            continue

        new_pr = [dict(p) for p in pr]
        res32 = resample_profile_full(new_pr, k=32)
        if res32 is None:
            new_strokes.append(dict(st))
            continue
        xs32, ys32, rs32, _, _, arc32 = res32
        turns, turn_idx32, _ = detect_turn_points(xs32, ys32, rs32, script_category=script_category)

        # Rule A: Fix unambiguous reversed writing direction
        rev_kind = is_reversed_stroke(xs32, ys32, turns, rs=rs32, strict_adaptive=(not is_orthodox), script_category=script_category)
        if rev_kind is not None:
            new_pr.reverse()
            for p in new_pr:
                if "r_left" in p or "r_right" in p:
                    rl = p.get("r_left", p.get("r", 15.0))
                    rr = p.get("r_right", p.get("r", 15.0))
                    p["r_left"], p["r_right"] = rr, rl
            rev_fixed += 1
            res32 = resample_profile_full(new_pr, k=32)
            xs32, ys32, rs32, _, _, arc32 = res32
            turns, turn_idx32, _ = detect_turn_points(xs32, ys32, rs32, script_category=script_category)

        xs = np.array([float(p["x"]) for p in new_pr], dtype=float)
        ys = np.array([float(p["y"]) for p in new_pr], dtype=float)
        dx, dy = float(xs[-1] - xs[0]), float(ys[-1] - ys[0])
        chord = math.hypot(dx, dy)
        ang = math.degrees(math.atan2(dy, dx)) if chord > 1e-3 else 0.0
        arc = float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))

        if prev_end is not None and math.hypot(xs[0] - prev_end[0], ys[0] - prev_end[1]) < 88.0:
            ligatures_preserved += 1
        prev_end = (float(xs[-1]), float(ys[-1]))

        # Rule B: Orthodox waviness damping (true straight H/V strokes; protects 竖撇 and Seal 圆转 curves!)
        if is_orthodox:
            bend = abs(_end_tangent_bend_deg(xs32, ys32))
            max_ac = 1.055 if script_category == "seal" else 1.115
            max_bend = 18.5 if script_category == "seal" else 22.0
            eff_damp = 0.50 if script_category == "seal" else damp
            is_true_hv = (-18.0 <= ang <= 16.0) or (script_category == "kai" and chord >= 220.0 and -25.0 <= ang <= 16.0) or (79.0 <= ang <= 101.0)
            if len(turns) == 0 and chord >= 75.0 and arc / max(1.0, chord) < max_ac and is_true_hv and bend <= max_bend:
                wb = compute_straight_wobble_rms(xs, ys)
                if wb >= 1.5:
                    use_damp = eff_damp
                    if wb > 6.5 and arc / max(1.0, chord) < 1.06 and bend <= 18.5:
                        use_damp = max(use_damp, min(0.90, 1.0 - 2.2 / wb))
                    wobble_before_list.append(wb)
                    sx, sy = _stabilize_straight_segment(xs, ys, damp=use_damp)
                    wa = compute_straight_wobble_rms(sx, sy)
                    wobble_after_list.append(wa)
                    for i in range(1, len(new_pr) - 1):
                        new_pr[i]["x"] = round(float(sx[i]), 2)
                        new_pr[i]["y"] = round(float(sy[i]), 2)
                    hv_stabilized += 1
            elif script_category in ("kai", "clerical") and 1 <= len(turn_idx32) <= 2 and len(new_pr) >= 8:
                # Map k=32 turn indices onto original polyline by true cumulative arc-length (never crush Seal loops!)
                n_orig = len(new_pr)
                seg_l = np.hypot(np.diff(xs), np.diff(ys))
                cum_l = np.concatenate([[0.0], np.cumsum(seg_l)])
                tot_l = max(1e-6, float(cum_l[-1]))
                mapped = []
                for ti in turn_idx32:
                    target_l = (ti / 31.0) * tot_l
                    orig_i = int(np.argmin(np.abs(cum_l - target_l)))
                    mapped.append(max(2, min(n_orig - 3, orig_i)))
                split_pts = [0] + sorted(set(mapped)) + [n_orig - 1]
                changed_sub = False
                for a_i, b_i in zip(split_pts[:-1], split_pts[1:]):
                    if b_i - a_i < 4:
                        continue
                    sub_x = xs[a_i : b_i + 1]
                    sub_y = ys[a_i : b_i + 1]
                    sdx, sdy = float(sub_x[-1] - sub_x[0]), float(sub_y[-1] - sub_y[0])
                    schord = math.hypot(sdx, sdy)
                    sarc = float(np.sum(np.hypot(np.diff(sub_x), np.diff(sub_y))))
                    sang = math.degrees(math.atan2(sdy, sdx)) if schord > 1e-3 else 0.0
                    sbend = abs(_end_tangent_bend_deg(sub_x, sub_y))
                    if schord >= 75.0 and sarc / max(1.0, schord) < 1.09 and sbend <= 20.0 and (-18.0 <= sang <= 16.0 or 79.0 <= sang <= 101.0):
                        wb = compute_straight_wobble_rms(sub_x, sub_y)
                        if wb >= 1.8:
                            wobble_before_list.append(wb)
                            sx, sy = _stabilize_straight_segment(sub_x, sub_y, damp=eff_damp * 0.82)
                            wobble_after_list.append(compute_straight_wobble_rms(sx, sy))
                            for k_i in range(1, len(sx) - 1):
                                new_pr[a_i + k_i]["x"] = round(float(sx[k_i]), 2)
                                new_pr[a_i + k_i]["y"] = round(float(sy[k_i]), 2)
                            changed_sub = True
                if changed_sub:
                    subseg_stabilized += 1

        st_copy = dict(st)
        st_copy["profile"] = new_pr
        new_strokes.append(st_copy)

    opt_g = dict(glyph)
    opt_g["strokes"] = new_strokes
    return opt_g, {
        "rule_mode": "orthodox_hv_prior" if is_orthodox else "running_cursive_adaptive",
        "reversed_strokes_fixed": rev_fixed,
        "hv_stabilized_strokes": hv_stabilized,
        "corner_subseg_stabilized": subseg_stabilized,
        "micro_fragments_pruned": pruned_frags,
        "ligatures_preserved": ligatures_preserved,
        "wobble_rms_before": round(float(np.mean(wobble_before_list)), 2) if wobble_before_list else 0.0,
        "wobble_rms_after": round(float(np.mean(wobble_after_list)), 2) if wobble_after_list else 0.0,
    }


def extract_glyph_feature_points(g, cid, script_category, substyle="", provenance=None):
    """Extract explicit 3-layer feature points (structural + stroke + style) for a glyph."""
    strokes = g.get("strokes", [])
    stroke_kps = []
    all_x, all_y, all_w, all_r = [], [], [], []
    heng_angles = []
    short_heng_angles = []
    arch_ratios = []
    pause_indices = []
    prev_exit = None
    ligature_links = 0
    total_ink_area = 0.0
    core_ink_area = 0.0
    reversed_cnt = 0
    wavy_cnt = 0
    wobble_vals = []

    for idx, st in enumerate(strokes):
        pr = st.get("profile", [])
        if len(pr) < 2:
            continue
        res32 = resample_profile_full(pr, k=32)
        if res32 is None:
            continue
        xs32, ys32, rs32, rls32, rrs32, arc = res32
        turns, _, pause_idx = detect_turn_points(xs32, ys32, rs32, script_category=script_category)
        s_cls = classify_stroke_rich(xs32, ys32, turns)
        if is_reversed_stroke(xs32, ys32, turns, rs=rs32, strict_adaptive=(script_category in ("running", "cursive")), script_category=script_category) is not None:
            reversed_cnt += 1

        dx, dy = float(xs32[-1] - xs32[0]), float(ys32[-1] - ys32[0])
        chord = math.hypot(dx, dy)
        ang = math.degrees(math.atan2(dy, dx)) if chord > 1e-3 else 0.0

        if chord > 20.0:
            ux, uy = dx / chord, dy / chord
            nx, ny = -uy, ux
            perp = np.abs((xs32 - xs32[0]) * nx + (ys32 - ys32[0]) * ny)
            arch = float(np.max(perp) / chord)
        else:
            arch = 0.0

        # Clean straight horizontals contribute to kangjian (with short-heng fallback recorded separately)
        if s_cls == "heng" and chord >= 110.0 and arc / max(1.0, chord) < 1.12 and len(turns) == 0:
            heng_angles.append(ang)
            arch_ratios.append(arch)
        elif -18.0 <= ang <= 16.0 and 65.0 <= chord < 110.0 and arc / max(1.0, chord) < 1.12 and len(turns) == 0:
            short_heng_angles.append(ang)
        # Only flag residual waviness on orthodox straight H/V strokes (running/cursive intentionally preserve curves)
        bend_deg = abs(_end_tangent_bend_deg(xs32, ys32))
        if script_category in ("kai", "clerical", "seal") and s_cls in ("heng", "shu") and chord >= 75.0 and arc / max(1.0, chord) < 1.12 and len(turns) == 0 and bend_deg <= 22.0:
            wb = compute_straight_wobble_rms(xs32, ys32)
            wobble_vals.append(wb)
            if wb > 6.5:
                wavy_cnt += 1

        if turns:
            pause_indices.append(pause_idx)

        if prev_exit is not None:
            gap = math.hypot(float(xs32[0]) - prev_exit[0], float(ys32[0]) - prev_exit[1])
            if gap < 88.0:
                ligature_links += 1
        prev_exit = (float(xs32[-1]), float(ys32[-1]))

        r_mean = float(np.mean(rs32))
        press_env = [round(float(v / max(1.0, r_mean)), 3) for v in np.interp(np.linspace(0, 31, 12), np.arange(32), rs32)]
        # Full 10-point interior spine so curved/U-turn strokes never cut across white space
        spine_idx = np.linspace(0, 31, 12).astype(int)
        body_samples = [[round(float(xs32[i]), 1), round(float(ys32[i]), 1)] for i in spine_idx[1:-1]]

        stroke_kps.append({
            "stroke_idx": idx,
            "stroke_class": s_cls,
            "entry_pt": [round(float(xs32[0]), 1), round(float(ys32[0]), 1)],
            "body_samples": body_samples,
            "turn_pts": turns,
            "exit_pt": [round(float(xs32[-1]), 1), round(float(ys32[-1]), 1)],
            "pressure_envelope": press_env,
            "r_left_mean": round(float(np.mean(rls32)), 2),
            "r_right_mean": round(float(np.mean(rrs32)), 2),
            "chord_angle_deg": round(ang, 2),
            "arc_chord_ratio": round(arc / max(1.0, chord), 3),
        })

        seg_l = arc / 31.0
        for px, py, pr_v in zip(xs32, ys32, rs32):
            w_m = seg_l * max(2.0, pr_v * 2.0)
            all_x.append(px)
            all_y.append(py)
            all_w.append(w_m)
            all_r.append(pr_v)
            total_ink_area += w_m
            if 250.0 <= px <= 750.0 and 250.0 <= py <= 750.0:
                core_ink_area += w_m

    if not all_x:
        return None

    x0, y0, x1, y1 = float(min(all_x)), float(min(all_y)), float(max(all_x)), float(max(all_y))
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    w_arr = np.array(all_w, dtype=float)
    cx = float(np.sum(np.array(all_x) * w_arr) / max(1e-6, np.sum(w_arr)))
    cy = float(np.sum(np.array(all_y) * w_arr) / max(1e-6, np.sum(w_arr)))
    zhonggong = core_ink_area / max(1e-6, total_ink_area)

    left_mass = float(np.sum(w_arr[np.array(all_x) < cx]))
    top_mass = float(np.sum(w_arr[np.array(all_y) < cy]))
    lr_ratio = round(left_mass / max(1e-6, float(np.sum(w_arr))), 3)
    tb_ratio = round(top_mass / max(1e-6, float(np.sum(w_arr))), 3)

    left_legs = [s for s in stroke_kps if s["stroke_class"] == "shu" and s["entry_pt"][0] < x0 + 0.35 * bw]
    right_legs = [s for s in stroke_kps if s["stroke_class"] in ("shu", "zhe", "gou") and s["exit_pt"][0] > x0 + 0.65 * bw]
    leg_ratio = None
    if left_legs and right_legs:
        l_len = max(abs(s["exit_pt"][1] - s["entry_pt"][1]) for s in left_legs)
        r_len = max(abs(s["exit_pt"][1] - s["entry_pt"][1]) for s in right_legs)
        if l_len > 60 and r_len > 60:
            leg_ratio = round(r_len / max(1.0, l_len), 3)

    avoid_pairs = []
    for i in range(len(stroke_kps)):
        p1 = stroke_kps[i]["body_samples"][len(stroke_kps[i]["body_samples"]) // 2]
        for j in range(i + 1, min(len(stroke_kps), i + 5)):
            p2 = stroke_kps[j]["body_samples"][len(stroke_kps[j]["body_samples"]) // 2]
            d = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
            if 22.0 <= d <= 160.0:
                avoid_pairs.append({"stroke_a": i, "stroke_b": j, "min_gap": round(d, 1)})
    avoid_pairs = sorted(avoid_pairs, key=lambda x: x["min_gap"])[:6]

    # Topology-aware component slots using IDS operator (⿰ / ⿱ / enclosure / single)
    ch = g.get("char", "")
    ids_op = load_chassis_ids_ops().get(ch, "")
    mid_x, mid_y = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    if ids_op in ("⿰", "⿲"):
        comp_slots = [
            {"slot_id": "left_radical", "bbox": [round(x0, 1), round(y0, 1), round(mid_x, 1), round(y1, 1)], "centroid": [round((x0 + mid_x) * 0.5, 1), round(cy, 1)]},
            {"slot_id": "right_radical", "bbox": [round(mid_x, 1), round(y0, 1), round(x1, 1), round(y1, 1)], "centroid": [round((mid_x + x1) * 0.5, 1), round(cy, 1)]},
        ]
    elif ids_op in ("⿱", "⿳"):
        comp_slots = [
            {"slot_id": "top_radical", "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(mid_y, 1)], "centroid": [round(cx, 1), round((y0 + mid_y) * 0.5, 1)]},
            {"slot_id": "bottom_radical", "bbox": [round(x0, 1), round(mid_y, 1), round(x1, 1), round(y1, 1)], "centroid": [round(cx, 1), round((mid_y + y1) * 0.5, 1)]},
        ]
    else:
        comp_slots = [
            {"slot_id": "core_body", "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)], "centroid": [round(cx, 1), round(cy, 1)]},
        ]

    r_arr = np.array(all_r, dtype=float)
    thick_thin = float(np.percentile(r_arr, 90) / max(1.5, np.percentile(r_arr, 10)))
    lig_rate = ligature_links / max(1, len(stroke_kps) - 1)
    ink_density = min(0.95, total_ink_area / max(1.0, bw * bh * 1.35))
    ref_sc = s0.load_benchmark_stroke_counts().get(ch)
    sc_delta = (len(stroke_kps) - ref_sc) if ref_sc is not None else None
    has_heng_class = any(s.get("stroke_class") == "heng" for s in stroke_kps)
    kangjian_deg = round(float(np.median(heng_angles or short_heng_angles)), 2) if (heng_angles or short_heng_angles) else 0.0
    has_horizontal_stroke = bool(has_heng_class or kangjian_deg != 0.0)

    return {
        "schema_version": "1.1.0",
        "char": ch,
        "calligrapher_id": cid,
        "script_category": script_category,
        "substyle": substyle,
        "provenance": provenance or {"source_type": "authentic", "quality_grade": "A", "visual_score": 92.0, "version": "0.0.25"},
        "structural_keypoints": {
            "ink_bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
            "optical_centroid": [round(cx, 1), round(cy, 1)],
            "zhonggong_ratio": round(zhonggong, 3),
            "aspect_ratio": round(bw / bh, 3),
            "lr_ratio": lr_ratio,
            "tb_ratio": tb_ratio,
            "enclosure_leg_ratio": leg_ratio,
            "ids_operator": ids_op or "single",
            "component_slots": comp_slots,
            "avoidance_pairs": avoid_pairs,
            "benchmark_stroke_count": ref_sc,
            "stroke_count_delta": sc_delta,
        },
        "stroke_keypoints": stroke_kps,
        "style_keypoints": {
            "kangjian_deg": kangjian_deg,
            "arch_ratio": round(float(np.median(arch_ratios)), 4) if arch_ratios else 0.0,
            "thick_thin_ratio": round(thick_thin, 3),
            "ligature_rate": round(lig_rate, 3),
            "corner_pause_index": round(float(np.mean(pause_indices)), 3) if pause_indices else 1.0,
            "ink_density": round(ink_density, 3),
            "reversed_strokes_count": reversed_cnt,
            "wavy_strokes_count": wavy_cnt,
            "wobble_rms_px": round(float(np.mean(wobble_vals)), 2) if wobble_vals else 0.0,
            "has_horizontal_stroke": has_horizontal_stroke,
            "kangjian_deg_raw": kangjian_deg if has_horizontal_stroke else None,
        },
    }


def draw_feature_point_overlay(glyph, fp, size=220):
    """Render glyph with explicit 3-layer feature-point overlay for Visual Agent audits."""
    img = syn.render_glyph_tile(glyph, size=size, bg=(252, 249, 242), ink=(34, 32, 30))
    draw = ImageDraw.Draw(img)
    s = size / 1000.0

    skp = fp["structural_keypoints"]
    x0, y0, x1, y1 = [v * s for v in skp["ink_bbox"]]
    draw.rectangle([250 * s, 250 * s, 750 * s, 750 * s], outline=(110, 185, 225), width=1)
    draw.rectangle([x0, y0, x1, y1], outline=(42, 108, 210), width=2)

    cx, cy = skp["optical_centroid"][0] * s, skp["optical_centroid"][1] * s
    draw.line([(cx - 7, cy), (cx + 7, cy)], fill=(220, 42, 42), width=2)
    draw.line([(cx, cy - 7), (cx, cy + 7)], fill=(220, 42, 42), width=2)

    # Full 12-point spine (never cuts across U-turns)
    for st in fp["stroke_keypoints"]:
        pts = [st["entry_pt"]] + st["body_samples"] + [st["exit_pt"]]
        scaled = [(p[0] * s, p[1] * s) for p in pts]
        if len(scaled) >= 2:
            draw.line(scaled, fill=(32, 172, 196), width=1)
        ex, ey = scaled[0]
        draw.ellipse([ex - 3.2, ey - 3.2, ex + 3.2, ey + 3.2], fill=(28, 168, 72), outline=(255, 255, 255))
        for tp in st["turn_pts"]:
            tx, ty = tp[0] * s, tp[1] * s
            draw.polygon([(tx, ty - 4), (tx + 4, ty), (tx, ty + 4), (tx - 4, ty)], fill=(240, 138, 24))
        ox, oy = scaled[-1]
        draw.rectangle([ox - 2.8, oy - 2.8, ox + 2.8, oy + 2.8], fill=(142, 56, 186))

    # Clean kangjian angle indicator in bottom-left margin with horizontal ref line
    kj = fp["style_keypoints"]["kangjian_deg"]
    rad = math.radians(kj)
    vx0, vy0 = 12, size - 14
    draw.line([(vx0, vy0), (vx0 + 44, vy0)], fill=(185, 180, 170), width=1)
    draw.line([(vx0, vy0), (vx0 + 44 * math.cos(rad), vy0 + 44 * math.sin(rad))], fill=(214, 148, 14), width=3)
    return img


def render_stage1_2_visual_pack(showcase_items, stage2_pairs, report_totals):
    W = 1600
    H = 990
    img = Image.new("RGB", (W, H), (247, 244, 236))
    draw = ImageDraw.Draw(img)

    f_title = syn.load_font(24, bold=True)
    f_sub = syn.load_font(14, bold=False)
    f_sec = syn.load_font(16, bold=True)
    f_sm = syn.load_font(12, bold=False)

    draw.rectangle([0, 0, W, 108], fill=(24, 28, 36))
    draw.text((28, 16), "Mogu Stage 1 & 2 Visual Agent Gate — 3-Layer Keypoints & Persistent Prior Optimization", fill=(248, 244, 234), font=f_title)
    draw.text((28, 52), "Stage 1 Fixes: Multi-scale NMS Turns | 12-pt True Spine | Clean 提/横 Separation | IDS-Aware Slots | Trimmed-Median 扛肩", fill=(196, 206, 220), font=f_sub)
    draw.text(
        (28, 76),
        f"Stage 2 Persistent Totals ({report_totals['glyphs_processed']:,} glyphs): RevFixed={report_totals['reversed_fixed']} | HV_Stab={report_totals['hv_stabilized']} | SubSeg={report_totals['corner_subseg']} | Hairpins={report_totals.get('hairpin_fixed',0)} | Wobble: {report_totals['wobble_before']:.1f}->{report_totals['wobble_after']:.1f}px",
        fill=(138, 218, 168),
        font=f_sub,
    )

    # Row 1: 6 diverse calligraphers with post-Stage-2 clean 3-layer feature-point overlay
    draw.rectangle([20, 122, W - 20, 150], fill=(236, 231, 220))
    draw.rectangle([20, 122, 28, 150], fill=(36, 98, 172))
    draw.text((38, 126), "Stage 1 Skeleton + Explicit 3-Layer Feature-Point Overlay (Post-Stage-2 Clean Geometry)", fill=(28, 28, 32), font=f_sec)

    tile = 216
    gap = 40
    for idx, item in enumerate(showcase_items[:6]):
        x = 34 + idx * (tile + gap)
        y = 164
        ov = draw_feature_point_overlay(item["glyph"], item["fp"], size=tile)
        img.paste(ov, (x, y))
        draw.rectangle([x, y, x + tile, y + tile], outline=(160, 154, 144), width=1)

        fp = item["fp"]
        sk = fp["structural_keypoints"]
        st = fp["style_keypoints"]
        op_map = {"⿰": "L-R", "⿲": "L-M-R", "⿱": "T-B", "⿳": "T-M-B", "single": "Core"}
        op_txt = op_map.get(sk["ids_operator"], "ENC")
        draw.text((x, y + tile + 6), f"{item['label']} 「{fp['char']}」 [{op_txt}]", fill=(24, 24, 28), font=f_sm)
        kj_txt = "无横画" if (st.get("has_horizontal_stroke") is False or (st.get("kangjian_deg_raw") is None and st.get("kangjian_deg", 0.0) == 0.0)) else f"{st['kangjian_deg']:+.1f}°"
        draw.text((x, y + tile + 23), f"中宫={sk['zhonggong_ratio']:.2f} 扛肩={kj_txt}", fill=(52, 82, 130), font=f_sm)
        draw.text((x, y + tile + 40), f"粗细={st['thick_thin_ratio']:.2f} 连笔={st['ligature_rate']:.2f} 顿挫={st['corner_pause_index']:.2f}", fill=(82, 82, 88), font=f_sm)
        draw.text((x, y + tile + 57), f"strokes={len(fp['stroke_keypoints'])} turns={sum(len(s['turn_pts']) for s in fp['stroke_keypoints'])} rev={st['reversed_strokes_count']}", fill=(24, 118, 66) if st["reversed_strokes_count"] == 0 else (186, 42, 42), font=f_sm)

    # Row 2: Stage 2 Clean Before vs Clean After on real defective glyphs (same rendering style!)
    y_sec2 = 472
    draw.rectangle([20, y_sec2, W - 20, y_sec2 + 28], fill=(236, 231, 220))
    draw.rectangle([20, y_sec2, 28, y_sec2 + 28], fill=(24, 118, 66))
    draw.text((38, y_sec2 + 4), "Stage 2 Prior Optimization Clean Before vs Clean After (Red=Reversed Stroke Fixed | Orange=Wobble Damped | Green=Preserved)", fill=(28, 28, 32), font=f_sec)

    pair_tile = 192
    for idx, pair in enumerate(stage2_pairs[:3]):
        bx = 34 + idx * 518
        by = y_sec2 + 44
        g_raw, g_opt, log, lbl = pair["raw"], pair["opt"], pair["log"], pair["label"]
        t_raw = syn.render_glyph_tile(g_raw, size=pair_tile, bg=(255, 253, 248), ink=(26, 24, 22))
        t_opt = syn.render_glyph_tile(g_opt, size=pair_tile, bg=(255, 253, 248), ink=(26, 24, 22))
        # Mark entry/exit of fixed strokes subtly on both so direction fix & smoothness are immediately verifiable
        s = pair_tile / 1000.0
        dr_raw = ImageDraw.Draw(t_raw)
        dr_opt = ImageDraw.Draw(t_opt)
        for st_r, st_o in zip(g_raw["strokes"], g_opt["strokes"]):
            pr_r, pr_o = st_r.get("profile", []), st_o.get("profile", [])
            if len(pr_r) < 3 or len(pr_o) < 3:
                continue
            pts_r = [(float(p["x"]) * s, float(p["y"]) * s) for p in pr_r]
            pts_o = [(float(p["x"]) * s, float(p["y"]) * s) for p in pr_o]
            if math.hypot(pts_r[0][0] - pts_o[-1][0], pts_r[0][1] - pts_o[-1][1]) < 4.0:
                dr_raw.line(pts_r, fill=(215, 42, 42), width=2)
                dr_raw.ellipse([pts_r[0][0] - 3, pts_r[0][1] - 3, pts_r[0][0] + 3, pts_r[0][1] + 3], fill=(215, 42, 42))
                dr_opt.line(pts_o, fill=(24, 152, 72), width=2)
                dr_opt.ellipse([pts_o[0][0] - 3, pts_o[0][1] - 3, pts_o[0][0] + 3, pts_o[0][1] + 3], fill=(24, 152, 72))

        img.paste(t_raw, (bx, by))
        img.paste(t_opt, (bx + pair_tile + 18, by))
        draw.rectangle([bx, by, bx + pair_tile, by + pair_tile], outline=(186, 42, 42), width=1)
        draw.rectangle([bx + pair_tile + 18, by, bx + 2 * pair_tile + 18, by + pair_tile], outline=(24, 118, 66), width=2)

        draw.text((bx, by + pair_tile + 8), f"Before · {lbl} 「{g_raw['char']}」", fill=(140, 36, 36), font=f_sm)
        draw.text((bx + pair_tile + 18, by + pair_tile + 8), f"After ({log['rule_mode']})", fill=(24, 118, 66), font=f_sm)
        draw.text(
            (bx, by + pair_tile + 26),
            f"revFixed={log['reversed_strokes_fixed']} | HV={log['hv_stabilized_strokes']} | wobble:{log['wobble_rms_before']:.1f}->{log['wobble_rms_after']:.1f}px | lig={log['ligatures_preserved']}",
            fill=(58, 58, 64),
            font=f_sm,
        )

    # Row 3: Master Private Stroke Bank summary cards
    y_sec3 = 774
    draw.rectangle([20, y_sec3, W - 20, y_sec3 + 28], fill=(236, 231, 220))
    draw.rectangle([20, y_sec3, 28, y_sec3 + 28], fill=(142, 56, 186))
    draw.text((38, y_sec3 + 4), "Master Private Stroke & Feature-Point Assets Extracted (Post-Stage-2 Production Pool)", fill=(28, 28, 32), font=f_sec)

    for idx, item in enumerate(showcase_items[:6]):
        cx = 34 + idx * 256
        cy = y_sec3 + 42
        draw.rectangle([cx, cy, cx + 240, cy + 144], fill=(255, 253, 248), outline=(190, 184, 174), width=1)
        draw.text((cx + 12, cy + 10), item["label"], fill=(26, 26, 30), font=f_sec)
        draw.text((cx + 12, cy + 38), f"Category: {item['script_category']}" + (f" ({item['substyle']})" if item["substyle"] else ""), fill=(42, 98, 172), font=f_sm)
        draw.text((cx + 12, cy + 58), f"Indexed Glyphs: {item['bank_glyphs']}", fill=(50, 50, 56), font=f_sm)
        draw.text((cx + 12, cy + 78), f"Master Strokes: {item['bank_strokes']}", fill=(50, 50, 56), font=f_sm)
        draw.text((cx + 12, cy + 98), f"Mean 扛肩: {item['mean_kj']:+.1f}° | 中宫: {item['mean_zg']:.2f}", fill=(65, 65, 72), font=f_sm)
        draw.text((cx + 12, cy + 118), f"Mode: {'Weak-DNA' if item['bank_glyphs'] <= 50 else 'Full-DNA'}", fill=(184, 102, 16) if item["bank_glyphs"] <= 50 else (24, 118, 66), font=f_sm)

    out_p = VIS_DIR / "stage1_2_keypoints_and_prior_gate.jpg"
    img.save(out_p, quality=92)
    return out_p


def render_stage2_zoom_proof(zoom_cases):
    """Dedicated 2x zoomed Before-vs-After proof sheet on real reversed & wavy stroke fixes."""
    W = 1600
    H = 700
    img = Image.new("RGB", (W, H), (247, 244, 236))
    draw = ImageDraw.Draw(img)
    f_t = syn.load_font(23, bold=True)
    f_sub = syn.load_font(14, bold=False)
    f_s = syn.load_font(12, bold=False)

    draw.rectangle([0, 0, W, 86], fill=(24, 28, 36))
    draw.text((24, 14), "Mogu Stage 2 Zoomed Before-vs-After Proof — Writing Direction & High-Frequency Wobble Fixes", fill=(248, 244, 234), font=f_t)
    draw.text((24, 50), "Top Row = Raw Before (Red=Reversed R->L/B->T, Orange=Wavy Spine) | Bottom Row = Stage 2 After (Green=L->R/T->B Fixed & Arch-Preserved)", fill=(138, 218, 168), font=f_sub)

    tile = 240
    for i, item in enumerate(zoom_cases[:6]):
        x = 24 + i * 260
        g_raw, g_opt, log, lbl = item["raw"], item["opt"], item["log"], item["label"]
        t_raw = syn.render_glyph_tile(g_raw, size=tile, bg=(255, 253, 248), ink=(30, 28, 26))
        t_opt = syn.render_glyph_tile(g_opt, size=tile, bg=(255, 253, 248), ink=(30, 28, 26))
        s = tile / 1000.0
        dr_r = ImageDraw.Draw(t_raw)
        dr_o = ImageDraw.Draw(t_opt)
        for st_r, st_o in zip(g_raw["strokes"], g_opt["strokes"]):
            pr_r, pr_o = st_r.get("profile", []), st_o.get("profile", [])
            if len(pr_r) < 3 or len(pr_o) < 3:
                continue
            pts_r = [(float(p["x"]) * s, float(p["y"]) * s) for p in pr_r]
            pts_o = [(float(p["x"]) * s, float(p["y"]) * s) for p in pr_o]
            is_rev = math.hypot(pts_r[0][0] - pts_o[-1][0], pts_r[0][1] - pts_o[-1][1]) < 4.0
            max_disp = max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(pts_r, pts_o)) if len(pts_r) == len(pts_o) else 0.0
            if is_rev:
                dr_r.line(pts_r, fill=(220, 38, 38), width=3)
                dr_r.ellipse([pts_r[0][0] - 4, pts_r[0][1] - 4, pts_r[0][0] + 4, pts_r[0][1] + 4], fill=(220, 38, 38))
                dr_o.line(pts_o, fill=(24, 162, 72), width=3)
                dr_o.ellipse([pts_o[0][0] - 4, pts_o[0][1] - 4, pts_o[0][0] + 4, pts_o[0][1] + 4], fill=(24, 162, 72))
            elif max_disp > 1.8:
                dr_r.line(pts_r, fill=(232, 132, 18), width=2)
                dr_o.line(pts_o, fill=(32, 148, 206), width=2)

        img.paste(t_raw, (x, 106))
        img.paste(t_opt, (x, 388))
        draw.rectangle([x, 106, x + tile, 106 + tile], outline=(186, 42, 42), width=2)
        draw.rectangle([x, 388, x + tile, 388 + tile], outline=(24, 118, 66), width=2)
        draw.text((x, 352), f"Before: {lbl} 「{g_raw['char']}」", fill=(150, 34, 34), font=f_s)
        draw.text((x, 634), f"After: revFix={log['reversed_strokes_fixed']} HV={log['hv_stabilized_strokes']}", fill=(24, 118, 66), font=f_s)
        draw.text((x, 652), f"wobble: {log['wobble_rms_before']:.1f}px -> {log['wobble_rms_after']:.1f}px", fill=(55, 55, 62), font=f_s)

    out_p = VIS_DIR / "stage2_prior_before_after_zoom.jpg"
    img.save(out_p, quality=92)
    return out_p


def _reconstruct_glyph_from_packed(g_idx, pts, st_off, st_len, st_act, g_off, ch):
    strokes = []
    s0_i, s1_i = int(g_off[g_idx]), int(g_off[g_idx + 1])
    for s in range(s0_i, s1_i):
        if st_act is not None and not st_act[s]:
            continue
        p0 = int(st_off[s])
        ln = int(st_len[s]) if st_len is not None else int(st_off[s + 1] - p0)
        if ln < 2:
            continue
        sub = pts[p0 : p0 + ln]
        prof = [
            {"x": round(float(r[0]), 2), "y": round(float(r[1]), 2), "r": round(float(r[2]), 2),
             "r_left": round(float(r[3]), 2), "r_right": round(float(r[4]), 2)}
            for r in sub
        ]
        strokes.append({"profile": prof})
    return {"char": ch, "strokes": strokes}


def render_stage2_curve_protection_proof(packed, pts_opt, st_act, st_len, g_si):
    """Re-render Stage 2 curve-protection proof (Shoujin 竖撇 & Seal 圆转) with clean union renderer."""
    targets = [
        ("huizong_shoujin_full", "夫", "瘦金·竖撇「夫」"),
        ("huizong_shoujin_full", "似", "瘦金·竖撇「似」"),
        ("huizong_shoujin_full", "光", "瘦金·竖撇「光」"),
        ("seal_lezhilun", "木", "乐志论·圆转「木」"),
        ("seal_lezhilun", "竹", "乐志论·圆转「竹」"),
        ("wuchangshuo_shiguwen", "子", "石鼓文·圆转「子」"),
    ]
    g_meta = packed["glyph_meta"]
    pts_raw = packed["pts"]
    st_off = packed["stroke_offsets"]
    g_off = packed["glyph_st_offsets"]

    found = []
    for cid_t, ch_t, lbl in targets:
        idx_f = next((i for i, m in enumerate(g_meta) if m["cid"] == cid_t and m["char"] == ch_t), None)
        if idx_f is None:
            continue
        g_raw = _reconstruct_glyph_from_packed(idx_f, pts_raw, st_off, None, None, g_off, ch_t)
        g_opt = _reconstruct_glyph_from_packed(idx_f, pts_opt, st_off, st_len, st_act, g_off, ch_t)
        hv_c = int(g_si[idx_f, 1])
        sub_c = int(g_si[idx_f, 2])
        hp_c = int(g_si[idx_f, 5])
        found.append((lbl, g_raw, g_opt, hv_c, sub_c, hp_c))

    if not found:
        return None
    W = 1600
    H = 600
    img = Image.new("RGB", (W, H), (247, 244, 236))
    draw = ImageDraw.Draw(img)
    f_t = syn.load_font(22, bold=True)
    f_s = syn.load_font(12, bold=False)

    draw.rectangle([0, 0, W, 62], fill=(24, 28, 36))
    draw.text((24, 16), "Stage 2 Curve-Protection & Union-Fill Proof — 竖撇 & Seal 圆转 (Zero White Cutouts)", fill=(248, 244, 234), font=f_t)

    tile = 216
    gap = 44
    for idx, (lbl, g_raw, g_opt, hv_c, sub_c, hp_c) in enumerate(found[:6]):
        x = 28 + idx * (tile + gap)
        t_raw = syn.render_glyph_tile(g_raw, size=tile, bg=(255, 253, 248), ink=(22, 20, 18))
        t_opt = syn.render_glyph_tile(g_opt, size=tile, bg=(255, 253, 248), ink=(22, 20, 18))
        img.paste(t_raw, (x, 78))
        img.paste(t_opt, (x, 336))
        draw.rectangle([x, 78, x + tile, 78 + tile], outline=(160, 154, 144), width=1)
        draw.rectangle([x, 336, x + tile, 336 + tile], outline=(24, 118, 66), width=2)
        draw.text((x, 300), f"Raw: {lbl}", fill=(60, 60, 66), font=f_s)
        draw.text((x, 558), f"After: HV={hv_c} sub={sub_c} hairpin={hp_c}", fill=(24, 118, 66), font=f_s)

    out_p = VIS_DIR / "stage2_curve_protection_proof.jpg"
    img.save(out_p, quality=92)
    return out_p


def main():
    import sys as _sys
    no_render = "--no-render" in _sys.argv
    ids_ops = load_chassis_ids_ops()
    ref_sc_map = s0.load_benchmark_stroke_counts()

    # 1. Load Stage-0-passing corpora via binary .npz cache (cold ~1.3s, warm ~30ms)
    packed = acc.load_or_build_packed_corpora(CORPUS_DIR, s0)
    pts_raw = packed["pts"]
    st_off = packed["stroke_offsets"]
    g_off = packed["glyph_st_offsets"]
    g_cat = packed["glyph_cat_id"]
    g_rsc = packed["glyph_ref_sc"]
    g_meta = packed["glyph_meta"]
    by_cid_meta = packed["cid_meta"]
    n_glyphs = len(g_meta)

    # 2. C++17 OpenMP Stage 2 Script-Specific Prior Optimization (~40ms for 1,500 glyphs!)
    pts_opt, st_act, st_len, g_si, g_sd = acc.run_stage2_prior_native(pts_raw, st_off, g_off, g_cat, g_rsc)

    # 3. C++17 OpenMP Stage 1 3-Layer Feature Extraction (~28ms for 1,500 glyphs!)
    st_cls, st_fl, st_sc, st_tr, st_sp12, st_b16, g_mac = acc.run_stage1_features_native(
        pts_opt, st_off, st_len, st_act, g_off, g_cat
    )

    # 4. Save Stage-2-cleaned binary cache for Stage 3 (eliminates redundant Stage 2 re-runs!)
    s2_cache_npz = acc.CACHE_DIR / "stage2_cleaned_latest.npz"
    s2_cache_meta = acc.CACHE_DIR / "stage2_cleaned_latest.json"
    np.savez(
        s2_cache_npz,
        pts=pts_opt,
        stroke_offsets=st_off,
        stroke_len=st_len,
        stroke_active=st_act,
        glyph_st_offsets=g_off,
        glyph_cat_id=g_cat,
        glyph_macro=g_mac,
    )
    s2_cache_meta.write_text(
        json.dumps({"glyph_meta": g_meta, "cid_meta": by_cid_meta}, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    # 5. Aggregate per-calligrapher outputs cleanly from C++ arrays
    by_cid_fps = defaultdict(list)
    by_cid_strokes = defaultdict(lambda: defaultdict(list))
    sample_glyphs = {}
    by_cat_report = defaultdict(lambda: {"glyphs": 0, "rev_fixed": 0, "hv_stab": 0, "lig_pres": 0})
    zoom_rev_by_cid = {}
    zoom_wob_by_cid = {}
    wob_b_list = []
    wob_a_list = []

    cls_names = acc.ID_TO_STROKE_CLASS

    for g_idx in range(n_glyphs):
        m = g_meta[g_idx]
        cid = m["cid"]
        cat = m["cat"]
        ch = m["char"]
        src_type = m["source_type"]
        rev_f = int(g_si[g_idx, 0])
        hv_s = int(g_si[g_idx, 1])
        sub_s = int(g_si[g_idx, 2])
        fp_s = int(g_si[g_idx, 3])
        lig_s = int(g_si[g_idx, 4])
        wb_g = float(g_sd[g_idx, 0])
        wa_g = float(g_sd[g_idx, 1])

        by_cat_report[cat]["glyphs"] += 1
        by_cat_report[cat]["rev_fixed"] += rev_f
        by_cat_report[cat]["hv_stab"] += hv_s
        by_cat_report[cat]["lig_pres"] += lig_s
        if wb_g > 0.0:
            wob_b_list.append(wb_g)
            wob_a_list.append(wa_g)

        s0_i, s1_i = int(g_off[g_idx]), int(g_off[g_idx + 1])
        stroke_kps = []
        pause_vals = []
        for s in range(s0_i, s1_i):
            c_id = int(st_cls[s])
            if c_id < 0:
                continue
            s_cls_name = cls_names[c_id]
            nt = int(st_fl[s, 0])
            chord = float(st_sc[s, 0])
            arc = float(st_sc[s, 1])
            ang = float(st_sc[s, 2])
            rm = float(st_sc[s, 3])
            pidx = float(st_sc[s, 4])
            if nt > 0:
                pause_vals.append(pidx)
            sp = st_sp12[s]
            entry_pt = [round(float(sp[0]), 1), round(float(sp[1]), 1)]
            exit_pt = [round(float(sp[33]), 1), round(float(sp[34]), 1)]
            body_samples = [[round(float(sp[3 * k]), 1), round(float(sp[3 * k + 1]), 1)] for k in range(1, 11)]
            press_env = [round(float(sp[3 * k + 2] / max(1.0, rm)), 3) for k in range(12)]
            turns = [[round(float(st_tr[s, 2 * t]), 1), round(float(st_tr[s, 2 * t + 1]), 1)] for t in range(nt)]
            stroke_kps.append({
                "stroke_idx": len(stroke_kps),
                "stroke_class": s_cls_name,
                "entry_pt": entry_pt,
                "body_samples": body_samples,
                "turn_pts": turns,
                "exit_pt": exit_pt,
                "pressure_envelope": press_env,
                "chord_angle_deg": round(ang, 2),
                "arc_chord_ratio": round(arc / max(1.0, chord), 3),
            })
            if chord >= 30.0:
                b16 = st_b16[s]
                by_cid_strokes[cid][s_cls_name].append({
                    "char": ch,
                    "source_type": src_type,
                    "chord": round(chord, 1),
                    "angle_deg": round(ang, 2),
                    "d_perp": [round(float(b16[k]), 4) for k in range(16)],
                    "r_norm": [round(float(b16[16 + k]), 3) for k in range(16)],
                    "r_left_norm": [round(float(b16[32 + k]), 3) for k in range(16)],
                    "r_right_norm": [round(float(b16[48 + k]), 3) for k in range(16)],
                    "r_mean": round(rm, 2),
                    "entry_pt": entry_pt,
                    "exit_pt": exit_pt,
                    "turn_count": nt,
                })

        if not stroke_kps:
            continue
        gm = g_mac[g_idx]
        x0, y0, x1, y1 = float(gm[0]), float(gm[1]), float(gm[2]), float(gm[3])
        bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
        op = ids_ops.get(ch, "single")
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        mid_x, mid_y = cx, cy
        if op in ("⿰", "⿲"):
            comp_slots = [
                {"slot_id": "left_radical", "bbox": [round(x0, 1), round(y0, 1), round(mid_x, 1), round(y1, 1)], "centroid": [round((x0 + mid_x) * 0.5, 1), round(cy, 1)]},
                {"slot_id": "right_radical", "bbox": [round(mid_x, 1), round(y0, 1), round(x1, 1), round(y1, 1)], "centroid": [round((mid_x + x1) * 0.5, 1), round(cy, 1)]},
            ]
        elif op in ("⿱", "⿳"):
            comp_slots = [
                {"slot_id": "top_radical", "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(mid_y, 1)], "centroid": [round(cx, 1), round((y0 + mid_y) * 0.5, 1)]},
                {"slot_id": "bottom_radical", "bbox": [round(x0, 1), round(mid_y, 1), round(x1, 1), round(y1, 1)], "centroid": [round(cx, 1), round((mid_y + y1) * 0.5, 1)]},
            ]
        else:
            comp_slots = [
                {"slot_id": "core_body", "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)], "centroid": [round(cx, 1), round(cy, 1)]},
            ]

        ref_sc = ref_sc_map.get(ch)
        kp = {
            "schema_version": "1.1.0",
            "char": ch,
            "calligrapher_id": cid,
            "script_category": cat,
            "substyle": m["substyle"],
            "structural_keypoints": {
                "ink_bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                "optical_centroid": [round(cx, 1), round(cy, 1)],
                "zhonggong_ratio": round(float(gm[4]), 3),
                "aspect_ratio": round(bw / bh, 3),
                "ids_operator": op,
                "component_slots": comp_slots,
                "benchmark_stroke_count": ref_sc,
                "stroke_count_delta": (len(stroke_kps) - ref_sc) if ref_sc is not None else None,
            },
            "stroke_keypoints": stroke_kps,
            "style_keypoints": {
                "kangjian_deg": round(float(gm[5]), 2),
                "thick_thin_ratio": round(float(gm[6]), 3),
                "ligature_rate": round(float(gm[7]), 3),
                "corner_pause_index": round(float(np.mean(pause_vals)), 3) if pause_vals else 1.0,
                "reversed_strokes_count": int(gm[8]),
                "wavy_strokes_count": int(gm[9]),
            },
            "provenance": {
                "source_type": src_type,
                "quality_grade": m["grade"],
                "visual_score": round(m["clarity"] * 100.0, 1),
                "stage2_rule": "orthodox_hv_prior" if cat in ("kai", "clerical", "seal") else "running_cursive_adaptive",
                "version": "0.0.25",
            },
        }
        by_cid_fps[cid].append(kp)

        if not no_render:
            if rev_f > 0 and (cid not in zoom_rev_by_cid or rev_f > zoom_rev_by_cid[cid][0]):
                zoom_rev_by_cid[cid] = (rev_f, cat, g_idx, m, kp["provenance"]["stage2_rule"], rev_f, hv_s, sub_s, fp_s, lig_s, wb_g, wa_g)
            delta_w = wb_g - wa_g
            if delta_w > 2.0 and (cid not in zoom_wob_by_cid or delta_w > zoom_wob_by_cid[cid][0]):
                zoom_wob_by_cid[cid] = (delta_w, cat, g_idx, m, kp["provenance"]["stage2_rule"], rev_f, hv_s, sub_s, fp_s, lig_s, wb_g, wa_g)
            if cid not in sample_glyphs and len(stroke_kps) >= 4:
                g_opt = _reconstruct_glyph_from_packed(g_idx, pts_opt, st_off, st_len, st_act, g_off, ch)
                sample_glyphs[cid] = (g_opt, kp)

    # Persist per-calligrapher feature-point banks & master private stroke banks
    summary = {}
    for cid, fps in by_cid_fps.items():
        meta = by_cid_meta[cid]
        def _trimmed_mean(vals, lo=10, hi=90):
            if not vals:
                return 0.0
            if len(vals) < 6:
                return float(np.median(vals))
            a = np.asarray(vals, dtype=float)
            p_lo, p_hi = np.percentile(a, [lo, hi])
            t = a[(a >= p_lo) & (a <= p_hi)]
            return float(np.mean(t)) if len(t) > 0 else float(np.median(a))

        # Flag explicit has_horizontal_stroke so downstream never confuses 'no horizontal' with 0.0° tilt
        for x in fps:
            sk = x["style_keypoints"]
            has_h = any(s.get("stroke_class") == "heng" for s in x.get("stroke_keypoints", [])) or (sk.get("kangjian_deg", 0.0) != 0.0)
            sk["has_horizontal_stroke"] = bool(has_h)
            sk["kangjian_deg_raw"] = sk["kangjian_deg"] if has_h else None

        kjs_all = [x["style_keypoints"]["kangjian_deg"] for x in fps if x["style_keypoints"]["has_horizontal_stroke"] and x["style_keypoints"]["kangjian_deg"] != 0.0]
        # Exclude extreme slant outliers (> 18° upward or > 10° downward) from calligrapher DNA mean
        kjs = [v for v in kjs_all if -18.0 <= v <= 10.0] or kjs_all
        zgs = [x["structural_keypoints"]["zhonggong_ratio"] for x in fps if 0.25 <= x["structural_keypoints"]["zhonggong_ratio"] <= 0.98]
        tts = [x["style_keypoints"]["thick_thin_ratio"] for x in fps if x["style_keypoints"]["thick_thin_ratio"] > 0.0]
        lgs = [x["style_keypoints"]["ligature_rate"] for x in fps]
        c_stats = {
            "kangjian_mean": round(float(np.median(kjs)), 2) if kjs else 0.0,
            "kangjian_var": round(float(np.var(kjs)), 2) if kjs else 0.0,
            "kangjian_valid_count": len(kjs),
            "kangjian_valid_pct": round(100.0 * len(kjs_all) / max(1, len(fps)), 1),
            "zhonggong_mean": round(_trimmed_mean(zgs), 3),
            "zhonggong_var": round(float(np.var(zgs)), 4) if zgs else 0.0,
            "thick_thin_mean": round(_trimmed_mean(tts), 3),
            "ligature_rate_mean": round(_trimmed_mean(lgs), 3),
            "weak_dna_mode": len(fps) <= 50,
        }
        (FP_DIR / f"{cid}.keypoints.json").write_text(
            json.dumps({
                "schema_version": "1.1.0",
                "calligrapher_id": cid,
                "calligrapher": meta["calligrapher"],
                "script_category": meta["script_category"],
                "substyle": meta["substyle"],
                "glyph_count": len(fps),
                "aggregate_stats": c_stats,
                "glyphs": fps,
            }, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

        stroke_bank = {}
        total_ms = 0
        for s_cls_k, items in by_cid_strokes[cid].items():
            items_sorted = sorted(items, key=lambda x: (0 if x["source_type"] == "authentic" else 1, -x["chord"]))[:60]
            stroke_bank[s_cls_k] = items_sorted
            total_ms += len(items_sorted)

        (MS_DIR / f"{cid}.strokes.json").write_text(
            json.dumps({
                "schema_version": "1.1.0",
                "calligrapher_id": cid,
                "script_category": meta["script_category"],
                "substyle": meta["substyle"],
                "total_master_strokes": total_ms,
                "by_stroke_class": stroke_bank,
            }, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        summary[cid] = (len(fps), total_ms, c_stats)

    report_totals = {
        "glyphs_processed": n_glyphs,
        "reversed_fixed": int(g_si[:, 0].sum()),
        "hv_stabilized": int(g_si[:, 1].sum()),
        "corner_subseg": int(g_si[:, 2].sum()),
        "frags_pruned": int(g_si[:, 3].sum()),
        "ligatures_preserved": int(g_si[:, 4].sum()),
        "hairpin_fixed": int(g_si[:, 5].sum()),
        "wobble_before": round(float(np.mean(wob_b_list)), 2) if wob_b_list else 0.0,
        "wobble_after": round(float(np.mean(wob_a_list)), 2) if wob_a_list else 0.0,
        "residual_reversed_after": int(g_mac[:, 8].sum()),
        "residual_wavy_after": int(g_mac[:, 9].sum()),
    }
    stage2_report = {
        "schema_version": "1.1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "calligraphers_indexed": len(summary),
        "feature_point_layers": 3,
        "glyphs_processed": report_totals["glyphs_processed"],
        "reversed_strokes_fixed": report_totals["reversed_fixed"],
        "hv_stabilized_strokes": report_totals["hv_stabilized"],
        "corner_subseg_stabilized": report_totals["corner_subseg"],
        "micro_fragments_pruned": report_totals["frags_pruned"],
        "hairpin_spikes_detangled": report_totals["hairpin_fixed"],
        "ligatures_preserved": report_totals["ligatures_preserved"],
        "wobble_rms_before_px": report_totals["wobble_before"],
        "wobble_rms_after_px": report_totals["wobble_after"],
        "residual_reversed_after": report_totals["residual_reversed_after"],
        "residual_wavy_after": report_totals["residual_wavy_after"],
        "by_category": dict(by_cat_report),
    }
    (REG_DIR / "stage2_prior_report.json").write_text(json.dumps(stage2_report, ensure_ascii=False, indent=2), encoding="utf-8")

    if not no_render:
        showcase_order = [
            ("ouyangxun_jiuchenggong", "欧阳询·九成宫"),
            ("sushi_hanshi", "苏轼·寒食帖"),
            ("sunguoting_shupu", "孙过庭·书谱"),
            ("huizong_shoujin_full", "宋徽宗·瘦金体"),
            ("caoquan_clerical", "汉隶·曹全碑"),
            ("seal_lezhilun", "篆书·乐志论"),
        ]
        showcase_items = []
        for cid, label in showcase_order:
            if cid not in sample_glyphs:
                continue
            g, kp = sample_glyphs[cid]
            meta = by_cid_meta[cid]
            n_g, n_ms, st = summary[cid]
            showcase_items.append({
                "cid": cid, "label": label,
                "script_category": meta["script_category"], "substyle": meta["substyle"],
                "glyph": g, "fp": kp, "bank_glyphs": n_g, "bank_strokes": n_ms,
                "mean_kj": st["kangjian_mean"], "mean_zg": st["zhonggong_mean"],
            })

        def _materialize_zoom(rec):
            _, cat_z, gi, mz, rmode, rf, hs, ss, fps_, ls, wbg, wag = rec
            g_raw = _reconstruct_glyph_from_packed(gi, pts_raw, st_off, None, None, g_off, mz["char"])
            g_opt = _reconstruct_glyph_from_packed(gi, pts_opt, st_off, st_len, st_act, g_off, mz["char"])
            log2 = {
                "rule_mode": rmode,
                "reversed_strokes_fixed": rf, "hv_stabilized_strokes": hs,
                "corner_subseg_stabilized": ss, "micro_fragments_pruned": fps_,
                "ligatures_preserved": ls, "wobble_rms_before": round(wbg, 2), "wobble_rms_after": round(wag, 2),
            }
            return {"raw": g_raw, "opt": g_opt, "log": log2, "label": f"{mz['work'].split('（')[0].split('(')[0].strip()[:6]}({cat_z})"}

        picked_zoom = []
        for cid_z, rec in sorted(zoom_rev_by_cid.items(), key=lambda kv: -kv[1][0])[:2]:
            picked_zoom.append(_materialize_zoom(rec))
        for cid_z, rec in sorted(zoom_wob_by_cid.items(), key=lambda kv: -kv[1][0]):
            if len(picked_zoom) >= 6:
                break
            picked_zoom.append(_materialize_zoom(rec))

        vis_p = render_stage1_2_visual_pack(showcase_items, picked_zoom[:3], report_totals)
        zoom_p = render_stage2_zoom_proof(picked_zoom)
        curve_p = render_stage2_curve_protection_proof(packed, pts_opt, st_act, st_len, g_si)
        print(f"[Stage 1-2] Visual packs -> {vis_p}, {zoom_p}, {curve_p}")

    print(f"[Stage 1-2] Built feature-point banks & master stroke banks for {len(summary)} calligraphers (C++17 native).")
    print(f"[Stage 2] RevFixed={report_totals['reversed_fixed']} | HV_Stab={report_totals['hv_stabilized']} | SubSeg={report_totals['corner_subseg']} | Hairpins={report_totals['hairpin_fixed']} | FragsPruned={report_totals['frags_pruned']} | Wobble={report_totals['wobble_before']:.2f}->{report_totals['wobble_after']:.2f}px | ResRev={report_totals['residual_reversed_after']} ResWavy={report_totals['residual_wavy_after']}")


if __name__ == "__main__":
    main()
