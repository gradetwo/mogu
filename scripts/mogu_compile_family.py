#!/usr/bin/env python3
"""
Mogu End-to-End Production Font Family Compiler (`scripts/mogu_compile_family.py`)

Connects `mogu_os_engine.py` (Layer 0 + Layer 1 + Layer 2 + TPS + Overrides) directly to
compiled OpenType TrueType (TTF) and WOFF2 fonts with:
  - True 2D multi-config brush-tip & corner sculpting (C++17 `mogu_sculpt_stroke_polygon`)
  - Per-stroke positive-winding `skia-pathops` boolean union (zero crossing pinholes)
  - Curvature-preserving TrueType quadratic B-spline (`qCurveTo`) contour fitting
  - 6-weight optical family: Light (300), Text (400), Regular (400), Medium (500), Display (600), Bold (700)
  - Full style-matched Latin (A-Z, a-z), Numerals (0-9 tnum/pnum), & 22 CJK Punctuation (+ 14 .vert)
  - Complete OpenType tables: OS/2 v4, vhea/vmtx, gasp (0x000A), bilingual name (0x0409 + 0x0804),
    GSUB (vert, calt, ss01, pnum, tnum) & GPOS (palt, halt, vpal, vhal, kern)
  - Multi-core parallel glyph compilation for 6,763+ GB2312 / Big5 L1 production builds
"""
import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pathops
from fontTools.fontBuilder import FontBuilder
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.pens.recordingPen import RecordingPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import newTable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import mogu_latin_punct as lp
import mogu_native as nat
import mogu_os_engine as eng
import mogu_os_synthesize as syn

UPM = 1000
ASCENT = 880
DESCENT = -120

# 6-weight optical family configuration (true optical size engineering)
WEIGHT_PROFILES = {
    "Light": {
        "usWeightClass": 300,
        "r_scale": 0.74,
        "min_r": 5.2,
        "contrast_boost": 0.96,
        "zhonggong_open": 0.0,
        "dense_damp": 0.96,
        "optical_size": 18,
        "fs_bold": False,
        "zh_style": "细体",
    },
    "Text": {
        "usWeightClass": 400,
        "r_scale": 1.02,
        "min_r": 6.8,
        "contrast_boost": 0.86,
        "zhonggong_open": 0.04,
        "dense_damp": 0.94,
        "optical_size": 14,
        "fs_bold": False,
        "zh_style": "正文",
    },
    "Regular": {
        "usWeightClass": 400,
        "r_scale": 1.00,
        "min_r": 5.8,
        "contrast_boost": 1.00,
        "zhonggong_open": 0.0,
        "dense_damp": 0.96,
        "optical_size": 24,
        "fs_bold": False,
        "zh_style": "常规",
    },
    "Medium": {
        "usWeightClass": 500,
        "r_scale": 1.12,
        "min_r": 6.2,
        "contrast_boost": 1.02,
        "zhonggong_open": 0.0,
        "dense_damp": 0.92,
        "optical_size": 28,
        "fs_bold": False,
        "zh_style": "中等",
    },
    "Display": {
        "usWeightClass": 600,
        "r_scale": 0.96,
        "min_r": 4.6,
        "contrast_boost": 1.20,
        "zhonggong_open": 0.0,
        "dense_damp": 0.95,
        "optical_size": 72,
        "fs_bold": False,
        "zh_style": "展示",
    },
    "Bold": {
        "usWeightClass": 700,
        "r_scale": 1.24,
        "min_r": 6.6,
        "contrast_boost": 1.00,
        "zhonggong_open": 0.0,
        "dense_damp": 0.84,
        "optical_size": 32,
        "fs_bold": True,
        "zh_style": "粗体",
    },
}

CALT_HIGH_FREQ = list("的一是不了在人有我他这个们中来上大为和国")

CALLIG_ZH_NAMES = {
    "huizong_shoujin_full": "墨骨瘦金",
    "huizong_nongfang_scarce40": "墨骨秾芳瘦金",
    "ouyangxun_jiuchenggong": "墨骨欧楷九成宫",
    "caoquan_clerical": "墨骨汉隶曹全碑",
    "sushi_hanshi": "墨骨苏轼寒食帖",
    "zhaozhiqian_clerical_pilot8": "墨骨赵之谦碑隶",
}


def get_charset(mode, chassis_map, mmh):
    if mode == "gb2312":
        chars = []
        seen = set()
        for hi in range(0xB0, 0xF8):
            for lo in range(0xA1, 0xFF):
                try:
                    ch = bytes([hi, lo]).decode("gb2312")
                    if ch in mmh and ch not in seen:
                        chars.append(ch)
                        seen.add(ch)
                except Exception:
                    pass
        return chars
    if mode == "big5_l1":
        chars = []
        seen = set()
        for hi in range(0xA4, 0xC7):
            for lo in list(range(0x40, 0x7F)) + list(range(0xA1, 0xFF)):
                try:
                    ch = bytes([hi, lo]).decode("big5")
                    if ch in mmh and ch not in seen:
                        chars.append(ch)
                        seen.add(ch)
                except Exception:
                    pass
        return chars
    return list("山殿水明清風和春芳庭中仲晴烛柏梅舟鬼鹿革语铁门马天地元人日月木火土金一二三四五六七八九十")


# ---------------------------------------------------------------------------
# Curvature-Preserving Quadratic B-Spline (qCurveTo) Contour Pipeline
# ---------------------------------------------------------------------------

def _signed_area(pts):
    n = len(pts)
    if n < 3:
        return 0.0
    a = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        a += x0 * y1 - x1 * y0
    return 0.5 * a


def _rdp_open(pts, eps):
    """Ramer-Douglas-Peucker simplification for an open polyline."""
    if len(pts) <= 2:
        return pts
    x0, y0 = pts[0]
    x1, y1 = pts[-1]
    dx, dy = x1 - x0, y1 - y0
    ln2 = dx * dx + dy * dy
    max_d2 = -1.0
    idx = 0
    for i in range(1, len(pts) - 1):
        px, py = pts[i]
        if ln2 < 1e-9:
            d2 = (px - x0) ** 2 + (py - y0) ** 2
        else:
            t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / ln2))
            qx, qy = x0 + t * dx, y0 + t * dy
            d2 = (px - qx) ** 2 + (py - qy) ** 2
        if d2 > max_d2:
            max_d2 = d2
            idx = i
    if max_d2 > eps * eps:
        left = _rdp_open(pts[: idx + 1], eps)
        right = _rdp_open(pts[idx:], eps)
        return left[:-1] + right
    return [pts[0], pts[-1]]


def _simplify_closed_contour(pts, eps=1.15):
    """Simplify a closed polygon contour while preserving sharp corners."""
    # Deduplicate consecutive near-identical points
    clean = []
    for p in pts:
        if not clean or math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 0.6:
            clean.append(p)
    if len(clean) >= 2 and math.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) <= 0.6:
        clean.pop()
    if len(clean) < 3:
        return clean

    # Split at the two farthest vertices for stable closed-loop RDP
    n = len(clean)
    p0 = clean[0]
    far_i = max(range(1, n), key=lambda i: (clean[i][0] - p0[0]) ** 2 + (clean[i][1] - p0[1]) ** 2)
    h1 = _rdp_open(clean[: far_i + 1], eps)
    h2 = _rdp_open(clean[far_i:] + [clean[0]], eps)
    merged = h1[:-1] + h2[:-1]
    return merged if len(merged) >= 3 else clean


def _emit_quad_contour(pen, pts, corner_cos_thresh=0.72):
    """
    Emit a TrueType contour using true quadratic B-splines (`qCurveTo`) on smooth spans
    while preserving sharp corners (chisel cuts, square shoulders, hooks) as exact on-curve vertices.
    """
    n = len(pts)
    if n < 3:
        return
    # Identify sharp corners: dot(u_prev, u_next) < corner_cos_thresh (turning angle > ~44 deg)
    corners = []
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_cur = pts[i]
        p_next = pts[(i + 1) % n]
        v0x, v0y = p_cur[0] - p_prev[0], p_cur[1] - p_prev[1]
        v1x, v1y = p_next[0] - p_cur[0], p_next[1] - p_cur[1]
        l0, l1 = math.hypot(v0x, v0y), math.hypot(v1x, v1y)
        if l0 < 1e-6 or l1 < 1e-6:
            corners.append(i)
            continue
        dot = (v0x * v1x + v0y * v1y) / (l0 * l1)
        if dot < corner_cos_thresh:
            corners.append(i)

    def _ipt(p):
        return (int(round(p[0])), int(round(p[1])))

    if not corners:
        # Pure smooth closed curve: all vertices act as quadratic off-curve B-spline controls
        # with implied on-curve midpoints (standard TrueType qCurveTo(..., None))
        pen.qCurveTo(*[_ipt(p) for p in pts], None)
        pen.closePath()
        return

    # Rotate so contour starts at first sharp corner
    c0 = corners[0]
    pen.moveTo(_ipt(pts[c0]))
    for ci_idx in range(len(corners)):
        a = corners[ci_idx]
        b = corners[(ci_idx + 1) % len(corners)]
        # Collect interior points strictly between corner a and corner b
        span = []
        k = (a + 1) % n
        while k != b:
            span.append(pts[k])
            k = (k + 1) % n
        end_pt = _ipt(pts[b])
        if not span:
            pen.lineTo(end_pt)
        else:
            # Smooth span between two sharp corners -> true quadratic B-spline!
            pen.qCurveTo(*[_ipt(p) for p in span], end_pt)
    pen.closePath()


def pathops_to_tt_glyph(sk_path, min_outer_area=110.0, min_hole_area=200.0):
    """
    Convert a `skia-pathops` unioned Path into a TrueType glyph with:
      - Guaranteed TrueType winding (outer CW area < 0, hole CCW area > 0 in Y-up)
      - Micro-speck & micro-pinhole scrubbing (<200 sq u holes dropped; real counters preserved)
      - Curvature-preserving quadratic B-spline (`qCurveTo`) contour fitting
    Returns (TTGlyph, bounds_tuple_or_None).
    """
    pen = TTGlyphPen(None)
    if sk_path is None:
        return pen.glyph(), None

    rec = RecordingPen()
    sk_path.draw(rec)

    raw_contours = []
    cur = []
    for op, args in rec.value:
        if op == "moveTo":
            if len(cur) >= 3:
                raw_contours.append(cur)
            cur = [args[0]]
        elif op == "lineTo":
            cur.append(args[0])
        elif op == "qCurveTo":
            # Flatten any quadratic segments cleanly if present
            cur.append(args[-1])
        elif op == "curveTo":
            cur.append(args[-1])
        elif op == "closePath":
            if len(cur) >= 3:
                raw_contours.append(cur)
            cur = []
    if len(cur) >= 3:
        raw_contours.append(cur)

    if not raw_contours:
        return pen.glyph(), None

    # Determine contour containment (even-odd nesting depth) to guarantee exact TrueType winding
    # Skia pathops after fix_winding/union outputs CCW (area > 0) for outer, CW (area < 0) for holes
    # (or vice-versa); we verify directly using bounding-box + point-in-polygon parity!
    parsed = []
    for c in raw_contours:
        a = _signed_area(c)
        if abs(a) < min_outer_area:
            continue
        xs = [p[0] for p in c]
        ys = [p[1] for p in c]
        parsed.append({"pts": c, "area": a, "abs_area": abs(a), "bbox": (min(xs), min(ys), max(xs), max(ys))})

    if not parsed:
        return pen.glyph(), None

    def _pip(px, py, poly):
        inside = False
        m = len(poly)
        j = m - 1
        for i in range(m):
            xi, yi = poly[i]
            xj, yj = poly[j]
            if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi):
                inside = not inside
            j = i
        return inside

    # Sort largest area first so holes test only against strictly larger contours
    parsed.sort(key=lambda d: d["abs_area"], reverse=True)
    x_min, y_min, x_max, y_max = 1e9, 1e9, -1e9, -1e9
    emitted = 0

    for i, item in enumerate(parsed):
        # Compute nesting depth using one interior test vertex
        tx, ty = item["pts"][0]
        depth = 0
        for j in range(i):
            bx0, by0, bx1, by1 = parsed[j]["bbox"]
            if bx0 <= tx <= bx1 and by0 <= ty <= by1:
                if _pip(tx, ty, parsed[j]["pts"]):
                    depth += 1
        is_hole = (depth % 2 == 1)
        if is_hole and item["abs_area"] < min_hole_area:
            continue
        pts = _simplify_closed_contour(item["pts"], eps=1.15)
        if len(pts) < 3:
            continue
        a_s = _signed_area(pts)
        # TrueType winding in Y-up: outer = CW (area < 0), hole = CCW (area > 0)
        if (not is_hole and a_s > 0.0) or (is_hole and a_s < 0.0):
            pts = list(reversed(pts))
        _emit_quad_contour(pen, pts)
        emitted += 1
        for px, py in pts:
            if px < x_min: x_min = px
            if py < y_min: y_min = py
            if px > x_max: x_max = px
            if py > y_max: y_max = py

    ttg = pen.glyph()
    if emitted > 0 and ttg.numberOfContours > 0:
        ttg.recalcBounds(None)
        bounds = (ttg.xMin, ttg.yMin, ttg.xMax, ttg.yMax)
    else:
        bounds = None
    return ttg, bounds


def _stroke_to_pathops(st, wp, n_strokes=8):
    """
    Sculpt a single stroke via C++17 `mogu_sculpt_stroke_polygon` and simplify
    to uniform positive winding via `skia-pathops` (zero crossing pinholes).
    """
    pr = st.get("profile", [])
    if len(pr) < 2:
        return None

    r_scale = float(wp["r_scale"])
    min_r = float(wp["min_r"])
    contrast = float(wp.get("contrast_boost", 1.0))
    zg_open = float(wp.get("zhonggong_open", 0.0))
    dense_damp = float(wp.get("dense_damp", 1.0))
    if n_strokes >= 14 and dense_damp < 1.0:
        r_scale *= max(dense_damp, 1.0 - (1.0 - dense_damp) * min(1.0, (n_strokes - 12) / 10.0))

    n = len(pr)
    pts = np.empty((n, 2), dtype=np.float64)
    rl = np.empty(n, dtype=np.float64)
    rr = np.empty(n, dtype=np.float64)

    # Compute mean radius for contrast modulation (Display sharpens thin/thick; Text evens it out)
    raw_rs = [float(pt.get("r", 12.0)) for pt in pr]
    med_r = float(np.median(raw_rs)) if raw_rs else 12.0

    for i, pt in enumerate(pr):
        x = float(pt["x"])
        y = float(pt["y"])
        if zg_open > 1e-4:
            # Subtle Text-optical counter expansion around glyph center (500, 500)
            x = 500.0 + (x - 500.0) * (1.0 + zg_open)
            y = 500.0 + (y - 500.0) * (1.0 + zg_open)
        pts[i, 0] = x
        pts[i, 1] = ASCENT - y  # Convert Y-down skeleton -> Y-up TTF

        base_l = float(pt.get("left_r", pt.get("r", 12.0)))
        base_r = float(pt.get("right_r", pt.get("r", 12.0)))
        if abs(contrast - 1.0) > 1e-3 and med_r > 1e-3:
            base_l = med_r + (base_l - med_r) * contrast
            base_r = med_r + (base_r - med_r) * contrast
        rl[i] = max(min_r, min(46.0, base_l * r_scale))
        rr[i] = max(min_r, min(46.0, base_r * r_scale))

    entry_style = st.get("entry_style", "round_hidden")
    exit_style = st.get("exit_style", "round_stop")
    corner_bevel = float(st.get("corner_bevel", 0.22))
    chisel_angle = float(st.get("chisel_angle_deg", 45.0))
    if contrast > 1.05:
        corner_bevel = min(0.45, corner_bevel * 1.15)

    poly = nat.sculpt_stroke_polygon(pts, rl, rr, entry_style, exit_style, corner_bevel, chisel_angle)
    if poly.shape[0] < 3:
        return None

    sk_p = pathops.Path()
    sk_p.moveTo(float(poly[0, 0]), float(poly[0, 1]))
    for i in range(1, poly.shape[0]):
        sk_p.lineTo(float(poly[i, 0]), float(poly[i, 1]))
    sk_p.close()
    try:
        return pathops.simplify(sk_p, fix_winding=True)
    except Exception:
        return None


def _glyph_record_to_tt(g_rec, wp):
    sts = g_rec.get("strokes", [])
    n_st = len(sts)
    if n_st == 0:
        return None, None
    paths = []
    for st in sts:
        sp = _stroke_to_pathops(st, wp, n_strokes=n_st)
        if sp is not None:
            paths.append(sp)
    if not paths:
        return None, None
    unioned = pathops.Path()
    pathops.union(paths, unioned.getPen(), fix_winding=True)
    return pathops_to_tt_glyph(unioned)


def _make_calt_variant(g_rec):
    """Create a subtle calligraphic contextual alternate (.alt1) for repeated adjacent characters."""
    g2 = copy.deepcopy(g_rec)
    ch = g2.get("char", "一")
    h = int(hashlib.sha256((ch + "_alt1").encode("utf-8")).hexdigest()[:8], 16)
    ang = math.radians((((h % 200) / 200.0) * 2.0 - 1.0) * 1.4)
    dx = (((h >> 8) % 200) / 200.0 * 2.0 - 1.0) * 10.0
    dy = (((h >> 16) % 200) / 200.0 * 2.0 - 1.0) * 10.0
    sc = 1.0 + (((h >> 24) % 200) / 200.0 * 2.0 - 1.0) * 0.025
    ca, sa = math.cos(ang), math.sin(ang)
    for st in g2.get("strokes", []):
        for p in st.get("profile", []):
            rx, ry = (p["x"] - 500.0) * sc, (p["y"] - 500.0) * sc
            p["x"] = round(max(45.0, min(955.0, 500.0 + dx + rx * ca - ry * sa)), 2)
            p["y"] = round(max(45.0, min(955.0, 500.0 + dy + rx * sa + ry * ca)), 2)
    return g2


# ---------------------------------------------------------------------------
# Multiprocessing Worker Context for High-Speed 6,763+ Compilation
# ---------------------------------------------------------------------------
_W_CTX = {}


def _init_worker(cid, wp, chassis_map, mmh, eff_dna, base, atom_bank, verbatim_map, rad_bank, overrides):
    _W_CTX["cid"] = cid
    _W_CTX["wp"] = wp
    _W_CTX["chassis_map"] = chassis_map
    _W_CTX["mmh"] = mmh
    _W_CTX["eff_dna"] = eff_dna
    _W_CTX["base"] = base
    _W_CTX["atom_bank"] = atom_bank
    _W_CTX["verbatim_map"] = verbatim_map
    _W_CTX["rad_bank"] = rad_bank
    _W_CTX["overrides"] = overrides


def _compile_char_worker(ch):
    ctx = _W_CTX
    g_rec = eng.solve_character(
        ch, ctx["cid"], ctx["chassis_map"], ctx["mmh"], ctx["eff_dna"],
        ctx["base"], ctx["atom_bank"], ctx["verbatim_map"], ctx["rad_bank"], ctx["overrides"],
    )
    if not g_rec or not g_rec.get("strokes"):
        return None
    tier = g_rec.get("provenance_tier", "unknown")
    ttg, bounds = _glyph_record_to_tt(g_rec, ctx["wp"])
    if ttg is None:
        return None
    alt_res = None
    if ch in CALT_HIGH_FREQ:
        g_alt = _make_calt_variant(g_rec)
        ttg_a, bounds_a = _glyph_record_to_tt(g_alt, ctx["wp"])
        if ttg_a is not None:
            alt_res = (ttg_a, bounds_a)
    return (ch, tier, ttg, bounds, alt_res)


def _build_opentype_features(vert_map, calt_pairs):
    lines = []
    if vert_map:
        lines.append("feature vert {")
        for src, dst in sorted(vert_map.items()):
            lines.append(f"    sub {src} by {dst};")
        lines.append("} vert;")

    if calt_pairs:
        lines.append("feature calt {")
        for gname, alt_name in calt_pairs:
            lines.append(f"    sub {gname} {gname}' by {alt_name};")
        lines.append("} calt;")
        lines.append("feature salt {")
        for gname, alt_name in calt_pairs:
            lines.append(f"    sub {gname} by {alt_name};")
        lines.append("} salt;")

    lines.append("feature pnum {")
    lines.append("    sub digit1 by digit1.pnum;")
    lines.append("} pnum;")

    lines.append("feature tnum {")
    lines.append("    sub digit1.pnum by digit1;")
    lines.append("} tnum;")

    lines.append("feature ss01 {")
    lines.append("    sub period by middot;")
    lines.append("} ss01;")

    # Horizontal & vertical punctuation squeeze (palt / halt / vpal / vhal)
    lines.append("feature palt {")
    for gn in ("ideographicperiod", "fullwidthcomma", "ideographiccomma", "fullwidthcolon", "fullwidthsemicolon"):
        lines.append(f"    pos {gn} <0 0 -300 0>;")
    for gn in ("cornerbracketleft", "whitecornerbracketleft", "fullwidthparenleft", "anglebracketleft", "lenticularleft"):
        lines.append(f"    pos {gn} <-300 0 -300 0>;")
    for gn in ("cornerbracketright", "whitecornerbracketright", "fullwidthparenright", "anglebracketright", "lenticularright"):
        lines.append(f"    pos {gn} <0 0 -300 0>;")
    lines.append("} palt;")

    lines.append("feature halt {")
    for gn in ("ideographicperiod", "fullwidthcomma", "ideographiccomma"):
        lines.append(f"    pos {gn} <0 0 -500 0>;")
    lines.append("} halt;")

    lines.append("feature vpal {")
    for gn in ("ideographicperiod.vert", "fullwidthcomma.vert", "ideographiccomma.vert"):
        lines.append(f"    pos {gn} <0 0 0 -300>;")
    lines.append("} vpal;")

    lines.append("feature vhal {")
    for gn in ("ideographicperiod.vert", "fullwidthcomma.vert", "ideographiccomma.vert"):
        lines.append(f"    pos {gn} <0 0 0 -500>;")
    lines.append("} vhal;")

    # Latin optical kerning pairs
    kern_pairs = [
        ("A", "V", -55), ("V", "A", -55), ("A", "W", -45), ("W", "A", -45),
        ("A", "T", -50), ("T", "A", -50), ("T", "o", -45), ("T", "a", -45),
        ("T", "e", -45), ("V", "o", -40), ("V", "a", -40), ("W", "o", -35),
        ("Y", "o", -50), ("Y", "a", -50), ("L", "T", -55), ("L", "Y", -55),
        ("L", "V", -50), ("F", "A", -45), ("P", "A", -45), ("r", "a", -20),
    ]
    lines.append("feature kern {")
    for a, b, val in kern_pairs:
        lines.append(f"    pos {a} {b} {val};")
    lines.append("} kern;")
    return "\n".join(lines) + "\n"


def compile_weight(cid, weight_name, chars, chassis_map, mmh, eff_dna, base, atom_bank, verbatim_map, rad_bank, overrides, out_dir, workers=0):
    t0 = time.perf_counter()
    wp = WEIGHT_PROFILES[weight_name]
    r_scale = wp["r_scale"]
    target_r = float(atom_bank.get("glyph_r_median_u", 18.0)) if atom_bank else 18.0

    glyph_order = [".notdef"]
    cmap = {}
    glyf = {".notdef": TTGlyphPen(None).glyph()}
    hmtx = {".notdef": (500, 0)}
    vmtx = {".notdef": (1000, 0)}

    # 1. Build style-matched Latin, Numerals, ASCII punct & Full CJK Punctuation (+ .vert)
    nc_order, nc_cmap, nc_glyf, nc_hmtx, nc_vmtx, vert_map = lp.build_non_cjk_glyphs(
        r_scale=r_scale, path_to_tt_fn=pathops_to_tt_glyph, target_r=target_r
    )
    glyph_order.extend(nc_order)
    cmap.update(nc_cmap)
    glyf.update(nc_glyf)
    hmtx.update(nc_hmtx)
    vmtx.update(nc_vmtx)

    # 2. Solve + Sculpt + Union + Fit Quadratic B-Splines for all CJK characters
    tier_counts = {}
    calt_pairs = []

    use_mp = (workers > 1) or (workers == 0 and len(chars) >= 250 and (os.cpu_count() or 1) >= 2)
    n_workers = workers if workers > 0 else min(os.cpu_count() or 1, 4)

    if use_mp:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(cid, wp, chassis_map, mmh, eff_dna, base, atom_bank, verbatim_map, rad_bank, overrides),
        ) as ex:
            results_iter = list(ex.map(_compile_char_worker, chars, chunksize=max(8, len(chars) // (n_workers * 8))))
    else:
        _init_worker(cid, wp, chassis_map, mmh, eff_dna, base, atom_bank, verbatim_map, rad_bank, overrides)
        results_iter = [_compile_char_worker(ch) for ch in chars]

    for res in results_iter:
        if res is None:
            continue
        ch, tier, ttg, bounds, alt_res = res
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        gname = f"uni{ord(ch):04X}"
        lsb = int(round(bounds[0])) if bounds is not None else 0
        tsb = int(round(ASCENT - bounds[3])) if bounds is not None else 120
        glyph_order.append(gname)
        cmap[ord(ch)] = gname
        glyf[gname] = ttg
        hmtx[gname] = (UPM, lsb)
        vmtx[gname] = (UPM, tsb)

        if alt_res is not None:
            ttg_a, bounds_a = alt_res
            alt_name = f"{gname}.alt1"
            lsb_a = int(round(bounds_a[0])) if bounds_a is not None else 0
            tsb_a = int(round(ASCENT - bounds_a[3])) if bounds_a is not None else 120
            glyph_order.append(alt_name)
            glyf[alt_name] = ttg_a
            hmtx[alt_name] = (UPM, lsb_a)
            vmtx[alt_name] = (UPM, tsb_a)
            calt_pairs.append((gname, alt_name))

    fam_en = f"Mogu OS {cid.replace('_', ' ').title()}"
    fam_zh = CALLIG_ZH_NAMES.get(cid, fam_en)
    ps_name = f"MoguOS-{cid}-{weight_name}".replace("_", "")

    fb = FontBuilder(UPM, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyf)
    fb.setupHorizontalMetrics(hmtx)
    fb.setupHorizontalHeader(ascent=ASCENT, descent=DESCENT)

    # Vertical metrics (vhea + vmtx) for authentic CJK vertical typesetting
    fb.setupVerticalMetrics(vmtx)
    fb.setupVerticalHeader(ascent=500, descent=-500)

    # Bilingual English (0x0409) + Simplified Chinese (0x0804) name table
    fb.setupNameTable({
        "familyName": fam_en,
        "styleName": weight_name,
        "uniqueFontIdentifier": f"{ps_name};0.0.25",
        "fullName": f"{fam_en} {weight_name}",
        "psName": ps_name,
        "version": "Version 0.0.25",
    })
    nt = fb.font["name"]
    nt.setName(fam_zh, 1, 3, 1, 0x0804)
    nt.setName(wp["zh_style"], 2, 3, 1, 0x0804)
    nt.setName(f"{fam_zh} {wp['zh_style']}", 4, 3, 1, 0x0804)

    fs_sel = (1 << 5) if wp["fs_bold"] else (1 << 6)
    fb.setupOS2(
        version=4,
        usWeightClass=wp["usWeightClass"],
        sTypoAscender=ASCENT,
        sTypoDescender=DESCENT,
        usWinAscent=ASCENT,
        usWinDescent=abs(DESCENT),
        fsSelection=fs_sel,
    )
    fb.setupPost()
    fb.font["head"].flags |= 0x000B  # Integer scaling + baseline at y=0 + lsb at x=0
    if wp["fs_bold"]:
        fb.font["head"].macStyle |= 0x01

    # gasp table: symmetric smoothing (0x000A) across all ppem sizes
    gasp = newTable("gasp")
    gasp.gaspRange = {0xFFFF: 0x000A}
    fb.font["gasp"] = gasp

    # OpenType GSUB/GPOS layout features
    fea_text = _build_opentype_features(vert_map, calt_pairs)
    addOpenTypeFeaturesFromString(fb.font, fea_text)

    out_dir.mkdir(parents=True, exist_ok=True)
    ttf_path = out_dir / f"{ps_name}.ttf"
    fb.save(str(ttf_path))

    woff2_kb = None
    try:
        fb.font.flavor = "woff2"
        w2_path = out_dir / f"{ps_name}.woff2"
        fb.save(str(w2_path))
        woff2_kb = round(w2_path.stat().st_size / 1024.0, 1)
    except Exception:
        pass

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "calligrapher": cid,
        "weight": weight_name,
        "usWeightClass": wp["usWeightClass"],
        "optical_size": wp["optical_size"],
        "glyph_count": len(glyph_order),
        "cjk_count": sum(tier_counts.values()),
        "tier_counts": tier_counts,
        "calt_alternates": len(calt_pairs),
        "vert_alternates": len(vert_map),
        "ttf_path": str(ttf_path.relative_to(ROOT)) if ttf_path.is_relative_to(ROOT) else str(ttf_path),
        "ttf_kb": round(ttf_path.stat().st_size / 1024.0, 1),
        "woff2_kb": woff2_kb,
        "elapsed_sec": elapsed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calligrapher", default="ouyangxun_jiuchenggong")
    ap.add_argument("--charset", choices=["proof", "gb2312", "big5_l1"], default="proof")
    ap.add_argument("--weights", default="Light,Text,Regular,Medium,Display,Bold")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap for fast testing")
    ap.add_argument("--workers", type=int, default=0, help="Worker processes (0=auto)")
    ap.add_argument("--out-dir", default="", help="Optional custom output directory relative to repo root")
    args = ap.parse_args()

    cid = args.calligrapher
    chassis_map = eng.load_chassis_map()
    mmh = syn.load_mmh_medians()
    dna = json.loads((eng.CALLIG_DIR / f"{cid}.json").read_text(encoding="utf-8"))
    base_name = dna["inherits_base"].split("/")[-1]
    base = json.loads((eng.BASES_DIR / f"{base_name}.json").read_text(encoding="utf-8"))
    atom_bank = syn.load_atom_bank(cid)
    verbatim_map = eng.load_verbatim_map(cid)
    rad_bank = eng.load_radical_bank(cid)
    overrides = eng.load_overrides(cid)
    eff_dna = eng.empirical_bayes_dna(dna, base, len(verbatim_map))

    chars = get_charset(args.charset, chassis_map, mmh)
    if args.limit > 0:
        chars = chars[:args.limit]

    out_dir = (ROOT / args.out_dir) if args.out_dir else (ROOT / "fonts" / "os_family")
    results = []
    for wn in [w.strip() for w in args.weights.split(",") if w.strip() in WEIGHT_PROFILES]:
        r = compile_weight(
            cid, wn, chars, chassis_map, mmh, eff_dna, base, atom_bank,
            verbatim_map, rad_bank, overrides, out_dir, workers=args.workers,
        )
        results.append(r)
        print(
            f"  [{wn:7s}] w={r['usWeightClass']} glyphs={r['glyph_count']} "
            f"ttf={r['ttf_kb']}KB woff2={r['woff2_kb']}KB time={r['elapsed_sec']}s tiers={r['tier_counts']}"
        )

    report_path = ROOT / "features" / "os_family_build_report.json"
    report_path.write_text(json.dumps({
        "calligrapher": cid,
        "charset": args.charset,
        "requested_chars": len(chars),
        "weights_built": results,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()
