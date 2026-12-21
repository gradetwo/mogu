#!/usr/bin/env python3
"""
Mogu Masters Batch Refinement Pipeline (Self-Contained):
Refines freshly extracted master corpora (Zhao Mengfu Chibi, Wang Xizhi Kuaixue,
Han Yiying Stele, and Zhao Zhiqian Pilot) using the Mogu geometric & calligraphic prior stack:
  1. Margin dust, seal-fleck, isolated rubbing-speck, and adjacent-column margin cluster pruning.
  2. Collinear & corner-touching broken-stroke stitching (with overlap micro-stub cleanup).
  3. Script-calibrated axial tautness (single-mode arch on H/V, smoothing on diagonals) & radius spike smoothing.
  4. Intra-glyph width harmony & parallel horizontal tilt alignment.
  5. Ink-centroid optical em-square framing & ink density equalization.
  6. Zero-drift bezier_nodes & arc-length parameter synchronization.
"""
import copy
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
OUT = Path("/working_dir/c_5909c37f92c7c998/artifacts/file_generation/ttl=63d/output")

TARGETS = [
    # (filename, script, max_gap, hv_alpha, diag_alpha, max_r, target_r_range)
    ("mogu_running_chibi_zhaomengfu.jsonl",  "running",  38.0, 0.50, 0.52, 47.5, (16.0, 29.0)),
    ("mogu_running_kuaixue_wangxizhi.jsonl", "running",  36.0, 0.45, 0.48, 47.5, (16.0, 28.0)),
    ("mogu_clerical_yiying_40.jsonl",        "clerical", 42.0, 0.82, 0.70, 44.0, (18.0, 28.0)),
    ("zhaozhiqian_clerical8_pilot.jsonl",    "clerical", 40.0, 0.80, 0.68, 44.0, (18.0, 28.0)),
]


def stroke_arc_and_ink(st):
    pr = st.get("profile", [])
    if not pr:
        return 0.0, 0.0
    if len(pr) == 1:
        r = float(pr[0].get("r", 10.0))
        return 0.0, math.pi * r * r
    arc = 0.0
    ink = 0.0
    for i in range(len(pr) - 1):
        ds = math.hypot(pr[i + 1]["x"] - pr[i]["x"], pr[i + 1]["y"] - pr[i]["y"])
        rm = 0.5 * (float(pr[i].get("r", 10.0)) + float(pr[i + 1].get("r", 10.0)))
        arc += ds
        ink += ds * 2.0 * max(1.0, rm)
    return arc, ink


def unit_vec(p0, p1):
    dx, dy = p1["x"] - p0["x"], p1["y"] - p0["y"]
    n = math.hypot(dx, dy)
    return (dx / n, dy / n) if n > 1e-6 else (0.0, 0.0)


def prune_margin_clusters_and_specks(g):
    """Prune adjacent-column margin intrusion clusters, rubbing flecks, and overlapping micro-stubs."""
    sts = g.get("strokes", [])
    if len(sts) < 2:
        return 0
    pts_list = [np.array([(p["x"], p["y"]) for p in st.get("profile", [])], dtype=float) for st in sts]
    arcs, inks = [], []
    for st in sts:
        arc, ink = stroke_arc_and_ink(st)
        arcs.append(arc)
        inks.append(ink)
    tot_ink = max(1.0, sum(inks))

    # Pairwise stroke distance matrix
    n = len(sts)
    dmat = np.full((n, n), 1e9, dtype=float)
    for i in range(n):
        if len(pts_list[i]) == 0:
            continue
        dmat[i, i] = 0.0
        for j in range(i + 1, n):
            if len(pts_list[j]) == 0:
                continue
            d = float(np.linalg.norm(pts_list[i][:, None, :] - pts_list[j][None, :, :], axis=-1).min())
            dmat[i, j] = dmat[j, i] = d

    # 1. Connected-component cluster check (adjacent-column intrusion in vertical rubbings)
    adj_thresh = 105.0
    visited = [False] * n
    clusters = []
    for i in range(n):
        if visited[i] or len(pts_list[i]) == 0:
            continue
        comp = []
        stack = [i]
        visited[i] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in range(n):
                if not visited[v] and dmat[u, v] <= adj_thresh:
                    visited[v] = True
                    stack.append(v)
        clusters.append(comp)

    drop_set = set()
    if len(clusters) >= 2:
        c_inks = [sum(inks[i] for i in c) for c in clusters]
        main_idx = int(np.argmax(c_inks))
        main_frac = c_inks[main_idx] / tot_ink
        main_pts = np.vstack([pts_list[i] for i in clusters[main_idx]])
        if main_frac >= 0.62:
            for ci, comp in enumerate(clusters):
                if ci == main_idx:
                    continue
                c_frac = c_inks[ci] / tot_ink
                c_pts = np.vstack([pts_list[i] for i in comp])
                gap = float(np.linalg.norm(c_pts[:, None, :] - main_pts[None, :, :], axis=-1).min())
                cx, cy = float(c_pts[:, 0].mean()), float(c_pts[:, 1].mean())
                near_edge = (cx < 190.0 or cx > 810.0 or cy > 870.0)
                if (near_edge and gap > 135.0 and c_frac < 0.22) or (gap > 175.0 and c_frac < 0.14):
                    drop_set.update(comp)

    # 2. Individual speck / margin-fleck / overlapping micro-stub pruning
    for i in range(n):
        if i in drop_set:
            continue
        if len(pts_list[i]) < 2:
            drop_set.add(i)
            continue
        others = [dmat[i, j] for j in range(n) if j != i and j not in drop_set and len(pts_list[j]) >= 2]
        if not others:
            continue
        md = min(others)
        ifrac = inks[i] / tot_ink
        cx, cy = float(pts_list[i][:, 0].mean()), float(pts_list[i][:, 1].mean())
        in_margin = (cx < 90.0 or cx > 910.0 or cy < 90.0 or cy > 910.0)

        # Protect legitimate interior calligraphic dots (e.g. top dot of 之/言/立/主)
        is_interior_dot = (180.0 <= cx <= 820.0 and 65.0 <= cy <= 860.0 and md < 165.0 and ifrac >= 0.008)
        cond_a = (not is_interior_dot and arcs[i] < 28.0 and ifrac < 0.022 and md > 78.0)
        cond_b = (not is_interior_dot and ifrac < 0.050 and md > 128.0)
        cond_c = (in_margin and ifrac < 0.045 and md > 45.0)
        cond_d = (arcs[i] < 14.0 and ifrac < 0.012 and md < 6.0 and (n - len(drop_set)) > 3)
        if cond_a or cond_b or cond_c or cond_d:
            drop_set.add(i)

    if drop_set and len(drop_set) < n:
        g["strokes"] = [sts[i] for i in range(n) if i not in drop_set]
        return len(drop_set)
    return 0


def stitch_broken_strokes(g, max_gap, script):
    """Iteratively stitch collinear or corner-touching broken stroke fragments."""
    sts = g.get("strokes", [])
    if len(sts) < 2:
        return 0
    stitched = 0
    changed = True
    while changed and len(sts) >= 2:
        changed = False
        best = None
        best_cost = 1e9
        arcs = [stroke_arc_and_ink(s)[0] for s in sts]
        for i in range(len(sts)):
            pi = sts[i].get("profile", [])
            if len(pi) < 2:
                continue
            for j in range(len(sts)):
                if i == j:
                    continue
                pj = sts[j].get("profile", [])
                if len(pj) < 2:
                    continue
                for rev_j in (False, True):
                    p_j_seq = list(reversed(pj)) if rev_j else pj
                    p_ei, p_sj = pi[-1], p_j_seq[0]
                    d = math.hypot(p_sj["x"] - p_ei["x"], p_sj["y"] - p_ei["y"])
                    if d > max_gap:
                        continue
                    ti = unit_vec(pi[max(0, len(pi) - 3)], pi[-1])
                    tj = unit_vec(p_j_seq[0], p_j_seq[min(len(p_j_seq) - 1, 2)])
                    cos_t = ti[0] * tj[0] + ti[1] * tj[1]
                    if d > 3.0:
                        tb = unit_vec(p_ei, p_sj)
                        cos_b1 = ti[0] * tb[0] + ti[1] * tb[1]
                        cos_b2 = tb[0] * tj[0] + tb[1] * tj[1]
                    else:
                        cos_b1, cos_b2 = 1.0, 1.0

                    min_cos = 0.58 if rev_j else 0.40
                    min_br = 0.50 if rev_j else 0.34
                    touch_ok = (d < 13.0 and cos_t > (0.42 if rev_j else 0.15))
                    collinear_ok = (cos_t > min_cos and cos_b1 > min_br and cos_b2 > min_br)
                    # Running script corner-fragment merge: short fragment directly touching a bend
                    corner_frag_ok = (
                        script == "running" and not rev_j and d < 11.0
                        and min(arcs[i], arcs[j]) < 78.0 and cos_t > -0.35
                    )
                    if touch_ok or collinear_ok or corner_frag_ok:
                        cost = d - 16.0 * cos_t + (6.0 if rev_j else 0.0)
                        if cost < best_cost:
                            best_cost = cost
                            best = (i, j, rev_j)
        if best is not None:
            i, j, rev_j = best
            pi = sts[i]["profile"]
            pj = list(reversed(sts[j]["profile"])) if rev_j else sts[j]["profile"]
            d = math.hypot(pj[0]["x"] - pi[-1]["x"], pj[0]["y"] - pi[-1]["y"])
            merged = list(pi)
            if d > 14.0:
                mid = {
                    "s": 0.5,
                    "x": round(0.5 * (pi[-1]["x"] + pj[0]["x"]), 2),
                    "y": round(0.5 * (pi[-1]["y"] + pj[0]["y"]), 2),
                    "r": round(0.5 * (float(pi[-1].get("r", 12.0)) + float(pj[0].get("r", 12.0))), 3),
                    "r_left": round(0.5 * (float(pi[-1].get("r_left", pi[-1].get("r", 12.0))) + float(pj[0].get("r_left", pj[0].get("r", 12.0)))), 3),
                    "r_right": round(0.5 * (float(pi[-1].get("r_right", pi[-1].get("r", 12.0))) + float(pj[0].get("r_right", pj[0].get("r", 12.0)))), 3),
                    "pressure": round(0.5 * (float(pi[-1].get("pressure", 0.5)) + float(pj[0].get("pressure", 0.5))), 3),
                }
                merged.append(mid)
            merged.extend(pj)
            sts[i]["profile"] = merged
            sts.pop(j)
            stitched += 1
            changed = True
    g["strokes"] = sts
    return stitched


def split_arms(prof, angle_thresh=42.0):
    n = len(prof)
    if n < 3:
        return [(0, n - 1)]
    cuts = [0]
    for k in range(1, n - 1):
        v1 = unit_vec(prof[k - 1], prof[k])
        v2 = unit_vec(prof[k], prof[k + 1])
        cos_a = max(-1.0, min(1.0, v1[0] * v2[0] + v1[1] * v2[1]))
        if math.degrees(math.acos(cos_a)) > angle_thresh:
            cuts.append(k)
    cuts.append(n - 1)
    return [(cuts[idx], cuts[idx + 1]) for idx in range(len(cuts) - 1) if cuts[idx + 1] - cuts[idx] >= 2]


def tauten_strokes(g, script, hv_alpha, diag_alpha, max_r):
    arch_cap = 0.06 if script == "clerical" else 0.095
    for st in g.get("strokes", []):
        prof = st.get("profile", [])
        n = len(prof)
        if n < 3:
            continue
        for _ in range(2):
            nx_list = [p["x"] for p in prof]
            ny_list = [p["y"] for p in prof]
            for k in range(1, n - 1):
                d1 = math.hypot(prof[k]["x"] - prof[k - 1]["x"], prof[k]["y"] - prof[k - 1]["y"])
                d2 = math.hypot(prof[k + 1]["x"] - prof[k]["x"], prof[k + 1]["y"] - prof[k]["y"])
                v1 = unit_vec(prof[k - 1], prof[k])
                v2 = unit_vec(prof[k], prof[k + 1])
                cos_a = max(-1.0, min(1.0, v1[0] * v2[0] + v1[1] * v2[1]))
                if math.degrees(math.acos(cos_a)) > 30.0 and min(d1, d2) < 28.0:
                    nx_list[k] = round(0.25 * prof[k - 1]["x"] + 0.50 * prof[k]["x"] + 0.25 * prof[k + 1]["x"], 2)
                    ny_list[k] = round(0.25 * prof[k - 1]["y"] + 0.50 * prof[k]["y"] + 0.25 * prof[k + 1]["y"], 2)
            for k in range(1, n - 1):
                prof[k]["x"], prof[k]["y"] = nx_list[k], ny_list[k]

        for i0, i1 in split_arms(prof, angle_thresh=42.0):
            if i1 - i0 < 2:
                continue
            p0, p1 = prof[i0], prof[i1]
            dx, dy = p1["x"] - p0["x"], p1["y"] - p0["y"]
            chord = math.hypot(dx, dy)
            if chord < 36.0:
                continue
            ux, uy = dx / chord, dy / chord
            nx, ny = -uy, ux
            ang = abs(math.degrees(math.atan2(dy, dx)))
            is_h = (ang <= 19.0 or ang >= 161.0)
            is_v = (73.0 <= ang <= 107.0)

            ts, ds = [], []
            for k in range(i0, i1 + 1):
                rx, ry = prof[k]["x"] - p0["x"], prof[k]["y"] - p0["y"]
                ts.append((rx * ux + ry * uy) / chord)
                ds.append(rx * nx + ry * ny)

            if is_h or is_v:
                num = sum(4.0 * t * (1.0 - t) * d for t, d in zip(ts[1:-1], ds[1:-1]))
                den = sum((4.0 * t * (1.0 - t)) ** 2 for t in ts[1:-1])
                arch_a = (num / den) if den > 1e-6 else 0.0
                max_a = arch_cap * chord
                arch_a = max(-max_a, min(max_a, arch_a))
                for il, k in enumerate(range(i0 + 1, i1), start=1):
                    t = max(0.0, min(1.0, ts[il]))
                    d_t = 4.0 * arch_a * t * (1.0 - t)
                    tx = p0["x"] + t * chord * ux + d_t * nx
                    ty = p0["y"] + t * chord * uy + d_t * ny
                    prof[k]["x"] = round(prof[k]["x"] * (1.0 - hv_alpha) + tx * hv_alpha, 2)
                    prof[k]["y"] = round(prof[k]["y"] * (1.0 - hv_alpha) + ty * hv_alpha, 2)
            else:
                for _ in range(2):
                    xs = [prof[k]["x"] for k in range(i0, i1 + 1)]
                    ys = [prof[k]["y"] for k in range(i0, i1 + 1)]
                    for il in range(1, len(xs) - 1):
                        k = i0 + il
                        sx = 0.25 * xs[il - 1] + 0.50 * xs[il] + 0.25 * xs[il + 1]
                        sy = 0.25 * ys[il - 1] + 0.50 * ys[il] + 0.25 * ys[il + 1]
                        prof[k]["x"] = round(prof[k]["x"] * (1.0 - diag_alpha) + sx * diag_alpha, 2)
                        prof[k]["y"] = round(prof[k]["y"] * (1.0 - diag_alpha) + sy * diag_alpha, 2)

        rs = [float(p.get("r", 14.0)) for p in prof]
        for k in range(1, n - 1):
            med = sorted([rs[k - 1], rs[k], rs[k + 1]])[1]
            if abs(rs[k] - med) > 0.35 * max(4.0, med):
                rs[k] = 0.5 * rs[k] + 0.5 * med
        sm_r = list(rs)
        for k in range(1, n - 1):
            sm_r[k] = 0.2 * rs[k - 1] + 0.6 * rs[k] + 0.2 * rs[k + 1]
        for k, p in enumerate(prof):
            old_r = max(1e-4, float(p.get("r", 14.0)))
            new_r = max(2.2, min(max_r, sm_r[k]))
            ratio = new_r / old_r
            p["r"] = round(new_r, 3)
            p["r_left"] = round(max(1.5, min(max_r, float(p.get("r_left", old_r)) * ratio)), 3)
            p["r_right"] = round(max(1.5, min(max_r, float(p.get("r_right", old_r)) * ratio)), 3)


def harmonize_widths_and_tilts(g, script):
    sts = g.get("strokes", [])
    if len(sts) < 2:
        return 0, 0
    w_adj = t_adj = 0

    med_rs = [float(np.median([p.get("r", 14.0) for p in st.get("profile", [])])) for st in sts if st.get("profile")]
    if med_rs:
        g_med = float(np.median(med_rs))
        lo, hi = 0.58 * g_med, 1.48 * g_med
        for st in sts:
            pr = st.get("profile", [])
            if not pr:
                continue
            sr = float(np.median([p.get("r", 14.0) for p in pr]))
            if sr < lo or sr > hi:
                target = max(lo, min(hi, sr))
                scale = 0.65 * (target / max(1.0, sr)) + 0.35
                for p in pr:
                    p["r"] = round(float(p["r"]) * scale, 3)
                    p["r_left"] = round(float(p.get("r_left", p["r"])) * scale, 3)
                    p["r_right"] = round(float(p.get("r_right", p["r"])) * scale, 3)
                w_adj += 1

    h_arms = []
    for st in sts:
        pr = st.get("profile", [])
        if len(pr) < 2:
            continue
        dx, dy = pr[-1]["x"] - pr[0]["x"], pr[-1]["y"] - pr[0]["y"]
        if math.hypot(dx, dy) < 60.0:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        if -25.0 <= ang <= 25.0:
            h_arms.append((st, ang))
    if len(h_arms) >= 2:
        angs = [a for _, a in h_arms]
        if (max(angs) - min(angs)) > 11.0:
            med_ang = float(np.median(angs))
            pull = 0.78 if script == "clerical" else 0.58
            for st, ang in h_arms:
                diff = med_ang - ang
                if abs(diff) > 3.5:
                    rot = math.radians(diff * pull)
                    ca, sa = math.cos(rot), math.sin(rot)
                    pr = st["profile"]
                    mx = 0.5 * (pr[0]["x"] + pr[-1]["x"])
                    my = 0.5 * (pr[0]["y"] + pr[-1]["y"])
                    for p in pr:
                        rx, ry = p["x"] - mx, p["y"] - my
                        p["x"] = round(mx + rx * ca - ry * sa, 2)
                        p["y"] = round(my + rx * sa + ry * ca, 2)
                    t_adj += 1
    return w_adj, t_adj


def optical_frame_and_density(g, script, max_r, target_r_range):
    """Frame glyph using ink-weighted centroid so visual balance and QA centroid align."""
    sts = g.get("strokes", [])
    pts = [p for st in sts for p in st.get("profile", [])]
    if not pts:
        return
    xs_lo = [p["x"] - float(p.get("r", 10.0)) for p in pts]
    xs_hi = [p["x"] + float(p.get("r", 10.0)) for p in pts]
    ys_lo = [p["y"] - float(p.get("r", 10.0)) for p in pts]
    ys_hi = [p["y"] + float(p.get("r", 10.0)) for p in pts]
    x0, x1 = min(xs_lo), max(xs_hi)
    y0, y1 = min(ys_lo), max(ys_hi)
    w, h = max(10.0, x1 - x0), max(10.0, y1 - y0)

    # Compute ink-weighted centroid
    wx = wy = wsum = 0.0
    for st in sts:
        pr = st.get("profile", [])
        for i in range(len(pr) - 1):
            ds = math.hypot(pr[i + 1]["x"] - pr[i]["x"], pr[i + 1]["y"] - pr[i]["y"])
            rm = 0.5 * (float(pr[i].get("r", 10.0)) + float(pr[i + 1].get("r", 10.0)))
            wt = max(1.0, ds * rm)
            wx += 0.5 * (pr[i]["x"] + pr[i + 1]["x"]) * wt
            wy += 0.5 * (pr[i]["y"] + pr[i + 1]["y"]) * wt
            wsum += wt
    icx = (wx / wsum) if wsum > 0 else 0.5 * (x0 + x1)
    icy = (wy / wsum) if wsum > 0 else 0.5 * (y0 + y1)

    target_span = 760.0 if script == "clerical" else 740.0
    cur_span = max(w, h)
    scale = max(0.82, min(1.20, target_span / cur_span))
    if 0.92 <= scale <= 1.08 and x0 >= 75.0 and x1 <= 925.0 and y0 >= 75.0 and y1 <= 925.0:
        scale = 1.0

    # Shift ink-centroid toward (500, 500) while keeping bbox safely inside [55, 945]
    dx = 500.0 - icx
    dy = 500.0 - icy
    # Clamp translation so scaled bbox stays within [55, 945]
    new_x0 = 500.0 + (x0 - icx) * scale
    new_x1 = 500.0 + (x1 - icx) * scale
    new_y0 = 500.0 + (y0 - icy) * scale
    new_y1 = 500.0 + (y1 - icy) * scale
    tx, ty = 500.0, 500.0
    if new_x0 < 55.0:
        tx += (55.0 - new_x0)
    elif new_x1 > 945.0:
        tx -= (new_x1 - 945.0)
    if new_y0 < 55.0:
        ty += (55.0 - new_y0)
    elif new_y1 > 945.0:
        ty -= (new_y1 - 945.0)

    for p in pts:
        p["x"] = round(max(35.0, min(965.0, tx + (p["x"] - icx) * scale)), 2)
        p["y"] = round(max(35.0, min(965.0, ty + (p["y"] - icy) * scale)), 2)
        if scale != 1.0:
            r_sc = max(0.88, min(1.12, scale))
            p["r"] = round(min(max_r, float(p["r"]) * r_sc), 3)
            p["r_left"] = round(min(max_r, float(p.get("r_left", p["r"])) * r_sc), 3)
            p["r_right"] = round(min(max_r, float(p.get("r_right", p["r"])) * r_sc), 3)

    mean_r = float(np.mean([p["r"] for p in pts]))
    r_lo, r_hi = target_r_range
    if mean_r < r_lo or mean_r > r_hi:
        t_r = max(r_lo, min(r_hi, mean_r))
        rf = max(0.80, min(1.24, t_r / max(1.0, mean_r)))
        for p in pts:
            p["r"] = round(max(2.2, min(max_r, float(p["r"]) * rf)), 3)
            p["r_left"] = round(max(1.5, min(max_r, float(p.get("r_left", p["r"])) * rf)), 3)
            p["r_right"] = round(max(1.5, min(max_r, float(p.get("r_right", p["r"])) * rf)), 3)


def sync_stroke_full(st, idx):
    pr = st.get("profile", [])
    if len(pr) < 2:
        return
    dists = [0.0]
    for i in range(1, len(pr)):
        dists.append(dists[-1] + math.hypot(pr[i]["x"] - pr[i - 1]["x"], pr[i]["y"] - pr[i - 1]["y"]))
    tot = max(1e-6, dists[-1])
    for i, p in enumerate(pr):
        p["s"] = round(dists[i] / tot, 4)

    n = len(pr)
    idxs = list(range(n)) if n <= 5 else sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})
    bn = []
    for k_pos, i in enumerate(idxs):
        p = pr[i]
        pt = [round(p["x"], 2), round(p["y"], 2)]
        p_prev = pr[max(0, i - 1)]
        p_next = pr[min(n - 1, i + 1)]
        tx = (p_next["x"] - p_prev["x"]) * 0.25
        ty = (p_next["y"] - p_prev["y"]) * 0.25
        h_in = [round(pt[0] - tx, 2), round(pt[1] - ty, 2)] if k_pos > 0 else pt
        h_out = [round(pt[0] + tx, 2), round(pt[1] + ty, 2)] if k_pos < len(idxs) - 1 else pt
        bn.append({"p": pt, "in": h_in, "out": h_out})
    st["bezier_nodes"] = bn
    if "stroke_id" in st:
        st["stroke_id"] = idx + 1


def render_glyph_pil(g, size=240):
    S2 = size * 2
    scale = S2 / 1000.0
    img = Image.new("RGB", (S2, S2), (246, 241, 230))
    dr = ImageDraw.Draw(img)
    m = int(60 * scale)
    dr.rectangle([m, m, S2 - m, S2 - m], outline=(228, 218, 200), width=2)
    dr.line([(S2 // 2, m), (S2 // 2, S2 - m)], fill=(235, 226, 210), width=1)
    dr.line([(m, S2 // 2), (S2 - m, S2 // 2)], fill=(235, 226, 210), width=1)

    ink = (22, 19, 16)
    for st in g.get("strokes", []):
        pr = st.get("profile", [])
        n = len(pr)
        if n < 2:
            continue
        left_pts, right_pts = [], []
        for i, p in enumerate(pr):
            x, y = float(p["x"]) * scale, float(p["y"]) * scale
            rl = max(1.0, float(p.get("r_left", p.get("r", 10.0))) * scale)
            rr = max(1.0, float(p.get("r_right", p.get("r", 10.0))) * scale)
            if i == 0:
                dx, dy = float(pr[1]["x"]) - float(p["x"]), float(pr[1]["y"]) - float(p["y"])
            elif i == n - 1:
                dx, dy = float(p["x"]) - float(pr[n - 2]["x"]), float(p["y"]) - float(pr[n - 2]["y"])
            else:
                dx = float(pr[i + 1]["x"]) - float(pr[i - 1]["x"])
                dy = float(pr[i + 1]["y"]) - float(pr[i - 1]["y"])
            norm = math.hypot(dx, dy)
            nx, ny = (-dy / norm, dx / norm) if norm > 1e-6 else (0.0, -1.0)
            left_pts.append((x + nx * rl, y + ny * rl))
            right_pts.append((x - nx * rr, y - ny * rr))
        poly = left_pts + list(reversed(right_pts))
        if len(poly) >= 3:
            dr.polygon(poly, fill=ink)
        for p in (pr[0], pr[-1]):
            x, y = float(p["x"]) * scale, float(p["y"]) * scale
            r = max(1.0, float(p.get("r", 10.0)) * scale)
            dr.ellipse([x - r, y - r, x + r, y + r], fill=ink)

    return img.resize((size, size), Image.Resampling.LANCZOS)


def main():
    picks = [
        ("mogu_running_chibi_zhaomengfu.jsonl", 5),    # 之
        ("mogu_running_chibi_zhaomengfu.jsonl", 7),    # 七
        ("mogu_running_chibi_zhaomengfu.jsonl", 56),   # 之 (12s)
        ("mogu_running_kuaixue_wangxizhi.jsonl", 14),  # margin line
        ("mogu_running_kuaixue_wangxizhi.jsonl", 15),  # adjacent-col intrusion
        ("mogu_clerical_yiying_40.jsonl", 11),         # 魯
    ]

    before_snaps = []
    for fn, idx in picks:
        gs = [json.loads(l) for l in open(CORPUS / fn, encoding="utf-8") if l.strip()]
        before_snaps.append((gs[idx].get("char", "?"), copy.deepcopy(gs[idx])))

    summary = []
    for fn, script, max_gap, hv_a, diag_a, max_r, r_rng in TARGETS:
        p = CORPUS / fn
        gs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        st_before = sum(len(g.get("strokes", [])) for g in gs)
        stitched_tot = pruned_tot = width_tot = tilt_tot = 0
        for g in gs:
            pruned_tot += prune_margin_clusters_and_specks(g)
            stitched_tot += stitch_broken_strokes(g, max_gap, script)
            tauten_strokes(g, script, hv_a, diag_a, max_r)
            wa, ta = harmonize_widths_and_tilts(g, script)
            width_tot += wa
            tilt_tot += ta
            optical_frame_and_density(g, script, max_r, r_rng)
            for idx, st in enumerate(g.get("strokes", [])):
                sync_stroke_full(st, idx)
        st_after = sum(len(g.get("strokes", [])) for g in gs)
        with open(p, "w", encoding="utf-8") as f:
            for g in gs:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
        row = {
            "corpus": fn,
            "glyphs": len(gs),
            "strokes_before": st_before,
            "strokes_after": st_after,
            "stitched": stitched_tot,
            "specks_pruned": pruned_tot,
            "widths_harmonized": width_tot,
            "tilts_harmonized": tilt_tot,
        }
        summary.append(row)
        print(row)

    after_snaps = []
    for fn, idx in picks:
        gs = [json.loads(l) for l in open(CORPUS / fn, encoding="utf-8") if l.strip()]
        after_snaps.append((gs[idx].get("char", "?"), copy.deepcopy(gs[idx])))

    S = 240
    sheet = Image.new("RGB", (S * 6, S * 2), (246, 241, 230))
    dr = ImageDraw.Draw(sheet)
    for i, (ch, g) in enumerate(before_snaps):
        sheet.paste(render_glyph_pil(g, size=S), (i * S, 0))
        dr.rectangle([i * S, 0, (i + 1) * S - 1, S - 1], outline=(210, 200, 185))
        dr.text((i * S + 8, 6), f"BEFORE ({len(g['strokes'])}s)", fill=(180, 30, 30))
    for i, (ch, g) in enumerate(after_snaps):
        sheet.paste(render_glyph_pil(g, size=S), (i * S, S))
        dr.rectangle([i * S, S, (i + 1) * S - 1, 2 * S - 1], outline=(210, 200, 185))
        dr.text((i * S + 8, S + 6), f"AFTER ({len(g['strokes'])}s)", fill=(22, 130, 50))
    OUT.mkdir(parents=True, exist_ok=True)
    out_p = OUT / "mogu_masters_refine_before_after.jpg"
    sheet.save(out_p, quality=93)
    print("Saved visual proof:", out_p.name)


if __name__ == "__main__":
    main()
