#!/usr/bin/env python3
"""
Mogu Raw-Image to Calligraphic Skeleton Extraction Pipeline (0.0.25)
100% self-contained extractor converting high-resolution public-domain calligraphy
scrolls/rubbings from `registry/` into Mogu-schema JSONL skeletons with:
  1. Adaptive ink binarization & Euclidean Distance Transform (local stroke radius r)
  2. Pure-NumPy vectorized Zhang-Suen medial-axis thinning + collinear junction chaining
  3. Universal writing-direction normalization (left->right, top->bottom)
  4. Micro-zigzag smoothing, radius-spike suppression, optical em-square framing,
     and exact zero-drift cubic bezier_nodes synchronization.
"""
import json, math, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
OUT = Path("/working_dir/c_5909c37f92c7c998/artifacts/file_generation/ttl=63d/output")



def skeletonize(mask):
    """Fast vectorized Zhang-Suen thinning using pure NumPy."""
    img = mask.astype(np.uint8).copy()
    while True:
        changed = False
        for step in (0, 1):
            P2 = img[:-2, 1:-1]
            P3 = img[:-2, 2:]
            P4 = img[1:-1, 2:]
            P5 = img[2:, 2:]
            P6 = img[2:, 1:-1]
            P7 = img[2:, :-2]
            P8 = img[1:-1, :-2]
            P9 = img[:-2, :-2]
            C = img[1:-1, 1:-1]
            B = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9
            A = (
                ((P2 == 0) & (P3 == 1)).astype(np.uint8)
                + ((P3 == 0) & (P4 == 1)).astype(np.uint8)
                + ((P4 == 0) & (P5 == 1)).astype(np.uint8)
                + ((P5 == 0) & (P6 == 1)).astype(np.uint8)
                + ((P6 == 0) & (P7 == 1)).astype(np.uint8)
                + ((P7 == 0) & (P8 == 1)).astype(np.uint8)
                + ((P8 == 0) & (P9 == 1)).astype(np.uint8)
                + ((P9 == 0) & (P2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond = (C == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((P2 * P4 * P6) == 0) & ((P4 * P6 * P8) == 0)
            else:
                cond = (C == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((P2 * P4 * P8) == 0) & ((P2 * P6 * P8) == 0)
            if np.any(cond):
                img[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break
    return img > 0


def otsu_threshold(vals):
    """Pure-NumPy Otsu threshold on [0, 255] float array."""
    hist, _ = np.histogram(np.clip(vals, 0, 255), bins=256, range=(0, 256))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total < 1:
        return 40.0
    bins = np.arange(256, dtype=np.float64)
    sum_total = (hist * bins).sum()
    w_b, sum_b, best_var, best_t = 0.0, 0.0, -1.0, 40.0
    for t in range(1, 255):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > best_var:
            best_var = var_between
            best_t = float(t)
    return best_t


def binarize_ink_crop(img_pil, target_size=512):
    """Binarize dark calligraphy ink on light Xuan paper with solid stroke interiors."""
    gray = np.array(img_pil.convert("L"), dtype=np.float32)
    h0, w0 = gray.shape
    # Smooth low-frequency paper illumination estimate (downscale -> percentile -> upscale)
    small = np.array(img_pil.convert("L").resize((24, 24), Image.BILINEAR), dtype=np.float32)
    bg_small = ndimage.percentile_filter(small, percentile=88, size=7)
    bg = np.array(Image.fromarray(np.clip(bg_small, 0, 255).astype(np.uint8)).resize((w0, h0), Image.BILINEAR), dtype=np.float32)
    diff = np.clip(bg - gray, 0.0, 255.0)

    thr = max(32.0, otsu_threshold(diff) * 1.02)
    ink = diff > thr
    ink = ndimage.binary_opening(ink, structure=np.ones((3, 3)))
    # Preserve narrow white counters between dense strokes (no aggressive closing)

    # Remove tiny noise specks and stray border-touching fragments from neighboring glyphs
    labeled, n_cc = ndimage.label(ink)
    if n_cc > 0:
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        tot_area = int(counts.sum())
        keep = np.zeros(n_cc + 1, dtype=bool)
        for cid in range(1, n_cc + 1):
            area = int(counts[cid])
            if area < max(40, int(tot_area * 0.0035)):
                continue
            ys_c, xs_c = np.where(labeled == cid)
            touches_edge = (ys_c.min() <= 2) or (ys_c.max() >= h0 - 3) or (xs_c.min() <= 2) or (xs_c.max() >= w0 - 3)
            if touches_edge and area < tot_area * 0.045:
                continue
            keep[cid] = True
        ink = keep[labeled]

    # Fill only tiny paper pinholes inside thick strokes (preserve real counters)
    inv_labeled, n_holes = ndimage.label(~ink)
    if n_holes > 0:
        h_counts = np.bincount(inv_labeled.ravel())
        border_ids = set(np.unique(inv_labeled[0, :])) | set(np.unique(inv_labeled[-1, :])) | set(np.unique(inv_labeled[:, 0])) | set(np.unique(inv_labeled[:, -1]))
        max_pinhole = max(40, int((h0 * w0) * 0.0008))
        for hid in range(1, n_holes + 1):
            if hid not in border_ids and h_counts[hid] <= max_pinhole:
                ink[inv_labeled == hid] = True

    ys, xs = np.where(ink)
    if len(xs) < 50:
        return np.zeros((target_size, target_size), dtype=bool)
    y0, y1 = max(0, ys.min() - 10), min(ink.shape[0], ys.max() + 10)
    x0, x1 = max(0, xs.min() - 10), min(ink.shape[1], xs.max() + 10)
    sub = ink[y0:y1, x0:x1]
    h, w = sub.shape
    scale = (target_size * 0.80) / max(w, h, 1)
    nw, nh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
    pil_sub = Image.fromarray((sub * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("L", (target_size, target_size), 0)
    canvas.paste(pil_sub, ((target_size - nw) // 2, (target_size - nh) // 2))
    return np.array(canvas) > 127


def classify_stroke_type(pts):
    dx = pts[-1][0] - pts[0][0]
    dy = pts[-1][1] - pts[0][1]
    chord = math.hypot(dx, dy)
    arc = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
    if chord < 1e-6:
        return "dian"
    ang = math.degrees(math.atan2(dy, dx))
    if arc / chord > 1.25:
        return "zhe_gou"
    if abs(ang) <= 22.0:
        return "heng"
    if 68.0 <= ang <= 112.0:
        return "shu"
    if 112.0 < ang <= 165.0:
        return "pie"
    if 22.0 < ang < 68.0:
        return "na"
    if -65.0 <= ang < -22.0:
        return "ti"
    return "heng"


def smooth_profile_and_sync_bezier(st, idx):
    prof = st["profile"]
    n = len(prof)
    # 1. Light interior coordinate smoothing (away from sharp >=42 deg corners)
    if n >= 5:
        xs = [p["x"] for p in prof]
        ys = [p["y"] for p in prof]
        for i in range(1, n - 1):
            v1 = (xs[i] - xs[i - 1], ys[i] - ys[i - 1])
            v2 = (xs[i + 1] - xs[i], ys[i + 1] - ys[i])
            n1, n2 = math.hypot(*v1), math.hypot(*v2)
            if n1 > 1e-6 and n2 > 1e-6:
                ang = math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))))
                if ang < 42.0:
                    prof[i]["x"] = round(0.25 * xs[i - 1] + 0.50 * xs[i] + 0.25 * xs[i + 1], 2)
                    prof[i]["y"] = round(0.25 * ys[i - 1] + 0.50 * ys[i] + 0.25 * ys[i + 1], 2)

    # 2. Smooth abrupt radius spikes
    if n >= 5:
        rs = [float(p["r"]) for p in prof]
        for i in range(1, n - 1):
            med = 0.5 * (rs[i - 1] + rs[i + 1])
            if med > 1.0 and abs(rs[i] - med) / med > 0.30 and abs(rs[i] - med) > 3.0:
                nr = round(0.25 * rs[i] + 0.75 * med, 3)
                prof[i]["r"] = nr
                prof[i]["r_left"] = round(nr * 1.03, 3)
                prof[i]["r_right"] = round(nr * 0.97, 3)

    # 3. Exact arc-length s & zero-drift bezier_nodes
    cum = [0.0]
    for i in range(1, n):
        cum.append(cum[-1] + math.hypot(prof[i]["x"] - prof[i - 1]["x"], prof[i]["y"] - prof[i - 1]["y"]))
    tot = cum[-1]
    for i in range(n):
        prof[i]["s"] = round(cum[i] / tot, 5) if tot > 1e-6 else round(i / max(1, n - 1), 5)

    anchors = [0]
    for i in range(2, n - 2):
        p0, p1, p2 = prof[i - 2], prof[i], prof[i + 2]
        v1 = (p1["x"] - p0["x"], p1["y"] - p0["y"])
        v2 = (p2["x"] - p1["x"], p2["y"] - p1["y"])
        n1, n2 = math.hypot(*v1), math.hypot(*v2)
        if n1 > 1e-6 and n2 > 1e-6:
            ang = math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))))
            if ang >= 42.0 and i - anchors[-1] >= 3:
                anchors.append(i)
    if anchors[-1] != n - 1:
        anchors.append(n - 1)

    nodes = []
    for k_a, ai in enumerate(anchors):
        node = {"p": [round(prof[ai]["x"], 2), round(prof[ai]["y"], 2)]}
        if k_a > 0:
            pi = anchors[k_a - 1]
            mi = max(pi, min(ai, int(round(pi + 0.67 * (ai - pi)))))
            node["c_in"] = [round(prof[mi]["x"], 2), round(prof[mi]["y"], 2)]
        if k_a < len(anchors) - 1:
            ni = anchors[k_a + 1]
            mi = max(ai, min(ni, int(round(ai + 0.33 * (ni - ai)))))
            node["c_out"] = [round(prof[mi]["x"], 2), round(prof[mi]["y"], 2)]
        nodes.append(node)
    st["stroke_index"] = idx
    st["bezier_nodes"] = nodes


def optical_frame_glyph(g):
    xs, ys = [], []
    for st in g["strokes"]:
        for p in st["profile"]:
            r = float(p["r"]) * 0.65
            xs.extend([p["x"] - r, p["x"] + r])
            ys.extend([p["y"] - r, p["y"] + r])
    if not xs:
        return
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, h = x1 - x0, y1 - y0
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    scale = min(1.35, 760.0 / max(w, h, 1.0)) if max(w, h) < 700.0 else min(1.0, 820.0 / max(w, h, 1.0))
    r_scale = math.sqrt(scale)
    for st in g["strokes"]:
        for p in st["profile"]:
            p["x"] = round(max(45.0, min(955.0, 500.0 + (p["x"] - cx) * scale)), 2)
            p["y"] = round(max(45.0, min(955.0, 500.0 + (p["y"] - cy) * scale)), 2)
            p["r"] = round(max(5.5, min(44.5, float(p["r"]) * r_scale)), 3)
            p["r_left"] = round(p["r"] * 1.03, 3)
            p["r_right"] = round(p["r"] * 0.97, 3)


def trace_skeleton_strokes(mask):
    """Skeletonize ink mask, compute DT radii, and trace collinear-chained calligraphic strokes."""
    dt = ndimage.distance_transform_edt(mask)
    skel = skeletonize(mask)
    ys, xs = np.where(skel)
    if len(xs) < 10:
        return []

    pts_set = set(zip(xs.tolist(), ys.tolist()))
    adj = {p: [] for p in pts_set}
    nbrs8 = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
    for x, y in pts_set:
        for dx, dy in nbrs8:
            q = (x + dx, y + dy)
            if q in pts_set:
                adj[(x, y)].append(q)

    visited_edges = set()
    segments = []

    def edge_key(a, b):
        return (a, b) if a < b else (b, a)

    special = [p for p, nb in adj.items() if len(nb) != 2]
    for start in special:
        for nxt in adj[start]:
            ek = edge_key(start, nxt)
            if ek in visited_edges:
                continue
            path = [start, nxt]
            visited_edges.add(ek)
            cur, prev = nxt, start
            while len(adj[cur]) == 2:
                nbs = adj[cur]
                cand = nbs[0] if nbs[1] == prev else nbs[1]
                ek2 = edge_key(cur, cand)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                path.append(cand)
                prev, cur = cur, cand
            if len(path) >= 3:
                segments.append(path)

    for p in pts_set:
        if len(adj[p]) == 2:
            for nxt in adj[p]:
                ek = edge_key(p, nxt)
                if ek in visited_edges:
                    continue
                path = [p, nxt]
                visited_edges.add(ek)
                cur, prev = nxt, p
                while len(adj[cur]) == 2:
                    nbs = adj[cur]
                    cand = nbs[0] if nbs[1] == prev else nbs[1]
                    ek2 = edge_key(cur, cand)
                    if ek2 in visited_edges:
                        break
                    visited_edges.add(ek2)
                    path.append(cand)
                    prev, cur = cur, cand
                if len(path) >= 6:
                    segments.append(path)

    cleaned = []
    for seg in segments:
        arc = sum(math.hypot(seg[i][0] - seg[i - 1][0], seg[i][1] - seg[i - 1][1]) for i in range(1, len(seg)))
        if arc < 18.0 and ((len(adj[seg[0]]) == 1 and len(adj[seg[-1]]) >= 3) or (len(adj[seg[-1]]) == 1 and len(adj[seg[0]]) >= 3)):
            continue
        cleaned.append(seg)

    def seg_dir(seg, at_end=True):
        k = min(len(seg) - 1, 7)
        if at_end:
            vx, vy = seg[-1][0] - seg[-1 - k][0], seg[-1][1] - seg[-1 - k][1]
        else:
            vx, vy = seg[k][0] - seg[0][0], seg[k][1] - seg[0][1]
        n = math.hypot(vx, vy)
        return (vx / n, vy / n) if n > 1e-6 else (0.0, 0.0)

    merged = True
    while merged:
        merged = False
        best_pair = None
        best_score = 0.72
        for i in range(len(cleaned)):
            for j in range(i + 1, len(cleaned)):
                s1, s2 = cleaned[i], cleaned[j]
                combos = [
                    (s1[-1], s2[0], seg_dir(s1, True), seg_dir(s2, False), False, False),
                    (s1[-1], s2[-1], seg_dir(s1, True), tuple(-x for x in seg_dir(s2, True)), False, True),
                    (s1[0], s2[0], tuple(-x for x in seg_dir(s1, False)), seg_dir(s2, False), True, False),
                    (s1[0], s2[-1], tuple(-x for x in seg_dir(s1, False)), tuple(-x for x in seg_dir(s2, True)), True, True),
                ]
                for p1, p2, d1, d2, rev1, rev2 in combos:
                    if math.hypot(p1[0] - p2[0], p1[1] - p2[1]) <= 16.0:
                        cos_a = d1[0] * d2[0] + d1[1] * d2[1]
                        if cos_a > best_score:
                            best_score = cos_a
                            best_pair = (i, j, rev1, rev2)
        if best_pair is not None:
            i, j, rev1, rev2 = best_pair
            s1 = list(reversed(cleaned[i])) if rev1 else cleaned[i]
            s2 = list(reversed(cleaned[j])) if rev2 else cleaned[j]
            cleaned[i] = s1 + s2[1:]
            cleaned.pop(j)
            merged = True

    scale_to_1000 = 1000.0 / mask.shape[0]
    strokes = []
    for idx, seg in enumerate(cleaned):
        arc = sum(math.hypot(seg[i][0] - seg[i - 1][0], seg[i][1] - seg[i - 1][1]) for i in range(1, len(seg)))
        if arc < 9.0:
            continue
        dx = seg[-1][0] - seg[0][0]
        dy = seg[-1][1] - seg[0][1]
        if (abs(dx) >= abs(dy) and dx < -8.0) or (abs(dy) > abs(dx) and dy < -8.0):
            seg = list(reversed(seg))

        n_pts = max(12, min(34, int(round(arc / 8.0)) + 4))
        arr = np.array(seg, dtype=float)
        diffs = np.diff(arr, axis=0)
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
        ts = np.linspace(0.0, cum[-1], n_pts)
        xs = np.interp(ts, cum, arr[:, 0])
        ys = np.interp(ts, cum, arr[:, 1])

        prof = []
        for k in range(n_pts):
            ix = max(0, min(mask.shape[1] - 1, int(round(xs[k]))))
            iy = max(0, min(mask.shape[0] - 1, int(round(ys[k]))))
            r_val = max(6.0, min(43.0, float(dt[iy, ix]) * scale_to_1000))
            prof.append({
                "s": round(k / max(1, n_pts - 1), 5),
                "x": round(float(xs[k]) * scale_to_1000, 2),
                "y": round(float(ys[k]) * scale_to_1000, 2),
                "r": round(r_val, 3),
                "r_left": round(r_val * 1.03, 3),
                "r_right": round(r_val * 0.97, 3),
                "pressure": round(min(1.0, r_val / 36.0), 3),
            })
        st_type = classify_stroke_type([(p["x"], p["y"]) for p in prof])
        strokes.append({
            "stroke_index": idx,
            "stroke_type": st_type,
            "source": "mogu_registry_extractor",
            "bezier_nodes": [],
            "profile": prof,
            "terminals": {},
        })

    strokes.sort(key=lambda s: (s["profile"][0]["y"] * 0.65 + s["profile"][0]["x"] * 0.35))
    return strokes


def render_glyph_tile(glyph, size=220, bg=(246, 241, 230), ink=(20, 18, 16)):
    ss = 2
    W = size * ss
    im = Image.new("RGB", (W, W), bg)
    dr = ImageDraw.Draw(im)
    sc = W / 1000.0
    # Subtle rice-paper frame & crosshairs
    m = int(60 * sc)
    dr.rectangle([m, m, W - m, W - m], outline=(226, 217, 200), width=ss)
    dr.line([(W // 2, m), (W // 2, W - m)], fill=(235, 227, 213), width=1)
    dr.line([(m, W // 2), (W - m, W // 2)], fill=(235, 227, 213), width=1)
    for st in glyph.get("strokes", []):
        pr = st.get("profile", [])
        n = len(pr)
        if n < 2:
            continue
        left, right = [], []
        for i, pt in enumerate(pr):
            x, y = float(pt["x"]), float(pt["y"])
            rl = float(pt.get("r_left", pt.get("r", 10.0)))
            rr = float(pt.get("r_right", pt.get("r", 10.0)))
            if i == 0:
                dx, dy = float(pr[1]["x"]) - x, float(pr[1]["y"]) - y
            elif i == n - 1:
                dx, dy = x - float(pr[n - 2]["x"]), y - float(pr[n - 2]["y"])
            else:
                dx, dy = float(pr[i + 1]["x"]) - float(pr[i - 1]["x"]), float(pr[i + 1]["y"]) - float(pr[i - 1]["y"])
            nm = math.hypot(dx, dy)
            nx, ny = (0.0, -1.0) if nm < 1e-6 else (-dy / nm, dx / nm)
            left.append(((x + nx * rl) * sc, (y + ny * rl) * sc))
            right.append(((x - nx * rr) * sc, (y - ny * rr) * sc))
        poly = left + list(reversed(right))
        dr.polygon(poly, fill=ink)
        # Round endcaps for smooth ink joins
        for idx in (0, n - 1):
            x, y = float(pr[idx]["x"]) * sc, float(pr[idx]["y"]) * sc
            r = 0.5 * (float(pr[idx].get("r_left", pr[idx].get("r", 10.0))) + float(pr[idx].get("r_right", pr[idx].get("r", 10.0)))) * sc
            if r >= 0.8:
                dr.ellipse([x - r, y - r, x + r, y + r], fill=ink)
    return im.resize((size, size), Image.LANCZOS)


def run_zhao_clerical_pilot():
    src_img = Path("/working_dir/c_5909c37f92c7c998/artifacts/file_generation/ttl=63d/intermediate/mogu_pilot/zhao_clerical_4char.jpg")
    im = Image.open(src_img)
    W, H = im.size
    specs = [
        ("朗", (0.56, 0.03, 0.94, 0.19)),
        ("姿", (0.56, 0.18, 0.94, 0.33)),
        ("玉", (0.56, 0.33, 0.94, 0.45)),
        ("暢", (0.56, 0.45, 0.94, 0.60)),
        ("遠", (0.07, 0.03, 0.45, 0.18)),
        ("葉", (0.07, 0.18, 0.45, 0.32)),
        ("蘭", (0.07, 0.32, 0.45, 0.47)),
        ("飛", (0.07, 0.47, 0.45, 0.61)),
    ]

    extracted = []
    crops = []
    for idx, (ch, (fx0, fy0, fx1, fy1)) in enumerate(specs):
        crop = im.crop((int(fx0 * W), int(fy0 * H), int(fx1 * W), int(fy1 * H)))
        crops.append((ch, crop))
        mask = binarize_ink_crop(crop, target_size=512)
        strokes = trace_skeleton_strokes(mask)
        g = {
            "index": idx,
            "char": ch,
            "unicode": f"U+{ord(ch):04X}",
            "script_style": "clerical",
            "source_manuscript": "赵之谦《朗姿玉畅·远叶兰飞》隶书四言联（清）",
            "source_registry_id": "wmc_163469096",
            "pipeline_version": "mogu_0.0.25_registry_extractor",
            "strokes": strokes,
        }
        optical_frame_glyph(g)
        for s_i, st in enumerate(g["strokes"]):
            smooth_profile_and_sync_bezier(st, s_i)
        extracted.append(g)

    out_jsonl = ROOT / "corpus" / "zhaozhiqian_clerical8_pilot.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for g in extracted:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"Extracted {len(extracted)} Qing Clerical glyphs -> {out_jsonl.name}")

    # Render side-by-side QA sheet: Top = Raw Museum Scan Crops, Bottom = Mogu Vector Skeletons
    S = 220
    sheet = Image.new("RGB", (S * 8, S * 2), (246, 241, 230))
    dr = ImageDraw.Draw(sheet)
    for i, ((ch, crop), g) in enumerate(zip(crops, extracted)):
        cw, ch_h = crop.size
        sc = (S - 24) / max(cw, ch_h)
        rc = crop.resize((int(cw * sc), int(ch_h * sc)), Image.LANCZOS)
        sheet.paste(rc, (i * S + (S - rc.width) // 2, (S - rc.height) // 2))
        dr.rectangle([i * S, 0, (i + 1) * S - 1, S - 1], outline=(210, 200, 185))
        dr.text((i * S + 6, 4), f"RAW {i+1}", fill=(140, 50, 30))

        tile = render_glyph_tile(g, size=S)
        sheet.paste(tile, (i * S, S))
        dr.rectangle([i * S, S, (i + 1) * S - 1, 2 * S - 1], outline=(210, 200, 185))
        dr.text((i * S + 6, S + 4), f"MOGU ({len(g['strokes'])}s)", fill=(25, 115, 45))

    qa_p = OUT / "mogu_zhao_clerical8_pilot_qa.jpg"
    sheet.save(qa_p, quality=93)
    print(f"Saved pilot QA sheet: {qa_p.name} ({sheet.size})")


if __name__ == "__main__":
    run_zhao_clerical_pilot()
