#!/usr/bin/env python3
"""
Mogu Multi-Dimensional Visual-QA Guided Repair Pass
Operates directly on Mogu canonical stroke schema (`profile`, `bezier_nodes`, `terminals`):
  1. Bloated stroke radii (r > 48px) -> smooth asymptotic compression <= 44.5px (scaling r, r_left, r_right)
  2. Choked white counters / high ink density (> 0.49) -> uniform proportional radius relief
  3. Stroke width imbalance (> 1.90x or < 0.42x glyph median) -> harmonious stroke scaling
  4. Off-center optical centroid (> 70px from 500,500) -> safe em-box clamped translation of profile, bezier_nodes, terminals
  5. Excessive horizontal tilt spread (> 16 deg) in structured scripts -> gentle midpoint rotation of profile, bezier_nodes, terminals
  6. Full arc-length (s) & bezier_nodes endpoint synchronization (stale_bezier_nodes == 0)
"""
import json
import math
from pathlib import Path
import numpy as np

CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"
EXPRESSIVE_CORPORA = {"mogu_cursive_shupu_40", "mogu_running_hanshi_46"}


def compute_ink_metrics(strokes):
    total_mass = 0.0
    mx, my = 0.0, 0.0
    xs, ys = [], []
    ink_area = 0.0
    for st in strokes:
        pts = st.get("profile", [])
        for i, p in enumerate(pts):
            x, y, r = float(p["x"]), float(p["y"]), float(p.get("r", 14.0))
            xs.append(x)
            ys.append(y)
            if i > 0:
                px, py = float(pts[i - 1]["x"]), float(pts[i - 1]["y"])
                seg = math.hypot(x - px, y - py)
                rm = 0.5 * (r + float(pts[i - 1].get("r", 14.0)))
                mass = max(seg, 1.0) * max(r, 1.0) * 2.0
                ink_area += seg * rm * 2.0
            else:
                mass = max(r, 1.0) ** 2
            total_mass += mass
            mx += x * mass
            my += y * mass
    if not xs:
        return 500.0, 500.0, 0.0, 0.0, 1000.0, 1000.0, 0.0
    cx = mx / max(total_mass, 1e-6)
    cy = my / max(total_mass, 1e-6)
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    bw = max(max_x - min_x, 1.0)
    bh = max(max_y - min_y, 1.0)
    ink_density = ink_area / max(bw * bh, 1.0)
    return cx, cy, min_x, min_y, max_x, max_y, ink_density


def scale_point_radius(p, ratio):
    old_r = float(p.get("r", 14.0))
    new_r = max(4.2, min(44.5, old_r * ratio))
    actual_ratio = new_r / max(old_r, 1e-6)
    p["r"] = new_r
    if "r_left" in p:
        p["r_left"] = max(2.5, float(p["r_left"]) * actual_ratio)
    if "r_right" in p:
        p["r_right"] = max(2.5, float(p["r_right"]) * actual_ratio)


def translate_stroke(st, dx, dy):
    for p in st.get("profile", []):
        p["x"] = float(p["x"]) + dx
        p["y"] = float(p["y"]) + dy
    for bn in st.get("bezier_nodes", []):
        for k in ("p", "c_in", "c_out"):
            if k in bn and isinstance(bn[k], list) and len(bn[k]) == 2:
                bn[k] = [round(float(bn[k][0]) + dx, 2), round(float(bn[k][1]) + dy, 2)]
    terms = st.get("terminals")
    if isinstance(terms, dict):
        for fk in ("entry_fan", "exit_fan"):
            if fk in terms and isinstance(terms[fk], list):
                terms[fk] = [[round(float(pt[0]) + dx, 2), round(float(pt[1]) + dy, 2)] for pt in terms[fk]]


def rotate_stroke(st, mx_p, my_p, rot_deg):
    rad = math.radians(rot_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    def rot_xy(x, y):
        vx, vy = x - mx_p, y - my_p
        return (
            max(30.0, min(970.0, mx_p + vx * cos_a - vy * sin_a)),
            max(30.0, min(970.0, my_p + vx * sin_a + vy * cos_a)),
        )

    for p in st.get("profile", []):
        nx, ny = rot_xy(float(p["x"]), float(p["y"]))
        p["x"], p["y"] = nx, ny
    for bn in st.get("bezier_nodes", []):
        for k in ("p", "c_in", "c_out"):
            if k in bn and isinstance(bn[k], list) and len(bn[k]) == 2:
                nx, ny = rot_xy(float(bn[k][0]), float(bn[k][1]))
                bn[k] = [round(nx, 2), round(ny, 2)]
    terms = st.get("terminals")
    if isinstance(terms, dict):
        for fk in ("entry_fan", "exit_fan"):
            if fk in terms and isinstance(terms[fk], list):
                new_fan = []
                for pt in terms[fk]:
                    nx, ny = rot_xy(float(pt[0]), float(pt[1]))
                    new_fan.append([round(nx, 2), round(ny, 2)])
                terms[fk] = new_fan


def resync_stroke(st):
    pts = st.get("profile", [])
    if not pts:
        return
    dists = [0.0]
    for i in range(1, len(pts)):
        d = math.hypot(float(pts[i]["x"]) - float(pts[i - 1]["x"]),
                       float(pts[i]["y"]) - float(pts[i - 1]["y"]))
        dists.append(dists[-1] + d)
    tot = dists[-1]
    for i, p in enumerate(pts):
        p["x"] = round(float(p["x"]), 2)
        p["y"] = round(float(p["y"]), 2)
        p["r"] = round(max(4.0, float(p.get("r", 12.0))), 3)
        if "r_left" in p:
            p["r_left"] = round(max(2.5, float(p["r_left"])), 3)
        if "r_right" in p:
            p["r_right"] = round(max(2.5, float(p["r_right"])), 3)
        p["s"] = round(dists[i] / tot if tot > 1e-6 else i / max(len(pts) - 1, 1), 5)

    # Ensure bezier_nodes endpoints stay synced with profile[0] and profile[-1]
    bns = st.get("bezier_nodes", [])
    if bns and len(pts) >= 2:
        bns[0]["p"] = [pts[0]["x"], pts[0]["y"]]
        bns[-1]["p"] = [pts[-1]["x"], pts[-1]["y"]]


def is_heng_stroke(st):
    pts = st.get("profile", [])
    if len(pts) < 2:
        return False, 0.0
    dx = float(pts[-1]["x"]) - float(pts[0]["x"])
    dy = float(pts[-1]["y"]) - float(pts[0]["y"])
    length = math.hypot(dx, dy)
    if length < 100.0:
        return False, 0.0
    ang = math.degrees(math.atan2(dy, dx))
    if abs(ang) <= 28.0 and dx > 0:
        return True, ang
    return False, ang


def repair_glyph(rec, corpus_name):
    strokes = rec.get("strokes", [])
    if not strokes:
        return False
    modified = False

    # 1. Soft-compress bloated radii (> 42px -> smooth curve capped at 44.5px)
    for st in strokes:
        for p in st.get("profile", []):
            r = float(p.get("r", 14.0))
            if r > 42.0:
                new_r = 42.0 + 2.5 * math.tanh((r - 42.0) / 14.0)
                scale_point_radius(p, new_r / r)
                modified = True

    # 2. High ink density relief (choked white counters)
    _, _, _, _, _, _, ink_density = compute_ink_metrics(strokes)
    if ink_density > 0.49:
        scale = max(0.68, min(0.95, 0.46 / ink_density))
        for st in strokes:
            for p in st.get("profile", []):
                scale_point_radius(p, scale)
        modified = True

    # 3. Stroke width harmony
    st_meds = []
    for st in strokes:
        rs = [float(p.get("r", 14.0)) for p in st.get("profile", [])]
        st_meds.append(float(np.median(rs)) if rs else 14.0)
    if len(st_meds) >= 2:
        gm = float(np.median(st_meds))
        hi = gm * 1.72
        lo = gm * 0.48
        for st, rm in zip(strokes, st_meds):
            if rm > hi:
                ratio = hi / rm
                for p in st.get("profile", []):
                    scale_point_radius(p, ratio)
                modified = True
            elif rm < lo and rm > 1e-3:
                ratio = lo / rm
                for p in st.get("profile", []):
                    scale_point_radius(p, ratio)
                modified = True

    # 4. Optical centroid centering
    cx, cy, min_x, min_y, max_x, max_y, _ = compute_ink_metrics(strokes)
    dist = math.hypot(cx - 500.0, cy - 500.0)
    if dist > 68.0:
        move_frac = (dist - 40.0) / dist
        dx = (500.0 - cx) * move_frac
        dy = (500.0 - cy) * move_frac
        dx = max(42.0 - min_x, min(958.0 - max_x, dx))
        dy = max(42.0 - min_y, min(958.0 - max_y, dy))
        if abs(dx) > 1.0 or abs(dy) > 1.0:
            for st in strokes:
                translate_stroke(st, dx, dy)
            modified = True

    # 5. Gentle heng tilt coherence for structured scripts
    if corpus_name not in EXPRESSIVE_CORPORA:
        heng_list = []
        for idx, st in enumerate(strokes):
            ok, ang = is_heng_stroke(st)
            if ok:
                heng_list.append((idx, ang))
        if len(heng_list) >= 2:
            angs = [a for _, a in heng_list]
            if max(angs) - min(angs) > 15.0:
                med_ang = float(np.median(angs))
                for idx, ang in heng_list:
                    diff = ang - med_ang
                    if abs(diff) > 6.5:
                        target_diff = math.copysign(6.0, diff)
                        rot_deg = target_diff - diff
                        pts = strokes[idx]["profile"]
                        mx_p = 0.5 * (float(pts[0]["x"]) + float(pts[-1]["x"]))
                        my_p = 0.5 * (float(pts[0]["y"]) + float(pts[-1]["y"]))
                        rotate_stroke(strokes[idx], mx_p, my_p, rot_deg)
                        modified = True

    if modified:
        for st in strokes:
            resync_stroke(st)

    return modified


def main():
    total_glyphs = 0
    total_repaired = 0
    for p in sorted(CORPUS_DIR.glob("*.jsonl")):
        cname = p.stem
        lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        out_lines = []
        repaired_c = 0
        for line in lines:
            rec = json.loads(line)
            total_glyphs += 1
            if repair_glyph(rec, cname):
                repaired_c += 1
                total_repaired += 1
            out_lines.append(json.dumps(rec, ensure_ascii=False))
        if repaired_c > 0:
            p.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        print(f"  {cname:30s}: repaired {repaired_c:4d} / {len(lines):4d}")
    print(f"Total repaired: {total_repaired} / {total_glyphs}")


if __name__ == "__main__":
    main()
