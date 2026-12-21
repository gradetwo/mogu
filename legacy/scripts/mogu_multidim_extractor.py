#!/usr/bin/env python3
"""
Mogu Multi-Dimensional Calligraphic Feature Extractor
Extracts 6 layers of structured features from every glyph in corpus/*.jsonl:
  1. micro_features      (entry/exit taper, waist-to-head ratio, pressure dynamic range, curvature energy)
  2. stroke_features     (stroke count vs canonical, type histogram, arc lengths, 扛肩 angle mean/std, 竖 plumb dev)
  3. radical_features    (BabelStone IDS operator & components, left/right & top/bottom mass split ratios)
  4. structural_features (T/L/X junction graph counts, ink density, 中宫紧松度 inner/outer density ratio)
  5. proportion_features (ink bbox, aspect ratio, 字面率 em_fill_rate, ink centroid, 4-quadrant mass distribution)
  6. qa_flags            (automated anomaly detector + 0..100 composite quality score)

Outputs:
  - features/mogu_multidim_features.jsonl  (per-glyph 6-layer feature vectors)
  - features/by_script_summary.json        (aggregated statistical DNA per corpus/script)
  - features/qa_anomaly_report.json        (ranked lowest-scoring glyphs for targeted visual QA & repair)
"""
import json, math, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path("/working_dir/c_5909c37f92c7c998/mogu")
CORPUS_DIR = ROOT / "corpus"
FEAT_DIR = ROOT / "features"
IDS_PATH = ROOT / "registry/reference/babelstone_ids.txt"
MMH_PATH = Path("/working_dir/c_5909c37f92c7c998/artifacts/file_generation/ttl=63d/intermediate/shoujin_poc/data/graphics.txt")

IDS_OPS = set("⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻")


def load_ids():
    ids_map = {}
    if not IDS_PATH.exists():
        return ids_map
    with open(IDS_PATH, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            ch = parts[1].strip()
            raw = parts[2].strip()
            # Clean source tags like [G] or {87}
            seq = re.sub(r"\[[^\]]*\]", "", raw).strip()
            seq = re.sub(r"\{[0-9]+\}", "", seq).strip()
            if ch and seq:
                op = seq[0] if seq[0] in IDS_OPS else "single"
                rads = [c for c in seq if c not in IDS_OPS and "\u4e00" <= c <= "\u9fff"]
                ids_map[ch] = {"ids": seq, "op": op, "radicals": rads[:6]}
    return ids_map


def load_mmh_counts():
    counts = {}
    if not MMH_PATH.exists():
        return counts
    with open(MMH_PATH, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            ch = obj.get("character")
            if ch and obj.get("medians"):
                counts[ch] = len(obj["medians"])
    return counts


def extract_glyph_features(g, corpus_name, ids_map, mmh_counts):
    ch = g.get("char", "?")
    sts = g.get("strokes", [])
    script = g.get("script_style", corpus_name)

    all_r = []
    waist_ratios, entry_tapers, exit_tapers, curv_energies = [], [], [], []
    type_hist = Counter()
    arc_lens = []
    heng_angles = []
    shu_devs = []

    # Ink mass grid & bbox accumulators
    xs_ink, ys_ink = [], []
    mass_tot = 0.0
    cx_num, cy_num = 0.0, 0.0
    quads = [0.0, 0.0, 0.0, 0.0]  # TL, TR, BL, BR
    inner_mass, outer_mass = 0.0, 0.0
    left_mass, right_mass, top_mass, bot_mass = 0.0, 0.0, 0.0, 0.0

    # For junction graph
    pts_arrays = []
    l_corners = 0
    stale_bezier = 0
    st_r_meds = []

    for st in sts:
        pr = st.get("profile", [])
        if len(pr) < 2:
            continue
        type_hist[st.get("stroke_type", "unknown")] += 1
        pts = np.array([(p["x"], p["y"]) for p in pr], dtype=float)
        rs = np.array([float(p.get("r", 12.0)) for p in pr], dtype=float)
        pts_arrays.append((pts, rs))
        all_r.extend(rs.tolist())

        # Bezier sync check
        bn = st.get("bezier_nodes", [])
        if bn and len(bn) >= 2:
            d0 = math.hypot(bn[0]["p"][0] - pr[0]["x"], bn[0]["p"][1] - pr[0]["y"])
            d1 = math.hypot(bn[-1]["p"][0] - pr[-1]["x"], bn[-1]["p"][1] - pr[-1]["y"])
            if d0 > 5.0 or d1 > 5.0:
                stale_bezier += 1

        # Arc length & mass integration
        diffs = np.diff(pts, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        arc = float(seg_lens.sum())
        arc_lens.append(arc)
        if arc >= 50.0:
            st_r_meds.append(float(np.median(rs)))

        for i in range(len(pr)):
            x, y, r = pr[i]["x"], pr[i]["y"], float(pr[i].get("r", 12.0))
            xs_ink.extend([x - r * 0.65, x + r * 0.65])
            ys_ink.extend([y - r * 0.65, y + r * 0.65])
            if i > 0:
                dm = seg_lens[i - 1] * (rs[i] + rs[i - 1])
                mx, my = 0.5 * (pts[i, 0] + pts[i - 1, 0]), 0.5 * (pts[i, 1] + pts[i - 1, 1])
                mass_tot += dm
                cx_num += dm * mx
                cy_num += dm * my
                q_idx = (0 if my < 500.0 else 2) + (0 if mx < 500.0 else 1)
                quads[q_idx] += dm
                if 250.0 <= mx <= 750.0 and 250.0 <= my <= 750.0:
                    inner_mass += dm
                else:
                    outer_mass += dm
                if mx < 500.0: left_mass += dm
                else: right_mass += dm
                if my < 500.0: top_mass += dm
                else: bot_mass += dm

        # Micro-stroke ratios (waist vs head, entry/exit tapers, curvature energy, L-corners)
        n = len(rs)
        if n >= 5:
            k_head = max(1, int(round(0.20 * n)))
            head_r = float(np.mean(np.concatenate([rs[:k_head], rs[-k_head:]])))
            waist_r = float(np.median(rs[k_head:-k_head])) if n > 2 * k_head else float(np.median(rs))
            if head_r > 1e-3:
                waist_ratios.append(waist_r / head_r)
            idx15 = min(n - 1, max(1, int(round(0.15 * (n - 1)))))
            idx85 = max(0, min(n - 2, int(round(0.85 * (n - 1)))))
            if rs[idx15] > 1e-3:
                entry_tapers.append(float(rs[0] / rs[idx15]))
            if rs[idx85] > 1e-3:
                exit_tapers.append(float(rs[-1] / rs[idx85]))

            # Curvature & L-corners
            turn_sum = 0.0
            for i in range(1, n - 1):
                v1 = pts[i] - pts[i - 1]
                v2 = pts[i + 1] - pts[i]
                n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                if n1 > 1.0 and n2 > 1.0:
                    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))))
                    turn_sum += ang
                    if ang >= 48.0:
                        l_corners += 1
            curv_energies.append(turn_sum / max(arc, 1.0))

        # Heng 扛肩 angle & Shu vertical plumbness
        chord = float(np.linalg.norm(pts[-1] - pts[0]))
        if chord >= 60.0 and arc / max(chord, 1e-6) < 1.18:
            ang = math.degrees(math.atan2(pts[-1, 1] - pts[0, 1], pts[-1, 0] - pts[0, 0]))
            if abs(ang) <= 24.0:
                heng_angles.append(ang)
            elif 66.0 <= ang <= 114.0:
                shu_devs.append(ang - 90.0)

    # Compute T & X junctions across stroke pairs
    t_junc, x_cross = 0, 0
    for i in range(len(pts_arrays)):
        A, rA = pts_arrays[i]
        for j in range(i + 1, len(pts_arrays)):
            B, rB = pts_arrays[j]
            # Subsample for speed
            As = A[::max(1, len(A) // 10)]
            Bs = B[::max(1, len(B) // 10)]
            dmat = np.linalg.norm(As[:, None, :] - Bs[None, :, :], axis=-1)
            min_d = float(dmat.min())
            thresh = float(np.median(rA) + np.median(rB)) * 0.85
            if min_d <= max(18.0, thresh):
                idx_a, idx_b = np.unravel_index(int(np.argmin(dmat)), dmat.shape)
                end_a = (idx_a == 0 or idx_a == len(As) - 1)
                end_b = (idx_b == 0 or idx_b == len(Bs) - 1)
                if end_a or end_b:
                    t_junc += 1
                else:
                    x_cross += 1

    # Proportions & Layout
    if xs_ink:
        x0, x1 = max(0.0, min(xs_ink)), min(1000.0, max(xs_ink))
        y0, y1 = max(0.0, min(ys_ink)), min(1000.0, max(ys_ink))
    else:
        x0, y0, x1, y1 = 200.0, 200.0, 800.0, 800.0
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    cx = cx_num / max(mass_tot, 1.0) if mass_tot > 0 else 500.0
    cy = cy_num / max(mass_tot, 1.0) if mass_tot > 0 else 500.0
    ink_density = mass_tot / (bw * bh)
    # 中宫紧松度 (area-normalized inner 500x500 vs outer ring)
    zhonggong = (inner_mass / 250000.0) / max(outer_mass / 750000.0, 1e-6) if outer_mass > 1.0 else 3.0

    # QA Anomaly Detection
    anomalies = []
    penalties = 0.0
    if math.hypot(cx - 500.0, cy - 500.0) > 75.0:
        anomalies.append("off_center_centroid")
        penalties += 12.0
    if max(bw, bh) < 580.0 and len(sts) >= 3:
        anomalies.append("undersized_em_box")
        penalties += 15.0
    if ink_density > 0.52:
        anomalies.append("high_ink_density")
        penalties += 10.0
    if stale_bezier > 0:
        anomalies.append("stale_bezier_nodes")
        penalties += 15.0
    if all_r and max(all_r) > 48.0:
        anomalies.append("bloated_radius_gt48")
        penalties += 18.0
    if len(st_r_meds) >= 2:
        gm = float(np.median(st_r_meds))
        if any(r > gm * 1.90 or r < gm * 0.42 for r in st_r_meds):
            anomalies.append("stroke_width_imbalance")
            penalties += 10.0
    if len(heng_angles) >= 2 and (max(heng_angles) - min(heng_angles)) > 16.0:
        anomalies.append("heng_tilt_spread_gt16deg")
        penalties += 8.0
    can_cnt = mmh_counts.get(ch)
    if can_cnt is not None and len(sts) > can_cnt + 2 and corpus_name not in ("mogu_seal_shiguwen_50", "mogu_seal_lezhilun_72", "mogu_cursive_shupu_40", "mogu_running_hanshi_46"):
        anomalies.append("excess_stroke_count")
        penalties += 15.0

    ids_info = ids_map.get(ch, {"ids": ch, "op": "single", "radicals": [ch] if ch else []})
    r_arr = np.array(all_r, dtype=float) if all_r else np.array([12.0])

    return {
        "char": ch,
        "corpus": corpus_name,
        "script_style": script,
        "micro_features": {
            "mean_r": round(float(r_arr.mean()), 2),
            "std_r": round(float(r_arr.std()), 2),
            "p10_r": round(float(np.percentile(r_arr, 10)), 2),
            "p90_r": round(float(np.percentile(r_arr, 90)), 2),
            "pressure_modulation": round(float((np.percentile(r_arr, 90) - np.percentile(r_arr, 10)) / max(r_arr.mean(), 1e-3)), 3),
            "waist_to_head_ratio": round(float(np.median(waist_ratios)), 3) if waist_ratios else 1.0,
            "entry_taper_ratio": round(float(np.median(entry_tapers)), 3) if entry_tapers else 1.0,
            "exit_taper_ratio": round(float(np.median(exit_tapers)), 3) if exit_tapers else 1.0,
            "curvature_energy": round(float(np.mean(curv_energies)), 4) if curv_energies else 0.0,
        },
        "stroke_features": {
            "stroke_count": len(sts),
            "canonical_stroke_count": can_cnt,
            "stroke_count_delta": (len(sts) - can_cnt) if can_cnt is not None else None,
            "type_histogram": dict(type_hist),
            "total_arc_length": round(float(sum(arc_lens)), 1),
            "mean_stroke_length": round(float(np.mean(arc_lens)), 1) if arc_lens else 0.0,
            "heng_angle_mean_deg": round(float(np.mean(heng_angles)), 2) if heng_angles else None,
            "heng_angle_std_deg": round(float(np.std(heng_angles)), 2) if len(heng_angles) >= 2 else 0.0,
            "shu_plumb_dev_deg": round(float(np.mean(shu_devs)), 2) if shu_devs else None,
        },
        "radical_features": {
            "ids": ids_info["ids"],
            "ids_operator": ids_info["op"],
            "radicals": ids_info["radicals"],
            "left_right_mass_ratio": round(left_mass / max(mass_tot, 1.0), 3),
            "top_bottom_mass_ratio": round(top_mass / max(mass_tot, 1.0), 3),
        },
        "structural_features": {
            "t_junctions": t_junc,
            "x_crossings": x_cross,
            "l_corners": l_corners,
            "ink_density": round(ink_density, 3),
            "zhonggong_tightness": round(min(10.0, zhonggong), 3),
        },
        "proportion_features": {
            "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
            "width": round(bw, 1),
            "height": round(bh, 1),
            "aspect_ratio": round(bw / bh, 3),
            "em_fill_rate": round(max(bw, bh) / 1000.0, 3),
            "centroid_xy": [round(cx, 1), round(cy, 1)],
            "centroid_offset": [round(cx - 500.0, 1), round(cy - 500.0, 1)],
            "quadrant_mass": [round(q / max(mass_tot, 1.0), 3) for q in quads],
        },
        "qa_flags": {
            "anomalies": anomalies,
            "qa_score": round(max(0.0, 100.0 - penalties), 1),
        },
    }


def main():
    FEAT_DIR.mkdir(exist_ok=True)
    ids_map = load_ids()
    mmh_counts = load_mmh_counts()
    print(f"Loaded IDS ({len(ids_map)} chars) & MMH canonical counts ({len(mmh_counts)} chars)")

    all_records = []
    by_corpus = defaultdict(list)

    for fp in sorted(CORPUS_DIR.glob("*.jsonl")):
        cname = fp.stem
        for line in open(fp, encoding="utf-8"):
            if not line.strip():
                continue
            g = json.loads(line)
            feat = extract_glyph_features(g, cname, ids_map, mmh_counts)
            all_records.append(feat)
            by_corpus[cname].append(feat)

    out_jsonl = FEAT_DIR / "mogu_multidim_features.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Build per-corpus aggregated statistical DNA summary
    summary = {"total_glyphs_extracted": len(all_records), "corpora": {}}
    anom_counter = Counter()
    low_qa = []
    for cname, rows in by_corpus.items():
        h_angs = [r["stroke_features"]["heng_angle_mean_deg"] for r in rows if r["stroke_features"]["heng_angle_mean_deg"] is not None]
        scores = [r["qa_flags"]["qa_score"] for r in rows]
        for r in rows:
            for a in r["qa_flags"]["anomalies"]:
                anom_counter[a] += 1
            if r["qa_flags"]["qa_score"] < 90.0:
                low_qa.append((r["qa_flags"]["qa_score"], cname, r["char"], r["qa_flags"]["anomalies"]))
        summary["corpora"][cname] = {
            "glyph_count": len(rows),
            "mean_qa_score": round(float(np.mean(scores)), 2),
            "mean_r": round(float(np.mean([r["micro_features"]["mean_r"] for r in rows])), 2),
            "waist_to_head": round(float(np.median([r["micro_features"]["waist_to_head_ratio"] for r in rows])), 3),
            "pressure_mod": round(float(np.mean([r["micro_features"]["pressure_modulation"] for r in rows])), 3),
            "mean_heng_deg": round(float(np.mean(h_angs)), 2) if h_angs else None,
            "mean_aspect_ratio": round(float(np.mean([r["proportion_features"]["aspect_ratio"] for r in rows])), 3),
            "mean_em_fill": round(float(np.mean([r["proportion_features"]["em_fill_rate"] for r in rows])), 3),
            "mean_ink_density": round(float(np.mean([r["structural_features"]["ink_density"] for r in rows])), 3),
            "mean_zhonggong": round(float(np.mean([r["structural_features"]["zhonggong_tightness"] for r in rows])), 3),
        }

    low_qa.sort(key=lambda x: x[0])
    summary["anomaly_totals"] = dict(anom_counter)
    summary["flagged_below_90_count"] = len(low_qa)

    (FEAT_DIR / "by_script_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (FEAT_DIR / "qa_anomaly_report.json").write_text(json.dumps({
        "total_flagged_below_90": len(low_qa),
        "anomaly_totals": dict(anom_counter),
        "top_50_priority_review": [{"score": s, "corpus": c, "char": ch, "anomalies": an} for s, c, ch, an in low_qa[:50]],
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Extracted 6-layer multi-dimensional features for {len(all_records)} glyphs -> {out_jsonl.name}")
    print("Anomaly totals:", dict(anom_counter))
    print("\n=== PER-CORPUS MULTI-DIMENSIONAL DNA SUMMARY ===")
    for cname, st in summary["corpora"].items():
        print(f"  {cname:26s} n={st['glyph_count']:4d} QA={st['mean_qa_score']:5.1f} r={st['mean_r']:4.1f} waist={st['waist_to_head']:.2f} heng={str(st['mean_heng_deg']):>6s} ar={st['mean_aspect_ratio']:.2f} fill={st['mean_em_fill']:.2f} dens={st['mean_ink_density']:.2f} zg={st['mean_zhonggong']:.2f}")


if __name__ == "__main__":
    main()
