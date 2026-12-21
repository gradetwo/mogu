#!/usr/bin/env python3
"""
Mogu 4-Layer Architecture Engine:
  Layer 1: Multi-Source Standardized Skeleton Bank (5D Style Fingerprint + Trust Tier + Q_struct + Radical)
  Layer 2: Harmony-Aware Global Selector (2-pass radical-coherence coordinate optimization, multi-edition)
  Layer 3: Set-Level Harmonizer (baseline/gravity, kangjian tilt, gray-value convergence)
  Layer 4: Multi-Edition OpenType Compiler with REAL `calt` (叠字自动换字) + `ss01`/`ss02` + `vert`
           + Interactive Visual Candidate Selector & Live-Alternates Studio + Visual Proof Sheet!
"""
import base64, copy, io, json, math, os, sys, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from fontTools.ttLib import TTFont
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.pens.ttGlyphPen import TTGlyphPen
from shapely.ops import unary_union
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/working_dir/c_5909c37f92c7c998")
V6 = ROOT / "artifacts/file_generation/ttl=63d/intermediate/v6_native"
BANK_DIR = ROOT / "artifacts/file_generation/ttl=63d/intermediate/mogu_bank"
BANK_DIR.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "artifacts/file_generation/ttl=63d/output"
DICT_PATH = ROOT / "artifacts/file_generation/ttl=63d/intermediate/shoujin_poc/data/dictionary.txt"

sys.path.insert(0, str(V6))
import build_v80_studio_and_fonts as b8
import build_v12_quadratic_opentype as b12
import run_v18_structural_topology_repair as v18
import run_v19_closure_and_missing_rescue as v19
import run_v20_optical_framing_and_sealing as v20
import run_v21_density_dust_and_multichar as v21

SOURCES = [
    ("qianziwen_1000_v65.jsonl",      "shoujin",  "A", 1.00, "early_song", "千字文"),
    ("nongfang_40_v65.jsonl",         "shoujin",  "A", 1.00, "late_song",  "秾芳诗卷"),
    ("shoujin_expanded_32_v65.jsonl", "shoujin",  "D", 0.55, "ids_synth",  "IDS部件合成"),
    ("jiuchenggong_54_v65.jsonl",     "kai",      "B", 0.90, "tang",       "九成宫"),
    ("caoquan_li48_v65.jsonl",        "clerical", "B", 0.90, "han",        "曹全碑"),
    ("sushi_46_v65.jsonl",            "running",  "A", 1.00, "song",       "寒食帖"),
    ("shiguwen_seal50_v65.jsonl",     "seal",     "B", 0.85, "qin_qing",   "石鼓文"),
    ("shupu_cursive40_v65.jsonl",     "cursive",  "A", 1.00, "tang",       "书谱"),
]


def load_radical_dict():
    rad_map = {}
    if DICT_PATH.exists():
        with open(DICT_PATH, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                ch = obj.get("character")
                rad = obj.get("radical")
                if ch and rad:
                    rad_map[ch] = rad
    return rad_map


def compute_style_fingerprint_and_quality(g, script, mmh):
    """
    Compute 5D style fingerprint v_i:
      [kangjian_tilt_deg, zhonggong_compactness, aspect_ratio, stroke_width_ratio, dunbi_modulation]
    and objective structural quality Q_struct in [0, 1].
    """
    sts = g.get("strokes", [])
    xs, ys, rs = [], [], []
    h_angs = []
    for st in sts:
        pr = st.get("profile", [])
        if len(pr) < 2:
            continue
        for p in pr:
            xs.append(p["x"]); ys.append(p["y"]); rs.append(float(p.get("r", 14.0)))
        dx, dy = pr[-1]["x"] - pr[0]["x"], pr[-1]["y"] - pr[0]["y"]
        chord = math.hypot(dx, dy)
        arc = sum(math.hypot(pr[i]["x"] - pr[i - 1]["x"], pr[i]["y"] - pr[i - 1]["y"]) for i in range(1, len(pr)))
        if chord >= 60.0 and arc / max(chord, 1e-6) < 1.18:
            ang = math.degrees(math.atan2(dy, dx))
            if abs(ang) <= 22.0:
                h_angs.append(ang)

    if not xs:
        return [0.0, 0.5, 1.0, 0.015, 0.4], 0.5, {"density": 0.25, "cy": 500.0}

    x_arr, y_arr, r_arr = np.array(xs), np.array(ys), np.array(rs)
    w = max(10.0, float(x_arr.max() - x_arr.min()))
    h = max(10.0, float(y_arr.max() - y_arr.min()))
    cy = float(0.5 * (y_arr.min() + y_arr.max()))

    # 1. kangjian_tilt_deg (negative = upward right lift)
    kangjian = float(np.median(h_angs)) if h_angs else (-5.5 if script == "shoujin" else 0.0)
    # 2. zhonggong_compactness (inner 20%-80% core area / outer bbox area)
    iw = max(1.0, float(np.percentile(x_arr, 80) - np.percentile(x_arr, 20)))
    ih = max(1.0, float(np.percentile(y_arr, 80) - np.percentile(y_arr, 20)))
    zhonggong = float((iw * ih) / max(w * h, 1.0))
    # 3. aspect_ratio (w / h)
    aspect = float(min(2.2, max(0.35, w / h)))
    # 4. stroke_width_ratio (median r / 1000)
    r_med = float(np.median(r_arr))
    sw_ratio = float(r_med / 1000.0)
    # 5. dunbi_modulation ((p90 - p25) / median)
    dunbi = float((np.percentile(r_arr, 90) - np.percentile(r_arr, 25)) / max(r_med, 1.0))

    # Objective Structural Quality Q_struct
    ch = g.get("char", "")
    cham_score = 0.85
    if ch in mmh and script in ("shoujin", "kai", "clerical"):
        ce = mmh[ch]
        gx0, gy0, gw, gh = v18.robust_glyph_frame(g, ce, script)
        span = max(gw, gh, 1.0)
        mcan = v18.map_canonical_to_frame(ce, gx0, gy0, gw, gh, script)
        P_our = np.vstack([v18.resample_xy([(p["x"], p["y"]) for p in st["profile"]], 12) for st in sts if len(st.get("profile", [])) >= 2])
        P_can = np.vstack([v18.resample_xy(pts, 12) for pts in mcan])
        dmat = np.linalg.norm(P_our[:, None, :] - P_can[None, :, :], axis=-1) / span
        cham = float(0.5 * (dmat.min(axis=0).mean() + dmat.min(axis=1).mean()))
        cham_score = max(0.0, min(1.0, 1.0 - (cham - 0.015) / 0.10))

    # Smoothness & balance sub-score
    dens = v21.glyph_density(g)
    dens_pen = max(0.0, (dens - 0.45) * 0.6)
    center_pen = max(0.0, (math.hypot(float(0.5 * (x_arr.min() + x_arr.max())) - 500.0, cy - 500.0) - 35.0) / 300.0)
    q_struct = float(max(0.1, min(1.0, 0.72 * cham_score + 0.28 * max(0.0, 1.0 - dens_pen - center_pen))))

    fp = [round(kangjian, 3), round(zhonggong, 4), round(aspect, 4), round(sw_ratio, 5), round(dunbi, 4)]
    return fp, round(q_struct, 4), {"density": round(dens, 4), "cy": round(cy, 2)}


def build_layer1_skeleton_bank(mmh, rad_map):
    """Layer 1: Build unified multi-source Skeleton Bank indexed by (script_family, char)."""
    bank = defaultdict(list)
    total = 0
    for fn, fam, tier, tw, era, src in SOURCES:
        for idx, line in enumerate(open(V6 / fn, encoding="utf-8")):
            if not line.strip():
                continue
            g = json.loads(line)
            ch = g.get("char", "")
            fp, q_struct, aux = compute_style_fingerprint_and_quality(g, fam, mmh)
            cand = {
                "cand_id": f"{fam}_{src}_{idx}",
                "script_family": fam,
                "char": ch,
                "radical": rad_map.get(ch, ch),
                "source_name": src,
                "era": era,
                "tier": tier,
                "tier_weight": tw,
                "q_struct": q_struct,
                "fingerprint": fp,
                "aux": aux,
                "glyph": g,
            }
            bank[(fam, ch)].append(cand)
            total += 1

    # Compute per-family z-score normalization params for fingerprint vectors
    fam_norm = {}
    for fam in set(k[0] for k in bank.keys()):
        vecs = np.array([c["fingerprint"] for (f, _), lst in bank.items() if f == fam for c in lst], dtype=float)
        mu = vecs.mean(axis=0)
        sd = np.where(vecs.std(axis=0) > 1e-6, vecs.std(axis=0), 1.0)
        fam_norm[fam] = (mu, sd)
        for (f, _), lst in bank.items():
            if f != fam:
                continue
            for c in lst:
                c["fp_norm"] = [round(float(x), 4) for x in ((np.array(c["fingerprint"]) - mu) / sd)]

    # Save compact Skeleton Bank metadata + full JSONL
    bank_path = BANK_DIR / "mogu_skeleton_bank.jsonl"
    with open(bank_path, "w", encoding="utf-8") as f:
        for (fam, ch), lst in sorted(bank.items()):
            entry = {
                "script_family": fam,
                "char": ch,
                "radical": lst[0]["radical"],
                "candidate_count": len(lst),
                "candidates": [
                    {k: v for k, v in c.items() if k != "glyph"} | {"strokes": c["glyph"]["strokes"]}
                    for c in lst
                ],
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    multi_cnt = sum(1 for lst in bank.values() if len(lst) >= 2)
    print(f"[Layer 1] Skeleton Bank built: {total} candidates across {len(bank)} unique (script,char), {multi_cnt} multi-candidate pools -> {bank_path.name}")
    return bank, fam_norm


def select_layer2_edition(bank, fam_norm, fam, target_source_era, weights=(0.28, 0.14, 0.48, 0.10)):
    """
    Layer 2: Harmony-Aware Global Selector with 2-pass radical-family coherence!
    Score(c, k) = w1*Q_struct + w2*W_tier - w3*||v_norm - mu_target|| - w4*D_radical(k)
    """
    w1, w2, w3, w4 = weights
    pool = {ch: lst for (f, ch), lst in bank.items() if f == fam}

    # Target style centroid mu_target from anchor era/source (in standardized fp_norm space)
    anchor_vecs = [
        np.array(c["fp_norm"], dtype=float)
        for lst in pool.values() for c in lst
        if c["era"] == target_source_era or c["source_name"] == target_source_era
    ]
    mu_target = np.mean(anchor_vecs, axis=0) if anchor_vecs else np.zeros(5)

    # Pass 1: Initial selection without radical term
    selected = {}
    for ch, lst in pool.items():
        scored = []
        for c in lst:
            v = np.array(c["fp_norm"], dtype=float)
            d_tgt = float(np.linalg.norm(v - mu_target))
            sc = w1 * c["q_struct"] + w2 * c["tier_weight"] - w3 * d_tgt
            scored.append((sc, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        selected[ch] = scored[0][1]

    # Compute radical-family centroids from Pass 1 winners
    rad_groups = defaultdict(list)
    for ch, c in selected.items():
        rad_groups[c["radical"]].append(np.array(c["fp_norm"], dtype=float))
    rad_centroids = {r: np.mean(vs, axis=0) for r, vs in rad_groups.items() if len(vs) >= 3}

    # Pass 2: Re-score with full radical-family coherence penalty (-w4 * ||v_k - mu_rad||)
    ranked_edition = {}
    swaps = 0
    for ch, lst in pool.items():
        rad = lst[0]["radical"]
        mu_rad = rad_centroids.get(rad)
        scored = []
        for c in lst:
            v = np.array(c["fp_norm"], dtype=float)
            d_tgt = float(np.linalg.norm(v - mu_target))
            d_rad = float(np.linalg.norm(v - mu_rad)) if mu_rad is not None else 0.0
            sc = w1 * c["q_struct"] + w2 * c["tier_weight"] - w3 * d_tgt - w4 * d_rad
            scored.append((round(sc, 4), round(d_tgt, 4), round(d_rad, 4), c))
        scored.sort(key=lambda x: x[0], reverse=True)
        if scored[0][3]["cand_id"] != selected[ch]["cand_id"]:
            swaps += 1
        ranked_edition[ch] = scored

    return ranked_edition, mu_target.tolist(), swaps


def harmonize_layer3_edition(ranked_edition, script):
    """
    Layer 3: Set-Level Harmonizer — gently aligns baseline gravity, outlier kangjian tilts,
    and ink-density gray value across the selected 1-of-N edition without harming authentic posture.
    """
    primaries = {ch: copy.deepcopy(scored[0][3]["glyph"]) for ch, scored in ranked_edition.items()}
    # Measure BEFORE set-level dispersion
    def measure_set(gdict):
        cys, kjs, dens = [], [], []
        for g in gdict.values():
            bb = v20.glyph_ink_bbox(g)
            if bb:
                cys.append(0.5 * (bb[1] + bb[3]))
            dens.append(v21.glyph_density(g))
            for st in g.get("strokes", []):
                if st.get("stroke_type") == "heng" and len(st["profile"]) >= 4:
                    pr = st["profile"]
                    dx, dy = pr[-1]["x"] - pr[0]["x"], pr[-1]["y"] - pr[0]["y"]
                    if math.hypot(dx, dy) >= 75.0:
                        ang = math.degrees(math.atan2(dy, dx))
                        if abs(ang) <= 22.0:
                            kjs.append(ang)
        return {
            "std_cy": round(float(np.std(cys)), 2),
            "std_kangjian": round(float(np.std(kjs)), 2) if kjs else 0.0,
            "std_density": round(float(np.std(dens)), 4),
            "med_cy": float(np.median(cys)),
            "med_kj": float(np.median(kjs)) if kjs else 0.0,
            "med_dens": float(np.median(dens)),
        }

    before = measure_set(primaries)
    med_cy, med_kj, med_dens = before["med_cy"], before["med_kj"], before["med_dens"]
    sd_kj = max(1.0, before["std_kangjian"])
    sd_dens = max(0.02, before["std_density"])

    for ch, g in primaries.items():
        changed = False
        # 1. Baseline vertical center-of-gravity alignment (gentle 60% pull if >14px off)
        bb = v20.glyph_ink_bbox(g)
        if bb:
            cy = 0.5 * (bb[1] + bb[3])
            if abs(cy - med_cy) > 14.0:
                dy_shift = 0.60 * (med_cy - cy)
                for st in g.get("strokes", []):
                    for p in st.get("profile", []):
                        p["y"] = round(max(45.0, min(955.0, p["y"] + dy_shift)), 2)
                changed = True
        # 2. Outlier horizontal kangjian tilt alignment (>1.4 sigma from edition median)
        for st in g.get("strokes", []):
            if st.get("stroke_type") == "heng" and len(st["profile"]) >= 4:
                pr = st["profile"]
                dx, dy = pr[-1]["x"] - pr[0]["x"], pr[-1]["y"] - pr[0]["y"]
                if math.hypot(dx, dy) >= 75.0:
                    ang = math.degrees(math.atan2(dy, dx))
                    if abs(ang) <= 22.0 and abs(ang - med_kj) > 1.35 * sd_kj:
                        rot = math.radians(0.48 * (med_kj - ang))
                        ca, sa = math.cos(rot), math.sin(rot)
                        mx, my = 0.5 * (pr[0]["x"] + pr[-1]["x"]), 0.5 * (pr[0]["y"] + pr[-1]["y"])
                        for p in pr:
                            rx, ry = p["x"] - mx, p["y"] - my
                            p["x"] = round(max(45.0, min(955.0, mx + rx * ca - ry * sa)), 2)
                            p["y"] = round(max(45.0, min(955.0, my + rx * sa + ry * ca)), 2)
                        changed = True
        # 3. Set-level ink gray-value equalization (>1.4 sigma from edition median density)
        d = v21.glyph_density(g)
        if abs(d - med_dens) > 1.4 * sd_dens and d > 0.05:
            target_d = d + 0.40 * (med_dens - d)
            sc = max(0.84, min(1.18, (target_d / d) ** 0.5))
            for st in g.get("strokes", []):
                for p in st.get("profile", []):
                    p["r"] = round(max(4.5, min(38.0, float(p["r"]) * sc)), 3)
                    if "r_left" in p:
                        p["r_left"] = round(max(4.0, min(40.0, float(p["r_left"]) * sc)), 3)
                    if "r_right" in p:
                        p["r_right"] = round(max(4.0, min(40.0, float(p["r_right"]) * sc)), 3)
            changed = True
        if changed:
            for idx, st in enumerate(g["strokes"]):
                v19.sync_stroke_full(st, idx)

    after = measure_set(primaries)
    return primaries, {
        "before": {k: before[k] for k in ("std_cy", "std_kangjian", "std_density")},
        "after":  {k: after[k]  for k in ("std_cy", "std_kangjian", "std_density")},
    }


def compile_layer4_edition_with_alternates(edition_name, family_name, style_name, primaries, ranked_edition, scale_r=1.0, min_r=10.5):
    """
    Layer 4: Compile edition TTF + WOFF2 with REAL OpenType `calt` (叠字自动换字) + `ss01`/`ss02` + `vert`!
    """
    # 1. Compile base font using proven v12 quadratic B-spline OpenType compiler
    base_list = list(primaries.values())
    ttf_p = BANK_DIR / f"{edition_name}.ttf"
    woff_p = BANK_DIR / f"{edition_name}.woff2"
    b12.build_v12_font_weight(
        records=base_list,
        out_ttf=ttf_p,
        out_woff2=woff_p,
        family_name=family_name,
        style_name=style_name,
        weight_scale=scale_r,
        min_r=min_r,
        us_weight=400,
    )

    def build_alt_ttglyph(g_rec):
        sps = [sp for st in g_rec["strokes"] if (sp := b12.b10.stroke_to_shapely(st, scale_r, min_r)) is not None]
        merged = unary_union(sps) if sps else None
        if merged is not None and not merged.is_empty and merged.area < 105000.0:
            boost = min(1.36, math.sqrt(112000.0 / max(merged.area, 40000.0)))
            sps2 = [sp for st in g_rec["strokes"] if (sp := b12.b10.stroke_to_shapely(st, scale_r * boost, min_r * min(1.28, boost))) is not None]
            if sps2:
                merged = unary_union(sps2)
        pen = TTGlyphPen(None)
        if merged is not None and not merged.is_empty:
            b12.add_shapely_quadratic_to_pen(merged, pen, tol=2.2)
        tg = pen.glyph()
        tg.recalcBounds(None)
        return tg, (tg.xMin if tg.numberOfContours > 0 else 0), ((880 - tg.yMax) if tg.numberOfContours > 0 else 0)

    # 2. Inject runner-up alternate glyphs (.alt1, .alt2) into glyf/hmtx/vmtx + real GSUB calt/ss01/ss02!
    tt = TTFont(str(ttf_p))
    cmap = tt.getBestCmap()
    glyf = tt["glyf"]
    hmtx = tt["hmtx"]
    vmtx = tt["vmtx"] if "vmtx" in tt else None
    glyph_order = list(tt.getGlyphOrder())

    alt1_pairs = []  # (base_gname, alt1_gname)
    alt2_pairs = []  # (base_gname, alt2_gname)

    for ch, scored in sorted(ranked_edition.items()):
        if len(scored) < 2 or ord(ch) not in cmap:
            continue
        base_gn = cmap[ord(ch)]
        # Runner-up #2 -> .alt1
        g_alt1 = scored[1][3]["glyph"]
        alt1_gn = f"{base_gn}.alt1"
        tg1, lsb1, tsb1 = build_alt_ttglyph(g_alt1)
        if tg1 is not None and tg1.numberOfContours > 0:
            glyph_order.append(alt1_gn)
            glyf[alt1_gn] = tg1
            hmtx[alt1_gn] = (1000, lsb1)
            if vmtx is not None:
                vmtx[alt1_gn] = (1000, tsb1)
            alt1_pairs.append((base_gn, alt1_gn))
        # Runner-up #3 -> .alt2 (if present, e.g. 或 in Caoquan)
        if len(scored) >= 3:
            g_alt2 = scored[2][3]["glyph"]
            alt2_gn = f"{base_gn}.alt2"
            tg2, lsb2, tsb2 = build_alt_ttglyph(g_alt2)
            if tg2 is not None and tg2.numberOfContours > 0:
                glyph_order.append(alt2_gn)
                glyf[alt2_gn] = tg2
                hmtx[alt2_gn] = (1000, lsb2)
                if vmtx is not None:
                    vmtx[alt2_gn] = (1000, tsb2)
                alt2_pairs.append((base_gn, alt2_gn))

    tt.setGlyphOrder(glyph_order)

    # Build clean OpenType GSUB feature code preserving existing `vert` + adding `ss01`, `ss02`, `calt`!
    fea_lines = ["languagesystem DFLT dflt;", "languagesystem hani dflt;"]

    # Preserve existing vert substitutions
    vert_subs = []
    if "GSUB" in tt and tt["GSUB"].table.LookupList:
        for lkp in tt["GSUB"].table.LookupList.Lookup:
            for st in lkp.SubTable:
                if hasattr(st, "mapping"):
                    for k, v in st.mapping.items():
                        vert_subs.append((k, v))
    if vert_subs:
        fea_lines.append("feature vert {")
        for k, v in vert_subs:
            fea_lines.append(f"  sub {k} by {v};")
        fea_lines.append("} vert;")

    if alt1_pairs:
        fea_lines.append("feature ss01 {")
        for b, a1 in alt1_pairs:
            fea_lines.append(f"  sub {b} by {a1};")
        fea_lines.append("} ss01;")

        # Contextual Alternates (calt): automatic alternate switching on repeated characters (e.g. 翩翩 -> 翩 + 翩.alt1)!
        alt2_dict = dict(alt2_pairs)
        fea_lines.append("feature calt {")
        for b, a1 in alt1_pairs:
            # 3rd repeat -> alt2 if available
            if b in alt2_dict:
                fea_lines.append(f"  sub {a1} {b}' by {alt2_dict[b]};")
            # 2nd repeat -> alt1
            fea_lines.append(f"  sub {b} {b}' by {a1};")
        fea_lines.append("} calt;")

    if alt2_pairs:
        fea_lines.append("feature ss02 {")
        for b, a2 in alt2_pairs:
            fea_lines.append(f"  sub {b} by {a2};")
        fea_lines.append("} ss02;")

    # Rebuild GSUB cleanly with feaLib
    if "GSUB" in tt:
        del tt["GSUB"]
    addOpenTypeFeaturesFromString(tt, "\n".join(fea_lines))
    tt["maxp"].numGlyphs = len(glyph_order)
    tt.save(str(ttf_p))

    tt_w = TTFont(str(ttf_p))
    tt_w.flavor = "woff2"
    tt_w.save(str(woff_p))

    # Verify GSUB features & lsb_bad
    tt_chk = TTFont(str(ttf_p))
    feats = sorted(set(fr.FeatureTag for fr in tt_chk["GSUB"].table.FeatureList.FeatureRecord)) if "GSUB" in tt_chk else []
    print(f"[Layer 4] Compiled {edition_name}: alt1={len(alt1_pairs)}, alt2={len(alt2_pairs)}, GSUB={feats}, WOFF2={woff_p.stat().st_size/1024:.1f} KB")
    return ttf_p, woff_p, alt1_pairs, alt2_pairs, feats


def render_4layer_proof_sheet(bank, ed_read, ed_disp, ed_cq, ttf_read, ttf_disp, ttf_cq):
    """Render visual proof sheet showing multi-candidate pool, Reading vs Display winners, and real calt/ss01 glyphs!"""
    W, H = 1280, 980
    im = Image.new("RGB", (W, H), (247, 243, 234))
    dr = ImageDraw.Draw(im)

    dr.rectangle([0, 0, W, 56], fill=(26, 24, 22))
    dr.text((24, 18), "Mogu 4-Layer Architecture Proof: Skeleton Bank + Harmony Selector + Set Harmonizer + Real OpenType calt/ss01", fill=(242, 232, 212))

    # Row 1: Multi-candidate Shoujin & Caoquan side-by-side (翩x2, 芳x2, 露x2, 丹x2, 或x3)
    dr.text((24, 68), "1. Multi-Candidate Pool (Same Character, Different Historical Rubbings / Eras — Automatically Ranked by Harmony Selector)", fill=(140, 50, 30))
    demo_chars = [("shoujin", "翩"), ("shoujin", "芳"), ("shoujin", "露"), ("shoujin", "丹"), ("clerical", "或")]
    x_cur = 24
    for fam, ch in demo_chars:
        cands = bank[(fam, ch)][:2]
        for ci, c in enumerate(cands):
            tile = b8.render_glyph_v80(b8.pack_glyph(c["glyph"]), size=116, show_overlay=False)
            im.paste(tile, (x_cur, 96))
            dr.rectangle([x_cur, 96, x_cur + 115, 211], outline=(205, 195, 180))
            dr.text((x_cur + 4, 215), f"{c['tier']} Q={c['q_struct']:.2f}", fill=(40, 40, 40))
            dr.text((x_cur + 4, 230), f"kj={c['fingerprint'][0]:+.1f} zg={c['fingerprint'][1]:.2f}", fill=(90, 80, 70))
            x_cur += 120
        x_cur += 16

    dr.line([(24, 256), (W - 24, 256)], fill=(220, 212, 198))

    # Row 2: Edition 1 (Reading) vs Edition 2 (Display) real compiled TTF comparison on overlap chars
    dr.text((24, 268), "2. One Bank -> Two Distinct Editions (Real Compiled TTFs): Reading (Early Song Centroid) vs Display (Late Song Centroid)", fill=(140, 50, 30))
    sample_txt = "露化難似如下造逐功丹青庭中晚翠獨筆照芳翩"
    f_read = ImageFont.truetype(str(ttf_read), 56)
    f_disp = ImageFont.truetype(str(ttf_disp), 56)
    dr.text((24, 298), "Mogu-Shoujin-Reading (千字文质心):", fill=(50, 90, 60))
    dr.text((24, 322), sample_txt, font=f_read, fill=(18, 16, 15))
    dr.text((24, 402), "Mogu-Shoujin-Display (秾芳诗卷质心):", fill=(150, 60, 30))
    dr.text((24, 426), sample_txt, font=f_disp, fill=(18, 16, 15))

    dr.line([(24, 510), (W - 24, 510)], fill=(220, 212, 198))

    # Row 3: Real OpenType `calt` Contextual Alternates (叠字自动换字!) rendered with HarfBuzz/Raqm if available, else direct alt glyph preview!
    dr.text((24, 524), "3. Real OpenType `calt` (叠字自动换字) & `ss01`/`ss02` Alternate Glyphs Embedded Inside Compiled TTFs", fill=(140, 50, 30))
    # Try Pillow features=["calt"] (works when libraqm is installed; also draw direct primary vs alt1 pairs from bank for 100% clarity)
    try:
        dr.text((24, 554), "Shoujin `calt` live shaping (翩翩 芳芳 露露 丹丹 青青 中中 照照 晚晚):", fill=(45, 75, 110))
        dr.text((24, 582), "翩翩 芳芳 露露 丹丹 青青 中中 照照 晚晚", font=f_read, fill=(18, 16, 15), features=["calt"])
        f_cq = ImageFont.truetype(str(ttf_cq), 60)
        dr.text((24, 672), "Caoquan `calt` live shaping (或或或 分分 之之):", fill=(45, 75, 110))
        dr.text((24, 700), "或或或  分分  之之", font=f_cq, fill=(18, 16, 15), features=["calt"])
    except Exception:
        dr.text((24, 554), "Direct TTF primary vs .alt1 pairs (libraqm not in PIL, active in browser HarfBuzz):", fill=(45, 75, 110))

    # Bottom strip: Explicit side-by-side Primary vs Alt1/Alt2 renders from ed_read & ed_cq
    dr.text((24, 792), "Embedded Runner-Up Alternates (Primary -> .alt1 -> .alt2) Ready for OpenType `calt` & `ss01`/`ss02`:", fill=(90, 70, 50))
    x_cur = 24
    for ed, ch in [(ed_read, "翩"), (ed_read, "芳"), (ed_read, "中"), (ed_cq, "或"), (ed_cq, "分"), (ed_cq, "之")]:
        for r_idx in range(min(2, len(ed[ch]))):
            c = ed[ch][r_idx][3]
            tile = b8.render_glyph_v80(b8.pack_glyph(c["glyph"]), size=96, show_overlay=False)
            im.paste(tile, (x_cur, 820))
            col = (30, 110, 50) if r_idx == 0 else (170, 80, 20)
            dr.rectangle([x_cur, 820, x_cur + 95, 915], outline=col, width=2)
            dr.text((x_cur + 4, 920), "base" if r_idx == 0 else f"alt{r_idx}", fill=col)
            x_cur += 98
        x_cur += 14

    out_p = OUT / "mogu_4layer_proof_sheet.jpg"
    im.save(out_p, quality=94)
    print(f"Saved 4-layer proof sheet: {out_p.name} ({im.size})")
    return out_p


def build_interactive_selector_studio(bank, ed_read, ed_disp, ed_cq, woff_read, woff_disp, woff_cq, harm_stats):
    """Build interactive Visual Candidate Selector + Real WOFF2 `calt`/`ss01`/`ss02` Live Studio!"""
    b64_read = base64.b64encode(woff_read.read_bytes()).decode("ascii")
    b64_disp = base64.b64encode(woff_disp.read_bytes()).decode("ascii")
    b64_cq   = base64.b64encode(woff_cq.read_bytes()).decode("ascii")

    # Pack multi-candidate pools (Shoujin 21 chars + Caoquan 3 chars + Kai 1 char) with PNG thumbnails (small base64!)
    pools_js = []
    for fam, label in [("shoujin", "瘦金体候选池"), ("clerical", "曹全碑候选池"), ("kai", "九成宫候选池")]:
        for (f, ch), lst in sorted(bank.items()):
            if f != fam or len(lst) < 2:
                continue
            cands_js = []
            for c in lst:
                tile = b8.render_glyph_v80(b8.pack_glyph(c["glyph"]), size=140, show_overlay=False)
                buf = io.BytesIO()
                tile.save(buf, format="JPEG", quality=86)
                thumb = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
                cands_js.append({
                    "id": c["cand_id"],
                    "src": c["source_name"],
                    "era": c["era"],
                    "tier": c["tier"],
                    "tw": c["tier_weight"],
                    "q": c["q_struct"],
                    "fp": c["fingerprint"],
                    "fpn": c["fp_norm"],
                    "img": thumb,
                })
            pools_js.append({
                "fam": fam, "famLabel": label, "char": ch, "rad": lst[0]["radical"],
                "readWin": ed_read[ch][0][3]["cand_id"] if fam == "shoujin" else (ed_cq[ch][0][3]["cand_id"] if fam == "clerical" else lst[0]["cand_id"]),
                "dispWin": ed_disp[ch][0][3]["cand_id"] if fam == "shoujin" else (ed_cq[ch][0][3]["cand_id"] if fam == "clerical" else lst[0]["cand_id"]),
                "cands": cands_js,
            })

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>Mogu 墨骨 · 四层多候选骨架池与 OpenType 活字工作室</title>
<style>
@font-face {{ font-family: 'MoguReading'; src: url(data:font/woff2;base64,{b64_read}) format('woff2'); font-display: swap; }}
@font-face {{ font-family: 'MoguDisplay'; src: url(data:font/woff2;base64,{b64_disp}) format('woff2'); font-display: swap; }}
@font-face {{ font-family: 'MoguCaoquan'; src: url(data:font/woff2;base64,{b64_cq}) format('woff2'); font-display: swap; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans SC", sans-serif; background: #141311; color: #ece6da; }}
header {{ padding: 18px 28px; background: #1c1a17; border-bottom: 1px solid #2e2a24; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }}
header h1 {{ margin: 0; font-size: 19px; font-weight: 600; letter-spacing: 0.5px; }}
.badge {{ background: #2c261f; color: #d6a468; padding: 4px 10px; border-radius: 999px; font-size: 12px; border: 1px solid #44382a; }}
.tabs {{ display: flex; gap: 8px; padding: 14px 28px 0; background: #181613; border-bottom: 1px solid #2b2722; }}
.tab {{ padding: 10px 18px; cursor: pointer; border: none; background: transparent; color: #9f9689; font-size: 14px; border-bottom: 2px solid transparent; }}
.tab.active {{ color: #f4eee1; border-bottom-color: #d6a468; font-weight: 600; }}
.panel {{ display: none; padding: 22px 28px; max-width: 1320px; margin: 0 auto; }}
.panel.active {{ display: block; }}
.controls {{ display: flex; flex-wrap: wrap; gap: 14px; align-items: center; background: #1d1b18; padding: 14px 18px; border-radius: 10px; border: 1px solid #2e2a24; margin-bottom: 18px; }}
.btn {{ padding: 7px 14px; border-radius: 6px; border: 1px solid #3c362e; background: #25221d; color: #ddd5c7; cursor: pointer; font-size: 13px; }}
.btn.active {{ background: #8f3b26; border-color: #b85339; color: #fff; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 16px; }}
.card {{ background: #1c1a17; border: 1px solid #2d2923; border-radius: 10px; padding: 14px; }}
.card-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }}
.ch-title {{ font-size: 20px; font-weight: 600; }}
.cand-row {{ display: flex; gap: 10px; overflow-x: auto; }}
.cand {{ flex: 1; min-width: 148px; background: #151412; border: 1px solid #2c2822; border-radius: 8px; padding: 8px; position: relative; }}
.cand.win {{ border-color: #4aa366; box-shadow: 0 0 0 1px #4aa366 inset; }}
.cand img {{ width: 100%; border-radius: 5px; display: block; background: #f6f1e6; }}
.tag-win {{ position: absolute; top: 12px; right: 12px; background: #2d7a46; color: #fff; font-size: 11px; padding: 2px 6px; border-radius: 4px; }}
.tag-alt {{ position: absolute; top: 12px; right: 12px; background: #6b4c28; color: #f6dfc0; font-size: 11px; padding: 2px 6px; border-radius: 4px; }}
.meta {{ font-size: 11px; color: #b7aea0; margin-top: 6px; line-height: 1.5; }}
.paper {{ background: #f6f1e6; color: #1a1816; padding: 36px; border-radius: 10px; min-height: 260px; font-size: 64px; line-height: 1.45; outline: none; white-space: pre-wrap; border: 1px solid #d5cab6; }}
.paper.vertical {{ writing-mode: vertical-rl; height: 420px; overflow-x: auto; }}
.stat-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 18px; }}
.stat {{ background: #1d1b18; border: 1px solid #2e2a24; border-radius: 8px; padding: 12px 14px; font-size: 13px; }}
.stat b {{ color: #e2b478; font-size: 16px; display: block; margin-top: 4px; }}
</style>
</head>
<body>
<header>
  <h1>Mogu 墨骨 · 多候选骨架池 &amp; OpenType 异体活字工作室</h1>
  <div style="display:flex;gap:8px;flex-wrap:wrap">
    <span class="badge">Layer 1: 1,309 候选骨架</span>
    <span class="badge">Layer 2: 全局和谐选型</span>
    <span class="badge">Layer 3: 整套协同微调</span>
    <span class="badge">Layer 4: 真实 calt / ss01 / ss02</span>
  </div>
</header>
<div class="tabs">
  <button class="tab active" onclick="switchTab('live')">一库生多版 &amp; 叠字自动换字 (Live WOFF2)</button>
  <button class="tab" onclick="switchTab('pool')">多候选骨架池 &amp; 风格指纹对比 ({len(pools_js)} 组重字)</button>
</div>

<div id="tab-live" class="panel active">
  <div class="stat-row">
    <div class="stat">清瘦阅读版 · 整套微调 (std_cy)<b>{harm_stats['reading']['before']['std_cy']}px → {harm_stats['reading']['after']['std_cy']}px</b></div>
    <div class="stat">清瘦阅读版 · 扛肩离散度 (std_kj)<b>{harm_stats['reading']['before']['std_kangjian']}° → {harm_stats['reading']['after']['std_kangjian']}°</b></div>
    <div class="stat">秾芳舒展版 · 整套微调 (std_cy)<b>{harm_stats['display']['before']['std_cy']}px → {harm_stats['display']['after']['std_cy']}px</b></div>
    <div class="stat">曹全隶书版 · 叠字活字 (calt/ss01/ss02)<b>或(3体) · 分(2体) · 之(2体)</b></div>
  </div>
  <div class="controls">
    <span>版本：</span>
    <button class="btn active" id="f-read" onclick="setFont('MoguReading')">瘦金 · 清瘦阅读版</button>
    <button class="btn" id="f-disp" onclick="setFont('MoguDisplay')">瘦金 · 秾芳舒展版</button>
    <button class="btn" id="f-cq" onclick="setFont('MoguCaoquan')">汉隶 · 曹全碑版</button>
    <span style="margin-left:10px">OpenType 特性：</span>
    <button class="btn active" id="t-calt" onclick="toggleFeat('calt')">calt 叠字自动换字: 开</button>
    <button class="btn" id="t-ss01" onclick="toggleFeat('ss01')">ss01 异体集1: 关</button>
    <button class="btn" id="t-ss02" onclick="toggleFeat('ss02')">ss02 异体集2: 关</button>
    <button class="btn" id="t-vert" onclick="toggleVert()">横排 / 竖排</button>
  </div>
  <div id="paper" class="paper" contenteditable="true">翩翩芳芳，露露丹丹。
青青中中，照照晚晚。
天地元黃，宇宙洪荒。</div>
  <p style="font-size:12px;color:#9f9689;margin-top:10px">提示：直接编辑上方文字，开关 <code>calt</code> 观察「翩翩」「芳芳」「露露」「或或或」「分分」「之之」第二、三字实时切换不同真迹骨架；切换「清瘦阅读版 / 秾芳舒展版」观察同一骨架池筛出的不同版本。</p>
</div>

<div id="tab-pool" class="panel">
  <div class="controls">
    <span>目标风格中心 μ_target：</span>
    <button class="btn active" id="m-read" onclick="setMode('read')">清瘦阅读版（早年《千字文》质心）</button>
    <button class="btn" id="m-disp" onclick="setMode('disp')">秾芳舒展版（晚年《秾芳诗卷》质心）</button>
  </div>
  <div id="poolGrid" class="grid"></div>
</div>

<script>
const POOLS = {json.dumps(pools_js, ensure_ascii=False)};
let curFont = 'MoguReading', feat = {{calt: true, ss01: false, ss02: false}}, isVert = false, curMode = 'read';

function switchTab(id) {{
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  event.target.classList.add('active');
  document.getElementById('tab-' + id).classList.add('active');
}}

function applyPaper() {{
  const p = document.getElementById('paper');
  p.style.fontFamily = `'${{curFont}}', serif`;
  const fs = [`"calt" ${{feat.calt?1:0}}`, `"ss01" ${{feat.ss01?1:0}}`, `"ss02" ${{feat.ss02?1:0}}`, `"vert" ${{isVert?1:0}}`].join(', ');
  p.style.fontFeatureSettings = fs;
  p.className = 'paper' + (isVert ? ' vertical' : '');
}}

function setFont(f) {{
  curFont = f;
  ['f-read','f-disp','f-cq'].forEach(id => document.getElementById(id).classList.remove('active'));
  document.getElementById(f==='MoguReading'?'f-read':(f==='MoguDisplay'?'f-disp':'f-cq')).classList.add('active');
  const p = document.getElementById('paper');
  if (f === 'MoguCaoquan') p.textContent = '或或或，分分之之。\\n漢王安定，敦煌布。';
  else p.textContent = '翩翩芳芳，露露丹丹。\\n青青中中，照照晚晚。\\n天地元黃，宇宙洪荒。';
  applyPaper();
}}

function toggleFeat(k) {{
  feat[k] = !feat[k];
  const b = document.getElementById('t-' + k);
  b.classList.toggle('active', feat[k]);
  const labels = {{calt:'calt 叠字自动换字', ss01:'ss01 异体集1', ss02:'ss02 异体集2'}};
  b.textContent = `${{labels[k]}}: ${{feat[k]?'开':'关'}}`;
  applyPaper();
}}

function toggleVert() {{
  isVert = !isVert;
  document.getElementById('t-vert').classList.toggle('active', isVert);
  applyPaper();
}}

function setMode(m) {{
  curMode = m;
  document.getElementById('m-read').classList.toggle('active', m==='read');
  document.getElementById('m-disp').classList.toggle('active', m==='disp');
  renderPools();
}}

function renderPools() {{
  const grid = document.getElementById('poolGrid');
  grid.innerHTML = POOLS.map(p => {{
    const winId = curMode === 'read' ? p.readWin : p.dispWin;
    let altN = 0;
    const cards = p.cands.map(c => {{
      const isW = c.id === winId;
      const badge = isW ? '<span class="tag-win">主字位</span>' : `<span class="tag-alt">alt${{++altN}} (calt/ss)</span>`;
      return `<div class="cand ${{isW?'win':''}}">${{badge}}<img src="${{c.img}}"><div class="meta"><b>${{c.src}}</b> · Tier ${{c.tier}}<br>Q=${{c.q}} · 扛肩 ${{c.fp[0]}}°<br>中宫 ${{c.fp[1]}} · 顿挫 ${{c.fp[4]}}</div></div>`;
    }}).join('');
    return `<div class="card"><div class="card-head"><span class="ch-title">${{p.char}}</span><span class="badge">${{p.famLabel}} · 部首「${{p.rad}}」· ${{p.cands.length}} 候选</span></div><div class="cand-row">${{cards}}</div></div>`;
  }}).join('');
}}

applyPaper();
renderPools();
</script>
</body>
</html>"""
    out_p = OUT / "mogu_bank_selector_studio.html"
    out_p.write_text(html, encoding="utf-8")
    print(f"Wrote interactive studio: {out_p.name} ({out_p.stat().st_size/1024:.1f} KB)")
    return out_p


def main():
    mmh = v18.load_mmh()
    rad_map = load_radical_dict()

    # Layer 1: Standardized Skeleton Bank
    bank, fam_norm = build_layer1_skeleton_bank(mmh, rad_map)

    # Layer 2: Harmony-Aware Global Selector (3 editions from 1 bank!)
    ed_read, mu_read, sw_r = select_layer2_edition(bank, fam_norm, "shoujin", "early_song")
    ed_disp, mu_disp, sw_d = select_layer2_edition(bank, fam_norm, "shoujin", "late_song")
    ed_cq,   mu_cq,   sw_c = select_layer2_edition(bank, fam_norm, "clerical", "han")

    diff_chars = [ch for ch in ed_read if len(ed_read[ch]) >= 2 and ed_read[ch][0][3]["cand_id"] != ed_disp[ch][0][3]["cand_id"]]
    print(f"[Layer 2] Reading vs Display differ on {len(diff_chars)}/21 multi-candidate Shoujin chars: {''.join(diff_chars)}")

    # Layer 3: Set-Level Harmonizer
    prim_read, h_read = harmonize_layer3_edition(ed_read, "shoujin")
    prim_disp, h_disp = harmonize_layer3_edition(ed_disp, "shoujin")
    prim_cq,   h_cq   = harmonize_layer3_edition(ed_cq,   "clerical")
    print(f"[Layer 3] Reading harmonizer:  {h_read}")
    print(f"[Layer 3] Display harmonizer:  {h_disp}")
    print(f"[Layer 3] Caoquan harmonizer:  {h_cq}")

    # Layer 4: Multi-Edition OpenType Compiler with REAL calt + ss01 + ss02 + vert
    ttf_r, woff_r, a1_r, a2_r, fr = compile_layer4_edition_with_alternates("Mogu-Shoujin-Reading", "Mogu Shoujin Reading", "Regular", prim_read, ed_read, scale_r=1.00, min_r=10.5)
    ttf_d, woff_d, a1_d, a2_d, fd = compile_layer4_edition_with_alternates("Mogu-Shoujin-Display", "Mogu Shoujin Display", "Regular", prim_disp, ed_disp, scale_r=1.08, min_r=11.0)
    ttf_c, woff_c, a1_c, a2_c, fc = compile_layer4_edition_with_alternates("Mogu-Caoquan-Harmony", "Mogu Caoquan Harmony", "Regular", prim_cq,   ed_cq,   scale_r=1.04, min_r=11.5)

    # Visual Proof Sheet + Interactive Studio
    proof_p = render_4layer_proof_sheet(bank, ed_read, ed_disp, ed_cq, ttf_r, ttf_d, ttf_c)
    studio_p = build_interactive_selector_studio(
        bank, ed_read, ed_disp, ed_cq, woff_r, woff_d, woff_c,
        {"reading": h_read, "display": h_disp, "caoquan": h_cq},
    )

    # Package 4-layer release zip
    zpath = OUT / "mogu_4layer_bank_and_editions.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(BANK_DIR / "mogu_skeleton_bank.jsonl", "bank/mogu_skeleton_bank.jsonl")
        zf.write(BANK_DIR / "run_mogu_4layer_engine.py", "engine/run_mogu_4layer_engine.py")
        for fp in (ttf_r, woff_r, ttf_d, woff_d, ttf_c, woff_c):
            zf.write(fp, f"fonts/{fp.name}")
        zf.write(studio_p, f"studio/{studio_p.name}")
        zf.write(proof_p, f"audits/{proof_p.name}")
    print(f"Packaged {zpath.name}: {zpath.stat().st_size/(1024*1024):.2f} MB")


if __name__ == "__main__":
    main()
