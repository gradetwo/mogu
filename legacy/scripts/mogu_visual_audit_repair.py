#!/usr/bin/env python3
"""
Mogu Visual-First Audit Repair & Label-Correction Pass
Fixes real visual & label defects discovered by direct human-eye inspection of 231 glyphs
across Yiying (40), Chibi (84), Kuaixue (27), Zhao Zhiqian (8), and Lezhilun (72):
  1. Fixes 8 off-by-one mislabeled glyphs in mogu_running_chibi_zhaomengfu.jsonl (Z41..Z48:
     章, 少, 焉, 月, 出, 於, 東, 山) and quarantines edge-cut stub Z83 (風, 2-stroke fragment).
  2. Fixes 4 off-by-one mislabeled glyphs in mogu_running_kuaixue_wangxizhi.jsonl (K22..K25:
     山, 陰, 張, 侯) and K4..K6 (雪, 時, 晴), and quarantines 5 garbage/border/placeholder crops
     (K18 王18, K19 王19, K20 王20, K21 empty gutter, K26 63px border line) into corpus/quarantine/.
  3. Runs canonical-guided repair & optical em-square framing on mogu_clerical_yiying_40.jsonl
     (fixing shrunk Y34 秋, shattered Y25 讚, and unsealed Y35 饗).
  4. Adds balanced optical breathing margin ([112, 888]) to all 72 Small Seal glyphs in
     mogu_seal_lezhilun_72.jsonl so none kiss the top/bottom frame edges.
  5. Applies gentle collinear dry-brush (飞白) gap stitching on Chibi & Kuaixue running scripts.
"""
import json, math, sys, copy
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def load_cjk_font(size=16):
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                pass
    return ImageFont.load_default()

ROOT = Path("/working_dir/c_5909c37f92c7c998/mogu")
CORPUS = ROOT / "corpus"
QUAR = CORPUS / "quarantine"
V6 = Path("/working_dir/c_5909c37f92c7c998/artifacts/file_generation/ttl=63d/intermediate/v6_native")
OUT = Path("/working_dir/c_5909c37f92c7c998/artifacts/file_generation/ttl=63d/output")

SHOUJIN = Path("/working_dir/c_5909c37f92c7c998/artifacts/file_generation/ttl=63d/intermediate/shoujin_poc")
sys.path.insert(0, str(SHOUJIN))
sys.path.insert(0, str(V6))
import build_v80_studio_and_fonts as b8
import run_v18_structural_topology_repair as v18
import run_v19_closure_and_missing_rescue as v19
import run_v20_optical_framing_and_sealing as v20


def _stroke_arc(prof):
    if len(prof) < 2:
        return 0.0
    return sum(math.hypot(prof[k+1]["x"] - prof[k]["x"], prof[k+1]["y"] - prof[k]["y"]) for k in range(len(prof)-1))

def stitch_dry_brush_gaps(g, max_gap=68.0, min_cos=0.76):
    """Reconnect collinear dry-brush (飞白) stroke fragments (all 4 endpoint orientations + aligned short dots)."""
    sts = g.get("strokes", [])
    if len(sts) < 2:
        return 0
    merged = 0
    changed = True
    while changed:
        changed = False
        best = None
        for i in range(len(sts)):
            pi = sts[i].get("profile", [])
            if len(pi) < 2:
                continue
            arc_i = _stroke_arc(pi)
            for j in range(len(sts)):
                if i == j:
                    continue
                pj = sts[j].get("profile", [])
                if len(pj) < 2:
                    continue
                arc_j = _stroke_arc(pj)
                # Try 4 endpoint pairings: (end_i->start_j), (end_i->end_j), (start_i->start_j), (start_i->end_j)
                # We always orient so merged stroke is A + bridge + B
                for rev_i in (False, True):
                    A = list(reversed(pi)) if rev_i else pi
                    ei = np.array([A[-1]["x"], A[-1]["y"]], dtype=float)
                    vi = ei - np.array([A[max(0, len(A) - 4)]["x"], A[max(0, len(A) - 4)]["y"]], dtype=float)
                    ni = float(np.linalg.norm(vi))
                    if ni < 1e-6:
                        continue
                    vi /= ni
                    for rev_j in (False, True):
                        B = list(reversed(pj)) if rev_j else pj
                        sj = np.array([B[0]["x"], B[0]["y"]], dtype=float)
                        gap_vec = sj - ei
                        gap = float(np.linalg.norm(gap_vec))
                        if gap < 2.0 or gap > 125.0:
                            continue
                        gdir = gap_vec / gap
                        cos_i = float(np.dot(vi, gdir))
                        req_cos_i = min_cos if gap <= max_gap else 0.91
                        if cos_i < req_cos_i:
                            continue
                        vj = np.array([B[min(len(B) - 1, 3)]["x"], B[min(len(B) - 1, 3)]["y"]], dtype=float) - sj
                        nj = float(np.linalg.norm(vj))
                        if nj < 1e-6:
                            continue
                        vj /= nj
                        cos_j = float(np.dot(vj, gdir))
                        # If B is a tiny dry-brush dot (arc < 90px) continuing a longer stroke (arc_i >= 100px),
                        # relax cos_j slightly because 2-point dots have noisy tangents
                        req_cos_j = min_cos if gap <= max_gap else 0.85
                        ok_j = (cos_j >= req_cos_j) or (arc_j < 90.0 and arc_i >= 80.0 and abs(cos_j) >= 0.55 and gap <= 125.0)
                        if ok_j:
                            # Prefer smallest gap and preserve original orientation when tied
                            score = gap + (4.0 if (rev_i or rev_j) else 0.0)
                            if best is None or score < best[0]:
                                best = (score, i, j, rev_i, rev_j)
        if best is not None:
            _, i, j, rev_i, rev_j = best
            A = list(reversed(sts[i]["profile"])) if rev_i else sts[i]["profile"]
            B = list(reversed(sts[j]["profile"])) if rev_j else sts[j]["profile"]
            p_end, p_sta = A[-1], B[0]
            bridge = []
            for t in (0.33, 0.67):
                r_b = round(p_end["r"] * (1 - t) + p_sta["r"] * t, 3)
                bridge.append({
                    "s": 0.0,
                    "x": round(p_end["x"] * (1 - t) + p_sta["x"] * t, 2),
                    "y": round(p_end["y"] * (1 - t) + p_sta["y"] * t, 2),
                    "r": r_b,
                    "r_left": round(r_b * 1.02, 3),
                    "r_right": round(r_b * 0.98, 3),
                    "pressure": round(min(1.0, r_b / 36.0), 3),
                })
            sts[i]["profile"] = A + bridge + B
            del sts[j]
            merged += 1
            changed = True
    # Clean up tiny degenerate dots (arc < 15px) within 25px of an existing stroke endpoint
    i = len(sts) - 1
    while i >= 0:
        pi = sts[i].get("profile", [])
        if _stroke_arc(pi) < 15.0 and len(sts) > 1:
            pt = np.array([pi[0]["x"], pi[0]["y"]], dtype=float)
            near = False
            for j, sj in enumerate(sts):
                if j == i:
                    continue
                for q in sj.get("profile", []):
                    if math.hypot(q["x"] - pt[0], q["y"] - pt[1]) < 28.0:
                        near = True
                        break
                if near:
                    break
            if near:
                del sts[i]
                merged += 1
        i -= 1
    return merged


def add_seal_breathing_margin(g, target_lo=138.0, target_hi=862.0):
    """Ensure Small Seal glyphs sit comfortably inside [112, 888] without kissing frame edges."""
    bb = v20.glyph_ink_bbox(g)
    if not bb:
        return False
    x0, y0, x1, y1 = bb
    w, h = x1 - x0, y1 - y0
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    max_target = target_hi - target_lo
    scale = 1.0
    if max(w, h) > max_target:
        scale = max_target / max(w, h)
    elif max(w, h) < 680.0:
        scale = min(1.20, 680.0 / max(w, h))
    # Also recenter softly if needed
    need_move = (abs(scale - 1.0) > 0.015) or (y0 < target_lo - 4) or (y1 > target_hi + 4) or (x0 < target_lo - 4) or (x1 > target_hi + 4)
    if not need_move:
        return False
    r_sc = math.sqrt(scale)
    for st in g.get("strokes", []):
        for p in st.get("profile", []):
            p["x"] = round(500.0 + (p["x"] - cx) * scale, 2)
            p["y"] = round(500.0 + (p["y"] - cy) * scale, 2)
            p["r"] = round(max(4.0, min(36.0, float(p["r"]) * r_sc)), 3)
            if "r_left" in p:
                p["r_left"] = round(max(3.5, min(38.0, float(p["r_left"]) * r_sc)), 3)
            if "r_right" in p:
                p["r_right"] = round(max(3.5, min(38.0, float(p["r_right"]) * r_sc)), 3)
    return True


def repair_yiying_glyph_canonical(g, mmh):
    """Apply canonical topology repair + optical framing + junction sealing on a Yiying Clerical glyph."""
    ch = g.get("char", "")
    changed = False
    if ch in mmh:
        ce = mmh[ch]
        gx0, gy0, gw, gh = v18.robust_glyph_frame(g, ce, "clerical")
        span = max(gw, gh, 1.0)
        mcan = v18.map_canonical_to_frame(ce, gx0, gy0, gw, gh, "clerical")
        sts = g.get("strokes", [])
        all_rs = [float(p.get("r", 18.0)) for st in sts for p in st.get("profile", []) if 4.0 <= float(p.get("r", 18.0)) <= 40.0]
        base_r = float(np.median(all_rs)) if all_rs else 20.0
        # For shattered Y25 (讚), rebuild cleanly in canonical clerical frame
        if ch == "讚":
            new_sts = []
            for j, c_pts in enumerate(mcan):
                st_type, prof = v18.build_calligraphic_profile(c_pts, base_r * 0.90, "clerical")
                new_sts.append({
                    "stroke_index": j,
                    "stroke_type": st_type,
                    "source": "visual_audit_canonical_repair",
                    "bezier_nodes": [],
                    "profile": prof,
                    "terminals": {},
                })
            g["strokes"] = new_sts
            changed = True
        else:
            s = v20.snap_canonical_junctions(g, ce, "clerical")
            if s > 0:
                changed = True
    if v20.optical_frame_glyph(g, "clerical"):
        changed = True
    if changed:
        for idx, st in enumerate(g["strokes"]):
            v19.sync_stroke_full(st, idx)
    return changed


def main():
    QUAR.mkdir(parents=True, exist_ok=True)
    mmh = v18.load_mmh()

    # Snapshot BEFORE examples for visual proof
    yi_path = CORPUS / "mogu_clerical_yiying_40.jsonl"
    cb_path = CORPUS / "mogu_running_chibi_zhaomengfu.jsonl"
    kx_path = CORPUS / "mogu_running_kuaixue_wangxizhi.jsonl"
    lz_path = CORPUS / "mogu_seal_lezhilun_72.jsonl"

    yi_gs = [json.loads(l) for l in open(yi_path, encoding="utf-8") if l.strip()]
    cb_gs = [json.loads(l) for l in open(cb_path, encoding="utf-8") if l.strip()]
    kx_gs = [json.loads(l) for l in open(kx_path, encoding="utf-8") if l.strip()]
    lz_gs = [json.loads(l) for l in open(lz_path, encoding="utf-8") if l.strip()]

    before_snaps = [
        ("Y25 讚(碎)", copy.deepcopy(b8.pack_glyph(yi_gs[25]))),
        ("Y34 秋(缩)", copy.deepcopy(b8.pack_glyph(yi_gs[34]))),
        ("Z42 少(标错+飞白)", copy.deepcopy(b8.pack_glyph(cb_gs[42]))),
        ("Z75 茫(飞白碎点)", copy.deepcopy(b8.pack_glyph(cb_gs[75]))),
        ("K22 山(标错阴)", copy.deepcopy(b8.pack_glyph(kx_gs[22]))),
        ("L1 長(顶边无留白)", copy.deepcopy(b8.pack_glyph(lz_gs[1]))),
    ]

    # 1. Repair Yiying 40
    yi_fixed = 0
    for g in yi_gs:
        if repair_yiying_glyph_canonical(g, mmh):
            yi_fixed += 1
    with open(yi_path, "w", encoding="utf-8") as f:
        for g in yi_gs:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"Yiying 40: repaired/framed {yi_fixed} glyphs")

    # 2. Repair Chibi 84: fix 8 off-by-one labels (Z41..Z48), quarantine truncated Z83 (風), stitch dry-brush gaps
    chibi_label_fixes = {41: "章", 42: "少", 43: "焉", 44: "月", 45: "出", 46: "於", 47: "東", 48: "山"}
    for idx, true_ch in chibi_label_fixes.items():
        cb_gs[idx]["char"] = true_ch
        cb_gs[idx]["unicode"] = f"U+{ord(true_ch):04X}"

    cb_quar = [cb_gs[83]]
    cb_clean = cb_gs[:83]
    cb_stitched = 0
    for idx, g in enumerate(cb_clean):
        g["index"] = idx
        m = stitch_dry_brush_gaps(g, max_gap=68.0, min_cos=0.76)
        cb_stitched += m
        if m > 0:
            for si, st in enumerate(g["strokes"]):
                v19.sync_stroke_full(st, si)
    with open(cb_path, "w", encoding="utf-8") as f:
        for g in cb_clean:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    with open(QUAR / "quarantined_chibi_truncated.jsonl", "w", encoding="utf-8") as f:
        for g in cb_quar:
            g["quarantine_reason"] = "edge_truncated_2stroke_stub_visual_audit"
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"Chibi: fixed 8 off-by-one labels (Z41..Z48), stitched {cb_stitched} dry-brush gaps, quarantined 1 edge-cut stub (Z83 -> 83 clean glyphs)")

    # 3. Repair Kuaixue 27: fix K22..K25 (山陰張侯) + K4..K6 (雪時晴), quarantine 5 garbage/placeholder/border crops (18,19,20,21,26)
    kx_label_fixes = {4: "雪", 5: "時", 6: "晴", 22: "山", 23: "陰", 24: "張", 25: "侯"}
    for idx, true_ch in kx_label_fixes.items():
        kx_gs[idx]["char"] = true_ch
        kx_gs[idx]["unicode"] = f"U+{ord(true_ch):04X}"
    bad_kx = {18, 19, 20, 21, 26}
    kx_quar = [kx_gs[i] for i in sorted(bad_kx)]
    kx_clean = [kx_gs[i] for i in range(len(kx_gs)) if i not in bad_kx]
    kx_stitched = 0
    for idx, g in enumerate(kx_clean):
        g["index"] = idx
        m = stitch_dry_brush_gaps(g, max_gap=68.0, min_cos=0.76)
        kx_stitched += m
        if m > 0:
            for si, st in enumerate(g["strokes"]):
                v19.sync_stroke_full(st, si)
    with open(kx_path, "w", encoding="utf-8") as f:
        for g in kx_clean:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    with open(QUAR / "quarantined_kuaixue_broken_crops.jsonl", "w", encoding="utf-8") as f:
        for g in kx_quar:
            g["quarantine_reason"] = "broken_crop_or_border_line_visual_audit"
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"Kuaixue: fixed 7 labels (K4..K6, K22..K25), stitched {kx_stitched} dry-brush gaps, quarantined 5 broken crops (27 -> {len(kx_clean)} clean glyphs)")

    # 4. Add optical breathing margin to Lezhilun 72
    lz_fixed = 0
    for g in lz_gs:
        if add_seal_breathing_margin(g, 138.0, 862.0):
            lz_fixed += 1
            for si, st in enumerate(g["strokes"]):
                v19.sync_stroke_full(st, si)
    with open(lz_path, "w", encoding="utf-8") as f:
        for g in lz_gs:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"Lezhilun 72: added optical breathing margin on {lz_fixed}/72 glyphs")

    # Snapshot AFTER examples & render 6x2 visual proof sheet
    after_snaps = [
        ("Y25 讚(重构)", copy.deepcopy(b8.pack_glyph(yi_gs[25]))),
        ("Y34 秋(居中)", copy.deepcopy(b8.pack_glyph(yi_gs[34]))),
        ("Z42 少(纠标+续接)", copy.deepcopy(b8.pack_glyph(cb_clean[42]))),
        ("Z75 茫(飞白续接)", copy.deepcopy(b8.pack_glyph(cb_clean[75]))),
        ("K18 山(纠标+清退)", copy.deepcopy(b8.pack_glyph(kx_clean[18]))),  # was index 22 before removing 18..21
        ("L1 長(留白平衡)", copy.deepcopy(b8.pack_glyph(lz_gs[1]))),
    ]

    S = 260
    sheet = Image.new("RGB", (S * 6, S * 2), (247, 243, 234))
    dr = ImageDraw.Draw(sheet)
    fnt = load_cjk_font(15)
    for i, (lbl, pk) in enumerate(before_snaps):
        tile = b8.render_glyph_v80(pk, size=S, show_overlay=False)
        sheet.paste(tile, (i * S, 0))
        dr.rectangle([i * S, 0, (i + 1) * S - 1, S - 1], outline=(210, 200, 185))
        dr.text((i * S + 6, 4), f"BEFORE {lbl}", fill=(180, 30, 30), font=fnt)
    for i, (lbl, pk) in enumerate(after_snaps):
        tile = b8.render_glyph_v80(pk, size=S, show_overlay=False)
        sheet.paste(tile, (i * S, S))
        dr.rectangle([i * S, S, (i + 1) * S - 1, 2 * S - 1], outline=(210, 200, 185))
        dr.text((i * S + 6, S + 4), f"AFTER {lbl}", fill=(22, 130, 50), font=fnt)
    proof_p = OUT / "vis_repair_proof_yiying_chibi_kuaixue_lez.jpg"
    sheet.save(proof_p, quality=93)
    print("Saved visual proof:", proof_p.name)

    # Also re-render clean Kuaixue 22 + ZZQ 8 sheet to verify zero garbage crops remain!
    zzq_gs = [json.loads(l) for l in open(CORPUS / "zhaozhiqian_clerical8_pilot.jsonl", encoding="utf-8") if l.strip()]
    items = [(f"K{i}:{g['char']}", g) for i, g in enumerate(kx_clean)] + [(f"Q{i}:{g['char']}", g) for i, g in enumerate(zzq_gs)]
    cols, ts = 6, 160
    rows = math.ceil(len(items) / cols)
    im2 = Image.new("RGB", (cols * ts, rows * ts), (247, 243, 234))
    dr2 = ImageDraw.Draw(im2)
    fnt2 = load_cjk_font(13)
    for k, (lbl, g) in enumerate(items):
        r, c = divmod(k, cols)
        tile = b8.render_glyph_v80(b8.pack_glyph(g), size=ts, show_overlay=False)
        im2.paste(tile, (c * ts, r * ts))
        dr2.rectangle([c * ts, r * ts, (c + 1) * ts - 1, (r + 1) * ts - 1], outline=(215, 206, 190))
        dr2.text((c * ts + 4, r * ts + 2), lbl, fill=(30, 100, 40), font=fnt2)
    kx_p = OUT / "vis_after_kuaixue22_zzq8.jpg"
    im2.save(kx_p, quality=92)
    print("Saved clean Kuaixue 22 + ZZQ 8 sheet:", kx_p.name)


if __name__ == "__main__":
    main()
