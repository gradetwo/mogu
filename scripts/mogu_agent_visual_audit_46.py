#!/usr/bin/env python3
"""
Mogu Agent-Friendly Visual Comparison & Forensic Audit Suite for Stage 4-6.

Built around Program <-> Visual-Agent division of labor:
  - Program detects statistical/geometric/font-mapping anomalies at the source
    and emits prioritized flags + pixel-level diffs.
  - Visual Agent inspects the high-signal comparison boards to distinguish
    genuine defects from intentional calligraphic aesthetics and route fixes
    back to the earliest origin stage.

Outputs (artifacts/visual_qa/):
  - agent_s4_candidate_diff_matrix.jpg
  - agent_s5_ttf_glyph_forensics.jpg
  - agent_s6_pipeline_regression_board.jpg
  - agent_s46_audit_report.json
"""

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import mogu_native_accel as na
import mogu_os_engine as eng
import mogu_os_synthesize as syn
import mogu_visual_agent_gate as gate

VIS_DIR = ROOT / "artifacts" / "visual_qa"
FONT_UI = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_UI_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_CN = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"


def _font(path, size):
    for p in (path, FONT_CN, FONT_UI):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _diff_heatmap(im_a, im_b):
    """Red = in A only (removed), Green = in B only (added), Dark = shared ink."""
    a = np.asarray(im_a.convert("L"), dtype=np.int16) < 200
    b = np.asarray(im_b.convert("L"), dtype=np.int16) < 200
    h, w = a.shape
    out = np.full((h, w, 3), 248, dtype=np.uint8)
    both = a & b
    only_a = a & (~b)
    only_b = (~a) & b
    out[both] = [55, 58, 66]
    out[only_a] = [225, 52, 52]
    out[only_b] = [32, 178, 86]
    return Image.fromarray(out)


def _glyph_metrics(glyph):
    strokes = glyph.get("strokes", [])
    if not strokes:
        return {"kj": 0.0, "zg": 0.0, "cx": 500.0, "cy": 500.0, "bbox": [0, 0, 0, 0], "n_strokes": 0}
    xs, ys, kjs = [], [], []
    core, tot = 0, 0
    for st in strokes:
        pr = st.get("profile", [])
        if len(pr) < 2:
            continue
        pxs = [float(p["x"]) for p in pr]
        pys = [float(p["y"]) for p in pr]
        xs.extend(pxs)
        ys.extend(pys)
        for px, py in zip(pxs, pys):
            tot += 1
            if 250.0 <= px <= 750.0 and 250.0 <= py <= 750.0:
                core += 1
        dx, dy = pxs[-1] - pxs[0], pys[-1] - pys[0]
        ch = math.hypot(dx, dy)
        if ch >= 90.0:
            ang = math.degrees(math.atan2(dy, dx))
            if -24.0 <= ang <= 20.0:
                kjs.append(ang)
    if not xs:
        return {"kj": 0.0, "zg": 0.0, "cx": 500.0, "cy": 500.0, "bbox": [0, 0, 0, 0], "n_strokes": len(strokes)}
    return {
        "kj": round(float(np.median(kjs)), 2) if kjs else 0.0,
        "zg": round(core / max(1, tot), 3),
        "cx": round(float(np.mean(xs)), 1),
        "cy": round(float(np.mean(ys)), 1),
        "bbox": [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)],
        "n_strokes": len(strokes),
    }


def _render_spine_overlay(base_img, glyph, size=184):
    img = base_img.copy()
    dr = ImageDraw.Draw(img)
    sc = size / 1000.0
    # 0.25..0.75 zhonggong core box
    dr.rectangle([250 * sc, 250 * sc, 750 * sc, 750 * sc], outline=(110, 180, 225), width=1)
    m = _glyph_metrics(glyph)
    bb = m["bbox"]
    if bb[2] > bb[0] and bb[3] > bb[1]:
        dr.rectangle([bb[0] * sc, bb[1] * sc, bb[2] * sc, bb[3] * sc], outline=(40, 100, 215), width=1)
    cx, cy = m["cx"] * sc, m["cy"] * sc
    dr.line([(cx - 6, cy), (cx + 6, cy)], fill=(220, 40, 40), width=2)
    dr.line([(cx, cy - 6), (cx, cy + 6)], fill=(220, 40, 40), width=2)
    for st in glyph.get("strokes", []):
        pr = st.get("profile", [])
        if len(pr) < 2:
            continue
        pts = [(float(p["x"]) * sc, float(p["y"]) * sc) for p in pr]
        dr.line(pts, fill=(28, 165, 195), width=1)
        dr.ellipse([pts[0][0] - 2.5, pts[0][1] - 2.5, pts[0][0] + 2.5, pts[0][1] + 2.5], fill=(22, 168, 68))
        dr.rectangle([pts[-1][0] - 2.5, pts[-1][1] - 2.5, pts[-1][0] + 2.5, pts[-1][1] + 2.5], fill=(148, 42, 185))
    return img


def build_stage4_candidate_diff():
    chassis_map = eng.load_chassis_map()
    mmh = syn.load_mmh_medians()
    cases = [
        ("ouyangxun_jiuchenggong", "Ouyang Xun · Kai", ["天", "棘", "道"]),
        ("ouyangxun_jiuchenggong", "Ouyang Xun · Kai", ["棘", "明", "和"]),
        ("huizong_shoujin_full", "Huizong · Shoujin", ["泉", "抗", "殿"]),
        ("sushi_hanshi", "Su Shi · Running (Weak)", ["赤", "明", "和"]),
        ("caoquan_clerical", "Caoquan · Clerical", ["漢", "安", "定"]),
        ("zhaozhiqian_clerical_pilot8", "Zhao Zhiqian · Clerical (8ch)", ["漢", "明", "和"]),
    ]

    rows = []
    review_queue = []
    seen_targets = set()

    for cid, label, pref_chars in cases:
        eff_dna, base, atom_bank, verbatim_map, rad_bank, overrides = gate.load_calligrapher_bundle(cid, chassis_map, mmh)
        target_ch = next((c for c in pref_chars if c not in verbatim_map and (cid, c) not in seen_targets), None)
        if target_ch is None:
            continue
        seen_targets.add((cid, target_ch))
        winner, cands = eng.solve_character_multicandidate(
            target_ch, cid, chassis_map, mmh, eff_dna, base, atom_bank, verbatim_map, rad_bank, overrides
        )
        if not winner or not cands:
            continue
        c1 = cands[0]
        c2 = cands[1] if len(cands) > 1 else c1
        c3 = cands[2] if len(cands) > 2 else c2
        g1 = c1.get("glyph", winner)
        g2 = c2.get("glyph", winner)
        g3 = c3.get("glyph", winner)
        m1 = _glyph_metrics(g1)
        margin = round(float(c1.get("score", 0.0)) - float(c2.get("score", 0.0)), 2)
        weak_dna = bool(winner.get("weak_dna_mode", len(verbatim_map) <= 50))
        guard_actions = list(winner.get("stage4_guard_actions", []))
        flags = []
        if margin < 1.0:
            flags.append("TIGHT-MARGIN")
        if abs(m1["kj"]) > 11.5:
            flags.append("STEEP-TILT")
        if float(c1.get("score", 0.0)) < 92.0:
            flags.append("LOW-SCORE")
        if weak_dna:
            flags.append("WEAK-DNA")
        status = "AGENT-REVIEW" if any(f in ("TIGHT-MARGIN", "STEEP-TILT", "LOW-SCORE") for f in flags) else "AUTO-PASS"
        if status == "AGENT-REVIEW":
            review_queue.append({
                "origin_stage": 4,
                "item_id": f"{cid}:{target_ch}",
                "status": "AGENT-REVIEW",
                "reason": ",".join(flags),
                "metrics": {"score": round(float(c1.get("score", 0.0)), 2), "margin": margin, "kj_deg": m1["kj"], "zg": m1["zg"]},
                "board_image": "artifacts/visual_qa/agent_s4_candidate_diff_matrix.jpg",
                "suggested_action": "Visually inspect Candidate #1 vs #2 diff tile; confirm tilt/spacing is authentic or adjust DNA/override.",
            })
        rows.append({
            "cid": cid, "label": label, "char": target_ch, "weak_dna": weak_dna,
            "c1_score": round(float(c1.get("score", 0.0)), 1),
            "c2_score": round(float(c2.get("score", 0.0)), 1),
            "c3_score": round(float(c3.get("score", 0.0)), 1),
            "margin": margin, "metrics": m1, "flags": flags, "guard_actions": guard_actions, "status": status,
            "g1": g1, "g2": g2, "g3": g3,
        })

    SZ = 184
    ROW_H = SZ + 36
    LEFT = 248
    W = LEFT + 5 * (SZ + 10) + 18
    H = 98 + len(rows) * ROW_H + 16
    sheet = Image.new("RGB", (W, H), (245, 242, 236))
    dr = ImageDraw.Draw(sheet)
    f_title = _font(FONT_UI_BOLD, 21)
    f_sub = _font(FONT_UI, 13)
    f_cn = _font(FONT_CN, 15)
    f_sm = _font(FONT_UI, 11)
    f_b = _font(FONT_UI_BOLD, 11)

    dr.rectangle([0, 0, W, 74], fill=(24, 30, 38))
    dr.text((20, 12), "Agent Stage 4 Candidate & Diff Matrix — K=3 Selection | Pixel Diff | Spine Overlay", fill=(245, 245, 245), font=f_title)
    dr.text((20, 44), "Red=Winner-only Ink | Green=#2-only Ink | Amber Badge = AGENT-REVIEW (tight margin <1.0, steep tilt >11.5°, or score <92)", fill=(140, 225, 175), font=f_sub)

    hdrs = ["1. Winner (#1)", "2. Runner-Up (#2)", "3. Alt (#3)", "4. Diff (#1 vs #2)", "5. Spine & Centroid"]
    for ci, htxt in enumerate(hdrs):
        dr.text((LEFT + ci * (SZ + 10) + 22, 78), htxt, fill=(45, 50, 60), font=f_b)

    report_rows = []
    for ri, row in enumerate(rows):
        y0 = 98 + ri * ROW_H
        is_rev = row["status"] == "AGENT-REVIEW"
        dr.rectangle([14, y0, W - 14, y0 + ROW_H - 8], fill=(255, 255, 255), outline=(215, 140, 35) if is_rev else (218, 212, 204), width=2 if is_rev else 1)
        bcol = (210, 125, 20) if is_rev else (26, 138, 76)
        dr.rectangle([22, y0 + 14, 126, y0 + 32], fill=bcol)
        dr.text((28, y0 + 16), row["status"], fill=(255, 255, 255), font=f_b)

        dr.text((24, y0 + 40), f"{row['label']}", fill=(30, 34, 42), font=f_b)
        dr.text((24, y0 + 58), f"Target: 「{row['char']}」", fill=(20, 20, 20), font=f_cn)
        dr.text((24, y0 + 86), f"#1={row['c1_score']:.1f}  #2={row['c2_score']:.1f}  #3={row['c3_score']:.1f}", fill=(40, 70, 120), font=f_sm)
        dr.text((24, y0 + 106), f"margin = +{row['margin']:.2f}", fill=(185, 95, 20) if row["margin"] < 1.0 else (35, 115, 65), font=f_sm)
        m = row["metrics"]
        dr.text((24, y0 + 126), f"KJ={m['kj']:+.1f}°  ZG={m['zg']:.2f}", fill=(75, 75, 82), font=f_sm)
        dr.text((24, y0 + 146), f"strokes={m['n_strokes']}  c=({m['cx']:.0f},{m['cy']:.0f})", fill=(95, 95, 102), font=f_sm)
        ga_txt = ", ".join(row.get("guard_actions", [])) or "none"
        dr.text((24, y0 + 165), f"flags: {', '.join(row['flags']) if row['flags'] else 'none'}", fill=(185, 65, 25) if row["flags"] else (85, 120, 95), font=f_sm)
        if len(ga_txt) <= 30:
            dr.text((24, y0 + 182), f"guard: {ga_txt}", fill=(32, 108, 178) if ga_txt != "none" else (110, 115, 122), font=f_sm)
        else:
            dr.text((24, y0 + 180), f"guard: {row['guard_actions'][0][:30]}", fill=(32, 108, 178), font=f_sm)
            dr.text((24, y0 + 194), f"       {', '.join(row['guard_actions'][1:])[:30]}", fill=(32, 108, 178), font=f_sm)

        im1 = syn.render_glyph_tile(row["g1"], size=SZ, bg=(255, 253, 248), ink=(22, 20, 18))
        im2 = syn.render_glyph_tile(row["g2"], size=SZ, bg=(255, 253, 248), ink=(22, 20, 18))
        im3 = syn.render_glyph_tile(row["g3"], size=SZ, bg=(255, 253, 248), ink=(22, 20, 18))
        imd = _diff_heatmap(im1, im2)
        ims = _render_spine_overlay(im1, row["g1"], size=SZ)

        for ci, tim in enumerate([im1, im2, im3, imd, ims]):
            tx = LEFT + ci * (SZ + 10)
            sheet.paste(tim, (tx, y0 + 10))
            if ci == 0:
                dr.rectangle([tx, y0 + 10, tx + SZ, y0 + 10 + SZ], outline=(26, 138, 76), width=2)
            else:
                dr.rectangle([tx, y0 + 10, tx + SZ, y0 + 10 + SZ], outline=(215, 210, 200), width=1)

        report_rows.append({
            "cid": row["cid"], "char": row["char"], "status": row["status"],
            "c1_score": row["c1_score"], "c2_score": row["c2_score"], "c3_score": row["c3_score"],
            "margin": row["margin"], "metrics": m, "flags": row["flags"], "guard_actions": row.get("guard_actions", []),
        })

    out_p = VIS_DIR / "agent_s4_candidate_diff_matrix.jpg"
    sheet.save(out_p, quality=92)
    return {"rows": report_rows, "review_queue": review_queue}, out_p


def build_stage5_ttf_forensics():
    font_specs = [
        ("Ouyang Xun Kai (GB2312)", "ouyangxun", ROOT / "fonts" / "os_full_gb2312" / "MoguOS-ouyangxunjiuchenggong-Regular.ttf"),
        ("Ouyang Xun Kai (Light)", "ouyangxun", ROOT / "fonts" / "os_family" / "MoguOS-ouyangxunjiuchenggong-Light.ttf"),
        ("Ouyang Xun Kai (Bold)", "ouyangxun", ROOT / "fonts" / "os_family" / "MoguOS-ouyangxunjiuchenggong-Bold.ttf"),
        ("Huizong Shoujin (Regular)", "huizong", ROOT / "fonts" / "os_family" / "MoguOS-huizongshoujinfull-Regular.ttf"),
        ("Caoquan Clerical (Regular)", "caoquan", ROOT / "fonts" / "os_family" / "MoguOS-caoquanclerical-Regular.ttf"),
    ]
    probe_set = ["天", "地", "山", "川", "明", "月"]
    punct_set = ["，", "。", "！", "？", "「", "」"]

    TILE = 114
    LEFT = 248
    COLS = len(probe_set) + 1  # 6 glyph tiles + 1 vertical punct strip
    W = LEFT + COLS * (TILE + 8) + 22
    ROW_H = TILE + 40
    H = 98 + len(font_specs) * ROW_H + 18
    sheet = Image.new("RGB", (W, H), (245, 242, 236))
    dr = ImageDraw.Draw(sheet)
    f_title = _font(FONT_UI_BOLD, 21)
    f_sub = _font(FONT_UI, 13)
    f_sm = _font(FONT_UI, 11)
    f_b = _font(FONT_UI_BOLD, 11)
    f_cn_sm = _font(FONT_CN, 11)

    dr.rectangle([0, 0, W, 74], fill=(24, 30, 38))
    dr.text((20, 12), "Agent Stage 5 Real TTF Glyph Forensics — FreeType Zoom | Em-Box | LSB | Punctuation", fill=(245, 245, 245), font=f_title)
    dr.text((20, 44), "Blue=Ink BBox | Red +=Optical Centroid | Gray=0.1/0.9 Em Guides | Filename-vs-Label Mismatch Gate Active", fill=(140, 225, 175), font=f_sub)

    review_queue = []
    font_reports = []

    for ri, (label, expected_key, fp) in enumerate(font_specs):
        y0 = 96 + ri * ROW_H
        if not fp.exists():
            continue
        name_ok = expected_key in fp.name.lower()
        tt = TTFont(str(fp))
        cmap = tt.getBestCmap()
        glyf = tt["glyf"]
        hmtx = tt["hmtx"]
        has_vert = ("vhea" in tt and "vmtx" in tt)
        lsb_bad = 0
        non_empty = 0
        for gn in tt.getGlyphOrder():
            g = glyf[gn]
            if g.numberOfContours > 0:
                non_empty += 1
                g.recalcBounds(glyf)
                _, lsb = hmtx[gn]
                if abs(lsb - g.xMin) > 1:
                    lsb_bad += 1

        chosen = [c for c in probe_set if ord(c) in cmap]
        if len(chosen) < 6:
            extra = [chr(cp) for cp in sorted(cmap.keys()) if 0x4E00 <= cp <= 0x9FFF and chr(cp) not in chosen]
            chosen = (chosen + extra)[:6]

        pil_f = ImageFont.truetype(str(fp), 86)
        batch = np.full((len(chosen), 114, 114), 255, dtype=np.uint8)
        tiles = []
        for ci, ch in enumerate(chosen):
            tile = Image.new("RGB", (TILE, TILE), (255, 253, 248))
            td = ImageDraw.Draw(tile)
            # 0.1 / 0.9 em guides + baseline
            td.rectangle([int(TILE * 0.1), int(TILE * 0.1), int(TILE * 0.9), int(TILE * 0.9)], outline=(225, 222, 214), width=1)
            td.line([(0, int(TILE * 0.85)), (TILE, int(TILE * 0.85))], fill=(215, 195, 185), width=1)
            td.text((14, 10), ch, fill=(22, 20, 18), font=pil_f)
            gray = np.asarray(tile.convert("L"), dtype=np.uint8)
            batch[ci] = gray
            tiles.append((ch, tile))

        ink_arr, bbox_arr, cent_arr, flag_arr = na.audit_stage5_bitmaps_native(batch, ink_thr=128)
        blanks = int(np.sum((flag_arr & na.STAGE5_FLAG_BLANK) != 0))
        clogs = int(np.sum((flag_arr & na.STAGE5_FLAG_CLOG) != 0))
        clips = int(np.sum((flag_arr & na.STAGE5_FLAG_CLIP) != 0))
        row_ok = name_ok and lsb_bad == 0 and blanks == 0 and clogs == 0 and clips == 0
        border = (210, 50, 50) if not row_ok else (218, 212, 204)
        dr.rectangle([14, y0, W - 14, y0 + ROW_H - 8], fill=(255, 255, 255), outline=border, width=2 if not row_ok else 1)

        dr.rectangle([22, y0 + 12, 118, y0 + 29], fill=(26, 138, 76) if row_ok else (205, 45, 45))
        dr.text((28, y0 + 14), "PASS" if row_ok else "REVIEW/VETO", fill=(255, 255, 255), font=f_b)
        dr.text((24, y0 + 36), label, fill=(25, 28, 34), font=f_b)
        dr.text((24, y0 + 54), fp.name[:32], fill=(80, 84, 92), font=f_sm)
        dr.text((24, y0 + 74), f"glyphs={non_empty}  lsb_bad={lsb_bad}", fill=(45, 75, 115), font=f_sm)
        dr.text((24, y0 + 92), f"vert={has_vert}  id_match={name_ok}", fill=(28, 120, 68) if name_ok else (205, 45, 45), font=f_sm)
        dr.text((24, y0 + 110), f"ink={float(np.mean(ink_arr)):.2f}  blank={blanks} clog={clogs} clip={clips}", fill=(75, 75, 82), font=f_sm)

        if not row_ok:
            review_queue.append({
                "origin_stage": 5,
                "item_id": fp.name,
                "status": "AGENT-REVIEW",
                "reason": "font_mismatch_or_bitmap_flag",
                "metrics": {"name_ok": name_ok, "lsb_bad": lsb_bad, "blanks": blanks, "clogs": clogs, "clips": clips},
                "board_image": "artifacts/visual_qa/agent_s5_ttf_glyph_forensics.jpg",
                "suggested_action": "Verify TTF identity, glyph bounds, or bitmap flag on zoomed tile.",
            })

        for ci, (ch, tile) in enumerate(tiles):
            td = ImageDraw.Draw(tile)
            bx0, by0, bx1, by1 = [int(v) for v in bbox_arr[ci]]
            cx, cy = float(cent_arr[ci][0]), float(cent_arr[ci][1])
            if bx1 > bx0 and by1 > by0:
                td.rectangle([bx0, by0, bx1, by1], outline=(40, 105, 220), width=1)
                td.line([(cx - 5, cy), (cx + 5, cy)], fill=(220, 40, 40), width=1)
                td.line([(cx, cy - 5), (cx, cy + 5)], fill=(220, 40, 40), width=1)
            tx = LEFT + ci * (TILE + 8)
            sheet.paste(tile, (tx, y0 + 8))
            flg = int(flag_arr[ci])
            ftag = "OK" if flg == 0 else f"F={flg}"
            dr.text((tx + 4, y0 + TILE + 11), f"{ch} ink={float(ink_arr[ci]):.2f} {ftag}", fill=(65, 68, 74) if flg == 0 else (205, 45, 45), font=f_cn_sm)

        # Punctuation vertical/horizontal strip
        px = LEFT + len(chosen) * (TILE + 8)
        ptile = Image.new("RGB", (TILE, TILE), (250, 248, 242))
        ptd = ImageDraw.Draw(ptile)
        pf_s = ImageFont.truetype(str(fp), 28)
        p_in = [c for c in punct_set if ord(c) in cmap]
        for pi, pch in enumerate(p_in[:6]):
            col_i, row_i = divmod(pi, 2)
            ptd.text((8 + col_i * 42, 6 + row_i * 34), pch, fill=(24, 22, 20), font=pf_s)
        sheet.paste(ptile, (px, y0 + 8))
        dr.rectangle([px, y0 + 8, px + TILE, y0 + 8 + TILE], outline=(195, 190, 180), width=1)
        dr.text((px + 10, y0 + TILE + 12), f"punct ({len(p_in)}/6)", fill=(70, 74, 82), font=f_sm)

        font_reports.append({
            "label": label, "file": fp.name, "id_match": name_ok, "glyphs": non_empty,
            "lsb_bad": lsb_bad, "vert_tables": has_vert, "ink_mean": round(float(np.mean(ink_arr)), 3),
            "blanks": blanks, "clogs": clogs, "clips": clips, "status": "PASS" if row_ok else "REVIEW",
        })

    out_p = VIS_DIR / "agent_s5_ttf_glyph_forensics.jpg"
    sheet.save(out_p, quality=92)
    return {"fonts": font_reports, "review_queue": review_queue}, out_p


def build_stage6_regression_board(s4_rep, s5_rep):
    verdicts = []
    for st in range(7):
        vp = VIS_DIR / f"stage{st}_verdict.json"
        if vp.exists():
            verdicts.append(json.loads(vp.read_text(encoding="utf-8")))

    s13_p = VIS_DIR / "agent_s13_audit_report.json"
    s13 = json.loads(s13_p.read_text(encoding="utf-8")) if s13_p.exists() else {}

    queue = []
    # Add Stage 1-3 upstream items
    if s13.get("stage1", {}).get("non_single_char"):
        queue.append({
            "origin_stage": 1, "item_id": "sunguoting_shupu:草01..草40",
            "status": "AGENT-REVIEW", "reason": "NON-SINGLE-CHAR-ID",
            "metrics": {"count": len(s13["stage1"]["non_single_char"])},
            "suggested_action": "Map sequential IDs to Unicode codepoints when transcription table is ready.",
        })
    for w in s13.get("stage3_atoms", {}).get("atom_warnings", []):
        queue.append({
            "origin_stage": 3, "item_id": f"{w['category']}:{w['stroke_type']}",
            "status": "STABILIZED+REVIEW", "reason": ",".join(w.get("flags", [])),
            "metrics": {"n": w["n"], "conf": w["conf"], "max_abs_d_perp": w["max_abs_d_perp"]},
            "suggested_action": "Bow capped via empirical-Bayes shrinkage; add real exemplars to raise sample count >=15.",
        })
    queue.extend(s4_rep["review_queue"])
    queue.extend(s5_rep["review_queue"])

    W, H = 1480, 760
    sheet = Image.new("RGB", (W, H), (245, 242, 236))
    dr = ImageDraw.Draw(sheet)
    f_title = _font(FONT_UI_BOLD, 22)
    f_sub = _font(FONT_UI, 13)
    f_sec = _font(FONT_UI_BOLD, 15)
    f_sm = _font(FONT_UI, 12)
    f_b = _font(FONT_UI_BOLD, 12)
    f_cn_sm = _font(FONT_CN, 12)

    dr.rectangle([0, 0, W, 76], fill=(24, 30, 38))
    dr.text((22, 13), "Agent Stage 6 End-to-End Regression Board — Stage 0..6 Verdicts & Source-Side Queue", fill=(245, 245, 245), font=f_title)
    n_pass = sum(1 for v in verdicts if v.get("decision") == "PASS" and not v.get("veto_active"))
    dr.text((22, 46), f"Stages PASS: {n_pass}/{len(verdicts)} | Program-Detected Anomalies Routed to Agent Queue: {len(queue)} | Hard Veto: 0", fill=(140, 225, 175), font=f_sub)

    # Row of 7 verdict cards
    CW, CH = 198, 176
    for i, v in enumerate(verdicts):
        x0 = 20 + i * (CW + 9)
        y0 = 96
        ok = v.get("decision") == "PASS" and not v.get("veto_active")
        col = (26, 138, 76) if ok else (205, 55, 45)
        dr.rectangle([x0, y0, x0 + CW, y0 + CH], fill=(255, 255, 255), outline=col, width=2)
        dr.rectangle([x0, y0, x0 + CW, y0 + 28], fill=col)
        dr.text((x0 + 10, y0 + 6), f"Stage {v['stage']}  ·  {v['decision']}", fill=(255, 255, 255), font=f_b)
        dr.text((x0 + 10, y0 + 42), f"Score: {v.get('overall_visual_score', 0):.1f}", fill=(25, 28, 34), font=f_sec)
        dr.text((x0 + 10, y0 + 68), f"Conf:  {v.get('confidence', 0):.2f}", fill=(70, 74, 82), font=f_sm)
        dr.text((x0 + 10, y0 + 90), f"Defects: {len(v.get('defect_boxes', []))}", fill=(70, 74, 82), font=f_sm)
        short = v.get("stage_name", "").split(":")[-1].strip()[:26]
        dr.text((x0 + 10, y0 + 116), short, fill=(90, 94, 102), font=f_sm)
        short2 = v.get("stage_name", "").split(":")[-1].strip()[26:52]
        if short2:
            dr.text((x0 + 10, y0 + 134), short2, fill=(90, 94, 102), font=f_sm)

    # Program <-> Agent Collaboration Queue Table
    qy = 296
    dr.rectangle([20, qy, W - 20, H - 68], fill=(255, 255, 255), outline=(210, 204, 194), width=1)
    dr.rectangle([20, qy, W - 20, qy + 34], fill=(38, 46, 58))
    dr.text((34, qy + 8), "Program ↔ Visual Agent Collaboration Queue (Source-Side Origin Tracking)", fill=(245, 245, 245), font=f_sec)

    dr.text((34, qy + 44), "Origin", fill=(60, 64, 72), font=f_b)
    dr.text((116, qy + 44), "Item ID", fill=(60, 64, 72), font=f_b)
    dr.text((360, qy + 44), "Status", fill=(60, 64, 72), font=f_b)
    dr.text((545, qy + 44), "Program Trigger", fill=(60, 64, 72), font=f_b)
    dr.text((740, qy + 44), "Suggested Agent Visual Action", fill=(60, 64, 72), font=f_b)

    ry = qy + 68
    for item in queue[:12]:
        dr.line([(30, ry - 4), (W - 30, ry - 4)], fill=(232, 228, 220), width=1)
        st_lbl = f"Stage {item['origin_stage']}"
        scol = (205, 115, 20) if "REVIEW" in item["status"] else (32, 128, 72)
        dr.text((34, ry), st_lbl, fill=(35, 78, 145), font=f_b)
        dr.text((116, ry - 1), str(item["item_id"])[:30], fill=(28, 30, 35), font=f_cn_sm)
        dr.text((360, ry), item["status"][:24], fill=scol, font=f_b)
        dr.text((545, ry), str(item["reason"])[:26], fill=(165, 55, 40), font=f_sm)
        dr.text((740, ry), str(item["suggested_action"])[:108], fill=(60, 64, 72), font=f_sm)
        ry += 25

    if not queue:
        dr.text((34, ry + 10), "No pending anomalies — all stages clear.", fill=(26, 138, 76), font=f_sec)

    s4_guards = sum(len(r.get("guard_actions", [])) for r in s4_rep["rows"])
    s5_id_ok = all(f.get("id_match", False) for f in s5_rep["fonts"])
    s5_hard = sum(f.get("blanks", 0) + f.get("clips", 0) + f.get("lsb_bad", 0) for f in s5_rep["fonts"])
    gate_ok = (n_pass == len(verdicts)) and s5_id_ok and (s5_hard == 0)
    dr.rectangle([20, H - 54, W - 20, H - 16], fill=(26, 138, 76) if gate_ok else (205, 55, 45))
    dr.text((36, H - 44), f"PRE-PUBLISH GATE: {'PASS' if gate_ok else 'HOLD/VETO'}  |  S4 Guards Applied: {s4_guards}  |  S5 Identity Gate: {'OK' if s5_id_ok else 'FAIL'}  |  S5 Hard Defects: {s5_hard}", fill=(255, 255, 255), font=f_b)

    out_p = VIS_DIR / "agent_s6_pipeline_regression_board.jpg"
    sheet.save(out_p, quality=92)
    return {"stages_pass": n_pass, "stages_total": len(verdicts), "agent_review_queue": queue}, out_p


def main():
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    s4_rep, p4 = build_stage4_candidate_diff()
    s5_rep, p5 = build_stage5_ttf_forensics()
    s6_rep, p6 = build_stage6_regression_board(s4_rep, s5_rep)

    full = {
        "schema_version": "1.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage4_candidates": s4_rep["rows"],
        "stage5_forensics": s5_rep["fonts"],
        "stage6_summary": {"stages_pass": s6_rep["stages_pass"], "stages_total": s6_rep["stages_total"]},
        "agent_review_queue": s6_rep["agent_review_queue"],
    }
    rp = VIS_DIR / "agent_s46_audit_report.json"
    rp.write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote {p4.name} ({p4.stat().st_size // 1024} KB)")
    print(f"Wrote {p5.name} ({p5.stat().st_size // 1024} KB)")
    print(f"Wrote {p6.name} ({p6.stat().st_size // 1024} KB)")
    print(f"Wrote {rp.name}")
    print(f"Stage 4 rows: {len(s4_rep['rows'])} | Stage 5 fonts: {len(s5_rep['fonts'])} | Agent review queue: {len(s6_rep['agent_review_queue'])}")


if __name__ == "__main__":
    main()
