#!/usr/bin/env python3
"""
Mogu Bitmap-Grounded Visual QA Engine (`scripts/mogu_bitmap_qa.py`)

Enforces adversarial bitmap-grounded quality auditing across:
  1. All active skeleton corpora in `corpus/*.jsonl` (rasterized at 256x256 anti-aliased)
  2. All compiled OpenType fonts in `fonts/*.ttf` (rasterized via PIL ImageFont.truetype)

Computes true bitmap metrics (never skeleton proxy formulas):
  - `bmp_fill_ratio`: ink pixels / tight ink bbox area (detects genuine clogged black blobs)
  - `bmp_islands`: connected ink components >= 8px area (detects shattered twigs / rubble)
  - `bmp_micro_specks`: tiny detached ink specks (1..12px area)
  - `bmp_bbox_span`: max(w, h) / 256 (detects shrunken / clipped glyphs)
  - `bmp_centroid_err`: Euclidean distance of rendered ink center-of-mass from (0.5, 0.5)
  - `bmp_edge_roughness`: boundary-pixel-to-sqrt(area) normalized roughness

Outputs:
  - `features/bitmap_qa_report.json` (per-corpus + per-font summary + worst offenders list)
  - Optional high-resolution (>=240px/tile, anti-aliased, untruncated labels) worst-offender contact sheet.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"
FONTS_DIR = ROOT / "fonts"
FEATURES_DIR = ROOT / "features"


def render_skeleton_bitmap(glyph, size=256):
    """Render a skeleton glyph to a clean anti-aliased 2x supersampled grayscale bitmap (0=ink, 255=paper)."""
    ss = 2
    S = size * ss
    scale = S / 1000.0
    img = Image.new("L", (S, S), 255)
    dr = ImageDraw.Draw(img)

    for st in glyph.get("strokes", []):
        pr = st.get("profile", [])
        if not pr:
            continue
        if len(pr) == 1:
            x, y, r = pr[0]["x"] * scale, pr[0]["y"] * scale, max(1.2, pr[0].get("r", 12.0) * scale)
            dr.ellipse([x - r, y - r, x + r, y + r], fill=0)
            continue
        # Draw smooth capsule segments along profile
        for i in range(len(pr) - 1):
            x0, y0 = pr[i]["x"] * scale, pr[i]["y"] * scale
            x1, y1 = pr[i + 1]["x"] * scale, pr[i + 1]["y"] * scale
            r0 = max(1.0, pr[i].get("r", 12.0) * scale)
            r1 = max(1.0, pr[i + 1].get("r", 12.0) * scale)
            dist = math.hypot(x1 - x0, y1 - y0)
            steps = max(2, int(math.ceil(dist / max(1.5, min(r0, r1) * 0.45))))
            for k in range(steps + 1):
                t = k / steps
                x = x0 + (x1 - x0) * t
                y = y0 + (y1 - y0) * t
                r = r0 + (r1 - r0) * t
                dr.ellipse([x - r, y - r, x + r, y + r], fill=0)

    return img.resize((size, size), Image.Resampling.LANCZOS)


def connected_components_fast(mask):
    """Pure numpy/BFS connected component labeling on a 2D boolean mask (returns list of component areas)."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=np.uint8)
    ys, xs = np.nonzero(mask)
    areas = []
    # Fast scan using Python stack over nonzero pixels
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        visited[y0, x0] = 1
        stack = [(y0, x0)]
        area = 0
        while stack:
            y, x = stack.pop()
            area += 1
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = 1
                    stack.append((ny, nx))
        areas.append(area)
    return areas


def measure_bitmap(img_l):
    """Measure true bitmap quality metrics on an L-mode grayscale image (0=ink, 255=paper)."""
    arr = np.asarray(img_l, dtype=np.uint8)
    h, w = arr.shape
    mask = arr < 160
    ink_px = int(mask.sum())
    if ink_px == 0:
        return {
            "ink_px": 0, "fill_ratio": 0.0, "bbox_span": 0.0,
            "centroid_err": 1.0, "islands": 0, "micro_specks": 0, "edge_roughness": 0.0,
        }
    ys, xs = np.nonzero(mask)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
    fill_ratio = ink_px / float(bw * bh)
    bbox_span = max(bw, bh) / float(w)
    cx = float(xs.mean()) / w
    cy = float(ys.mean()) / h
    centroid_err = math.hypot(cx - 0.5, cy - 0.5)

    # Downsample mask 2x for fast connected-components & perimeter
    areas = connected_components_fast(mask)
    islands = sum(1 for a in areas if a >= 8)
    micro_specks = sum(1 for a in areas if a < 8)

    # Boundary pixels (4-neighbor transitions)
    up = np.zeros_like(mask); up[1:] = mask[:-1]
    dn = np.zeros_like(mask); dn[:-1] = mask[1:]
    lf = np.zeros_like(mask); lf[:, 1:] = mask[:, :-1]
    rt = np.zeros_like(mask); rt[:, :-1] = mask[:, 1:]
    boundary = mask & ~(up & dn & lf & rt)
    perim = int(boundary.sum())
    edge_roughness = perim / math.sqrt(max(1.0, float(ink_px)))

    return {
        "ink_px": ink_px,
        "fill_ratio": round(fill_ratio, 4),
        "bbox_span": round(bbox_span, 4),
        "centroid_err": round(centroid_err, 4),
        "islands": islands,
        "micro_specks": micro_specks,
        "edge_roughness": round(edge_roughness, 3),
    }


def score_bitmap_defects(m, n_strokes, script_style):
    """Flag true bitmap-grounded defects (strict, adversarial)."""
    flags = []
    penalty = 0.0
    if m["ink_px"] < 40:
        flags.append("empty_or_vanished")
        penalty += 60.0
    # Clogged black blob threshold (higher tolerance for bold/seal/clerical, strict for shoujin/kai)
    clog_thr = 0.56 if any(k in script_style for k in ("seal", "clerical", "running", "cursive")) else 0.48
    if m["fill_ratio"] > clog_thr and m["bbox_span"] > 0.35:
        flags.append("bmp_clogged_blob")
        penalty += min(30.0, (m["fill_ratio"] - clog_thr) * 140.0)
    # Disconnected rubble / shattered twigs: many islands relative to stroke count
    max_ok_islands = max(5, min(14, int(n_strokes * 0.85) + 3))
    if m["islands"] > max_ok_islands:
        flags.append("bmp_shattered_islands")
        penalty += min(35.0, (m["islands"] - max_ok_islands) * 6.0)
    if m["micro_specks"] >= 2:
        flags.append("bmp_micro_specks")
        penalty += min(20.0, m["micro_specks"] * 5.0)
    if m["bbox_span"] < 0.48 and n_strokes >= 3:
        flags.append("bmp_undersized")
        penalty += min(25.0, (0.48 - m["bbox_span"]) * 90.0)
    if m["centroid_err"] > 0.13:
        flags.append("bmp_off_center")
        penalty += min(20.0, (m["centroid_err"] - 0.13) * 120.0)
    score = round(max(0.0, 100.0 - penalty), 1)
    return score, flags


def audit_all_corpora(size=192):
    corpus_summaries = {}
    offenders = []
    total_glyphs = 0
    for fp in sorted(CORPUS_DIR.glob("*.jsonl")):
        rows = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
        c_scores = []
        c_flags = {}
        for idx, g in enumerate(rows):
            total_glyphs += 1
            img = render_skeleton_bitmap(g, size=size)
            m = measure_bitmap(img)
            st_style = g.get("script_style", fp.stem)
            sc, fl = score_bitmap_defects(m, len(g.get("strokes", [])), st_style)
            c_scores.append(sc)
            for f in fl:
                c_flags[f] = c_flags.get(f, 0) + 1
            if fl:
                offenders.append({
                    "corpus": fp.stem,
                    "index": idx,
                    "char": g.get("char", "?"),
                    "strokes": len(g.get("strokes", [])),
                    "bmp_score": sc,
                    "flags": fl,
                    "metrics": m,
                })
        corpus_summaries[fp.stem] = {
            "glyphs": len(rows),
            "mean_bmp_score": round(float(np.mean(c_scores)), 2) if c_scores else 0.0,
            "min_bmp_score": round(float(min(c_scores)), 2) if c_scores else 0.0,
            "flagged": sum(1 for s in c_scores if s < 90.0),
            "flag_counts": c_flags,
        }
    offenders.sort(key=lambda x: (x["bmp_score"], -len(x["flags"])))
    return total_glyphs, corpus_summaries, offenders


def audit_all_ttf_fonts():
    """Render every CJK glyph in all compiled TTF fonts via PIL ImageFont.truetype and check for blank/clogged/speck defects."""
    font_summaries = {}
    ttf_offenders = []
    for ttf_p in sorted(FONTS_DIR.glob("*.ttf")):
        tt = TTFont(str(ttf_p))
        cmap = tt.getBestCmap()
        cjk_cps = [cp for cp in sorted(cmap.keys()) if 0x4E00 <= cp <= 0x9FFF]
        fnt = ImageFont.truetype(str(ttf_p), 96)
        blanks = 0
        clogged = 0
        specks = 0
        fill_vals = []
        for cp in cjk_cps:
            ch = chr(cp)
            im = Image.new("L", (128, 128), 255)
            dr = ImageDraw.Draw(im)
            dr.text((16, 12), ch, font=fnt, fill=0)
            m = measure_bitmap(im)
            fill_vals.append(m["fill_ratio"])
            if m["ink_px"] < 25:
                blanks += 1
                ttf_offenders.append({"font": ttf_p.stem, "char": ch, "issue": "blank_ttf_glyph", "metrics": m})
            elif m["fill_ratio"] > 0.62 and m["bbox_span"] > 0.30:
                clogged += 1
                ttf_offenders.append({"font": ttf_p.stem, "char": ch, "issue": "clogged_ttf_glyph", "metrics": m})
            if m["micro_specks"] >= 3:
                specks += 1
        font_summaries[ttf_p.stem] = {
            "cjk_tested": len(cjk_cps),
            "blank_glyphs": blanks,
            "clogged_glyphs": clogged,
            "high_speck_glyphs": specks,
            "mean_fill_ratio": round(float(np.mean(fill_vals)), 4) if fill_vals else 0.0,
        }
    return font_summaries, ttf_offenders


def render_worst_sheet(offenders, out_path, limit=24, tile_sz=260, cols=6):
    """Render top-N worst bitmap-verified offenders at high resolution (>=240px) with full untruncated labels."""
    picks = offenders[:limit]
    if not picks:
        return None
    cache = {}
    rows = math.ceil(len(picks) / cols)
    hdr_h = 34
    cell_h = tile_sz + hdr_h
    im = Image.new("RGB", (cols * tile_sz, rows * cell_h), (247, 243, 234))
    dr = ImageDraw.Draw(im)
    for k, item in enumerate(picks):
        r, c = divmod(k, cols)
        fn = CORPUS_DIR / f"{item['corpus']}.jsonl"
        if fn not in cache:
            cache[fn] = [json.loads(l) for l in open(fn, encoding="utf-8") if l.strip()]
        g = cache[fn][item["index"]]
        bmp = render_skeleton_bitmap(g, size=tile_sz).convert("RGB")
        # Tint paper warm cream so edges stand out cleanly
        arr = np.asarray(bmp, dtype=np.float32) / 255.0
        rgb = np.zeros_like(arr)
        rgb[:, :, 0] = 20 + arr[:, :, 0] * (247 - 20)
        rgb[:, :, 1] = 18 + arr[:, :, 1] * (243 - 18)
        rgb[:, :, 2] = 16 + arr[:, :, 2] * (234 - 16)
        tile = Image.fromarray(rgb.astype(np.uint8))
        x0, y0 = c * tile_sz, r * cell_h
        im.paste(tile, (x0, y0 + hdr_h))
        dr.rectangle([x0, y0, x0 + tile_sz - 1, y0 + cell_h - 1], outline=(205, 195, 180), width=1)
        dr.rectangle([x0, y0, x0 + tile_sz - 1, y0 + hdr_h - 1], fill=(238, 231, 218))
        short_c = item["corpus"].replace("mogu_", "").replace("shoujin_", "sj_").replace("running_", "run_").replace("clerical_", "clr_").replace("seal_", "sl_")
        m = item["metrics"]
        line1 = f"{short_c} #{item['index']} ({item['strokes']}s) sc={item['bmp_score']}"
        line2 = f"fill={m['fill_ratio']:.2f} isl={m['islands']} spk={m['micro_specks']} cen={m['centroid_err']:.2f}"
        dr.text((x0 + 6, y0 + 3), line1, fill=(135, 35, 20))
        dr.text((x0 + 6, y0 + 18), line2, fill=(60, 55, 50))
    im.save(out_path, quality=93)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", type=str, default="", help="Optional path to save worst-24 bitmap offenders sheet")
    ap.add_argument("--skip-ttf", action="store_true", help="Skip TTF bitmap scan for faster corpus-only check")
    args = ap.parse_args()

    total_g, corpus_sum, offenders = audit_all_corpora(size=192)
    font_sum, ttf_off = ({}, []) if args.skip_ttf else audit_all_ttf_fonts()

    report = {
        "total_corpus_glyphs": total_g,
        "total_bmp_flagged": len(offenders),
        "corpus_summaries": corpus_sum,
        "ttf_summaries": font_sum,
        "top_40_bitmap_offenders": offenders[:40],
        "ttf_offenders": ttf_off[:40],
    }
    out_json = FEATURES_DIR / "bitmap_qa_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== MOGU BITMAP-GROUNDED QA ({total_g} corpus glyphs, {len(font_sum)} compiled TTFs) ===")
    for name, s in corpus_sum.items():
        print(f"  [corpus] {name:34s} n={s['glyphs']:4d} mean={s['mean_bmp_score']:5.1f} min={s['min_bmp_score']:5.1f} flagged={s['flagged']:3d} {s['flag_counts']}")
    for name, s in font_sum.items():
        print(f"  [ttf]    {name:34s} cjk={s['cjk_tested']:4d} blank={s['blank_glyphs']} clogged={s['clogged_glyphs']} specks={s['high_speck_glyphs']} mean_fill={s['mean_fill_ratio']:.3f}")
    print(f"Total bitmap-flagged corpus glyphs: {len(offenders)}")

    if args.sheet:
        sp = render_worst_sheet(offenders, Path(args.sheet), limit=24, tile_sz=260, cols=6)
        print(f"Saved high-res worst-24 bitmap sheet: {sp}")


if __name__ == "__main__":
    main()
