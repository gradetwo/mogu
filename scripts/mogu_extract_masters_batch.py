#!/usr/bin/env python3
"""
Mogu Stage 2 — Real Public-Domain Masterpiece Segmentation & Skeleton Extraction
Extracts clean Mogu-schema JSONL skeletons directly from high-resolution public-domain
masterpiece images harvested in `registry/raw_sources_catalog.jsonl`:
  1. Yuan Zhao Mengfu — Former Ode on the Red Cliff (元·赵孟頫《行书赤壁二赋》)
  2. Jin Wang Xizhi — Timely Clearing After Snowfall (晋·王羲之《快雪时晴帖》)
  3. Eastern Han — Yiying Stele undamaged upper-band rubbing (东汉《乙瑛碑》)
"""
import json, math, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
RAW = Path("/tmp/mogu_raw_masters")
OUT = Path("/working_dir/c_5909c37f92c7c998/artifacts/file_generation/ttl=63d/output")

sys.path.insert(0, str(ROOT / "scripts"))
import mogu_extract_from_registry as ex


def ink_mask_dark_on_light(rgb_np, k_std=1.15):
    """Extract black ink mask while suppressing red imperial seals (R - G > 24)."""
    r, g, b = rgb_np[:, :, 0].astype(float), rgb_np[:, :, 1].astype(float), rgb_np[:, :, 2].astype(float)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    is_red_seal = (r - g > 24.0) & (r - b > 20.0) & (r > 105.0)
    bg = ndimage.uniform_filter(gray, size=61)
    diff = bg - gray
    thr = max(24.0, float(np.median(diff[diff > 0]) + k_std * np.std(diff[diff > 0])) if np.any(diff > 0) else 32.0)
    mask = (diff > thr) & (~is_red_seal) & (gray < 175.0)
    mask = ndimage.binary_opening(mask, structure=np.ones((2, 2)))
    return mask


def ink_mask_white_on_black(rgb_np, diff_thr=46.0, gray_thr=155.0):
    """Extract crisp white engraved strokes from black-paper Han stone rubbing (Yiying Stele)."""
    gray = (0.299 * rgb_np[:, :, 0] + 0.587 * rgb_np[:, :, 1] + 0.114 * rgb_np[:, :, 2]).astype(float)
    bg = ndimage.uniform_filter(gray, size=55)
    diff = gray - bg
    mask = (diff > diff_thr) & (gray > gray_thr)
    mask = ndimage.binary_opening(mask, structure=np.ones((2, 2)))
    return mask


def remove_small_speckles(mask, min_area=18):
    lbl, _ = ndimage.label(mask)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    return sizes[lbl] >= min_area


def segment_columns_and_chars(
    mask,
    col_thr_ratio=0.02,
    row_thr_ratio=0.015,
    min_col_w=30,
    min_char_h=30,
    min_ink_px=120,
    max_ink_ratio=0.72,
    row_gap=6,
    col_gap=8,
    min_speckle=18,
):
    """Right-to-left vertical column segmentation -> top-to-bottom character boxes."""
    clean = remove_small_speckles(mask, min_area=min_speckle)
    H, W = clean.shape
    x_proj = clean.sum(axis=0)
    active_x = x_proj > max(4, H * col_thr_ratio)
    active_x = ndimage.binary_closing(active_x, structure=np.ones(col_gap))
    lbl_x, n_cols = ndimage.label(active_x)
    cols = []
    for i in range(1, n_cols + 1):
        xs = np.where(lbl_x == i)[0]
        if len(xs) >= min_col_w:
            cols.append((int(xs[0]), int(xs[-1]) + 1))
    # Sort columns RIGHT-TO-LEFT (traditional Chinese vertical reading order)
    cols.sort(key=lambda c: c[0], reverse=True)

    boxes = []
    for c_idx, (cx0, cx1) in enumerate(cols):
        col_mask = clean[:, cx0:cx1]
        y_proj = col_mask.sum(axis=1)
        active_y = y_proj > max(2, (cx1 - cx0) * row_thr_ratio)
        active_y = ndimage.binary_closing(active_y, structure=np.ones(row_gap))
        lbl_y, n_rows = ndimage.label(active_y)
        col_boxes = []
        for j in range(1, n_rows + 1):
            ys = np.where(lbl_y == j)[0]
            if len(ys) < min_char_h:
                continue
            y0, y1 = int(ys[0]), int(ys[-1]) + 1
            sub = clean[y0:y1, cx0:cx1]
            ink = int(sub.sum())
            if ink < min_ink_px:
                continue
            sx = np.where(sub.sum(axis=0) > 0)[0]
            if len(sx) < 12:
                continue
            x0, x1 = cx0 + int(sx[0]), cx0 + int(sx[-1]) + 1
            bw, bh = x1 - x0, y1 - y0
            if ink / max(1, bw * bh) > max_ink_ratio:
                continue
            # Split merged 2-char tall boxes vertically at deepest valley
            if bh > bw * 1.75 and bh > 95:
                yp = clean[y0:y1, x0:x1].sum(axis=1)
                lo, hi = int(bh * 0.30), int(bh * 0.70)
                sp = lo + int(np.argmin(yp[lo:hi]))
                if yp[sp] <= 0.30 * max(1, np.percentile(yp, 85)):
                    col_boxes.append((x0, y0, x1, y0 + sp))
                    col_boxes.append((x0, y0 + sp, x1, y1))
                    continue
            col_boxes.append((x0, y0, x1, y1))
        for b in col_boxes:
            boxes.append((c_idx, b))
    return boxes, clean


def extract_glyph_from_mask(sub_mask, ch_label, idx, script_style, manuscript_name, target_size=192):
    """Convert a binary character ink mask into a full Mogu-schema skeleton record."""
    h, w = sub_mask.shape
    pad = max(6, int(0.12 * max(h, w)))
    side = max(h, w) + 2 * pad
    canvas = np.zeros((side, side), dtype=np.uint8)
    oy = (side - h) // 2
    ox = (side - w) // 2
    canvas[oy:oy + h, ox:ox + w] = (sub_mask.astype(np.uint8) * 255)
    im_sq = Image.fromarray(canvas, mode="L").resize((target_size, target_size), Image.Resampling.BILINEAR)
    bin_mask = np.array(im_sq) > 110
    bin_mask = ndimage.binary_closing(bin_mask, structure=np.ones((2, 2)))
    if bin_mask.sum() < 45:
        return None

    strokes = ex.trace_skeleton_strokes(bin_mask)
    if not strokes:
        return None

    g = {
        "index": idx,
        "char": ch_label,
        "unicode": f"U+{ord(ch_label):04X}" if len(ch_label) == 1 else "",
        "script_style": script_style,
        "source_manuscript": manuscript_name,
        "pipeline_version": "mogu_0.0.25_raw_extraction",
        "strokes": strokes,
    }
    ex.optical_frame_glyph(g)
    for s_idx, st in enumerate(g["strokes"]):
        ex.smooth_profile_and_sync_bezier(st, s_idx)
    return g


def load_or_extract_chibi():
    """Reuse already extracted Zhao Mengfu Red Cliff corpus if complete (>= 80 glyphs)."""
    out_p = CORPUS / "mogu_running_chibi_zhaomengfu.jsonl"
    if out_p.exists():
        gs = [json.loads(l) for l in open(out_p, encoding="utf-8") if l.strip()]
        if len(gs) >= 80:
            print(f"Loaded existing {out_p.name}: {len(gs)} glyphs")
            return out_p, gs

    im = Image.open(RAW / "chibi.jpg").convert("RGB")
    crop = im.crop((170, 415, 865, 1158))
    mask = ink_mask_dark_on_light(np.array(crop), k_std=1.10)
    boxes, clean = segment_columns_and_chars(
        mask, col_thr_ratio=0.015, row_thr_ratio=0.01, min_col_w=22, min_char_h=22, min_ink_px=75, row_gap=5, col_gap=10
    )
    col_texts = [
        "赤壁賦",
        "壬戌之秋七月既望蘇子與客泛",
        "舟遊于赤壁之下清風徐來水",
        "波不興舉酒屬客誦明月之詩",
        "歌窈窕之章少焉月出于東山",
        "之上徘徊於斗牛之間白露橫江",
        "水光接天縱一葦之所如凌萬",
        "頃之茫然浩乎如馮虛御風而",
    ]
    by_col = {}
    for c_idx, b in boxes:
        by_col.setdefault(c_idx, []).append(b)
    glyphs = []
    for rank, ck in enumerate(sorted(by_col.keys())):
        txt = col_texts[rank] if rank < len(col_texts) else ""
        for j, (x0, y0, x1, y1) in enumerate(by_col[ck]):
            ch = txt[j] if j < len(txt) else f"趙{len(glyphs):02d}"
            g = extract_glyph_from_mask(clean[y0:y1, x0:x1], ch, len(glyphs), "running", "元·赵孟頫《行书赤壁二赋》")
            if g and 1 <= len(g["strokes"]) <= 28:
                glyphs.append(g)
    with open(out_p, "w", encoding="utf-8") as f:
        for idx, g in enumerate(glyphs):
            g["index"] = idx
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"Extracted {out_p.name}: {len(glyphs)} glyphs")
    return out_p, glyphs


def ink_mask_kuaixue(rgb_np):
    """Tailored Tang-tracing ink extraction for Wang Xizhi's Kuai Xue Shi Qing Tie (large strokes on aged tan paper)."""
    r, g, b = rgb_np[:, :, 0].astype(float), rgb_np[:, :, 1].astype(float), rgb_np[:, :, 2].astype(float)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    # Suppress imperial vermilion seals (high R over G/B)
    is_red_seal = (r - g > 28.0) & (r - b > 24.0) & (r > 100.0)
    # Large background filter (size=181) so thick strokes don't pull down local paper estimate
    bg = ndimage.uniform_filter(gray, size=181)
    diff = bg - gray
    mask = (diff > 22.0) & (~is_red_seal) & (gray < 158.0)
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3)))
    mask = ndimage.binary_opening(mask, structure=np.ones((2, 2)))
    return mask


def extract_kuaixue():
    """Extract Jin Wang Xizhi's Timely Clearing After Snowfall (快雪时晴帖)."""
    im = Image.open(RAW / "kuaixue.jpg").convert("RGB")
    crop = im.crop((185, 10, 1165, 1980))
    mask = ink_mask_kuaixue(np.array(crop))
    boxes, clean = segment_columns_and_chars(
        mask, col_thr_ratio=0.025, row_thr_ratio=0.02, min_col_w=50, min_char_h=55, min_ink_px=600, row_gap=14, col_gap=12, min_speckle=35
    )
    col_texts = [
        "羲之頓首快雪時晴佳想",
        "安善未果為結力不次王",
        "羲之頓首",
        "山陰張侯",
    ]
    by_col = {}
    for c_idx, b in boxes:
        by_col.setdefault(c_idx, []).append(b)
    glyphs = []
    for rank, ck in enumerate(sorted(by_col.keys())):
        txt = col_texts[rank] if rank < len(col_texts) else ""
        for j, (x0, y0, x1, y1) in enumerate(by_col[ck]):
            ch = txt[j] if j < len(txt) else f"王{len(glyphs):02d}"
            g = extract_glyph_from_mask(clean[y0:y1, x0:x1], ch, len(glyphs), "running", "晋·王羲之《快雪时晴帖》")
            if g and 1 <= len(g["strokes"]) <= 28:
                glyphs.append(g)
    out_p = CORPUS / "mogu_running_kuaixue_wangxizhi.jsonl"
    with open(out_p, "w", encoding="utf-8") as f:
        for idx, g in enumerate(glyphs):
            g["index"] = idx
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"Extracted {out_p.name}: {len(glyphs)} glyphs")
    return out_p, glyphs


def extract_yiying():
    """Extract undamaged upper-band Han Clerical characters from Yiying Stele (东汉·乙瑛碑)."""
    im = Image.open(RAW / "yiying.jpg").convert("RGB")
    crop = im.crop((240, 15, 1745, 1480))
    mask = ink_mask_white_on_black(np.array(crop), diff_thr=48.0, gray_thr=158.0)
    boxes, clean = segment_columns_and_chars(
        mask,
        col_thr_ratio=0.10,
        row_thr_ratio=0.04,
        min_col_w=42,
        min_char_h=42,
        min_ink_px=240,
        max_ink_ratio=0.58,
        row_gap=6,
        col_gap=4,
        min_speckle=22,
    )
    glyphs = []
    for _, (x0, y0, x1, y1) in boxes:
        bw, bh = x1 - x0, y1 - y0
        ar = bw / max(bh, 1.0)
        if not (0.55 <= ar <= 1.75):
            continue
        ch = f"乙{len(glyphs):02d}"
        g = extract_glyph_from_mask(clean[y0:y1, x0:x1], ch, len(glyphs), "clerical", "东汉《乙瑛碑》拓本")
        if g and 3 <= len(g["strokes"]) <= 18:
            glyphs.append(g)
        if len(glyphs) >= 40:
            break
    out_p = CORPUS / "mogu_clerical_yiying_40.jsonl"
    with open(out_p, "w", encoding="utf-8") as f:
        for idx, g in enumerate(glyphs):
            g["index"] = idx
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"Extracted {out_p.name}: {len(glyphs)} glyphs")
    return out_p, glyphs


def render_contact_sheet(all_groups, out_path):
    """Render clean visual audit sheet of newly extracted glyphs (16 per master = 48 glyphs)."""
    tiles = []
    for tag, gs in all_groups:
        for g in gs[:16]:
            tiles.append((f"{tag}:{g['char']}({len(g['strokes'])}s)", g))
    cols, sz = 8, 150
    rows = max(1, math.ceil(len(tiles) / cols))
    im = Image.new("RGB", (cols * sz, rows * sz), (246, 241, 230))
    dr = ImageDraw.Draw(im)
    font = None
    for fp in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        str(ROOT / "fonts/MoguKaiJiuchenggong-Regular.ttf"),
    ]:
        if Path(fp).exists():
            try:
                font = ImageFont.truetype(fp, 12)
                break
            except Exception:
                pass
    for k, (lbl, g) in enumerate(tiles):
        r, c = divmod(k, cols)
        tile = ex.render_glyph_tile(g, size=sz)
        im.paste(tile, (c * sz, r * sz))
        dr.rectangle([c * sz, r * sz, (c + 1) * sz - 1, (r + 1) * sz - 1], outline=(210, 200, 185))
        dr.text((c * sz + 4, r * sz + 2), lbl, fill=(140, 40, 20), font=font)
    im.save(out_path, quality=91)
    print(f"Saved contact sheet: {out_path.name} ({len(tiles)} glyphs)")


def main():
    p1, g1 = load_or_extract_chibi()
    p2, g2 = extract_kuaixue()
    p3, g3 = extract_yiying()
    render_contact_sheet([("赵", g1), ("王", g2), ("乙", g3)], OUT / "mogu_stage2_extracted_raw.jpg")


if __name__ == "__main__":
    main()
