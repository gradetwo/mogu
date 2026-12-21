#!/usr/bin/env python3
"""
Mogu Automatic Vermilion-Grid (`朱丝栏`) + Red-Seal-Removal Skeleton Extractor (0.0.25)
Automatically detects vermilion red grid lines, removes red collector seals,
extracts clean calligraphic skeletons from Cleveland Museum of Art CC0-1.0
Small Seal (`小篆`) scrolls (`On Happiness / 乐志论`, cma_1999_174_1 & cma_1999_174_2),
and outputs `corpus/mogu_seal_lezhilun_72.jsonl` + full visual QA sheets.
"""
import json, math, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
DL = Path("/working_dir/c_5909c37f92c7c998/artifacts/file_generation/ttl=63d/intermediate/raw_downloads")
OUT = Path("/working_dir/c_5909c37f92c7c998/artifacts/file_generation/ttl=63d/output")

sys.path.insert(0, str(ROOT / "scripts"))
import mogu_extract_from_registry as ext


def find_grid_peaks(proj, expected_count, min_sep):
    """Find expected_count strongest peaks separated by at least min_sep pixels."""
    smooth = ndimage.gaussian_filter1d(proj.astype(float), sigma=2.0)
    order = np.argsort(smooth)[::-1]
    peaks = []
    for idx in order:
        if all(abs(int(idx) - p) >= min_sep for p in peaks):
            peaks.append(int(idx))
            if len(peaks) == expected_count:
                break
    return sorted(peaks)


def detect_red_grid(im_rgb, n_cols=3, n_rows=13):
    """Automatically locate vermilion grid lines (n_cols+1 vertical, n_rows+1 horizontal)."""
    arr = np.array(im_rgb, dtype=np.float32)
    redness = np.clip(arr[:, :, 0] - np.maximum(arr[:, :, 1], arr[:, :, 2]), 0.0, 255.0)
    red_mask = (redness > 26.0) & (arr[:, :, 0] > 110.0)
    H, W = red_mask.shape
    v_proj = red_mask.sum(axis=0)
    h_proj = red_mask.sum(axis=1)
    xs = find_grid_peaks(v_proj, n_cols + 1, min_sep=int(W * 0.18))
    ys = find_grid_peaks(h_proj, n_rows + 1, min_sep=int(H * 0.045))
    return xs, ys


def binarize_ink_no_red(crop_rgb, target_size=512):
    """Remove vermilion red grid/seals cleanly before adaptive black-ink binarization."""
    arr = np.array(crop_rgb, dtype=np.float32)
    # Luminance
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    # Vermilion seal / grid mask: replace red pixels with local paper median
    redness = arr[:, :, 0] - np.maximum(arr[:, :, 1], arr[:, :, 2])
    is_red = (redness > 20.0) & (arr[:, :, 0] > 95.0)
    paper_val = float(np.percentile(gray[~is_red], 85)) if np.any(~is_red) else 220.0
    gray[is_red] = paper_val

    # Local adaptive threshold + global dark-ink guard
    bg = ndimage.gaussian_filter(gray, sigma=24.0)
    diff = bg - gray
    thr = max(24.0, float(np.percentile(diff, 86)) * 0.48)
    mask = (diff > thr) & (gray < paper_val - 22.0)

    # Remove tiny dust components (< 28 px)
    labeled, ncomp = ndimage.label(mask)
    if ncomp > 0:
        sizes = ndimage.sum(mask, labeled, range(1, ncomp + 1))
        for ci, sz in enumerate(sizes, start=1):
            if sz < 28:
                mask[labeled == ci] = False

    # Close tiny dry-brush pinholes lightly
    mask = ndimage.binary_closing(mask, iterations=1)

    # Pad to square and resize to target_size x target_size
    H, W = mask.shape
    side = max(H, W)
    pad = np.zeros((side, side), dtype=np.uint8)
    y0 = (side - H) // 2
    x0 = (side - W) // 2
    pad[y0 : y0 + H, x0 : x0 + W] = (mask.astype(np.uint8) * 255)
    im_m = Image.fromarray(pad).resize((target_size, target_size), Image.BILINEAR)
    return np.array(im_m) > 120


def extract_panels():
    panels = [
        (
            "cma_1999_174_1",
            DL / "cma_1999_174_1.jpg",
            "清·《乐志论》小篆条屏（一）（克利夫兰艺术博物馆 CC0）",
            # Columns right-to-left: col_idx 2 (rightmost), 1 (middle), 0 (leftmost)
            {
                2: list("仲長公理樂志論"),
                1: list("使居有良田美宅背山臨流溝池"),
                0: list("環匝竹木周布場圃築前果園樹"),
            },
        ),
        (
            "cma_1999_174_2",
            DL / "cma_1999_174_2.jpg",
            "清·《乐志论》小篆条屏（二）（克利夫兰艺术博物馆 CC0）",
            {
                2: list("後舟車足以代步涉之難使令足"),
                1: list("以息四體之役養親有兼珍之膳"),
                0: list("妻孥無苦身之勞良朋萃止則陳"),
            },
        ),
    ]

    all_glyphs = []
    qa_pairs = []  # (char, raw_crop, glyph_dict)

    for reg_id, img_path, src_name, col_chars in panels:
        im = Image.open(img_path).convert("RGB")
        xs, ys = detect_red_grid(im, n_cols=3, n_rows=13)
        print(f"Detected red grid for {reg_id}: xs={xs}, ys_count={len(ys)} ({ys[0]}..{ys[-1]})")
        assert len(xs) == 4 and len(ys) == 14, f"Grid detection mismatch: {len(xs)}x{len(ys)}"

        for col_idx in (2, 1, 0):  # Right-to-left reading order
            chars = col_chars[col_idx]
            for row_idx, ch in enumerate(chars):
                # Inset 10px inside vermilion grid lines
                x0, x1 = xs[col_idx] + 10, xs[col_idx + 1] - 10
                y0, y1 = ys[row_idx] + 10, ys[row_idx + 1] - 10
                crop = im.crop((x0, y0, x1, y1))
                mask = binarize_ink_no_red(crop, target_size=512)
                strokes = ext.trace_skeleton_strokes(mask)
                g = {
                    "index": len(all_glyphs),
                    "char": ch,
                    "unicode": f"U+{ord(ch):04X}",
                    "script_style": "seal",
                    "source_manuscript": src_name,
                    "source_registry_id": reg_id,
                    "license": "CC0-1.0",
                    "pipeline_version": "mogu_0.0.25_redgrid_extractor",
                    "strokes": strokes,
                }
                ext.optical_frame_glyph(g)
                for s_i, st in enumerate(g["strokes"]):
                    ext.smooth_profile_and_sync_bezier(st, s_i)
                all_glyphs.append(g)
                qa_pairs.append((ch, crop, g))

    out_jsonl = ROOT / "corpus" / "mogu_seal_lezhilun_72.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for g in all_glyphs:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"Extracted {len(all_glyphs)} CC0 Small Seal glyphs -> {out_jsonl.name}")

    # Render complete 72-glyph visual QA sheet (all 72 extracted skeletons in 12x6 grid @ 110px)
    cols, sz = 12, 110
    rows = math.ceil(len(all_glyphs) / cols)
    grid = Image.new("RGB", (cols * sz, rows * sz), (246, 241, 230))
    dr = ImageDraw.Draw(grid)
    for idx, g in enumerate(all_glyphs):
        r, c = divmod(idx, cols)
        tile = ext.render_glyph_tile(g, size=sz)
        grid.paste(tile, (c * sz, r * sz))
        dr.rectangle([c * sz, r * sz, (c + 1) * sz - 1, (r + 1) * sz - 1], outline=(210, 200, 185))
        dr.text((c * sz + 3, r * sz + 2), f"{idx}:{len(g['strokes'])}s", fill=(30, 100, 40))
    qa_all_p = OUT / "mogu_lezhilun_seal72_all.jpg"
    grid.save(qa_all_p, quality=91)
    print(f"Saved full 72-glyph QA grid: {qa_all_p.name} ({grid.size})")

    # Render side-by-side Raw CC0 Crop vs Mogu Skeleton comparison on 12 diverse glyphs (including 令 with red seal!)
    sample_idxs = [0, 1, 4, 6, 11, 16, 19, 24, 33, 44, 52, 65]  # #44 is 令 (has vermilion seal!)
    S = 180
    cmp_im = Image.new("RGB", (S * 6, S * 4), (246, 241, 230))
    cd = ImageDraw.Draw(cmp_im)
    for k, gi in enumerate(sample_idxs):
        ch, crop, g = qa_pairs[gi]
        row_blk = (k // 6) * 2
        col = k % 6
        cw, ch_h = crop.size
        sc = (S - 18) / max(cw, ch_h)
        rc = crop.resize((int(cw * sc), int(ch_h * sc)), Image.LANCZOS)
        cmp_im.paste(rc, (col * S + (S - rc.width) // 2, row_blk * S + (S - rc.height) // 2))
        cd.rectangle([col * S, row_blk * S, (col + 1) * S - 1, (row_blk + 1) * S - 1], outline=(210, 200, 185))
        cd.text((col * S + 4, row_blk * S + 3), f"RAW #{gi}", fill=(140, 45, 25))

        tile = ext.render_glyph_tile(g, size=S)
        cmp_im.paste(tile, (col * S, (row_blk + 1) * S))
        cd.rectangle([col * S, (row_blk + 1) * S, (col + 1) * S - 1, (row_blk + 2) * S - 1], outline=(210, 200, 185))
        cd.text((col * S + 4, (row_blk + 1) * S + 3), f"MOGU ({len(g['strokes'])}s)", fill=(25, 115, 45))
    cmp_p = OUT / "mogu_lezhilun_seal72_raw_vs_skel.jpg"
    cmp_im.save(cmp_p, quality=93)
    print(f"Saved Raw vs Skeleton QA sheet: {cmp_p.name} ({cmp_im.size})")


if __name__ == "__main__":
    extract_panels()
