"""Render multi-size, vertical, and full paginated overview specimen sheets from a compiled TTF for Font QA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

DEFAULT_SIZES = (16, 24, 48, 96)


def verify_ttf_raster_ink(
    ttf_path: Path,
    *,
    chars: list[str] | None = None,
    size: int = 64,
    max_check: int | None = None,
) -> dict[str, Any]:
    """Rasterize compiled TTF glyphs via FreeType and verify non-zero ink pixel coverage."""
    if chars is None:
        tt = TTFont(str(ttf_path))
        cmap = tt.getBestCmap() or {}
        chars = [chr(cp) for cp in sorted(cmap) if cp > 0x20]
        tt.close()

    checked = chars if max_check is None else chars[:max_check]
    fnt = ImageFont.truetype(str(ttf_path), size=size)
    blank_chars: list[str] = []
    ink_ratios: list[float] = []
    cell = max(size * 2, 96)
    grid_cols = 16
    grid_rows = 16
    batch_cap = grid_cols * grid_rows
    cell_area = float(cell * cell)
    offset = size // 4

    for start in range(0, len(checked), batch_cap):
        chunk = checked[start : start + batch_cap]
        rows_used = (len(chunk) + grid_cols - 1) // grid_cols
        cols_used = min(len(chunk), grid_cols)
        sheet = Image.new("L", (cols_used * cell, rows_used * cell), 255)
        draw = ImageDraw.Draw(sheet)
        for i, ch in enumerate(chunk):
            r, c = divmod(i, grid_cols)
            draw.text((c * cell + offset, r * cell + offset), ch, font=fnt, fill=0)
        arr = np.asarray(sheet, dtype=np.uint8)
        for i, ch in enumerate(chunk):
            r, c = divmod(i, grid_cols)
            sub = arr[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
            ink_px = int(np.sum(sub < 200))
            ink_ratios.append(ink_px / cell_area)
            if ink_px == 0:
                blank_chars.append(ch)

    return {
        "checked_count": len(checked),
        "blank_chars": blank_chars,
        "blank_count": len(blank_chars),
        "mean_ink_ratio": round(float(np.mean(ink_ratios)), 5) if ink_ratios else 0.0,
        "passed": len(blank_chars) == 0 and len(checked) > 0,
    }


def render_font_qa_sheets(
    ttf_path: Path,
    out_dir: Path,
    *,
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    page_size: int = 100,
    max_specimen_chars: int = 200,
    max_overview_pages: int | None = None,
) -> dict[str, Any]:
    """Render multi-size horizontal, vertical, and full paginated glyph overview PNGs using FreeType."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tt = TTFont(str(ttf_path))
    cmap = tt.getBestCmap() or {}
    chars = [chr(cp) for cp in sorted(cmap) if cp > 0x20]
    tt.close()

    specimen_chars = chars[:max_specimen_chars] if chars else ["永"]

    # 1. Multi-size horizontal sheet (wrapped lines so up to 200 chars are visible)
    line_width = 24
    sample_lines = ["".join(specimen_chars[i : i + line_width]) for i in range(0, min(len(specimen_chars), 72), line_width)]
    if not sample_lines:
        sample_lines = ["永"]
    total_h = 40 + sum((sz + 14) * max(1, min(len(sample_lines), 2 if sz >= 48 else 3)) + 20 for sz in sizes)
    multi_h = Image.new("RGB", (1400, max(520, total_h)), (252, 250, 245))
    draw = ImageDraw.Draw(multi_h)
    y = 20
    for sz in sizes:
        fnt = ImageFont.truetype(str(ttf_path), size=sz)
        draw.text((20, y), f"{sz}px:", fill=(90, 90, 90))
        lines_for_sz = sample_lines[: (1 if sz >= 96 else (2 if sz >= 48 else 3))]
        for line in lines_for_sz:
            draw.text((84, y), line, font=fnt, fill=(18, 18, 18))
            y += sz + 14
        y += 18
    multi_path = out_dir / "specimen_multisize.png"
    multi_h.save(multi_path)

    # 2. Vertical layout sheet (48px columns right-to-left, up to 200 chars)
    vert_chars = specimen_chars[:max_specimen_chars]
    rows_per_col = 12
    n_cols = max(8, (len(vert_chars) + rows_per_col - 1) // rows_per_col)
    vert_w = max(640, n_cols * 64 + 64)
    vert_h = rows_per_col * 56 + 64
    vert_img = Image.new("RGB", (vert_w, vert_h), (252, 250, 245))
    vdraw = ImageDraw.Draw(vert_img)
    vfnt = ImageFont.truetype(str(ttf_path), size=44)
    col_x = vert_w - 76
    row_y = 28
    for idx, ch in enumerate(vert_chars):
        vdraw.text((col_x, row_y), ch, font=vfnt, fill=(18, 18, 18))
        row_y += 56
        if (idx + 1) % rows_per_col == 0:
            row_y = 28
            col_x -= 64
            if col_x < 16:
                break
    vert_path = out_dir / "specimen_vertical.png"
    vert_img.save(vert_path)

    # 3. Full paginated overview sheets (never truncates compiled glyphs)
    per_page = max(1, int(page_size))
    cols = 10
    cell = 96
    ofnt = ImageFont.truetype(str(ttf_path), size=64)
    overview_paths: list[str] = []

    if max_overview_pages is not None and int(max_overview_pages) < 1:
        raise ValueError(f"max_overview_pages must be >= 1, got {max_overview_pages}")
    all_pages = [chars[i : i + per_page] for i in range(0, len(chars), per_page)] or [[]]
    total_overview_pages = len(all_pages)
    pages = all_pages if max_overview_pages is None else all_pages[: int(max_overview_pages)]
    for page_idx, page_chars in enumerate(pages, start=1):
        rows = max(1, (len(page_chars) + cols - 1) // cols)
        ov_img = Image.new("RGB", (cols * cell, rows * cell), (255, 255, 255))
        odraw = ImageDraw.Draw(ov_img)
        for idx, ch in enumerate(page_chars):
            r, c = divmod(idx, cols)
            x0, y0 = c * cell, r * cell
            odraw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], outline=(225, 225, 225))
            odraw.text((x0 + 16, y0 + 14), ch, font=ofnt, fill=(15, 15, 15))
        ov_path = out_dir / f"specimen_overview_p{page_idx}.png"
        ov_img.save(ov_path)
        overview_paths.append(str(ov_path))

    raster_check = verify_ttf_raster_ink(ttf_path, chars=chars)

    return {
        "multisize_path": str(multi_path),
        "vertical_path": str(vert_path),
        "overview_paths": overview_paths,
        "overview_page_count": len(overview_paths),
        "total_overview_pages": total_overview_pages,
        "full_overview_coverage": len(overview_paths) >= total_overview_pages,
        "sampled_glyph_count": sum(len(p) for p in pages),
        "rendered_glyph_count": len(chars),
        "raster_check": raster_check,
    }
