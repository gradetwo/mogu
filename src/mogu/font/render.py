"""Render multi-size, vertical, and overview specimen sheets from a compiled TTF for Font QA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

DEFAULT_SIZES = (16, 24, 48, 96)


def render_font_qa_sheets(
    ttf_path: Path,
    out_dir: Path,
    *,
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    max_overview_chars: int = 100,
) -> dict[str, Any]:
    """Render multi-size horizontal, vertical, and glyph overview PNGs using FreeType via Pillow."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tt = TTFont(str(ttf_path))
    cmap = tt.getBestCmap() or {}
    chars = [chr(cp) for cp in sorted(cmap) if cp > 0x20]
    tt.close()

    sample_text = "".join(chars[:24]) if chars else "永"

    # 1. Multi-size horizontal sheet
    multi_h = Image.new("RGB", (1200, 520), (252, 250, 245))
    draw = ImageDraw.Draw(multi_h)
    y = 20
    for sz in sizes:
        fnt = ImageFont.truetype(str(ttf_path), size=sz)
        draw.text((20, y), f"{sz}px:", fill=(90, 90, 90))
        draw.text((80, y), sample_text, font=fnt, fill=(18, 18, 18))
        y += sz + 28
    multi_path = out_dir / "specimen_multisize.png"
    multi_h.save(multi_path)

    # 2. Vertical layout sheet (48px columns right-to-left)
    vert_img = Image.new("RGB", (640, 640), (252, 250, 245))
    vdraw = ImageDraw.Draw(vert_img)
    vfnt = ImageFont.truetype(str(ttf_path), size=48)
    col_x = 560
    row_y = 28
    for ch in chars[:40]:
        vdraw.text((col_x, row_y), ch, font=vfnt, fill=(18, 18, 18))
        row_y += 58
        if row_y > 560:
            row_y = 28
            col_x -= 64
            if col_x < 24:
                break
    vert_path = out_dir / "specimen_vertical.png"
    vert_img.save(vert_path)

    # 3. Paginated overview sheet
    overview_chars = chars[:max_overview_chars]
    cols = 10
    rows = max(1, (len(overview_chars) + cols - 1) // cols)
    cell = 96
    ov_img = Image.new("RGB", (cols * cell, rows * cell), (255, 255, 255))
    odraw = ImageDraw.Draw(ov_img)
    ofnt = ImageFont.truetype(str(ttf_path), size=64)
    for idx, ch in enumerate(overview_chars):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell, r * cell
        odraw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], outline=(225, 225, 225))
        odraw.text((x0 + 16, y0 + 14), ch, font=ofnt, fill=(15, 15, 15))
    overview_path = out_dir / "specimen_overview_p1.png"
    ov_img.save(overview_path)

    return {
        "multisize_path": str(multi_path),
        "vertical_path": str(vert_path),
        "overview_paths": [str(overview_path)],
        "rendered_glyph_count": len(overview_chars),
    }
