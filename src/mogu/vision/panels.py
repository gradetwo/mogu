"""Deterministic visual evidence panel generation for Vision Agents."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, label

STROKE_PALETTE = [
    (220, 38, 38),
    (37, 99, 235),
    (22, 163, 74),
    (217, 119, 6),
    (147, 51, 234),
    (13, 148, 136),
    (219, 39, 119),
    (79, 70, 229),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_square(image_path: Path, size: int = 1024) -> Image.Image:
    """Resize preserving aspect ratio onto a clean white square canvas."""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    scale = min(size / max(1, w), size / max(1, h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def _ink_mask(img: Image.Image, threshold: int = 180) -> np.ndarray:
    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    return gray < threshold


def _make_diff_image(target: Image.Image, render: Image.Image, threshold: int = 180) -> tuple[Image.Image, np.ndarray]:
    """Red = target ink missing in render, Blue = extra ink in render, Gray = overlap."""
    t_ink = _ink_mask(target, threshold)
    r_ink = _ink_mask(render, threshold)
    h, w = t_ink.shape
    out = np.full((h, w, 3), 248, dtype=np.uint8)
    overlap = t_ink & r_ink
    missing = t_ink & (~r_ink)
    extra = (~t_ink) & r_ink
    out[overlap] = (140, 140, 140)
    out[missing] = (220, 45, 45)
    out[extra] = (45, 100, 225)
    img = Image.fromarray(out, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([8, 8, 370, 34], fill=(255, 255, 255), outline=(180, 180, 180))
    draw.text((14, 14), f"RED=missing  BLUE=extra  GRAY=overlap (thr={threshold})", fill=(20, 20, 20))
    diff_map = (missing | extra).astype(np.float32)
    return img, diff_map


def _make_stroke_overlay(render: Image.Image, ir_doc: dict[str, Any]) -> Image.Image:
    size = render.size[0]
    scale = size / 1000.0
    overlay = render.copy()
    draw = ImageDraw.Draw(overlay)

    # Component slot bboxes
    for comp in ir_doc.get("components", []):
        bbox = comp.get("bbox_em")
        if isinstance(bbox, list) and len(bbox) == 4:
            x0, y0, x1, y1 = [int(round(v * scale)) for v in bbox]
            draw.rectangle([x0, y0, x1, y1], outline=(160, 160, 160), width=2)

    # Strokes with #stroke_id kind + start/end markers
    for idx, stroke in enumerate(ir_doc.get("strokes", [])):
        color = STROKE_PALETTE[idx % len(STROKE_PALETTE)]
        pts = stroke.get("centerline_em") or stroke.get("centerline") or []
        if not pts:
            continue
        px_pts = [(int(round(p[0] * scale)), int(round(p[1] * scale))) for p in pts]
        if len(px_pts) >= 2:
            draw.line(px_pts, fill=color, width=3)
        sx, sy = px_pts[0]
        ex, ey = px_pts[-1]
        draw.ellipse([sx - 6, sy - 6, sx + 6, sy + 6], fill=color, outline=(255, 255, 255))
        draw.rectangle([ex - 5, ey - 5, ex + 5, ey + 5], fill=(255, 255, 255), outline=color, width=2)
        sid = stroke.get("stroke_index", stroke.get("stroke_id", idx))
        kind = stroke.get("kind", "stroke")
        draw.text((sx + 8, max(2, sy - 10)), f"#{sid} {kind} [S]", fill=color)
        draw.text((ex + 8, max(2, ey - 10)), f"#{sid}[E]", fill=color)
    return overlay


def _extract_hotspot_zooms(
    target: Image.Image,
    diff_img: Image.Image,
    diff_map: np.ndarray,
    out_dir: Path,
    max_zooms: int = 3,
) -> list[dict[str, Any]]:
    size = diff_map.shape[0]
    cell = size // 4
    scores: list[tuple[float, int, int]] = []
    for gy in range(4):
        for gx in range(4):
            patch = diff_map[gy * cell : (gy + 1) * cell, gx * cell : (gx + 1) * cell]
            scores.append((float(np.mean(patch)), gx, gy))
    scores.sort(key=lambda item: item[0], reverse=True)

    zooms: list[dict[str, Any]] = []
    for idx, (score, gx, gy) in enumerate(scores[:max_zooms]):
        if score <= 0.005 and idx > 0:
            break
        x0, y0 = gx * cell, gy * cell
        x1, y1 = x0 + cell, y0 + cell
        t_crop = target.crop((x0, y0, x1, y1)).resize((256, 256), Image.Resampling.NEAREST)
        d_crop = diff_img.crop((x0, y0, x1, y1)).resize((256, 256), Image.Resampling.NEAREST)
        pair = Image.new("RGB", (516, 256), (240, 240, 240))
        pair.paste(t_crop, (0, 0))
        pair.paste(d_crop, (260, 0))
        z_path = out_dir / f"zoom_{idx + 1}.png"
        pair.save(z_path)
        zooms.append(
            {
                "path": str(z_path),
                "sha256": _sha256_file(z_path),
                "residual_score": round(score, 4),
                "bbox_em": [
                    round(x0 * 1000.0 / size, 1),
                    round(y0 * 1000.0 / size, 1),
                    round(x1 * 1000.0 / size, 1),
                    round(y1 * 1000.0 / size, 1),
                ],
            }
        )
    return zooms


def detect_auto_crop_boxes(
    plate_image: Path,
    *,
    max_boxes: int = 128,
    min_box_ratio: float = 0.015,
    padding_px: int = 6,
) -> list[dict[str, Any]]:
    """Deterministic classical auto-cropper returning candidate glyph boxes in original plate pixels."""
    img = Image.open(plate_image).convert("L")
    orig_w, orig_h = img.size
    if orig_w <= 0 or orig_h <= 0:
        return []

    # Work at <= 1024px long edge for speed, then map coordinates back to original plate pixels.
    work_scale = min(1.0, 1024.0 / float(max(orig_w, orig_h)))
    ww = max(1, int(round(orig_w * work_scale)))
    wh = max(1, int(round(orig_h * work_scale)))
    work = img.resize((ww, wh), Image.Resampling.BILINEAR) if work_scale < 1.0 else img
    arr = np.asarray(work, dtype=np.float32)

    # Detect ink polarity automatically (dark ink on light paper vs. white-on-black stele rubbing).
    median_val = float(np.median(arr))
    if median_val < 110.0:
        ink = arr > min(220.0, median_val + 45.0)
    else:
        ink = arr < max(35.0, median_val - 45.0)

    if not np.any(ink):
        return []

    # Mild morphological dilation groups nearby strokes of the same glyph.
    dil_radius = max(2, int(round(min(ww, wh) * 0.008)))
    struct = np.ones((2 * dil_radius + 1, 2 * dil_radius + 1), dtype=bool)
    grouped = binary_dilation(ink, structure=struct)
    labeled, num_features = label(grouped)
    if num_features == 0:
        return []

    min_dim = max(8.0, min(ww, wh) * min_box_ratio)
    raw_boxes: list[tuple[int, int, int, int]] = []
    for comp_id in range(1, num_features + 1):
        ys, xs = np.where(labeled == comp_id)
        if ys.size < 16:
            continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        bw, bh = x1 - x0, y1 - y0
        if bw < min_dim and bh < min_dim:
            continue
        # Map back to original plate coordinates with padding.
        ox0 = max(0, int(round(x0 / work_scale)) - padding_px)
        oy0 = max(0, int(round(y0 / work_scale)) - padding_px)
        ox1 = min(orig_w, int(round(x1 / work_scale)) + padding_px)
        oy1 = min(orig_h, int(round(y1 / work_scale)) + padding_px)
        raw_boxes.append((ox0, oy0, ox1 - ox0, oy1 - oy0))

    if not raw_boxes:
        return []

    # Sort in traditional vertical reading order (right-to-left columns, top-to-bottom within column)
    # when height >= width or multiple columns exist.
    median_w = float(np.median([b[2] for b in raw_boxes]))
    col_bin = max(16.0, median_w * 0.75)
    raw_boxes.sort(key=lambda b: (-int(round((b[0] + b[2] * 0.5) / col_bin)), b[1]))

    return [
        {"box_id": idx + 1, "x": bx, "y": by, "w": bw, "h": bh}
        for idx, (bx, by, bw, bh) in enumerate(raw_boxes[:max_boxes])
    ]


def generate_fit_critic_panel(
    target_path: Path,
    render_path: Path,
    ir_doc: dict[str, Any],
    out_dir: Path,
    *,
    panel_size: int = 1024,
) -> dict[str, Any]:
    """Deterministically generate 4-up Fit Critic evidence panel + hotspot zooms."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = _normalize_square(target_path, size=panel_size)
    render = _normalize_square(render_path, size=panel_size)
    diff_img, diff_map = _make_diff_image(target, render)
    overlay = _make_stroke_overlay(render, ir_doc)

    target_out = out_dir / "target_1024.png"
    render_out = out_dir / "render_1024.png"
    diff_out = out_dir / "diff_1024.png"
    overlay_out = out_dir / "overlay_strokes_1024.png"
    target.save(target_out)
    render.save(render_out)
    diff_img.save(diff_out)
    overlay.save(overlay_out)

    # 2x2 composite at 512 per quadrant -> 1024x1024 deterministic 4-up board
    q = panel_size // 2
    board = Image.new("RGB", (panel_size, panel_size), (235, 235, 235))
    tiles = [
        ("1. TARGET", target.resize((q, q), Image.Resampling.BILINEAR), (0, 0)),
        ("2. RENDER", render.resize((q, q), Image.Resampling.BILINEAR), (q, 0)),
        ("3. DIFF", diff_img.resize((q, q), Image.Resampling.BILINEAR), (0, q)),
        ("4. STROKES", overlay.resize((q, q), Image.Resampling.BILINEAR), (q, q)),
    ]
    draw = ImageDraw.Draw(board)
    for label_text, tile, pos in tiles:
        board.paste(tile, pos)
        draw.rectangle([pos[0] + 4, pos[1] + 4, pos[0] + 130, pos[1] + 24], fill=(20, 20, 20))
        draw.text((pos[0] + 10, pos[1] + 8), label_text, fill=(255, 255, 255))

    panel_out = out_dir / "panel_4up.png"
    board.save(panel_out)
    zooms = _extract_hotspot_zooms(target, diff_img, diff_map, out_dir)

    return {
        "panel_path": str(panel_out),
        "panel_sha256": _sha256_file(panel_out),
        "target_path": str(target_out),
        "render_path": str(render_out),
        "diff_path": str(diff_out),
        "overlay_path": str(overlay_out),
        "zooms": zooms,
        "max_hotspot_residual": round(max((z["residual_score"] for z in zooms), default=0.0), 4),
    }


def generate_blind_rank_sheet(
    blind_items: list[dict[str, Any]],
    reference_paths: list[Path],
    char: str,
    script: str,
    out_path: Path,
    *,
    tile_size: int = 320,
) -> dict[str, Any]:
    """Generate an anonymous candidate comparison sheet alongside master reference tiles."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_cand = max(1, len(blind_items))
    n_ref = min(4, len(reference_paths))
    cols = max(n_cand, max(1, n_ref))
    rows = 2 if n_ref > 0 else 1
    header = 36
    sheet = Image.new("RGB", (cols * tile_size, header + rows * tile_size), (250, 250, 250))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 10), f"BLIND RANK | char={char} | script={script} | candidates={n_cand}", fill=(20, 20, 20))

    for i, item in enumerate(blind_items):
        tile = _normalize_square(Path(item["render_path"]), size=tile_size - 16)
        x = i * tile_size + 8
        y = header + 8
        sheet.paste(tile, (x, y))
        draw.rectangle([x, y, x + 90, y + 24], fill=(30, 30, 30))
        draw.text((x + 8, y + 6), f"CAND {item['label']}", fill=(255, 255, 255))

    for i, ref_path in enumerate(reference_paths[:4]):
        tile = _normalize_square(ref_path, size=tile_size - 16)
        x = i * tile_size + 8
        y = header + tile_size + 8
        sheet.paste(tile, (x, y))
        draw.rectangle([x, y, x + 90, y + 24], fill=(90, 90, 90))
        draw.text((x + 8, y + 6), f"REF {i + 1}", fill=(255, 255, 255))

    sheet.save(out_path)
    return {"sheet_path": str(out_path), "sheet_sha256": _sha256_file(out_path)}


def generate_curator_overlay(
    plate_image: Path,
    boxes: list[dict[str, Any]],
    out_path: Path,
    *,
    max_long_edge: int = 1600,
) -> dict[str, Any]:
    """Generate a plate thumbnail with numbered auto-crop boxes overlaid and return scale metadata."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(plate_image).convert("RGB")
    orig_w, orig_h = img.size
    scale = min(1.0, max_long_edge / float(max(orig_w, orig_h, 1)))
    if scale < 1.0:
        img = img.resize(
            (max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))),
            Image.Resampling.BILINEAR,
        )
    overlay_w, overlay_h = img.size
    draw = ImageDraw.Draw(img)
    for idx, box in enumerate(boxes):
        color = STROKE_PALETTE[idx % len(STROKE_PALETTE)]
        x = int(round(float(box.get("x", 0)) * scale))
        y = int(round(float(box.get("y", 0)) * scale))
        bw = int(round(float(box.get("w", 0)) * scale))
        bh = int(round(float(box.get("h", 0)) * scale))
        draw.rectangle([x, y, x + bw, y + bh], outline=color, width=3)
        draw.text((x + 4, y + 4), f"#{box.get('box_id', idx + 1)}", fill=color)
    img.save(out_path)
    return {
        "overlay_path": str(out_path),
        "overlay_sha256": _sha256_file(out_path),
        "scale": scale,
        "orig_width": orig_w,
        "orig_height": orig_h,
        "overlay_width": overlay_w,
        "overlay_height": overlay_h,
    }


def generate_style_audit_sheet(
    sample_paths: list[Path],
    reference_paths: list[Path],
    title: str,
    out_path: Path,
    *,
    tile_size: int = 200,
) -> dict[str, Any]:
    """Side-by-side contact sheet: accepted samples (left) vs authentic references (right)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = 4
    n_rows = max(1, (max(len(sample_paths), len(reference_paths), 1) + cols - 1) // cols)
    n_rows = min(n_rows, 5)
    header = 36
    width = cols * 2 * tile_size + 24
    height = header + n_rows * tile_size
    sheet = Image.new("RGB", (width, height), (250, 250, 250))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 10), f"STYLE AUDIT: {title} | LEFT=ACCEPTED SAMPLES  RIGHT=AUTHENTIC REFERENCES", fill=(20, 20, 20))

    for i, path in enumerate(sample_paths[: cols * n_rows]):
        r, c = divmod(i, cols)
        tile = _normalize_square(path, size=tile_size - 8)
        sheet.paste(tile, (c * tile_size + 4, header + r * tile_size + 4))

    offset_x = cols * tile_size + 20
    draw.line([(offset_x - 10, header), (offset_x - 10, height)], fill=(180, 180, 180), width=2)
    for i, path in enumerate(reference_paths[: cols * n_rows]):
        r, c = divmod(i, cols)
        tile = _normalize_square(path, size=tile_size - 8)
        sheet.paste(tile, (offset_x + c * tile_size + 4, header + r * tile_size + 4))

    sheet.save(out_path)
    return {"sheet_path": str(out_path), "sheet_sha256": _sha256_file(out_path)}
