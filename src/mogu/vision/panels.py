"""Deterministic visual evidence panel generation for Vision Agents."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, binary_opening, find_objects, label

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


from functools import lru_cache
from PIL import ImageFont

@lru_cache(maxsize=8)
def _get_cjk_font(size: int = 14) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for cand in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(cand).exists():
            try:
                return ImageFont.truetype(cand, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_square_with_meta(image_path: Path, size: int = 1024) -> tuple[Image.Image, dict[str, float]]:
    """Resize preserving aspect ratio onto a background-matched square canvas and return transform metadata."""
    with Image.open(image_path) as _im:
        img = _im.convert("RGB")
    w, h = img.size
    arr = np.asarray(img, dtype=np.uint8)
    # Match letterbox fill to border/background median so dark stone rubbings don't get white bars
    border = np.concatenate([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0)
    bg_rgb = tuple(int(round(v)) for v in np.median(border, axis=0))
    fill_rgb = bg_rgb if float(np.mean(bg_rgb)) < 110.0 else (255, 255, 255)
    scale = min(size / max(1, w), size / max(1, h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), fill_rgb)
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, {
        "w": float(w),
        "h": float(h),
        "scale": float(scale),
        "nw": float(nw),
        "nh": float(nh),
        "pad_x": float(pad_x),
        "pad_y": float(pad_y),
    }


def _normalize_square(image_path: Path, size: int = 1024) -> Image.Image:
    """Resize preserving aspect ratio onto a background-matched square canvas (handles dark rubbings)."""
    canvas, _ = _normalize_square_with_meta(image_path, size=size)
    return canvas


def _em_bbox_to_panel_px(
    bbox_em: list[float],
    ir_doc: dict[str, Any],
    target_meta: dict[str, float],
    render_meta: dict[str, float],
    panel_size: int,
) -> tuple[int, int, int, int]:
    """Map an em-space bbox [x0, y0, x1, y1] accurately into normalized square panel pixel coordinates.

    Uses inverse `source_to_em` + `source_crop` + target letterbox transform when available;
    otherwise maps through the render image's letterbox transform.
    """
    x0, y0, x1, y1 = [float(v) for v in bbox_em]
    from mogu.ir.plate_adapter import _affine_to_2x3

    src = ir_doc.get("source") if isinstance(ir_doc.get("source"), dict) else {}
    geom = ir_doc.get("geometry") if isinstance(ir_doc.get("geometry"), dict) else {}
    raw_affine = (
        ir_doc.get("source_to_em")
        if ir_doc.get("source_to_em") is not None
        else (geom.get("source_to_em") if geom.get("source_to_em") is not None else src.get("source_to_em"))
    )
    affine = _affine_to_2x3(raw_affine) if raw_affine is not None else None
    sc = (
        src.get("source_crop")
        if isinstance(src.get("source_crop"), dict)
        else (
            ir_doc.get("source_crop")
            if isinstance(ir_doc.get("source_crop"), dict)
            else (geom.get("source_crop") if isinstance(geom.get("source_crop"), dict) else None)
        )
    )
    crop_rect: tuple[float, float, float, float] | None = None
    if sc is not None:
        if all(k in sc for k in ("x", "y", "w", "h")):
            crop_rect = (float(sc["x"]), float(sc["y"]), float(sc["w"]), float(sc["h"]))
        elif isinstance(sc.get("crop_box"), dict) and all(k in sc["crop_box"] for k in ("x", "y", "w", "h")):
            cb = sc["crop_box"]
            crop_rect = (float(cb["x"]), float(cb["y"]), float(cb["w"]), float(cb["h"]))
        elif isinstance(sc.get("bbox_px"), list) and len(sc["bbox_px"]) == 4:
            bp = sc["bbox_px"]
            crop_rect = (float(bp[0]), float(bp[1]), float(bp[2]), float(bp[3]))

    if (
        crop_rect is not None
        and crop_rect[2] > 0
        and crop_rect[3] > 0
        and isinstance(affine, list)
        and len(affine) == 2
        and all(isinstance(r, list) and len(r) == 3 for r in affine)
    ):
        a, b, tx = float(affine[0][0]), float(affine[0][1]), float(affine[0][2])
        c, d, ty = float(affine[1][0]), float(affine[1][1]), float(affine[1][2])
        det = a * d - b * c
        if abs(det) > 1e-9:
            cx, cy, cw, ch = crop_rect
            sx_img = target_meta["w"] / cw
            sy_img = target_meta["h"] / ch
            t_scale = target_meta["scale"]
            t_px = target_meta["pad_x"]
            t_py = target_meta["pad_y"]
            xs: list[float] = []
            ys: list[float] = []
            for ex, ey in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
                plate_x = (d * (ex - tx) - b * (ey - ty)) / det
                plate_y = (-c * (ex - tx) + a * (ey - ty)) / det
                qx = t_px + ((plate_x - cx) * sx_img) * t_scale
                qy = t_py + ((plate_y - cy) * sy_img) * t_scale
                xs.append(qx)
                ys.append(qy)
            px0 = max(0, min(panel_size - 1, int(round(min(xs)))))
            py0 = max(0, min(panel_size - 1, int(round(min(ys)))))
            px1 = max(px0 + 1, min(panel_size - 1, int(round(max(xs)))))
            py1 = max(py0 + 1, min(panel_size - 1, int(round(max(ys)))))
            return px0, py0, px1, py1

    # Fallback: map em [0, 1000] into render's letterboxed region
    r_px = render_meta["pad_x"]
    r_py = render_meta["pad_y"]
    r_nw = render_meta["nw"]
    r_nh = render_meta["nh"]
    px0 = max(0, min(panel_size - 1, int(round(r_px + (x0 / 1000.0) * r_nw))))
    py0 = max(0, min(panel_size - 1, int(round(r_py + (y0 / 1000.0) * r_nh))))
    px1 = max(px0 + 1, min(panel_size - 1, int(round(r_px + (x1 / 1000.0) * r_nw))))
    py1 = max(py0 + 1, min(panel_size - 1, int(round(r_py + (y1 / 1000.0) * r_nh))))
    return px0, py0, px1, py1


def _otsu_threshold(arr: np.ndarray) -> float:
    u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8, copy=False) if arr.dtype != np.uint8 else arr
    hist = np.bincount(u8.ravel(), minlength=256).astype(np.float64)
    total = float(hist.sum())
    if total <= 0.0:
        return 128.0
    bins = np.arange(256, dtype=np.float64)
    w_b = np.cumsum(hist)
    w_f = total - w_b
    sum_b = np.cumsum(hist * bins)
    sum_all = float(sum_b[-1])
    valid = (w_b > 0.0) & (w_f > 0.0)
    if not np.any(valid):
        return 128.0
    m_b = np.divide(sum_b, w_b, out=np.zeros_like(sum_b), where=valid)
    m_f = np.divide(sum_all - sum_b, w_f, out=np.zeros_like(sum_b), where=valid)
    var_between = np.where(valid, w_b * w_f * (m_b - m_f) ** 2, -1.0)
    return float(int(np.argmax(var_between)))


def _ink_mask(img: Image.Image, threshold: int = 180) -> np.ndarray:
    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    # Auto-handle dark-ground white-character stone rubbings
    if float(np.median(gray)) < 110.0:
        otsu = _otsu_threshold(gray)
        return gray > max(otsu, float(np.median(gray)) + 45.0)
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
    with Image.open(plate_image) as _im:
        img = _im.convert("L")
    orig_w, orig_h = img.size
    if orig_w <= 0 or orig_h <= 0:
        return []

    # Work at <= 1024px long edge for speed, then map coordinates back to original plate pixels.
    work_scale = min(1.0, 1024.0 / float(max(orig_w, orig_h)))
    ww = max(1, int(round(orig_w * work_scale)))
    wh = max(1, int(round(orig_h * work_scale)))
    work = img.resize((ww, wh), Image.Resampling.BILINEAR) if work_scale < 1.0 else img
    arr = np.asarray(work, dtype=np.float32)

    # Detect ink polarity automatically using Otsu + median margin (handles noisy stone rubbings).
    median_val = float(np.median(arr))
    otsu = _otsu_threshold(arr)
    if median_val < 110.0:
        thr = min(225.0, max(otsu, median_val + 55.0))
        ink = arr > thr
    else:
        thr = max(30.0, min(otsu, median_val - 45.0))
        ink = arr < thr

    if not np.any(ink):
        return []

    # Remove isolated stone speckles / dust before grouping strokes.
    cleaned = binary_opening(ink, structure=np.ones((3, 3), dtype=bool))
    if np.any(cleaned):
        ink = cleaned

    # Mild morphological dilation groups nearby strokes of the same glyph without bridging columns.
    dil_radius = max(2, int(round(min(ww, wh) * 0.008)))
    struct = np.ones((2 * dil_radius + 1, 2 * dil_radius + 1), dtype=bool)
    grouped = binary_dilation(ink, structure=struct)
    labeled, num_features = label(grouped)
    if num_features == 0:
        return []

    min_dim = max(12.0, min(ww, wh) * max(min_box_ratio, 0.025))
    min_ink_px = max(25, int(ww * wh * 0.00025))
    work_boxes: list[tuple[int, int, int, int]] = []
    comp_areas = np.bincount(labeled.ravel())[1:]
    slices = find_objects(labeled)
    for comp_id, sl in enumerate(slices, start=1):
        if sl is None or int(comp_areas[comp_id - 1]) < 16:
            continue
        y_sl, x_sl = sl
        x0, x1 = int(x_sl.start), int(x_sl.stop)
        y0, y1 = int(y_sl.start), int(y_sl.stop)
        bw, bh = x1 - x0, y1 - y0
        if bw < min_dim and bh < min_dim:
            continue
        if int(ink[y0:y1, x0:x1].sum()) < min_ink_px:
            continue
        work_boxes.append((x0, y0, x1, y1))

    if not work_boxes:
        return []

    # Merge nearby radical fragments that belong to the same character cell (small horizontal/vertical gap)
    # without merging across full column or row gutters.
    med_h = float(np.median([b[3] - b[1] for b in work_boxes]))
    med_w = float(np.median([b[2] - b[0] for b in work_boxes]))
    char_span = max(med_h, med_w)

    # Split vertically merged multi-character boxes along horizontal ink projection valleys.
    split_boxes: list[tuple[int, int, int, int]] = []
    for (x0, y0, x1, y1) in work_boxes:
        bh = y1 - y0
        bw = x1 - x0
        if bh > max(char_span * 1.65, bw * 1.65):
            n_parts = max(2, int(round(bh / max(1.0, bw))))
            row_proj = ink[y0:y1, x0:x1].sum(axis=1)
            cuts = [0]
            for k in range(1, n_parts):
                ideal = int(round(k * bh / n_parts))
                win = max(4, int(bh / (n_parts * 3)))
                lo = max(cuts[-1] + 4, ideal - win)
                hi = min(bh - 4, ideal + win)
                if lo < hi:
                    local_min = lo + int(np.argmin(row_proj[lo:hi]))
                    cuts.append(local_min)
            cuts.append(bh)
            for a, b_cut in zip(cuts[:-1], cuts[1:]):
                sub = ink[y0 + a : y0 + b_cut, x0:x1]
                sys_i, sxs_i = np.where(sub)
                if sys_i.size >= min_ink_px // 2:
                    split_boxes.append(
                        (
                            x0 + int(sxs_i.min()),
                            y0 + a + int(sys_i.min()),
                            x0 + int(sxs_i.max()) + 1,
                            y0 + a + int(sys_i.max()) + 1,
                        )
                    )
        else:
            split_boxes.append((x0, y0, x1, y1))

    # Merge overlapping or contained radical fragments (e.g., left radical '亻'/'氵' overlapping right body)
    # when the union stays within a plausible single-character bounding span.
    merged_work: list[tuple[int, int, int, int]] = []
    for box in sorted(split_boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
        bx0, by0, bx1, by1 = box
        ba = max(1, (bx1 - bx0) * (by1 - by0))
        absorbed = False
        for idx, (mx0, my0, mx1, my1) in enumerate(merged_work):
            ix0, iy0 = max(bx0, mx0), max(by0, my0)
            ix1, iy1 = min(bx1, mx1), min(by1, my1)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            y_overlap = max(0, iy1 - iy0) / float(max(1, min(by1 - by0, my1 - my0)))
            x_gap = max(0, max(bx0, mx0) - min(bx1, mx1))
            ux0, uy0, ux1, uy1 = min(bx0, mx0), min(by0, my0), max(bx1, mx1), max(by1, my1)
            # Absorb if contained/overlapping OR narrow left/right radical closely adjacent on same row
            if (inter / float(ba) >= 0.15) or (
                y_overlap >= 0.55 and x_gap <= char_span * 0.12 and (ux1 - ux0) <= char_span * 1.45
            ):
                if (ux1 - ux0) <= char_span * 1.55 and (uy1 - uy0) <= char_span * 1.55:
                    merged_work[idx] = (ux0, uy0, ux1, uy1)
                    absorbed = True
                    break
        if not absorbed:
            merged_work.append(box)

    raw_boxes: list[tuple[int, int, int, int]] = []
    for (x0, y0, x1, y1) in merged_work:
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
    yanshi_hotspots: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministically generate 4-up Fit Critic evidence panel + hotspot zooms."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target, target_meta = _normalize_square_with_meta(target_path, size=panel_size)
    render, render_meta = _normalize_square_with_meta(render_path, size=panel_size)
    diff_img, diff_map = _make_diff_image(target, render)
    hotspot_boxes_px: list[list[int]] = []
    if yanshi_hotspots:
        hdraw = ImageDraw.Draw(diff_img)
        for h_item in yanshi_hotspots[:6]:
            if not isinstance(h_item, dict):
                continue
            hb = h_item.get("bbox_em")
            if isinstance(hb, list) and len(hb) == 4:
                hx0, hy0, hx1, hy1 = _em_bbox_to_panel_px(hb, ir_doc, target_meta, render_meta, panel_size)
                hotspot_boxes_px.append([hx0, hy0, hx1, hy1])
                hdraw.rectangle([hx0, hy0, hx1, hy1], outline=(235, 130, 0), width=3)
                if h_item.get("score") is not None:
                    hdraw.text((hx0 + 4, max(2, hy0 - 12)), f"H:{float(h_item['score']):.2f}", fill=(200, 90, 0))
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
        "hotspot_boxes_px": hotspot_boxes_px,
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
    draw.text((12, 10), f"BLIND RANK | char={char} | script={script} | candidates={n_cand}", fill=(20, 20, 20), font=_get_cjk_font(14))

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
    with Image.open(plate_image) as _im:
        img = _im.convert("RGB")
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
