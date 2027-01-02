"""Render multi-size, vertical, and full paginated overview specimen sheets from a compiled TTF for Font QA."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

DEFAULT_SIZES = (16, 24, 48, 96)


try:
    import cv2 as _cv2  # type: ignore
except Exception:  # noqa: BLE001
    _cv2 = None

try:
    from scipy import ndimage as _ndimage  # type: ignore
except Exception:  # noqa: BLE001
    _ndimage = None


def _cell_topology(
    sub: np.ndarray,
    ink_thresh: int = 200,
    *,
    ink_mask: np.ndarray | None = None,
) -> tuple[int, int]:
    """Return (ink_connected_components, enclosed_background_holes) for one glyph cell.

    Uses OpenCV when available with a lightweight scipy fallback; never raises.
    """
    ink = (sub < ink_thresh).astype(np.uint8) if ink_mask is None else ink_mask.view(np.uint8)
    if ink_mask is None and not ink.any():
        return 0, 0
    if _cv2 is not None:
        try:
            n_ink, _ = _cv2.connectedComponents(ink, connectivity=8)
            ink_comps = max(0, int(n_ink) - 1)
            if ink_comps == 0:
                return 0, 0
            bg = np.subtract(1, ink, dtype=np.uint8)
            n_bg, labels = _cv2.connectedComponents(bg, connectivity=4)
            if n_bg <= 1:
                return ink_comps, 0
            border = set(labels[0, :].tolist())
            border.update(labels[-1, :].tolist())
            border.update(labels[:, 0].tolist())
            border.update(labels[:, -1].tolist())
            holes = sum(1 for lab in range(1, int(n_bg)) if lab not in border)
            return ink_comps, int(holes)
        except Exception:  # noqa: BLE001
            pass
    if _ndimage is not None:
        try:
            _, n_ink = _ndimage.label(ink, structure=np.ones((3, 3), dtype=int))
            ink_comps = max(0, int(n_ink))
            if ink_comps == 0:
                return 0, 0
            bg = 1 - ink
            bg_lab, n_bg = _ndimage.label(bg)
            if n_bg <= 0:
                return ink_comps, 0
            border = set(bg_lab[0, :].tolist())
            border.update(bg_lab[-1, :].tolist())
            border.update(bg_lab[:, 0].tolist())
            border.update(bg_lab[:, -1].tolist())
            holes = sum(1 for lab in range(1, int(n_bg) + 1) if lab not in border)
            return ink_comps, int(holes)
        except Exception:  # noqa: BLE001
            return 1, 0
    return 1, 0


def verify_ttf_raster_ink(
    ttf_path: Path,
    *,
    chars: list[str] | None = None,
    size: int = 64,
    max_check: int | None = None,
    glyph_irs: list[dict[str, Any]] | None = None,
    script: str | None = None,
    font: ImageFont.FreeTypeFont | None = None,
) -> dict[str, Any]:
    """Rasterize compiled TTF glyphs via FreeType and verify ink/structure QA.

    Checks blank glyphs, extreme ink coverage, fragmented ink, suspected internal-counter
    collapse on complex characters, and source-IR topology count mismatches.

    ``counter_collapse_suspected`` is script-aware: clerical and seal glyphs are
    legitimately denser and fill their bounding box, so a dense bbox alone is not
    evidence of a collapsed counter.  Those scripts additionally require high
    em-square ink coverage before flagging; otherwise dense seal/clerical glyphs
    trigger false structural failures and block their whole font release.
    """
    script_norm = str(script or "").strip().lower()
    dense_scripts = {"clerical", "seal"}
    min_counter_em = 0.50 if script_norm in dense_scripts else 0.0
    if chars is None:
        tt = TTFont(str(ttf_path))
        cmap = tt.getBestCmap() or {}
        chars = [chr(cp) for cp in sorted(cmap) if cp > 0x20 and not chr(cp).isspace()]
        tt.close()

    checked = chars if max_check is None else chars[:max_check]
    fnt = font if font is not None else ImageFont.truetype(str(ttf_path), size=size)
    blank_chars: list[str] = []
    ink_ratios: list[float] = []
    bbox_ink_ratios: list[float] = []
    structural_issues: dict[str, list[str]] = {}
    ir_by_char: dict[str, dict[str, Any]] = {}
    from mogu.font.builder import glyph_ir_is_better

    for _ir in glyph_irs or []:
        if isinstance(_ir, dict) and _ir.get("char"):
            ch_key = str(_ir["char"])
            prev = ir_by_char.get(ch_key)
            # Match build_ttf_font's quality-ranked duplicate precedence (never input order)
            if prev is None or glyph_ir_is_better(_ir, prev):
                ir_by_char[ch_key] = _ir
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
            ink_mask = sub < 200
            ink_px = int(np.count_nonzero(ink_mask))
            ink_ratio = ink_px / cell_area
            ink_ratios.append(ink_ratio)
            issues: list[str] = []
            if ink_px == 0:
                blank_chars.append(ch)
                issues.append("blank")
            else:
                row_has = np.flatnonzero(ink_mask.any(axis=1))
                col_has = np.flatnonzero(ink_mask.any(axis=0))
                r0, r1 = int(row_has[0]), int(row_has[-1])
                c0, c1 = int(col_has[0]), int(col_has[-1])
                bbox_h = r1 - r0 + 1
                bbox_w = c1 - c0 + 1
                r_lo = r0 - 1 if r0 > 0 else 0
                r_hi = r1 + 2 if r1 + 1 < cell else cell
                c_lo = c0 - 1 if c0 > 0 else 0
                c_hi = c1 + 2 if c1 + 1 < cell else cell
                crop_mask = np.ascontiguousarray(ink_mask[r_lo:r_hi, c_lo:c_hi])
                ink_comps, holes = _cell_topology(sub[r_lo:r_hi, c_lo:c_hi], ink_mask=crop_mask)
                bbox_area = max(1, bbox_h * bbox_w)
                bbox_ink_ratio = ink_px / float(bbox_area)
                em_ink_ratio = ink_px / float(max(1, size * size))
                bbox_ink_ratios.append(bbox_ink_ratio)

                ir_doc = ir_by_char.get(ch) or {}
                n_strokes = len(ir_doc.get("strokes") or [])
                m = (ir_doc.get("quality") or {}).get("metrics") or ir_doc.get("metrics") or {}
                exp_n = m.get("expected_strokes")
                act_n = m.get("actual_strokes", n_strokes)
                ir_iwr = m.get("internal_white_ratio")
                if m.get("topology_count_ok") is False or (
                    isinstance(exp_n, (int, float)) and int(exp_n) > 0 and int(exp_n) != int(act_n)
                ):
                    issues.append("topology_count_mismatch")
                is_2d_body = bbox_h >= int(size * 0.35) and bbox_w >= int(size * 0.35)
                if em_ink_ratio > 0.52 or (is_2d_body and bbox_ink_ratio > 0.80):
                    issues.append("ink_density_extreme")
                if ink_comps > 18:
                    issues.append("fragmented_ink")
                if (n_strokes >= 4 or (isinstance(exp_n, (int, float)) and int(exp_n) >= 4)) and em_ink_ratio < 0.055:
                    issues.append("ultra_light_or_broken")
                # The stripe/grid detector was calibrated for full-resolution source
                # scans (~1024px).  At QA sheet resolution (64px) the bbox crop is only
                # ~50x50 px, where periodic FFT energy and tall-column runs become
                # unreliable and flag normal dense glyphs (e.g. clerical 岫/帷/曷).
                # Contour-level fence artifacts are guarded during font compilation
                # instead; keep this raster detector only for high-res QA renders.
                if size >= 128 and min(crop_mask.shape) >= 96:
                    try:
                        from mogu.corpus.stage0_repair import detect_stripe_or_grid_artifact
                        if detect_stripe_or_grid_artifact(crop_mask).get("is_stripe_artifact"):
                            issues.append("stripe_grid_artifact")
                    except Exception:
                        pass
                counter_evidence = (
                    (n_strokes >= 8 and bbox_ink_ratio > 0.65)
                    or (bbox_area >= int(size * size * 0.20) and bbox_ink_ratio > 0.72 and (n_strokes == 0 or n_strokes >= 6))
                    or (isinstance(ir_iwr, (int, float)) and n_strokes >= 8 and float(ir_iwr) < 0.01 and bbox_ink_ratio > 0.58)
                )
                if (
                    holes == 0
                    and is_2d_body
                    and counter_evidence
                    and em_ink_ratio >= min_counter_em
                ):
                    issues.append("counter_collapse_suspected")
                if issues:
                    structural_issues[str(ch)] = issues

    structural_failed_chars = sorted(structural_issues)
    return {
        "checked_count": len(checked),
        "script": script_norm or None,
        "counter_collapse_min_em": min_counter_em,
        "blank_chars": blank_chars,
        "blank_count": len(blank_chars),
        "mean_ink_ratio": round(float(np.mean(ink_ratios)), 5) if ink_ratios else 0.0,
        "mean_bbox_ink_ratio": round(float(np.mean(bbox_ink_ratios)), 5) if bbox_ink_ratios else 0.0,
        "structural_issues": structural_issues,
        "structural_failed_chars": structural_failed_chars,
        "structural_failed_count": len(structural_failed_chars),
        "passed": len(blank_chars) == 0 and len(structural_failed_chars) == 0 and len(checked) > 0,
    }



def _extract_vert_char_map(tt: TTFont) -> tuple[dict[str, str], set[int]]:
    """Extract horizontal->vertical character mapping from GSUB `vert`/`vrt2` and cmap.

    Allows vertical QA specimen sheets to render true rotated/repositioned vertical
    punctuation forms deterministically even when Pillow is built without libraqm.
    """
    cmap = tt.getBestCmap() or {}
    gname_to_cp: dict[str, int] = {}
    for cp, gname in cmap.items():
        gname_to_cp.setdefault(gname, cp)

    vert_char_map: dict[str, str] = {}
    vert_alt_cps: set[int] = set()
    if "GSUB" not in tt:
        return vert_char_map, vert_alt_cps

    gsub = tt["GSUB"].table
    if not getattr(gsub, "FeatureList", None) or not getattr(gsub, "LookupList", None):
        return vert_char_map, vert_alt_cps

    vert_lookup_indices: set[int] = set()
    for fr in gsub.FeatureList.FeatureRecord:
        if fr.FeatureTag in ("vert", "vrt2"):
            vert_lookup_indices.update(fr.Feature.LookupListIndex)

    lookups = gsub.LookupList.Lookup
    for li in sorted(vert_lookup_indices):
        if 0 <= li < len(lookups):
            for st in lookups[li].SubTable:
                mapping = getattr(st, "mapping", None)
                if not isinstance(mapping, dict):
                    continue
                for src_gname, dst_gname in mapping.items():
                    if src_gname == dst_gname:
                        continue
                    src_cp = gname_to_cp.get(src_gname)
                    dst_cp = gname_to_cp.get(dst_gname)
                    if src_cp is not None and dst_cp is not None:
                        vert_char_map[chr(src_cp)] = chr(dst_cp)
                        vert_alt_cps.add(dst_cp)
    return vert_char_map, vert_alt_cps


def render_font_qa_sheets(
    ttf_path: Path,
    out_dir: Path,
    *,
    glyph_irs: list[dict[str, Any]] | None = None,
    script: str | None = None,
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    page_size: int = 100,
    max_specimen_chars: int = 200,
    max_overview_pages: int | None = None,
) -> dict[str, Any]:
    """Render multi-size horizontal, vertical, and full paginated glyph overview PNGs using FreeType."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tt = TTFont(str(ttf_path))
    cmap = tt.getBestCmap() or {}
    vert_char_map, vert_alt_cps = _extract_vert_char_map(tt)
    chars = [chr(cp) for cp in sorted(cmap) if cp > 0x20 and not chr(cp).isspace()]
    base_chars = [chr(cp) for cp in sorted(cmap) if cp > 0x20 and not chr(cp).isspace() and cp not in vert_alt_cps]
    tt.close()

    specimen_chars = base_chars[:max_specimen_chars] if base_chars else (chars[:max_specimen_chars] if chars else ["永"])

    # 1. Multi-size horizontal sheet (dynamic per-size wrapping so large glyphs never clip off-canvas)
    img_w = 1400
    per_size_lines: dict[int, list[str]] = {}
    for sz in sizes:
        max_cols = max(1, (img_w - 104) // max(1, sz))
        max_rows = 1 if sz >= 96 else (2 if sz >= 48 else 3)
        chunk = specimen_chars[: max_cols * max_rows]
        lines = ["".join(chunk[i : i + max_cols]) for i in range(0, len(chunk), max_cols)] or ["永"]
        per_size_lines[sz] = lines[:max_rows]
    total_h = 40 + sum((sz + 14) * len(per_size_lines[sz]) + 20 for sz in sizes)
    multi_h = Image.new("RGB", (img_w, max(520, total_h)), (252, 250, 245))
    draw = ImageDraw.Draw(multi_h)
    y = 20
    for sz in sizes:
        fnt = ImageFont.truetype(str(ttf_path), size=sz)
        draw.text((20, y), f"{sz}px:", fill=(90, 90, 90))
        for line in per_size_lines[sz]:
            draw.text((84, y), line, font=fnt, fill=(18, 18, 18))
            y += sz + 14
        y += 18
    multi_path = out_dir / "specimen_multisize.png"
    multi_h.save(multi_path)

    # 2. Vertical layout sheet (right-to-left columns; pitch informed by Stage 3 layout prior)
    layout_hints: dict[str, Any] = {}
    try:
        manifest_p = ttf_path.parent / "manifest.json"
        if manifest_p.exists():
            manifest_doc = json.loads(manifest_p.read_text(encoding="utf-8"))
            raw_hints = manifest_doc.get("morphology_layout_hints")
            if isinstance(raw_hints, dict):
                layout_hints = raw_hints
    except Exception:
        layout_hints = {}

    def _hint_float(key: str, default: float) -> float:
        raw = layout_hints.get(key, default)
        if isinstance(raw, bool):
            return default
        try:
            v = float(raw)
            return v if math.isfinite(v) and v > 0 else default
        except (TypeError, ValueError):
            return default

    def _hint_opt(key: str) -> float | None:
        raw = layout_hints.get(key)
        if raw is None or isinstance(raw, bool):
            return None
        try:
            v = float(raw)
            return v if math.isfinite(v) and v >= 0 else None
        except (TypeError, ValueError):
            return None

    char_gap = _hint_float("char_gap_ratio", 0.23)
    line_pitch = _hint_float("line_pitch_ratio", 2.0)
    char_pitch = _hint_opt("char_pitch_ratio")
    col_sway = _hint_opt("line_axis_sway_norm")
    col_slope = _hint_opt("line_axis_slope_abs_deg")
    vert_font_px = 44
    # Optional extra Stage 2B hints: intra-column pitch, column sway and axis tilt
    # widen spacing slightly; absent hints keep the historical default geometry.
    pitch_adj = 0.06 * max(-0.4, min(1.2, (char_pitch if char_pitch is not None else 1.0) - 1.0))
    sway_adj = 0.10 * min(0.8, max(0.0, col_sway)) if col_sway is not None else 0.0
    slope_adj = 0.015 * min(20.0, max(0.0, col_slope)) if col_slope is not None else 0.0
    row_step = max(48, min(68, int(round(vert_font_px * (1.18 + 0.35 * char_gap + pitch_adj)))))
    col_step = max(56, min(88, int(round(vert_font_px * (0.95 + 0.25 * line_pitch + sway_adj + slope_adj)))))
    vert_chars = specimen_chars[:max_specimen_chars]
    rows_per_col = 12
    n_cols = max(8, (len(vert_chars) + rows_per_col - 1) // rows_per_col)
    vert_w = max(640, n_cols * col_step + 64)
    vert_h = rows_per_col * row_step + 64
    vert_img = Image.new("RGB", (vert_w, vert_h), (252, 250, 245))
    vdraw = ImageDraw.Draw(vert_img)
    vfnt = ImageFont.truetype(str(ttf_path), size=44)
    col_x = vert_w - (col_step + 12)
    row_y = 28
    for idx, ch in enumerate(vert_chars):
        draw_ch = vert_char_map.get(ch, ch)
        if draw_ch != ch:
            vdraw.text((col_x, row_y), draw_ch, font=vfnt, fill=(18, 18, 18))
        else:
            try:
                vdraw.text((col_x, row_y), ch, font=vfnt, fill=(18, 18, 18), features=["vert"])
            except (TypeError, KeyError, OSError):
                vdraw.text((col_x, row_y), ch, font=vfnt, fill=(18, 18, 18))
        row_y += row_step
        if (idx + 1) % rows_per_col == 0:
            row_y = 28
            col_x -= col_step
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

    raster_check = verify_ttf_raster_ink(
        ttf_path, chars=chars, glyph_irs=glyph_irs, script=script, font=ofnt
    )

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


def export_bare_transparent_png(
    image: Image.Image | Path | str,
    output_path: Path | str,
    *,
    premultiplied: bool = False,
) -> Path:
    """Export a white-paper specimen or glyph image as a bare transparent-background PNG.

    Uses Beer-Lambert minimum-alpha extraction so paper becomes alpha=0 while ink and
    vermilion seals preserve crisp edges and true color.
    """
    from .recording import extract_bare_transparent_ink

    if isinstance(image, (str, Path)):
        pil_img = Image.open(image).convert("RGB")
    else:
        pil_img = image.convert("RGB")

    rgba = extract_bare_transparent_ink(np.asarray(pil_img), premultiplied=premultiplied)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=out_path.parent, prefix=f".{out_path.name}.", suffix=".tmp"
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        Image.fromarray(rgba, mode="RGBA").save(tmp_path, format="PNG")
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return out_path
