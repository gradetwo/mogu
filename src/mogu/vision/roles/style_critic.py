"""Stage 5 Visual Scaffolding, BatchStyleAuditor (4x4 grid), and StyleCritic closed-loop refinement.

Implements:
1. Visual scaffolding (`render_scaffolded_panel`): 9-grid / mi-grid + zhonggong box + optional
   component color coding so VLMs evaluate spatial balance without reading dense numeric labels.
2. Tiered Funnel Tier 2 (`run_batch_style_auditor`): packs up to 16 generated glyphs into a 4x4
   contact grid alongside 4 authentic reference glyphs so 1 VLM call audits 16 characters (~85% cost drop).
3. Tier 3 (`run_style_critic` + `translate_style_adjustment_to_request`): qualitative defect
   diagnosis (`style_adjustment_v1`) deterministically translated into `style_fit_request.json`
   hyperparameter updates for 1-round `yanshi-fit style-fit` re-solve.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from mogu.vision.provider import VLMProvider

STYLE_ADJUSTMENT_SCHEMA_VERSION = "style-adjustment/1.0"

_log = logging.getLogger(__name__)


def _safe_file_tag(raw: str, fallback: str = "glyph") -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(raw or "")).strip("._")
    if not clean:
        h = hashlib.sha256(str(raw or fallback).encode("utf-8", errors="replace")).hexdigest()[:8]
        return f"{fallback}_{h}"
    return clean[:48]


_COMPONENT_PALETTE = [
    (28, 92, 196),   # slot 0: cobalt blue
    (24, 140, 82),   # slot 1: jade green
    (206, 98, 22),   # slot 2: vermilion orange
    (138, 52, 168),  # slot 3: plum purple
]


def render_scaffolded_panel(
    render_path: Path,
    out_path: Path,
    *,
    ir_doc: dict[str, Any] | None = None,
    size: int = 384,
) -> Path:
    """Overlay light nine-grid, mi-grid, zhonggong frame, and optional component-colored strokes."""
    with Image.open(render_path) as _im:
        base = _im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    canvas = base.copy()
    draw = ImageDraw.Draw(canvas)

    # Light nine-grid & diagonals (mi-grid)
    grid_color = (212, 218, 226)
    diag_color = (228, 232, 238)
    for frac in (1 / 3, 2 / 3):
        pos = int(round(size * frac))
        draw.line([(pos, 0), (pos, size)], fill=grid_color, width=1)
        draw.line([(0, pos), (size, pos)], fill=grid_color, width=1)
    draw.line([(0, 0), (size, size)], fill=diag_color, width=1)
    draw.line([(size, 0), (0, size)], fill=diag_color, width=1)
    # Zhonggong inner box (25%..75%)
    z0, z1 = int(size * 0.25), int(size * 0.75)
    draw.rectangle([z0, z0, z1, z1], outline=(196, 206, 222), width=1)

    # Semantic component coloring overlay (replaces cluttered stroke indices on dense glyphs)
    if ir_doc and isinstance(ir_doc.get("strokes"), list):
        scale = size / 1000.0
        for st in ir_doc["strokes"]:
            pts = st.get("centerline_em") or []
            if len(pts) < 2:
                continue
            slot = int(st.get("component_slot", 0) or 0)
            color = _COMPONENT_PALETTE[slot % len(_COMPONENT_PALETTE)]
            xy = [(float(p[0]) * scale, float(p[1]) * scale) for p in pts if len(p) >= 2]
            if len(xy) >= 2:
                draw.line(xy, fill=color, width=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def build_batch_audit_grid(
    items: list[dict[str, Any]],
    ref_images: list[Path],
    out_path: Path,
    *,
    cell_px: int = 160,
) -> tuple[Path, dict[str, str]]:
    """Build a 4x4 audit grid (up to 16 glyphs) with a top row of up to 4 authentic references.

    Returns `(grid_png_path, coord_to_char_map)` where coords are `A1..D4`.
    """
    cols = 4
    rows = 4
    ref_h = cell_px + 28 if ref_images else 0
    pad = 12
    w = cols * (cell_px + pad) + pad
    h = ref_h + rows * (cell_px + 20 + pad) + pad
    sheet = Image.new("RGB", (w, h), (248, 247, 243))
    draw = ImageDraw.Draw(sheet)

    if ref_images:
        draw.text((pad, 4), "AUTHENTIC REFERENCES (STYLE TARGET)", fill=(120, 40, 30))
        for idx, rp in enumerate(ref_images[:4]):
            if not rp.exists():
                continue
            with Image.open(rp) as _im:
                im = _im.convert("RGB").resize((cell_px, cell_px), Image.Resampling.LANCZOS)
            x = pad + idx * (cell_px + pad)
            sheet.paste(im, (x, 22))
            draw.rectangle([x, 22, x + cell_px, 22 + cell_px], outline=(160, 60, 40), width=2)

    coord_map: dict[str, str] = {}
    row_labels = ("A", "B", "C", "D")
    for idx, item in enumerate(items[:16]):
        r, c = divmod(idx, 4)
        coord = f"{row_labels[r]}{c + 1}"
        ch = str(item.get("char") or "")
        coord_map[coord] = ch
        x = pad + c * (cell_px + pad)
        y = ref_h + pad + r * (cell_px + 20 + pad)
        img_p = Path(item["render_path"])
        if img_p.exists():
            with Image.open(img_p) as _im:
                im = _im.convert("RGB").resize((cell_px, cell_px), Image.Resampling.LANCZOS)
            sheet.paste(im, (x, y + 18))
        draw.rectangle([x, y + 18, x + cell_px, y + 18 + cell_px], outline=(180, 180, 180), width=1)
        draw.text((x + 4, y + 2), f"{coord} ({ch})", fill=(30, 30, 30))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path, coord_map


def run_batch_style_auditor(
    provider: VLMProvider,
    items: list[dict[str, Any]],
    ref_images: list[Path],
    out_dir: Path,
) -> dict[str, Any]:
    """Audit up to 16 generated glyphs in 1 VLM call via 4x4 grid, flagging only anomalous cells."""
    grid_path, coord_map = build_batch_audit_grid(items, ref_images, out_dir / "batch_audit_4x4.png")
    prompt = (
        "Compare the 4x4 generated calligraphy grid (cells A1..D4) against the top row of authentic "
        "reference glyphs. Return strict JSON: "
        '{"flagged_cells": ["B3", ...], "reasons": {"B3": "brief defect"}, "batch_pass": true/false}. '
        "Only flag cells with clear structural distortion, choked counters, wrong gravity center, or "
        "obvious style drift from the references."
    )
    if hasattr(provider, "complete_json"):
        vlm_resp = provider.complete_json(
            role="batch_style_auditor",
            prompt=prompt,
            prompt_version="batch_style_auditor_1.0",
            image_paths=[grid_path],
        )
    else:
        vlm_resp = provider.generate_json(prompt=prompt, images=[grid_path], role="batch_style_auditor")
    resp = vlm_resp.parsed_json if hasattr(vlm_resp, "parsed_json") else vlm_resp
    raw_flagged = resp.get("flagged_cells") if isinstance(resp, dict) else []
    flagged_coords = [str(c).upper() for c in (raw_flagged or []) if str(c).upper() in coord_map]
    flagged_chars = [coord_map[c] for c in flagged_coords]
    passed_chars = [ch for coord, ch in coord_map.items() if coord not in flagged_coords]
    return {
        "grid_path": str(grid_path),
        "coord_map": coord_map,
        "flagged_coords": flagged_coords,
        "flagged_chars": flagged_chars,
        "passed_chars": passed_chars,
        "reasons": resp.get("reasons") if isinstance(resp, dict) else {},
    }


def run_style_critic(
    provider: VLMProvider,
    *,
    char: str,
    render_path: Path,
    ref_images: list[Path],
    out_dir: Path,
    ir_doc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Diagnose an unseen style-transferred glyph and emit structured `style_adjustment_v1`."""
    scaffold_path = render_scaffolded_panel(render_path, out_dir / f"{_safe_file_tag(char)}_scaffold.png", ir_doc=ir_doc)
    prompt = (
        f"Inspect the scaffolded calligraphy glyph '{char}' (with 9-grid, zhonggong box, and component colors) "
        "against the authentic style references. Return strict JSON following style-adjustment/1.0:\n"
        "{\n"
        '  "schema_version": "style-adjustment/1.0",\n'
        '  "needs_adjustment": true/false,\n'
        '  "component_adjust": [{"slot": "left|right|top|bottom", "action": "move_closer|move_apart|scale_down|scale_up|raise_up|lower_down", "severity": "mild|strong"}],\n'
        '  "stroke_role_adjust": [{"target": "primary_heng|primary_shu|frame", "action": "extend_wings|shorten|increase_tilt|decrease_tilt|thicken|thin"}],\n'
        '  "organ_swap": [{"target": "entry|exit|final_hook", "action": "sharper_hook|softer_blunt_exit|stronger_entry"}],\n'
        '  "whitespace_fix": [{"region": "top_inner|center|bottom_inner", "action": "open_counter|tighten_zhonggong"}]\n'
        "}"
    )
    imgs = [scaffold_path] + [p for p in ref_images[:3] if p.exists()]
    if hasattr(provider, "complete_json"):
        vlm_resp = provider.complete_json(
            role="style_critic",
            prompt=prompt,
            prompt_version=STYLE_ADJUSTMENT_SCHEMA_VERSION,
            image_paths=imgs,
        )
    else:
        vlm_resp = provider.generate_json(prompt=prompt, images=imgs, role="style_critic")
    raw = vlm_resp.parsed_json if hasattr(vlm_resp, "parsed_json") else vlm_resp
    if not isinstance(raw, dict):
        raw = {}
    return {
        "schema_version": STYLE_ADJUSTMENT_SCHEMA_VERSION,
        "char": char,
        "needs_adjustment": bool(raw.get("needs_adjustment", False)),
        "component_adjust": list(raw.get("component_adjust") or []),
        "stroke_role_adjust": list(raw.get("stroke_role_adjust") or []),
        "organ_swap": list(raw.get("organ_swap") or []),
        "whitespace_fix": list(raw.get("whitespace_fix") or []),
    }


def translate_style_adjustment_to_request(
    adjustment: dict[str, Any],
    request_doc: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically translate `style_adjustment_v1` into `style_fit_request.json` overrides."""
    updated = copy.deepcopy(request_doc)
    weights = dict(updated.get("weights") or {})
    raw_ss = updated.get("style_strength")
    style_strength = float(raw_ss) if raw_ss is not None and not isinstance(raw_ss, bool) else 0.5
    sp = updated.get("style_pack") if isinstance(updated.get("style_pack"), dict) else None

    for ca in adjustment.get("component_adjust") or []:
        if not isinstance(ca, dict):
            continue
        action = str(ca.get("action") or "")
        sev = 1.0 if str(ca.get("severity") or "mild") == "strong" else 0.5
        if action == "move_closer":
            weights["interlock"] = round(float(weights.get("interlock", 0.08)) + 0.06 * sev, 4)
            if sp and isinstance(sp.get("zhonggong_ratio"), dict):
                sp["zhonggong_ratio"]["median"] = max(
                    0.32, float(sp["zhonggong_ratio"].get("median", 0.55)) - 0.05 * sev
                )
        elif action == "move_apart":
            weights["interlock"] = round(float(weights.get("interlock", 0.08)) + 0.04 * sev, 4)
            if sp and isinstance(sp.get("zhonggong_ratio"), dict):
                sp["zhonggong_ratio"]["median"] = min(
                    0.85, float(sp["zhonggong_ratio"].get("median", 0.55)) + 0.05 * sev
                )
        elif action in ("scale_down", "scale_up", "raise_up", "lower_down"):
            weights["layout"] = round(float(weights.get("layout", 0.25)) + 0.05 * sev, 4)
            updated.setdefault("component_adjust_hints", []).append(dict(ca))
        elif action:
            _log.debug("Unsupported component_adjust action: %s", action)

    for sra in adjustment.get("stroke_role_adjust") or []:
        if not isinstance(sra, dict):
            continue
        action = str(sra.get("action") or "")
        if action in ("extend_wings", "increase_tilt"):
            style_strength = min(1.35, style_strength + 0.15)
        elif action == "thin":
            mb = dict(updated.get("material_bounds") or {})
            cur_s = float(mb.get("size_scale", 1.0) if isinstance(mb.get("size_scale"), (int, float)) else 1.0)
            mb["size_scale"] = round(max(0.55, cur_s * 0.88), 3)
            updated["material_bounds"] = mb
        elif action == "thicken":
            mb = dict(updated.get("material_bounds") or {})
            cur_s = float(mb.get("size_scale", 1.0) if isinstance(mb.get("size_scale"), (int, float)) else 1.0)
            mb["size_scale"] = round(min(1.6, cur_s * 1.12), 3)
            updated["material_bounds"] = mb
        elif action in ("shorten", "decrease_tilt"):
            style_strength = max(0.0, style_strength - 0.12)
        elif action:
            _log.debug("Unsupported stroke_role_adjust action: %s", action)

    for os_item in adjustment.get("organ_swap") or []:
        if isinstance(os_item, dict) and os_item.get("action"):
            updated.setdefault("organ_swap_hints", []).append(dict(os_item))

    for wf in adjustment.get("whitespace_fix") or []:
        if not isinstance(wf, dict):
            continue
        action = str(wf.get("action") or "")
        if action == "open_counter":
            weights["whitespace"] = round(float(weights.get("whitespace", 0.06)) + 0.08, 4)
            mb = dict(updated.get("material_bounds") or {})
            cur_s = float(mb.get("size_scale", 1.0) if isinstance(mb.get("size_scale"), (int, float)) else 1.0)
            mb["size_scale"] = round(max(0.55, cur_s * 0.90), 3)
            updated["material_bounds"] = mb
        elif action == "tighten_zhonggong":
            weights["layout"] = round(float(weights.get("layout", 0.25)) + 0.08, 4)

    updated["style_strength"] = round(style_strength, 3)
    if weights:
        updated["weights"] = weights
    updated["seed"] = int(updated.get("seed", 2026)) + 17
    return updated
