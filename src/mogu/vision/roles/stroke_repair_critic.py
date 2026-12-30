"""Stage 1 Stroke Repair Critic: proposes constrained yanshi actions and reviews candidates."""
from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from mogu.vision.provider import VLMProvider

RUBRIC_PATH = Path(__file__).resolve().parent.parent / "rubrics" / "stroke_repair_critic_1.0.md"
PROMPT_VERSION = "stroke_repair_critic_1.0"
SCHEMA_VERSION = "agent-verdict/1.0"
_PALETTE = [(220, 40, 40), (30, 100, 220), (20, 150, 70), (200, 120, 20), (140, 50, 180), (0, 150, 160)]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _stroke_polyline(st: dict[str, Any]) -> list[tuple[float, float]]:
    pts = st.get("centerline_simplified")
    if not isinstance(pts, list) or len(pts) < 2:
        pts = st.get("body_samples")
    if not isinstance(pts, list) or len(pts) < 2:
        pts = []
        if st.get("entry_pt"):
            pts.append(st["entry_pt"])
        pts.extend(st.get("turn_pts") or [])
        if st.get("exit_pt"):
            pts.append(st["exit_pt"])
    out: list[tuple[float, float]] = []
    for p in pts:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            try:
                x, y = float(p[0]), float(p[1])
                if math.isfinite(x) and math.isfinite(y):
                    out.append((x, y))
            except (TypeError, ValueError):
                continue
    return out


def render_strokes(strokes: list[dict[str, Any]], size: int = 256, highlight: list[int] | None = None) -> Image.Image:
    img = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    coords = [p for st in strokes if isinstance(st, dict) for p in _stroke_polyline(st)]
    if not coords:
        return img
    xs = [p[0] for p in coords]
    ys = [p[1] for p in coords]
    minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
    span = max(1e-6, max(maxx - minx, maxy - miny))
    pad = size * 0.06
    scale = (size - 2 * pad) / span
    offx = (size - (maxx - minx) * scale) / 2.0 - minx * scale
    offy = (size - (maxy - miny) * scale) / 2.0 - miny * scale

    def tp(p: tuple[float, float]) -> tuple[float, float]:
        return (p[0] * scale + offx, p[1] * scale + offy)

    hl = set(int(i) for i in (highlight or []))
    for i, st in enumerate(strokes):
        if not isinstance(st, dict):
            continue
        poly = [tp(p) for p in _stroke_polyline(st)]
        if len(poly) < 2:
            continue
        color = (230, 20, 20) if i in hl else _PALETTE[i % len(_PALETTE)]
        w = 7 if i in hl else 4
        try:
            w_val = float(np.mean(st.get("width_samples_em") or [0.0] or [0.0]))
            if w_val > 0:
                w = max(2, min(10, int(round(w_val * scale))))
        except Exception:
            pass
        draw.line(poly, fill=color, width=w)
        sx, sy = poly[0]
        ex, ey = poly[-1]
        draw.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], outline=(0, 0, 0), width=1)
        draw.text((sx + 5, sy - 10), str(i), fill=(0, 0, 0))
    return img


def _letterbox(im: Image.Image, size: int = 256) -> Image.Image:
    rgb = im.convert("RGB")
    rgb.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(rgb, ((size - rgb.width) // 2, (size - rgb.height) // 2))
    return canvas


def build_stroke_panel(crop_path: Path, strokes: list[dict[str, Any]], out_dir: Path, tag: str, *, candidate_strokes: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    size = 320
    with Image.open(crop_path) as im:
        orig = _letterbox(im, size=size)
    cur = render_strokes(strokes, size=size)
    tiles = [("original", orig), ("current strokes", cur)]
    cand = None
    if candidate_strokes is not None:
        cand = render_strokes(candidate_strokes, size=size)
        tiles.append(("candidate strokes", cand))
        # overlay current strokes (blue) over candidate (red)
        ov = Image.new("RGB", (size, size), (255, 255, 255))
        ov_arr = np.asarray(ov).copy()
        cur_arr = np.asarray(cur)
        cand_arr = np.asarray(cand)
        ov_arr[(cur_arr < 250).any(axis=2)] = (30, 110, 230)
        cand_mask = (cand_arr < 250).any(axis=2)
        ov_arr[cand_mask] = (0.55 * ov_arr[cand_mask] + 0.45 * np.array([230, 30, 30])).astype(np.uint8)
        tiles.append(("overlay (blue=current red=candidate)", Image.fromarray(ov_arr)))
    panel = Image.new("RGB", (size * len(tiles), size + 20), (255, 255, 255))
    draw = ImageDraw.Draw(panel)
    for i, (label, tile) in enumerate(tiles):
        panel.paste(tile, (i * size, 18))
        draw.text((i * size + 4, 2), label, fill=(0, 0, 0))
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"stroke_repair_{tag}.png"
    panel.save(p)
    return {"panel_path": str(p), "panel_sha256": _sha256(p)}


def _normalize_verdict(raw: Any) -> dict[str, Any]:
    v = dict(raw) if isinstance(raw, dict) else {}
    verdict = str(v.get("verdict") or "").strip().lower()
    if verdict not in ("refine", "accept", "reject"):
        verdict = "refine"
    defects = []
    for d in v.get("defects") or []:
        if not isinstance(d, dict):
            continue
        hint = d.get("param_hint")
        item = {
            "stroke_id": d.get("stroke_id", d.get("stroke_index", -1)),
            "kind": str(d.get("kind") or "unspecified")[:60],
            "bbox_em": d.get("bbox_em") if isinstance(d.get("bbox_em"), list) else None,
        }
        if isinstance(hint, dict):
            item["param_hint"] = hint
        defects.append(item)
    topo = [dict(a) for a in (v.get("topology_actions") or []) if isinstance(a, dict) and a.get("action")]
    return {
        "schema_version": SCHEMA_VERSION,
        "verdict_id": str(v.get("verdict_id") or f"sr_{uuid.uuid4().hex[:12]}"),
        "role": "stroke_repair_critic",
        "verdict": verdict,
        "confidence": max(0.0, min(1.0, float(v.get("confidence") or 0.0) if isinstance(v.get("confidence"), (int, float)) else 0.0)),
        "defects": defects,
        "topology_actions": topo,
        "reason": str(v.get("reason") or "")[:300],
    }


def _compact_strokes(strokes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for i, st in enumerate(strokes or []):
        if not isinstance(st, dict):
            continue
        poly = _stroke_polyline(st)
        out.append({
            "stroke_id": i,
            "stroke_class": st.get("stroke_class"),
            "entry_pt": st.get("entry_pt"),
            "exit_pt": st.get("exit_pt"),
            "point_count": len(poly),
            "centerline_simplified": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in poly[:12]],
        })
    return out


def run_stroke_repair_critic(
    provider: VLMProvider,
    *,
    crop_path: Path,
    strokes: list[dict[str, Any]],
    char: str,
    script: str | None,
    mode: str,
    out_dir: Path,
    glyph_id: str,
    candidate_strokes: list[dict[str, Any]] | None = None,
    metrics_before: dict[str, Any] | None = None,
    metrics_after: dict[str, Any] | None = None,
    round_num: int = 1,
) -> dict[str, Any]:
    rubric_text = RUBRIC_PATH.read_text(encoding="utf-8")
    rubric_hash = hashlib.sha256(rubric_text.encode("utf-8")).hexdigest()[:16]
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{glyph_id}_{mode}_r{round_num}")[:64]
    panel = build_stroke_panel(crop_path, strokes, out_dir, tag, candidate_strokes=candidate_strokes)
    context = {
        "glyph_id": glyph_id, "char": char, "script": script or "unknown", "mode": mode,
        "round": int(round_num), "stroke_count": len(strokes),
        "current_strokes": _compact_strokes(strokes),
        "candidate_strokes": _compact_strokes(candidate_strokes) if candidate_strokes is not None else None,
        "metrics_before": metrics_before or {}, "metrics_after": metrics_after or {},
        "known_stroke_ids": list(range(len(strokes))),
    }
    prompt = f"{rubric_text}\n\n## Task Context\n```json\n{json.dumps(context, ensure_ascii=False)}\n```\n"
    resp = provider.complete_json(
        role="stroke_repair_critic", prompt=prompt, prompt_version=PROMPT_VERSION,
        image_paths=[Path(panel["panel_path"])],
        extra_context={"glyph_id": glyph_id, "mode": mode, "round": round_num, "rubric_hash": rubric_hash},
    )
    verdict = _normalize_verdict(resp.parsed_json)
    verdict["task"] = {"glyph_id": glyph_id, "round": int(round_num), "script": script or "", "text": char, "mode": mode}
    verdict["inputs"] = {
        "panel_path": panel["panel_path"], "panel_sha256": panel["panel_sha256"],
        "prompt_version": PROMPT_VERSION, "rubric_hash": rubric_hash,
        "model": resp.model, "provider": resp.provider, "cache_hit": bool(resp.cache_hit),
    }
    return verdict
