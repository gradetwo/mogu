"""Hanmo-compatible stroke recording codec, GlyphIR-to-recording synthesizer, and bare transparent ink extraction."""

from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from mogu.ir.canonical import atomic_write_json

RECORDING_VERSION = 1
STROKE_STRIDE = 7  # dt, x, y, force, altitude, azimuthX, azimuthY


def encode_stroke_samples(samples: Sequence[Sequence[float]] | np.ndarray) -> str:
    """Encode an (N, 7) sequence of [dt, x, y, force, altitude, azimuthX, azimuthY] to Base64 float32."""
    arr = np.asarray(samples, dtype="<f4")
    if arr.size == 0:
        return ""
    if arr.ndim != 2 or arr.shape[1] != STROKE_STRIDE:
        raise ValueError(f"Expected shape (N, {STROKE_STRIDE}), got {arr.shape}")
    return base64.b64encode(arr.tobytes()).decode("ascii")


def decode_stroke_samples(encoded: str) -> np.ndarray:
    """Decode a Base64 little-endian float32 stroke buffer into an (N, 7) float32 ndarray."""
    if not encoded:
        return np.zeros((0, STROKE_STRIDE), dtype=np.float32)
    raw = base64.b64decode(encoded.encode("ascii"), validate=True)
    item_bytes = STROKE_STRIDE * 4
    if len(raw) % item_bytes != 0:
        raise ValueError(
            f"Stroke buffer byte length {len(raw)} is not a multiple of {item_bytes}"
        )
    arr = np.frombuffer(raw, dtype="<f4").reshape(-1, STROKE_STRIDE)
    return arr.astype(np.float32, copy=True)


def encode_recording(
    strokes: Sequence[Sequence[Sequence[float]] | np.ndarray],
    *,
    canvas_width: float,
    canvas_height: float,
    brush_size: float = 24.0,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a version-1 Hanmo-compatible stroke recording payload."""
    if canvas_width <= 0 or canvas_height <= 0:
        raise ValueError("canvas_width and canvas_height must be positive")
    encoded_strokes: list[dict[str, Any]] = []
    for idx, stroke in enumerate(strokes):
        arr = np.asarray(stroke, dtype="<f4")
        if arr.size == 0:
            continue
        if arr.ndim != 2 or arr.shape[1] != STROKE_STRIDE:
            raise ValueError(f"Stroke {idx} must have shape (N, {STROKE_STRIDE}), got {arr.shape}")
        encoded_strokes.append(
            {
                "count": int(arr.shape[0]),
                "samples": base64.b64encode(arr.tobytes()).decode("ascii"),
            }
        )
    doc: dict[str, Any] = {
        "version": RECORDING_VERSION,
        "stride": STROKE_STRIDE,
        "canvas": {"width": float(canvas_width), "height": float(canvas_height)},
        "brushSize": float(brush_size),
        "strokes": encoded_strokes,
    }
    if metadata:
        doc["metadata"] = dict(metadata)
    return doc


def decode_recording(doc: dict[str, Any]) -> dict[str, Any]:
    """Validate and decode a version-1 stroke recording payload into numpy stroke arrays."""
    ver = doc.get("version")
    if ver != RECORDING_VERSION:
        raise ValueError(f"Unsupported recording version: {ver!r} (expected {RECORDING_VERSION})")
    stride = int(doc.get("stride", STROKE_STRIDE))
    if stride != STROKE_STRIDE:
        raise ValueError(f"Unsupported stroke stride: {stride} (expected {STROKE_STRIDE})")
    canvas = doc.get("canvas") or {}
    w = float(canvas.get("width", 0.0))
    h = float(canvas.get("height", 0.0))
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid canvas dimensions in recording: {canvas!r}")
    decoded_strokes: list[np.ndarray] = []
    for item in doc.get("strokes", []):
        buf = decode_stroke_samples(item.get("samples", ""))
        decoded_strokes.append(buf)
    return {
        "version": RECORDING_VERSION,
        "stride": STROKE_STRIDE,
        "canvas": {"width": w, "height": h},
        "brushSize": float(doc.get("brushSize", 24.0)),
        "strokes": decoded_strokes,
        "metadata": dict(doc.get("metadata", {})),
    }


def scale_recording(
    doc: dict[str, Any],
    target_width: float,
    target_height: float,
) -> dict[str, Any]:
    """Scale a recording to a new canvas resolution while preserving timing, force, and tilt."""
    if target_width <= 0 or target_height <= 0:
        raise ValueError("target_width and target_height must be positive")
    decoded = decode_recording(doc)
    src_w = decoded["canvas"]["width"]
    src_h = decoded["canvas"]["height"]
    sx = float(target_width) / src_w
    sy = float(target_height) / src_h
    s_brush = math.sqrt(sx * sy)

    scaled_strokes: list[np.ndarray] = []
    for arr in decoded["strokes"]:
        out = arr.copy()
        if out.shape[0] > 0:
            out[:, 1] *= sx
            out[:, 2] *= sy
        scaled_strokes.append(out)

    return encode_recording(
        scaled_strokes,
        canvas_width=target_width,
        canvas_height=target_height,
        brush_size=decoded["brushSize"] * s_brush,
        metadata=decoded.get("metadata") or None,
    )


def _extract_stroke_widths(stroke: dict[str, Any], n_pts: int) -> np.ndarray:
    w_left = stroke.get("width_left_em")
    w_right = stroke.get("width_right_em")
    if w_left is not None and w_right is not None:
        wl = np.asarray(w_left, dtype=np.float64)
        wr = np.asarray(w_right, dtype=np.float64)
        if wl.size == n_pts and wr.size == n_pts:
            return np.clip(wl + wr, 1e-4, None)
    widths = stroke.get("widths_em") or stroke.get("widths")
    if widths is not None:
        w = np.asarray(widths, dtype=np.float64)
        if w.size == n_pts:
            return np.clip(w, 1e-4, None)
    base_w = float(stroke.get("width_em", 0.08))
    return np.full(n_pts, max(base_w, 1e-4), dtype=np.float64)


def _extract_stroke_centerline(stroke: dict[str, Any]) -> np.ndarray:
    """Return an (N, 2) float64 centerline from polyline or cubic Bézier segments."""
    raw = stroke.get("centerline_em")
    if raw is None or (hasattr(raw, "__len__") and len(raw) == 0):
        raw = stroke.get("centerline")
    if raw is not None and (not hasattr(raw, "__len__") or len(raw) > 0):
        pts = np.asarray(raw, dtype=np.float64)
        if pts.ndim == 2 and pts.shape[0] >= 2 and pts.shape[1] >= 2:
            return pts[:, :2]

    bez = stroke.get("centerline_bezier")
    if not isinstance(bez, list) or not bez:
        return np.empty((0, 2), dtype=np.float64)

    chunks: list[np.ndarray] = []
    for seg in bez:
        if not isinstance(seg, dict):
            return np.empty((0, 2), dtype=np.float64)
        try:
            p0 = np.asarray(seg["p0"][:2], dtype=np.float64)
            c1 = np.asarray(seg["c1"][:2], dtype=np.float64)
            c2 = np.asarray(seg["c2"][:2], dtype=np.float64)
            p1 = np.asarray(seg["p1"][:2], dtype=np.float64)
        except Exception:
            return np.empty((0, 2), dtype=np.float64)
        if min(len(p0), len(c1), len(c2), len(p1)) < 2:
            return np.empty((0, 2), dtype=np.float64)
        approx_len = (
            math.hypot(float(c1[0] - p0[0]), float(c1[1] - p0[1]))
            + math.hypot(float(c2[0] - c1[0]), float(c2[1] - c1[1]))
            + math.hypot(float(p1[0] - c2[0]), float(p1[1] - c2[1]))
        )
        chord_step = 18.0 if approx_len > 2.5 else 0.025
        steps = max(4, min(64, int(math.ceil(approx_len / chord_step))))
        t = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)[:, None]
        mt = 1.0 - t
        q = (mt**3) * p0 + 3.0 * (mt**2) * t * c1 + 3.0 * mt * (t**2) * c2 + (t**3) * p1
        if chunks and math.hypot(float(q[0, 0] - chunks[-1][-1, 0]), float(q[0, 1] - chunks[-1][-1, 1])) < 1e-4:
            q = q[1:]
        if len(q) > 0:
            chunks.append(q)

    if not chunks:
        return np.empty((0, 2), dtype=np.float64)
    arr = np.concatenate(chunks, axis=0)
    if len(arr) >= 2:
        step_d = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
        keep = np.empty(len(arr), dtype=bool)
        keep[0] = True
        keep[1:] = step_d >= 1e-4
        arr = arr[keep]
    return arr if len(arr) >= 2 else np.empty((0, 2), dtype=np.float64)


def compute_corner_dwell_gauss(
    pts: np.ndarray,
    *,
    min_sigma: float = 6.0,
    sigma_ratio: float = 0.04,
    turn_threshold_deg: float = 55.0,
    hook_threshold_deg: float = 85.0,
) -> np.ndarray:
    """Return normalized corner-dwell weights (0..1) for each point of a polyline.

    Mirrors Hanmo's turning-corner Gaussian pressure dwell: turns above 55 deg get a
    proportional weight, turns above 85 deg (hooks) get full weight, with Gaussian decay
    by arc length around the corner. Shared by ink-recording synthesis and outline width
    conditioning so both consume the exact same corner geometry.
    """
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 3:
        return np.zeros(0, dtype=np.float64)
    seg_vecs = np.diff(arr[:, :2], axis=0)
    seg_lens = np.hypot(seg_vecs[:, 0], seg_vecs[:, 1])
    arc = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_arc = max(float(arc[-1]), 1e-3)
    corner_gauss = np.zeros(arr.shape[0], dtype=np.float64)
    sigma = max(total_arc * float(sigma_ratio), float(min_sigma))
    l0 = seg_lens[:-1]
    l1 = seg_lens[1:]
    valid = (l0 >= 1e-4) & (l1 >= 1e-4)
    if not np.any(valid):
        return corner_gauss
    dots = seg_vecs[:-1, 0] * seg_vecs[1:, 0] + seg_vecs[:-1, 1] * seg_vecs[1:, 1]
    denom = np.where(valid, l0 * l1, 1.0)
    cos_vals = np.clip(dots / denom, -1.0, 1.0)
    cos_thresh = math.cos(math.radians(turn_threshold_deg))
    hit_idxs = np.flatnonzero(valid & (cos_vals < cos_thresh))
    if hit_idxs.size == 0:
        return corner_gauss
    inv_2sig2 = -0.5 / (sigma * sigma)
    span = max(1e-6, hook_threshold_deg - turn_threshold_deg)
    for k in hit_idxs:
        turn_deg = math.degrees(math.acos(float(cos_vals[k])))
        if turn_deg > turn_threshold_deg:
            weight = 1.0 if turn_deg > hook_threshold_deg else (turn_deg - turn_threshold_deg) / span
            diff = arc - arc[int(k) + 1]
            g = weight * np.exp(inv_2sig2 * (diff * diff))
            np.maximum(corner_gauss, g, out=corner_gauss)
    return corner_gauss


def glyph_ir_to_ink_recording(
    ir_doc: dict[str, Any],
    *,
    canvas_size: float = 512.0,
    margin_ratio: float = 0.12,
    base_speed_px_s: float = 360.0,
    y_up: bool = True,
    jitter_seed: int | None = None,
    angle_jitter_deg: float = 1.6,
    scale_jitter: float = 0.03,
) -> dict[str, Any]:
    """Synthesize a Hanmo-compatible 7-float stroke recording from a Mogu GlyphIR document.

    Applies Hanmo's corner-angle Gaussian dwell + speed deceleration coupling:
    at turning corners (>55 deg 折 / >85 deg 钩), pressure increases by ``+0.2 * g``
    and travel speed decelerates by ``1 - 0.55 * g`` (producing natural pause-and-press).
    """
    raw_strokes = ir_doc.get("strokes") or []
    if not raw_strokes:
        return encode_recording(
            [],
            canvas_width=canvas_size,
            canvas_height=canvas_size,
            brush_size=canvas_size * 0.08,
            metadata={"char": ir_doc.get("char", ""), "glyph_id": ir_doc.get("glyph_id", "")},
        )

    # Detect whether coordinates are normalized [0, 1] or UPM [0, 1000]
    all_coords = []
    extracted_centerlines: list[np.ndarray] = []
    for st in raw_strokes:
        pts = _extract_stroke_centerline(st)
        extracted_centerlines.append(pts)
        if pts.shape[0] > 0:
            all_coords.append(pts)
    coord_scale = 1.0
    if all_coords:
        stacked = np.vstack(all_coords)
        if float(np.max(np.abs(stacked))) > 2.5:
            coord_scale = 1000.0

    # Optional deterministic per-character rhythm micro-jitter (±1.6 deg, 0.97-1.03 scale)
    rot_rad = 0.0
    scale_mul = 1.0
    if jitter_seed is not None:
        rng = np.random.default_rng(jitter_seed)
        rot_rad = math.radians(float(rng.uniform(-angle_jitter_deg, angle_jitter_deg)))
        scale_mul = float(rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter))
    cos_r = math.cos(rot_rad)
    sin_r = math.sin(rot_rad)

    inner = canvas_size * (1.0 - 2.0 * margin_ratio)
    pad = canvas_size * margin_ratio
    center = canvas_size * 0.5

    recorded_strokes: list[np.ndarray] = []
    max_width_px = canvas_size * 0.06

    for st, raw_pts in zip(raw_strokes, extracted_centerlines):
        if raw_pts.shape[0] < 2:
            continue
        pts = raw_pts / coord_scale
        n = pts.shape[0]
        widths = _extract_stroke_widths(st, n) / coord_scale
        w_max = max(float(np.max(widths)), 1e-4)
        max_width_px = max(max_width_px, w_max * inner)

        # Map normalized em-square into canvas coordinates with optional micro-jitter
        cx = pad + pts[:, 0] * inner
        cy = pad + ((1.0 - pts[:, 1]) if y_up else pts[:, 1]) * inner
        if jitter_seed is not None:
            dx_c = (cx - center) * scale_mul
            dy_c = (cy - center) * scale_mul
            cx = center + dx_c * cos_r - dy_c * sin_r
            cy = center + dx_c * sin_r + dy_c * cos_r

        # Compute cumulative arc length & turning angles for corner dwell coupling
        seg_vecs = np.diff(np.column_stack([cx, cy]), axis=0)
        seg_lens = np.hypot(seg_vecs[:, 0], seg_vecs[:, 1])
        corner_gauss = compute_corner_dwell_gauss(np.column_stack([cx, cy]))

        samples = np.zeros((n, STROKE_STRIDE), dtype=np.float32)
        for i in range(n):
            g = float(corner_gauss[i])
            # Base pressure from stroke width profile + corner Gaussian press boost
            p = float(np.clip(0.15 + 0.65 * (widths[i] / w_max) + 0.20 * g, 0.05, 1.0))
            speed_factor = max(0.25, 1.0 - 0.55 * g)
            if i == 0:
                dt = 0.0
                heading = seg_vecs[0] / max(seg_lens[0], 1e-4)
            else:
                dt = float(np.clip(seg_lens[i - 1] / (base_speed_px_s * speed_factor), 1.0 / 240.0, 1.0))
                heading = seg_vecs[i - 1] / max(seg_lens[i - 1], 1e-4)
            # Upright-to-slight-tilt calligraphic posture; steeper tilt slightly at heavy corners
            altitude = float(np.clip(1.38 - 0.18 * g, 0.75, 1.52))
            az_x = float(-heading[0])
            az_y = float(-heading[1])
            samples[i] = (dt, float(cx[i]), float(cy[i]), p, altitude, az_x, az_y)

        recorded_strokes.append(samples)

    return encode_recording(
        recorded_strokes,
        canvas_width=canvas_size,
        canvas_height=canvas_size,
        brush_size=max_width_px,
        metadata={
            "char": ir_doc.get("char", ""),
            "glyph_id": ir_doc.get("glyph_id", ""),
            "script": ir_doc.get("script", ""),
        },
    )


def save_ink_recording(path: Path | str, doc: dict[str, Any]) -> str:
    """Atomically write a recording JSON document to disk."""
    return atomic_write_json(Path(path), doc, indent=2)


def extract_bare_transparent_ink(
    image_rgb: np.ndarray,
    *,
    premultiplied: bool = False,
) -> np.ndarray:
    """Extract pure ink on transparent background from a white-paper RGB/RGBA image.

    Uses Hanmo's exact minimum-alpha Beer-Lambert inversion:
    ``a = 1 - min(r, g, b)``, ``premult = max(col - (1 - a), 0)``.
    Pure white paper becomes fully transparent (alpha=0); pure black ink becomes
    opaque black (alpha=255); vermilion seals retain saturated red with crisp alpha.
    """
    arr = np.asarray(image_rgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected (H, W, 3|4) image array, got {arr.shape}")

    rgb = arr[..., :3].astype(np.float32)
    if arr.dtype == np.uint8 or float(np.max(rgb)) > 1.0:
        rgb = rgb / 255.0
    rgb = np.clip(rgb, 0.0, 1.0)

    min_c = np.min(rgb, axis=2, keepdims=True)
    alpha = np.clip(1.0 - min_c, 0.0, 1.0)
    premult = np.clip(rgb - (1.0 - alpha), 0.0, 1.0)

    if premultiplied:
        out_rgb = premult
    else:
        safe_a = np.where(alpha > 1e-6, alpha, 1.0)
        out_rgb = np.where(alpha > 1e-6, np.clip(premult / safe_a, 0.0, 1.0), 0.0)

    rgba = np.concatenate([out_rgb, alpha], axis=2)
    return np.clip(np.round(rgba * 255.0), 0, 255).astype(np.uint8)
