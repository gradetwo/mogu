"""Tests for Hanmo-compatible stroke recordings, GlyphIR corner-dwell synthesis, and bare ink PNG export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from mogu.font import (
    RECORDING_VERSION,
    STROKE_STRIDE,
    decode_recording,
    encode_recording,
    export_bare_transparent_png,
    extract_bare_transparent_ink,
    glyph_ir_to_ink_recording,
    save_ink_recording,
    scale_recording,
)


def test_recording_encode_decode_roundtrip_and_scale(tmp_path: Path) -> None:
    s0 = np.array(
        [
            [0.0, 100.0, 120.0, 0.30, 1.40, 0.0, 1.0],
            [0.016, 140.0, 120.0, 0.72, 1.32, -1.0, 0.0],
            [0.018, 180.0, 125.0, 0.55, 1.28, -0.98, -0.15],
        ],
        dtype=np.float32,
    )
    doc = encode_recording(
        [s0],
        canvas_width=512.0,
        canvas_height=512.0,
        brush_size=28.0,
        metadata={"char": "永"},
    )
    assert doc["version"] == RECORDING_VERSION
    assert doc["stride"] == STROKE_STRIDE

    out_path = tmp_path / "yong.recording.json"
    save_ink_recording(out_path, doc)
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    dec = decode_recording(loaded)
    assert len(dec["strokes"]) == 1
    np.testing.assert_allclose(dec["strokes"][0], s0, atol=1e-6)
    assert dec["metadata"]["char"] == "永"

    # Cross-resolution scaling (512 -> 1024x2048) preserves timing/force/tilt and scales x/y/brushSize
    scaled = scale_recording(doc, 1024.0, 2048.0)
    dec_s = decode_recording(scaled)
    arr_s = dec_s["strokes"][0]
    np.testing.assert_allclose(arr_s[:, 0], s0[:, 0], atol=1e-6)  # dt unchanged
    np.testing.assert_allclose(arr_s[:, 1], s0[:, 1] * 2.0, atol=1e-5)  # x * 2
    np.testing.assert_allclose(arr_s[:, 2], s0[:, 2] * 4.0, atol=1e-5)  # y * 4
    np.testing.assert_allclose(arr_s[:, 3:], s0[:, 3:], atol=1e-6)  # force/tilt/az unchanged
    assert abs(dec_s["brushSize"] - 28.0 * np.sqrt(8.0)) < 1e-4


def test_glyph_ir_to_ink_recording_corner_dwell_and_micro_jitter() -> None:
    # Construct an L-shaped 折 stroke with a sharp 90-degree turning corner in the middle
    pts = [
        [0.15, 0.75],
        [0.35, 0.75],
        [0.55, 0.75],
        [0.75, 0.75],  # 90-degree corner (index 3)
        [0.75, 0.55],
        [0.75, 0.35],
        [0.75, 0.15],
    ]
    ir_doc = {
        "char": "乙",
        "glyph_id": "test_yi",
        "script": "kai",
        "strokes": [
            {
                "centerline_em": pts,
                "widths_em": [0.06] * len(pts),
            }
        ],
    }

    rec = glyph_ir_to_ink_recording(ir_doc, canvas_size=512.0)
    dec = decode_recording(rec)
    arr = dec["strokes"][0]
    assert arr.shape == (len(pts), STROKE_STRIDE)

    # At the 90-degree corner (index 3), pressure must rise and dt must lengthen vs straight segment
    corner_p = float(arr[3, 3])
    straight_p = float(arr[1, 3])
    assert corner_p > straight_p + 0.10, f"expected corner press boost: {corner_p} vs {straight_p}"

    corner_dt = float(arr[3, 0])
    straight_dt = float(arr[1, 0])
    assert corner_dt > straight_dt * 1.4, f"expected corner deceleration: {corner_dt} vs {straight_dt}"

    # Deterministic per-char micro-jitter produces slight but bounded variation
    rec_j1 = glyph_ir_to_ink_recording(ir_doc, canvas_size=512.0, jitter_seed=42)
    rec_j2 = glyph_ir_to_ink_recording(ir_doc, canvas_size=512.0, jitter_seed=42)
    assert rec_j1 == rec_j2
    arr_j = decode_recording(rec_j1)["strokes"][0]
    assert not np.allclose(arr_j[:, 1:3], arr[:, 1:3])
    assert float(np.max(np.abs(arr_j[:, 1:3] - arr[:, 1:3]))) < 20.0


def test_bare_transparent_ink_extraction_and_png_export(tmp_path: Path) -> None:
    # 4-pixel test image: pure white paper, pure black sumi, 50% gray ink, vermilion seal
    img = np.array(
        [
            [[255, 255, 255], [0, 0, 0]],
            [[128, 128, 128], [217, 38, 26]],
        ],
        dtype=np.uint8,
    )
    rgba = extract_bare_transparent_ink(img, premultiplied=False)
    assert rgba.shape == (2, 2, 4)

    # Pure white -> fully transparent (alpha = 0)
    assert int(rgba[0, 0, 3]) == 0
    # Pure black -> opaque black (alpha = 255, rgb = 0)
    assert tuple(int(v) for v in rgba[0, 1]) == (0, 0, 0, 255)
    # 50% gray -> ~50% alpha, black ink
    assert 125 <= int(rgba[1, 0, 3]) <= 129
    assert int(rgba[1, 0, 0]) == 0
    # Vermilion seal (217, 38, 26) -> min=26 => alpha ~= 229, red channel stays saturated
    assert int(rgba[1, 1, 3]) == 229
    assert int(rgba[1, 1, 0]) >= 210
    assert int(rgba[1, 1, 2]) == 0

    # Roundtrip PNG export helper
    out_png = tmp_path / "bare_specimen.png"
    pil_in = Image.fromarray(img, mode="RGB")
    saved = export_bare_transparent_png(pil_in, out_png)
    assert saved == out_png and out_png.exists()
    reloaded = np.asarray(Image.open(out_png))
    assert reloaded.shape == (2, 2, 4)
    np.testing.assert_array_equal(reloaded, rgba)


def test_glyph_ir_to_ink_recording_supports_bezier_only_strokes() -> None:
    """GlyphIR strokes with only centerline_bezier (UPM 1000 scale) must synthesize cleanly."""
    ir_doc = {
        "char": "乙",
        "glyph_id": "test_bezier_only",
        "script": "kai",
        "strokes": [
            {
                "centerline_bezier": [
                    {"p0": [150.0, 750.0], "c1": [350.0, 750.0], "c2": [550.0, 750.0], "p1": [750.0, 750.0]},
                    {"p0": [750.0, 750.0], "c1": [750.0, 550.0], "c2": [750.0, 350.0], "p1": [750.0, 150.0]},
                ],
                "width_em": 60.0,
            }
        ],
    }
    rec = glyph_ir_to_ink_recording(ir_doc, canvas_size=512.0)
    dec = decode_recording(rec)
    assert len(dec["strokes"]) == 1
    arr = dec["strokes"][0]
    assert arr.shape[0] >= 10
    # Coordinates must stay inside the 512x512 canvas (UPM 1000 auto-detected)
    assert float(np.min(arr[:, 1:3])) >= 0.0
    assert float(np.max(arr[:, 1:3])) <= 512.0
    # Sharp 90-deg junction must still trigger corner pressure boost
    assert float(np.max(arr[:, 3])) > float(np.min(arr[:, 3])) + 0.10


def test_export_bare_transparent_png_concurrent_safe(tmp_path: Path) -> None:
    """Concurrent writes to the same bare PNG path must not collide on temp filenames."""
    from concurrent.futures import ThreadPoolExecutor

    img = Image.fromarray(
        np.full((16, 16, 3), 255, dtype=np.uint8),
        mode="RGB",
    )
    out_png = tmp_path / "shared_bare.png"

    def _write(_: int) -> Path:
        return export_bare_transparent_png(img, out_png)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_write, range(24)))

    assert all(p == out_png for p in results)
    assert out_png.exists()
    # No leftover temp files in directory
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []
