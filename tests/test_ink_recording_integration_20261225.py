"""Tests for wiring Hanmo ink recordings, corner-dwell weight bias, and bare ink export into font builds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mogu.font.outlines import glyph_ir_to_stroke_polygons, stroke_ir_to_polygon
from mogu.font.recording import compute_corner_dwell_gauss
from mogu.orchestrator.pipelines import _export_ink_artifacts


def test_corner_dwell_weights_peak_at_turn() -> None:
    pts = np.array(
        [[150, 750], [350, 750], [550, 750], [750, 750], [750, 550], [750, 350], [750, 150]],
        dtype=float,
    )
    g = compute_corner_dwell_gauss(pts, min_sigma=6.0)
    assert int(g.argmax()) == 3
    assert float(g[3]) == 1.0
    assert float(g[1]) < 1e-9


def test_corner_dwell_gain_widens_turn_without_touching_straight_stroke() -> None:
    pts = np.array([[150, 750], [350, 750], [550, 750], [750, 750], [750, 550], [750, 350], [750, 150]], dtype=float)
    corner = {"centerline_em": pts.tolist(), "widths_em": [60.0] * len(pts)}
    p0 = stroke_ir_to_polygon(corner, corner_dwell_gain=0.0)
    p1 = stroke_ir_to_polygon(corner, corner_dwell_gain=0.2)

    def area(poly: list[tuple[float, float]]) -> float:
        arr = np.asarray(poly)
        return float((arr[:, 0].max() - arr[:, 0].min()) * (arr[:, 1].max() - arr[:, 1].min()))

    assert p0 != p1
    assert area(p1) > area(p0)

    straight = {"centerline_em": [[100, 500], [500, 500], [900, 500]], "widths_em": [60.0, 60.0, 60.0]}
    assert stroke_ir_to_polygon(straight, corner_dwell_gain=0.0) == stroke_ir_to_polygon(straight, corner_dwell_gain=0.2)


def test_export_ink_artifacts_writes_recordings_and_manifest(tmp_path: Path) -> None:
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    manifest_path = build_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"build_id": "test"}), encoding="utf-8")
    ir = {
        "glyph_id": "test_yi",
        "char": "乙",
        "script": "kai",
        "strokes": [
            {
                "centerline_em": [[150, 750], [350, 750], [550, 750], [750, 750], [750, 550], [750, 350], [750, 150]],
                "widths_em": [60.0] * 7,
            }
        ],
    }
    out = _export_ink_artifacts(
        build_dir, manifest_path, [ir], {},
        export_recordings=True, export_bare_ink=False,
    )
    rec_meta = out["ink_recordings"]
    assert rec_meta["count"] == 1
    idx = json.loads((build_dir / rec_meta["index"]).read_text(encoding="utf-8"))
    assert idx["count"] == 1
    assert idx["items"][0]["char"] == "乙"
    assert (build_dir / idx["items"][0]["path"]).exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["ink_recordings"]["count"] == 1

def test_dense_glyph_density_guard_damps_corner_gain() -> None:
    from mogu.font.outlines import effective_corner_dwell_gain, estimate_glyph_ink_coverage

    sparse_ir = {
        "char": "二",
        "strokes": [
            {"centerline_em": [[200, 700], [500, 700], [800, 700]], "widths_em": [60, 60, 60]},
            {"centerline_em": [[200, 300], [500, 300], [800, 300]], "widths_em": [60, 60, 60]},
        ],
    }
    dense_ir = {
        "char": "粗",
        "strokes": [
            {"centerline_em": [[200 + 20 * i, 200], [220 + 20 * i, 500], [200 + 20 * i, 800]], "widths_em": [125, 125, 125]}
            for i in range(11)
        ],
    }
    assert estimate_glyph_ink_coverage(sparse_ir) < 0.3
    assert effective_corner_dwell_gain(sparse_ir, 0.2) == pytest.approx(0.2)
    assert estimate_glyph_ink_coverage(dense_ir) > 0.6
    assert effective_corner_dwell_gain(dense_ir, 0.2) < 0.1
