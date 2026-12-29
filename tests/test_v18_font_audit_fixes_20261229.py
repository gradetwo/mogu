"""Regression tests for v18 visual audit fixes (2026-12-29)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont

from mogu.config import load_config
from mogu.corpus.bridge import skeleton_row_to_glyph_ir
from mogu.font.builder import build_ttf_font
from mogu.stats.canonical_medians import (
    canonical_chamfer_distance,
    canonical_skeleton_strokes,
    canonical_simplified_traditional_distances,
)


def _cfg(tmp_path: Path):
    root = tmp_path / "os_v2"
    cfg_path = tmp_path / "mogu.toml"
    cfg_path.write_text(f'[paths]\nroot = "{root.as_posix()}"\n', encoding="utf-8")
    cfg = load_config(cfg_path)
    cfg.ensure_dirs()
    return cfg


def _shape_ir(ch: str, shape_ch: str, *, script: str = "kai") -> dict:
    ir, reason = skeleton_row_to_glyph_ir(
        {"char": ch, "source": "observed", "strokes": canonical_skeleton_strokes(shape_ch), "builder_version": "v18-test"},
        script=script,
    )
    assert reason is None and ir is not None
    ir["glyph_id"] = f"v18-test/{script}/{ch}/{shape_ch}"
    return ir


def _scale_strokes(strokes: list[dict], sx: float, sy: float) -> list[dict]:
    out = []
    for s in strokes:
        t = dict(s)
        c = []
        for x, y in s.get("centerline_mean_em") or []:
            c.append([x * sx, y * sy])
        t["centerline_mean_em"] = c
        out.append(t)
    return out


def test_canonical_distance_normalization_fixes_scale_and_narrow_forms():
    raw = canonical_skeleton_strokes("口")
    scaled = _scale_strokes(raw, 2.0, 2.0)
    # Raw coordinates are far apart once the observed glyph is scaled up...
    assert canonical_chamfer_distance("口", scaled) > 2.0
    # ...but translation+uniform-scale normalized distance is invariant.
    assert canonical_chamfer_distance("口", scaled, normalize=True) < 0.4
    # Aspect-preserving normalization keeps genuine scale differences meaningful.
    assert canonical_chamfer_distance("口", scaled, normalize=True, preserve_aspect=True) < 0.4

    # Narrow seal proportions must still be distinguishable from Traditional 愛.
    d_simp, d_trad = canonical_simplified_traditional_distances(
        "爱", _scale_strokes(canonical_skeleton_strokes("愛"), 0.52, 1.0), normalize=True, preserve_aspect=False
    )
    assert d_trad < d_simp and d_trad < 0.8


def test_canonical_fallback_is_fitted_to_em_and_small_glyphs_do_not_shrink(tmp_path):
    cfg = _cfg(tmp_path)
    bad = []
    for ch in "口雨九":
        ir, reason = skeleton_row_to_glyph_ir(
            {"char": ch, "source": "observed", "strokes": [{"centerline_mean_em": [[480, 500], [520, 500]], "width_mean_em": 35}],
             "builder_version": "v18-test"},
            script="kai",
        )
        assert reason is None and ir is not None
        ir["glyph_id"] = f"v18-test/{ch}/collapsed"
        bad.append(ir)
    res = build_ttf_font(
        cfg, master_id="fit_em", glyph_irs=bad, charset="口雨九", script="kai",
        build_id="b_fit_em", fallback_glyph_irs={},
    )
    assert res.failed_glyphs == []
    font = TTFont(str(res.ttf_path))
    cmap = font.getBestCmap()
    for ch in "口雨九":
        g = font["glyf"][cmap[ord(ch)]]
        w, h = g.xMax - g.xMin, g.yMax - g.yMin
        assert max(w, h) >= 760, (ch, w, h)
    font.close()


def test_bad_l1_skeletons_and_traditional_variants_fall_back_to_simplified_canonical(tmp_path):
    cfg = _cfg(tmp_path)
    bad_l1 = []
    for ch, wrong in (("九", "几"), ("丽", "秀"), ("出", "山"), ("国", "國"), ("军", "軍"), ("复", "復")):
        ir, reason = skeleton_row_to_glyph_ir(
            {"char": ch, "source": "observed", "strokes": canonical_skeleton_strokes(wrong), "builder_version": "v18-test"},
            script="kai",
        )
        assert reason is None and ir is not None
        if ch in "九丽出":
            ir["provenance"]["generated_from"] = "mogu_l1_category_skeleton"
        ir["glyph_id"] = f"v18-test/{ch}/{wrong}"
        bad_l1.append(ir)
    res = build_ttf_font(
        cfg, master_id="bad_l1", glyph_irs=bad_l1, charset="九丽出国军复", script="kai",
        build_id="b_bad_l1", fallback_glyph_irs={},
    )
    assert res.failed_glyphs == []
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    fb = {g["char"]: g for g in manifest["fallback_glyphs"]}
    for ch in "九丽出国军复":
        assert fb[ch]["fallback_source"] == "canonical_medians", (ch, fb.get(ch))
    st = manifest["candidate_guard_stats"]
    assert st["trad_downgraded"] >= 3
    assert st["canonical_structural_downgraded"] + st["canonical_incomplete_downgraded"] >= 2


def test_healthy_simplified_observed_is_not_ambiguity_downgraded(tmp_path):
    cfg = _cfg(tmp_path)
    res = build_ttf_font(
        cfg, master_id="healthy_simp", glyph_irs=[_shape_ir("国", "国")], charset="国", script="kai",
        build_id="b_simp_ok", fallback_glyph_irs={},
    )
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["candidate_guard_stats"]["trad_downgraded"] == 0
    assert not manifest["fallback_glyphs"]


def test_dense_vertical_stroke_cluster_is_rejected(tmp_path):
    cfg = _cfg(tmp_path)
    strokes = [
        {
            "centerline_mean_em": [[180 + i * 130, 100 + j * 80] for j in range(11)],
            "width_mean_em": 70,
        }
        for i in range(5)
    ]
    ir, reason = skeleton_row_to_glyph_ir(
        {"char": "流", "source": "observed", "strokes": strokes, "builder_version": "v18-test"},
        script="seal",
    )
    assert reason is None and ir is not None
    ir["glyph_id"] = "v18-test/seal/流/dense-vertical"
    res = build_ttf_font(
        cfg, master_id="dense_vertical", glyph_irs=[ir], charset="流", script="seal",
        build_id="b_dense", fallback_glyph_irs={},
    )
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    stats = manifest["candidate_guard_stats"]
    assert stats["vertical_cluster_downgraded"] >= 1, stats
    fb = {g["char"]: g for g in manifest["fallback_glyphs"]}
    assert fb["流"]["fallback_source"] == "canonical_medians"
