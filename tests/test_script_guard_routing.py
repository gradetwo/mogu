"""Regression tests for script-aware guard routing, vertical-spike detection, and empty-dict fallback repair."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont

from mogu.config import load_config
from mogu.corpus.bridge import skeleton_row_to_glyph_ir
from mogu.font.builder import build_ttf_font, has_vertical_spike_tangle
from mogu.stats.canonical_medians import canonical_skeleton_strokes


def _cfg(tmp_path: Path):
    root = tmp_path / "os_v2"
    cfg_path = tmp_path / "mogu.toml"
    cfg_path.write_text(f'[paths]\nroot = "{root.as_posix()}"\n', encoding="utf-8")
    cfg = load_config(cfg_path)
    cfg.ensure_dirs()
    return cfg


def _shape_ir(
    ch: str,
    shape_ch: str,
    *,
    script: str = "kai",
    x_scale: float = 1.0,
) -> dict:
    raw_strokes = canonical_skeleton_strokes(shape_ch)
    if x_scale != 1.0:
        scaled = []
        for st in raw_strokes:
            st2 = dict(st)
            pts = st.get("centerline_mean_em") or []
            st2["centerline_mean_em"] = [[500.0 + (p[0] - 500.0) * x_scale, p[1]] for p in pts]
            scaled.append(st2)
        raw_strokes = scaled
    ir, reason = skeleton_row_to_glyph_ir(
        {
            "char": ch,
            "source": "observed",
            "strokes": raw_strokes,
            "builder_version": "script-guard-test",
        },
        script=script,
    )
    assert reason is None and ir is not None, (ch, reason)
    ir["glyph_id"] = f"script-guard-test/{script}/{ch}/{shape_ch}"
    return ir


def test_seal_and_cursive_apply_modern_simplified_guards(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MOGU_SCRIPT_FONTS_DIR", str(tmp_path / "missing_fonts"))
    cfg = _cfg(tmp_path)
    for sc in ("seal", "cursive"):
        # Authentic Traditional form (愛 under 爱) + tall-narrow small-seal proportions (x_scale=0.52).
        # Aspect-normalized shape comparison keeps authentic Simplified forms while
        # still rejecting a Traditional form under a Simplified codepoint.
        trad_narrow = _shape_ir("爱", "愛", script=sc, x_scale=0.52)
        # Collapsed one-bar corruption (皿 reduced to a single horizontal bar) must still be caught
        collapsed_bar, reason = skeleton_row_to_glyph_ir(
            {
                "char": "皿",
                "source": "observed",
                "strokes": [{"centerline_mean_em": [[100, 500], [900, 500]], "width_mean_em": 70}],
                "builder_version": "script-guard-test",
            },
            script=sc,
        )
        assert reason is None and collapsed_bar is not None
        collapsed_bar["glyph_id"] = f"script-guard-test/{sc}/皿/bar"

        res = build_ttf_font(
            cfg,
            master_id=f"guard_{sc}",
            glyph_irs=[trad_narrow, collapsed_bar],
            charset="爱皿",
            script=sc,
            build_id=f"b_{sc}_guard",
            fallback_glyph_irs={},
        )
        assert res.failed_glyphs == []
        manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
        stats = manifest["candidate_guard_stats"]
        # Seal is exempt from modern Simplified Kai trad/structural guards (Traditional
        # seal forms are legitimate); cursive now rejects Traditional forms under
        # Simplified codepoints while its structural/ink guards stay relaxed.
        assert stats["canonical_structural_downgraded"] == 0, (sc, stats)
        assert stats["canonical_incomplete_downgraded"] == 1, (sc, stats)
        fb_by_char = {g["char"]: g for g in manifest["fallback_glyphs"]}
        assert fb_by_char["皿"]["fallback_source"] == "canonical_medians"
        if sc == "seal":
            assert stats["trad_downgraded"] == 0, stats
            assert "爱" not in fb_by_char, fb_by_char
        else:
            assert stats["trad_downgraded"] == 1, stats
            assert fb_by_char["爱"]["fallback_source"] == "canonical_medians", fb_by_char


def test_vertical_spike_tangle_detector_and_builder_guard(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MOGU_SCRIPT_FONTS_DIR", str(tmp_path / "missing_fonts"))
    # 1) Clean dense vertical calligraphy (5 bold vertical strokes, width 4px) -> False
    clean = np.zeros((64, 64), dtype=np.uint8)
    for x in (10, 20, 30, 40, 50):
        clean[10:54, x : x + 4] = 1
    clean[12:16, 10:54] = 1
    clean[48:52, 10:54] = 1
    assert has_vertical_spike_tangle(clean) is False

    # 2) Corrupted comb/yarn-ball with dense 1px vertical spikes -> True
    tangle = np.zeros((64, 64), dtype=np.uint8)
    for x in range(10, 52, 3):
        tangle[8:56, x] = 1
    tangle[24:36, 18:42] = 1  # central blob like broken seal 固 / clerical 回
    assert has_vertical_spike_tangle(tangle) is True

    # 3) Builder downgrades a seal glyph whose stroke mask forms a vertical spike tangle
    cfg = _cfg(tmp_path)
    spike_strokes = [
        {"centerline_mean_em": [[140 + i * 65, 120], [140 + i * 65, 880]], "width_mean_em": 14}
        for i in range(11)
    ]
    spike_strokes.append({"centerline_mean_em": [[200, 500], [800, 500]], "width_mean_em": 55})
    spike_ir, reason = skeleton_row_to_glyph_ir(
        {
            "char": "固",
            "source": "observed",
            "strokes": spike_strokes,
            "builder_version": "script-guard-test",
        },
        script="seal",
    )
    assert reason is None and spike_ir is not None
    spike_ir["glyph_id"] = "script-guard-test/seal/固/spike"

    res = build_ttf_font(
        cfg,
        master_id="guard_spike",
        glyph_irs=[spike_ir],
        charset="固",
        script="seal",
        build_id="b_spike_guard",
        fallback_glyph_irs={},
    )
    assert res.failed_glyphs == []
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    stats = manifest["candidate_guard_stats"]
    assert stats["vertical_spike_downgraded"] >= 1, stats
    fb_by_char = {g["char"]: g for g in manifest["fallback_glyphs"]}
    assert fb_by_char["固"]["fallback_source"] == "canonical_medians"


def test_empty_fallback_dict_enables_canonical_repair_and_callers_pass_dict(tmp_path: Path) -> None:
    # Pipelines and CLI must pass dict (not `dict or None`) so pure-L1 builds keep canonical fallbacks enabled.
    repo_root = Path(__file__).resolve().parents[1]
    pipe_src = (repo_root / "src/mogu/orchestrator/pipelines.py").read_text(encoding="utf-8")
    cli_src = (repo_root / "src/mogu/cli.py").read_text(encoding="utf-8")
    assert "fallback_glyph_irs=skeleton_fallback_irs or None" not in pipe_src
    assert "fallback_glyph_irs=skeleton_fallback or None" not in cli_src

    cfg = _cfg(tmp_path)
    healthy = _shape_ir("永", "永", script="kai")
    trad_bad = _shape_ir("爱", "愛", script="kai")
    collapsed_bar, reason = skeleton_row_to_glyph_ir(
        {
            "char": "皿",
            "source": "observed",
            "strokes": [{"centerline_mean_em": [[100, 500], [900, 500]], "width_mean_em": 70}],
            "builder_version": "script-guard-test",
        },
        script="kai",
    )
    assert reason is None and collapsed_bar is not None
    collapsed_bar["glyph_id"] = "script-guard-test/kai/皿/bar"

    res = build_ttf_font(
        cfg,
        master_id="guard_empty_fb",
        glyph_irs=[healthy, trad_bad, collapsed_bar],
        charset="永爱皿",
        script="kai",
        build_id="b_empty_fb",
        fallback_glyph_irs={},
    )
    assert res.failed_glyphs == []
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    fb_by_char = {g["char"]: g for g in manifest["fallback_glyphs"]}
    assert "永" not in fb_by_char
    assert fb_by_char["爱"]["fallback_source"] == "canonical_medians"
    assert fb_by_char["皿"]["fallback_source"] == "canonical_medians"

    font = TTFont(str(res.ttf_path))
    cmap = font.getBestCmap() or {}
    g = font["glyf"][cmap[ord("皿")]]
    assert (g.yMax - g.yMin) > 250
    font.close()
