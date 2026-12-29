"""Regression tests for v20: L1 preserves calligraphy + all fallback tiers use style-transfer."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from fontTools.ttLib import TTFont

from mogu.config import MoguConfig, PathsConfig, YanshiConfig, load_config
from mogu.corpus.bridge import skeleton_row_to_glyph_ir
from mogu.font.builder import build_ttf_font
from mogu.orchestrator.pipelines import _apply_tiered_style_transfer_fill
from mogu.stats.canonical_medians import canonical_skeleton_strokes
from mogu.stats.category import should_replace_with_canonical


def _cfg(tmp_path: Path):
    root = tmp_path / "os_v2"
    cfg_path = tmp_path / "mogu.toml"
    cfg_path.write_text(f'[paths]\nroot = "{root.as_posix()}"\n', encoding="utf-8")
    cfg = load_config(cfg_path)
    cfg.ensure_dirs()
    return cfg


def test_l1_keeps_only_close_high_coverage_observed_and_rejects_low_coverage():
    # Reliable high-coverage medians that stay close to canonical topology keep
    # real calligraphy.
    assert should_replace_with_canonical(
        "observed", explicit_ok=False, count_diff=0, d64=1.2, aggregation_coverage=0.8
    ) is False
    assert should_replace_with_canonical(
        "mixed", explicit_ok=False, count_diff=1, d64=1.6, aggregation_coverage=0.65
    ) is False
    # Real-data visual check: kai 丰 (coverage 0.625, d64 2.93) and 亏 (coverage
    # 1.0, d64 3.40) were unrelated glyphs when the divergence gate was relaxed;
    # keep the conservative old divergence gate instead.
    assert should_replace_with_canonical(
        "observed", explicit_ok=False, count_diff=0, d64=2.63, aggregation_coverage=0.8
    ) is True
    assert should_replace_with_canonical(
        "observed", explicit_ok=False, count_diff=1, d64=3.31, aggregation_coverage=0.6
    ) is True
    assert should_replace_with_canonical(
        "observed", explicit_ok=False, count_diff=2, d64=1.6, aggregation_coverage=0.9
    ) is True
    # Low-coverage medians stitch mismatched strokes -> canonical fallback.
    assert should_replace_with_canonical(
        "observed", explicit_ok=False, count_diff=0, d64=1.0, aggregation_coverage=0.58
    ) is True
    assert should_replace_with_canonical(
        "observed", explicit_ok=False, count_diff=0, d64=2.63, aggregation_coverage=0.2
    ) is True
    # Single-observation records pass coverage=1.0 from the caller (no alignment
    # step), so a close near-canonical glyph is preserved.
    assert should_replace_with_canonical(
        "mixed", explicit_ok=False, count_diff=0, d64=1.0, aggregation_coverage=1.0
    ) is False
    assert should_replace_with_canonical(
        "mixed", explicit_ok=False, count_diff=0, d64=2.5, aggregation_coverage=1.0
    ) is True
    # Assembled canonical scaffolds still use canonical medians as structure.
    assert should_replace_with_canonical("assembled", explicit_ok=False, count_diff=0, d64=None) is True
    assert should_replace_with_canonical("assembled", explicit_ok=True, count_diff=0, d64=None) is False


def _bad_ir(ch: str, shape_ch: str, script: str = "kai") -> dict:
    ir, reason = skeleton_row_to_glyph_ir(
        {"char": ch, "source": "observed", "strokes": canonical_skeleton_strokes(shape_ch), "builder_version": "v20-test"},
        script=script,
    )
    assert reason is None and ir is not None
    ir["glyph_id"] = f"v20-test/{script}/{ch}/{shape_ch}"
    return ir


def test_builder_applies_style_transfer_to_selected_canonical_fallback(tmp_path: Path):
    cfg = _cfg(tmp_path)
    bad = [_bad_ir(ch, wrong) for ch, wrong in (("九", "几"), ("丽", "秀"), ("出", "山"))]
    calls: list[tuple[str, str]] = []

    def _fake_style_fn(ir_doc: dict, ch: str, tier: str) -> dict:
        calls.append((ch, tier))
        out = json.loads(json.dumps(ir_doc))
        out.setdefault("provenance", {})["test_style_fit"] = tier
        # Make the styled output visibly different from raw canonical fallback.
        for st in out.get("strokes", []):
            st["width_mean_em"] = float(st.get("width_mean_em") or 30.0) * 1.25
        return out

    res = build_ttf_font(
        cfg, master_id="styled_fallback", glyph_irs=bad, charset="九丽出", script="kai",
        build_id="b_styled_fb", fallback_glyph_irs={}, style_transfer_fn=_fake_style_fn,
    )
    assert res.failed_glyphs == []
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    stats = manifest.get("fallback_style_transfer_stats") or {}
    assert stats.get("tier4_canonical_styled", 0) == 3, stats
    assert stats.get("style_transfer_failed", 0) == 0, stats
    assert sorted(c for c, _t in calls) == sorted(["九", "丽", "出"])
    assert all(t == "tier4_canonical_stylefit" for _c, t in calls)
    for fg in manifest.get("fallback_glyphs", []):
        if fg.get("char") in "九丽出":
            assert fg.get("style_transfer_applied") is True
            assert fg.get("style_transfer_tier") == "tier4_canonical_stylefit"
    TTFont(str(res.ttf_path)).close()


def test_tiered_style_transfer_applies_to_borrowed_and_l1_skeleton(tmp_path: Path):
    cfg = MoguConfig(
        paths=PathsConfig(
            root=tmp_path, os_v2=tmp_path / "os_v2", runs=tmp_path / "runs",
            plates=tmp_path / "plates", legacy=tmp_path / "legacy",
        ),
        yanshi=YanshiConfig(fit_bin="yanshi-fit"),
    )
    cfg.ensure_dirs()
    glyph_irs = [
        {
            "char": "飞", "script": "running",
            "strokes": [{"kind": "pie", "centerline_em": [[200, 300], [500, 200], [800, 600]], "widths_em": [20, 28, 12]}],
            "provenance": {"borrowed_from_master": "m_peer"},
        },
        {
            "char": "口", "script": "running",
            "strokes": [{"kind": "shu", "centerline_em": [[260, 320], [260, 700]], "widths_em": [60, 60]}],
            "provenance": {"generated_from": "mogu_l1_category_skeleton", "skeleton_source": "observed"},
        },
    ]

    class _FakeRunner:
        def __init__(self, _cfg):
            self.calls = []

        def probe_capabilities(self):
            return {"style_fit": True}

        def style_fit(self, request: dict, run_dir: Path):
            self.calls.append(request)
            out = run_dir / "style-fit_out" / "cand_000"
            out.mkdir(parents=True, exist_ok=True)
            glyph = {
                "char": request["text"],
                "script": request["script"],
                "strokes": [{"kind": "heng", "centerline_em": [[250, 400], [750, 400]], "widths_em": [40, 40]}],
                "provenance": {},
            }
            (out / "ir.json").write_text(
                json.dumps({"glyphs": [glyph]}, ensure_ascii=False), encoding="utf-8"
            )
            return object()

    with patch("mogu.orchestrator.pipelines.YanshiFitRunner", _FakeRunner):
        counts = _apply_tiered_style_transfer_fill(
            cfg, master_id="m_test_running", script="running", glyph_irs=glyph_irs,
            style_pack={"input_fingerprint": "sp-test"}, style_transfer_enabled=True,
        )
    assert counts["tier2_borrowed_stylefit"] == 1
    assert counts["tier3_l1_stylefit"] == 1
    assert counts["style_transfer_applied"] == 2, counts
    assert counts["style_transfer_skipped"] == 0, counts
    assert glyph_irs[0]["provenance"]["generation_tier"] == "tier2_borrowed_stylefit"
    assert glyph_irs[0]["provenance"]["style_transfer_strength"] == 0.70
    assert glyph_irs[0]["provenance"]["borrowed_from_master"] == "m_peer"
    assert glyph_irs[1]["provenance"]["generation_tier"] == "tier3_l1_stylefit"
    assert glyph_irs[1]["provenance"]["style_transfer_strength"] == 0.82
