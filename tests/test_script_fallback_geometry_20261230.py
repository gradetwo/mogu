"""Per-script fallback skeletons must carry their own script proportions, not Kai."""
from __future__ import annotations

from mogu.corpus.bridge import skeleton_row_to_glyph_ir
from mogu.stats.canonical_medians import canonical_skeleton_strokes
from mogu.stats.script_grammar import SCRIPT_FALLBACK_PROFILES, profile_from_style_pack


def _aspect(ir: dict) -> float:
    xs = [p[0] for st in ir["strokes"] for p in st["centerline_em"]]
    ys = [p[1] for st in ir["strokes"] for p in st["centerline_em"]]
    return (max(xs) - min(xs)) / max(1.0, max(ys) - min(ys))


def _canonical_row(ch: str = "国") -> dict:
    return {
        "char": ch,
        "source": "observed",
        "strokes": canonical_skeleton_strokes(ch),
        "evidence": {"canonical_medians": {"reason": "observed_structural_divergence"}},
        "builder_version": "test",
    }


def test_bridge_styles_canonical_medians_per_script() -> None:
    aspects = {}
    sigs = {}
    for script in ("kai", "running", "cursive", "clerical", "seal"):
        ir, reason = skeleton_row_to_glyph_ir(_canonical_row(), script=script)
        assert reason is None and ir is not None, (script, reason)
        aspects[script] = _aspect(ir)
        sigs[script] = tuple(round(p[0], 2) for p in ir["strokes"][0]["centerline_em"])
        gram = ir["provenance"].get("script_geometry_grammar")
        assert gram and gram["script"] == script, (script, gram)
    # Clerical widens, seal/cursive narrow, and every script has a distinct skeleton.
    assert aspects["clerical"] > aspects["kai"] > aspects["seal"]
    assert aspects["cursive"] < aspects["kai"]
    assert aspects["clerical"] >= 1.20
    assert aspects["seal"] <= 0.76
    assert len(set(sigs.values())) == 5, sigs


def test_style_pack_profile_overrides_constant_aspect() -> None:
    pack = {
        "style_tokens": {
            "global": {"aspect_ratio": {"median": 1.42}, "zhonggong_ratio": {"median": 0.51}},
            "by_stroke_kind": {
                "heng": {"thick_thin_ratio": {"median": 0.22}, "width_mean_em": {"median": 58.0}},
            },
        }
    }
    prof = profile_from_style_pack(pack, "running")
    assert prof["aspect_target"] == 1.42
    assert prof["zhonggong"] == 0.51
    assert prof["mean_width_em"] == 58.0
    assert SCRIPT_FALLBACK_PROFILES["running"]["aspect_target"] != 1.42


def test_builder_canonical_fallback_consumes_script_profile(tmp_path) -> None:
    import json
    from fontTools.ttLib import TTFont
    from mogu.config import MoguConfig, PathsConfig
    from mogu.corpus.bridge import skeleton_row_to_glyph_ir
    from mogu.font.builder import build_ttf_font

    def _wrong_ir(ch: str, shape: str):
        ir, reason = skeleton_row_to_glyph_ir(
            {"char": ch, "source": "observed", "strokes": canonical_skeleton_strokes(shape), "builder_version": "t"},
            script="kai",
        )
        assert reason is None and ir is not None
        ir["glyph_id"] = f"wrong/{ch}"
        return ir

    seen = {}
    for script in ("kai", "seal", "clerical"):
        cfg = MoguConfig(paths=PathsConfig(
            root=tmp_path / script,
            os_v2=tmp_path / script / "os_v2",
            runs=tmp_path / script / "runs",
            plates=tmp_path / script / "plates",
            legacy=tmp_path / script / "legacy",
        ))
        cfg.ensure_dirs()
        captured = []

        def _capture(ir_doc, ch, tier):
            captured.append(json.loads(json.dumps(ir_doc)))
            return ir_doc

        res = build_ttf_font(
            cfg, master_id=f"fb_{script}", glyph_irs=[_wrong_ir("九", "一")],
            charset="九", script=script, build_id=f"fb_{script}",
            fallback_glyph_irs={}, style_transfer_fn=_capture,
        )
        assert res.failed_glyphs == []
        assert captured, script
        fb_ir = captured[0]
        prof = fb_ir.get("provenance", {}).get("fallback_script_profile") or {}
        assert prof.get("script") == script, (script, prof)
        assert prof.get("source") == "script_constant", (script, prof)
        seen[script] = prof["geometry"]["aspect_after"]
        TTFont(str(res.ttf_path)).close()
    # Kai, clerical and seal fallbacks no longer share one Kai aspect.
    assert seen["clerical"] > seen["kai"] > seen["seal"], seen
