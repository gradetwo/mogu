"""Tests for script-aware guard exemptions, 4-tier style-transfer priority, and request builder."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from mogu.compose.request_builder import build_style_fit_request
from mogu.config import MoguConfig, PathsConfig, YanshiConfig
from mogu.font.builder import _GENERATION_TIER_RANK, _generation_tier_score
from mogu.orchestrator.pipelines import _apply_tiered_style_transfer_fill


def _tmp_cfg(tmp_path: Path) -> MoguConfig:
    return MoguConfig(
        paths=PathsConfig(
            root=tmp_path,
            os_v2=tmp_path / "os_v2",
            runs=tmp_path / "runs",
            plates=tmp_path / "plates",
            legacy=tmp_path / "legacy",
        ),
        yanshi=YanshiConfig(fit_bin="yanshi-fit-missing"),
    )


def test_generation_tier_rank_is_strictly_monotonic() -> None:
    s1 = _generation_tier_score({"provenance": {"generation_tier": "tier1_authentic"}})
    s2 = _generation_tier_score({"provenance": {"generation_tier": "tier2_borrowed_stylefit"}})
    s3 = _generation_tier_score({"provenance": {"generation_tier": "tier3_l1_stylefit"}})
    s4 = _generation_tier_score({"provenance": {"generation_tier": "tier4_canonical_stylefit"}})
    s0 = _generation_tier_score({"provenance": {}})
    assert s1 > s2 > s3 > s4 > s0 == 0
    assert len(_GENERATION_TIER_RANK) == 4


def test_build_style_fit_request_accepts_base_skeleton_ir_and_tier_strength(tmp_path: Path) -> None:
    cfg = _tmp_cfg(tmp_path)
    base_ir = {
        "char": "飞",
        "script": "cursive",
        "strokes": [
            {"kind": "pie", "centerline_em": [[200, 300], [500, 200], [800, 600]], "widths_em": [20, 28, 12]},
        ],
    }
    req = build_style_fit_request(
        cfg,
        master_id="m_test_cursive",
        char="飞",
        script="cursive",
        base_skeleton_ir=base_ir,
        generation_tier="tier2_borrowed_stylefit",
        style_strength=None,
        style_pack_doc={"display_name": "test", "version": "1.0", "created_from": {"glyph_count": 120}},
    )
    assert req["style_strength"] == 0.70
    assert "generation_tier" not in req
    assert req["provenance_versions"]["generation_tier"] == "tier2_borrowed_stylefit"
    sk = req.get("skeleton_prior") or {}
    assert len(sk.get("strokes") or []) == 1


def test_apply_tiered_style_transfer_fill_gracefully_skips_when_unavailable(tmp_path: Path) -> None:
    cfg = _tmp_cfg(tmp_path)
    glyph_irs = [
        {"char": "永", "script": "kai", "strokes": [], "provenance": {}},
        {"char": "飞", "script": "kai", "strokes": [], "provenance": {"borrowed_from_master": "m_other"}},
        {"char": "鹤", "script": "kai", "strokes": [], "provenance": {"generated_from": "mogu_l1_category_skeleton"}},
        {"char": "日", "script": "kai", "strokes": [], "provenance": {"generated_from": "mogu_canonical_medians_fallback"}},
    ]
    with patch("mogu.orchestrator.pipelines.YanshiFitRunner") as mock_runner:
        mock_runner.return_value.probe_capabilities.return_value = {"style_fit": False}
        counts = _apply_tiered_style_transfer_fill(
            cfg,
            master_id="m_85df81d8f309_kai",
            script="kai",
            glyph_irs=glyph_irs,
            style_pack={"input_fingerprint": "abc"},
            style_transfer_enabled=True,
        )
    assert counts["tier1_authentic"] == 1
    assert counts["tier2_borrowed_stylefit"] == 1
    assert counts["tier3_l1_stylefit"] == 1
    assert counts["tier4_canonical_stylefit"] == 1
    assert counts["style_transfer_skipped"] == 3
    assert [g["provenance"]["generation_tier"] for g in glyph_irs] == [
        "tier1_authentic",
        "tier2_borrowed_stylefit",
        "tier3_l1_stylefit",
        "tier4_canonical_stylefit",
    ]
