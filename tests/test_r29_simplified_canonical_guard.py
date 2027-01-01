"""Regression tests for simplified-canonical cleanliness and pre-prior guard snapshots."""

from __future__ import annotations

import json
from pathlib import Path

from mogu.config import load_config
from mogu.corpus.bridge import skeleton_row_to_glyph_ir
from mogu.font.builder import build_ttf_font
from mogu.stats.canonical_medians import canonical_skeleton_strokes
from mogu.stats.script_canonical import corpus_canonical_row


def _row_ir(ch: str, shape: str, *, script: str = "running", gid: str = "") -> dict:
    raw = canonical_skeleton_strokes(shape)
    ir, reason = skeleton_row_to_glyph_ir(
        {"char": ch, "source": "observed", "strokes": raw, "builder_version": "r29-test"},
        script=script,
    )
    assert reason is None and ir is not None
    if gid:
        ir["glyph_id"] = gid
    return ir


def test_corpus_canonical_row_skips_traditional_median(tmp_path: Path) -> None:
    layer1 = tmp_path / "layer1_categories" / "running"
    layer1.mkdir(parents=True)
    rows = [
        {
            "char": "华",
            "script": "running",
            "source": "observed",
            "confidence": 0.9,
            "strokes": canonical_skeleton_strokes("華"),
            "evidence": {},
        },
        {
            "char": "军",
            "script": "running",
            "source": "observed",
            "confidence": 0.9,
            "strokes": canonical_skeleton_strokes("军"),
            "evidence": {},
        },
    ]
    (layer1 / "skeleton.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    assert corpus_canonical_row("华", "running", tmp_path / "layer1_categories") is None
    clean = corpus_canonical_row("军", "running", tmp_path / "layer1_categories")
    assert clean is not None and clean["char"] == "军"


def test_guard_classifies_raw_shape_before_prior_mutation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MOGU_SCRIPT_FONTS_DIR", str(tmp_path / "missing_fonts"))
    root = tmp_path / "os_v2"
    cfg_path = tmp_path / "mogu.toml"
    cfg_path.write_text(f'[paths]\nroot = "{root.as_posix()}"\n', encoding="utf-8")
    cfg = load_config(cfg_path)
    cfg.ensure_dirs()
    # Observed Traditional 愛 and an L1 fallback row that is also Traditional 愛
    # under Simplified 爱.  The fallback's shape guard must be evaluated before
    # brush priors rewrite endpoints (which previously made it look Simplified).
    primary = _row_ir("爱", "愛", script="running")
    polluting_l1 = _row_ir("爱", "愛", script="running", gid="category_running/skeleton/爱/polluted")
    res = build_ttf_font(
        cfg,
        master_id="r29_running",
        glyph_irs=[primary],
        charset="爱",
        script="running",
        build_id="r29_prior_snapshot",
        fallback_glyph_irs={"爱": polluting_l1},
    )
    assert res.failed_glyphs == []
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    stats = manifest["candidate_guard_stats"]
    assert stats["trad_downgraded"] >= 2, stats
    fb = {g["char"]: g for g in manifest["fallback_glyphs"]}
    assert fb["爱"]["fallback_source"] == "canonical_medians", fb
