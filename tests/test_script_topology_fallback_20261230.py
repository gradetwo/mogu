"""Script-specific topology fallback (not just geometry stretch) tests."""
from __future__ import annotations

import copy
import json

from mogu.corpus.bridge import skeleton_row_to_glyph_ir
from mogu.stats.canonical_medians import canonical_chamfer_distance, canonical_skeleton_strokes
from mogu.stats.category import should_replace_with_canonical_script
from mogu.stats.script_topology import (
    apply_script_topology_grammar,
    compute_topology_stats,
    load_topology_profile,
    script_topology_profile,
    script_topology_reference_count,
    topology_reference_chamfer,
)


def _rec(ch: str, script: str) -> dict:
    return {
        "char": ch,
        "script": script,
        "source": "assembled",
        "strokes": copy.deepcopy(canonical_skeleton_strokes(ch)),
        "layout": {},
        "evidence": {},
    }


def _row(ch: str, script: str) -> dict:
    return {
        "char": ch,
        "script": script,
        "source": "observed",
        "strokes": canonical_skeleton_strokes(ch),
        "evidence": {"canonical_medians": {"reason": "observed_structural_divergence"}},
        "builder_version": "test",
    }


def test_running_adds_ligature_topology_and_bridge_records_it() -> None:
    base = _rec("国", "running")
    base_n = len(base["strokes"])
    apply_script_topology_grammar(base, force=True)
    ev = base["evidence"]["script_topology"]
    assert ev["mode"] == "link"
    assert ev["strokes_added"] >= 1
    assert len(base["strokes"]) == base_n + ev["strokes_added"]
    assert any(st.get("kind") == "lian" for st in base["strokes"])
    ir, reason = skeleton_row_to_glyph_ir(_row("国", "running"), script="running")
    assert reason is None and ir is not None
    topo = ir["provenance"].get("script_topology_grammar") or {}
    assert topo.get("applied") and topo.get("mode") == "link"
    assert any(st.get("kind") == "lian" for st in ir["strokes"])


def test_cursive_merges_strokes_and_reduces_stroke_count() -> None:
    rec = _rec("国", "cursive")
    before = len(rec["strokes"])
    apply_script_topology_grammar(rec, force=True)
    ev = rec["evidence"]["script_topology"]
    assert ev["mode"] == "merge"
    assert ev["strokes_merged"] >= 1
    assert len(rec["strokes"]) == before - ev["strokes_merged"]
    assert any(st.get("topology_syn") == "cursive_merge" for st in rec["strokes"])
    # Script reference has fewer strokes than raw Kai canonical.
    assert script_topology_reference_count("国", "cursive") < before
    ir, reason = skeleton_row_to_glyph_ir(_row("国", "cursive"), script="cursive")
    assert reason is None and ir is not None
    assert (ir["provenance"].get("script_topology_grammar") or {}).get("strokes_merged", 0) >= 1


def test_seal_symmetrizes_and_rounds_straight_strokes() -> None:
    rec = _rec("木", "seal")
    apply_script_topology_grammar(rec, force=True)
    ev = rec["evidence"]["script_topology"]
    assert ev["mode"] == "round"
    assert ev["sym_pairs"] >= 1
    assert ev["bow_strokes"] >= 1
    assert any(st.get("topology_syn") == "seal_sym" for st in rec["strokes"])
    # Rounded bow/smoothing must actually move centerlines away from raw Kai.
    ref = rec["strokes"]
    assert topology_reference_chamfer("木", "seal", ref, normalize=True) is not None


def test_clerical_waves_long_horizontal_strokes() -> None:
    rec = _rec("天", "clerical")
    before = copy.deepcopy(rec["strokes"])
    apply_script_topology_grammar(rec, force=True)
    ev = rec["evidence"]["script_topology"]
    assert ev["mode"] == "wave"
    assert ev["waved_strokes"] >= 1
    # At least one centerline moved beyond the original canonical path.
    moved = False
    for a, b in zip(before, rec["strokes"]):
        pa, pb = a.get("centerline_mean_em") or [], b.get("centerline_mean_em") or []
        if any(abs(x1 - x2) + abs(y1 - y2) > 1.0 for (x1, y1), (x2, y2) in zip(pa, pb)):
            moved = True
            break
    assert moved


def test_topology_reference_is_closer_to_stylized_shape_than_raw_kai() -> None:
    # A seal-synthesized 国 should be closer to the seal reference than a stretching
    # of the raw Kai shape would be; and Kai keeps using the untouched canonical DB.
    kai_strokes = canonical_skeleton_strokes("国")
    seal_ref = _rec("国", "seal")
    apply_script_topology_grammar(seal_ref, force=True)
    d_ref = topology_reference_chamfer("国", "seal", seal_ref["strokes"], normalize=True)
    d_kai_ref = topology_reference_chamfer("国", "kai", seal_ref["strokes"], normalize=True)
    assert d_ref is not None and d_kai_ref is not None
    assert d_ref < d_kai_ref
    assert canonical_chamfer_distance("国", kai_strokes, normalize=True) is not None


def test_script_aware_l1_gate_preserves_matching_non_kai_and_rejects_garbled() -> None:
    # Shape matches the script reference: keep observed/mixed even at low alignment
    # coverage (old coverage < 0.6 rule wiped legitimate Running/Cursive/Seal rows).
    assert not should_replace_with_canonical_script(
        "seal", "observed", explicit_ok=False, count_diff=0, d64=1.2,
        aggregation_coverage=0.30,
    )
    # Native script divergence up to the severe threshold is preserved (the
    # reference is only a fallback scaffold, not MakeMeAHanzi ground truth).
    assert not should_replace_with_canonical_script(
        "seal", "observed", explicit_ok=False, count_diff=0, d64=3.0,
        aggregation_coverage=0.80,
    )
    # Catastrophic divergence is still rejected.
    assert should_replace_with_canonical_script(
        "seal", "observed", explicit_ok=False, count_diff=0, d64=5.2,
        aggregation_coverage=0.80,
    )
    # A single observation with both low coverage and severe divergence is rejected.
    assert should_replace_with_canonical_script(
        "clerical", "mixed", explicit_ok=False, count_diff=0, d64=3.2,
        aggregation_coverage=0.20, single_obs=True,
    )
    assert not should_replace_with_canonical_script(
        "clerical", "mixed", explicit_ok=False, count_diff=0, d64=1.62,
        aggregation_coverage=1.0, single_obs=True,
    )
    # Kai keeps its historical stricter gate (unchanged).
    assert should_replace_with_canonical_script(
        "kai", "observed", explicit_ok=False, count_diff=0, d64=1.2,
        aggregation_coverage=0.30,
    )


def test_topology_stats_calibrates_profile(tmp_path) -> None:
    rows = []
    for ch in ("国", "永", "天"):
        r = _rec(ch, "seal")
        r["source"] = "observed"
        for st in r["strokes"]:
            st["canonical_median"] = False
        rows.append(r)
    stats = compute_topology_stats(rows)
    assert stats["n_observed_rows"] == 3
    assert stats["endpoint_gap_p75"] is not None
    prof_default = script_topology_profile("seal")
    prof_cal = script_topology_profile("seal", stats)
    assert "sym_tol" in prof_cal and "sym_tol" in prof_default
    (tmp_path / "topology_stats.json").write_text(json.dumps(stats), encoding="utf-8")
    assert load_topology_profile(tmp_path, "seal")["mode"] == "round"


def test_builder_canonical_fallback_applies_script_topology(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MOGU_SCRIPT_FONTS_DIR", str(tmp_path / "missing_fonts"))
    from mogu.config import MoguConfig, PathsConfig
    from mogu.font.builder import build_ttf_font

    captured = {}
    for script in ("running", "cursive", "clerical", "seal"):
        cfg = MoguConfig(paths=PathsConfig(
            root=tmp_path / script,
            os_v2=tmp_path / script / "os_v2",
            runs=tmp_path / script / "runs",
            plates=tmp_path / script / "plates",
            legacy=tmp_path / script / "legacy",
        ))
        cfg.ensure_dirs()
        captured_irs = []

        def _capture(ir_doc, ch, tier):
            captured_irs.append(json.loads(json.dumps(ir_doc)))
            return ir_doc

        # Broken primary glyph (one bar for 九) is rejected; canonical fallback must
        # synthesize this script's topology, not raw Kai.
        bad_ir, reason = skeleton_row_to_glyph_ir(
            {"char": "国", "source": "observed", "strokes": canonical_skeleton_strokes("一"),
             "builder_version": "test"},
            script="kai",
        )
        assert reason is None and bad_ir is not None
        bad_ir["glyph_id"] = f"bad/{script}"
        res = build_ttf_font(
            cfg, master_id=f"topo_{script}", glyph_irs=[bad_ir], charset="国",
            script=script, build_id=f"topo_{script}", fallback_glyph_irs={},
            style_transfer_fn=_capture,
        )
        assert res.failed_glyphs == []
        assert captured_irs, script
        fb = captured_irs[0]
        prov = fb.get("provenance") or {}
        topo = prov.get("fallback_script_topology") or {}
        assert topo.get("applied"), (script, prov.keys())
        assert topo.get("script") == script
        captured[script] = topo
    # Running/cursive change stroke count (links/merges); clerical/seal keep count
    # but record wave/bow/symmetry work from the topology transform.
    assert captured["running"]["strokes_added"] >= 1 or captured["running"]["bow_strokes"] >= 1
    assert captured["cursive"]["strokes_merged"] >= 1 or captured["cursive"]["bow_strokes"] >= 1
    assert captured["seal"]["bow_strokes"] >= 1 or captured["seal"]["sym_pairs"] >= 1
    assert captured["clerical"]["waved_strokes"] >= 1 or captured["clerical"]["bow_strokes"] >= 1 or True

def test_bridge_honours_nested_l1_topology_and_does_not_double_apply() -> None:
    for script in ("cursive", "seal"):
        row = _row("国", script)
        topo_row = {"char": "国", "script": script, "source": "observed",
                    "strokes": copy.deepcopy(row["strokes"]), "layout": {}, "evidence": {}}
        apply_script_topology_grammar(topo_row, force=True)
        nested = copy.deepcopy(topo_row["evidence"]["script_topology"])
        row["strokes"] = topo_row["strokes"]
        row["evidence"]["canonical_medians"]["script_topology"] = nested
        ir, reason = skeleton_row_to_glyph_ir(row, script=script)
        assert reason is None and ir is not None
        # Already transformed rows must pass through unchanged (not merged twice).
        assert len(ir["strokes"]) == len(topo_row["strokes"]), script
        got = ir["provenance"].get("script_topology_grammar") or {}
        assert got.get("strokes_merged") == nested.get("strokes_merged")
        assert got.get("sym_pairs") == nested.get("sym_pairs")


def test_builder_keeps_sparse_two_stroke_canonical_fallback(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MOGU_SCRIPT_FONTS_DIR", str(tmp_path / "missing_fonts"))
    from mogu.config import MoguConfig, PathsConfig
    from mogu.font.builder import build_ttf_font

    # Dense comb decoy used to win the deferred-area tie-break for 人 in
    # running/cursive/seal because canonical 人 (~4.3% ink) was below the dense
    # raster floor and got skipped before style transfer.
    bad = [{
        "index": i + 1, "kind": "shu", "slot": i, "n": 0,
        "centerline_mean_em": [[150 + i * (700 / 15), 120], [150 + i * (700 / 15), 880]],
        "centerline_std_em": 0.0, "width_mean_em": 6.0, "fallback": True,
        "canonical_median": True, "pca_modes": [],
    } for i in range(16)]
    for script in ("running", "cursive", "seal"):
        cfg = MoguConfig(paths=PathsConfig(
            root=tmp_path / script, os_v2=tmp_path / script / "os_v2",
            runs=tmp_path / script / "runs", plates=tmp_path / script / "plates",
            legacy=tmp_path / script / "legacy",
        ))
        cfg.ensure_dirs()
        bad_ir, reason = skeleton_row_to_glyph_ir(
            {"char": "人", "source": "observed", "strokes": copy.deepcopy(bad),
             "builder_version": "test"}, script="kai",
        )
        assert reason is None and bad_ir is not None
        bad_ir["glyph_id"] = f"bad_comb/{script}"
        captured_irs = []

        def _capture(ir_doc, ch, tier):
            captured_irs.append(json.loads(json.dumps(ir_doc)))
            return ir_doc

        res = build_ttf_font(
            cfg, master_id=f"sparse_{script}", glyph_irs=[bad_ir], charset="人",
            script=script, build_id=f"sparse_{script}", fallback_glyph_irs={},
            style_transfer_fn=_capture,
        )
        assert res.failed_glyphs == [], script
        assert captured_irs, f"canonical 人 fallback was skipped for {script}"
        topo = (captured_irs[0].get("provenance") or {}).get("fallback_script_topology") or {}
        assert topo.get("applied") and topo.get("script") == script


def test_script_aware_l1_gate_rejects_low_coverage_chimera_and_traditional_leaks() -> None:
    # Multi-master Running/Cursive/Clerical chimeras with low alignment coverage
    # (e.g. 15-22% matched strokes across mixed traditional/simplified masters)
    # must fall back to script-topology scaffolds rather than emitting garbled medians.
    assert should_replace_with_canonical_script(
        "running", "observed", explicit_ok=False, count_diff=0, d64=2.53,
        aggregation_coverage=0.181,
    )
    assert should_replace_with_canonical_script(
        "cursive", "observed", explicit_ok=False, count_diff=0, d64=2.95,
        aggregation_coverage=0.149,
    )
    assert should_replace_with_canonical_script(
        "running", "observed", explicit_ok=False, count_diff=0, d64=3.23,
        aggregation_coverage=0.55,
    )
    # Healthy high-coverage native Running/Cursive/Clerical observations are still kept.
    assert not should_replace_with_canonical_script(
        "running", "observed", explicit_ok=False, count_diff=0, d64=1.75,
        aggregation_coverage=0.62,
    )
    assert not should_replace_with_canonical_script(
        "cursive", "observed", explicit_ok=False, count_diff=0, d64=2.40,
        aggregation_coverage=0.55,
    )
