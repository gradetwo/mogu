"""Tests for compact style_program reflex cache and two-stage heuristic recovery."""

from __future__ import annotations

import json
from pathlib import Path

from mogu.compose.style_program import (
    adapt_style_program_residual,
    compile_style_program,
    program_byte_size,
)
from mogu.config import load_config
from mogu.orchestrator.pipelines import _apply_tiered_style_transfer_fill


def _tmp_cfg(tmp_path: Path):
    root = tmp_path / "os_v2"
    cfg_path = tmp_path / "mogu.toml"
    cfg_path.write_text(f'[paths]\nroot = "{root.as_posix()}"\n', encoding="utf-8")
    cfg = load_config(cfg_path)
    cfg.ensure_dirs()
    return cfg


def _sample_style_pack(name: str, glyph_count: int, tilt: float, tt: float) -> dict:
    return {
        "display_name": name,
        "created_from": {"glyph_count": glyph_count, "authentic_glyphs": glyph_count},
        "posture_cage": {
            "top_bottom_ratio": 0.92,
            "left_right_taper": 0.98,
            "global_tilt_deg": tilt,
        },
        "arch_bowing_coeff": {"median": 0.015, "mad": 0.06},
        "style_tokens": {
            "by_stroke_kind": {
                "heng": {
                    "n": glyph_count,
                    "thick_thin_ratio": {"median": tt},
                    "entry_width_ratio": {"median": 0.62},
                    "exit_width_ratio": {"median": 0.91},
                    "angle_deg": {"median": -5.5},
                },
                "shu": {
                    "n": glyph_count,
                    "thick_thin_ratio": {"median": tt + 0.02},
                    "entry_width_ratio": {"median": 0.60},
                    "exit_width_ratio": {"median": 1.05},
                    "angle_deg": {"median": 89.2},
                },
            }
        },
    }


def test_compile_and_adapt_style_program_compact() -> None:
    base_sp = _sample_style_pack("base_kai", 9000, tilt=-0.5, tt=0.45)
    target_sp = _sample_style_pack("small_kai", 120, tilt=-1.7, tt=0.33)

    prog = compile_style_program(base_sp, master_id="m_base_kai", script="kai")
    size_b = program_byte_size(prog)
    assert size_b < 2048
    assert prog["script"] == "kai"
    assert prog["stroke_primitives"]["heng"]["thick_thin"] == 0.45

    adapted, deltas, elapsed_ms = adapt_style_program_residual(
        prog, target_sp, target_master_id="m_small_kai", shrinkage_k=120.0
    )
    assert adapted["shrinkage_alpha"] == 0.5
    assert deltas["posture"]["global_tilt_deg"] == -0.6
    assert adapted["posture"]["global_tilt_deg"] == -1.1
    assert elapsed_ms < 100.0


class _FakeStyleFitRunner:
    def __init__(self, succeed_from_strength: float) -> None:
        self.calls: list[tuple[str, float]] = []
        self.succeed_from_strength = succeed_from_strength

    def style_fit(self, req: dict, run_dir: Path) -> None:
        strength = float(req.get("style_strength", 0.82))
        ch = str(req.get("text") or "永")
        self.calls.append((ch, strength))
        out_dir = run_dir / "style-fit_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        ir = {
            "char": ch,
            "script": req.get("script", "kai"),
            "strokes": [
                {
                    "kind": "heng",
                    "centerline_em": [[150, 500], [850, 500]],
                    "widths_em": [30, 34],
                }
            ],
            "provenance": {"mock_strength": strength},
        }
        (out_dir / "ir.json").write_text(json.dumps({"glyphs": [ir]}), encoding="utf-8")


def test_apply_tiered_style_transfer_t3_annealing_and_program_cache(tmp_path: Path) -> None:
    cfg = _tmp_cfg(tmp_path)
    sp = _sample_style_pack("kai_master", 500, tilt=-1.0, tt=0.38)
    cache_root = tmp_path / "cache"
    runner = _FakeStyleFitRunner(succeed_from_strength=0.48)
    glyph_irs = [
        {
            "char": "风",
            "script": "kai",
            "strokes": [{"kind": "pie", "centerline_em": [[200, 200], [200, 800]], "widths_em": [20, 20]}],
            "provenance": {"generated_from": "mogu_l1_category_skeleton"},
        }
    ]

    def _probe(ir_doc: dict) -> bool:
        return float((ir_doc.get("provenance") or {}).get("style_transfer_strength", 1.0)) <= 0.48

    stats = _apply_tiered_style_transfer_fill(
        cfg,
        master_id="m_kai_master",
        script="kai",
        glyph_irs=glyph_irs,
        style_pack=sp,
        runner_ctx=(runner, cache_root, True),
        guard_probe=_probe,
        enable_heuristic_recovery=True,
    )
    assert stats["style_program_bytes"] > 0
    assert (cache_root / "m_kai_master_style_program.json").exists()
    assert stats["heuristic_t3_recovered"] == 1
    assert stats["heuristic_t4_recovered"] == 0
    assert glyph_irs[0]["provenance"]["heuristic_recovery"] == "t3_retry:0.48"


def test_apply_tiered_style_transfer_falls_through_to_t4_topo_recovery(tmp_path: Path) -> None:
    cfg = _tmp_cfg(tmp_path)
    sp = _sample_style_pack("kai_master", 500, tilt=-1.0, tt=0.38)
    cache_root = tmp_path / "cache"
    runner = _FakeStyleFitRunner(succeed_from_strength=0.80)
    glyph_irs = [
        {
            "char": "永",
            "script": "kai",
            "strokes": [{"kind": "dian", "centerline_em": [[200, 200], [200, 800]], "widths_em": [20, 20]}],
            "provenance": {"generated_from": "mogu_l1_category_skeleton"},
        }
    ]

    def _probe(ir_doc: dict) -> bool:
        return (ir_doc.get("provenance") or {}).get("generation_tier") == "tier4_canonical_stylefit"

    stats = _apply_tiered_style_transfer_fill(
        cfg,
        master_id="m_kai_master",
        script="kai",
        glyph_irs=glyph_irs,
        style_pack=sp,
        runner_ctx=(runner, cache_root, True),
        guard_probe=_probe,
        enable_heuristic_recovery=True,
    )
    assert stats["heuristic_t3_recovered"] == 0
    assert stats["heuristic_t4_recovered"] == 1
    assert glyph_irs[0]["provenance"]["generation_tier"] == "tier4_canonical_stylefit"
    assert glyph_irs[0]["provenance"]["heuristic_recovery"] == "t4_topo:0.80"


def test_style_program_reads_chord_angle_and_merges_zhe_aliases() -> None:
    sp = {
        "created_from": {"glyph_count": 12},
        "posture_cage": {"top_bottom_ratio": 0.95},
        "arch_bowing_coeff": {"median": 0.01, "mad": 0.02},
        "style_tokens": {"by_stroke_kind": {
            "heng": {"n": 5, "thick_thin_ratio": {"median": 0.4},
                     "chord_angle_deg": {"median": -5.5}},
            "zhe_gou": {"n": 7, "thick_thin_ratio": {"median": 0.6},
                        "entry_width_ratio": {"median": 0.8},
                        "exit_width_ratio": {"median": 0.3},
                        "chord_angle_deg": {"median": 42.0}},
        }},
    }
    prog = compile_style_program(sp, master_id="m_shoujin", script="shoujin")
    assert prog["stroke_primitives"]["heng"]["angle"] == -5.5
    assert "zhe" in prog["stroke_primitives"] and "zhe_gou" not in prog["stroke_primitives"]
    assert prog["stroke_primitives"]["zhe"]["n"] == 7
    assert prog["stroke_primitives"]["zhe"]["angle"] == 42.0


def test_adapt_style_program_keeps_target_only_kind_and_shrinks_bowing() -> None:
    base = {
        "master_id": "base", "script": "running", "posture": {},
        "bowing": {"median": 0.0, "mad": 0.0},
        "stroke_primitives": {"heng": {"thick_thin": 0.4, "entry_w": 0.8, "exit_w": 0.8, "angle": -5.0, "n": 100}},
    }
    target = {
        "created_from": {"glyph_count": 50},
        "posture": {},
        "arch_bowing_coeff": {"median": 0.02, "mad": 0.05},
        "style_tokens": {"by_stroke_kind": {
            "zhe_gou": {"n": 8, "thick_thin_ratio": {"median": 0.3},
                        "chord_angle_deg": {"median": 40.0}},
        }},
    }
    adapted, deltas, _ = adapt_style_program_residual(base, target, target_master_id="t", shrinkage_k=50.0)
    assert adapted["bowing"]["median"] == 0.01
    assert deltas["bowing"]["median"] == 0.01
    assert "zhe" in adapted["stroke_primitives"]
    assert adapted["stroke_primitives"]["zhe"]["angle"] == 40.0
    assert deltas["stroke_primitives"]["zhe"]["angle"] == 0.0


def test_build_canonical_topology_ir_applies_script_topology() -> None:
    from mogu.orchestrator.pipelines import _build_canonical_topology_ir
    from mogu.stats.canonical_medians import canonical_skeleton_strokes

    ir = _build_canonical_topology_ir("永", "running")
    assert ir is not None
    raw_n = len(canonical_skeleton_strokes("永"))
    assert len(ir["strokes"]) > raw_n
    prov = ir["provenance"]
    assert prov["generated_from"] == "mogu_canonical_medians_fallback"
    assert prov["script_topology_grammar"]["applied"] is True
    assert prov["script_topology_grammar"]["script"] == "running"


def test_merge_style_program_fills_missing_fields_and_alias_kinds() -> None:
    from mogu.compose.style_program import merge_style_program_into_style_pack

    sp = {
        "style_tokens": {"by_stroke_kind": {
            "heng": {"n": 5, "thick_thin_ratio": {"median": 0.5}, "entry_width_ratio": {"median": 0.9}},
            "zhe_gou": {"n": 7, "thick_thin_ratio": {"median": 0.6}, "exit_width_ratio": {"median": 0.3}},
        }}
    }
    prog = compile_style_program(sp, master_id="m_shoujin", script="shoujin")
    merged = merge_style_program_into_style_pack(sp, prog)
    bsk = merged["style_tokens"]["by_stroke_kind"]
    # Existing measured fields win; missing fields are filled from the compact program.
    assert bsk["heng"]["thick_thin_ratio"]["median"] == 0.5
    assert bsk["heng"]["entry_width_ratio"]["median"] == 0.9
    assert "exit_width_ratio" not in bsk["heng"]  # absent source stayed absent
    assert "zhe" in bsk and "zhe_gou" in bsk  # preserve raw alias; canonical added
    assert bsk["zhe"]["exit_width_ratio"]["median"] == 0.3
    assert merged["style_program_fingerprint"]
    assert merge_style_program_into_style_pack(sp, prog)["style_program_fingerprint"] == merged["style_program_fingerprint"]
    # Changing the program must refresh the fingerprint used in style-fit cache keys.
    other_prog = json.loads(json.dumps(prog))
    other_prog["stroke_primitives"]["heng"]["thick_thin"] = 0.77
    assert merge_style_program_into_style_pack(merged, other_prog)["style_program_fingerprint"] != merged["style_program_fingerprint"]
    # When no full pack exists, the program alone still yields a usable token pack.
    synth = merge_style_program_into_style_pack(None, prog)
    assert synth["style_tokens"]["by_stroke_kind"]["heng"]["n"] == 5


def test_merge_style_program_fills_bowing_and_posture_when_missing() -> None:
    from mogu.compose.style_program import merge_style_program_into_style_pack

    sp = {
        "created_from": {"glyph_count": 20},
        "posture_cage": {
            "tl": [0.01, 0.0], "tr": [-0.02, 0.0], "br": [0.0, 0.0], "bl": [0.0, 0.0],
            "top_bottom_ratio": 0.93, "left_right_taper": 1.02, "global_tilt_deg": -1.5,
            "sample_count": 20,
        },
        "arch_bowing_coeff": {"median": 0.02, "mad": 0.05},
        "style_tokens": {"by_stroke_kind": {
            "heng": {"n": 5, "thick_thin_ratio": {"median": 0.4}},
        }},
    }
    prog = compile_style_program(sp, master_id="m_t", script="kai")
    # Existing posture/bowing are preserved.
    merged_existing = merge_style_program_into_style_pack(sp, prog)
    assert merged_existing["posture_cage"]["tl"] == [0.01, 0.0]
    assert merged_existing["arch_bowing_coeff"]["median"] == 0.02
    # Sparse pack without global geometry receives program posture/bowing priors.
    sparse = {"style_tokens": {"by_stroke_kind": {"heng": {"n": 5}}}}
    merged_sparse = merge_style_program_into_style_pack(sparse, prog)
    assert merged_sparse["arch_bowing_coeff"]["median"] == 0.02
    assert merged_sparse["arch_bowing_coeff"]["mad"] == 0.05
    cage = merged_sparse["posture_cage"]
    assert cage["top_bottom_ratio"] == 0.93
    assert cage["global_tilt_deg"] == -1.5
    assert all(k in cage for k in ("tl", "tr", "br", "bl"))
    assert cage["sample_count"] == 20


def test_tiered_transfer_adapts_small_master_against_larger_same_script_program(tmp_path: Path) -> None:
    from mogu.compose.style_program import load_style_program
    from mogu.orchestrator.pipelines import _apply_tiered_style_transfer_fill

    cfg = _tmp_cfg(tmp_path)
    cache_root = tmp_path / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    base = compile_style_program(
        _sample_style_pack("base_kai", 9000, tilt=-0.5, tt=0.45),
        master_id="m_base_kai", script="kai",
    )
    (cache_root / "m_base_kai_style_program.json").write_text(json.dumps(base), encoding="utf-8")
    target_sp = _sample_style_pack("small_kai", 120, tilt=-1.7, tt=0.33)
    stats = _apply_tiered_style_transfer_fill(
        cfg,
        master_id="m_small_kai",
        script="kai",
        glyph_irs=[],
        style_pack=target_sp,
        runner_ctx=(None, cache_root, False),
    )
    assert stats["style_program_bytes"] > 0
    adapted = load_style_program(cache_root, "m_small_kai")
    assert adapted is not None
    assert adapted["base_master_id"] == "m_base_kai"
    assert adapted["glyph_count"] == 120
    assert 0.0 < adapted["shrinkage_alpha"] < 1.0
    assert adapted["posture"]["global_tilt_deg"] == -1.1


def test_script_profile_dedupes_alias_and_canonical_stroke_kinds() -> None:
    from mogu.stats.script_grammar import profile_from_style_pack

    sp = {"style_tokens": {"by_stroke_kind": {
        "heng": {"thick_thin_ratio": {"median": 0.4}},
        "zhe_gou": {"thick_thin_ratio": {"median": 0.6}},
        "zhe": {"thick_thin_ratio": {"median": 0.6}},
    }}}
    prof = profile_from_style_pack(sp, "kai")
    # Deduped mean over heng(0.4) + zhe(0.6); duplicated alias would yield 0.5333.
    assert abs(prof["thick_thin_ratio"] - 0.5) < 1e-4


def test_font_guard_probe_rejects_incomplete_glyph() -> None:
    from mogu.font.builder import evaluate_font_candidate_guard, make_font_guard_probe

    broken = {
        "char": "风",
        "script": "kai",
        "strokes": [{"kind": "heng", "centerline_em": [[100, 500], [900, 500]], "widths_em": [20, 20]}],
        "provenance": {},
    }
    probe = make_font_guard_probe(None, "kai")
    assert probe(broken) is False
    assert evaluate_font_candidate_guard(broken, script="kai") == "canonical_structural_downgraded"
    # Explicit canonical fallbacks are trusted and must pass both probe and guard.
    cf = {"char": "风", "strokes": [], "provenance": {"canonical_fallback": True}}
    assert probe(cf) is True


def test_builder_compiles_and_consumes_style_program_manifest(tmp_path: Path) -> None:
    from mogu.font.builder import build_ttf_font
    from mogu.stats.canonical_medians import canonical_skeleton_strokes

    cfg = _tmp_cfg(tmp_path)
    ir = {
        "char": "永",
        "script": "kai",
        "glyph_id": "r17-test/永",
        "strokes": canonical_skeleton_strokes("永"),
        "provenance": {"generated_from": "mogu_canonical_medians_fallback", "canonical_fallback": True},
    }
    sp = _sample_style_pack("shoujin_like", 20, tilt=-1.0, tt=0.35)
    sp["style_tokens"]["by_stroke_kind"]["zhe_gou"] = {
        "n": 11,
        "thick_thin_ratio": {"median": 0.66},
        "entry_width_ratio": {"median": 0.77},
        "exit_width_ratio": {"median": 0.24},
        "chord_angle_deg": {"median": 41.0},
    }
    res = build_ttf_font(
        cfg,
        master_id="m_shoujin_style_program",
        glyph_irs=[ir],
        style_pack=sp,
        charset="永",
        script="kai",
        build_id="b_style_program_consumer",
        fallback_glyph_irs={},
    )
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    sp_m = manifest["style_program"]
    assert sp_m["compiled"] is True
    assert sp_m["merged_for_prior"] is True
    assert "zhe" in sp_m["stroke_kinds"]
    assert manifest["style_program"]["merged_for_prior"] is True


def test_style_fit_cache_key_includes_program_fingerprint(tmp_path: Path) -> None:
    from mogu.orchestrator.pipelines import _style_fit_ir_cached

    cfg = _tmp_cfg(tmp_path)
    sp = _sample_style_pack("kai_master", 500, tilt=-1.0, tt=0.38)
    sp["input_fingerprint"] = "same-base"
    sp1 = dict(sp)
    sp1["style_program_fingerprint"] = "0000000000000000"
    sp2 = dict(sp)
    sp2["style_program_fingerprint"] = "1111111111111111"
    runner = _FakeStyleFitRunner(succeed_from_strength=0.80)
    ir = {
        "char": "风", "script": "kai",
        "strokes": [{"kind": "heng", "centerline_em": [[150, 500], [850, 500]], "widths_em": [30, 34]}],
        "provenance": {"generated_from": "mogu_l1_category_skeleton"},
    }
    out1, st1 = _style_fit_ir_cached(
        cfg, runner=runner, cache_root=tmp_path / "cache", master_id="m_kai_master",
        script="kai", style_pack=sp1, ir_doc=ir, tier="tier3_l1_stylefit",
    )
    out2, st2 = _style_fit_ir_cached(
        cfg, runner=runner, cache_root=tmp_path / "cache", master_id="m_kai_master",
        script="kai", style_pack=sp2, ir_doc=ir, tier="tier3_l1_stylefit",
    )
    assert out1 is not None and out2 is not None
    assert (st1, st2) == ("applied", "applied")
    assert len(runner.calls) == 2


def test_style_program_carries_extended_brush_and_advanced_priors() -> None:
    from mogu.compose.style_program import merge_style_program_into_style_pack

    sp = {
        "created_from": {"glyph_count": 64},
        "style_tokens": {
            "global": {
                "aspect_ratio": {"median": 0.91},
                "zhonggong_ratio": {"median": 0.62},
                "optical_centroid": {"median": [480.0, 515.0]},
            },
            "by_stroke_kind": {
                "zhe_gou": {
                    "n": 20,
                    "thick_thin_ratio": {"median": 0.42},
                    "entry_width_ratio": {"median": 1.15},
                    "exit_width_ratio": {"median": 0.35},
                    "chord_angle_deg": {"median": 38.0},
                    "width_mean_em": {"median": 76.0},
                    "arc_chord_ratio": {"median": 1.08},
                    "dryness_mean": {"median": 0.31},
                    "flying_silk_strength": {"median": 0.22},
                    "face_asymmetry_abs": {"median": 0.12},
                    "nib_angle_deg": {"median": 52.0, "identified_rate": 0.8},
                    "nib_ar": {"median": 0.72, "identified_rate": 0.8},
                    "entry_style": {"lufeng": 0.7, "cangfeng": 0.3},
                    "exit_style": {"chufeng": 0.8, "huifeng": 0.2},
                    "corner_style": {"round": 0.6, "square_chisel": 0.4},
                    "edge_mode": {"smooth": 0.75, "rough": 0.25},
                    "face_state": {"cefeng": 0.65, "zhongfeng": 0.35},
                }
            },
            "advanced": {
                "by_stroke_kind": {
                    "zhe_gou": {
                        "log_width_legendre": [{"median": v} for v in (0.1, 0.2, 0.3, 0.4, 0.5)],
                        "asymmetry_legendre": [{"median": v} for v in (-0.1, 0.0, 0.05, 0.02, -0.01)],
                        "curvature_legendre": [{"median": v} for v in (0.2, -0.3, 0.1, 0.0, 0.05)],
                    }
                }
            },
        },
    }
    prog = compile_style_program(sp, master_id="m_ext", script="shoujin")
    assert program_byte_size(prog) < 4096
    prim = prog["stroke_primitives"]["zhe"]
    assert prim["width"] == 76.0
    assert prim["dry"] == 0.31
    assert prim["silk"] == 0.22
    assert prim["nib_angle"] == 52.0
    assert prim["nib_rate"] == 0.8
    assert prim["entry_style"]["lufeng"] == 0.7
    assert prim["advanced"]["logw"] == [0.1, 0.2, 0.3, 0.4, 0.5]
    assert prog["global"]["aspect_ratio"] == 0.91
    assert prog["global"]["optical_centroid"] == [480.0, 515.0]

    sparse = {"style_tokens": {"by_stroke_kind": {"zhe_gou": {
        "n": 2,
        "thick_thin_ratio": {"median": 0.99},
    }}}}
    merged = merge_style_program_into_style_pack(sparse, prog)
    tok = merged["style_tokens"]["by_stroke_kind"]["zhe"]
    assert tok["thick_thin_ratio"]["median"] == 0.99  # measured value wins
    assert tok["width_mean_em"]["median"] == 76.0
    assert tok["dryness_mean"]["median"] == 0.31
    assert tok["entry_style"] == {"lufeng": 0.7, "cangfeng": 0.3}
    assert tok["corner_style"] == {"round": 0.6, "square_chisel": 0.4}
    assert tok["nib_angle_deg"]["identified_rate"] == 0.8
    adv = merged["style_tokens"]["advanced"]["by_stroke_kind"]["zhe"]
    assert [item["median"] for item in adv["log_width_legendre"]] == [0.1, 0.2, 0.3, 0.4, 0.5]
    gtok = merged["style_tokens"]["global"]
    assert gtok["aspect_ratio"]["median"] == 0.91
    assert gtok["optical_centroid"]["median"] == [480.0, 515.0]
    # Repeated merge remains idempotent and keeps the program fingerprint.
    merged2 = merge_style_program_into_style_pack(merged, prog)
    assert merged2["style_program_fingerprint"] == merged["style_program_fingerprint"]


def test_adapt_style_program_shrinks_extended_primitives_and_global_priors() -> None:
    base = {
        "master_id": "base", "script": "running", "display_name": "base running",
        "posture": {"global_tilt_deg": 0.0},
        "bowing": {"median": 0.0, "mad": 0.0},
        "global": {"aspect_ratio": 1.0, "zhonggong_ratio": 0.5},
        "stroke_primitives": {
            "heng": {
                "thick_thin": 0.4, "entry_w": 0.8, "exit_w": 0.8, "angle": -5.0,
                "width": 80.0, "dry": 0.2, "silk": 0.2,
                "entry_style": {"lufeng": 0.8, "cangfeng": 0.2},
                "advanced": {"logw": [0.1, 0.2, 0.3, 0.4, 0.5]},
                "n": 100,
            }
        },
    }
    target = {
        "display_name": "tiny running",
        "created_from": {"glyph_count": 100},
        "style_tokens": {
            "global": {"aspect_ratio": {"median": 1.1}, "zhonggong_ratio": {"median": 0.6}},
            "by_stroke_kind": {
                "heng": {
                    "n": 100,
                    "thick_thin_ratio": {"median": 0.6},
                    "entry_width_ratio": {"median": 1.0},
                    "exit_width_ratio": {"median": 0.6},
                    "chord_angle_deg": {"median": 5.0},
                    "width_mean_em": {"median": 100.0},
                    "dryness_mean": {"median": 0.4},
                    "flying_silk_strength": {"median": 0.4},
                    "entry_style": {"lufeng": 0.2, "cangfeng": 0.8},
                }
            },
            "advanced": {
                "by_stroke_kind": {
                    "heng": {
                        "log_width_legendre": [{"median": v} for v in (0.2, 0.4, 0.6, 0.8, 1.0)],
                    }
                }
            },
        },
    }
    adapted, deltas, _ = adapt_style_program_residual(base, target, target_master_id="t", shrinkage_k=100.0)
    assert adapted["shrinkage_alpha"] == 0.5
    assert adapted["display_name"] == "tiny running"
    heng = adapted["stroke_primitives"]["heng"]
    # Both sides have n=100 -> a_k = 100/(100+40) = 0.7143; residual is shrunk.
    assert 0.4 < heng["width"] < 100.0
    assert 0.2 < heng["dry"] < 0.4
    assert 0.2 < heng["silk"] < 0.4
    assert heng["entry_style"]["cangfeng"] > 0.2
    assert heng["entry_style"]["lufeng"] < 0.8
    assert [round(v, 1) for v in heng["advanced"]["logw"]] == [0.2, 0.3, 0.5, 0.7, 0.9]
    assert deltas["global"]["aspect_ratio"] == 0.05
    assert adapted["global"]["aspect_ratio"] == 1.05


def test_adapted_program_supersedes_noisy_target_style_pack_fields() -> None:
    from mogu.compose.style_program import merge_style_program_into_style_pack

    base = {
        "schema_version": "style-program/1.0",
        "master_id": "base", "script": "running", "glyph_count": 900,
        "posture": {"top_bottom_ratio": 0.95, "left_right_taper": 0.90, "global_tilt_deg": -1.0},
        "bowing": {"median": 0.01, "mad": 0.04},
        "global": {"aspect_ratio": 0.95, "zhonggong_ratio": 0.60, "optical_centroid": [490.0, 500.0]},
        "stroke_primitives": {
            "heng": {
                "thick_thin": 0.40, "entry_w": 0.80, "exit_w": 0.80, "angle": -5.0,
                "width": 80.0, "dry": 0.20, "silk": 0.30,
                "entry_style": {"lufeng": 0.8, "cangfeng": 0.2},
                "advanced": {"logw": [0.1, 0.2, 0.3, 0.4, 0.5]},
                "n": 900,
            }
        },
    }
    target = {
        "created_from": {"glyph_count": 20},
        "posture_cage": {
            "tl": [0.0, 0.0], "tr": [0.0, 0.0], "br": [0.0, 0.0], "bl": [0.0, 0.0],
            "top_bottom_ratio": 1.20, "left_right_taper": 1.30, "global_tilt_deg": 4.0,
            "sample_count": 20,
        },
        "arch_bowing_coeff": {"median": -0.05, "mad": 0.10, "q10": -0.2, "q90": 0.1},
        "style_tokens": {
            "global": {"aspect_ratio": {"median": 1.20}, "zhonggong_ratio": {"median": 0.40}},
            "by_stroke_kind": {
                "heng": {
                    "n": 20,
                    "thick_thin_ratio": {"median": 0.80},
                    "entry_width_ratio": {"median": 0.40},
                    "exit_width_ratio": {"median": 1.20},
                    "chord_angle_deg": {"median": 8.0},
                    "width_mean_em": {"median": 120.0},
                    "dryness_mean": {"median": 0.50},
                    "flying_silk_strength": {"median": 0.60},
                    "entry_style": {"lufeng": 0.1, "cangfeng": 0.9},
                    "entry_style_posterior": {"mean": {"lufeng": 0.1, "cangfeng": 0.9}, "alpha": 20.0},
                }
            },
            "advanced": {
                "by_stroke_kind": {
                    "heng": {"log_width_legendre": [{"median": v} for v in (0.9, 0.9, 0.9, 0.9, 0.9)]}
                }
            },
        },
    }
    adapted, _deltas, _ = adapt_style_program_residual(
        base, target, target_master_id="target", shrinkage_k=80.0
    )
    merged = merge_style_program_into_style_pack(target, adapted)
    tok = merged["style_tokens"]["by_stroke_kind"]["heng"]
    # Adapted shrunk values supersede noisy measured values from the small master.
    assert 0.40 < tok["thick_thin_ratio"]["median"] < 0.80
    assert 0.40 < tok["entry_width_ratio"]["median"] < 0.80
    assert 80.0 < tok["width_mean_em"]["median"] < 120.0
    assert 0.20 < tok["dryness_mean"]["median"] < 0.50
    assert tok["entry_style"]["cangfeng"] < 0.9
    assert tok["entry_style_posterior"]["mean"] == tok["entry_style"]
    adv = merged["style_tokens"]["advanced"]["by_stroke_kind"]["heng"]
    assert all(item["median"] < 0.9 for item in adv["log_width_legendre"])
    assert 0.95 < merged["posture_cage"]["top_bottom_ratio"] < 1.20
    assert merged["posture_cage"]["tl"] == [0.0, 0.0]  # measured cage corners preserved
    assert -0.05 < merged["arch_bowing_coeff"]["median"] < 0.01
    assert merged["arch_bowing_coeff"]["q10"] == -0.2
    assert 0.95 < merged["style_tokens"]["global"]["aspect_ratio"]["median"] < 1.20


def test_resolve_base_style_program_follows_adapted_proxy_to_raw_base(tmp_path: Path) -> None:
    from mogu.compose.style_program import resolve_base_style_program

    cache = tmp_path / "cache"
    cache.mkdir()
    base = compile_style_program(
        _sample_style_pack("base_kai", 9000, tilt=-0.5, tt=0.45),
        master_id="m_base_kai", script="kai",
    )
    small_sp = _sample_style_pack("tiny_kai", 120, tilt=-1.7, tt=0.33)
    adapted, _d, _ = adapt_style_program_residual(
        base, small_sp, target_master_id="m_tiny_kai", shrinkage_k=120.0
    )
    (cache / "m_base_kai_style_program.json").write_text(json.dumps(base), encoding="utf-8")
    (cache / "m_tiny_kai_style_program.json").write_text(json.dumps(adapted), encoding="utf-8")
    # A new target must use the raw 9000-glyph base, not the 120-glyph proxy.
    found = resolve_base_style_program(
        master_id="m_new_kai", script="kai", cache_root=cache, layer2_dir=None
    )
    assert found is not None
    assert found["master_id"] == "m_base_kai"
    assert found["glyph_count"] == 9000


def test_direct_builder_adapts_small_master_from_layer2_family_program(tmp_path: Path) -> None:
    from mogu.font.builder import build_ttf_font
    from mogu.stats.canonical_medians import canonical_skeleton_strokes

    cfg = _tmp_cfg(tmp_path)
    base_pack = _sample_style_pack("base_kai", 9000, tilt=-0.5, tt=0.45)
    base_dir = cfg.paths.layer2_dir / "m_base_kai"
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "style_pack.json").write_text(json.dumps(base_pack), encoding="utf-8")
    small_pack = _sample_style_pack("small_kai", 20, tilt=-1.7, tt=0.33)
    ir = {
        "char": "永",
        "script": "kai",
        "glyph_id": "r21-test/永",
        "strokes": canonical_skeleton_strokes("永"),
        "provenance": {"generated_from": "mogu_canonical_medians_fallback", "canonical_fallback": True},
    }
    res = build_ttf_font(
        cfg,
        master_id="m_small_kai",
        glyph_irs=[ir],
        style_pack=small_pack,
        charset="永",
        script="kai",
        build_id="b_direct_adapt",
        fallback_glyph_irs={},
    )
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    sp_m = manifest["style_program"]
    assert sp_m["adapted"] is True
    assert sp_m["base_master_id"] == "m_base_kai"
    assert 0.0 < sp_m["shrinkage_alpha"] < 1.0
    assert sp_m["merged_for_prior"] is True


def test_style_program_carries_partial_evidence_priors() -> None:
    from mogu.compose.style_program import merge_style_program_into_style_pack

    sp = _sample_style_pack("kai_partial", 40, tilt=-1.0, tt=0.4)
    sp["partial_evidence"] = {
        "metrics": {
            "partial_dryness_mean": {"mean": 0.32, "n": 12, "n_eff": 10.5},
            "partial_flying_silk_mean": {"mean": 0.11, "n": 12, "n_eff": 10.5},
        },
        "entry_style_counts": {"cangfeng": 3, "lufeng": 1},
        "face_state_counts": {"cefeng": 2, "zhongfeng": 2},
    }
    prog = compile_style_program(sp, master_id="m_partial_kai", script="kai")
    part = prog["partial"]
    assert part["metrics"]["partial_dryness_mean"]["mean"] == 0.32
    assert part["counts"]["entry_style_counts"]["cangfeng"] == 0.75

    sparse = {"style_tokens": {"by_stroke_kind": {"heng": {"n": 4}}}}
    merged = merge_style_program_into_style_pack(sparse, prog)
    pe = merged["partial_evidence"]
    assert pe["metrics"]["partial_dryness_mean"]["mean"] == 0.32
    assert pe["entry_style_counts"]["cangfeng"] == 0.75
    assert pe["schema_version"]

    # Adapted program blends partial metrics and supersedes noisy target values.
    base = {
        "schema_version": "style-program/1.0",
        "master_id": "base", "script": "kai", "glyph_count": 900,
        "posture": {}, "bowing": {}, "stroke_primitives": {},
        "partial": {"metrics": {"partial_dryness_mean": {"mean": 0.10, "n": 100}}},
    }
    target = {
        "created_from": {"glyph_count": 100},
        "style_tokens": {"by_stroke_kind": {"heng": {"n": 100, "thick_thin_ratio": {"median": 0.4}}}},
        "partial_evidence": {"metrics": {"partial_dryness_mean": {"mean": 0.50, "n": 8, "n_eff": 8}}},
    }
    adapted, _d, _ = adapt_style_program_residual(
        base, target, target_master_id="target", shrinkage_k=100.0
    )
    assert adapted["partial"]["metrics"]["partial_dryness_mean"]["mean"] == 0.30
    merged_adapted = merge_style_program_into_style_pack(target, adapted)
    assert merged_adapted["partial_evidence"]["metrics"]["partial_dryness_mean"]["mean"] == 0.30


def test_canonical_fallback_glyphs_receive_brush_prior_and_are_counted(tmp_path: Path) -> None:
    from mogu.font.builder import build_ttf_font
    from mogu.stats.canonical_medians import canonical_skeleton_strokes

    cfg = _tmp_cfg(tmp_path)
    ir = {
        "char": "永",
        "script": "kai",
        "glyph_id": "r22-test/永",
        "strokes": canonical_skeleton_strokes("永"),
        "provenance": {"generated_from": "mogu_canonical_medians_fallback", "canonical_fallback": True},
    }
    sp = _sample_style_pack("kai_style", 20, tilt=-1.0, tt=0.38)
    sp["style_tokens"]["global"] = {"aspect_ratio": {"median": 1.12}, "zhonggong_ratio": {"median": 0.57}}
    sp["style_tokens"]["by_stroke_kind"]["heng"]["width_mean_em"] = {"median": 75.0}
    sp["style_tokens"]["by_stroke_kind"]["shu"]["width_mean_em"] = {"median": 78.0}
    res = build_ttf_font(
        cfg,
        master_id="m_kai_style",
        glyph_irs=[ir],
        style_pack=sp,
        charset="永",
        script="kai",
        build_id="b_canonical_brush_prior",
        fallback_glyph_irs={},
    )
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    bp = manifest["brush_prior_injection"]
    assert bp["canonical_fallback"]["glyphs"] == 1
    assert bp["canonical_fallback"]["strokes"] >= 3
    assert bp["glyphs_injected"] >= bp["canonical_fallback"]["glyphs"]
    assert bp["strokes_injected"] >= bp["canonical_fallback"]["strokes"]
    fg = manifest["fallback_glyphs"][0]
    assert fg["fallback_source"] == "canonical_medians"
    fsp = fg["fallback_script_profile"]
    # Caller-supplied style_pack must drive canonical fallback geometry/weight even
    # when no layer2 style pack exists on disk.
    assert fsp["source"] == "style_pack"
    assert abs(float(fsp["mean_width_em"]) - 76.5) < 0.1
    assert abs(float(fsp["aspect_target"]) - 1.12) < 1e-3
    assert abs(float(fsp["zhonggong"]) - 0.57) < 1e-3


def test_script_flavor_canonical_ir_restores_measured_mean_width() -> None:
    from mogu.font.builder import _script_flavor_canonical_ir

    ir = {
        "char": "永",
        "script": "kai",
        "strokes": [
            {
                "kind": "heng",
                "centerline_em": [[100.0, 300.0], [500.0, 300.0], [900.0, 300.0]],
                "widths_em": [62.0, 62.0, 62.0],
                "width_mean_em": 62.0,
            },
            {
                "kind": "shu",
                "centerline_em": [[500.0, 100.0], [500.0, 500.0], [500.0, 900.0]],
                "widths_em": [62.0, 62.0, 62.0],
                "width_mean_em": 62.0,
            },
        ],
    }
    profile = {"script": "kai", "width_scale": 0.92, "tip_floor": 0.72, "mean_width_em": 70.94}
    out = _script_flavor_canonical_ir(ir, "kai", profile=profile)
    means = [sum(st["widths_em"]) / len(st["widths_em"]) for st in out["strokes"]]
    got = sum(means) / len(means)
    assert abs(got - 70.94) < 0.8
    # Taper shape is preserved: terminals narrower than interior.
    for st in out["strokes"]:
        assert st["widths_em"][0] < st["widths_em"][1]
        assert abs(st["width_mean_em"] - sum(st["widths_em"]) / len(st["widths_em"])) < 0.1
