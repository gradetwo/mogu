"""Comprehensive unit & integration tests for the P0 -> P1 -> P2 calligraphy roadmap."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image

from mogu.compose.request_builder import convert_mogu_style_pack_to_yanshi_ir
from mogu.config import load_config
from mogu.corpus.active_select import select_golden_exemplars
from mogu.corpus.stroke_geometry import disentangle_junction_graph
from mogu.font.builder import build_ttf_font
from mogu.font.homogenize import (
    compute_enclosure_ratio,
    compute_hybrid_optical_gravity,
    homogenize_glyph_contours,
    optical_face_scale,
)
from mogu.font.outlines import fit_quadratic_bezier_contours
from mogu.stats.alignment import ALLOGRAPH_LIGATURE_RULES, align_strokes_curve_dtw
from mogu.stats.component_templates import adapt_component_cross_slot, map_template_to_box
from mogu.stats.organs import (
    compute_arch_bowing_coeff,
    compute_posture_cage,
    extract_organ_bank,
    extract_role_conditioned_distributions,
)
from mogu.stats.skeleton_export import derive_weight_variant_ir, export_target_skeleton_bank
from mogu.vision.roles.style_critic import (
    render_scaffolded_panel,
    run_batch_style_auditor,
    run_style_critic,
    translate_style_adjustment_to_request,
)


def _sample_ir(char: str = "木", *, bowing: float = 0.0) -> dict[str, Any]:
    return {
        "schema_version": "callig-ir/2.0",
        "glyph_id": f"m1/w1/{char}/0",
        "char": char,
        "script": "kai",
        "provenance": {"provenance_grade": "authentic"},
        "quality": {"confidence": 0.92, "accepted": True, "metrics": {"soft_iou": 0.91}},
        "strokes": [
            {
                "index": 1,
                "kind": "heng",
                "structural_role": "primary",
                "component_slot": 0,
                "entry_style": "square",
                "exit_style": "round",
                "centerline_em": [[120.0, 320.0], [500.0, 310.0], [880.0, 295.0]],
                "width_left_em": [26.0, 18.0, 24.0],
                "width_right_em": [24.0, 18.0, 22.0],
            },
            {
                "index": 2,
                "kind": "shu",
                "structural_role": "frame",
                "component_slot": 0,
                "centerline_em": [[220.0, 200.0], [220.0 - bowing, 520.0], [220.0, 840.0]],
                "width_left_em": [22.0, 20.0, 22.0],
                "width_right_em": [22.0, 20.0, 22.0],
            },
            {
                "index": 3,
                "kind": "shu",
                "structural_role": "frame",
                "component_slot": 0,
                "centerline_em": [[780.0, 200.0], [780.0 + bowing, 520.0], [780.0, 840.0]],
                "width_left_em": [22.0, 20.0, 22.0],
                "width_right_em": [22.0, 20.0, 22.0],
            },
        ],
    }


def test_p0_organs_role_bowing_and_posture_cage() -> None:
    irs = [_sample_ir("国", bowing=32.0), _sample_ir("日", bowing=28.0)]
    organs = extract_organ_bank(irs)
    assert any(o["organ_class"] == "entry" and o["stroke_kind"] == "heng" for o in organs)
    assert any(o["organ_class"] == "exit" and o["stroke_kind"] == "heng" for o in organs)

    roles = extract_role_conditioned_distributions(irs)
    assert "heng:primary" in roles
    assert roles["heng:primary"]["overhang_ratio"]["median"] > 0.8

    bow_out = compute_arch_bowing_coeff(irs)
    assert bow_out["median"] > 0.02  # 外拓 > 0
    bow_in = compute_arch_bowing_coeff([_sample_ir("国", bowing=-30.0)])
    assert bow_in["median"] < -0.02  # 内擫 < 0

    cage = compute_posture_cage(irs)
    assert cage["sample_count"] == 2
    assert len(cage["tl"]) == 2 and len(cage["br"]) == 2

    # Verify forwarding into Yanshi StylePackIr contract
    y_sp = convert_mogu_style_pack_to_yanshi_ir(
        {
            "material": {"median": {}, "distribution": {}, "n_eff": 2.0},
            "style_tokens": {"global": {}, "by_stroke_kind": {}, "by_component_slot": {}},
            "organ_bank": organs,
            "stroke_role_distributions": roles,
            "arch_bowing_coeff": bow_out,
            "posture_cage": cage,
        },
        master_id="m1",
        script="kai",
    )
    assert y_sp is not None
    assert len(y_sp["organ_prototypes"]) == len(organs)
    assert "heng:primary" in y_sp["stroke_role_distributions"]
    assert y_sp["arch_bowing_coeff"]["median"] > 0.02
    assert y_sp["posture_cage"]["sample_count"] == 2


def test_p1_cross_slot_tps_adaptation_and_radius_conservation() -> None:
    mu_tpl = {
        "char": "木",
        "radical": "木",
        "component_slot_name": "single",
        "stroke_kinds": ["heng", "shu", "pie", "na"],
        "centerlines_norm": [
            [[0.1, 0.35], [0.5, 0.35], [0.9, 0.35]],
            [[0.5, 0.1], [0.5, 0.5], [0.5, 0.95]],
            [[0.5, 0.35], [0.3, 0.6], [0.1, 0.85]],
            [[0.5, 0.35], [0.7, 0.6], [0.9, 0.85]],
        ],
        "widths_em": [42.0, 46.0, 34.0, 38.0],
        "widths_norm": [0.05, 0.055, 0.04, 0.045],
    }
    adapted = adapt_component_cross_slot(mu_tpl, target_slot_name="left")
    assert adapted["stroke_kinds"][3] == "dian"  # na -> dian yielding
    # Spine x should shift rightward (> 0.55)
    assert adapted["centerlines_norm"][1][1][0] > 0.55

    tu_tpl = {
        "char": "土",
        "radical": "土",
        "component_slot_name": "single",
        "stroke_kinds": ["heng", "shu", "heng"],
        "centerlines_norm": [
            [[0.2, 0.4], [0.8, 0.4]],
            [[0.5, 0.1], [0.5, 0.85]],
            [[0.1, 0.85], [0.9, 0.85]],
        ],
        "widths_em": [40.0, 44.0, 42.0],
    }
    tu_left = adapt_component_cross_slot(tu_tpl, target_slot_name="left")
    assert tu_left["stroke_kinds"][2] == "ti"  # bottom heng -> rising ti

    # Narrow box should NOT squash conserved observed width to half
    mapped = map_template_to_box(mu_tpl, [95.0, 110.0, 420.0, 890.0], slot_index=0, target_slot_name="left")
    assert mapped[1]["width_mean_em"] >= 40.0


class _DummyVLM:
    def generate_json(self, *, prompt: str, images: list[Path], role: str) -> dict[str, Any]:
        if role == "batch_style_auditor":
            return {"flagged_cells": ["A2"], "reasons": {"A2": "choked counter"}, "batch_pass": False}
        return {
            "needs_adjustment": True,
            "component_adjust": [{"slot": "right", "action": "move_closer", "severity": "strong"}],
            "stroke_role_adjust": [{"target": "primary_heng", "action": "extend_wings"}],
            "whitespace_fix": [{"region": "top_inner", "action": "open_counter"}],
        }


def test_p1_batch_style_auditor_and_style_critic_translation(tmp_path: Path) -> None:
    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    ref_p = tmp_path / "ref.png"
    for p in (img_a, img_b, ref_p):
        Image.new("RGB", (128, 128), (255, 255, 255)).save(p)

    scaf = render_scaffolded_panel(img_a, tmp_path / "scaf.png", ir_doc=_sample_ir("木"))
    assert scaf.exists()

    batch = run_batch_style_auditor(
        _DummyVLM(),
        [{"char": "永", "render_path": img_a}, {"char": "和", "render_path": img_b}],
        [ref_p],
        tmp_path,
    )
    assert batch["flagged_chars"] == ["和"]
    assert batch["passed_chars"] == ["永"]

    adj = run_style_critic(_DummyVLM(), char="和", render_path=img_b, ref_images=[ref_p], out_dir=tmp_path)
    assert adj["needs_adjustment"] is True
    req = {"style_strength": 0.5, "weights": {"layout": 0.25}, "style_pack": {"zhonggong_ratio": {"median": 0.55}}}
    upd = translate_style_adjustment_to_request(adj, req)
    assert upd["style_strength"] > 0.5
    assert upd["weights"]["interlock"] > 0.08
    assert upd["weights"]["whitespace"] > 0.06
    assert upd["material_bounds"]["size_scale"] < 1.0


def test_p2_optical_homogenization_bezier_and_calt_ttf_build(tmp_path: Path) -> None:
    box_contour = [[[200.0, 200.0], [800.0, 200.0], [800.0, 800.0], [200.0, 800.0]]]
    assert compute_enclosure_ratio(box_contour) > 0.95
    assert optical_face_scale(3, 0.98) < optical_face_scale(20, 0.45)

    gx, gy = compute_hybrid_optical_gravity(box_contour)
    assert abs(gx - 500.0) < 25.0 and abs(gy - 500.0) < 25.0

    hom = homogenize_glyph_contours(box_contour, char="口", stroke_count=3, is_authentic=False)
    assert len(hom) == 1 and len(hom[0]) == 4

    # Smooth circle polygon should produce quadratic off-curve control points
    angles = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    circle = [[[500.0 + 250.0 * float(np.cos(a)), 500.0 + 250.0 * float(np.sin(a))] for a in angles]]
    q_rings = fit_quadratic_bezier_contours(circle, cusp_angle_deg=55.0, max_err_upm=1.0)
    assert len(q_rings) == 1
    assert any(not pt[2] for pt in q_rings[0])  # contains off-curve quadratic control points

    # Build TTF with homogenize=True and real alt_glyph_irs -> verify GSUB calt compiled
    import dataclasses
    cfg = load_config(None)
    cfg = dataclasses.replace(cfg, paths=dataclasses.replace(cfg.paths, os_v2=tmp_path))
    base_ir = _sample_ir("日")
    alt_ir = _sample_ir("日", bowing=18.0)
    res = build_ttf_font(
        cfg,
        master_id="test_calt",
        glyph_irs=[base_ir],
        build_id="calt_b1",
        homogenize=True,
        alt_glyph_irs={"日": alt_ir},
    )
    assert res.ttf_path.exists()
    tt = TTFont(str(res.ttf_path))
    assert "GSUB" in tt
    tags = {fr.FeatureTag for fr in tt["GSUB"].table.FeatureList.FeatureRecord}
    assert {"calt", "vert", "vrt2"} <= tags
    assert any(g.endswith(".alt1") for g in tt.getGlyphOrder())


def test_p2_junction_disentanglement_and_curve_dtw() -> None:
    # Synthetic X-crossing skeleton with elevated EDT at junction center
    skel = np.zeros((64, 64), dtype=np.uint8)
    cv2.line(skel, (8, 32), (56, 32), 1, 1)
    cv2.line(skel, (32, 8), (32, 56), 1, 1)
    edt = np.full((64, 64), 3.0, dtype=np.float32)
    edt[30:35, 30:35] = 8.0  # junction ink-blob spike
    segs = disentangle_junction_graph(skel, edt)
    assert any(s.get("bridged") for s in segs)
    # Bridged center radii must be interpolated (~3.0), never retaining the 8.0 junction spike
    for s in segs:
        if s.get("bridged"):
            assert max(s["radii"]) < 4.5

    assert "氵" in ALLOGRAPH_LIGATURE_RULES
    kai_shui = [
        {"kind": "dian", "centerline_em": [[200, 150], [260, 210]]},
        {"kind": "dian", "centerline_em": [[170, 420], [230, 480]]},
        {"kind": "ti", "centerline_em": [[180, 780], [270, 620]]},
    ]
    cursive_shui = [
        {"kind": "wan", "centerline_em": [[200, 150], [250, 220], [180, 450], [200, 760], [270, 620]]},
    ]
    aligned = align_strokes_curve_dtw(kai_shui, cursive_shui)
    assert aligned["distance"] < 120.0
    assert aligned["dtw_distance"] == aligned["distance"]
    assert len(aligned["consensus_points"]) > 10


def test_p2_active_golden_selector_and_skeleton_export_weights(tmp_path: Path) -> None:
    chassis = [
        {"char": "林", "structure_op": "⿰", "components": [{"radical": "木", "slot": "left"}, {"radical": "木", "slot": "right"}], "stroke_kinds": ["heng", "shu", "pie", "dian"], "stroke_roles": ["secondary", "frame", "secondary", "secondary"]},
        {"char": "明", "structure_op": "⿰", "components": [{"radical": "日", "slot": "left"}, {"radical": "月", "slot": "right"}], "stroke_kinds": ["shu", "zhe", "heng"], "stroke_roles": ["frame", "frame", "primary"]},
        {"char": "国", "structure_op": "⿴", "components": [{"radical": "囗", "slot": "outer"}, {"radical": "玉", "slot": "inner"}], "stroke_kinds": ["shu", "zhe", "heng"], "stroke_roles": ["frame", "frame", "primary"]},
    ]
    sel = select_golden_exemplars(chassis, k=2)
    assert len(sel["chars"]) == 2
    assert sel["coverage"]["radicals_covered"] >= 3

    ir = _sample_ir("木")
    bold_ir = derive_weight_variant_ir(ir, gamma=0.30, alpha=1.2, weight_label="Bold")
    # Endpoints (s=0, s=1) remain unchanged (cusp-preserving), while middle belly thickens!
    assert bold_ir["strokes"][0]["width_left_em"][0] == ir["strokes"][0]["width_left_em"][0]
    assert bold_ir["strokes"][0]["width_left_em"][-1] == ir["strokes"][0]["width_left_em"][-1]
    assert bold_ir["strokes"][0]["width_left_em"][1] > ir["strokes"][0]["width_left_em"][1]

    out_jsonl = tmp_path / "target_style_skeleton.jsonl"
    summary = export_target_skeleton_bank([ir, bold_ir], out_jsonl, master_id="m1", script="kai")
    assert summary["exported_count"] == 2
    assert out_jsonl.exists()
    rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows[0]["schema_version"] == "target-skeleton-bank/2.0"
    assert rows[0]["source"] == "authentic_direct"
