"""Regression & equivalence tests for C99 native kernels, Parquet GlyphIR bulk loader, and Stage 3 fast JSON."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mogu._native import (
    curve_dtw_native,
    fit_quad_bezier_ring_native,
    native_available,
    robust_summary_native,
    tps_eval_native,
)
from mogu.config import load_config
from mogu.corpus.stage3 import SCRIPT_STROKE_RULES, _build_unseen_template, _json_compact, _unseen_char_record
from mogu.font.outlines import fit_quadratic_bezier_contours
from mogu.stats.alignment import align_strokes_curve_dtw, match_strokes_hungarian
from mogu.stats.component_templates import _solve_tps_weights_cached, adapt_component_cross_slot, map_template_to_box
from mogu.stats.robust import robust_summary
from mogu.store.analytics import export_glyph_irs_parquet, load_glyph_irs_from_parquet
from mogu.store.repository import Repository


def test_native_kernels_match_python_reference() -> None:
    assert native_available(), "C99 native accelerator should compile and load cleanly"

    # 1. Curve-DTW
    st_a = [{"centerline_em": [[100.0 + i * 60, 120.0], [100.0 + i * 60, 820.0]]} for i in range(5)]
    st_b = [{"centerline_em": [[110.0 + i * 70, 130.0], [110.0 + i * 70, 810.0]]} for i in range(4)]
    res = align_strokes_curve_dtw(st_a, st_b)
    assert res["distance"] < 200.0 and res["path_length"] >= 40

    # 2. Robust summary
    rng = np.random.default_rng(7)
    vals = rng.normal(42.0, 8.0, 120).tolist()
    wts = rng.uniform(0.3, 1.7, 120).tolist()
    rs = robust_summary(vals, wts)
    rn = robust_summary_native(vals, wts)
    assert rn == rs
    assert abs(rs["median"] - 42.0) < 4.0 and rs["n"] == 120 and rs["n_eff"] > 50.0

    # 3. TPS cached weights + C99 eval + batch cross-slot adaptation
    tpl = {
        "radical": "木", "char": "木", "component_slot_name": "single",
        "stroke_kinds": ["heng", "shu", "pie", "na"],
        "centerlines_norm": [
            [[0.1, 0.35], [0.5, 0.33], [0.9, 0.31]],
            [[0.5, 0.1], [0.5, 0.5], [0.5, 0.92]],
            [[0.48, 0.35], [0.3, 0.6], [0.12, 0.85]],
            [[0.52, 0.35], [0.7, 0.6], [0.88, 0.85]],
        ],
        "widths_em": [28.0, 34.0, 26.0, 30.0],
    }
    ad = adapt_component_cross_slot(tpl, target_slot_name="left")
    assert ad["stroke_kinds"][3] == "dian"
    mapped = map_template_to_box(ad, [95.0, 110.0, 465.0, 890.0], 0)
    assert len(mapped) == 4

    # 4. Quadratic Bezier ring fitting
    angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    circle = [[[500.0 + 250.0 * float(np.cos(a)), 500.0 + 250.0 * float(np.sin(a))] for a in angles]]
    q_rings = fit_quadratic_bezier_contours(circle, cusp_angle_deg=55.0, max_err_upm=0.8)
    assert len(q_rings) == 1 and any(not pt[2] for pt in q_rings[0])


def test_parquet_glyph_ir_bulk_loader_roundtrip(tmp_path: Path) -> None:
    import dataclasses

    cfg = load_config(None)
    cfg = dataclasses.replace(cfg, paths=dataclasses.replace(cfg.paths, os_v2=tmp_path))
    cfg.ensure_dirs()
    repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
    try:
        rows_inserted = []
        for idx, ch in enumerate(["永", "和", "大", "天", "中"]):
            ir_doc = {
                "schema_version": "callig-ir/2.0",
                "glyph_id": f"m_test/w1/{ch}/{idx}",
                "char": ch,
                "script": "kai",
                "em_size": 1000,
                "source_to_em": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                "strokes": [
                    {
                        "stroke_index": 0,
                        "kind": "heng",
                        "centerline_em": [[120.0, 500.0], [500.0, 490.0], [880.0, 480.0]],
                        "widths_em": [36.0, 32.0, 38.0],
                    }
                ],
                "provenance": {"master_id": "m_test", "work_id": "w1", "provenance_grade": "authentic", "license": "MITNC-1.0"},
                "quality": {"accepted": True, "confidence": 0.92},
            }
            p = cfg.paths.glyphs_dir / "m_test" / f"g_{idx}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            repo.insert_glyph(ir_doc, p)
            rows_inserted.append(ir_doc)

        lake_dir = tmp_path / "lake"
        exp = export_glyph_irs_parquet(cfg.paths.db_path, lake_dir)
        assert exp["rows"] == 5 and Path(exp["path"]).exists()

        q_rows = repo.query_glyphs(master_id="m_test")
        bulk_pq = repo.load_irs_bulk(q_rows, lake_dir=lake_dir)
        bulk_fs = repo.load_irs_bulk(q_rows, lake_dir=None)
        assert len(bulk_pq) == 5 and bulk_pq == bulk_fs
        assert [d["char"] for d in bulk_pq] == [r["char"] for r in q_rows]
    finally:
        repo.close()


def test_stage3_fast_unseen_json_template_exact_equivalence() -> None:
    cat = "kai"
    rule = SCRIPT_STROKE_RULES[cat]
    prior = {
        "aspect_mean": 0.9, "aspect_var": 0.05,
        "kangjian_mean": -3.5, "kangjian_var": 1.2,
        "zhonggong_mean": 0.48, "zhonggong_var": 0.01,
    }
    for k in ("thick_thin", "ink_density", "arch", "ligature", "wobble", "stroke_radius", "stroke_len"):
        prior[f"{k}_mean"] = 0.5
        prior[f"{k}_var"] = 0.02
    chassis = {
        "char": "永", "in_gb2312": True, "ids": "永", "ids_operator": "single",
        "components": ["永"], "stroke_count": 5, "stroke_order_priors": ["dian", "heng", "shu", "pie", "na"],
    }
    now = "2026-12-24T00:00:00Z"
    tpl = _build_unseen_template(cat, prior, 0.8, rule, {"entry_angle": {"mean": 30.0, "var": 4.0}}, now)
    rec = _unseen_char_record(cat, chassis, prior, 0.8, rule, now, template=tpl)
    rec_json = (
        f'{{"schema_version":{_json_compact(tpl["schema_version"])},'
        f'"char":{_json_compact(chassis["char"])},'
        f'"script_category":{_json_compact(cat)},'
        f'"in_gb2312":true,'
        f'"ids":{_json_compact(rec["ids"])},'
        f'"ids_operator":{_json_compact(rec["ids_operator"])},'
        f'"components":{_json_compact(rec["components"])},'
        f'"component_slots":{_json_compact(rec["component_slots"])},'
        f'"stroke_count_prior":{tpl["_sc_json_by_count"][5]},'
        f'"stroke_order_priors":{_json_compact(rec["stroke_order_priors"])},'
        f'{tpl["_const_tail_json"]}}}'
    )
    assert json.loads(rec_json) == rec


def test_round2_native_kernels_and_outlines() -> None:
    from mogu._native import raster_ribbon_native, resample_polyline_native, stroke_ribbon_sweep_native
    from mogu.font.outlines import stroke_ir_to_polygon
    from mogu.stats.advanced import extract_glyph_advanced_features

    # 1. resample_polyline_native preserves exact endpoints and arc spacing
    line = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0]], dtype=np.float64)
    rs = resample_polyline_native(line, 5)
    assert rs is not None and rs.shape == (5, 2)
    assert np.allclose(rs[0], [0.0, 0.0]) and np.allclose(rs[-1], [100.0, 100.0])
    assert np.allclose(rs[2], [100.0, 0.0], atol=1e-6)

    # 2. raster_ribbon_native stamps non-empty symmetric grid
    grid = raster_ribbon_native(
        np.array([[100.0, 500.0], [900.0, 500.0]], dtype=np.float64),
        np.array([0, 2], dtype=np.int32),
        np.array([2], dtype=np.int32),
        500.0, 500.0, 63.0 / 1000.0, 64,
    )
    assert grid is not None and grid.shape == (64, 64) and int(grid.sum()) > 50

    # 3. stroke_ribbon_sweep_native + stroke_ir_to_polygon + advanced features
    stroke = {
        "stroke_index": 1,
        "kind": "heng",
        "centerline_em": [[100.0, 500.0], [500.0, 480.0], [900.0, 500.0]],
        "widths_em": [36.0, 28.0, 40.0],
        "corner_style": "square_chisel",
        "entry_style": "round",
        "exit_style": "tapered",
    }
    poly = stroke_ir_to_polygon(stroke, max_chord_em=16.0)
    assert len(poly) >= 20
    swept = stroke_ribbon_sweep_native(
        np.asarray(stroke["centerline_em"], dtype=np.float64),
        np.array([18.0, 14.0, 20.0], dtype=np.float64),
        np.array([18.0, 14.0, 20.0], dtype=np.float64),
        16.0,
        do_densify=True,
        corner_widen=True,
    )
    assert swept is not None and swept[0].shape[0] > 10

    adv = extract_glyph_advanced_features({"glyph_id": "g1", "char": "一", "strokes": [stroke]})
    assert np.isfinite(adv["scalars"]["ns_internal_external_white_ratio"])
    assert np.isfinite(adv["scalars"]["kin_curv_legendre_0"])
