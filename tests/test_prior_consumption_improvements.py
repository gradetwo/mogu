"""Regression tests for physics-prior loading, nib-token fallback, and retrieval augmentation."""
from __future__ import annotations

import json
from pathlib import Path

from mogu.compose.request_builder import build_style_fit_request
from mogu.config import MoguConfig
from mogu.retrieve.index import retrieve_for_char


def _stat(median: float, *, n: int = 5, mad: float = 1.0) -> dict:
    return {"median": median, "mad": mad, "q10": median - mad, "q90": median + mad, "n": n, "n_eff": float(n)}


def test_request_loads_sibling_physics_prior_and_repairs_zero_nib_tokens(tmp_cfg: MoguConfig) -> None:
    master = "m_phys"
    d = tmp_cfg.paths.layer2_dir / master
    (d / "physics_prior_runs").mkdir(parents=True, exist_ok=True)
    style_pack = {
        "schema_version": "master-style-pack/2.0",
        "master_id": master,
        "created_from": {"glyph_count": 100},
        "version": "test",
        "material": {"median": {}, "mad": {}, "distribution": {"brush_name": {}}, "n_eff": 5.0},
        "style_tokens": {
            "global": {"aspect_ratio": _stat(1.0, n=100), "zhonggong_ratio": _stat(0.4, n=100)},
            "by_stroke_kind": {
                "heng": {
                    "width_mean_em": _stat(80.0, n=100),
                    "nib_angle_deg": {"median": 0.0, "mad": 0.0, "q10": 0.0, "q90": 0.0, "sample_count": 0, "identified_rate": 0.0},
                    "nib_ar": {"median": 0.0, "mad": 0.0, "q10": 0.0, "q90": 0.0, "sample_count": 0, "identified_rate": 0.0},
                }
            },
        },
    }
    physics = {
        "schema_version": "physics-prior/1.0",
        "material": {
            "nib_angle_deg": _stat(34.0, n=5, mad=4.0),
            "nib_ar": _stat(0.72, n=5, mad=0.02),
            "water_load": _stat(0.16, n=6, mad=0.05),
        },
        "material_hints": {"water_load": 0.16, "tip_ink": 0.89},
        "sources": {"method": "fit-plate", "sample_count": 6},
    }
    (d / "style_pack.json").write_text(json.dumps(style_pack, ensure_ascii=False), encoding="utf-8")
    (d / "physics_prior_runs" / "physics_prior.json").write_text(json.dumps(physics, ensure_ascii=False), encoding="utf-8")

    req = build_style_fit_request(tmp_cfg, master, "永", "kai")
    assert req["retrieval"].get("physics_prior", {}).get("sample_count") == 6
    heng = req["token_priors"]["by_stroke_kind"]["heng"]
    assert heng["nib_angle_deg"]["median"] == 34.0
    assert heng["nib_angle_deg"]["sample_count"] == 5
    assert heng["nib_angle_deg"]["source"] == "physics_prior_master"
    assert heng["nib_ar"]["median"] == 0.72
    assert heng["nib_ar"]["source"] == "physics_prior_master"
    assert req["material_bounds"]["water_load"]["median"] == 0.16
    assert req["material_bounds"]["water_load"]["source"] == "physics_prior"
    assert req["material_bounds"]["tip_ink"]["median"] == 0.89


def test_retrieval_supplements_style_pack_radicals_and_filters_zero_hit_noise(tmp_cfg: MoguConfig) -> None:
    master = "m_sp_rad"
    d = tmp_cfg.paths.layer2_dir / master
    d.mkdir(parents=True, exist_ok=True)
    style_pack = {
        "master_id": master,
        "radical_prototypes": [
            {
                "radical_key": "又",
                "component_id": "又",
                "component_slot": 0,
                "component_slot_name": "left",
                "stroke_kinds": ["na", "pie"],
                "canonical_centerlines_em": [
                    [[100.0, 100.0], [400.0, 300.0], [700.0, 600.0]],
                    [[600.0, 100.0], [350.0, 400.0], [100.0, 700.0]],
                ],
                "canonical_widths_em": [60.0, 55.0],
                "width_ratio": 0.45,
                "height_ratio": 0.7,
                "aspect_ratio": 1.3,
                "sample_count": 1,
                "mean_iou": 0.84,
            }
        ],
    }
    (d / "style_pack.json").write_text(json.dumps(style_pack, ensure_ascii=False), encoding="utf-8")

    chassis = {
        "char": "欢",
        "ids_operator": "⿰",
        "components": [{"slot": "left", "radical": "又"}, {"slot": "right", "radical": "欠"}],
        "stroke_order_priors": ["na", "pie", "shu", "shu"],
    }
    res = retrieve_for_char(tmp_cfg, master, chassis, script="kai")
    assert res["radical_available"] is True
    assert res["prototype_source"] == "style_pack_radical_prototypes"
    assert len(res["prototypes"]) == 1
    proto = res["prototypes"][0]
    assert proto["component_id"] == "又"
    assert proto["slot"] == "left"
    assert proto["matched_slot"] == "left"
    assert proto["breakdown"]["component_hit"] == 1.0
    assert len(proto["geometry"]["strokes"]) == 2

    # Unmatched chars must return no misleading zero-hit prototypes.
    unmatched = {"char": "九", "ids_operator": "single", "components": [{"slot": "single", "radical": "九"}], "stroke_order_priors": ["shu", "heng"]}
    res2 = retrieve_for_char(tmp_cfg, master, unmatched, script="kai")
    assert res2["radical_available"] is False
    assert res2["prototypes"] == []
