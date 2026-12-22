"""Tests for robust stats, L1 skeleton degeneracy audit, L2 style_pack, and retrieval."""

from __future__ import annotations

import json
from pathlib import Path

from mogu.config import MoguConfig
from mogu.retrieve.index import retrieve_for_char
from mogu.stats.category import audit_category_skeleton, build_category_skeleton
from mogu.stats.master_style import build_master_style_pack
from mogu.stats.radical import build_radical_bank
from mogu.stats.robust import empirical_bayes_shrink, weighted_mad, robust_z_scores, weighted_median
from mogu.store.repository import Repository

from .conftest import make_sample_ir, save_ir_to_repo


def test_robust_stats_and_shrinkage() -> None:
    assert abs(weighted_median([10.0, 20.0, 100.0], [1.0, 1.0, 0.1]) - 15.0) < 6.0
    z = robust_z_scores([10.0, 10.2, 9.8, 10.1, 9.9, 100.0])
    assert z[-1] > 3.5
    assert weighted_mad([10.0, 10.2, 9.8, 10.1, 9.9]) > 0.0
    shrunk, w = empirical_bayes_shrink(observed_val=80.0, prior_val=40.0, n_eff=5.0, prior_strength=25.0)
    assert 40.0 < shrunk < 80.0
    assert 0.0 < w < 0.25


def test_l1_skeleton_build_and_degeneracy_auditor(tmp_cfg: MoguConfig, tmp_repo: Repository) -> None:
    chassis_path = tmp_cfg.paths.layer0_dir / "chassis_10k.jsonl"
    chars = [
        ("永", "⿱", [{"slot": "top", "radical": "丶", "bbox_em": [350, 80, 650, 260]}, {"slot": "bottom", "radical": "水", "bbox_em": [120, 260, 880, 920]}], ["dian", "heng", "shu", "pie", "na"]),
        ("明", "⿰", [{"slot": "left", "radical": "日", "bbox_em": [80, 120, 440, 860]}, {"slot": "right", "radical": "月", "bbox_em": [480, 100, 920, 900]}], ["shu", "heng", "heng", "pie", "heng"]),
        ("国", "⿴", [{"slot": "outer", "radical": "囗", "bbox_em": [80, 80, 920, 920]}, {"slot": "inner", "radical": "玉", "bbox_em": [220, 220, 780, 780]}], ["shu", "heng", "heng", "shu", "heng"]),
        ("和", "⿰", [{"slot": "left", "radical": "禾", "bbox_em": [80, 100, 520, 900]}, {"slot": "right", "radical": "口", "bbox_em": [550, 280, 900, 720]}], ["pie", "heng", "shu", "pie", "dian"]),
        ("一", "single", [{"slot": "single", "radical": "一", "bbox_em": [100, 420, 900, 580]}], ["heng"]),
    ]
    lines = []
    for ch, op, comps, kinds in chars:
        lines.append(
            json.dumps(
                {
                    "char": ch,
                    "unicode": f"U+{ord(ch):04X}",
                    "ids": ch,
                    "ids_operator": op,
                    "components": comps,
                    "stroke_count": len(kinds),
                    "stroke_order_priors": kinds,
                },
                ensure_ascii=False,
            )
        )
    chassis_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    save_ir_to_repo(tmp_cfg, tmp_repo, make_sample_ir(char="永", glyph_id="m1/w1/永/0", script="kai"), accepted=True)
    save_ir_to_repo(tmp_cfg, tmp_repo, make_sample_ir(char="明", glyph_id="m1/w1/明/0", script="kai"), accepted=True)

    res = build_category_skeleton(tmp_cfg, tmp_repo, script="kai", full_charset=True, version="2.0.0")
    assert res["total_chars"] == 5

    skel_jsonl = tmp_cfg.paths.layer1_dir / "kai" / "skeleton.jsonl"
    audit = audit_category_skeleton(skel_jsonl)
    assert audit["passed"] is True, f"Audit failed: {audit}"
    adv_path = tmp_cfg.paths.layer1_dir / "kai" / "advanced_stats.json"
    assert adv_path.exists()
    adv_l1 = json.loads(adv_path.read_text(encoding="utf-8"))
    assert len(adv_l1["feature_keys"]) == 44
    assert len(adv_l1["multivariate"]["mean"]) == 44
    stroke_stats = json.loads((tmp_cfg.paths.layer1_dir / "kai" / "stroke_stats.json").read_text(encoding="utf-8"))
    assert "icc" in stroke_stats["heng"]["chord_angle_deg"]
    assert 2.0 <= stroke_stats["heng"]["chord_angle_deg"]["tau_star"] <= 100.0

    # Regression test: v1-style degenerate entries (all identical zhonggong & single)
    bad_jsonl = tmp_cfg.paths.layer1_dir / "kai" / "bad_skeleton.jsonl"
    bad_rows = [
        {"char": ch, "ids_operator": "single", "zhonggong_ratio": 0.0, "components": [], "strokes": []}
        for ch, *_ in chars
    ]
    bad_jsonl.write_text("\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8")
    bad_audit = audit_category_skeleton(bad_jsonl)
    assert bad_audit["passed"] is False


def test_l2_master_style_pack_and_radical_bank_and_retrieval(tmp_cfg: MoguConfig, tmp_repo: Repository) -> None:
    for i, ch in enumerate(["永", "和", "明", "国"]):
        save_ir_to_repo(
            tmp_cfg,
            tmp_repo,
            make_sample_ir(char=ch, glyph_id=f"ouyangxun/w1/{ch}/{i}", master="ouyangxun", provenance_grade="authentic"),
            accepted=True,
        )
    save_ir_to_repo(
        tmp_cfg,
        tmp_repo,
        make_sample_ir(char="天", glyph_id="ouyangxun/w1/天/9", master="ouyangxun", provenance_grade="authentic", width_scale=12.0),
        accepted=True,
    )
    # Synthetic must NEVER enter stats
    save_ir_to_repo(
        tmp_cfg,
        tmp_repo,
        make_sample_ir(char="地", glyph_id="ouyangxun/w1/地/10", master="ouyangxun", provenance_grade="synthetic"),
        accepted=True,
    )
    # Imitation_A for retrieval penalty test
    save_ir_to_repo(
        tmp_cfg,
        tmp_repo,
        make_sample_ir(char="水", glyph_id="ouyangxun/w2/水/11", master="ouyangxun", provenance_grade="imitation_A"),
        accepted=True,
    )

    sp_res = build_master_style_pack(tmp_cfg, tmp_repo, master_id="ouyangxun", version="2.0.0")
    pack = sp_res
    assert pack["schema_version"] == "1.0"
    assert pack["created_from"]["glyph_count"] <= 5
    # Phase-1 enhancements: 44-D explicit advanced features, shrunk covariance and Dirichlet posteriors.
    adv = pack["style_tokens"]["advanced"]
    assert len(adv["feature_keys"]) == 44
    assert "macro_support_0" in adv["scalars"] and "aerial_energy_mean" in adv["scalars"]
    assert len(adv["multivariate"]["mean"]) == 44
    assert adv["multivariate"]["cov"] and len(adv["multivariate"]["cov"]) == 44
    for kind_entry in pack["style_tokens"]["by_stroke_kind"].values():
        assert "entry_style_posterior" in kind_entry
        assert "exit_style_posterior" in kind_entry

    rad_res = build_radical_bank(tmp_cfg, tmp_repo, master_id="ouyangxun", include_imitation=True)
    assert rad_res["prototype_count"] >= 0

    chassis_rec = {
        "char": "澄",
        "ids_operator": "⿰",
        "components": [{"slot": "left", "radical": "水"}],
        "stroke_order_priors": ["heng", "shu", "na"],
    }
    res_no_imit = retrieve_for_char(tmp_cfg, "ouyangxun", chassis_rec, allow_imitation=False)
    assert all(m["provenance_grade"] != "imitation_A" for m in res_no_imit["prototypes"])

    res_with_imit = retrieve_for_char(tmp_cfg, "ouyangxun", chassis_rec, allow_imitation=True)
    assert isinstance(res_with_imit["prototypes"], list)
