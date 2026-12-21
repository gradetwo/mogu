"""Regression tests for geometric prototypes, WOFF2 export, and review retry."""

from __future__ import annotations

import json
from pathlib import Path

from fontTools.ttLib import TTFont

from mogu.compose.request_builder import build_style_fit_request, convert_mogu_style_pack_to_yanshi_ir
from mogu.config import MoguConfig
from mogu.orchestrator.pipelines import _localize_style_audit_offenders
from mogu.font.builder import build_ttf_font
from mogu.retrieve.index import retrieve_for_char
from mogu.stats.master_style import build_master_style_pack
from mogu.stats.radical import build_radical_bank
from mogu.store.repository import Repository
from mogu.vision.queue import HumanReviewQueue

from .conftest import make_sample_ir, save_ir_to_repo


def test_master_style_pack_harvests_geometric_radical_prototypes(tmp_cfg: MoguConfig, tmp_repo: Repository) -> None:
    ir = make_sample_ir(char="永", glyph_id="m/w/永/0", master="m", provenance_grade="authentic")
    for st in ir["strokes"]:
        st["component_id"] = "水"
        st["component_slot"] = "left"
    save_ir_to_repo(tmp_cfg, tmp_repo, ir, accepted=True)
    pack = build_master_style_pack(tmp_cfg, tmp_repo, master_id="m")
    protos = pack.get("radical_prototypes") or []
    assert protos, "style_pack must embed real radical geometry, not only a bank ref"
    p = protos[0]
    assert p["component_id"] == "水" and p["component_slot"] == "left"
    assert len(p["canonical_centerlines_em"]) == len(ir["strokes"])
    assert len(p["canonical_widths_em"]) == len(ir["strokes"])
    assert len(p["canonical_centerlines_em"][0][0]) == 2

    y_sp = convert_mogu_style_pack_to_yanshi_ir(pack, master_id="m", script="kai")
    assert y_sp is not None and y_sp["radical_prototypes"]
    yp = y_sp["radical_prototypes"][0]
    assert yp["radical_key"] == "水" and yp["component_slot"] == 0
    assert yp["canonical_centerlines_em"]

    req = build_style_fit_request(tmp_cfg, master_id="m", char="永", script="kai", style_pack_doc=pack)
    assert req["style_pack"]["radical_prototypes"][0]["component_slot"] == 0


def test_retrieval_carries_resampled_radical_geometry(tmp_cfg: MoguConfig, tmp_repo: Repository) -> None:
    ir = make_sample_ir(char="永", glyph_id="m/w/永/0", master="m", provenance_grade="authentic")
    for i, st in enumerate(ir["strokes"]):
        st["component_id"] = "水"
        st["component_slot"] = "left"
        st["stroke_index"] = i + 1
    save_ir_to_repo(tmp_cfg, tmp_repo, ir, accepted=True)
    bank = build_radical_bank(tmp_cfg, tmp_repo, master_id="m")
    assert bank["prototype_count"] == 1
    chassis = {
        "char": "澄",
        "ids_operator": "⿰",
        "components": [{"slot": "left", "radical": "水"}],
        "stroke_order_priors": ["heng", "shu", "na"],
    }
    res = retrieve_for_char(tmp_cfg, "m", chassis, top_k=3)
    assert res["radical_available"] is True
    proto = res["prototypes"][0]
    geom = proto["geometry"]
    assert geom["bbox_em"] and len(geom["strokes"]) == 3
    gs = geom["strokes"][0]
    assert len(gs["centerline_em"]) == 12 and len(gs["widths_em"]) == 12
    assert gs["kind"] == "heng"


def test_font_build_exports_woff2_and_manifest(tmp_cfg: MoguConfig) -> None:
    ir = make_sample_ir(char="永", glyph_id="m/w/永/0", master="m")
    res = build_ttf_font(tmp_cfg, master_id="m", glyph_irs=[ir], charset="all")
    web_path = res.woff2_path or res.woff_path
    assert web_path is not None and web_path.exists()
    assert res.woff2_sha256 or res.woff_sha256
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["capabilities"]["web_woff2_export"] or manifest["capabilities"]["web_woff_export"]
    assert manifest["woff2_path"] or manifest["woff_path"]
    font = TTFont(str(web_path))
    assert font.flavor in ("woff2", "woff")
    font.close()


def test_review_queue_retry_reopens_resolved_item(tmp_path: Path) -> None:
    q = HumanReviewQueue(tmp_path / "review_queue.jsonl")
    item = q.enqueue(glyph_id="m/w/永/0", reason="test", evidence_paths=["/tmp/x.png"])
    q.apply_human_verdict(item["item_id"], verdict="revise", note="fix na")
    assert q.list_items(status="resolved")
    reopened = q.retry(item["item_id"], note="retry round 2")
    assert reopened["status"] == "pending" and reopened["retry_count"] == 1
    assert q.list_items(status="pending")[0]["item_id"] == item["item_id"]


def test_style_audit_offender_localization() -> None:
    gids = ["m/u/永/0", "m/u/和/1", "m/u/明/2"]
    mapping = {"m/u/永/0": "永", "m/u/和/1": "和", "m/u/明/2": "明"}
    verdict = {"verdict": "reject", "defects": [
        {"pattern": "na too thin", "affected_chars": ["永", "和"]},
        {"pattern": "explicit", "affected_glyph_ids": ["m/u/明/2", "not-present"]},
    ]}
    assert _localize_style_audit_offenders(verdict, gids, mapping) == gids
    partial = {"defects": [{"affected_chars": ["和"]}]}
    assert _localize_style_audit_offenders(partial, gids, mapping) == ["m/u/和/1"]
    assert _localize_style_audit_offenders({"defects": []}, gids, mapping) == []
