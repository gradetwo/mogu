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


def test_font_build_emits_vertical_gsub_and_synthesizes_alternate(tmp_cfg: MoguConfig) -> None:
    irs = [
        make_sample_ir(char="永", glyph_id="v/w/永/0", master="v"),
        make_sample_ir(char="，", glyph_id="v/w/，/1", master="v"),
    ]
    res = build_ttf_font(tmp_cfg, master_id="v", glyph_irs=irs, charset="永，", build_id="b_vert")
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    caps = manifest["capabilities"]
    assert caps["vertical_gsub_supported"] is True
    assert {"vert", "vrt2"}.issubset(set(caps["vertical_gsub_features"]))
    assert caps["vertical_gsub_substitutions"] >= 1
    tt = TTFont(str(res.ttf_path))
    order = tt.getGlyphOrder()
    assert "uniFE10" in order and "uniFF0C" in order
    tags = {fr.FeatureTag for fr in tt["GSUB"].table.FeatureList.FeatureRecord}
    assert tags == {"vert", "vrt2"}
    # Verify a single-substitution lookup maps U+FF0C glyph to its vertical alternate.
    subst = {}
    for lookup in tt["GSUB"].table.LookupList.Lookup:
        for st in lookup.SubTable:
            if hasattr(st, "mapping"):
                subst.update(st.mapping)
    assert subst.get("uniFF0C") == "uniFE10"


def test_style_fit_request_carries_seed_and_style_strength(tmp_cfg: MoguConfig) -> None:
    req = build_style_fit_request(
        tmp_cfg, master_id="m", char="永", script="kai", seed=104755, style_strength=1.35
    )
    assert req["seed"] == 104755
    assert req["style_strength"] == 1.35
    assert "request_sha256" in req


def test_unseen_pipeline_regenerates_until_style_auditor_passes(tmp_path: Path) -> None:
    import stat
    import sys

    from mogu.orchestrator.runner import YanshiFitRunner
    from mogu.orchestrator.pipelines import run_unseen_pipeline
    from mogu.store.blobs import BlobStore
    from mogu.vision.provider import FixtureVLMProvider
    from mogu.config import YanshiConfig

    from .conftest import make_sample_ir

    cfg = MoguConfig(paths=type("P", (), {})()) if False else None
    from mogu.config import load_config

    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
    blobs = BlobStore(cfg.paths.blobs_dir)
    ir = make_sample_ir(char="永", glyph_id="m/w/永/0", master="m")
    fake_bin = tmp_path / "fake-yanshi"
    fake_bin.write_text(
        f"""#!{sys.executable}
import argparse, json, pathlib
from PIL import Image, ImageDraw
p = argparse.ArgumentParser()
p.add_argument("subcmd")
p.add_argument("--request", required=True)
p.add_argument("--out-dir", required=True)
p.add_argument("--jobs", default="1")
args = p.parse_args()
out = pathlib.Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
ir = json.loads({json.dumps(json.dumps(ir, ensure_ascii=False))})
def make_png(path):
    img = Image.new("RGB", (128, 128), (255, 255, 255))
    ImageDraw.Draw(img).rectangle([32, 32, 96, 96], fill=(15, 15, 15)); img.save(path)
if args.subcmd == "style-fit":
    for idx in (1, 2):
        (out / f"cand_{{idx}}_ir.json").write_text(json.dumps(ir, ensure_ascii=False), encoding="utf-8")
        make_png(out / f"cand_{{idx}}.png")
""",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
    runner = YanshiFitRunner(YanshiConfig(fit_bin=str(fake_bin), cli_protocol="v2_request"))
    ref = tmp_path / "ref.png"
    from PIL import Image
    Image.new("RGB", (64, 64), (255, 255, 255)).save(ref)
    br_prov = FixtureVLMProvider({"blind_rank": {
        "verdict": "pass", "winner": "A",
        "scores": {"overall": 90.0, "structure": 90.0, "style_likeness": 90.0},
        "checklist": {"missing_stroke": False}, "defects": [], "needs_human": False,
        "rationale": "A", "hard_veto": [], "confidence": 0.9,
    }})
    sa_prov = FixtureVLMProvider({"style_auditor": [
        {"verdict": "reject", "scores": {"overall": 60.0, "structure": 65.0, "style_likeness": 55.0},
         "checklist": {"severe_style_mismatch": True}, "hard_veto": ["severe_style_mismatch"],
         "defects": [{"type": "style_mismatch", "severity": "major", "description": "drifting", "affected_chars": ["永"]}],
         "needs_human": False, "rationale": "retry needed", "confidence": 0.9},
        {"verdict": "pass", "scores": {"overall": 92.0, "structure": 91.0, "style_likeness": 93.0},
         "checklist": {"style_drift": False}, "defects": [], "needs_human": False,
         "rationale": "now consistent", "hard_veto": [], "confidence": 0.92},
    ]})
    res = run_unseen_pipeline(
        cfg, repo, blobs, master_id="m", chars=["永"], script="kai",
        runner=runner, blind_rank_provider=br_prov, style_auditor_provider=sa_prov,
        reference_paths=[ref], max_style_retry_rounds=2,
    )
    assert res["state"] == "accepted"
    assert res["audit_blocked"] is False
    assert res["retry_rounds"]["永"] == 2
    assert len(res["accepted_glyph_ids"]) == 1
    rows = repo.query_glyphs(master_id="m", char="永")
    assert len(rows) == 1 and rows[0]["accepted"] == 1
    repo.close()


def test_plate_adapter_accepts_real_yanshi_ir_version_2_0(tmp_cfg: MoguConfig) -> None:
    from mogu.ir.plate_adapter import is_plate_ir, split_plate_ir_to_glyph_irs

    glyph = make_sample_ir(char="永", glyph_id="y/plate_g0", master="m", work="w")
    plate = {
        "ir_version": "2.0",
        "producer": {"name": "yanshi-fit", "version": "0.3.2", "run_id": "r1"},
        "source": {"plate_id": "p1", "image_sha256": "abc", "script": "kaisu"},
        "plate_stats": {"mean_final_iou": 0.9},
        "glyphs": [glyph],
    }
    assert is_plate_ir(plate) is True
    docs = split_plate_ir_to_glyph_irs(plate, default_master_id="m", default_work_id="w")
    assert len(docs) == 1
    assert docs[0]["schema_version"] == "callig-ir/2.0"
    assert docs[0]["char"] == "永"


def test_fit_ingest_blocks_topology_mismatch(tmp_cfg: MoguConfig, tmp_repo: Repository, tmp_blobs: BlobStore) -> None:
    from mogu.ingest.fit_ingest import ingest_fit_run

    glyph = make_sample_ir(char="山", glyph_id="m/w/山/0", master="m", work="w")
    glyph["quality"] = {"metrics": {
        "soft_iou": 0.9, "topology_ok": False, "topology_count_ok": False,
        "expected_strokes": 3, "actual_strokes": 4,
    }}
    run_dir = tmp_cfg.paths.runs / "bad_topo"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "ir.json").write_text(json.dumps(glyph, ensure_ascii=False), encoding="utf-8")
    summary = ingest_fit_run(tmp_cfg, tmp_repo, tmp_blobs, run_dir=run_dir, master_id="m", work_id="w")
    assert summary["ingested"] == []
    assert summary["failed_glyphs"]
    assert "topology_validation_failed" in str(summary["failed_glyphs"][0])


def test_raster_qa_flags_structural_defects(tmp_path: Path) -> None:
    from mogu.font.render import verify_ttf_raster_ink

    cfg = MoguConfig(
        paths=type("P", (), {"root": tmp_path})(),
    ) if False else None
    from mogu.config import load_config

    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    irs = [make_sample_ir(char="永", glyph_id="v/w/永/0", master="v")]
    res = build_ttf_font(cfg, master_id="v", glyph_irs=irs, charset="永", build_id="b_struct")
    # Pretend IR declares a topology mismatch -> raster QA must surface it even when ink is non-blank.
    bad_irs = [dict(irs[0])]
    bad_irs[0]["quality"] = {"metrics": {"expected_strokes": 4, "actual_strokes": 3, "topology_count_ok": False}}
    check = verify_ttf_raster_ink(res.ttf_path, chars=["永"], glyph_irs=bad_irs)
    assert check["blank_count"] == 0
    assert "topology_count_mismatch" in check["structural_issues"].get("永", [])
    assert check["passed"] is False


def test_vertical_punctuation_orientation_and_corner_quotes(tmp_path: Path) -> None:
    from fontTools.ttLib import TTFont
    from mogu.config import load_config
    from mogu.font.builder import _rotate_contours_for_vertical, build_ttf_font

    # Horizontal bar from (100, 480) to (900, 520): wide, short.
    horiz_bar = [[(100.0, 480.0), (900.0, 480.0), (900.0, 520.0), (100.0, 520.0)]]

    # 1. Corner quote 「 (0x300C): rotated 90° CW -> becomes tall & narrow, centered in em box.
    rot_quote = _rotate_contours_for_vertical(horiz_bar, upm=1000, src_cp=0x300C)[0]
    xs = [p[0] for p in rot_quote]
    ys = [p[1] for p in rot_quote]
    assert (max(ys) - min(ys)) > (max(xs) - min(xs)) * 5
    assert abs((min(xs) + max(xs)) / 2 - 500.0) < 1e-3
    assert abs((min(ys) + max(ys)) / 2 - 500.0) < 1e-3
    assert min(xs) >= 0.0 and max(xs) <= 1000.0 and min(ys) >= 0.0 and max(ys) <= 1000.0

    # 2. Comma ， (0xFF0C): stays upright (wide > tall) and shifts to upper-right quadrant.
    rot_comma = _rotate_contours_for_vertical(horiz_bar, upm=1000, src_cp=0xFF0C)[0]
    cxs = [p[0] for p in rot_comma]
    cys = [p[1] for p in rot_comma]
    assert (max(cxs) - min(cxs)) > (max(cys) - min(cys)) * 5
    assert (min(cxs) + max(cxs)) / 2 > 600.0
    assert (min(cys) + max(cys)) / 2 < 350.0

    # 3. Exclamation ！ (0xFF01): stays upright and centered.
    rot_excl = _rotate_contours_for_vertical(horiz_bar, upm=1000, src_cp=0xFF01)[0]
    exs = [p[0] for p in rot_excl]
    eys = [p[1] for p in rot_excl]
    assert (max(exs) - min(exs)) > (max(eys) - min(eys)) * 5
    assert abs((min(exs) + max(exs)) / 2 - 500.0) < 1e-3
    assert abs((min(eys) + max(eys)) / 2 - 500.0) < 1e-3

    # 4. End-to-end TTF build includes 「 -> uniFE41 in GSUB vert/vrt2.
    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    irs = [
        make_sample_ir(char="「", glyph_id="v/w/q/0", master="v"),
        make_sample_ir(char="，", glyph_id="v/w/c/0", master="v"),
        make_sample_ir(char="！", glyph_id="v/w/e/0", master="v"),
    ]
    res = build_ttf_font(cfg, master_id="v", glyph_irs=irs, charset="「，！", build_id="b_vert_punct")
    tt = TTFont(str(res.ttf_path))
    assert "GSUB" in tt
    gsub = tt["GSUB"].table
    tags = {fr.FeatureTag for fr in gsub.FeatureList.FeatureRecord}
    assert {"vert", "vrt2"}.issubset(tags)
    mapping: dict[str, str] = {}
    for lookup in gsub.LookupList.Lookup:
        for st in lookup.SubTable:
            mapping.update(getattr(st, "mapping", {}))
    assert mapping.get("uni300C") == "uniFE41"
    assert mapping.get("uniFF0C") == "uniFE10"
    assert mapping.get("uniFF01") == "uniFE15"


def test_human_review_queue_thread_safe_and_corrupt_line_resilient(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from mogu.vision.queue import HumanReviewQueue

    q_path = tmp_path / "queue.jsonl"
    q = HumanReviewQueue(q_path)

    def _worker(idx: int) -> str:
        item = q.enqueue(glyph_id=f"g_{idx}", reason=f"reason_{idx}", evidence_paths=[f"/tmp/e_{idx}.png"])
        if idx % 2 == 0:
            q.apply_human_verdict(item["item_id"], verdict="pass", note="ok")
        else:
            q.retry(item["item_id"], note="retry")
        return item["item_id"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(_worker, range(24)))

    assert len(set(ids)) == 24
    items = q.list_items(status=None)
    assert len(items) == 24
    resolved = [it for it in items if it["status"] == "resolved"]
    retried = [it for it in items if it["status"] == "pending" and it.get("retry_count") == 1]
    assert len(resolved) == 12
    assert len(retried) == 12

    # Inject a corrupted line and verify queue reads skip it gracefully.
    with q_path.open("a", encoding="utf-8") as fh:
        fh.write("{corrupted_json_line\n")
    items_after = q.list_items(status=None)
    assert len(items_after) == 24


def test_verify_ttf_raster_ink_matches_first_seen_ir_on_duplicates(tmp_path: Path) -> None:
    from mogu.config import load_config
    from mogu.font.render import verify_ttf_raster_ink

    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    good_ir = make_sample_ir(char="永", glyph_id="v/w/永/0", master="v")
    bad_dup_ir = make_sample_ir(char="永", glyph_id="v/w/永/1", master="v")
    bad_dup_ir["quality"] = {"metrics": {"expected_strokes": 5, "actual_strokes": 2, "topology_count_ok": False}}

    res = build_ttf_font(cfg, master_id="v", glyph_irs=[good_ir, bad_dup_ir], charset="永", build_id="b_dup")
    check = verify_ttf_raster_ink(res.ttf_path, chars=["永"], glyph_irs=[good_ir, bad_dup_ir])
    assert check["structural_issues"] == {}
    assert check["passed"] is True


def test_unseen_pipeline_missing_blind_rank_provider_escalates_without_wasted_retries(tmp_path: Path) -> None:
    import stat
    from PIL import Image
    from mogu.config import YanshiConfig, load_config
    from mogu.orchestrator.pipelines import run_unseen_pipeline
    from mogu.orchestrator.runner import YanshiFitRunner

    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    from dataclasses import replace
    cfg = replace(cfg, vision=replace(cfg.vision, model_blind_rank=""))
    repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
    from mogu.store.blobs import BlobStore
    blobs = BlobStore(cfg.paths.blobs_dir)
    ir = make_sample_ir(char="永", glyph_id="m/w/永/0", master="m")
    count_file = tmp_path / "fit_calls.txt"

    fake_bin = tmp_path / "fake_yanshi_count"
    fake_bin.write_text(
        f"""#!/usr/bin/env python3
import argparse, json, pathlib
from PIL import Image, ImageDraw
p = argparse.ArgumentParser()
p.add_argument("subcmd")
p.add_argument("--request", required=True)
p.add_argument("--out-dir", required=True)
p.add_argument("--jobs", default="1")
args = p.parse_args()
with open({json.dumps(str(count_file))}, "a", encoding="utf-8") as fh:
    fh.write("1" + chr(10))
out = pathlib.Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
ir = json.loads({json.dumps(json.dumps(ir, ensure_ascii=False))})
(out / "cand_1_ir.json").write_text(json.dumps(ir, ensure_ascii=False), encoding="utf-8")
img = Image.new("RGB", (64, 64), (255, 255, 255))
ImageDraw.Draw(img).rectangle([16, 16, 48, 48], fill=(15, 15, 15))
img.save(out / "cand_1.png")
""",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
    runner = YanshiFitRunner(YanshiConfig(fit_bin=str(fake_bin), cli_protocol="v2_request"))
    ref = tmp_path / "ref.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(ref)

    res = run_unseen_pipeline(
        cfg, repo, blobs, master_id="m", chars=["永"], script="kai",
        runner=runner, blind_rank_provider=None, style_auditor_provider=None,
        reference_paths=[ref], max_style_retry_rounds=3,
    )
    assert res["escalated_chars"] == ["永"]
    assert res["retry_rounds"]["永"] == 1
    assert len(count_file.read_text(encoding="utf-8").splitlines()) == 1
    repo.close()


def test_unseen_pipeline_concurrent_blind_rank_multi_char(tmp_path: Path) -> None:
    import stat
    from PIL import Image
    from mogu.config import YanshiConfig, load_config
    from mogu.orchestrator.pipelines import run_unseen_pipeline
    from mogu.orchestrator.runner import YanshiFitRunner
    from mogu.vision.provider import FixtureVLMProvider

    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    from dataclasses import replace
    cfg = replace(cfg, yanshi=replace(cfg.yanshi, jobs=3), vision=replace(cfg.vision, max_vlm_concurrency=3))
    repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
    from mogu.store.blobs import BlobStore
    blobs = BlobStore(cfg.paths.blobs_dir)
    base_ir = make_sample_ir(char="永", glyph_id="m/w/永/0", master="m")

    fake_bin = tmp_path / "fake_yanshi_multi"
    fake_bin.write_text(
        f"""#!/usr/bin/env python3
import argparse, json, pathlib
from PIL import Image, ImageDraw
p = argparse.ArgumentParser()
p.add_argument("subcmd")
p.add_argument("--request", required=True)
p.add_argument("--out-dir", required=True)
p.add_argument("--jobs", default="1")
args = p.parse_args()
req = json.loads(pathlib.Path(args.request).read_text(encoding="utf-8"))
ch = req.get("char", "永")
out = pathlib.Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
ir = json.loads({json.dumps(json.dumps(base_ir, ensure_ascii=False))})
ir["char"] = ch
for idx in (1, 2):
    (out / f"cand_{{idx}}_ir.json").write_text(json.dumps(ir, ensure_ascii=False), encoding="utf-8")
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    ImageDraw.Draw(img).rectangle([12 + idx * 4, 12, 50, 50], fill=(15, 15, 15))
    img.save(out / f"cand_{{idx}}.png")
""",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
    runner = YanshiFitRunner(YanshiConfig(fit_bin=str(fake_bin), cli_protocol="v2_request"))
    ref = tmp_path / "ref.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(ref)

    br_prov = FixtureVLMProvider({"blind_rank": {
        "verdict": "pass", "winner": "A",
        "scores": {"overall": 90.0, "structure": 90.0, "style_likeness": 90.0},
        "checklist": {"missing_stroke": False}, "defects": [], "needs_human": False,
        "rationale": "A", "hard_veto": [], "confidence": 0.9,
    }})
    sa_prov = FixtureVLMProvider({"style_auditor": {
        "verdict": "pass", "scores": {"overall": 92.0, "structure": 91.0, "style_likeness": 93.0},
        "checklist": {"style_drift": False}, "defects": [], "needs_human": False,
        "rationale": "consistent", "hard_veto": [], "confidence": 0.92,
    }})

    res = run_unseen_pipeline(
        cfg, repo, blobs, master_id="m", chars=["永", "和", "之"], script="kai",
        runner=runner, blind_rank_provider=br_prov, style_auditor_provider=sa_prov,
        reference_paths=[ref], max_style_retry_rounds=1,
    )
    assert res["state"] == "accepted"
    assert res["escalated_chars"] == []
    assert len(res["accepted_glyph_ids"]) == 3
    for ch in ("永", "和", "之"):
        rows = repo.query_glyphs(master_id="m", char=ch)
        assert len(rows) == 1 and rows[0]["accepted"] == 1
    repo.close()


def test_raster_qa_detects_counter_collapse_without_ir_metadata(tmp_path: Path) -> None:
    from mogu.config import load_config
    from mogu.font.render import verify_ttf_raster_ink

    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    blob_ir = make_sample_ir(char="口", glyph_id="v/w/口/0", master="v")
    # Build a 2D solid ink block (stacked overlapping thick bars filling 200..800 x 200..800) with zero internal holes.
    blob_ir["strokes"] = [
        {
            "stroke_id": idx + 1,
            "kind": "heng",
            "component_slot": 0,
            "centerline_em": [[200.0, y], [500.0, y], [800.0, y]],
            "width_profile": {
                "samples_s": [0.0, 0.5, 1.0],
                "width_left_em": [85.0, 85.0, 85.0],
                "width_right_em": [85.0, 85.0, 85.0],
                "mean_width_em": 170.0,
                "thick_thin_ratio": 1.0,
            },
        }
        for idx, y in enumerate([260.0, 320.0, 380.0, 440.0, 500.0, 560.0, 620.0, 680.0])
    ]
    res = build_ttf_font(cfg, master_id="v", glyph_irs=[blob_ir], charset="口", build_id="b_blob")
    # Pure visual check with glyph_irs=None must detect counter collapse & extreme density via bbox_ink_ratio.
    check = verify_ttf_raster_ink(res.ttf_path, chars=["口"], glyph_irs=None)
    assert check["passed"] is False
    assert check["mean_bbox_ink_ratio"] > 0.72
    issues = check["structural_issues"].get("口", [])
    assert "counter_collapse_suspected" in issues
    assert "ink_density_extreme" in issues


def test_fit_ingest_enqueues_topology_failure_to_human_review_queue(
    tmp_cfg: MoguConfig, tmp_repo: Repository, tmp_blobs: BlobStore
) -> None:
    from mogu.ingest.fit_ingest import ingest_fit_run
    from mogu.vision.queue import HumanReviewQueue

    glyph = make_sample_ir(char="絕", glyph_id="m/w/絕/0", master="m", work="w")
    glyph["quality"] = {
        "metrics": {
            "soft_iou": 0.74,
            "topology_ok": False,
            "topology_count_ok": False,
            "expected_strokes": 12,
            "actual_strokes": 9,
        }
    }
    run_dir = tmp_cfg.paths.runs / "bad_topo_queue"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "ir.json").write_text(json.dumps(glyph, ensure_ascii=False), encoding="utf-8")

    summary = ingest_fit_run(tmp_cfg, tmp_repo, tmp_blobs, run_dir=run_dir, master_id="m", work_id="w")
    assert summary["ingested"] == []
    assert len(summary["failed_glyphs"]) == 1
    assert summary["failed_glyphs"][0]["reason_code"] == "topology_validation_failed"
    assert summary["failed_glyphs"][0]["needs_refit"] is True

    items = HumanReviewQueue(tmp_cfg.paths.review_queue_path).list_items(status="pending")
    assert any(
        it["glyph_id"] == "m/w/絕/0"
        and it["metadata"].get("item_type") == "topology_validation_failed"
        and it["metadata"].get("needs_refit") is True
        and it["metadata"].get("expected_strokes") == 12
        for it in items
    )


def test_vertical_specimen_renders_true_vertical_punctuation_without_libraqm(tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image
    from fontTools.ttLib import TTFont
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font
    from mogu.font.render import render_font_qa_sheets

    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    # Make a tall, narrow bar for 「 (x in [200, 320], y in [200, 800]) so rotating 90 deg CW
    # makes it clearly wider than tall, and a lower-left dot for ， so vertical shift moves it upper-right.
    quote_ir = make_sample_ir(char="「", glyph_id="v/w/q/0", master="v")
    quote_ir["strokes"] = [
        {
            "stroke_id": 0,
            "type": "shu",
            "centerline": [[260.0, 200.0], [260.0, 500.0], [260.0, 800.0]],
            "widths": [60.0, 60.0, 60.0],
        }
    ]
    comma_ir = make_sample_ir(char="，", glyph_id="v/w/c/0", master="v")
    comma_ir["strokes"] = [
        {
            "stroke_id": 0,
            "type": "dian",
            "centerline": [[200.0, 660.0], [260.0, 810.0]],
            "widths": [110.0, 110.0],
        }
    ]
    res = build_ttf_font(cfg, master_id="v", glyph_irs=[quote_ir, comma_ir], charset="「，", build_id="b_vert_vis", inject_basic_glyphs=False)

    # Synthesized vertical presentation forms must be mapped in cmap as well as GSUB vert/vrt2.
    tt = TTFont(str(res.ttf_path))
    cmap = tt.getBestCmap() or {}
    assert cmap.get(0xFE41) == "uniFE41"
    assert cmap.get(0xFE10) == "uniFE10"
    tt.close()

    qa_dir = tmp_path / "qa"
    sheets = render_font_qa_sheets(res.ttf_path, qa_dir)
    vert_img = np.asarray(Image.open(sheets["vertical_path"]).convert("L"))
    # Column 0 is at x = vert_w - 76; row 0 is 「 (U+300C -> U+FE41), row 1 is ， (U+FF0C -> U+FE10).
    col_x = vert_img.shape[1] - 76
    # Row 0 (「 -> ﹁): bounding box should be wider than tall after 90 deg CW rotation.
    cell0 = vert_img[20:84, col_x - 8 : col_x + 56]
    ys0, xs0 = np.nonzero(cell0 < 200)
    assert ys0.size > 0
    w0 = int(xs0.max() - xs0.min() + 1)
    h0 = int(ys0.max() - ys0.min() + 1)
    assert w0 > h0 * 1.4, f"expected rotated vertical quote wider than tall, got w={w0}, h={h0}"

    # Row 1 (， -> ︐): centroid should be in the upper-right half of the 44px em cell.
    cell1 = vert_img[84:140, col_x : col_x + 48]
    ys1, xs1 = np.nonzero(cell1 < 200)
    assert ys1.size > 0
    assert float(xs1.mean()) > 22.0, f"expected vertical comma shifted right, got mean_x={xs1.mean():.1f}"
    assert float(ys1.mean()) < 26.0, f"expected vertical comma shifted up, got mean_y={ys1.mean():.1f}"


def test_parallel_cold_font_build_is_deterministic(tmp_path: Path) -> None:
    from fontTools.ttLib import TTFont
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font

    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    chars = list("永山水口田國龍靜松鶴泉清福壽安寧天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往")
    irs = [make_sample_ir(char=ch, glyph_id=f"p/w/{ch}/0", master="p") for ch in chars]

    cache_a = tmp_path / "cache_a"
    cache_b = tmp_path / "cache_b"
    res_a = build_ttf_font(cfg, master_id="p", glyph_irs=irs, build_id="b_par_a", outline_cache_dir=cache_a)
    res_b = build_ttf_font(cfg, master_id="p", glyph_irs=irs, build_id="b_par_b", outline_cache_dir=cache_b)

    assert res_a.compiled_count == len(chars)
    assert res_b.compiled_count == len(chars)
    assert res_a.cache_hits == 0 and res_b.cache_hits == 0

    tt_a = TTFont(str(res_a.ttf_path))
    tt_b = TTFont(str(res_b.ttf_path))
    assert tt_a.getGlyphOrder() == tt_b.getGlyphOrder()
    assert tt_a.getBestCmap() == tt_b.getBestCmap()
    tt_a.close()
    tt_b.close()


def test_small_cjk_punctuation_not_dropped_by_hanzi_min_area_ratio(tmp_path: Path) -> None:
    from fontTools.ttLib import TTFont
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font

    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    dunhao = make_sample_ir(char="、", glyph_id="p/w/dun/0", master="p")
    dunhao["strokes"] = [
        {"stroke_id": 0, "type": "dian", "centerline": [[220.0, 720.0], [285.0, 795.0]], "widths": [55.0, 65.0]}
    ]
    colon = make_sample_ir(char="：", glyph_id="p/w/col/0", master="p")
    colon["strokes"] = [
        {"stroke_id": 0, "type": "dian", "centerline": [[490.0, 340.0], [510.0, 360.0]], "widths": [72.0, 72.0]},
        {"stroke_id": 1, "type": "dian", "centerline": [[490.0, 680.0], [510.0, 700.0]], "widths": [72.0, 72.0]},
    ]
    tiny_hanzi = make_sample_ir(char="永", glyph_id="p/w/bad/0", master="p")
    tiny_hanzi["strokes"] = [
        {"stroke_id": 0, "type": "dian", "centerline": [[500.0, 500.0], [520.0, 520.0]], "widths": [30.0, 30.0]}
    ]

    res = build_ttf_font(cfg, master_id="p", glyph_irs=[dunhao, colon, tiny_hanzi], build_id="b_small_punct")
    assert res.compiled_count == 2
    assert len(res.failed_glyphs) == 1
    assert res.failed_glyphs[0]["char"] == "永"
    tt = TTFont(str(res.ttf_path))
    cmap = tt.getBestCmap() or {}
    assert cmap.get(0x3001) == "uni3001"
    assert cmap.get(0xFF1A) == "uniFF1A"
    assert cmap.get(0xFE11) == "uniFE11"
    assert cmap.get(0xFE13) == "uniFE13"
    tt.close()


def test_yanshi_real_cap_and_corner_style_enums_affect_outline() -> None:
    """Real yanshi IR emits lu_feng/qie_feng/chu_feng/xuan_zhen/yan_wei/round styles."""
    from mogu.font.outlines import stroke_ir_to_polygon

    def _stroke(entry: str, exit_: str, corner: str = "round") -> dict:
        return {
            "kind": "heng",
            "entry_style": entry,
            "exit_style": exit_,
            "corner_style": corner,
            "centerline_em": [[120.0, 500.0], [500.0, 500.0], [880.0, 500.0]],
            "widths_em": [40.0, 40.0, 40.0],
            "width_left_em": [20.0, 20.0, 20.0],
            "width_right_em": [20.0, 20.0, 20.0],
        }

    # 露锋入笔 + 悬针出锋应产生尖头（尖端超出起止中心点），而不是默认圆头。
    pointed = stroke_ir_to_polygon(_stroke("lu_feng", "xuan_zhen"))
    round_poly = stroke_ir_to_polygon(_stroke("cang_feng", "hui_feng"))
    assert max(p[0] for p in pointed) > max(p[0] for p in round_poly)
    assert min(p[0] for p in pointed) < min(p[0] for p in round_poly)
    # 切锋入笔应保留平直斜切刃口（两个 x≈113 的方角），而非圆头的弧形外扩。
    chisel = stroke_ir_to_polygon(_stroke("qie_feng", "chui_lu"))
    assert sum(1 for x, _y in chisel if 110.0 <= x <= 115.0) == 2
    assert min(x for x, _y in round_poly) < min(x for x, _y in chisel)
    # 默认圆转与篆书匀圆不得被折角增强篡改宽度；方折仍局部加粗。
    def _bent(corner: str) -> list[tuple[float, float]]:
        st = _stroke("cang_feng", "hui_feng", corner)
        st["centerline_em"] = [[200.0, 250.0], [200.0, 760.0], [800.0, 760.0]]
        st["widths_em"] = [40.0, 40.0, 40.0]
        st["width_left_em"] = [20.0, 20.0, 20.0]
        st["width_right_em"] = [20.0, 20.0, 20.0]
        return stroke_ir_to_polygon(st)

    round_bent = _bent("round")
    zhuan_bent = _bent("zhuan_uniform")
    square_bent = _bent("square_chisel")
    assert round_bent == zhuan_bent
    assert square_bent != round_bent


def test_sparse_two_stroke_hanzi_not_dropped(tmp_path: Path) -> None:
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font

    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    ba = make_sample_ir(char="八", glyph_id="p/w/ba/0", master="p")
    ba["strokes"] = [
        {"stroke_id": 0, "type": "pie", "centerline": [[420.0, 280.0], [300.0, 560.0], [180.0, 820.0]], "widths": [22.0, 20.0, 16.0]},
        {"stroke_id": 1, "type": "na", "centerline": [[560.0, 300.0], [680.0, 560.0], [800.0, 800.0]], "widths": [20.0, 22.0, 26.0]},
    ]
    res = build_ttf_font(cfg, master_id="p", glyph_irs=[ba], build_id="b_sparse_ba", charset="八")
    assert res.compiled_count == 1 and not res.failed_glyphs


def test_heal_stroke_pinholes_removes_slits_keeps_real_counters():
    from shapely.geometry import box
    from mogu.font.builder import heal_stroke_pinholes

    # Outer 200x200 stroke with one 4x80 dry-brush slit and one 60x60 real counter
    outer = box(0, 0, 200, 200)
    slit = box(20, 20, 24, 100)
    real_counter = box(100, 100, 160, 160)
    poly = outer.difference(slit).difference(real_counter)
    healed = heal_stroke_pinholes(poly)
    assert len(list(healed.interiors)) == 1
    assert abs(healed.interiors[0].length - 240.0) < 1.0


def test_slim_geometry_zero_dead_zone_preserves_medium_stroke_attached_to_thick_blob():
    from shapely.geometry import box
    from shapely.ops import unary_union
    from mogu.font.builder import slim_geometry_zero_dead_zone

    # 120-em thick vertical bar attached to a 32-em medium horizontal bar
    thick_bar = box(0, 0, 120, 400)
    med_bar = box(120, 184, 340, 216)
    g = unary_union([thick_bar, med_bar])
    slimmed = slim_geometry_zero_dead_zone(g, target_sw=35.0)
    # Bounding width must remain intact (medium bar not amputated) and stroke width significantly slimmed
    assert slimmed.bounds[2] - slimmed.bounds[0] >= 325.0
    sw_before = 2.0 * g.area / g.length
    sw_after = 2.0 * slimmed.area / slimmed.length
    assert sw_after < sw_before * 0.65


def test_extract_polygons_flattens_nested_geometry_collection():
    from shapely.geometry import GeometryCollection, LineString, MultiPolygon, box
    from mogu.font.builder import extract_polygons

    p1 = box(0, 0, 100, 100)
    p2 = box(200, 0, 320, 120)
    tiny = box(400, 0, 400.5, 0.5)
    nested = GeometryCollection([MultiPolygon([p1, p2]), LineString([(0, 0), (50, 50)]), tiny])
    out = extract_polygons(nested, min_area=1.0)
    assert len(out) == 2
    assert round(sum(g.area for g in out)) == round(p1.area + p2.area)


def test_audit_font_visual_harmony_catches_collapsed_low_ink_glyph(tmp_path: Path):
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont
    from mogu.config import load_config
    from mogu.font.builder import audit_font_visual_harmony, build_ttf_font

    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    chars = ["家", "着", "后", "否", "被", "速"]
    irs = [make_sample_ir(char=ch, glyph_id=f"p/w/{ord(ch):x}/0", master="p") for ch in chars]
    res = build_ttf_font(cfg, master_id="p", glyph_irs=irs, build_id="b_low_ink_gate", charset="".join(chars))
    tt = TTFont(str(res.ttf_path))
    # Replace '着' with a collapsed 50x50 speck (area=2500 << 14000)
    gname = tt.getBestCmap()[ord("着")]
    pen = TTGlyphPen(tt.getGlyphSet())
    pen.moveTo((450, 450))
    pen.lineTo((450, 500))
    pen.lineTo((500, 500))
    pen.lineTo((500, 450))
    pen.closePath()
    g = pen.glyph()
    g.recalcBounds(tt["glyf"])
    tt["glyf"][gname] = g
    report = audit_font_visual_harmony(tt, "dongpo_running")
    assert report["low_ink_outliers"] >= 1
    assert any(ch == "着" for ch, _ in report["worst_low_ink"])
    assert report["passed"] is False


def test_audit_font_visual_harmony_catches_pinhole_and_oversized():
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from mogu.font.builder import audit_font_visual_harmony

    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder([".notdef", "uni4E2D", "uni5929"])
    fb.setupCharacterMap({0x4E2D: "uni4E2D", 0x5929: "uni5929"})

    def make_rect_glyph(x0, y0, x1, y1, hole=None):
        pen = TTGlyphPen(None)
        # CW outer contour
        pen.moveTo((x0, y0))
        pen.lineTo((x0, y1))
        pen.lineTo((x1, y1))
        pen.lineTo((x1, y0))
        pen.closePath()
        if hole is not None:
            hx0, hy0, hx1, hy1 = hole
            # CCW hole contour
            pen.moveTo((hx0, hy0))
            pen.lineTo((hx1, hy0))
            pen.lineTo((hx1, hy1))
            pen.lineTo((hx0, hy1))
            pen.closePath()
        return pen.glyph()

    # uni4E2D: normal box with a tiny 10x10 = 100 sq em pinhole (< 220)
    # uni5929: oversized 960-wide box (> 930)
    glyphs = {
        ".notdef": TTGlyphPen(None).glyph(),
        "uni4E2D": make_rect_glyph(200, 100, 800, 700, hole=(495, 395, 505, 405)),
        "uni5929": make_rect_glyph(20, 100, 980, 700),
    }
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics({g: (1000, 0) for g in glyphs})
    fb.setupHorizontalHeader(ascent=880, descent=-120)
    fb.setupNameTable({"familyName": "Test", "styleName": "Regular"})
    fb.setupOS2()
    fb.setupPost()
    tt = fb.font
    for gname in glyphs:
        tt["glyf"][gname].recalcBounds(tt["glyf"])

    res = audit_font_visual_harmony(tt, "xuanhe_shoujin")
    assert res["passed"] is False
    assert res["tiny_pinhole_outliers"] == 1
    assert res["oversized_cjk_outliers"] == 1
