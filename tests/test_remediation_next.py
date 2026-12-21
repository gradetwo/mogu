"""Regression tests for the cross-repo mogu<->yanshi contract remediation."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

from PIL import Image
import pytest

from mogu.compose.candidates import collect_and_deduplicate_candidates, extract_energy_fields
from mogu.compose.request_builder import (
    build_style_fit_request,
    convert_mogu_style_pack_to_yanshi_ir,
    yanshi_script_name,
)
from mogu.config import YanshiConfig, load_config
from mogu.ingest.fit_ingest import ingest_fit_run
from mogu.orchestrator.pipelines import (
    _discover_unseen_candidates,
    _find_fit_state,
    _index_residual_reports,
)
from mogu.orchestrator.runner import YanshiFitRunner, _filter_constraints_for_crop
from mogu.store.blobs import BlobStore
from mogu.store.repository import Repository

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_audit_fixes import _make_sample_glyph_ir


def _sample_style_pack() -> dict:
    stat = {"median": 0.5, "mad": 0.05, "q10": 0.4, "q90": 0.6, "n": 12, "n_eff": 9.5}
    return {
        "version": "2.0",
        "created_from": {"glyph_count": 12},
        "source_plate_ids": ["p1", "p2"],
        "material": {
            "median": {"water_load": 0.42, "dry_edge_crispness": 0.3, "tip_ink": 0.9, "size_scale": 1.1, "fitted_nib_angle_deg": 44.0},
            "distribution": {"brush_name": {"langhao": 0.8, "jianhao": 0.2}},
            "n_eff": 7.0,
        },
        "style_tokens": {
            "global": {
                "zhonggong_ratio": stat,
                "aspect_ratio": {**stat, "median": 0.72},
            },
            "by_stroke_kind": {
                "heng": {
                    "n": 12,
                    "width_mean_em": {**stat, "median": 34.0},
                    "chord_angle_deg": stat,
                    "nib_angle_deg": {**stat, "median": 43.0, "identified_rate": 0.9},
                    "nib_ar": {**stat, "median": 0.55, "identified_rate": 0.8},
                    "entry_style": {"exposed_tip": 0.7, "hidden_tip": 0.3},
                    "exit_style": {"return_tip": 0.8},
                    "corner_style": {"round": 0.6},
                    "edge_mode": {"zhongfeng": 0.9},
                }
            },
            "by_component_slot": {
                "氵@0": {
                    "n": 10,
                    "stroke_count": {**stat, "median": 3.0},
                    "width_ratio": {**stat, "median": 0.3},
                    "height_ratio": {**stat, "median": 0.8},
                }
            },
        },
        "radical_prototypes": [],
    }


def _plate_ir_two_glyphs() -> dict:
    def glyph(gid: str, ch: str) -> dict:
        return {
            "glyph_id": gid,
            "char": ch,
            "geometry": {"em_size": 1000, "source_to_em": {"scale_x": 4.0, "scale_y": 4.0, "rotation_deg": 0.0, "shear_x": 0.0, "shear_y": 0.0, "tx": 0.0, "ty": 0.0}},
            "source_crop": {"plate_id": "p", "x": 1, "y": 2, "w": 80, "h": 80, "pad": {"left": 0, "top": 0, "right": 0, "bottom": 0}},
            "strokes": [
                {
                    "stroke_index": 0,
                    "kind": "heng",
                    "component_slot": 0,
                    "confidence": {"geometry": 0.9, "width": 0.9},
                    "centerline": {"knots": [
                        {"x_em": 200.0, "y_em": 300.0, "width_left_em": 20.0, "width_right_em": 20.0},
                        {"x_em": 800.0, "y_em": 300.0, "width_left_em": 20.0, "width_right_em": 20.0},
                    ]},
                    "width_profile": {"samples_s": [0.0, 1.0], "width_left_em": [20.0, 20.0], "width_right_em": [20.0, 20.0]},
                    "tips": {"entry": {"style": "exposed_tip"}, "exit": {"style": "return_tip"}},
                }
            ],
            "quality": {"metrics": {"soft_iou": 0.9, "edge_chamfer_em": 1.5, "skeleton_dist_em": 1.0, "width_rel_err": 0.05, "kinematics_stability": 0.95}},
        }

    return {
        "ir_version": "callig-ir/2.0",
        "kind": "plate",
        "producer": {"system": "yanshi-fit", "version": "0.3.2", "commit": "test", "run_id": "r1", "seed": 1, "config_hash": "h", "created_at": "2026-01-01T00:00:00Z"},
        "source": {"plate_id": "p", "master_id": "m", "work_id": "w", "script": "kaishu", "image_sha256": "abc", "width": 500, "height": 200},
        "material": {"fitted_material": {"brush_name": "langhao", "paper_kind": "xuan_half", "water_load": 0.4, "dry_edge_crispness": 0.3, "ink_floor_luma": 0.0, "tip_ink": 0.9, "belly_ink": 0.7, "size_scale": 1.0}, "side_brush_ratio": 0.0, "confidence": 0.8},
        "plate_stats": {"mean_final_loss": 0.05, "mean_final_iou": 0.9, "mean_final_l1": 0.1, "outer_evaluations": 0, "total_inner_iterations": 0, "elapsed_ms": 1},
        "glyphs": [glyph("m/w/永/0", "永"), glyph("m/w/和/1", "和")],
    }


def test_style_pack_conversion_and_request_contract(tmp_path: Path) -> None:
    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    sp = _sample_style_pack()
    y_sp = convert_mogu_style_pack_to_yanshi_ir(sp, master_id="yanti", script="running")
    assert y_sp is not None
    assert y_sp["schema_version"] == "callig-style-pack/2.0"
    assert y_sp["script"] == "xingshu"
    assert y_sp["master"] == "yanti"
    assert y_sp["total_glyphs"] == 12 and y_sp["accepted_glyphs"] == 12
    assert y_sp["zhonggong_ratio"]["sample_count"] == 12
    assert y_sp["zhonggong_ratio"]["median"] == 0.5
    assert y_sp["aspect_ratio"]["median"] == 0.72
    # missing tokens must NOT masquerade as valid zero-valued samples
    assert y_sp["ink_fill_ratio"]["sample_count"] == 0
    assert y_sp["material"]["fitted_material"]["brush_name"] == "langhao"
    assert y_sp["material"]["fitted_nib_angle_deg"] == 44.0
    heng = y_sp["stroke_kind_distributions"]["heng"]
    assert heng["width_em"]["median"] == 34.0
    assert heng["chord_angle_deg"]["sample_count"] == 12
    assert heng["chord_angle_deg"]["median"] == 0.5
    assert heng["arc_chord_ratio"]["sample_count"] == 0
    assert heng["thick_thin_ratio"]["sample_count"] == 0
    assert heng["dominant_entry_style"] == "exposed_tip"
    assert "0" in y_sp["slot_distributions"]
    assert y_sp["slot_distributions"]["0"]["width_ratio"]["median"] == 0.3
    assert y_sp["created_at"] is None and y_sp["input_files"] == []

    req = build_style_fit_request(cfg, master_id="yanti", char="永", script="running", style_pack_doc=sp)
    assert req["text"] == "永" and "char" not in req
    assert req["master"] == "yanti" and "master_id" not in req
    assert req["script"] == "xingshu"
    assert req["style_pack"]["schema_version"] == "callig-style-pack/2.0"
    assert "request_sha256" in req and "provenance_versions" in req
    # no L2 pack -> explicit JSON null, not a malformed stub object
    req_empty = build_style_fit_request(cfg, master_id="yanti", char="永", script="kai", style_pack_doc={})
    assert req_empty["style_pack"] is None
    assert req_empty["script"] == "kaishu"
    assert yanshi_script_name("cursive") == "caoshu"
    assert yanshi_script_name("clerical") == "lishu"
    assert yanshi_script_name("seal") == "zhuanshu"


def test_extract_energy_fields_handles_yanshi_objects_and_legacy(tmp_path: Path) -> None:
    total, bd = extract_energy_fields({"energy": {"total": 0.43, "struct_e": 0.1, "layout": 0.2, "stroke": 0.3, "radical": 0.1, "smooth": 0.2}})
    assert abs(total - 0.43) < 1e-9 and bd["stroke"] == 0.3 and "total" not in bd
    assert extract_energy_fields({"total_energy": 0.25, "breakdown": {"stroke": 0.5}}) == (0.25, {"stroke": 0.5})
    assert extract_energy_fields({"energy": 0.12})[0] == 0.12

    out = tmp_path / "sf"
    for i in (1, 2):
        d = out / f"cand_{i:03d}"
        d.mkdir(parents=True)
        (d / "ir.json").write_text(json.dumps(_plate_ir_two_glyphs()["glyphs"][0] if False else _make_sample_glyph_ir(script="kai")), encoding="utf-8")
        (d / "energy.json").write_text(json.dumps({"energy": {"total": 0.4 + 0.1 * i, "stroke": 0.2}}), encoding="utf-8")
        img = Image.new("RGB", (32, 32), (255, 255, 255) if i == 1 else (0, 0, 0))
        img.save(d / "render.png")
    kept, dups = collect_and_deduplicate_candidates(out)
    assert len(kept) == 2 and not dups
    assert sorted(round(r.energy, 2) for r in kept) == [0.5, 0.6]
    assert kept[0].energy_breakdown["stroke"] == 0.2


def test_discover_unseen_candidates_accepts_plateir_and_energy_object(tmp_path: Path) -> None:
    out = tmp_path / "sf_out"
    for i in (0, 1):
        (out / "glyphs" / f"{i:03d}").mkdir(parents=True)
        Image.new("RGB", (32, 32), (255, 255, 255) if i == 0 else (10, 10, 10)).save(out / "glyphs" / f"{i:03d}" / "render.png")
    plate = _plate_ir_two_glyphs()
    plate["kind"] = "style_fit"
    plate["glyphs"][0]["style_candidate"] = {"candidate_id": "c01", "initializer": "canonical", "energy": {"total": 0.31, "struct_e": 0.1, "layout": 0.1, "stroke": 0.1, "radical": 0.0, "smooth": 0.0}, "constraints_satisfied": True}
    plate["glyphs"][1]["style_candidate"] = {"candidate_id": "c02", "initializer": "tight", "energy": {"total": 0.55, "struct_e": 0.2, "layout": 0.1, "stroke": 0.2, "radical": 0.0, "smooth": 0.0}, "constraints_satisfied": True}
    (out / "ir.json").write_text(json.dumps(plate), encoding="utf-8")
    kept, dups = _discover_unseen_candidates(out, "永")
    assert len(kept) == 2 and not dups
    by_id = {r.candidate_id: r for r in kept}
    assert abs(by_id["永_c1"].energy - 0.31) < 1e-9
    assert by_id["永_c1"].energy_breakdown["struct_e"] == 0.1
    # split candidate IR is canonical single-glyph, not raw PlateIR
    ir_doc = json.loads(kept[0].ir_path.read_text(encoding="utf-8"))
    assert not (is_plate := ir_doc.get("kind") == "plate")
    assert ir_doc["char"] == "永"


def test_find_fit_state_root_gid_mapping_and_refine_residual_index(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "fit_state.bin").write_bytes(b"state")
    plate = _plate_ir_two_glyphs()
    (run / "plate_ir.json").write_text(json.dumps(plate), encoding="utf-8")
    state_path, raw_gid = _find_fit_state(run, "m/w/永/9")
    assert state_path == run / "fit_state.bin"
    assert raw_gid == "m/w/永/0"
    state_path2, raw_gid2 = _find_fit_state(run, "canon/g/永/9", state_glyph_id="m/w/和/1")
    assert state_path2 == run / "fit_state.bin" and raw_gid2 == "m/w/和/1"

    rdir = run / "glyphs" / "001"
    rdir.mkdir(parents=True)
    (rdir / "residual.json").write_text(json.dumps({"glyph_id": "m/w/和/1", "soft_iou": 0.7, "hotspots": [{"score": 0.44}]}), encoding="utf-8")
    by_gid, by_idx, _ = _index_residual_reports(run)
    assert "m/w/和/1" in by_gid
    assert by_gid["m/w/和/1"]["max_hotspot_residual"] == 0.44
    assert by_idx[1]["glyph_id"] == "m/w/和/1"


def test_filter_constraints_for_curator_keeps_globals_and_char_fallback() -> None:
    doc = {"schema_version": "agent-constraints/1.0", "glyph_id": "m/w/永/0", "char": "永", "stroke_hints": [{"stroke_id": 0, "action": "widen", "ratio": 1.1}], "global_hints": [{"action": "shift_all", "delta_em": [1.0, 0.0]}], "hard_veto": ["no_blank"]}
    assert _filter_constraints_for_crop(doc, entry_glyph_id="m/w/永/0", char="永") is doc
    # no exact entry gid -> canonical char segment fallback
    assert _filter_constraints_for_crop(doc, entry_glyph_id=None, char="永") is doc
    # mismatched crop only receives global fields, never stroke_hints
    other = _filter_constraints_for_crop(doc, entry_glyph_id="m/w/和/0", char="和")
    assert other is not None and other["glyph_id"] == ""
    assert "stroke_hints" not in other and other["global_hints"] and other["hard_veto"] == ["no_blank"]
    # untargeted doc is global for every crop
    global_doc = {"global_hints": [{"action": "shift_all", "delta_em": [0.0, 1.0]}]}
    assert _filter_constraints_for_crop(global_doc, entry_glyph_id="m/w/和/0", char="和") is global_doc


def test_refine_emits_single_weight_map_key_and_state_glyph_id(tmp_path: Path) -> None:
    fake = tmp_path / "fake-yanshi-refine"
    fake.write_text(
        f"""#!{sys.executable}
import json, sys
from pathlib import Path
args = sys.argv[1:]
if "--capabilities" in args:
    print(json.dumps({{"fit_plate": True, "fit_single": True, "refine": True, "style_fit": True,
        "out_dir": True, "weight_map": True, "work_id": True, "plate_id": True,
        "subcommands": ["fit-plate", "fit-single", "refine", "style-fit"]}}))
    sys.exit(0)
if "--help" in args or not args:
    print("usage: yanshi-fit fit-plate --image <p> --out-ir <p> --out-dir <d> --work-id <id> --plate-id <id> --weight-map <p> refine", file=sys.stderr)
    sys.exit(0)
if args[0] == "refine":
    out = Path(args[args.index("--out-dir") + 1])
    out.mkdir(parents=True, exist_ok=True)
    plate = {json.dumps(_plate_ir_two_glyphs())}
    (out / "plate_ir.json").write_text(json.dumps(plate), encoding="utf-8")
    (out / "ir.json").write_text(json.dumps(plate), encoding="utf-8")
    (out / "fit_state.bin").write_bytes(b"state2")
    sys.exit(0)
sys.exit(2)
""",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    runner = YanshiFitRunner(YanshiConfig(fit_bin=str(fake), cli_protocol="auto"))
    wm = tmp_path / "wm.png"
    Image.new("L", (16, 16), 128).save(wm)
    run_dir = tmp_path / "refine_run"
    constraints = {"schema_version": "agent-constraints/1.0", "glyph_id": "m/w/永/0", "round": 2, "weight_map_path": str(wm), "stroke_hints": [], "topology_actions": [], "hard_veto": []}
    state_file = tmp_path / "state.bin"
    state_file.write_bytes(b"state")
    res = runner.refine(constraints, run_dir, fit_state_path=state_file, weight_map_path=wm, state_glyph_id="m/w/永/99")
    sent = json.loads((run_dir / "agent_constraints.json").read_text(encoding="utf-8"))
    assert "weight_map_path" not in sent
    assert sent["weight_map"] == str(wm)
    assert sent["glyph_id"] == "m/w/永/99"
    meta = json.loads((run_dir / "refine_meta.json").read_text(encoding="utf-8"))
    assert meta["state_glyph_id"] == "m/w/永/99" and meta["mode"] == "state_refine"
    assert res.state_glyph_id == "m/w/永/99"


def test_refine_ingest_multiglyph_plate_only_updates_target(tmp_path: Path) -> None:
    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
    blobs = BlobStore(cfg.paths.blobs_dir)
    try:
        run = tmp_path / "refine_out"
        run.mkdir()
        plate = _plate_ir_two_glyphs()
        (run / "ir.json").write_text(json.dumps(plate), encoding="utf-8")
        out = ingest_fit_run(
            cfg, repo, blobs, run,
            master_id="m", work_id="w",
            target_glyph_id="m/w/永/0", source_glyph_id="m/w/永/0", allow_update=True,
        )
        assert out["ingested"] == ["m/w/永/0"]
        assert out["failed_glyphs"] == []
        rows = [r for r in repo.query_glyphs(master_id="m") if r.get("work_id") == "w"]
        assert [r["glyph_id"] for r in rows] == ["m/w/永/0"]
    finally:
        repo.close()


def test_transaction_rollback_restores_overwritten_ir_file(tmp_path: Path) -> None:
    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
    try:
        ir1 = _make_sample_glyph_ir(master_id="m", work_id="w", glyph_id="m/w/永/0")
        p = tmp_path / "glyph.json"
        with repo.transaction():
            repo.insert_glyph(ir1, p)
        original = p.read_text(encoding="utf-8")
        ir2 = dict(ir1)
        ir2["quality"] = {**ir1.get("quality", {}), "note": "overwritten-in-failed-tx"}
        with pytest.raises(RuntimeError):
            with repo.transaction():
                repo.insert_glyph(ir2, p)
                raise RuntimeError("boom")
        assert p.read_text(encoding="utf-8") == original
    finally:
        repo.close()