from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np

from mogu.corpus.partial_usage import derive_usable_scope, summarize_scopes
from mogu.corpus.repair_agent import should_run_stage0_repair_agent
from mogu.corpus.source_grading import normalize_visual_grade
from mogu.corpus.stage3 import _count_low_geometry_skipped, _geometry_gate_sql, _select_stage3_rows
from mogu.vision.provider import FixtureVLMProvider
from mogu.vision.roles.noise_curator import run_noise_curator
from mogu.vision.roles.repair_critic import run_repair_critic
from mogu.vision.roles.stroke_repair_critic import run_stroke_repair_critic


def _write_crop(path: Path) -> Path:
    img = np.full((128, 128), 245, dtype=np.uint8)
    cv2.rectangle(img, (30, 25), (38, 100), 20, -1)
    cv2.rectangle(img, (30, 55), (95, 63), 20, -1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return path


def _stroke(idx: int, x0: int, y0: int, x1: int, y1: int) -> dict:
    return {
        "stroke_idx": idx,
        "stroke_class": "horizontal",
        "entry_pt": [x0, y0],
        "exit_pt": [x1, y1],
        "body_samples": [[x0, y0], [(x0 + x1) / 2, (y0 + y1) / 2], [x1, y1]],
        "centerline_simplified": [[x0, y0], [x1, y1]],
        "width_samples_em": [18.0, 21.0, 16.0],
        "pressure_envelope": [1.0, 1.1, 0.9],
    }


def test_repair_critic_accepts_clean_candidate_and_rejects_ink_loss(tmp_path: Path):
    crop = _write_crop(tmp_path / "crop.png")
    base = np.zeros((128, 128), dtype=np.uint8)
    base[25:100, 30:38] = 1
    base[55:63, 30:95] = 1
    base[2:5, 2:5] = 1  # speck
    cand = base.copy()
    cand[2:5, 2:5] = 0  # cleaned
    accept_provider = FixtureVLMProvider({
        "repair_critic": {
            "verdict": "accept", "confidence": 0.95, "topology_preserved": True,
            "lost_true_strokes": False, "merged_distinct_strokes": False,
            "removed_real_ink": False, "reason": "removed isolated speck",
        }
    })
    res = run_repair_critic(
        accept_provider, image_path=crop, baseline_mask=base, candidate_mask=cand,
        char="十", script="kai", action="specks", out_dir=tmp_path / "out", glyph_id="g1",
    )
    assert res["verdict"]["verdict"] == "accept"
    assert res["audit"]["panel_path"] and Path(res["audit"]["panel_path"]).exists()

    # Wiping out most of the glyph must be deterministically rejected even if model says accept.
    bad_cand = np.zeros_like(base)
    bad_cand[25:100, 30:38] = 1
    res_bad = run_repair_critic(
        accept_provider, image_path=crop, baseline_mask=base, candidate_mask=bad_cand,
        char="十", script="kai", action="specks", out_dir=tmp_path / "out", glyph_id="g1bad",
    )
    assert res_bad["verdict"]["verdict"] in ("reject", "review")
    assert "lost_ink_ratio_exceeded" in res_bad["audit"]["guard"]["reasons"]


def test_noise_curator_protected_override_is_auditable(tmp_path: Path):
    crop = _write_crop(tmp_path / "crop.png")
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[25:100, 30:38] = 1
    mask[55:63, 30:95] = 1
    mask[80:88, 70:78] = 1  # protected dot component
    # request deleting the main protected dot with override enabled
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    dot_label = int(np.argmin(areas)) + 1
    provider = FixtureVLMProvider({
        "noise_curator": {
            "verdict": "erase", "confidence": 0.9, "erase_components": [dot_label],
            "keep_components": [], "reason": "test override",
        }
    })
    res = run_noise_curator(
        provider, image_path=crop, mask=mask, char="十", script="kai",
        out_dir=tmp_path / "nc", glyph_id="g2",
        prior_decision={"prior_decision": "protected_over_budget_conflict", "prior_protected_component_ids": [dot_label, int(np.argmax(areas)) + 1]},
        allow_protected_override=True, max_protected_overrides=1,
    )
    assert res["verdict"]["verdict"] == "erase"
    assert res["verdict"]["protected_overrides"] == [dot_label]
    res_default = run_noise_curator(
        provider, image_path=crop, mask=mask, char="十", script="kai",
        out_dir=tmp_path / "nc2", glyph_id="g2b",
        prior_decision={"prior_decision": "protected_over_budget_conflict", "prior_protected_component_ids": [dot_label, int(np.argmax(areas)) + 1]},
        allow_protected_override=False,
    )
    assert res_default["verdict"]["verdict"] in ("keep", "review")
    assert res_default["verdict"]["protected_overrides"] == []


def test_stage0_agent_triage_triggers_on_grades_conflicts_and_repair():
    ok, reasons = should_run_stage0_repair_agent(
        base_fields={"quality_grade": "B", "defect_tags_json": '["edge_clipping"]', "ink_components": 3},
        repair_changed=False,
    )
    assert ok and "stage0_grade_non_A" in reasons and any(r.startswith("risk_defect") for r in reasons)
    ok2, reasons2 = should_run_stage0_repair_agent(
        base_fields={"quality_grade": "A", "defect_tags_json": "[]", "ink_components": 2},
        repair_changed=False,
    )
    assert not ok2 and reasons2 == []
    ok3, _ = should_run_stage0_repair_agent(
        base_fields={"quality_grade": "A", "defect_tags_json": "[]", "ink_components": 2},
        repair_changed=True,
    )
    assert ok3


def _make_stage3_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE corpus_stage0 (record_id TEXT PRIMARY KEY, production_eligible INTEGER, provenance_class TEXT)")
    conn.execute("CREATE TABLE corpus_stage2 (record_id TEXT PRIMARY KEY, source_id TEXT, dataset_id TEXT, char TEXT, effective_script TEXT, calligrapher TEXT, quality_grade TEXT, stroke_count INTEGER, structural_json TEXT, style_json TEXT, strokes_z BLOB, status TEXT)")
    conn.execute("CREATE TABLE corpus_morphology (record_id TEXT PRIMARY KEY, morphology_json TEXT)")
    rows = [
        ("r_high", "s1", "d", "十", "kai", None, "A", 2, json.dumps({"geometry_confidence": {"level": "high", "score": 0.9}})),
        ("r_low", "s1", "d", "一", "kai", None, "A", 1, json.dumps({"geometry_confidence": {"level": "low", "score": 0.2}})),
        ("r_none", "s1", "d", "二", "kai", None, "A", 2, json.dumps({})),
    ]
    for rid, src, ds, ch, sc, cal, grade, n, st in rows:
        conn.execute("INSERT INTO corpus_stage0 VALUES (?,?,?)", (rid, 1, "authentic"))
        conn.execute("INSERT INTO corpus_stage2 VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (rid, src, ds, ch, sc, cal, grade, n, st, "{}", b"", "ok"))
    conn.commit()
    return conn


def test_stage3_geometry_gate_filters_low_and_keeps_missing_field():
    conn = _make_stage3_db()
    rows = _select_stage3_rows(conn)
    ids = {r["record_id"] for r in rows}
    assert "r_high" in ids and "r_none" in ids and "r_low" not in ids
    rows_all = _select_stage3_rows(conn, include_low_geometry=True)
    assert {r["record_id"] for r in rows_all} == {"r_high", "r_low", "r_none"}
    assert _count_low_geometry_skipped(conn) == 1
    assert "geometry_confidence.level" in _geometry_gate_sql("duckdb", False)
    assert "json_extract_string" in _geometry_gate_sql("duckdb", False)
    assert "json_extract(" in _geometry_gate_sql("sqlite", False)


def test_partial_scope_derivation_and_stats():
    strokes = [_stroke(0, 0, 0, 100, 0), _stroke(1, 0, 50, 100, 50), _stroke(2, 0, 99, 1, 99)]
    sc = derive_usable_scope(
        "r1", char="二", script="kai", visual_grade="partial_stroke", strokes=strokes,
        explicit_stroke_ids=[0, 1], style_json={"ink_density": 0.3, "flying_white_ratio": 0.1},
    )
    assert sc["usage_mode"] == "stroke_subset"
    assert sc["usable_stroke_ids"] == [0, 1]
    assert len(sc["usable_bboxes_em"]) == 2
    assert sc["detail_samples"]["n_width_samples"] == 6
    sc1 = derive_usable_scope(
        "r2", char="二", script="kai", visual_grade="partial_stroke", strokes=strokes,
    )
    assert sc1["scope_source"] == "derived_stage1_geometry"
    assert sc1["usable_stroke_ids"] == [0, 1]  # tiny fragment excluded
    detail = derive_usable_scope(
        "r3", char="二", script="kai", visual_grade="partial_detail", strokes=strokes,
        style_json={"ink_density": 0.25, "dry_brush_ratio": 0.2},
    )
    assert detail["usage_mode"] == "detail_only" and detail["usable_stroke_ids"] == []
    assert detail["detail_samples"]["ink_tone"]["dry_brush_ratio"] == 0.2
    unusable = derive_usable_scope("r4", char="二", script="kai", visual_grade="unusable", strokes=strokes)
    assert unusable["usage_mode"] == "unusable"
    summary = summarize_scopes([sc, sc1, detail, unusable])
    assert summary["by_visual_grade"]["partial_stroke"] == 2
    assert summary["partial_stroke_with_usable_ids"] == 2
    assert summary["partial_with_width_detail_samples"] >= 3


def test_source_grading_preserves_explicit_partial_scope():
    rec = normalize_visual_grade({
        "record_id": "r1", "visual_grade": "partial_stroke",
        "usable_stroke_ids": [1, 1, -2, "x", 3],
        "usable_bboxes_em": [[0, 0, 10, 10], ["bad"]],
    })
    assert rec["usable_stroke_ids"] == [1, 3]
    assert rec["usable_bboxes_em"] == [[0.0, 0.0, 10.0, 10.0]]


def test_stroke_repair_critic_panel_and_verdict(tmp_path: Path):
    crop = _write_crop(tmp_path / "crop.png")
    strokes = [_stroke(0, 0, 20, 100, 20), _stroke(1, 50, 10, 50, 90)]
    provider = FixtureVLMProvider({
        "stroke_repair_critic": {
            "verdict": "refine", "confidence": 0.8,
            "defects": [{"stroke_id": 0, "kind": "spur", "bbox_em": [40, 10, 60, 40],
                         "param_hint": {"action": "merge_strokes", "other_stroke_id": 1}}],
            "topology_actions": [{"action": "merge_strokes", "stroke_id": 0, "other_stroke_id": 1}],
            "reason": "fractured junction",
        }
    })
    verdict = run_stroke_repair_critic(
        provider, crop_path=crop, strokes=strokes, char="十", script="kai",
        mode="propose", out_dir=tmp_path / "s1", glyph_id="g3",
    )
    assert verdict["verdict"] == "refine"
    assert verdict["topology_actions"][0]["action"] == "merge_strokes"
    assert Path(verdict["inputs"]["panel_path"]).exists()
    provider2 = FixtureVLMProvider({
        "stroke_repair_critic": {
            "verdict": "accept", "confidence": 0.9, "defects": [], "topology_actions": [], "reason": "better joined",
        }
    })
    review = run_stroke_repair_critic(
        provider2, crop_path=crop, strokes=strokes, candidate_strokes=strokes,
        char="十", script="kai", mode="review", out_dir=tmp_path / "s1", glyph_id="g3",
    )
    assert review["verdict"] == "accept"


def test_compute_stage0_agent_reviews_and_can_revert(tmp_path: Path):
    from mogu.corpus.stage01 import compute_stage0_from_crop

    img = np.full((128, 128), 240, dtype=np.uint8)
    cv2.rectangle(img, (30, 25), (36, 100), 150, -1)
    cv2.rectangle(img, (30, 55), (95, 61), 150, -1)
    cv2.rectangle(img, (2, 2), (4, 4), 200, -1)
    img = cv2.GaussianBlur(img, (15, 15), 0)
    accept_provider = FixtureVLMProvider({
        "noise_curator": {"verdict": "clean", "confidence": 0.8, "erase_components": [], "keep_components": [1], "protected_dots": [], "reasons": []},
        "repair_critic": {"verdict": "accept", "confidence": 0.9, "topology_preserved": True, "lost_true_strokes": False, "merged_distinct_strokes": False, "removed_real_ink": False, "reason": "ok"},
    })
    fields, _g, _m = compute_stage0_from_crop(
        img, 0.0, {}, "ds", 128, 128, None,
        repair_agent_provider=accept_provider, repair_agent_out_dir=tmp_path / "s0",
        repair_agent_glyph_id="g_accept", repair_agent_char="十", repair_agent_script="kai",
    )
    mj = json.loads(fields["metrics_json"])
    assert mj["repair_agent"]["status"] == "accepted_deterministic_repair"
    assert mj["repair_agent"]["critic"]["role"] == "repair_critic"

    reject_provider = FixtureVLMProvider({
        "noise_curator": {"verdict": "clean", "confidence": 0.8, "erase_components": [], "keep_components": [1], "protected_dots": [], "reasons": []},
        "repair_critic": {"verdict": "reject", "confidence": 0.9, "topology_preserved": False, "lost_true_strokes": True, "merged_distinct_strokes": False, "removed_real_ink": True, "reason": "agent rejects"},
    })
    fields_rej, _g2, _m2 = compute_stage0_from_crop(
        img, 0.0, {}, "ds", 128, 128, None,
        repair_agent_provider=reject_provider, repair_agent_out_dir=tmp_path / "s0rej",
        repair_agent_glyph_id="g_reject", repair_agent_char="十", repair_agent_script="kai",
    )
    mj2 = json.loads(fields_rej["metrics_json"])
    assert mj2["repair_agent"]["status"] == "reverted_after_agent_reject"
    assert mj2["repair_agent"]["critic"]["guard"]["reasons"]
    assert "repair_candidate_rejected" in mj2


def test_stage1_refine_agent_loop_emits_constraints_and_reviews(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    from mogu.corpus import yanshi_refine as yr

    strokes = [_stroke(0, 0, 20, 100, 20), _stroke(1, 50, 10, 50, 90)]
    row = {
        "record_id": "r1", "source_id": "s1", "dataset_id": "d", "char": "十", "script": "kai",
        "calligrapher": None, "stroke_count": 2, "strokes": strokes, "structural": {},
        "style_json": "{}", "bbox_norm": [0.1, 0.1, 0.9, 0.9], "local_relpath": "img.png",
        "confidence": {"score": 0.2, "expected_strokes": 2, "level": "low"},
    }
    monkeypatch.setattr(yr, "select_low_confidence_rows", lambda *a, **k: [row])
    monkeypatch.setattr(yr, "load_gray_image", lambda p: np.zeros((128, 128), dtype=np.uint8))
    monkeypatch.setattr(yr, "crop_with_bbox", lambda g, b: (np.zeros((128, 128), dtype=np.uint8), 0.0, {}))
    captured: list = []

    def fake_refine(stroke_keypoints, *, crop_image, char, script, out_dir, fit_bin, work_size, passes, constraints_path=None):
        captured.append(constraints_path)
        refined = [dict(s, yanshi_refined=True) for s in stroke_keypoints]
        return {"strokes": refined, "ir_doc": {}, "quality": {"metrics": {"total_loss": 0.2}}, "ir_path": str(Path(out_dir) / "ir.json")}

    monkeypatch.setattr(yr, "refine_stage1_with_yanshi", fake_refine)
    monkeypatch.setattr(yr, "score_stage1_geometry", lambda st, structural, **kw: {"score": 0.8 if any(s.get("yanshi_refined") for s in st) else 0.2, "expected_strokes": 2, "level": "high"})

    calls = {"propose": 0, "review": 0}

    def fake_critic(provider, *, crop_path, strokes, char, script, mode, out_dir, glyph_id, candidate_strokes=None, metrics_before=None, metrics_after=None, round_num=1):
        if mode == "propose":
            calls["propose"] += 1
            return {
                "verdict_id": "p1", "verdict": "refine", "confidence": 0.8,
                "defects": [{"stroke_id": 0, "kind": "broken", "bbox_em": [40, 10, 60, 40],
                             "param_hint": {"action": "merge_strokes", "other_stroke_id": 1}}],
                "topology_actions": [{"action": "merge_strokes", "stroke_id": 0, "other_stroke_id": 1}],
                "reason": "test",
            }
        calls["review"] += 1
        return {"verdict_id": "v1", "verdict": "accept", "confidence": 0.9, "defects": [], "topology_actions": [], "reason": "fixed"}

    monkeypatch.setattr(yr, "run_stroke_repair_critic", fake_critic)
    cfg = SimpleNamespace(yanshi=SimpleNamespace(fit_bin="yanshi-fit"), paths=SimpleNamespace(runs=tmp_path / "runs"))
    dbp = tmp_path / "test.sqlite"
    sqlite3.connect(dbp).close()
    summary = yr.run_refine_low_confidence(
        cfg, db_path=dbp, cache_dir=tmp_path, limit=1, write=False,
        progress=False, agent_provider=object(), agent_rounds=1,
    )
    assert summary["refined"] == 1
    assert calls == {"propose": 1, "review": 1}
    assert captured and Path(captured[0]).exists()
    y_doc = json.loads(Path(captured[0]).read_text(encoding="utf-8"))
    assert y_doc.get("topology_actions"), y_doc
    res0 = summary["results"][0]
    assert res0["agent"]["rounds"][0]["review_verdict"] == "accept"


def test_font_pipeline_yanshi_flagged_auto_repair_loop(tmp_path: Path, tmp_cfg, tmp_repo, monkeypatch):
    from mogu.font import yanshi_qa
    from mogu.orchestrator import pipelines
    from mogu.corpus import bridge as bridge_mod

    master_id = "m_test_repair_auto"
    ir = {
        "schema_version": "callig-ir/2.0", "glyph_id": f"{master_id}/w1/永/0", "char": "永", "script": "kai",
        "provenance": {"master_id": master_id, "work_id": "w1", "calligrapher": "书家甲", "provenance_grade": "authentic"},
        "quality": {"confidence": 0.92, "accepted": True, "metrics": {"soft_iou": 0.9}},
        "strokes": [
            {"index": 1, "kind": "heng", "structural_role": "primary", "component_slot": 0,
             "entry_style": "square", "exit_style": "round",
             "centerline_em": [[180.0, 320.0], [500.0, 310.0], [820.0, 300.0]],
             "width_left_em": [24.0, 20.0, 22.0], "width_right_em": [22.0, 20.0, 22.0]},
            {"index": 2, "kind": "shu", "structural_role": "frame", "component_slot": 0,
             "entry_style": "square", "exit_style": "round",
             "centerline_em": [[500.0, 180.0], [502.0, 520.0], [500.0, 860.0]],
             "width_left_em": [22.0, 20.0, 22.0], "width_right_em": [22.0, 20.0, 22.0]},
        ],
    }
    tmp_repo.insert_glyph(ir, tmp_cfg.paths.glyphs_dir / "test_永.json", validate=False)
    fb = json.loads(json.dumps(ir))
    fb["glyph_id"] = "fallback/永/0"
    fb.setdefault("provenance", {})["source"] = "l1_category_skeleton"
    monkeypatch.setattr(bridge_mod, "load_category_skeleton_irs", lambda *a, **k: [fb])
    monkeypatch.setattr(pipelines, "_executable_available", lambda _bin: True)
    calls = []

    def fake_run_yanshi(ttf_path, **kwargs):
        calls.append(str(ttf_path))
        out = Path(kwargs["out_dir"]); out.mkdir(parents=True, exist_ok=True)
        passed = len(calls) >= 2
        return {
            "schema_version": "font-yanshi-qa/1.0", "ttf_path": str(ttf_path), "script": kwargs["script"],
            "status": "passed" if passed else "flagged", "failure_reason": None if passed else "flagged_glyphs:1",
            "report_path": str(out / "yanshi_qa.json"), "sampled_count": 1, "scored_count": 1,
            "error_count": 0, "flagged_count": 0 if passed else 1, "passed": passed,
            "mean_score": 0.9 if passed else 0.5,
            "results": [{"char": "永", "flagged": not passed, "flags": [] if passed else ["low_soft_iou:0.5"], "repair_hints": ["fix"]}],
        }

    monkeypatch.setattr(yanshi_qa, "run_yanshi_font_qa", fake_run_yanshi)
    res = pipelines.run_font_pipeline(
        tmp_cfg, tmp_repo, master_id=master_id, style="kai", charset="永",
        render_only=True, max_overview_pages=1, yanshi_qa=True, yanshi_qa_limit=1,
        yanshi_qa_fit_bin="/opt/yanshi-fit", yanshi_qa_workers=1,
    )
    assert len(calls) >= 2
    assert res["yanshi_qa_status"] == "passed"
    manifest = json.loads(Path(res["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["yanshi_qa_auto_repaired_count"] >= 1
    rec = manifest["yanshi_qa_auto_repaired"][0]
    assert rec["char"] == "永" and rec["action"] == "l1_skeleton_fallback_rebuild" and rec["resolved"] is True
