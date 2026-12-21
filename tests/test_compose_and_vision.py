"""Tests for compose (request/candidates/constraints) and vision (panels/verdicts/roles/cache/queue/calibration)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from mogu.compose.candidates import collect_and_deduplicate_candidates
from mogu.compose.constraints import build_agent_constraints
from mogu.compose.request_builder import build_style_fit_request
from mogu.config import GatesConfig, MoguConfig
from mogu.store.repository import Repository
from mogu.vision.calibration import compute_calibration_metrics
from mogu.vision.panels import generate_fit_critic_panel
from mogu.vision.provider import CachedVLMProvider, FixtureVLMProvider
from mogu.vision.queue import HumanReviewQueue
from mogu.vision.roles.blind_rank import run_blind_rank
from mogu.vision.roles.curator import run_vision_curator
from mogu.vision.roles.fit_critic import run_fit_critic
from mogu.vision.roles.font_qa import run_font_qa
from mogu.vision.roles.style_auditor import run_style_auditor
from mogu.vision.verdicts import VerdictConsistencyError, evaluate_fit_verdict

from .conftest import make_glyph_png, make_sample_ir, save_ir_to_repo


def _make_verdict_base(verdict_id: str, role: str, verdict: str, **extra) -> dict:
    base = {
        "schema_version": "agent-verdict/1.0",
        "verdict_id": verdict_id,
        "role": role,
        "task": {"glyph_id": "ouyangxun/jiuchenggong/永/0", "round": 1},
        "inputs": {"panel_sha256": "abc", "prompt_version": f"{role}_1.0", "model": "fixture"},
        "checklist": {"missing_stroke": False},
        "hard_veto": [],
        "verdict": verdict,
        "scores": {"overall": 92.0, "structure": 91.0, "brushwork": 89.0, "style": 90.0, "legibility": 94.0},
        "defects": [],
        "topology_actions": [],
        "needs_human": False,
        "confidence": 0.91,
        "rationale": "Test rationale.",
    }
    base.update(extra)
    return base


def test_candidate_dedup_keeps_lower_energy(tmp_path: Path) -> None:
    out_dir = tmp_path / "cands"
    ir = make_sample_ir()
    for cid, shift, energy in [("c1", 0, 1.50), ("c2", 0, 0.85), ("c3", 35, 1.10)]:
        d = out_dir / cid
        d.mkdir(parents=True)
        (d / "ir.json").write_text(json.dumps(ir, ensure_ascii=False), encoding="utf-8")
        make_glyph_png(d / "render.png", shift_x=shift)
        (d / "energy.json").write_text(json.dumps({"total_energy": energy, "breakdown": {"stroke": energy}}), encoding="utf-8")

    kept, dups = collect_and_deduplicate_candidates(out_dir, similarity_threshold=0.98)
    assert len(kept) == 2
    assert len(dups) == 1
    assert dups[0].candidate_id == "c1"
    assert dups[0].duplicate_of == "c2"


def test_constraints_whitelist_clamping_and_weight_map(tmp_path: Path) -> None:
    ir = make_sample_ir()
    verdict = _make_verdict_base(
        "va_test_001",
        "fit_critic",
        "revise",
        defects=[
            {
                "stroke_id": 3,
                "type": "exit_short",
                "bbox_em": [560, 350, 640, 420],
                "severity": "major",
                "param_hint": {"action": "extend_exit", "delta_em": [500.0, 40.0]},
            },
            {
                "stroke_id": 999,
                "type": "bogus",
                "bbox_em": [100, 100, 200, 200],
                "severity": "minor",
                "param_hint": {"action": "extend_exit", "delta_em": [10.0, 10.0]},
            },
            {
                "stroke_id": 1,
                "type": "bad_action",
                "bbox_em": [100, 100, 200, 200],
                "severity": "minor",
                "param_hint": {"action": "delete_everything_illegal", "delta_em": [10.0, 10.0]},
            },
        ],
    )
    wmap = tmp_path / "weights.png"
    constraints, needs_review = build_agent_constraints(verdict, ir, wmap)
    assert needs_review is True
    assert len(constraints["stroke_constraints"]) == 1
    assert constraints["stroke_constraints"][0]["clamped"] is True
    assert constraints["stroke_constraints"][0]["delta_em"][0] == 250.0
    assert len(constraints["dropped_hints"]) == 2
    img = Image.open(wmap)
    assert img.size == (512, 512)


def test_panels_are_pixel_deterministic(tmp_path: Path) -> None:
    ir = make_sample_ir()
    t = make_glyph_png(tmp_path / "target.png", shift_x=0)
    r = make_glyph_png(tmp_path / "render.png", shift_x=8)
    p1 = generate_fit_critic_panel(t, r, ir, tmp_path / "run1")
    p2 = generate_fit_critic_panel(t, r, ir, tmp_path / "run2")
    assert p1["panel_sha256"] == p2["panel_sha256"]
    assert len(p1["zooms"]) >= 1


def test_hard_veto_forbids_pass_and_metric_flag_triggers_rereview() -> None:
    gates = GatesConfig()

    contradictory = _make_verdict_base(
        "va_bad", "fit_critic", "pass", checklist={"missing_stroke": True}, hard_veto=["missing_stroke"]
    )
    with pytest.raises(VerdictConsistencyError):
        evaluate_fit_verdict(contradictory, gates)

    clean_pass = _make_verdict_base("va_ok", "fit_critic", "pass")
    assert evaluate_fit_verdict(clean_pass, gates, max_hotspot_residual=0.05).action == "pass"

    flagged = evaluate_fit_verdict(clean_pass, gates, max_hotspot_residual=0.55)
    assert flagged.action == "re_review"
    assert flagged.metric_flag is True


def test_all_five_vision_roles_with_cached_fixture_provider(tmp_cfg: MoguConfig, tmp_path: Path) -> None:
    ir = make_sample_ir()
    t = make_glyph_png(tmp_path / "t.png", shift_x=0)
    r = make_glyph_png(tmp_path / "r.png", shift_x=2)

    fixture = FixtureVLMProvider(
        {
            "curator": {
                "schema_version": "crop-manifest/1.0",
                "plate_id": "p1",
                "plate_usable": True,
                "reading_order": ["1"],
                "reading_order_confidence": 0.95,
                "seal_regions": [],
                "chars": [
                    {
                        "order": 1,
                        "crop_box": {"x": 10, "y": 10, "w": 200, "h": 200},
                        "text": "永",
                        "text_candidates": ["永"],
                        "script": "kaishu",
                        "variant": "traditional",
                        "quality": "A",
                        "is_imitation": False,
                        "imitation_confidence": 0.02,
                        "notes": "",
                        "confidence": 0.96,
                    }
                ],
                "warnings": [],
            },
            "fit_critic": _make_verdict_base("va_fit_1", "fit_critic", "pass"),
            "blind_rank": _make_verdict_base("vb_1", "blind_rank", "pass", winner="A"),
            "style_auditor": _make_verdict_base("vs_1", "style_auditor", "pass"),
            "font_qa": _make_verdict_base("vf_1", "font_qa", "pass"),
        }
    )
    cached = CachedVLMProvider(fixture, tmp_cfg.vision.cache_dir)

    cm = run_vision_curator(cached, plate_id="p1", plate_image=t, out_dir=tmp_path / "cur")
    assert cm["plate_usable"] is True

    v1, dec1, _ = run_fit_critic(
        cached, glyph_id=ir["glyph_id"], ir_doc=ir, target_path=t, render_path=r, out_dir=tmp_path / "fc1", gates=tmp_cfg.gates
    )
    assert dec1.action == "pass"
    assert v1["inputs"]["cache_hit"] is False

    v2, _, _ = run_fit_critic(
        cached, glyph_id=ir["glyph_id"], ir_doc=ir, target_path=t, render_path=r, out_dir=tmp_path / "fc2", gates=tmp_cfg.gates
    )
    assert v2["inputs"]["cache_hit"] is True

    cands_dir = tmp_path / "br_cands"
    for cid, shift in [("cand_1", 0), ("cand_2", 20)]:
        d = cands_dir / cid
        d.mkdir(parents=True)
        (d / "ir.json").write_text(json.dumps(ir), encoding="utf-8")
        make_glyph_png(d / "render.png", shift_x=shift)
    kept, _ = collect_and_deduplicate_candidates(cands_dir)
    bv, winner_id, _ = run_blind_rank(
        cached, char="永", script="kai", master_id="ouyangxun", candidates=kept, reference_paths=[t], out_dir=tmp_path / "br"
    )
    assert bv["verdict"] == "pass"
    assert winner_id in {"cand_1", "cand_2"}

    sv = run_style_auditor(
        cached, master_id="ouyangxun", script="kai", sample_paths=[r], reference_paths=[t], factual_stats={"count": 1}, out_dir=tmp_path / "sa"
    )
    assert sv["verdict"] == "pass"

    fv = run_font_qa(cached, build_id="b1", master_id="ouyangxun", specimen_paths=[r], coverage_report={}, manifest_summary={})
    assert fv["verdict"] == "pass"

    req = build_style_fit_request(tmp_cfg, master_id="ouyangxun", char="澄", script="kai")
    assert req["schema_version"] == "style-fit-request/1.0"
    assert len(req["request_sha256"]) == 64


def test_human_review_queue_and_calibration_drift_alert(tmp_cfg: MoguConfig, tmp_repo: Repository) -> None:
    ir = make_sample_ir()
    save_ir_to_repo(tmp_cfg, tmp_repo, ir, accepted=False)

    q = HumanReviewQueue(tmp_cfg.paths.review_queue_path)
    item = q.enqueue(glyph_id=ir["glyph_id"], reason="borderline_confidence", evidence_paths=["panel.png"])
    assert len(q.list_items()) == 1

    q.apply_human_verdict(item["item_id"], verdict="pass", note="Verified clean", repo=tmp_repo)
    assert len(q.list_items()) == 0
    assert len(tmp_repo.query_glyphs(master_id="ouyangxun", accepted=True)) == 1

    pairs = [
        {"human_verdict": "pass", "agent_verdict": "pass", "human_score": 92, "agent_score": 91},
        {"human_verdict": "pass", "agent_verdict": "pass", "human_score": 90, "agent_score": 89},
        {"human_verdict": "reject", "agent_verdict": "reject", "human_score": 60, "agent_score": 62},
        {"human_verdict": "reject", "agent_verdict": "pass", "human_score": 55, "agent_score": 90},
        {"human_verdict": "pass", "agent_verdict": "reject", "human_score": 91, "agent_score": 65},
    ]
    cal = compute_calibration_metrics(pairs, min_agreement=0.85)
    assert cal["pass_veto_agreement"] == 0.6
    assert cal["drift_alert"] is True
    assert cal["auto_pass_allowed"] is False
