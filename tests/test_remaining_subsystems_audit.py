"""Regression tests for store, retrieve, compose, stats, vision, and ingest audit fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from mogu.compose.candidates import (
    CandidateRecord,
    anonymize_candidates_for_blind_rank,
    collect_and_deduplicate_candidates,
    extract_energy_fields,
)
from mogu.config import load_config
from mogu.retrieve.index import retrieve_for_char
from mogu.stats.physics_style import extract_physics_observation
from mogu.stats.robust import effective_sample_size, robust_summary
from mogu.store.repository import Repository
from mogu.vision.calibration import compute_calibration_metrics
from mogu.vision.provider import VLMResponse
from mogu.vision.roles.blind_rank import run_blind_rank


def test_repository_mark_accepted_missing_file_rolls_back_cleanly(tmp_path: Path) -> None:
    repo = Repository(tmp_path / "mogu.db", tmp_path)
    try:
        missing_ir = tmp_path / "nonexistent.json"
        repo.conn.execute(
            """INSERT INTO glyphs
               (glyph_id, master_id, work_id, char, script, variant, provenance_grade,
                ir_path, ir_sha256, crop_sha256, confidence, accepted, source_plate_id, fit_run_id, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            ("g_missing", "m1", "w1", "永", "kai", "traditional", "authentic",
             str(missing_ir), "abc", "def", 0.9, None, "p1", "r1", "2026-01-01T00:00:00Z"),
        )
        repo.conn.commit()
        with pytest.raises(FileNotFoundError):
            with repo.transaction():
                repo.mark_accepted("g_missing", True)
        # Verify DB remained untouched after clean rollback
        row = repo.conn.execute("SELECT accepted FROM glyphs WHERE glyph_id = 'g_missing'").fetchone()
        assert row["accepted"] is None
    finally:
        repo.close()


def test_retrieve_for_char_caches_bank_and_returns_resampled_top_k(tmp_path: Path) -> None:
    cfg_p = tmp_path / "mogu.toml"
    cfg_p.write_text("", encoding="utf-8")
    cfg = load_config(cfg_p)
    bank_dir = cfg.paths.layer2_dir / "test_master"
    bank_dir.mkdir(parents=True, exist_ok=True)
    bank_path = bank_dir / "radical_bank.jsonl"
    items = []
    for i in range(30):
        items.append(json.dumps({
            "source_glyph_id": f"g_{i:02d}",
            "component_id": "木" if i < 10 else "口",
            "slot": "left" if i % 2 == 0 else "right",
            "provenance_grade": "authentic",
            "confidence": 0.60 + i * 0.01,
            "stroke_kind_signature": ["heng", "shu", "pie", "na"],
            "strokes": [{
                "kind": "heng",
                "component_slot": "left",
                "centerline_em": [[100.0, 200.0], [300.0, 200.0], [500.0, 200.0]],
                "widths_em": [40.0, 42.0, 40.0],
            }],
        }, ensure_ascii=False))
    bank_path.write_text("\n".join(items) + "\n", encoding="utf-8")

    chassis = {
        "char": "林",
        "ids_operator": "⿰",
        "components": ["木", "木"],
        "stroke_order_priors": ["heng", "shu", "pie", "na"],
    }
    res = retrieve_for_char(cfg, "test_master", chassis, top_k=3)
    assert res["radical_available"] is True
    assert len(res["prototypes"]) == 3
    for proto in res["prototypes"]:
        assert proto["component_id"] == "木"
        assert len(proto["geometry"]["strokes"]) == 1
        assert len(proto["geometry"]["strokes"][0]["centerline_em"]) == 12


def test_compose_candidates_energy_sanitization_dedup_and_over26_labels(tmp_path: Path) -> None:
    total, bd = extract_energy_fields({
        "energy": {"total": True, "struct_e": False, "layout": float("nan"), "smooth": float("inf"), "stroke": 0.42}
    })
    assert total == 0.0
    assert bd == {"stroke": 0.42}

    # Over-26 labels should use A..Z, AA, AB instead of '[' / '\'
    cands = [CandidateRecord(f"c{i}", Path("a"), Path("b"), 0.1, 0, {}) for i in range(28)]
    blind_items, label_to_id = anonymize_candidates_for_blind_rank(cands, seed=7)
    labels = [b["label"] for b in blind_items]
    assert labels[0] == "A" and labels[25] == "Z" and labels[26] == "AA" and labels[27] == "AB"
    assert len(label_to_id) == 28

    # Dedup keeps lower energy among identical renders
    for idx, energy in enumerate([0.30, 0.10, 0.20]):
        cd = tmp_path / f"cand_{idx}"
        cd.mkdir()
        img = Image.new("L", (64, 64), 255)
        ImageDraw.Draw(img).rectangle([10, 10, 50, 50], fill=0)
        img.save(cd / "render.png")
        (cd / "ir.json").write_text(json.dumps({"char": "口", "strokes": []}), encoding="utf-8")
        (cd / "energy.json").write_text(json.dumps({"energy": {"total": energy}}), encoding="utf-8")
    kept, dups = collect_and_deduplicate_candidates(tmp_path)
    assert len(kept) == 1 and kept[0].candidate_id == "cand_1"
    assert len(dups) == 2


def test_robust_effective_sample_size_ignores_nan_and_inf() -> None:
    ess = effective_sample_size([1.0, float("nan"), float("inf"), -2.0, 1.0])
    assert math.isfinite(ess)
    assert abs(ess - 2.0) < 1e-6

    summary = robust_summary([10.0, 20.0, 30.0], weights=[1.0, float("nan"), 1.0])
    assert math.isfinite(summary["n_eff"])
    assert summary["n_eff"] == 2.0


def test_physics_style_topology_ok_rejects_string_false() -> None:
    obs = extract_physics_observation(
        {"glyphs": [{"quality": {"metrics": {"topology_ok": "false"}}}]},
        char="永",
    )
    assert obs["quality"]["topology_ok_ratio"] == 0.0


def test_calibration_filters_bool_and_non_finite_scores() -> None:
    res = compute_calibration_metrics([
        {"human_verdict": "pass", "agent_verdict": "pass", "human_score": 0.9, "agent_score": 0.9},
        {"human_verdict": "pass", "agent_verdict": "pass", "human_score": True, "agent_score": float("inf")},
        {"human_verdict": "reject", "agent_verdict": "reject", "human_score": 0.2, "agent_score": 0.1},
        {"human_verdict": "pass", "agent_verdict": "pass", "human_score": 0.7, "agent_score": 0.6},
    ])
    assert res["pass_veto_agreement"] == 1.0
    assert res["kendall_tau"] == 1.0


def test_blind_rank_swap_test_catches_checklist_hard_veto(tmp_path: Path) -> None:
    cands = []
    for name in ("c1", "c2"):
        p = tmp_path / f"{name}.png"
        Image.new("RGB", (64, 64), (255, 255, 255)).save(p)
        cands.append(CandidateRecord(name, tmp_path / f"{name}.json", p, 0.1, 0, {}))
    ref = tmp_path / "ref.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(ref)

    calls = {"n": 0}

    class SwapVetoProvider:
        def complete_json(self, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                parsed = {
                    "schema_version": "agent-verdict/1.0",
                    "verdict": "pass",
                    "winner": "A",
                    "confidence": 0.9,
                    "scores": {"overall": 90.0, "structure": 90.0, "brushwork": 90.0, "style": 90.0},
                    "checklist": {},
                    "hard_veto": [],
                    "defects": [],
                    "needs_human": False,
                    "rationale": "ok",
                }
            else:
                # Swap pass claims verdict="pass" and empty hard_veto, but sets checklist.missing_stroke=True
                parsed = {
                    "schema_version": "agent-verdict/1.0",
                    "verdict": "pass",
                    "winner": "A",
                    "confidence": 0.9,
                    "scores": {"overall": 90.0, "structure": 90.0, "brushwork": 90.0, "style": 90.0},
                    "checklist": {"missing_stroke": True},
                    "hard_veto": [],
                    "defects": [],
                    "needs_human": False,
                    "rationale": "ok",
                }
            return VLMResponse(provider="mock", model="mock", raw_text="{}", parsed_json=parsed, cache_hit=False, elapsed_ms=1.0, cache_key="k", input_image_sha256="s")

    verdict, winner_id, _ = run_blind_rank(
        SwapVetoProvider(),
        char="永",
        script="kai",
        master_id="m1",
        candidates=cands,
        reference_paths=[ref],
        out_dir=tmp_path / "out",
        swap_test=True,
    )
    assert verdict["swap_consistent"] is False
    assert winner_id is None
