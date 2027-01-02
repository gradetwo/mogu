"""Regression tests for non-stroke noise guards (mask, geometry gate, ranking)."""

from __future__ import annotations

import json
import zlib

import cv2
import numpy as np

from mogu.corpus.bridge import stage2_row_to_glyph_ir
from mogu.corpus.stage01 import (
    _cleanup_mask,
    _select_ink_mask_details,
    _strip_isolated_border_fragments,
    compute_stage0_from_crop,
    extract_stage1_from_mask,
)
from mogu.font.builder import glyph_quality_rank
from mogu.ir.geometry_quality import (
    effective_confidence,
    geometry_metrics_from_structural,
    is_geometry_acceptable,
)


def _stroke(cls: str, pts: list[list[float]], r: float = 5.0) -> dict:
    return {
        "stroke_idx": 0,
        "stroke_class": cls,
        "entry_pt": pts[0],
        "body_samples": pts[1:-1],
        "turn_pts": [],
        "exit_pt": pts[-1],
        "pressure_envelope": [0.8, 0.9, 1.0, 1.1, 1.2, 1.2, 1.1, 1.0, 0.9, 0.85, 0.8, 0.75],
        "r_left_mean": r,
        "r_right_mean": r,
    }


def _bridge_row(structural: dict, *, script: str = "kai") -> dict:
    return {
        "record_id": "rec_geometry_0001",
        "source_id": "src:1",
        "dataset_id": "test/dataset",
        "char": "永",
        "script": script,
        "effective_script": script,
        "calligrapher": "测试家",
        "quality_grade": "A",
        "provenance_class": "authentic",
        "structural_json": json.dumps(structural),
        "prior_log_json": json.dumps({"rule_mode": "orthodox_hv_prior"}),
        "strokes_z": zlib.compress(
            json.dumps([
                _stroke("heng", [[100.0, 300.0], [500.0, 300.0], [900.0, 260.0]], r=6.0),
                _stroke("shu", [[500.0, 300.0], [500.0, 600.0], [500.0, 900.0]], r=4.0),
            ]).encode("utf-8")
        ),
    }


def test_noisy_paper_mask_uses_background_normalized_cleaning() -> None:
    rng = np.random.default_rng(7)
    crop = rng.integers(185, 245, size=(128, 128), dtype=np.uint8)
    # Thick synthetic glyph strokes + scattered dark paper-grain specks.
    cv2.rectangle(crop, (34, 40), (42, 102), 35, -1)
    cv2.rectangle(crop, (60, 48), (98, 58), 35, -1)
    cv2.rectangle(crop, (78, 52), (88, 108), 35, -1)
    for _ in range(120):
        y, x = int(rng.integers(0, 128)), int(rng.integers(0, 128))
        crop[max(0, y - 1):y + 1, max(0, x - 1):x + 1] = 70

    mg, mask, _blur, _contrast, polarity, meta = _select_ink_mask_details(crop)
    assert polarity == "dark_ink"
    assert meta["binarization"] == "background_normalized"
    assert meta["raw_components"] > 50
    assert meta["selected_components"] < 20

    fields, _mg, cleaned = compute_stage0_from_crop(
        crop, 0.0, {}, "gtang666/CalliTrain", 128, 128
    )
    metrics = json.loads(fields["metrics_json"])
    assert metrics["binarization"] == "background_normalized"
    assert fields["ink_components"] < 20
    assert cleaned.dtype == bool and int(cleaned.sum()) > 200
    # The mask returned to Stage 1 is the cleaned mask, not the raw speckled mask.
    assert int(cleaned.sum()) < int(mask.sum()) + 1


def test_clean_mask_keeps_small_detached_dot() -> None:
    mask = np.zeros((128, 128), dtype=bool)
    mask[20:70, 20:40] = True  # main body
    mask[80:86, 86:92] = True  # genuine small dot (~2.5% of ink)
    cleaned, _total, _sig, _lr = _cleanup_mask(mask)
    assert int(cleaned.sum()) == int(mask.sum())


def test_border_fragment_stripped_but_genuine_inner_dot_kept() -> None:
    mask = np.zeros((96, 96), dtype=bool)
    mask[10:60, 10:50] = True  # dominant glyph body
    mask[34:40, 68:74] = True  # genuine detached dot inside body bounds (not on border)
    mask[91:96, 30:37] = True  # tiny neighbour sliver clipped at bottom border, clear gap
    cleaned, info = _strip_isolated_border_fragments(mask)
    assert info["removed"] == 1
    assert not cleaned[91:96, 30:36].any()
    assert cleaned[34:40, 68:74].all()
    assert cleaned[10:60, 10:50].all()


def test_stage0_mask_drops_clipped_border_sliver_before_stage1() -> None:
    crop = np.full((48, 52), 240, dtype=np.uint8)
    # Synthetic main stroke cluster (dark ink) plus bottom-edge neighbour sliver.
    cv2.line(crop, (16, 8), (36, 34), 20, 5)
    cv2.line(crop, (36, 8), (16, 34), 20, 5)
    cv2.line(crop, (12, 26), (40, 26), 20, 4)
    crop[44:48, 24:30] = 18  # clipped neighbour fragment at bottom border
    fields, _mg, cleaned = compute_stage0_from_crop(crop, 0.0, {}, "test/dataset", 52, 48)
    metrics = json.loads(fields["metrics_json"])
    assert metrics["border_fragments_removed"] >= 1
    assert not cleaned[44:48, 24:30].any()
    assert fields["quality_grade"] in ("A", "B")


def test_geometry_confidence_gates_bridge_and_rank() -> None:
    good_metrics = geometry_metrics_from_structural({
        "geometry_confidence": {
            "score": 0.86,
            "level": "high",
            "expected_strokes": 2,
            "actual_strokes": 2,
            "reasons": [],
        }
    })
    bad_metrics = geometry_metrics_from_structural({
        "geometry_confidence": {
            "score": 0.30,
            "level": "low",
            "expected_strokes": 10,
            "actual_strokes": 22,
            "reasons": ["stroke_count_mismatch:22/10"],
        }
    })
    assert effective_confidence(0.92, good_metrics) > 0.65
    assert effective_confidence(0.92, bad_metrics) < 0.65
    assert is_geometry_acceptable({"quality": {"metrics": good_metrics}})
    assert not is_geometry_acceptable({"quality": {"metrics": bad_metrics}})

    row_bad = _bridge_row({
        "geometry_confidence": {
            "score": 0.30,
            "level": "low",
            "expected_strokes": 10,
            "actual_strokes": 22,
            "reasons": ["stroke_count_mismatch:22/10"],
        }
    })
    ir_bad, reason = stage2_row_to_glyph_ir(row_bad)
    assert reason is None and ir_bad is not None
    assert ir_bad["quality"]["accepted"] is False
    assert ir_bad["quality"]["confidence"] < 0.65
    assert ir_bad["quality"]["metrics"]["geometry_level"] == "low"

    row_good = _bridge_row({
        "geometry_confidence": {
            "score": 0.86,
            "level": "high",
            "expected_strokes": 2,
            "actual_strokes": 2,
            "reasons": [],
        }
    })
    ir_good, reason = stage2_row_to_glyph_ir(row_good)
    assert reason is None and ir_good is not None
    assert ir_good["quality"]["accepted"] is True
    assert ir_good["quality"]["metrics"]["geometry_score"] >= 0.8
    assert glyph_quality_rank(ir_good) > glyph_quality_rank(ir_bad)

    # Same acceptance/shape for yanshi-like fits without geometry metadata.
    legacy, reason = stage2_row_to_glyph_ir(_bridge_row({}))
    assert reason is None and legacy["quality"]["accepted"] is True
    assert is_geometry_acceptable(legacy)

    from mogu.ir.geometry_quality import is_geometry_acceptable_for_font

    medium_mismatch = {
        "script": "kai",
        "quality": {"metrics": {
            "geometry_score": 0.50, "geometry_level": "medium", "geometry_stroke_count_ok": False,
        }},
    }
    assert not is_geometry_acceptable_for_font(medium_mismatch, script="kai", min_score=0.45)
    # Running/cursive ligatures legitimately alter counts, so they are not rejected.
    assert is_geometry_acceptable_for_font({**medium_mismatch, "script": "running"}, script="running", min_score=0.45)


def _l1_ir(name: str, master: str, conf: float, score: float, count: int, dx: float = 0.0) -> dict:
    strokes = [
        {"kind": "heng", "centerline_em": [[200.0 + dx, 300.0], [500.0 + dx, 320.0], [800.0 + dx, 300.0]], "widths_em": [50.0, 55.0, 50.0]},
        {"kind": "shu", "centerline_em": [[500.0, 400.0], [500.0, 600.0], [500.0 + dx, 800.0]], "widths_em": [40.0, 45.0, 40.0]},
        {"kind": "na", "centerline_em": [[500.0, 600.0], [700.0, 750.0], [850.0, 850.0]], "widths_em": [30.0, 50.0, 60.0]},
    ][:count]
    return {
        "char": "永",
        "script": "kai",
        "glyph_id": name,
        "provenance": {"master_id": master},
        "source": {},
        "quality": {
            "confidence": conf,
            "metrics": {
                "geometry_score": score,
                "geometry_level": "high" if score >= 0.78 else "medium",
                "geometry_stroke_count_ok": count == 2,
            },
        },
        "strokes": strokes,
    }


def test_l1_strict_script_filters_wrong_count_and_selects_best_reference(tmp_path, monkeypatch) -> None:
    from mogu.ir import fast_json
    from mogu.stats import category as _cat
    from mogu.stats.category import _category_build_char_record
    monkeypatch.setattr(_cat, 'should_replace_with_canonical', lambda *a, **kw: False)

    locs = []
    for name, master, conf, score, count, dx in [
        ("bad", "m1", 0.82, 0.75, 3, 0.0),
        ("good", "m2", 0.72, 0.85, 2, 10.0),
        ("mid", "m3", 0.70, 0.78, 2, 0.0),
    ]:
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(_l1_ir(name, master, conf, score, count, dx)), encoding="utf-8")
        locs.append((name, str(path), 1.0))
    row = {
        "char": "永",
        "structure_op": "single",
        "components": [{"slot": "single", "radical": "永"}],
        "stroke_order_priors": ["heng", "shu"],
        "stroke_count": 2,
    }
    kwargs = dict(
        cat="kai", version="test", chassis_map={"永": {"stroke_count": 2, "ids_operator": "single"}},
        learned_comp_box={}, learned_comp_any_box={}, template_bank={}, stroke_stats={},
        load_ir_fn=fast_json.loads_file,
    )
    source, n_obs, payload, _ = _category_build_char_record(row, locs, **kwargs)
    rec = json.loads(payload)
    assert source == "observed" and n_obs == 2 and len(rec["strokes"]) == 2
    # High-geometry reference (dx=10) is preferred over the lower-score mid IR.
    assert rec["strokes"][0]["centerline_mean_em"][0][0] > 202.0

    # Only wrong-count observations remain -> strict script falls back to assembled.
    # Unknown components get a thin lane-distributed scaffold (v14 audit fix) so a
    # whole radical is not silently dropped; thickness stays <= 26 UPM (no black bars).
    source2, n_obs2, payload2, _ = _category_build_char_record(row, locs[:1], **kwargs)
    rec2 = json.loads(payload2)
    assert source2 == "assembled" and n_obs2 == 0
    assert len(rec2["strokes"]) == 2
    assert all(float(s.get("width_mean_em") or 0) <= 60.0 for s in rec2["strokes"])
    fbs = rec2["evidence"]["fallback_components"]
    assert fbs and all(int(x.get("drawn_strokes") or 0) > 0 for x in fbs)


def test_stage1_cleaned_mask_recovers_noisy_speck_glyph() -> None:
    rng = np.random.default_rng(11)
    crop = rng.integers(175, 240, size=(110, 110), dtype=np.uint8)
    cv2.rectangle(crop, (24, 24), (86, 34), 30, -1)
    cv2.rectangle(crop, (50, 30), (60, 88), 30, -1)
    cv2.rectangle(crop, (30, 70), (82, 80), 30, -1)
    for _ in range(200):
        y, x = int(rng.integers(0, 110)), int(rng.integers(0, 110))
        crop[max(0, y - 1):y + 1, max(0, x - 1):x + 1] = 65
    _fields, _mg, cleaned = compute_stage0_from_crop(crop, 0.0, {}, "gtang666/CalliTrain", 110, 110)
    feat = extract_stage1_from_mask(cleaned, "王", "kai", {"stroke_count": 4, "ids_operator": "⿱"})
    assert feat is not None
    assert len(feat["stroke_keypoints"]) <= 8

# ---------------------------------------------------------------------------
# Non-stroke defense v2: character-prior conditional cleaning + vision agent
# ---------------------------------------------------------------------------
def _mask_components(mask: np.ndarray) -> list[int]:
    n, _labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    return sorted(int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n))


def test_char_prior_protects_real_dot() -> None:
    from mogu.corpus.char_prior import apply_char_prior_cleanup, build_char_prior

    mask = np.zeros((200, 200), dtype=bool)
    # Main body approximated by a large connected stroke block.
    mask[60:150, 80:120] = True
    # A genuine detached dot close to the main ink, inside the prior component box.
    mask[70:86, 122:138] = True
    dot_px = (122, 70)
    # Extra isolated specks far from the body: over budget for a 5-stroke glyph.
    for (x, y) in [(8, 8), (185, 12), (14, 180), (180, 180), (6, 95)]:
        mask[y:y + 3, x:x + 3] = True
    prior = build_char_prior(
        "玉", "kai", {"stroke_count": 5, "ids_operator": "⿻"},
        {"char": "玉", "component_boxes": [[300, 300, 800, 850], [550, 300, 800, 550]]},
    )
    assert prior is not None and prior["n_max"] == 6 and prior["n_min"] == 4
    cleaned, info = apply_char_prior_cleanup(mask, prior)
    assert info["char_prior_applied"] is True
    assert info["prior_protected_dots"] >= 1
    assert info["prior_removed_noise"] >= 1
    assert info["prior_decision"] == "removed_over_budget"
    # The real dot survives; fewer components remain; no protected id was removed.
    assert bool(cleaned[dot_px[1]:dot_px[1] + 16, dot_px[0]:dot_px[0] + 16].any())
    n_after = len(_mask_components(cleaned))
    assert n_after <= info["prior_n_max"]
    assert n_after < info["prior_n_components"]


def test_char_prior_removes_over_budget_speck() -> None:
    from mogu.corpus.char_prior import apply_char_prior_cleanup, build_char_prior

    mask = np.zeros((200, 200), dtype=bool)
    # A single horizontal stroke ("一").
    mask[96:104, 20:180] = True
    # Two noise specks far outside the stroke bbox -> "一" promoted to 3 components.
    mask[25:28, 40:43] = True
    mask[25:28, 155:158] = True
    prior = build_char_prior("一", "kai", {"stroke_count": 1, "ids_operator": "single"}, None)
    assert prior is not None and prior["n_max"] == 2 and prior["n_min"] == 1
    cleaned, info = apply_char_prior_cleanup(mask, prior)
    assert info["prior_removed_noise"] == 1
    assert info["prior_decision"] == "removed_over_budget"
    areas = _mask_components(cleaned)
    assert len(areas) == 2
    assert max(areas) == 8 * 160  # main horizontal stroke intact (8x160 px)


def test_cursive_prior_is_soft() -> None:
    from mogu.corpus.char_prior import apply_char_prior_cleanup, build_char_prior, stage1_prior_status

    mask = np.zeros((160, 160), dtype=bool)
    mask[60:100, 50:110] = True
    mask[20:23, 25:28] = True
    mask[130:133, 130:133] = True
    prior = build_char_prior("一", "cursive", {"stroke_count": 1, "ids_operator": "single"}, None)
    assert prior is not None and prior["strength"] == "weak" and prior["n_max"] == 3
    cleaned, info = apply_char_prior_cleanup(mask, prior)
    # N=3 <= N_max=3: cursive prior never trims components just for being small.
    assert info["prior_removed_noise"] == 0
    assert info["prior_decision"] in ("within_budget", "kept_dot_protected")
    assert int(cleaned.sum()) == int(mask.sum())
    # Under-stroke is never flagged for cursive (soft prior).
    st = stage1_prior_status(info, actual_strokes=1)
    assert st["stage1_under_stroke"] is False


def test_polluted_stat_prior_never_overrides_chassis_anchor() -> None:
    from mogu.corpus.char_prior import build_char_prior

    snap = {
        "char": "一", "stroke_count": None,
        "stat_stroke_prior": {"mean": 9.5, "min_allowed": 1, "max_allowed": 20},
        "stat_prior_polluted": True,
    }
    prior = build_char_prior("一", "kai", {"stroke_count": 1, "ids_operator": "single"}, snap)
    assert prior is not None
    assert prior["stroke_count"] == 1
    assert prior["stroke_count_source"] == "chassis_anchor"
    assert prior["n_max"] == 2 and prior["n_min"] == 1
    # Polluted statistics are retained only as flagged reference, never as bounds.
    assert prior["stat_prior_polluted"] is True
    assert prior["polluted_stat_reference"]["mean"] == 9.5


def _curator_fixture(mask: np.ndarray, verdict_payload: dict) -> tuple:
    from mogu.vision.provider import FixtureVLMProvider

    return FixtureVLMProvider({"noise_curator": verdict_payload})


def test_vision_noise_curator_mask_hard_constraints(tmp_path) -> None:
    from mogu.vision.roles.noise_curator import needs_noise_review, run_noise_curator

    mask = np.zeros((120, 120), dtype=bool)
    mask[45:75, 45:75] = True  # main ink
    mask[8:15, 8:15] = True    # isolated noise speck
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    assert n == 3
    ids = sorted(range(1, n), key=lambda i: int(stats[i, cv2.CC_STAT_AREA]))
    noise_id, main_id = ids[0], ids[1]
    img = np.full((120, 120), 245, dtype=np.uint8)
    img[mask] = 30
    img_path = tmp_path / "crop.png"
    cv2.imwrite(str(img_path), img)
    total_before = int(mask.sum())

    # 1) Asking to erase the main component is a hard conflict -> review, mask untouched.
    bad_provider = _curator_fixture(
        mask,
        {
            "schema_version": "agent-verdict/1.0", "verdict": "erase",
            "keep_components": [main_id], "erase_components": [main_id, noise_id],
            "erase_mask_hint": "", "protected_dots": [], "confidence": 0.9,
            "reasons": [{"component": main_id, "label": "ink_splatter", "confidence": 0.9}],
        },
    )
    res_bad = run_noise_curator(
        bad_provider, image_path=img_path, mask=mask, char="玉", script="kai",
        out_dir=tmp_path / "bad", glyph_id="g_bad",
    )
    assert res_bad["verdict"]["verdict"] == "review"
    assert res_bad["verdict"]["erase_components"] == []
    assert int(res_bad["mask"].sum()) == total_before
    assert res_bad["audit"]["erase_source"] == "none"
    assert any(r["component"] == main_id for r in res_bad["audit"]["rejected_components"])
    assert res_bad["audit"]["largest_component_ratio_after"] >= res_bad["audit"]["largest_component_ratio_before"]

    # 2) Prior-protected dot cannot be erased by the vision agent.
    prot_provider = _curator_fixture(
        mask,
        {
            "schema_version": "agent-verdict/1.0", "verdict": "erase",
            "keep_components": [main_id], "erase_components": [noise_id],
            "erase_mask_hint": "", "protected_dots": [], "confidence": 0.9,
            "reasons": [{"component": noise_id, "label": "paper_grain", "confidence": 0.9}],
        },
    )
    res_prot = run_noise_curator(
        prot_provider, image_path=img_path, mask=mask, char="玉", script="kai",
        out_dir=tmp_path / "prot", glyph_id="g_prot",
        prior_protected_component_ids=[noise_id],
    )
    assert res_prot["verdict"]["verdict"] == "review"
    assert int(res_prot["mask"].sum()) == total_before
    assert res_prot["audit"]["erase_source"] == "none"

    # 3) A legitimate small isolated speck (<8% ink) is erased at mask level only.
    ok_provider = _curator_fixture(
        mask,
        {
            "schema_version": "agent-verdict/1.0", "verdict": "erase",
            "keep_components": [main_id], "erase_components": [noise_id],
            "erase_mask_hint": "", "protected_dots": [], "confidence": 0.88,
            "reasons": [{"component": noise_id, "label": "ink_splatter", "confidence": 0.88}],
        },
    )
    res_ok = run_noise_curator(
        ok_provider, image_path=img_path, mask=mask, char="玉", script="kai",
        out_dir=tmp_path / "ok", glyph_id="g_ok",
    )
    assert res_ok["verdict"]["verdict"] == "erase"
    assert res_ok["verdict"]["erase_components"] == [noise_id]
    assert res_ok["audit"]["erase_source"] == "vision"
    assert int(res_ok["mask"].sum()) == total_before - 49
    assert not res_ok["mask"][8:15, 8:15].any()
    assert res_ok["mask"][45:75, 45:75].all()
    delta = res_ok["audit"]["erase_ink_ratio_delta"]
    assert 0.0 < delta < 0.08
    for key in ("verdict_id", "rubric_hash", "input_image_sha256", "erase_components", "erase_source"):
        assert res_ok["audit"].get(key) not in (None, "")
    assert res_ok["verdict"]["verdict_id"] == res_ok["audit"]["verdict_id"]
    assert res_ok["verdict"]["rubric_hash"] == res_ok["audit"]["rubric_hash"]

    # 4) Tiered risk triage triggers as specified.
    hit, reasons = needs_noise_review(
        quality_grade="B", ink_components_total=24,
        geometry_confidence={"level": "low", "score": 0.3},
        prior_decision={"prior_decision": "prior_under_stroke"}, script="kai",
        stroke_count=3, benchmark_stroke_count=5,
    )
    assert hit is True
    assert "stage0_grade_non_A" in reasons
    assert "ink_components_total_ge_20" in reasons
    assert "stage1_geometry_low" in reasons
    assert "prior_under_stroke" in reasons
    assert "strict_script_stroke_count_mismatch" in reasons
    clean_hit, clean_reasons = needs_noise_review(
        quality_grade="A", ink_components_total=3,
        geometry_confidence={"level": "high", "score": 0.9},
        prior_decision={"prior_decision": "within_budget"}, script="kai",
        stroke_count=5, benchmark_stroke_count=5,
    )
    assert clean_hit is False and clean_reasons == []


def test_char_prior_protects_detached_dot_near_secondary_radical() -> None:
    """In multi-radical glyphs (e.g. 林/明), a genuine dot near the right radical must be protected while corner noise is removed."""
    import cv2
    import numpy as np
    from mogu.corpus.char_prior import apply_char_prior_cleanup, build_char_prior

    m = np.zeros((192, 192), dtype=np.uint8)
    # Left radical (largest component)
    cv2.line(m, (20, 60), (70, 60), 255, 10)
    cv2.line(m, (45, 24), (45, 166), 255, 11)
    # Right radical (secondary core component >= 12% ink, detached from left)
    cv2.line(m, (112, 60), (166, 60), 255, 10)
    cv2.line(m, (138, 24), (138, 166), 255, 10)
    # Genuine detached dot right next to the right radical (far from left radical!)
    cv2.circle(m, (162, 116), 5, 255, -1)
    # Two far stray noise specks in opposite corners
    cv2.circle(m, (4, 4), 3, 255, -1)
    cv2.circle(m, (186, 186), 3, 255, -1)

    # 5 components total; n_max = 3 -> budget = 2 -> must remove both corner specks and keep the right-radical dot
    prior = build_char_prior("林", "kai", chassis_entry={"stroke_count": 2})
    cleaned, info = apply_char_prior_cleanup(m > 0, prior)
    assert cleaned[116, 162], "genuine dot near secondary right radical must be protected"
    assert not cleaned[4, 4], "top-left corner noise must be removed"
    assert not cleaned[186, 186], "bottom-right corner noise must be removed"
    assert info["prior_removed_noise"] == 2
    assert info["prior_decision"] == "removed_over_budget"


def test_build_char_prior_snapshot_supports_jsonl_stage3_and_respects_limit(tmp_path: Path) -> None:
    """build_char_prior_snapshot must read .jsonl stage3 inputs even when duckdb is installed, and cap total rows by limit."""
    import json
    from mogu.corpus.char_prior_snapshot import build_char_prior_snapshot

    ch_p = tmp_path / "chassis.jsonl"
    s3_p = tmp_path / "stage3.jsonl"
    out_p = tmp_path / "snap.jsonl"
    ch_p.write_text(
        "\n".join(json.dumps({"char": ch, "stroke_count": 5}, ensure_ascii=False) for ch in ("一", "二", "三", "四", "五")) + "\n",
        encoding="utf-8",
    )
    s3_p.write_text(
        json.dumps({"char": "一", "script_category": "kai", "component_slots_json": "[]", "stroke_count_prior_json": "null"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    res = build_char_prior_snapshot(chassis_path=ch_p, stage3_path=s3_p, out_path=out_p, limit=3)
    lines = [ln for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert res["rows_stage3"] == 1
    assert res["rows_chassis_only"] == 2
    assert len(lines) == 3


def test_noisy_light_polarity_trap_is_guarded_by_coherent_dark_candidate() -> None:
    """Tight dark glyphs on laid-paper texture must not flip to paper-grain ink."""
    rng = np.random.default_rng(0)
    crop = np.clip(rng.normal(110, 22, (128, 128)), 0, 255).astype(np.uint8)
    for y in range(2, 128, 5):
        crop[y:y + 1, :] = np.clip(crop[y:y + 1, :].astype(np.int16) - 80, 0, 255)
    for x0, y0, x1, y1 in [
        (12, 6, 116, 26), (34, 20, 58, 116), (72, 20, 96, 116),
        (30, 48, 100, 68), (0, 92, 42, 122), (96, 0, 127, 72),
    ]:
        cv2.rectangle(crop, (x0, y0), (x1, y1), 25, -1)
    truth = crop < 75
    _mg, mask, _blur, _contrast, polarity, meta = _select_ink_mask_details(crop)
    assert polarity == "dark_ink"
    assert meta.get("polarity_guard", {}).get("switched") is True
    assert meta["binarization"] == "background_normalized"
    assert int(mask.sum()) > 0
    assert float((mask & truth).sum()) / max(1, int(mask.sum())) >= 0.9


def test_genuine_light_ink_on_dark_background_stays_light() -> None:
    rng = np.random.default_rng(4)
    crop = np.clip(rng.normal(45, 18, (128, 128)), 0, 255).astype(np.uint8)
    for x0, y0, x1, y1 in [(30, 20, 44, 108), (44, 56, 100, 70), (78, 20, 92, 108)]:
        cv2.rectangle(crop, (x0, y0), (x1, y1), 230, -1)
    _mg, mask, _blur, _contrast, polarity, _meta = _select_ink_mask_details(crop)
    assert polarity == "light_ink"
    assert float(mask.mean()) > 0.1
