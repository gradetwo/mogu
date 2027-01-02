"""Tests for the Stage 2 corpus -> canonical GlyphIR bridge and downstream L1/L2/font flow."""

from __future__ import annotations

import json
import zlib
from pathlib import Path

from mogu.corpus.bridge import ingest_stage2_glyphs, master_key_for, stage2_row_to_glyph_ir
from mogu.font.builder import build_ttf_font
from mogu.ir.validate import validate_ir
from mogu.orchestrator.pipelines import run_font_pipeline
from mogu.stats.category import build_category_skeleton
from mogu.stats.master_style import build_master_style_pack
from mogu.store.repository import Repository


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


def _seed_stage2(repo: Repository, *, record_id: str, char: str, script: str, callig: str, source_id: str, eligible: int = 1, prov: str = "authentic") -> None:
    repo.conn.execute(
        "INSERT OR IGNORE INTO corpus_sources (source_id, dataset_id) VALUES (?, ?)",
        (source_id, "test/dataset"),
    )
    repo.conn.execute(
        """INSERT OR REPLACE INTO corpus_stage0
           (record_id, source_id, dataset_id, char, provenance_class, quality_grade,
            production_eligible, reference_only, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, 0, '2026-01-01T00:00:00Z')""",
        (record_id, source_id, "test/dataset", char, prov, "A", eligible),
    )
    if char == "大":
        strokes = [
            _stroke("heng", [[160.0, 380.0], [500.0, 370.0], [840.0, 360.0]]),
            _stroke("pie", [[500.0, 180.0], [380.0, 560.0], [180.0, 860.0]]),
            _stroke("na", [[500.0, 420.0], [660.0, 650.0], [840.0, 860.0]]),
        ]
    else:
        strokes = [
            _stroke("heng", [[180.0, 320.0], [420.0, 310.0], [780.0, 290.0]]),
            _stroke("shu", [[500.0, 260.0], [502.0, 520.0], [495.0, 860.0]]),
            _stroke("na", [[500.0, 520.0], [650.0, 680.0], [830.0, 820.0]]),
        ]
    blob = zlib.compress(json.dumps(strokes, ensure_ascii=False).encode("utf-8"), 6)
    structural = {"ink_bbox": [180.0, 260.0, 830.0, 860.0], "aspect_ratio": 1.0, "zhonggong_ratio": 0.4}
    prior_log = {"rule_mode": "orthodox_hv_prior", "axis_jitter_after_deg": 2.0, "wobble_after": 4.0}
    repo.conn.execute(
        """INSERT OR REPLACE INTO corpus_stage2
           (record_id, source_id, dataset_id, char, script, effective_script, calligrapher,
            status, quality_grade, rule_mode, stroke_count, structural_json, strokes_z,
            prior_log_json, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, 'ok', 'A', 'orthodox_hv_prior', 3, ?, ?, ?, '2026-01-01T00:00:00Z')""",
        (record_id, source_id, "test/dataset", char, script, script, callig, json.dumps(structural), blob, json.dumps(prior_log)),
    )
    repo.conn.commit()


def test_stage2_row_to_glyph_ir_fields_and_validation() -> None:
    row = {
        "record_id": "abcdef1234567890",
        "source_id": "src:1",
        "dataset_id": "test/dataset",
        "char": "永",
        "script": "running",
        "calligrapher": "测试家",
        "quality_grade": "A",
        "provenance_class": "copy_A",
        "structural_json": json.dumps({"ink_bbox": [10, 20, 900, 950]}),
        "prior_log_json": json.dumps({"rule_mode": "running_cursive_adaptive", "axis_jitter_after_deg": 3.2, "wobble_after": 5.5}),
        "strokes_z": zlib.compress(
            json.dumps([
                _stroke("heng", [[100.0, 300.0], [500.0, 300.0], [900.0, 260.0]], r=6.0),
                _stroke("shu", [[500.0, 300.0], [500.0, 600.0], [500.0, 900.0]], r=4.0),
            ]).encode("utf-8")
        ),
    }
    ir, reason = stage2_row_to_glyph_ir(row)
    assert reason is None and ir is not None
    validate_ir(ir)
    assert ir["char"] == "永" and ir["script"] == "running"
    assert ir["provenance"]["master_id"] == master_key_for("测试家", "running")
    assert ir["provenance"]["provenance_grade"] == "tracing_copy"
    assert len(ir["strokes"]) == 2
    for st in ir["strokes"]:
        assert len(st["centerline_em"]) == len(st["widths_em"]) == len(st["width_left_em"]) == len(st["width_right_em"])
        assert all(w > 0 for w in st["widths_em"])
    assert ir["quality"]["accepted"] is True and ir["quality"]["confidence"] >= 0.9

    bad, reason_bad = stage2_row_to_glyph_ir({**row, "char": "永水"})
    assert bad is None and reason_bad == "non_single_char"
    empty, reason_empty = stage2_row_to_glyph_ir({**row, "strokes_z": None})
    assert empty is None and reason_empty == "empty_strokes"


def test_ingest_builds_l1_l2_font_and_is_idempotent(tmp_cfg, tmp_repo) -> None:
    callig = "测试家"
    for idx, ch in enumerate(("三", "大")):
        _seed_stage2(
            tmp_repo, record_id=f"rec{idx}00000000", char=ch, script="kai",
            callig=callig, source_id="src_kai",
        )
    # B-grade non-production row must be ignored.
    _seed_stage2(
        tmp_repo, record_id="skip00000000", char="火", script="kai",
        callig=callig, source_id="src_kai", eligible=0,
    )

    repo_iface = Repository(tmp_cfg.paths.db_path, tmp_cfg.paths.os_v2)
    try:
        res1 = ingest_stage2_glyphs(tmp_cfg, repo_iface, scripts=["kai"], progress=False)
        assert res1["persisted"] == 2 and res1["failed"] == 0
        assert res1["glyphs_table_total"] == 2

        res2 = ingest_stage2_glyphs(tmp_cfg, repo_iface, scripts=["kai"], progress=False)
        assert res2["persisted"] == 0 and res2["skipped_existing"] == 2

        mid = master_key_for(callig, "kai")
        rows = repo_iface.query_glyphs(master_id=mid, accepted=True)
        assert len(rows) == 2
        assert rows[0]["provenance_grade"] == "authentic"
        ir = repo_iface.load_ir(rows[0])
        validate_ir(ir)

        # L1 category skeleton should consume the bridged IRs (previously glyphs=0 -> empty).
        meta = build_category_skeleton(tmp_cfg, repo_iface, script="kai", full_charset=False)
        assert meta["counts"]["mixed"] == 2
        assert meta["counts"]["observed"] + meta["counts"]["mixed"] == 2
        skel_lines = (tmp_cfg.paths.layer1_dir / "kai" / "skeleton.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(skel_lines) == 2

        # L2 master style pack should consume the same master rows.
        pack = build_master_style_pack(tmp_cfg, repo_iface, mid, display_name=callig)
        assert pack["created_from"]["glyph_count"] == 2
        assert (tmp_cfg.paths.layer2_dir / mid / "style_pack.json").exists()

        # Font compilation from the bridged IRs succeeds and produces real outlines.
        irs = [repo_iface.load_ir(r) for r in rows]
        fres = build_ttf_font(tmp_cfg, master_id=mid, glyph_irs=irs, charset="三大", script="kai")
        assert fres.compiled_count == 2 and not fres.failed_glyphs
    finally:
        repo_iface.close()


def test_font_pipeline_infers_script_from_master_glyphs(tmp_cfg, tmp_repo) -> None:
    callig = "运行家"
    _seed_stage2(
        tmp_repo, record_id="run000000000", char="永", script="running",
        callig=callig, source_id="src_running",
    )
    repo_iface = Repository(tmp_cfg.paths.db_path, tmp_cfg.paths.os_v2)
    try:
        res = ingest_stage2_glyphs(tmp_cfg, repo_iface, scripts=["running"], progress=False)
        assert res["persisted"] == 1
        mid = master_key_for(callig, "running")
        out = run_font_pipeline(
            tmp_cfg, repo_iface, master_id=mid, style=None, charset="永",
            render_only=True, max_overview_pages=1,
        )
        assert out["compiled_count"] == 1
        row = repo_iface.conn.execute("SELECT style FROM fonts WHERE build_id = ?", (out["build_id"],)).fetchone()
        assert row["style"] == "running"
    finally:
        repo_iface.close()


def test_font_pipeline_quarantines_fragmented_glyph_and_rebuilds(tmp_cfg, tmp_repo, monkeypatch) -> None:
    from mogu.stats import canonical_medians as _cm
    monkeypatch.setattr(_cm, "canonical_skeleton_strokes", lambda *a, **kw: None)
    """A rare fragmented source glyph should be quarantined instead of failing the whole font."""
    callig = "隔离家"
    script = "kai"
    mid = master_key_for(callig, script)
    # Disconnected 20-dot glyph reproduces the Hough-spine fragmentation defect.
    fragmented_strokes = []
    for gy in range(5):
        for gx in range(5):
            x = 80.0 + gx * 185.0
            y = 80.0 + gy * 185.0
            fragmented_strokes.append(_stroke("dian", [[x, y], [x + 22.0, y + 28.0]], r=10.0))
    rows = [
        ("quo000000001", "永", [_stroke("heng", [[160., 320.], [500., 310.], [820., 300.]]),
                                  _stroke("shu", [[500., 250.], [500., 520.], [500., 850.]]),
                                  _stroke("na", [[500., 520.], [650., 680.], [830., 820.]])]),
        ("quo000000002", "火", fragmented_strokes),
    ]
    repo_iface = Repository(tmp_cfg.paths.db_path, tmp_cfg.paths.os_v2)
    try:
        repo_iface.conn.execute("INSERT OR IGNORE INTO corpus_sources (source_id, dataset_id) VALUES ('src_quarantine','test/dataset')")
        repo_iface.conn.commit()
        for rid, ch, strokes in rows:
            row = {
                "record_id": rid, "source_id": "src_quarantine", "dataset_id": "test/dataset",
                "char": ch, "script": script, "calligrapher": callig, "quality_grade": "A",
                "provenance_class": "authentic", "structural_json": "{}", "prior_log_json": "{}",
                "strokes_z": zlib.compress(json.dumps(strokes, ensure_ascii=False).encode("utf-8")),
            }
            ir, reason = stage2_row_to_glyph_ir(row)
            assert reason is None and ir is not None
            ir_p = tmp_cfg.paths.glyphs_dir / "quarantine" / f"{rid}.json"
            repo_iface.insert_glyph(ir, ir_p)

        out = run_font_pipeline(
            tmp_cfg, repo_iface, master_id=mid, style=script, charset="永火", render_only=True,
            max_overview_pages=1,
        )
        assert out["state"] == "compiled" and out["qa_status"] == "pending_qa"
        assert out["quarantined_count"] == 1
        assert out["quarantined_glyphs"][0]["char"] == "火"
        assert out["compiled_count"] == 1
        manifest = json.loads(Path(out["manifest_path"]).read_text(encoding="utf-8"))
        assert manifest["raster_check"]["passed"] is True
        assert manifest["quarantined_glyphs"][0]["char"] == "火"
        font_row = repo_iface.conn.execute("SELECT glyph_count, qa_status FROM fonts WHERE build_id=?", (out["build_id"],)).fetchone()
        assert font_row["glyph_count"] == 1 and font_row["qa_status"] == "pending_qa"
    finally:
        repo_iface.close()


def test_bridge_ingest_parallel_workers_and_l2_job(tmp_cfg, tmp_repo) -> None:
    callig = "并行家"
    for idx, ch in enumerate(("永", "水", "火", "木", "土")):
        _seed_stage2(
            tmp_repo, record_id=f"par{idx}00000000", char=ch, script="kai",
            callig=callig, source_id="src_par",
        )
    res = ingest_stage2_glyphs(
        tmp_cfg, tmp_repo, scripts=["kai"], progress=False, workers=4, batch_size=2
    )
    assert res["persisted"] == 5 and res["failed"] == 0
    assert res["target"]["workers"] == 4 and res["target"]["batch_size"] == 2
    mid = master_key_for(callig, "kai")
    rows = tmp_repo.query_glyphs(master_id=mid, accepted=True)
    assert len(rows) == 5
    for row in rows:
        p = Path(row["ir_path"])
        assert p.exists() and p.stat().st_size > 100

    from mogu.stats.master_style import build_master_style_pack_job

    job_res = build_master_style_pack_job((tmp_cfg, mid, callig, "kai", "2.0.0", True, 5))
    assert job_res["ok"] is True
    assert job_res["glyph_count"] == 5
    assert Path(job_res["style_pack"]).exists()


def test_full_force_ingest_prunes_stale_glyph_rows(tmp_cfg, tmp_repo) -> None:
    _seed_stage2(
        tmp_repo, record_id="keep00000000", char="永", script="kai",
        callig="测试家", source_id="src_kai",
    )
    repo_iface = Repository(tmp_cfg.paths.db_path, tmp_cfg.paths.os_v2)
    res = ingest_stage2_glyphs(
        tmp_cfg, repo_iface, scripts=None,
        force=True, progress=False,
    )
    assert res["persisted"] == 1 and res["glyphs_table_total"] == 1
    # Simulate a stale GlyphIR row left over from an earlier production run.
    repo_iface.conn.execute(
        """INSERT INTO glyphs
           (glyph_id, master_id, work_id, char, script, variant, provenance_grade,
            ir_path, ir_sha256, crop_sha256, confidence, accepted, source_plate_id,
            fit_run_id, created_at, source_sha256)
           VALUES ('stale/row/火/kai', 'm_x', 'w', '火', 'kai', 'traditional', 'authentic',
                   '/tmp/nonexistent.json', 'x', 'x', 0.9, 1, '', 'corpus_bridge_v1', '2025-01-01T00:00:00Z', 'old')"""
    )
    repo_iface.conn.execute(
        """INSERT INTO glyphs
           (glyph_id, master_id, work_id, char, script, variant, provenance_grade,
            ir_path, ir_sha256, crop_sha256, confidence, accepted, source_plate_id,
            fit_run_id, created_at, source_sha256)
           VALUES ('curated/plate1/永/0', 'm_curated', 'w_plate', '永', 'kai', 'traditional', 'authentic',
                   '/tmp/curated.json', 'c', 'c', 0.95, 1, 'plate1', 'fit_plate_run_1', '2025-01-01T00:00:00Z', '')"""
    )
    repo_iface.conn.commit()
    assert repo_iface.conn.execute("SELECT COUNT(*) FROM glyphs").fetchone()[0] == 3
    res2 = ingest_stage2_glyphs(
        tmp_cfg, repo_iface, scripts=None,
        force=True, progress=False,
    )
    assert res2["pruned_stale"] == 1
    assert res2["glyphs_table_total"] == 2
    assert repo_iface.conn.execute("SELECT COUNT(*) FROM glyphs WHERE glyph_id='stale/row/火/kai'").fetchone()[0] == 0


def test_font_pipeline_wires_production_guard_probe(tmp_cfg, tmp_repo, monkeypatch) -> None:
    """r17: run_font_pipeline must pass the shared guard probe into tiered transfer."""
    callig = "护栏家"
    _seed_stage2(
        tmp_repo, record_id="guard00000001", char="永", script="kai",
        callig=callig, source_id="src_guard",
    )
    repo_iface = Repository(tmp_cfg.paths.db_path, tmp_cfg.paths.os_v2)
    try:
        ingest_stage2_glyphs(tmp_cfg, repo_iface, scripts=["kai"], progress=False)
        mid = master_key_for(callig, "kai")
        from mogu.orchestrator import pipelines as _pl

        captured: dict = {}
        orig = _pl._apply_tiered_style_transfer_fill

        def _wrap(*args, **kwargs):
            captured["guard_probe"] = kwargs.get("guard_probe")
            return orig(*args, **kwargs)

        monkeypatch.setattr(_pl, "_apply_tiered_style_transfer_fill", _wrap)
        out = run_font_pipeline(
            tmp_cfg, repo_iface, master_id=mid, style="kai", charset="永",
            render_only=True, max_overview_pages=1,
        )
        probe = captured.get("guard_probe")
        assert callable(probe)
        broken = {
            "char": "风", "script": "kai", "provenance": {},
            "strokes": [{"kind": "heng", "centerline_em": [[100, 500], [900, 500]], "widths_em": [20, 20]}],
        }
        assert probe(broken) is False
        assert out["compiled_count"] == 1
    finally:
        repo_iface.close()
