"""End-to-end production pipelines: plate fitting, unseen character composition, and font compilation."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mogu.compose.candidates import CandidateRecord
from mogu.compose.constraints import build_agent_constraints
from mogu.compose.request_builder import build_style_fit_request
from mogu.config import MoguConfig
from mogu.font.builder import build_ttf_font
from mogu.font.coverage import analyze_ttf_coverage
from mogu.font.render import render_font_qa_sheets
from mogu.ingest.curator import consume_crop_manifest
from mogu.ingest.fit_ingest import ingest_fit_run
from mogu.orchestrator.jobs import JobStateMachine
from mogu.orchestrator.runner import YanshiFitRunner
from mogu.store.blobs import BlobStore
from mogu.store.repository import Repository
from mogu.vision.provider import VLMProvider, create_vlm_provider
from mogu.vision.queue import HumanReviewQueue
from mogu.vision.roles.blind_rank import run_blind_rank
from mogu.vision.roles.curator import run_vision_curator
from mogu.vision.roles.fit_critic import run_fit_critic
from mogu.vision.roles.font_qa import run_font_qa
from mogu.vision.roles.style_auditor import run_style_auditor


def _find_glyph_images(run_out_dir: Path, glyph_id: str, char: str) -> tuple[Path | None, Path | None]:
    """Locate target crop and rendered fit PNG for a glyph inside a yanshi-fit output directory."""
    target_candidates = [
        run_out_dir / f"{glyph_id}_target.png",
        run_out_dir / "target.png",
        run_out_dir / "residuals" / f"{glyph_id}_target.png",
        run_out_dir / "residuals" / f"{char}_target.png",
    ]
    render_candidates = [
        run_out_dir / f"{glyph_id}_render.png",
        run_out_dir / "render.png",
        run_out_dir / "residuals" / f"{glyph_id}_render.png",
        run_out_dir / "residuals" / f"{char}_render.png",
    ]
    t_path = next((p for p in target_candidates if p.exists()), None)
    r_path = next((p for p in render_candidates if p.exists()), None)
    return t_path, r_path


def run_plate_pipeline(
    cfg: MoguConfig,
    repo: Repository,
    blobs: BlobStore,
    *,
    plate_id: str,
    plate_image: Path,
    master_id: str,
    work_id: str,
    script: str = "kai",
    provenance_grade: str = "authentic",
    runner: YanshiFitRunner | None = None,
    curator_provider: VLMProvider | None = None,
    critic_provider: VLMProvider | None = None,
    existing_manifest: Path | None = None,
    draft_transcription: list[str] | None = None,
    max_refine_rounds: int | None = None,
) -> dict[str, Any]:
    """Full plate pipeline: Curator -> yanshi-fit -> FitCritic <-> Refine loop -> Ingest -> Queue."""
    cfg.ensure_dirs()
    run_id = f"plate_{plate_id}_{uuid.uuid4().hex[:8]}"
    run_dir = cfg.paths.runs / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    sm = JobStateMachine(repo, kind="plate", run_id=run_id)
    queue = HumanReviewQueue(cfg.paths.review_queue_path)
    fit_runner = runner or YanshiFitRunner(cfg.yanshi)
    rounds_limit = max(1, int(max_refine_rounds if max_refine_rounds is not None else cfg.vision.max_refine_rounds))

    try:
        # 1. Curate
        sm.transition("curator_pending", payload={"plate_id": plate_id})
        if existing_manifest is not None:
            manifest = consume_crop_manifest(existing_manifest)
        else:
            c_prov = curator_provider or create_vlm_provider(
                cfg.vision, role="curator", cache_dir=cfg.vision.cache_dir, raw_log_dir=run_dir / "vlm_raw"
            )
            manifest = run_vision_curator(
                c_prov,
                plate_id=plate_id,
                plate_image=plate_image,
                out_dir=run_dir / "curator",
                draft_transcription=draft_transcription,
            )
        manifest_path = run_dir / "crop_manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        # 2. Initial fit-plate
        sm.transition("fit_queued", payload={"glyph_count": len(manifest.get("chars") or manifest.get("glyphs") or [])})
        sm.transition("fitting", payload={"round": 1})
        fit_res = fit_runner.fit_plate(manifest, run_dir / "round_1", plate_image=plate_image, script=script)
        sm.transition("fit_done", payload={"out_dir": str(fit_res.out_dir), "protocol": fit_res.protocol})

        # 3. Ingest round 1
        ingest_summary = ingest_fit_run(
            cfg,
            repo,
            blobs,
            run_dir=fit_res.out_dir,
            master_id=master_id,
            work_id=work_id,
            provenance_grade=provenance_grade,
        )

        # 4. FitCritic <-> Refine loop on ingested glyphs
        verdicts: list[dict[str, Any]] = []
        escalated_glyphs: list[str] = []
        critic = critic_provider
        if critic is None and cfg.vision.model_fit_critic:
            critic = create_vlm_provider(
                cfg.vision, role="fit_critic", cache_dir=cfg.vision.cache_dir, raw_log_dir=run_dir / "vlm_raw"
            )

        sm.transition("critic_reviewing", payload={"ingested": ingest_summary["ingested"]})
        if critic is not None:
            ingested_ids = set(ingest_summary.get("ingested", []))
            all_master_rows = repo.query_glyphs(master_id=master_id)
            glyph_rows = [r for r in all_master_rows if not ingested_ids or r["glyph_id"] in ingested_ids]
            for row in glyph_rows:
                gid = row["glyph_id"]
                ir_doc = repo.load_ir(row)
                t_path, r_path = _find_glyph_images(fit_res.out_dir, gid, row["char"])
                if t_path is None or r_path is None:
                    continue
                current_out = fit_res.out_dir
                passed = False
                prev_overall = None
                for r_num in range(1, rounds_limit + 1):
                    v, decision, _panel_info = run_fit_critic(
                        critic,
                        glyph_id=gid,
                        ir_doc=ir_doc,
                        target_path=t_path,
                        render_path=r_path,
                        out_dir=run_dir / "critic" / gid / f"r{r_num}",
                        gates=cfg.gates,
                        round_num=r_num,
                        prev_overall=prev_overall,
                    )
                    prev_overall = float((v.get("scores") or {}).get("overall", 0.0))
                    verdicts.append(v)
                    repo.set_verdict(v, evidence_dir=str(run_dir / "critic" / gid / f"r{r_num}"))
                    if decision.action == "pass":
                        repo.mark_accepted(gid, True, agent_review=v)
                        passed = True
                        break
                    if decision.action in ("revise", "re_review") and r_num < rounds_limit:
                        sm.transition("revise", payload={"glyph_id": gid, "round": r_num})
                        sm.transition("refining", payload={"glyph_id": gid, "round": r_num + 1})
                        constraints, _is_noop = build_agent_constraints(
                            v,
                            ir_doc,
                            run_dir / f"refine_{gid}_r{r_num + 1}" / "weight_map.png",
                        )
                        ref_res = fit_runner.refine(
                            constraints,
                            run_dir / f"refine_{gid}_r{r_num + 1}",
                            plate_image=plate_image,
                            char=row["char"],
                            script=row["script"],
                        )
                        current_out = ref_res.out_dir
                        ingest_fit_run(
                            cfg,
                            repo,
                            blobs,
                            run_dir=current_out,
                            master_id=master_id,
                            work_id=work_id,
                            provenance_grade=provenance_grade,
                            allow_update=True,
                        )
                        new_t, new_r = _find_glyph_images(current_out, gid, row["char"])
                        if new_t and new_r:
                            t_path, r_path = new_t, new_r
                        updated_rows = repo.query_glyphs(master_id=master_id, char=row["char"])
                        if updated_rows:
                            ir_doc = repo.load_ir(updated_rows[0])
                        sm.transition("critic_reviewing", payload={"glyph_id": gid, "round": r_num + 1})
                        continue
                    break

                if not passed:
                    escalated_glyphs.append(gid)
                    queue.enqueue(
                        glyph_id=gid,
                        reason=f"Did not pass FitCritic within {rounds_limit} rounds",
                        evidence_paths=[str(run_dir / "critic" / gid)],
                        agent_verdict_id=verdicts[-1]["verdict_id"] if verdicts else None,
                        metadata={"item_type": "fit_critic_escalation", "run_id": run_id},
                    )

        final_state = "human_queue" if escalated_glyphs else "accepted"
        sm.transition(final_state, payload={"ingested": ingest_summary["ingested"], "escalated": len(escalated_glyphs)})
        return {
            "run_id": run_id,
            "state": final_state,
            "plate_id": plate_id,
            "manifest_path": str(manifest_path),
            "ingest": ingest_summary,
            "verdict_count": len(verdicts),
            "escalated_glyphs": escalated_glyphs,
        }
    except Exception as exc:  # noqa: BLE001
        if sm.state not in ("accepted", "rejected", "human_queue"):
            sm.transition("human_queue", payload={"error": str(exc)})
        raise


def run_unseen_pipeline(
    cfg: MoguConfig,
    repo: Repository,
    blobs: BlobStore,
    *,
    master_id: str,
    chars: list[str],
    script: str = "kai",
    num_candidates: int = 3,
    allow_imitation: bool = False,
    runner: YanshiFitRunner | None = None,
    blind_rank_provider: VLMProvider | None = None,
    style_auditor_provider: VLMProvider | None = None,
    reference_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Full unseen character pipeline: StyleFitRequest -> yanshi-fit style-fit -> BlindRank -> StyleAuditor."""
    cfg.ensure_dirs()
    run_id = f"unseen_{master_id}_{uuid.uuid4().hex[:8]}"
    run_dir = cfg.paths.runs / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    sm = JobStateMachine(repo, kind="unseen", run_id=run_id)
    queue = HumanReviewQueue(cfg.paths.review_queue_path)
    fit_runner = runner or YanshiFitRunner(cfg.yanshi)
    refs = reference_paths or []

    results: list[dict[str, Any]] = []
    accepted_renders: list[Path] = []
    escalated: list[str] = []

    try:
        sm.transition("composed", payload={"master_id": master_id, "char_count": len(chars)})
        sm.transition("style_fit_queued", payload={"chars": "".join(chars)})

        per_char_cands: list[tuple[str, dict[str, Any], Path, list[CandidateRecord]]] = []
        for ch in chars:
            req = build_style_fit_request(
                cfg,
                master_id=master_id,
                char=ch,
                script=script,
                num_candidates=num_candidates,
                allow_imitation=allow_imitation,
            )
            char_dir = run_dir / f"u{ord(ch):04X}"
            fit_res = fit_runner.style_fit(req, char_dir)

            cand_records: list[CandidateRecord] = []
            ir_files = sorted(fit_res.out_dir.glob("cand_*_ir.json")) or sorted(fit_res.out_dir.glob("*.json"))
            for idx, ir_file in enumerate(ir_files):
                stem = ir_file.stem.replace("_ir", "")
                png_file = fit_res.out_dir / f"{stem}.png"
                if not png_file.exists():
                    png_file = fit_res.out_dir / f"{stem}_render.png"
                if not png_file.exists():
                    continue
                cand_records.append(
                    CandidateRecord(
                        candidate_id=f"{ch}_c{idx + 1}",
                        ir_path=ir_file,
                        render_path=png_file,
                        energy=0.0,
                        dhash="",
                        energy_breakdown={},
                    )
                )
            per_char_cands.append((ch, req, char_dir, cand_records))

        sm.transition("candidates_ready", payload={"total_chars": len(per_char_cands)})
        sm.transition("blind_ranking", payload={"master_id": master_id})

        for ch, req, char_dir, cand_records in per_char_cands:
            winner_id: str | None = None
            verdict_id: str | None = None
            if cand_records and (blind_rank_provider is not None or cfg.vision.model_blind_rank):
                br_prov = blind_rank_provider or create_vlm_provider(
                    cfg.vision, role="blind_rank", cache_dir=cfg.vision.cache_dir, raw_log_dir=run_dir / "vlm_raw"
                )
                v, winner_id, _ = run_blind_rank(
                    br_prov,
                    char=ch,
                    script=script,
                    master_id=master_id,
                    candidates=cand_records,
                    reference_paths=refs,
                    out_dir=char_dir / "blind_rank",
                )
                verdict_id = v["verdict_id"]
                repo.set_verdict(v)
                if winner_id:
                    win_rec = next((c for c in cand_records if c.candidate_id == winner_id), None)
                    if win_rec:
                        accepted_renders.append(win_rec.render_path)
                else:
                    escalated.append(ch)
                    queue.enqueue(
                        glyph_id=f"unseen:{master_id}:{ch}",
                        reason="BlindRank did not select a passing candidate",
                        evidence_paths=[str(char_dir / "blind_rank")],
                        agent_verdict_id=verdict_id,
                        metadata={"item_type": "blind_rank_escalation", "run_id": run_id},
                    )
            results.append(
                {
                    "char": ch,
                    "request_sha256": req["request_sha256"],
                    "candidate_count": len(cand_records),
                    "winner_id": winner_id,
                    "verdict_id": verdict_id,
                }
            )

        audit_verdict: dict[str, Any] | None = None
        if accepted_renders and (style_auditor_provider is not None or cfg.vision.model_style_auditor):
            sa_prov = style_auditor_provider or create_vlm_provider(
                cfg.vision, role="style_auditor", cache_dir=cfg.vision.cache_dir, raw_log_dir=run_dir / "vlm_raw"
            )
            audit_verdict = run_style_auditor(
                sa_prov,
                master_id=master_id,
                script=script,
                sample_paths=accepted_renders,
                reference_paths=refs or accepted_renders[:4],
                factual_stats={"accepted_count": len(accepted_renders), "total_requested": len(chars)},
                out_dir=run_dir / "style_audit",
            )
            repo.set_verdict(audit_verdict)

        final_state = "human_queue" if escalated else "accepted"
        sm.transition(final_state, payload={"chars": len(chars), "accepted": len(accepted_renders)})
        return {
            "run_id": run_id,
            "state": final_state,
            "master_id": master_id,
            "script": script,
            "results": results,
            "escalated_chars": escalated,
            "style_audit": audit_verdict,
        }
    except Exception as exc:  # noqa: BLE001
        if sm.state not in ("accepted", "human_queue"):
            sm.transition("human_queue", payload={"error": str(exc)})
        raise


def run_font_pipeline(
    cfg: MoguConfig,
    repo: Repository,
    *,
    master_id: str,
    style: str = "kai",
    weight: str = "Regular",
    charset: str = "gb2312",
    qa_provider: VLMProvider | None = None,
    render_only: bool = False,
) -> dict[str, Any]:
    """Full font release pipeline: Collect -> Build TTF -> DB register -> Specimens -> FontQA -> Persist."""
    cfg.ensure_dirs()
    sm = JobStateMachine(repo, kind="font")
    try:
        glyph_rows = repo.query_glyphs(master_id=master_id, accepted=True)
        glyph_irs = [repo.load_ir(r) for r in glyph_rows]
        if not glyph_irs:
            raise ValueError(f"No accepted glyphs found for master '{master_id}'")

        sm.transition("outline_building", payload={"master_id": master_id, "glyph_count": len(glyph_irs)})
        res = build_ttf_font(
            cfg,
            master_id=master_id,
            glyph_irs=glyph_irs,
            weight=weight,
            charset=charset,
        )
        repo.create_font_build(
            build_id=res.build_id,
            master_id=master_id,
            style=style,
            weight=weight,
            ttf_path=res.ttf_path,
            glyph_count=res.compiled_count,
            gb2312_coverage=int(res.coverage["gb2312_covered"]),
            qa_status="pending_qa",
            manifest_path=res.manifest_path,
        )
        sm.transition("compiled", payload={"build_id": res.build_id, "compiled_count": res.compiled_count})

        build_dir = res.manifest_path.parent
        sheets = render_font_qa_sheets(res.ttf_path, build_dir / "qa_sheets")
        coverage = analyze_ttf_coverage(res.ttf_path)

        qa_verdict: dict[str, Any] | None = None
        qa_status = "pending_qa"
        if not render_only and (qa_provider is not None or cfg.vision.model_font_qa):
            sm.transition("font_qa_reviewing", payload={"build_id": res.build_id})
            prov = qa_provider or create_vlm_provider(
                cfg.vision, role="font_qa", cache_dir=cfg.vision.cache_dir, raw_log_dir=build_dir / "vlm_raw"
            )
            manifest_data = json.loads(res.manifest_path.read_text(encoding="utf-8"))
            specimen_paths = [Path(sheets["multisize_path"]), Path(sheets["vertical_path"])] + [
                Path(p) for p in sheets["overview_paths"]
            ]
            qa_verdict = run_font_qa(
                prov,
                build_id=res.build_id,
                master_id=master_id,
                specimen_paths=specimen_paths,
                coverage_report=coverage,
                manifest_summary=manifest_data,
            )
            qa_status = "passed" if qa_verdict.get("verdict") == "pass" else str(qa_verdict.get("verdict", "failed"))
            manifest_data["qa_verdict_id"] = qa_verdict["verdict_id"]
            manifest_data["qa_status"] = qa_status
            manifest_data["qa_updated_at"] = datetime.now(timezone.utc).isoformat()
            manifest_data["raster_check"] = sheets.get("raster_check", {})
            res.manifest_path.write_text(json.dumps(manifest_data, ensure_ascii=False, indent=2), encoding="utf-8")

            repo.update_font_qa_status(res.build_id, qa_status)
            repo.set_verdict(qa_verdict)
            sm.transition("published" if qa_status == "passed" else "failed", payload={"qa_status": qa_status})

        return {
            "run_id": sm.run_id,
            "state": sm.state,
            "build_id": res.build_id,
            "ttf_path": str(res.ttf_path),
            "manifest_path": str(res.manifest_path),
            "compiled_count": res.compiled_count,
            "failed_count": len(res.failed_glyphs),
            "gb2312_covered": res.coverage["gb2312_covered"],
            "sheets": sheets,
            "qa_status": qa_status,
            "qa_verdict": qa_verdict,
        }
    except Exception as exc:  # noqa: BLE001
        if sm.state not in ("published", "failed"):
            sm.transition("failed", payload={"error": str(exc)})
        raise
