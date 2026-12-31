"""Command-line interface for the Mogu Calligraphy Asset Platform (python -m mogu.cli)."""

from __future__ import annotations

import argparse
import json
from mogu.ir.canonical import atomic_write_json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mogu.benchmark.golden import run_golden_benchmark
from mogu.benchmark.metrics import compute_pipeline_diagnostics
from mogu.compose.candidates import CandidateRecord
from mogu.compose.constraints import build_agent_constraints
from mogu.compose.request_builder import build_style_fit_request
from mogu.parallel import resolve_workers
from mogu.config import load_config
from mogu.font.builder import build_ttf_font
from mogu.font.coverage import analyze_ttf_coverage
from mogu.font.render import render_font_qa_sheets
from mogu.ingest.curator import consume_crop_manifest
from mogu.ingest.fit_ingest import ingest_fit_run
from mogu.ir.canonical import canonical_script
from mogu.ir.migrate import migrate_l0_chassis
from mogu.ir.validate import validate_ir_or_plate
from mogu.orchestrator.pipelines import run_font_pipeline, run_plate_pipeline, run_unseen_pipeline
from mogu.stats.category import audit_category_skeleton, build_category_skeleton
from mogu.stats.master_style import build_master_style_pack
from mogu.stats.skeleton_export import export_target_skeleton_bank
from mogu.store.blobs import BlobStore
from mogu.store.repository import Repository
from mogu.vision.provider import create_vlm_provider
from mogu.vision.queue import HumanReviewQueue
from mogu.vision.roles.blind_rank import run_blind_rank
from mogu.vision.roles.curator import run_vision_curator
from mogu.vision.roles.fit_critic import run_fit_critic
from mogu.vision.roles.font_qa import run_font_qa
from mogu.vision.roles.style_auditor import run_style_auditor


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _open_repo(cfg) -> Repository:
    cfg.ensure_dirs()
    return Repository(cfg.paths.db_path, cfg.paths.os_v2)




def _cmd_select_exemplars(args: argparse.Namespace) -> int:
    from mogu.corpus.active_select import select_golden_exemplars

    cfg = load_config(args.config)
    chassis_path = Path(args.chassis) if args.chassis else (cfg.paths.layer0_dir / "chassis_10k.jsonl")
    rows: list[dict[str, Any]] = []
    if chassis_path.exists():
        for line in chassis_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    res = select_golden_exemplars(rows, k=int(args.k))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_json(res)
    return 0


def _cmd_export_skeleton_bank(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    repo = _open_repo(cfg)
    try:
        rows = repo.query_glyphs(master_id=args.master, accepted=True if not args.include_unaccepted else None)
        irs = [repo.load_ir(r) for r in rows]
        out_path = Path(args.out) if args.out else (cfg.paths.layer2_dir / args.master / "target_style_skeleton.jsonl")
        summary = export_target_skeleton_bank(irs, out_path, master_id=args.master, script=args.script)
        _print_json(summary)
        return 0
    finally:
        repo.close()


def _cmd_migrate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    cfg.ensure_dirs()
    src = Path(args.src) if args.src else (cfg.paths.legacy / "os/layer0/topology_chassis_10k.jsonl")
    out = Path(args.out) if args.out else (cfg.paths.layer0_dir / "chassis_10k.jsonl")
    summary = migrate_l0_chassis(src, out)
    _print_json(summary)
    return 0


def _cmd_curator(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    cfg.ensure_dirs()
    img_path = Path(args.image)
    out_path = Path(args.out)
    if args.manifest_in:
        res = consume_crop_manifest(args.manifest_in)
        _print_json(res)
        return 0
    provider = create_vlm_provider(cfg.vision, role="curator", cache_dir=cfg.vision.cache_dir)
    manifest = run_vision_curator(
        provider,
        plate_id=args.plate,
        plate_image=img_path,
        out_dir=out_path.parent,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_json({"status": "ok", "out": str(out_path), "glyph_count": len(manifest.get("chars") or manifest.get("glyphs") or [])})
    return 0


def _cmd_noise_curator(args: argparse.Namespace) -> int:
    import cv2
    import numpy as np
    from mogu.corpus.char_prior import build_char_prior, load_char_prior_snapshot
    from mogu.corpus.stage01 import _load_chassis, compute_stage0_from_crop
    from mogu.vision.provider import create_vlm_provider
    from mogu.vision.roles.noise_curator import run_noise_curator

    cfg = load_config(args.config)
    cfg.ensure_dirs()
    img_path = Path(args.image)
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit(f"cannot read image: {img_path}")
    chassis_path = Path(args.chassis) if args.chassis else (cfg.paths.layer0_dir / "chassis_10k.jsonl")
    snap_path = Path(args.char_prior_snapshot) if args.char_prior_snapshot else (cfg.paths.layer0_dir / "char_prior_snapshot.jsonl")
    chassis_entry = _load_chassis(str(chassis_path) if chassis_path.exists() else None).get(args.char)
    snap_entry = load_char_prior_snapshot(str(snap_path) if snap_path.exists() else None).get(args.char)
    char_prior = build_char_prior(args.char, args.script, chassis_entry, snap_entry) if args.use_prior else None
    c0, _mg, mask = compute_stage0_from_crop(
        gray, 0.0, {}, None, int(gray.shape[1]), int(gray.shape[0]), char_prior=char_prior
    )
    prior_decision = {k: v for k, v in json.loads(c0.get("metrics_json") or "{}").items() if k.startswith("prior_") or k == "char_prior_applied"}
    provider = create_vlm_provider(cfg.vision, role="noise_curator", cache_dir=cfg.vision.cache_dir)
    out_path = Path(args.out)
    res = run_noise_curator(
        provider,
        image_path=img_path,
        mask=mask,
        char=args.char,
        script=args.script,
        out_dir=out_path.parent,
        glyph_id=args.glyph_id or "",
        char_prior=char_prior,
        benchmark_stroke_count=(char_prior or {}).get("stroke_count"),
        prior_decision=prior_decision,
        binarization=(json.loads(c0.get("metrics_json") or "{}") or {}).get("binarization"),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"verdict": res["verdict"], "audit": res["audit"]}
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.cleaned_mask:
        cv2.imwrite(str(Path(args.cleaned_mask)), (res["mask"].astype(np.uint8) * 255))
    _print_json({"status": "ok", "out": str(out_path), "verdict": res["verdict"].get("verdict"), "erase_source": res["audit"].get("erase_source")})
    return 0


def _cmd_fit(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.fit_cmd == "ingest":
        repo = _open_repo(cfg)
        blobs = BlobStore(cfg.paths.blobs_dir)
        try:
            summary = ingest_fit_run(
                cfg,
                repo,
                blobs,
                run_dir=Path(args.run_dir),
                master_id=args.master,
                work_id=args.work,
                provenance_grade=args.grade,
            )
            _print_json(summary)
            return 0
        finally:
            repo.close()

    if args.fit_cmd == "critic":
        ir_doc = json.loads(Path(args.ir).read_text(encoding="utf-8"))
        out_dir = Path(args.out_dir)
        provider = create_vlm_provider(
            cfg.vision, role="fit_critic", cache_dir=cfg.vision.cache_dir, raw_log_dir=out_dir / "vlm_raw"
        )
        verdict, decision, _panel_info = run_fit_critic(
            provider,
            glyph_id=str(ir_doc.get("glyph_id", "unknown")),
            ir_doc=ir_doc,
            target_path=Path(args.target),
            render_path=Path(args.render),
            out_dir=out_dir,
            gates=cfg.gates,
            round_num=int(args.round),
        )
        if args.out_constraints and decision.action in ("revise", "re_review"):
            constraints, _needs_review = build_agent_constraints(
                verdict,
                ir_doc,
                out_dir / "weight_map.png",
            )
            c_path = Path(args.out_constraints)
            c_path.parent.mkdir(parents=True, exist_ok=True)
            c_path.write_text(json.dumps(constraints, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_json({"verdict": verdict, "gate_decision": decision.action, "reason": decision.reason})
        return 0 if decision.action == "pass" else 2

    return 1


def _run_physics_prior_phase(
    cfg,
    master_ids: list[str],
    *,
    default_workers: int = 1,
    limit: int = 12,
    cache_dir: str | Path | None = None,
    skip_fresh: bool = True,
) -> dict[str, Any]:
    """Run the optional batch physics-prior phase after style packs are built."""
    from mogu.stats.physics_style import build_physics_prior_all_masters

    return build_physics_prior_all_masters(
        cfg,
        master_ids=master_ids,
        db_path=cfg.paths.db_path,
        cache_dir=Path(cache_dir) if cache_dir else (Path.home() / ".cache" / "mogu_corpus_images"),
        limit=int(limit),
        write_style_pack=True,
        workers=max(1, int(default_workers or 1)),
        skip_fresh=bool(skip_fresh),
        progress=True,
    )


def _parse_char_list_arg(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    text = str(raw).replace("，", ",").replace(",", " ").strip()
    if not text:
        return None
    chars = [tok for tok in text.split() if tok]
    # Support a compact string without separators too (e.g. --chars 十凵丸).
    if len(chars) == 1 and len(chars[0]) > 1:
        chars = list(chars[0])
    return chars or None


def _cmd_stats(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.stats_cmd == "build-category":
        repo = _open_repo(cfg)
        chars_arg = _parse_char_list_arg(getattr(args, "chars", None))
        try:
            if getattr(args, "all_scripts", False):
                scripts = ("kai", "running", "cursive", "clerical", "seal")
                results = {}
                errors: list[dict[str, str]] = []
                t_all = time.perf_counter()
                req_workers = getattr(args, "workers", None)
                outer_workers = resolve_workers(req_workers, item_count=len(scripts))
                common = dict(
                    full_charset=args.full_charset,
                    version=args.out_version or "2.0.0",
                    skip_fresh=bool(getattr(args, "skip_fresh", True)),
                    chars=chars_arg,
                )
                if outer_workers > 1 and len(scripts) > 1:
                    from concurrent.futures import ProcessPoolExecutor
                    from mogu.stats.category import build_category_skeleton_job

                    # Outer pool parallelizes scripts; keep each child single-threaded
                    # to avoid nested process pools and oversubscription.
                    inner = dict(common, workers=1)
                    payloads = [(cfg, sc, inner) for sc in scripts]
                    with ProcessPoolExecutor(max_workers=outer_workers) as pool:
                        for out in pool.map(build_category_skeleton_job, payloads, chunksize=1):
                            sc = out.get("script")
                            if out.get("ok"):
                                results[sc] = out["result"]
                                print(f"[L1 build-category] {sc} done in parallel", file=sys.stderr, flush=True)
                            else:
                                errors.append({"script": str(sc), "error": str(out.get("error") or "unknown")})
                else:
                    for sc in scripts:
                        t_sc = time.perf_counter()
                        print(f"[L1 build-category] {sc} started...", file=sys.stderr, flush=True)
                        try:
                            results[sc] = build_category_skeleton(
                                cfg, repo, script=sc, workers=req_workers, **common
                            )
                            results[sc]["elapsed_sec"] = round(time.perf_counter() - t_sc, 2)
                            print(
                                f"[L1 build-category] {sc} done in {results[sc]['elapsed_sec']}s",
                                file=sys.stderr,
                                flush=True,
                            )
                        except Exception as exc:  # noqa: BLE001 - isolate per-script failure
                            errors.append({"script": sc, "error": f"{type(exc).__name__}: {exc}"[:500]})
                _print_json({
                    "status": "built_all" if not errors else "built_all_with_errors",
                    "workers": outer_workers,
                    "elapsed_sec": round(time.perf_counter() - t_all, 2),
                    "errors": errors,
                    "scripts": results,
                })
                return 0 if not errors else 2
            if not args.script:
                print("stats build-category requires --script <name> or --all-scripts", file=sys.stderr)
                return 2
            res = build_category_skeleton(
                cfg,
                repo,
                script=args.script,
                full_charset=args.full_charset,
                version=args.out_version or "2.0.0",
                skip_fresh=bool(getattr(args, "skip_fresh", True)),
                chars=chars_arg,
                workers=getattr(args, "workers", None),
            )
            _print_json(res)
            return 0
        finally:
            repo.close()

    if args.stats_cmd == "build-style":
        repo = _open_repo(cfg)
        t_style_all = time.perf_counter()
        try:
            if getattr(args, "all_corpus", False):
                from mogu.store import lakehouse as _lh
                _lake = _lh.resolve_stage_lake_dir(cfg.paths.db_path, None, stage_store="auto")
                if _lake is not None:
                    rows = _lh.query_lake_rows(
                        cfg.paths.db_path, _lake,
                        """SELECT master_key, calligrapher, script_category, glyph_count
                           FROM corpus_stage3_master_assets
                           ORDER BY glyph_count DESC, master_key""",
                    )
                else:
                    rows = repo.conn.execute(
                        """SELECT master_key, calligrapher, script_category, glyph_count
                           FROM corpus_stage3_master_assets
                           ORDER BY glyph_count DESC, master_key"""
                    ).fetchall()
                limit = getattr(args, "limit", None)
                if limit is not None and int(limit) > 0:
                    rows = rows[: int(limit)]
                shard_count = int(getattr(args, "shard_count", 1) or 1)
                shard_index = int(getattr(args, "shard_index", 0) or 0)
                if shard_count > 1:
                    if shard_index < 0 or shard_index >= shard_count:
                        print("--shard-index must be in [0, --shard-count)", file=sys.stderr)
                        return 2
                    rows = rows[shard_index::shard_count]
                out_rows: list[dict[str, Any]] = []
                errors: list[dict[str, str]] = []
                style_workers = resolve_workers(getattr(args, "workers", None), item_count=len(rows))
                version = args.out_version or "2.0.0"
                if style_workers > 1 and len(rows) > 1:
                    from concurrent.futures import ProcessPoolExecutor
                    from mogu.stats.master_style import build_master_style_pack_job

                    payloads = [
                        (
                            cfg,
                            str(row["master_key"]),
                            str(row["calligrapher"] or ""),
                            str(row["script_category"] or ""),
                            version,
                            True,
                            int(row["glyph_count"] or 0),
                            bool(getattr(args, "skip_fresh", True)),
                        )
                        for row in rows
                    ]
                    results: list[dict[str, Any]] = []
                    with ProcessPoolExecutor(max_workers=min(style_workers, len(payloads))) as pool:
                        for res in pool.map(build_master_style_pack_job, payloads, chunksize=1):
                            results.append(res)
                    for res in results:
                        if res.get("ok"):
                            out_rows.append({k: v for k, v in res.items() if k != "ok"})
                        else:
                            errors.append({"master_id": res["master_id"], "error": res.get("error", "unknown")})
                else:
                    prior_cache: dict[str, Any] = {}
                    for row in rows:
                        mid = str(row["master_key"])
                        try:
                            pack = build_master_style_pack(
                                cfg,
                                repo,
                                master_id=mid,
                                display_name=str(row["calligrapher"] or mid),
                                version=version,
                                _cache=prior_cache,
                                skip_fresh=bool(getattr(args, "skip_fresh", True)),
                            )
                            out_rows.append(
                                {
                                    "master_id": mid,
                                    "calligrapher": str(row["calligrapher"] or ""),
                                    "script": str(row["script_category"] or ""),
                                    "source_glyph_count": int(row["glyph_count"] or 0),
                                    "glyph_count": int(pack["created_from"]["glyph_count"]),
                                    "outliers": len(pack.get("outliers") or []),
                                    "sample_size_tier": pack.get("sample_size_tier"),
                                    "low_sample": bool(pack.get("low_sample", False)),
                                    "effective_sample_size": pack.get("effective_sample_size"),
                                    "style_pack": str(cfg.paths.layer2_dir / mid / "style_pack.json"),
                                }
                            )
                        except Exception as exc:  # noqa: BLE001 - batch reports per-master failures
                            errors.append({"master_id": mid, "error": str(exc)})
                elapsed_style = round(time.perf_counter() - t_style_all, 2)
                summary = {
                    "status": "built_all_corpus",
                    "requested": len(rows),
                    "built": len(out_rows),
                    "failed": len(errors),
                    "workers": style_workers,
                    "elapsed_sec": elapsed_style,
                    "masters_per_sec": round(len(out_rows) / max(0.001, elapsed_style), 2),
                    "low_sample_masters": sum(1 for m in out_rows if m.get("low_sample")),
                    "sample_size_tiers": {
                        tier: sum(1 for m in out_rows if m.get("sample_size_tier") == tier)
                        for tier in ("very_small", "small", "medium", "large")
                    },
                    "errors": errors[:50],
                    "masters": out_rows,
                }
                rc = 0 if not errors else 2
                if getattr(args, "with_physics_prior", False):
                    physics_workers = int(getattr(args, "physics_workers", None) or style_workers or 1)
                    phys = _run_physics_prior_phase(
                        cfg,
                        [str(r["master_id"]) for r in out_rows],
                        default_workers=physics_workers,
                        limit=int(getattr(args, "physics_exemplars", 6) or 6),
                        cache_dir=getattr(args, "cache_dir", None),
                        skip_fresh=not bool(getattr(args, "physics_no_skip_fresh", False)),
                    )
                    summary["physics_prior"] = phys
                    if phys.get("failed"):
                        rc = 2
                if getattr(args, "out", None):
                    out_path = Path(args.out)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
                _print_json(summary)
                return rc
            if not args.master:
                print("stats build-style requires --master <id> or --all-corpus", file=sys.stderr)
                return 2
            display_name = None
            from mogu.store import lakehouse as _lh
            _lake = _lh.resolve_stage_lake_dir(cfg.paths.db_path, None, stage_store="auto")
            if _lake is not None:
                hit = _lh.query_lake_one(
                    cfg.paths.db_path, _lake,
                    "SELECT calligrapher FROM corpus_stage3_master_assets WHERE master_key = ? LIMIT 1",
                    [args.master],
                )
            else:
                hit = repo.conn.execute(
                    "SELECT calligrapher FROM corpus_stage3_master_assets WHERE master_key = ? LIMIT 1",
                    (args.master,),
                ).fetchone()
            if hit is not None and hit["calligrapher"]:
                display_name = str(hit["calligrapher"])
            res = build_master_style_pack(
                cfg,
                repo,
                master_id=args.master,
                display_name=display_name,
                skip_fresh=bool(getattr(args, "skip_fresh", True)),
                version=args.out_version or "2.0.0",
            )
            rc = 0
            if getattr(args, "with_physics_prior", False):
                phys = _run_physics_prior_phase(
                    cfg,
                    [str(args.master)],
                    default_workers=int(getattr(args, "physics_workers", None) or 1),
                    limit=int(getattr(args, "physics_exemplars", 6) or 6),
                    cache_dir=getattr(args, "cache_dir", None),
                    skip_fresh=not bool(getattr(args, "physics_no_skip_fresh", False)),
                )
                res["physics_prior_summary"] = phys
                if phys.get("failed"):
                    rc = 2
            _print_json(res)
            return rc
        finally:
            repo.close()

    if args.stats_cmd == "build-physics-prior":
        from mogu.stats.physics_style import (
            build_physics_prior_all_masters,
            build_physics_prior_for_style_pack,
        )

        db_path = Path(args.db) if args.db else cfg.paths.db_path
        cache_dir = Path(args.cache_dir) if args.cache_dir else (Path.home() / ".cache" / "mogu_corpus_images")
        all_mode = bool(getattr(args, "all_corpus", False))
        if all_mode and args.master:
            print("use either --master <id> or --all-corpus/--all-masters, not both", file=sys.stderr)
            return 2
        if all_mode:
            if args.run_dir:
                print("--run-dir is only supported with single --master builds", file=sys.stderr)
                return 2
            write_sp = bool(args.write_style_pack)
            res = build_physics_prior_all_masters(
                cfg,
                db_path=db_path,
                cache_dir=cache_dir,
                limit=int(args.limit),
                write_style_pack=write_sp,
                fit_bin=args.fit_bin,
                work_size=int(args.work_size),
                passes=int(args.passes),
                skip_fresh=bool(write_sp and not args.no_skip_fresh),
                workers=resolve_workers(args.workers),
                master_limit=args.master_limit,
                progress=not bool(args.quiet),
            )
            rc = 0 if not res.get("failed") else 2
        else:
            if not args.master:
                print("stats build-physics-prior requires --master <id> or --all-corpus/--all-masters", file=sys.stderr)
                return 2
            res = build_physics_prior_for_style_pack(
                cfg,
                master_id=args.master,
                db_path=db_path,
                cache_dir=cache_dir,
                limit=int(args.limit),
                write_style_pack=bool(args.write_style_pack),
                fit_bin=args.fit_bin,
                work_size=int(args.work_size),
                passes=int(args.passes),
                run_dir=args.run_dir,
                progress=not bool(args.quiet),
                skip_fresh=bool(args.skip_fresh),
            )
            rc = 0
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_json(res)
        return rc

    if args.stats_cmd == "refresh":
        repo = _open_repo(cfg)
        try:
            requested_scripts = [canonical_script(s.strip()) for s in args.scripts.split(",") if s.strip()]
            since_val = str(args.since or "").strip()
            affected_scripts: list[str]
            matched_glyphs = 0
            if since_val:
                rows = repo.query_glyphs(accepted=True)
                matched = [
                    r
                    for r in rows
                    if str(r.get("created_at", "")) >= since_val
                    or since_val in str(r.get("work_id", ""))
                    or since_val in str(r.get("glyph_id", ""))
                ]
                matched_glyphs = len(matched)
                found_scripts = sorted({canonical_script(r["script"]) for r in matched})
                affected_scripts = [s for s in requested_scripts if s in found_scripts]
            else:
                affected_scripts = requested_scripts

            results = {}
            for sc in affected_scripts:
                results[sc] = build_category_skeleton(cfg, repo, script=sc, full_charset=args.full_charset)
            _print_json(
                {
                    "status": "refreshed",
                    "since": since_val,
                    "matched_glyphs": matched_glyphs,
                    "refreshed_scripts": affected_scripts,
                    "scripts": results,
                }
            )
            return 0
        finally:
            repo.close()

    if args.stats_cmd == "audit":
        cat = canonical_script(args.script)
        skel_jsonl = cfg.paths.layer1_dir / cat / "skeleton.jsonl"
        report = audit_category_skeleton(skel_jsonl)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            lines = [
                f"# L1 Category Skeleton Audit: `{cat}`",
                "",
                f"- Total entries: **{report.get('total_chars', 0)}**",
                f"- Passed degeneracy check: **{report.get('passed', False)}**",
                f"- Issues: `{report.get('issues', [])}`",
                "",
                "## Details",
                "```json",
                json.dumps(report, ensure_ascii=False, indent=2),
                "```",
            ]
            out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        _print_json(report)
        return 0 if report.get("passed") else 2

    if args.stats_cmd == "audit-style":
        out_dir = Path(args.out_dir) if args.out_dir else (cfg.paths.layer2_dir / args.master / "style_audit")
        provider = create_vlm_provider(
            cfg.vision, role="style_auditor", cache_dir=cfg.vision.cache_dir, raw_log_dir=out_dir / "vlm_raw"
        )
        samples = sorted(Path(args.samples_dir).glob("*.png"))
        refs = sorted(Path(args.refs_dir).glob("*.png"))
        verdict = run_style_auditor(
            provider,
            master_id=args.master,
            script=args.script,
            sample_paths=samples,
            reference_paths=refs,
            factual_stats={"sample_count": len(samples), "reference_count": len(refs)},
            out_dir=out_dir,
        )
        _print_json(verdict)
        return 0 if verdict.get("verdict") == "pass" else 2

    return 1


def _infer_master_script(cfg: Any, master_id: str) -> str:
    """Resolve a master's canonical script from its L2 style pack or master_id suffix."""
    sp = Path(cfg.paths.layer2_dir) / str(master_id) / "style_pack.json"
    if sp.exists():
        try:
            doc = json.loads(sp.read_text(encoding="utf-8"))
            scripts = doc.get("scripts")
            if isinstance(scripts, list) and scripts:
                cand = str(scripts[0]).strip().lower()
                if cand in ("kai", "running", "cursive", "clerical", "seal"):
                    return cand
            cand = str(doc.get("script") or "").strip().lower()
            if cand in ("kai", "running", "cursive", "clerical", "seal"):
                return cand
        except Exception:
            pass
    mid = str(master_id).lower()
    for cand in ("running", "cursive", "clerical", "seal", "kai"):
        if cand in mid:
            return cand
    return "kai"


def _cmd_compose(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    cfg.ensure_dirs()
    if args.comp_cmd == "unseen":
        chars = list(args.chars)
        script = args.script or _infer_master_script(cfg, args.master)
        out_dir = Path(args.out_dir) if args.out_dir else (cfg.paths.runs / f"compose_{args.master}")
        out_dir.mkdir(parents=True, exist_ok=True)
        requests_out = []
        for ch in chars:
            req = build_style_fit_request(
                cfg,
                master_id=args.master,
                char=ch,
                script=script,
                num_candidates=args.candidates,
                allow_imitation=args.allow_imitation,
            )
            req_file = out_dir / f"style_fit_{ord(ch):04X}.json"
            req_file.write_text(json.dumps(req, ensure_ascii=False, indent=2), encoding="utf-8")
            requests_out.append({"char": ch, "request_path": str(req_file), "request_sha256": req["request_sha256"]})
        _print_json({"master": args.master, "script": script, "requests": requests_out})
        return 0

    if args.comp_cmd == "blind-rank":
        cand_dir = Path(args.candidates_dir)
        out_dir = Path(args.out_dir) if args.out_dir else (cand_dir / "blind_rank")
        refs = sorted(Path(args.refs_dir).glob("*.png")) if args.refs_dir else []
        candidates: list[CandidateRecord] = []
        for idx, png in enumerate(sorted(cand_dir.glob("*.png"))):
            ir_path = png.with_suffix(".json")
            candidates.append(
                CandidateRecord(
                    candidate_id=png.stem,
                    ir_path=ir_path,
                    render_path=png,
                    energy=0.0,
                    dhash="",
                    energy_breakdown={},
                )
            )
        provider = create_vlm_provider(
            cfg.vision, role="blind_rank", cache_dir=cfg.vision.cache_dir, raw_log_dir=out_dir / "vlm_raw"
        )
        script = args.script or _infer_master_script(cfg, args.master)
        verdict, winner_id, label_map = run_blind_rank(
            provider,
            char=args.char,
            script=script,
            master_id=args.master,
            candidates=candidates,
            reference_paths=refs,
            out_dir=out_dir,
            seed=int(args.seed),
        )
        _print_json({"verdict": verdict, "winner_id": winner_id, "label_map": label_map})
        return 0 if winner_id else 2

    return 1


def _cmd_font(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.font_cmd == "build":
        repo = _open_repo(cfg)
        try:
            glyph_rows = repo.query_glyphs(master_id=args.master, accepted=True)
            glyph_irs = [repo.load_ir(r) for r in glyph_rows]
            style = canonical_script(args.script or (glyph_rows[0].get("script", "kai") if glyph_rows else "kai"))
            skeleton_bridged = 0
            skeleton_fallback: dict[str, dict] = {}
            if getattr(args, "skeletons", True) and glyph_irs:
                try:
                    from mogu.corpus.bridge import load_category_skeleton_irs

                    skel_path = cfg.paths.layer1_dir / style / "skeleton.jsonl"
                    existing = {str(g.get("char") or "") for g in glyph_irs}
                    all_sk_irs = load_category_skeleton_irs(skel_path, script=style)
                    sk_irs = []
                    for _sk in all_sk_irs:
                        _ch = str(_sk.get("char") or "")
                        if _ch in existing:
                            skeleton_fallback[_ch] = json.loads(json.dumps(_sk))
                        else:
                            sk_irs.append(_sk)
                    if sk_irs:
                        glyph_irs.extend(sk_irs)
                        skeleton_bridged = len(sk_irs)
                except Exception:
                    skeleton_bridged = 0
            if not glyph_irs:
                _print_json({"status": "no_accepted_glyphs", "master": args.master})
                return 2
            physics_prior = None
            style_pack_payload = None
            style_pack_path = cfg.paths.layer2_dir / args.master / "style_pack.json"
            if style_pack_path.exists():
                try:
                    sp_payload = json.loads(style_pack_path.read_text(encoding="utf-8"))
                    if isinstance(sp_payload, dict):
                        style_pack_payload = sp_payload
                        if isinstance(sp_payload.get("physics_prior"), dict):
                            physics_prior = sp_payload["physics_prior"]
                except (OSError, json.JSONDecodeError, TypeError, ValueError):
                    physics_prior = None
            if not isinstance(style_pack_payload, dict):
                try:
                    from mogu.font.brush_prior import load_style_pack_for_font

                    style_pack_payload = load_style_pack_for_font(cfg, args.master, style)
                    if isinstance(style_pack_payload, dict) and isinstance(style_pack_payload.get("physics_prior"), dict):
                        physics_prior = style_pack_payload["physics_prior"]
                except Exception:  # noqa: BLE001 - optional aggregated style pack
                    style_pack_payload = None
            res = build_ttf_font(
                cfg,
                master_id=args.master,
                glyph_irs=glyph_irs,
                weight=args.weight,
                charset=args.charset,
                script=style,
                physics_prior=physics_prior,
                style_pack=style_pack_payload,
                fallback_glyph_irs=skeleton_fallback,
            )
            repo.create_font_build(
                build_id=res.build_id,
                master_id=args.master,
                style=style,
                weight=args.weight,
                ttf_path=res.ttf_path,
                glyph_count=res.compiled_count,
                gb2312_coverage=int(res.coverage["gb2312_covered"]),
                qa_status="pending_qa",
                manifest_path=res.manifest_path,
            )
            if skeleton_bridged:
                try:
                    _bm = json.loads(res.manifest_path.read_text(encoding="utf-8"))
                    _bm["l1_skeleton_bridged_count"] = skeleton_bridged
                    _bm["l1_skeleton_fallback_available_count"] = len(skeleton_fallback)
                    _bm["l1_skeleton_source"] = f"layer1_categories/{style}/skeleton.jsonl"
                    atomic_write_json(res.manifest_path, _bm)
                except Exception:
                    pass
            _print_json(
                {
                    "build_id": res.build_id,
                    "ttf_path": str(res.ttf_path),
                    "manifest_path": str(res.manifest_path),
                    "compiled_count": res.compiled_count,
                    "l1_skeleton_bridged_count": skeleton_bridged,
                    "l1_skeleton_fallback_available_count": len(skeleton_fallback),
                    "fallback_count": len(res.fallback_glyphs),
                    "failed_count": len(res.failed_glyphs),
                    "gb2312_covered": res.coverage["gb2312_covered"],
                    "charset": args.charset,
                }
            )
            return 0
        finally:
            repo.close()

    if args.font_cmd == "qa":
        build_dir = cfg.paths.fonts_dir / args.build_id
        manifest_path = build_dir / "manifest.json"
        if not manifest_path.exists():
            print(f"Manifest not found: {manifest_path}", file=sys.stderr)
            return 2
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        ttf_path = Path(manifest["ttf_path"])
        _qa_script = manifest.get("style") or manifest.get("script")
        if not _qa_script:
            _mid = str(manifest.get("master_id") or "").lower()
            _qa_script = next((x for x in ("running", "cursive", "clerical", "seal", "kai") if x in _mid), "kai")
        sheets = render_font_qa_sheets(ttf_path, build_dir / "qa_sheets", script=str(_qa_script))
        coverage = analyze_ttf_coverage(ttf_path)
        if args.render_only:
            _print_json({"build_id": args.build_id, "sheets": sheets, "coverage": coverage})
            return 0
        provider = create_vlm_provider(
            cfg.vision, role="font_qa", cache_dir=cfg.vision.cache_dir, raw_log_dir=build_dir / "vlm_raw"
        )
        specimen_paths = [Path(sheets["multisize_path"]), Path(sheets["vertical_path"])] + [
            Path(p) for p in sheets["overview_paths"]
        ]
        verdict = run_font_qa(
            provider,
            build_id=args.build_id,
            master_id=manifest["master_id"],
            specimen_paths=specimen_paths,
            coverage_report=coverage,
            manifest_summary=manifest,
        )
        qa_status = "passed" if verdict.get("verdict") == "pass" else str(verdict.get("verdict", "failed"))
        manifest["qa_verdict_id"] = verdict["verdict_id"]
        manifest["qa_status"] = qa_status
        manifest["qa_updated_at"] = datetime.now(timezone.utc).isoformat()
        manifest["raster_check"] = sheets.get("raster_check", {})
        atomic_write_json(manifest_path, manifest)

        repo = _open_repo(cfg)
        try:
            repo.update_font_qa_status(args.build_id, qa_status)
            repo.set_verdict(verdict)
        finally:
            repo.close()

        _print_json(verdict)
        return 0 if verdict.get("verdict") == "pass" else 2

    if args.font_cmd == "yanshi-qa":
        from mogu.font.yanshi_qa import attach_yanshi_qa_to_manifest, run_yanshi_font_qa

        build_dir = cfg.paths.fonts_dir / args.build_id
        manifest_path = build_dir / "manifest.json"
        if not manifest_path.exists():
            print(f"Manifest not found: {manifest_path}", file=sys.stderr)
            return 2
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        ttf_path = Path(manifest["ttf_path"])
        script = args.script or manifest.get("script") or manifest.get("style")
        if not script:
            mid = str(manifest.get("master_id") or "").lower()
            script = next((s for s in ("running", "cursive", "clerical", "seal", "kai") if s in mid), "kai")
        chars = [c for c in (args.chars or "") if c and not c.isspace()] or None
        report = run_yanshi_font_qa(
            ttf_path,
            out_dir=build_dir / "yanshi_qa",
            script=str(script),
            chars=chars,
            limit=int(args.limit),
            fit_bin=args.fit_bin or cfg.yanshi.fit_bin,
            work_size=int(args.work_size),
            passes=int(args.passes),
            max_loss=float(args.max_loss),
            min_iou=float(args.min_iou),
            min_confidence=float(args.min_confidence),
            max_width_err=float(args.max_width_err),
            progress=not bool(args.quiet),
        )
        attach_yanshi_qa_to_manifest(build_dir, report)
        repo_qa = _open_repo(cfg)
        try:
            from mogu.font.yanshi_qa import attach_yanshi_qa_to_manifest as _attach_with_repo

            _attach_with_repo(build_dir, report, repo=repo_qa, font_id=str(args.build_id))
        finally:
            repo_qa.close()
        if args.apply:
            queue = HumanReviewQueue(cfg.paths.review_queue_path)
            report_path = build_dir / "yanshi_qa" / "yanshi_qa.json"
            for r in report.get("results") or []:
                if not r.get("flagged"):
                    continue
                queue.enqueue(
                    glyph_id=f"font_yanshi_qa:{args.build_id}:{r.get('char')}",
                    reason="yanshi_qa_flagged:" + ",".join(r.get("flags") or []),
                    evidence_paths=[str(report_path)],
                    agent_verdict_id=None,
                    metadata={
                        "item_type": "font_yanshi_qa_flag",
                        "build_id": args.build_id,
                        "char": r.get("char"),
                        "score": r.get("score"),
                        "repair_hints": r.get("repair_hints") or [],
                    },
                )
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_json(report)
        return 0 if report.get("passed") or args.apply else 2

    return 1


def _cmd_review(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    queue = HumanReviewQueue(cfg.paths.review_queue_path)
    if args.review_cmd == "list":
        _print_json(queue.list_items(status=None if args.all else "pending"))
        return 0
    if args.review_cmd == "stats":
        _print_json(queue.stats())
        return 0
    if args.review_cmd == "triage":
        _print_json(queue.triage_stale_builds(cfg.paths.fonts_dir, dry_run=bool(getattr(args, "dry_run", False))))
        return 0
    if args.review_cmd == "apply":
        repo = _open_repo(cfg)
        try:
            updated = queue.apply_human_verdict(args.item, verdict=args.verdict, note=args.note or "", repo=repo)
            _print_json(updated)
            return 0
        finally:
            repo.close()
    if args.review_cmd == "apply-batch":
        if bool(getattr(args, "dry_run", False)):
            res = queue.apply_batch(
                verdict=args.verdict,
                note=args.note or "",
                item_ids=[x.strip() for x in (args.items or "").split(",") if x.strip()] or None,
                reason_code=args.reason_code,
                reason_contains=args.reason_contains,
                build_id=args.build_id,
                repo=None,
                dry_run=True,
            )
            _print_json(res)
            return 0
        repo = _open_repo(cfg)
        try:
            res = queue.apply_batch(
                verdict=args.verdict,
                note=args.note or "",
                item_ids=[x.strip() for x in (args.items or "").split(",") if x.strip()] or None,
                reason_code=args.reason_code,
                reason_contains=args.reason_contains,
                build_id=args.build_id,
                repo=repo,
                dry_run=False,
            )
            _print_json(res)
            return 0
        finally:
            repo.close()
    if args.review_cmd == "retry":
        updated = queue.retry(args.item, note=args.note or "")
        _print_json(updated)
        return 0
    return 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.suite == "golden":
        golden_path = Path(args.path) if args.path else (cfg.paths.os_v2 / "calibration" / "golden.jsonl")
        res = run_golden_benchmark(golden_path, min_agreement=cfg.gates.calibration_min_agreement)
        _print_json(res)
        return 0 if res.get("auto_pass_allowed") else 2
    repo = _open_repo(cfg)
    try:
        _print_json({"suite": args.suite, "diagnostics": compute_pipeline_diagnostics(repo)})
        return 0
    finally:
        repo.close()


def _cmd_validate(args: argparse.Namespace) -> int:
    if args.path:
        doc = json.loads(Path(args.path).read_text(encoding="utf-8"))
        kind = validate_ir_or_plate(doc)
        _print_json({"status": "valid", "kind": kind, "path": args.path})
        return 0
    if args.root:
        root = Path(args.root)
        valid = 0
        invalid = 0
        errors: list[dict[str, str]] = []
        for p in sorted(root.rglob("*.json")):
            try:
                validate_ir_or_plate(json.loads(p.read_text(encoding="utf-8")))
                valid += 1
            except Exception as exc:  # noqa: BLE001
                invalid += 1
                errors.append({"path": str(p), "error": str(exc)})
        _print_json({"root": str(root), "valid": valid, "invalid": invalid, "errors": errors[:50]})
        return 0 if invalid == 0 else 2
    print("Specify either --path or --root", file=sys.stderr)
    return 2


def _cmd_pipeline(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    repo = _open_repo(cfg)
    blobs = BlobStore(cfg.paths.blobs_dir)
    try:
        if args.pipe_cmd == "plate":
            if not args.image or not args.plate or not args.master or not args.work:
                print("pipeline plate requires --plate, --image, --master, --work", file=sys.stderr)
                return 2
            res = run_plate_pipeline(
                cfg,
                repo,
                blobs,
                plate_id=args.plate,
                plate_image=Path(args.image),
                master_id=args.master,
                work_id=args.work,
                script=args.script,
                provenance_grade=args.grade,
                existing_manifest=Path(args.manifest_in) if args.manifest_in else None,
                use_curator_crops=bool(args.use_curator_crops),
            )
            _print_json(res)
            return 0 if res["state"] == "accepted" else 2

        if args.pipe_cmd == "unseen":
            if not args.master or not args.chars:
                print("pipeline unseen requires --master and --chars", file=sys.stderr)
                return 2
            res = run_unseen_pipeline(
                cfg,
                repo,
                blobs,
                master_id=args.master,
                chars=list(args.chars),
                script=args.script,
                num_candidates=int(args.candidates),
                allow_imitation=bool(args.allow_imitation),
            )
            _print_json(res)
            return 0 if res["state"] == "accepted" else 2

        if args.pipe_cmd == "font":
            font_kwargs = dict(
                style=args.script,
                weight=args.weight,
                charset=args.charset,
                render_only=bool(args.render_only),
                authentic_only=bool(args.authentic_only),
                max_overview_pages=args.max_overview_pages,
                yanshi_qa=bool(getattr(args, "yanshi_qa", True)),
                yanshi_qa_limit=int(getattr(args, "yanshi_qa_limit", 24) or 24),
                yanshi_qa_fit_bin=getattr(args, "yanshi_qa_fit_bin", None),
                yanshi_qa_workers=getattr(args, "yanshi_qa_workers", None),
                yanshi_qa_apply=bool(getattr(args, "yanshi_qa_apply", True)),
                include_skeletons=bool(getattr(args, "include_skeletons", True)),
                borrow_cross_master=bool(getattr(args, "borrow_cross_master", True)),
                corner_dwell_gain=float(getattr(args, "corner_dwell_gain", 0.2) if getattr(args, "corner_dwell_gain", None) is not None else 0.2),
                chisel=getattr(args, "chisel", None),
                decarve=getattr(args, "decarve", None),
                export_ink_recordings=bool(getattr(args, "export_ink_recordings", True)),
                export_bare_ink=bool(getattr(args, "export_bare_ink", True)),
            )
            if getattr(args, "all_masters", False):
                if args.master:
                    print("pipeline font: use either --master or --all-masters, not both", file=sys.stderr)
                    return 2
                from mogu.stats.physics_style import discover_physics_prior_masters

                masters = discover_physics_prior_masters(cfg)
                shard_count = max(1, int(getattr(args, "shard_count", 1) or 1))
                shard_index = int(getattr(args, "shard_index", 0) or 0)
                if shard_count > 1:
                    masters = masters[shard_index::shard_count]
                if getattr(args, "master_limit", None):
                    masters = masters[: max(0, int(args.master_limit))]
                out_rows: list[dict] = []
                errors: list[dict] = []
                t_batch = time.perf_counter()
                batch_workers = resolve_workers(getattr(args, "workers", None), item_count=len(masters))
                if batch_workers > 1 and len(masters) > 1:
                    from concurrent.futures import ProcessPoolExecutor
                    from mogu.orchestrator.pipelines import run_font_pipeline_job

                    payloads = [(cfg, mid, font_kwargs) for mid in masters]
                    with ProcessPoolExecutor(max_workers=batch_workers) as pool:
                        batch_results = list(pool.map(run_font_pipeline_job, payloads, chunksize=1))
                    for item in batch_results:
                        mid = str(item.get("master_id") or "")
                        if not item.get("ok"):
                            errors.append({"master_id": mid, "error": str(item.get("error") or "unknown")[:300]})
                            continue
                        res = item.get("result") or {}
                        out_rows.append({
                            "master_id": mid,
                            "build_id": res.get("build_id"),
                            "compiled_count": res.get("compiled_count"),
                            "gb2312_coverage": res.get("gb2312_coverage"),
                            "qa_status": res.get("qa_status"),
                            "yanshi_qa_status": res.get("yanshi_qa_status"),
                            "manifest_path": res.get("manifest_path"),
                        })
                else:
                    for mid in masters:
                        try:
                            res = run_font_pipeline(cfg, repo, master_id=mid, **font_kwargs)
                            out_rows.append({
                                "master_id": mid,
                                "build_id": res.get("build_id"),
                                "compiled_count": res.get("compiled_count"),
                                "gb2312_coverage": res.get("gb2312_coverage"),
                                "qa_status": res.get("qa_status"),
                                "yanshi_qa_status": res.get("yanshi_qa_status"),
                                "manifest_path": res.get("manifest_path"),
                            })
                        except Exception as exc:  # noqa: BLE001 - batch isolates per-master failures
                            errors.append({"master_id": mid, "error": f"{type(exc).__name__}: {exc}"[:300]})
                summary = {
                    "status": "built_all_fonts",
                    "workers": batch_workers,
                    "requested": len(masters),
                    "built": len(out_rows),
                    "failed": len(errors),
                    "qa_status_counts": {
                        st: sum(1 for r in out_rows if r.get("qa_status") == st)
                        for st in sorted({str(r.get("qa_status")) for r in out_rows})
                    },
                    "elapsed_sec": round(time.perf_counter() - t_batch, 2),
                    "errors": errors[:50],
                    "masters": out_rows,
                }
                if getattr(args, "out", None):
                    out_path = Path(args.out)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
                _print_json(summary)
                return 0 if not errors else 2
            if not args.master:
                print("pipeline font requires --master or --all-masters", file=sys.stderr)
                return 2
            res = run_font_pipeline(cfg, repo, master_id=args.master, **font_kwargs)
            _print_json(res)
            return 0 if (
                res["qa_status"] in ("passed", "passed_sampled", "passed_structural")
                or (args.render_only and res["qa_status"] == "pending_qa")
            ) else 2
        return 1
    finally:
        repo.close()


def _cmd_cache(args: argparse.Namespace) -> int:
    from mogu.font.builder import gc_outline_cache
    from mogu.orchestrator.cache import IdempotencyCache

    cfg = load_config(args.config)
    cfg.ensure_dirs()
    if args.cache_cmd == "gc":
        outline_res = gc_outline_cache(
            cfg.vision.cache_dir.parent / "outline_cache",
            max_entries=args.max_outline_files,
            max_age_days=args.max_outline_days,
        )
        idem_cache = IdempotencyCache(cfg.paths.runs / "_idempotency_cache")
        idem_res = idem_cache.gc(
            max_entries=args.max_idempotency_entries,
            max_age_days=args.max_idempotency_days,
        )
        print(json.dumps({"outline_cache": outline_res, "idempotency_cache": idem_res}, ensure_ascii=False, indent=2))
        return 0
    return 1


def _cmd_corpus(args: argparse.Namespace) -> int:
    from mogu.corpus.harvest import harvest_corpus
    from mogu.corpus.records import summarize_records
    from mogu.corpus.store import CorpusStore

    cfg = load_config(None if args.corpus_cmd == "annotations" else args.config)
    if args.corpus_cmd == "harvest":
        full_mode = bool(getattr(args, "all", False))
        if args.out:
            out = Path(args.out)
        else:
            out = Path("corpus/harvested/mogu_corpus_full.jsonl.gz" if full_mode else "corpus/harvested/mogu_corpus_100k.jsonl.gz")
        summary_path = Path(args.summary) if args.summary else out.with_name(out.stem.replace(".jsonl", "") + "_summary.json")
        cache_dir = Path(args.cache_dir) if args.cache_dir else out.parent / ".harvest_cache"
        summary = harvest_corpus(
            out,
            summary_path=summary_path,
            limit=None if full_mode else int(args.limit),
            cache_dir=cache_dir,
            seed=int(args.seed),
            workers=int(args.workers),
            offline=bool(args.offline),
            include_callibench=not bool(getattr(args, "skip_callibench", False)),
        )
        if args.import_db:
            store = CorpusStore(Path(args.db) if args.db else cfg.paths.db_path)
            try:
                imp = store.import_jsonl(out, replace=not bool(args.append_db))
                summary["import"] = imp
                summary["db_path"] = str(Path(args.db) if args.db else cfg.paths.db_path)
                summary["db_coverage"] = store.coverage()
            finally:
                store.close()
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_json(summary)
        return 0

    if args.corpus_cmd == "import":
        db_path = Path(args.db) if args.db else cfg.paths.db_path
        store = CorpusStore(db_path)
        try:
            res = store.import_jsonl(Path(args.path), replace=bool(args.replace))
            res["db_path"] = str(db_path)
            res["coverage"] = store.coverage()
            _print_json(res)
        finally:
            store.close()
        return 0

    if args.corpus_cmd == "ingest-glyphs":
        from mogu.corpus.bridge import ingest_stage2_glyphs

        repo = _open_repo(cfg)
        try:
            scripts = [x.strip() for x in args.scripts.split(",") if x.strip()] if getattr(args, "scripts", None) else None
            summary = ingest_stage2_glyphs(
                cfg,
                repo,
                scripts=scripts,
                master=getattr(args, "master", None),
                limit=int(args.limit) if getattr(args, "limit", None) is not None else None,
                force=bool(getattr(args, "force", False)),
                progress=not bool(getattr(args, "quiet", False)),
                batch_size=int(getattr(args, "batch_size", 1000) or 1000),
                workers=getattr(args, "workers", None),
            )
        finally:
            repo.close()
        # Keep the Parquet/DuckDB lake `glyphs` table consistent with SQLite right
        # after ingest; otherwise downstream native lake queries silently miss the
        # newly bridged GlyphIR rows until someone remembers to run lake-export.
        if not bool(getattr(args, "no_lake_export", False)):
            lake_dir = Path(args.lake_dir) if getattr(args, "lake_dir", None) else (cfg.paths.db_path.parent / "lake")
            if lake_dir.exists():
                try:
                    from mogu.store.analytics import export_sqlite_to_parquet

                    summary["lake_export"] = export_sqlite_to_parquet(
                        cfg.paths.db_path,
                        lake_dir,
                        tables=["glyphs"],
                        overwrite=True,
                        incremental=True,
                        quiet=True,
                    )
                    summary["lake_export"]["lake_dir"] = str(lake_dir)
                except Exception as exc:  # keep ingest success even if lake is read-only/corrupt
                    summary["lake_export"] = {"status": "error", "error": str(exc), "lake_dir": str(lake_dir)}
        out_path = Path(args.out) if getattr(args, "out", None) else None
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_json(summary)
        return 0

    if args.corpus_cmd == "migrate-stage-tables":
        from mogu.store import lakehouse as _lh
        from mogu.store.migrate_stage_tables import migrate_stage_tables, verify_migration

        db_path = Path(args.db) if args.db else cfg.paths.db_path
        lake_dir = Path(args.lake_dir) if getattr(args, "lake_dir", None) else _lh.default_lake_dir(db_path)
        if getattr(args, "verify_only", False):
            report = verify_migration(db_path, lake_dir)
            ok = bool(report.get("ok"))
        else:
            report = migrate_stage_tables(
                db_path,
                lake_dir,
                tables=[x.strip() for x in args.tables.split(",") if x.strip()] if getattr(args, "tables", None) else None,
                drop_sqlite=not bool(getattr(args, "keep_sqlite", False)),
                vacuum=not bool(getattr(args, "no_vacuum", False)),
                reuse_legacy_parquet=not bool(getattr(args, "no_reuse_legacy", False)),
                verify=not bool(getattr(args, "no_verify", False)),
                batch_size=int(getattr(args, "batch_size", 5000) or 5000),
            )
            ok = report.get("status") == "migrated"
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_json(report)
        return 0 if ok else 2

    if args.corpus_cmd in ("lake-export", "lake-sync"):
        from mogu.store.analytics import export_sqlite_to_parquet

        db_path = Path(args.db) if args.db else cfg.paths.db_path
        lake_dir = Path(args.lake_dir) if args.lake_dir else (db_path.parent / "lake")
        tables = [x.strip() for x in args.tables.split(",") if x.strip()] if args.tables else None
        summary = export_sqlite_to_parquet(
            db_path,
            lake_dir,
            tables=tables,
            overwrite=not bool(args.no_overwrite),
            incremental=bool(getattr(args, "incremental", False)),
            engine=args.engine,
            quiet=bool(args.quiet),
        )
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_json(summary)
        return 0 if not summary.get("errors") else 2

    if args.corpus_cmd == "lake-compact":
        from mogu.store import lakehouse as _lh

        db_path = Path(args.db) if args.db else cfg.paths.db_path
        lake_dir = Path(args.lake_dir) if args.lake_dir else _lh.default_lake_dir(db_path)
        requested = [x.strip() for x in (args.tables or "").split(",") if x.strip()]
        native = set(_lh.native_table_names(lake_dir))
        targets = requested or sorted(native)
        unknown = [t for t in targets if t not in native]
        if unknown:
            print(f"not native lake tables: {unknown}", file=sys.stderr)
            return 2
        results = []
        for table in targets:
            results.append(_lh.compact_table(lake_dir, table, quiet=True))
        compacted = [r for r in results if r.get("compacted")]
        if compacted:
            _lh.update_lake_manifest(lake_dir, db_path=db_path, native_tables=sorted(native))
            try:
                _lh.refresh_lake_duckdb(lake_dir, db_path=None)
            except Exception as exc:  # noqa: BLE001
                print(f"[lake-compact] WARN refresh_lake_duckdb failed: {exc}", file=sys.stderr, flush=True)
        out = {
            "lake_dir": str(lake_dir),
            "requested": len(targets),
            "compacted": len(compacted),
            "tables": results,
        }
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_json(out)
        return 0

    if args.corpus_cmd == "lake-stats":
        from mogu.store.analytics import lake_stats

        db_path = Path(args.db) if args.db else cfg.paths.db_path
        lake_dir = Path(args.lake_dir) if args.lake_dir else (db_path.parent / "lake")
        stats = lake_stats(lake_dir, db_path if args.check_fresh else None)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_json(stats)
        return 0

    if args.corpus_cmd == "lake-query":
        from mogu.store.analytics import query_lake

        db_path = Path(args.db) if args.db else cfg.paths.db_path
        lake_dir = Path(args.lake_dir) if args.lake_dir else (db_path.parent / "lake")
        res = query_lake(lake_dir, args.sql, limit=int(args.limit))
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_json(res)
        return 0

    if args.corpus_cmd == "stats":
        db_path = Path(args.db) if args.db else cfg.paths.db_path
        store = CorpusStore(db_path)
        try:
            _print_json(store.coverage())
        finally:
            store.close()
        return 0

    if args.corpus_cmd == "query":
        db_path = Path(args.db) if args.db else cfg.paths.db_path
        store = CorpusStore(db_path)
        try:
            rows = store.query(
                char=args.char,
                calligrapher=args.calligrapher,
                script=args.script,
                dynasty=args.dynasty,
                dataset_id=args.dataset_id,
                commercial_only=bool(args.commercial_only),
                limit=int(args.limit),
            )
            _print_json(rows)
        finally:
            store.close()
        return 0

    if args.corpus_cmd == "annotations":
        db_path = Path(args.db) if args.db else cfg.paths.db_path
        store = CorpusStore(db_path)
        try:
            rows = store.query_annotations(
                config=args.config,
                page_id=args.page_id,
                source_id=args.source_id,
                dataset_id=args.dataset_id,
                target_label=args.target_label,
                limit=int(args.limit),
            )
            _print_json(rows)
        finally:
            store.close()
        return 0

    if args.corpus_cmd == "export":
        db_path = Path(args.db) if args.db else cfg.paths.db_path
        store = CorpusStore(db_path)
        try:
            rows = store.query(
                char=args.char,
                calligrapher=args.calligrapher,
                script=args.script,
                dynasty=args.dynasty,
                dataset_id=args.dataset_id,
                commercial_only=bool(args.commercial_only),
                limit=int(args.limit),
            )
            if args.out:
                Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
            _print_json(summarize_records(rows))
        finally:
            store.close()
        return 0

    if args.corpus_cmd == "fetch-images":
        from mogu.corpus.images import fetch_corpus_images

        db_path = Path(args.db) if args.db else cfg.paths.db_path
        cache_dir = Path(args.cache_dir) if args.cache_dir else (Path.home() / ".cache" / "mogu_corpus_images")
        datasets = [x.strip() for x in args.datasets.split(",") if x.strip()] if args.datasets else None
        summary = fetch_corpus_images(
            db_path,
            cache_dir,
            datasets=datasets,
            workers=int(args.workers),
            limit=int(args.limit) if args.limit is not None else None,
        )
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_json(summary)
        return 0 if summary.get("failed", 0) == 0 else 2

    if args.corpus_cmd == "build-char-prior-snapshot":
        from mogu.corpus.char_prior_snapshot import build_char_prior_snapshot

        from mogu.store import lakehouse as _lh

        cfg = load_config(args.config)
        chassis = Path(args.chassis) if args.chassis else (cfg.paths.layer0_dir / "chassis_10k.jsonl")
        if args.stage3:
            stage3 = Path(args.stage3)
        else:
            _lake = _lh.resolve_stage_lake_dir(cfg.paths.db_path, args.lake_dir, stage_store="auto")
            stage3 = ((_lake or (cfg.paths.os_v2 / "lake")) / "tables" / "corpus_stage3")
        out = Path(args.out) if args.out else (cfg.paths.layer0_dir / "char_prior_snapshot.jsonl")
        summary = build_char_prior_snapshot(
            chassis_path=chassis if chassis.exists() else None,
            stage3_path=stage3 if stage3.exists() else None,
            out_path=out,
            limit=int(args.limit) if args.limit is not None else None,
        )
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_json(summary)
        return 0

    if args.corpus_cmd == "visual-grade":
        import sqlite3
        from mogu.corpus.source_grading import (
            apply_visual_grades_to_stage0,
            load_visual_grades,
            summarize_visual_grades,
        )
        reg_path = Path(args.registry)
        records = load_visual_grades(reg_path)
        summary = summarize_visual_grades(records)
        if args.apply:
            db_path = Path(args.db) if args.db else Path(cfg.paths.db_path)
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            summary["applied"] = apply_visual_grades_to_stage0(conn, records)
            conn.close()
        out_json = json.dumps(summary, ensure_ascii=False, indent=2)
        if args.out:
            Path(args.out).write_text(out_json + "\n", encoding="utf-8")
        print(out_json)
        return 0

    if args.corpus_cmd in ("stage0", "stage1", "stage01", "stage-summary"):
        from mogu.corpus.stage01 import run_stage01, summarize_stage01

        db_path = Path(args.db) if args.db else cfg.paths.db_path
        cache_dir = Path(args.cache_dir) if args.cache_dir else (Path.home() / ".cache" / "mogu_corpus_images")
        out_path = Path(args.out) if args.out else None
        stage_lake_dir = Path(args.lake_dir) if getattr(args, "lake_dir", None) else None
        stage_store = str(getattr(args, "stage_store", "auto") or "auto")
        if args.corpus_cmd == "stage-summary":
            summary = summarize_stage01(db_path, cache_dir, lake_dir=stage_lake_dir, stage_store=stage_store)
        else:
            datasets = [x.strip() for x in args.datasets.split(",") if x.strip()] if args.datasets else None
            summary = run_stage01(
                db_path,
                cache_dir,
                mode=args.corpus_cmd,
                datasets=datasets,
                workers=int(args.workers) if args.workers is not None else None,
                limit_sources=int(args.limit) if args.limit is not None else None,
                skip_existing=bool(args.resume),
                chassis_path=Path(args.chassis) if args.chassis else None,
                progress=not bool(args.quiet),
                lake_dir=stage_lake_dir,
                stage_store=stage_store,
                char_prior_snapshot_path=(
                    Path(args.char_prior_snapshot) if getattr(args, "char_prior_snapshot", None) else None
                ),
                repair_agent=bool(getattr(args, "repair_agent", False)),
                vision_config=getattr(cfg, "vision", None),
                repair_agent_out_dir=(
                    Path(args.repair_agent_out_dir) if getattr(args, "repair_agent_out_dir", None) else None
                ),
                visual_grades_path=(
                    Path(args.visual_grades) if getattr(args, "visual_grades", None) else None
                ),
            )
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_json(summary)
        return 0

    if args.corpus_cmd == "partial-stats":
        from mogu.corpus.partial_usage import build_partial_scopes
        db_path = Path(args.db) if args.db else cfg.paths.db_path
        lake_arg = getattr(args, "lake_dir", None)
        stage_store = str(getattr(args, "stage_store", "auto") or "auto")
        summary = build_partial_scopes(
            db_path,
            lake_dir=Path(lake_arg) if lake_arg else None,
            stage_store=stage_store,
            out_scopes=getattr(args, "scopes_out", None),
            out_json=getattr(args, "out", None),
        )
        _print_json(summary)
        return 0

    if args.corpus_cmd in ("stage2", "stage3", "stage23", "stage2-summary", "stage3-summary"):
        from mogu.corpus.stage2 import run_stage2, summarize_stage2
        from mogu.corpus.stage3 import run_stage3, summarize_stage3

        db_path = Path(args.db) if args.db else cfg.paths.db_path
        out_path = Path(args.out) if args.out else None
        stage_lake_dir = Path(args.lake_dir) if getattr(args, "lake_dir", None) else None
        stage_store = str(getattr(args, "stage_store", "auto") or "auto")
        if bool(getattr(args, "no_lake", False)):
            stage_store = "sqlite"
        if args.corpus_cmd == "stage2-summary":
            summary = summarize_stage2(db_path, lake_dir=stage_lake_dir, stage_store=stage_store)
        elif args.corpus_cmd == "stage3-summary":
            summary = summarize_stage3(db_path, lake_dir=stage_lake_dir, stage_store=stage_store)
        else:
            datasets = [x.strip() for x in args.datasets.split(",") if x.strip()] if getattr(args, "datasets", None) else None
            chassis = Path(args.chassis) if getattr(args, "chassis", None) else None
            export_dir = Path(args.export_dir) if getattr(args, "export_dir", None) else None
            include_reference = bool(getattr(args, "include_reference", False))
            workers = int(args.workers) if getattr(args, "workers", None) is not None else None
            cache_dir = Path(getattr(args, "cache_dir", None)) if getattr(args, "cache_dir", None) else (Path.home() / ".cache" / "mogu_corpus_images")
            s2 = sd = s3 = None
            if args.corpus_cmd in ("stage2", "stage23"):
                s2 = run_stage2(
                    db_path,
                    datasets=datasets,
                    workers=workers,
                    limit=int(args.limit) if getattr(args, "limit", None) is not None else None,
                    skip_existing=bool(getattr(args, "resume", False)),
                    progress=not bool(args.quiet),
                    lake_dir=stage_lake_dir,
                    stage_store=stage_store,
                )
            if args.corpus_cmd == "stage23":
                from mogu.corpus.morphology import run_morphology
                sd = run_morphology(
                    db_path,
                    cache_dir,
                    datasets=datasets,
                    workers=workers,
                    limit_sources=int(args.limit) if getattr(args, "limit", None) is not None else None,
                    skip_existing=bool(getattr(args, "resume", False)),
                    progress=not bool(args.quiet),
                    lake_dir=stage_lake_dir,
                    stage_store=stage_store,
                )
            if args.corpus_cmd in ("stage3", "stage23"):
                from mogu.store.analytics import export_sqlite_to_parquet, lake_is_fresh

                lake_arg = getattr(args, "lake_dir", None)
                if lake_arg:
                    lake_dir = Path(lake_arg)
                elif bool(getattr(args, "no_lake", False)):
                    lake_dir = None
                else:
                    candidate = db_path.parent / "lake"
                    lake_dir = candidate if lake_is_fresh(candidate, db_path) else None
                s3 = run_stage3(
                    db_path,
                    chassis_path=chassis,
                    export_dir=export_dir,
                    workers=workers,
                    include_reference=include_reference,
                    progress=not bool(args.quiet),
                    lake_dir=lake_dir,
                    stage_store=stage_store,
                    include_low_geometry=bool(getattr(args, "include_low_geometry", False)),
                )
                # Legacy lake mode rewrites three small tables through SQLite and
                # needs an incremental re-export.  Native Parquet stages already
                # commit their Parquet bases atomically, so skip the legacy sync.
                if (
                    lake_dir is not None and s3 and s3.get("lake")
                    and s3["lake"].get("reader") != "duckdb_parquet_native"
                ):
                    try:
                        sync = export_sqlite_to_parquet(
                            db_path,
                            lake_dir,
                            tables=[
                                "corpus_stage3",
                                "corpus_stage3_category_masters",
                                "corpus_stage3_master_assets",
                            ],
                            incremental=True,
                            quiet=True,
                        )
                        s3["lake_sync"] = {
                            "ok": True,
                            "exported": sync.get("exported_this_run") or [],
                            "reused": sync.get("reused_tables") or [],
                            "elapsed_sec": sync.get("elapsed_sec"),
                        }
                    except Exception as exc:  # noqa: BLE001 - sync failure must not lose Stage 3 output
                        s3["lake_sync"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            if args.corpus_cmd == "stage23":
                summary = {"stage2": s2, "morphology": sd, "stage3": s3}
            else:
                summary = s2 if s2 is not None else s3
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_json(summary)
        return 0

    if args.corpus_cmd in ("morphology", "morphology-summary"):
        from mogu.corpus.morphology import run_morphology, summarize_morphology

        db_path = Path(args.db) if args.db else cfg.paths.db_path
        cache_dir = Path(args.cache_dir) if getattr(args, "cache_dir", None) else (Path.home() / ".cache" / "mogu_corpus_images")
        out_path = Path(args.out) if getattr(args, "out", None) else None
        stage_lake_dir = Path(args.lake_dir) if getattr(args, "lake_dir", None) else None
        stage_store = str(getattr(args, "stage_store", "auto") or "auto")
        if args.corpus_cmd == "morphology-summary":
            summary = summarize_morphology(db_path, lake_dir=stage_lake_dir, stage_store=stage_store)
        else:
            datasets = [x.strip() for x in args.datasets.split(",") if x.strip()] if getattr(args, "datasets", None) else None
            summary = run_morphology(
                db_path,
                cache_dir,
                datasets=datasets,
                workers=int(args.workers) if getattr(args, "workers", None) is not None else None,
                limit_sources=int(args.limit) if getattr(args, "limit", None) is not None else None,
                skip_existing=bool(getattr(args, "resume", False)),
                progress=not bool(args.quiet),
                lake_dir=stage_lake_dir,
                stage_store=stage_store,
            )
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_json(summary)
        return 0

    if args.corpus_cmd == "infer-scripts":
        from mogu.corpus.script_infer import infer_and_apply_scripts

        db_path = Path(args.db) if args.db else cfg.paths.db_path
        from mogu.store import lakehouse as _lh
        _lake_dir = Path(args.lake_dir) if getattr(args, "lake_dir", None) else None
        _lake = _lh.resolve_stage_lake_dir(db_path, _lake_dir, stage_store=getattr(args, "stage_store", "auto"))
        conn = sqlite3.connect(str(db_path))
        try:
            masters = [x.strip() for x in (args.masters or "").split(",") if x.strip()] or None
            summary = infer_and_apply_scripts(
                conn,
                min_support=int(args.min_support),
                purity=float(args.purity),
                masters=masters,
                write=bool(args.write),
                lake_dir=_lake,
            )
        finally:
            conn.close()
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_json(summary)
        return 0

    if args.corpus_cmd == "yanshi-refine":
        from mogu.corpus.yanshi_refine import run_refine_low_confidence

        db_path = Path(args.db) if args.db else cfg.paths.db_path
        cache_dir = Path(args.cache_dir) if args.cache_dir else (Path.home() / ".cache" / "mogu_corpus_images")
        chars = [c for c in (args.chars or "") if c and not c.isspace()] or None
        datasets = [x.strip() for x in (args.datasets or "").split(",") if x.strip()] or None
        _stroke_repair_provider = None
        if bool(getattr(args, "repair_agent", False)):
            from dataclasses import replace as _dc_replace
            from mogu.vision.provider import create_vlm_provider
            _model = str(getattr(cfg.vision, "model_stroke_repair", "") or getattr(cfg.vision, "model_repair_critic", "") or getattr(cfg.vision, "model_fit_critic", "") or "").strip()
            if not _model:
                raise ValueError("--repair-agent requires vision.model_stroke_repair (or model_repair_critic / model_fit_critic) in mogu.toml")
            _vcfg = _dc_replace(cfg.vision, model_stroke_repair=_model)
            _stroke_repair_provider = create_vlm_provider(
                _vcfg, role="stroke_repair_critic",
                cache_dir=Path(cfg.vision.cache_dir) if getattr(cfg.vision, "cache_dir", "") else None,
            )
        summary = run_refine_low_confidence(
            cfg,
            db_path=db_path,
            cache_dir=cache_dir,
            threshold=float(args.threshold),
            limit=int(args.limit),
            chars=chars,
            datasets=datasets,
            calligrapher=args.calligrapher,
            scan_limit=int(args.scan_limit),
            write=bool(args.write),
            fit_bin=args.fit_bin,
            work_size=int(args.work_size),
            passes=int(args.passes),
            run_dir=args.run_dir,
            progress=not bool(args.quiet),
            lake_dir=getattr(args, "lake_dir", None),
            stage_store=str(getattr(args, "stage_store", "auto") or "auto"),
            agent_provider=_stroke_repair_provider,
            agent_rounds=int(getattr(args, "agent_rounds", 2) or 2),
        )
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_json(summary)
        return 0
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mogu", description="Mogu Calligraphy Asset Platform v2 CLI")
    parser.add_argument("--config", default=None, help="Path to mogu.toml")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sel = sub.add_parser("select-exemplars", help="Select golden few-shot exemplar characters (e.g. 64/108) via submodular set cover")
    p_sel.add_argument("--k", type=int, default=64)
    p_sel.add_argument("--chassis", default=None)
    p_sel.add_argument("--out", default=None)
    p_sel.set_defaults(func=_cmd_select_exemplars)

    p_exp = sub.add_parser("export-skeleton-bank", help="Export master glyphs as an L1-isomorphic target_style_skeleton.jsonl")
    p_exp.add_argument("--master", required=True)
    p_exp.add_argument("--script", default="kai")
    p_exp.add_argument("--out", default=None)
    p_exp.add_argument("--include-unaccepted", action="store_true")
    p_exp.set_defaults(func=_cmd_export_skeleton_bank)

    p_mig = sub.add_parser("migrate", help="Migrate legacy L0 chassis to v2")
    p_mig.add_argument("target", choices=["l0"])
    p_mig.add_argument("--src", default=None)
    p_mig.add_argument("--out", default=None)
    p_mig.set_defaults(func=_cmd_migrate)

    p_cur = sub.add_parser("curator", help="Vision Curator operations")
    cur_sub = p_cur.add_subparsers(dest="cur_cmd", required=True)
    p_cur_run = cur_sub.add_parser("run")
    p_cur_run.add_argument("--plate", required=True)
    p_cur_run.add_argument("--image", required=True)
    p_cur_run.add_argument("--out", required=True)
    p_cur_run.add_argument("--manifest-in", default=None)
    p_cur_run.set_defaults(func=_cmd_curator)

    p_ncur = sub.add_parser("noise-curator", help="Vision Noise Curator: mask-level non-stroke audit with hard constraints")
    p_ncur.add_argument("--image", required=True, help="Character crop image path")
    p_ncur.add_argument("--char", required=True)
    p_ncur.add_argument("--script", default=None)
    p_ncur.add_argument("--glyph-id", default=None)
    p_ncur.add_argument("--out", required=True, help="Verdict+audit JSON output path")
    p_ncur.add_argument("--cleaned-mask", default=None, help="Optional PNG path for the constrained cleaned mask")
    p_ncur.add_argument("--chassis", default=None, help="Path to chassis_10k.jsonl (auto-detected by default)")
    p_ncur.add_argument("--char-prior-snapshot", default=None)
    p_ncur.add_argument("--no-prior", dest="use_prior", action="store_false", default=True)
    p_ncur.add_argument("--config", default=argparse.SUPPRESS)
    p_ncur.set_defaults(func=_cmd_noise_curator)

    p_fit = sub.add_parser("fit", help="Fitting ingestion & visual critic operations")
    fit_sub = p_fit.add_subparsers(dest="fit_cmd", required=True)
    p_fit_ing = fit_sub.add_parser("ingest")
    p_fit_ing.add_argument("--run-dir", required=True)
    p_fit_ing.add_argument("--master", required=True)
    p_fit_ing.add_argument("--work", required=True)
    p_fit_ing.add_argument("--grade", default="authentic")
    p_fit_ing.set_defaults(func=_cmd_fit)

    p_fit_cr = fit_sub.add_parser("critic")
    p_fit_cr.add_argument("--ir", required=True)
    p_fit_cr.add_argument("--target", required=True)
    p_fit_cr.add_argument("--render", required=True)
    p_fit_cr.add_argument("--out-dir", required=True)
    p_fit_cr.add_argument("--round", type=int, default=1)
    p_fit_cr.add_argument("--out-constraints", default=None)
    p_fit_cr.set_defaults(func=_cmd_fit)

    p_stats = sub.add_parser("stats", help="L1/L2 statistical asset building & audit")
    stats_sub = p_stats.add_subparsers(dest="stats_cmd", required=True)
    p_sb = stats_sub.add_parser("build-category")
    p_sb.add_argument("--script", default=None)
    p_sb.add_argument("--all-scripts", action="store_true", help="Build all five canonical script skeletons")
    p_sb.add_argument("--workers", type=int, default=None, help="Worker processes for L1 build-category (default: all CPUs, or $MOGU_WORKERS)")
    p_sb.add_argument("--full-charset", action="store_true")
    p_sb.add_argument("--out-version", default=None)
    p_sb.add_argument(
        "--skip-fresh", action=argparse.BooleanOptionalAction, default=True,
        help="Skip rebuild when the L1 input fingerprint (glyphs + IR hashes + config) is unchanged (default: on)",
    )
    p_sb.add_argument(
        "--chars", default=None,
        help="Incremental partial rebuild: comma/space-separated characters to recompute and merge into existing L1 outputs",
    )
    p_sb.set_defaults(func=_cmd_stats)

    p_ss = stats_sub.add_parser("build-style")
    p_ss.add_argument("--master", default=None)
    p_ss.add_argument("--all-corpus", action="store_true", help="Build style packs for all Stage 3 master assets")
    p_ss.add_argument("--limit", type=int, default=None, help="Optional master count cap for --all-corpus")
    p_ss.add_argument("--out", default=None, help="Optional JSON summary path for --all-corpus")
    p_ss.add_argument("--shard-index", type=int, default=0, help="Shard index for parallel --all-corpus builds")
    p_ss.add_argument("--shard-count", type=int, default=1, help="Number of shards for parallel --all-corpus builds")
    p_ss.add_argument("--out-version", default=None)
    p_ss.add_argument("--workers", type=int, default=None, help="Process workers for --all-corpus style pack builds (default: all CPUs, or $MOGU_WORKERS)")
    p_ss.add_argument(
        "--skip-fresh", action=argparse.BooleanOptionalAction, default=True,
        help="Skip masters whose style_pack input fingerprint is unchanged (default: on)",
    )
    p_ss.add_argument(
        "--with-physics-prior",
        action="store_true",
        help="After building style packs, run batch L2 physics_prior sampling + embedding",
    )
    p_ss.add_argument("--physics-workers", type=int, default=None, help="Workers for --with-physics-prior (default: --workers)")
    p_ss.add_argument("--physics-exemplars", type=int, default=12, help="Max exemplar glyphs fitted per master (auto-capped by sample-size tier)")
    p_ss.add_argument("--physics-no-skip-fresh", action="store_true", help="Recompute physics_prior even when input fingerprint is unchanged")
    p_ss.add_argument("--cache-dir", default=None, help="Original-image cache dir for --with-physics-prior (default: ~/.cache/mogu_corpus_images)")
    p_ss.set_defaults(func=_cmd_stats)

    p_sp = stats_sub.add_parser(
        "build-physics-prior",
        help="Sample master exemplars, run yanshi-fit fit-plate and build/embed L2 physics_prior",
    )
    p_sp.add_argument("--master", default=None)
    p_sp.add_argument(
        "--all-corpus",
        "--all-masters",
        dest="all_corpus",
        action="store_true",
        help="Process every L2 master with a style_pack.json (default skips fresh embedded priors when writing)",
    )
    p_sp.add_argument("--master-limit", type=int, default=None, help="Optional master count cap for --all-corpus/--all-masters")
    p_sp.add_argument("--workers", type=int, default=None, help="Worker processes for --all-corpus/--all-masters (default: all CPUs, or $MOGU_WORKERS)")
    p_sp.add_argument("--db", default=None)
    p_sp.add_argument("--cache-dir", default=None, help="External original-image cache dir (default: ~/.cache/mogu_corpus_images)")
    p_sp.add_argument("--limit", type=int, default=12, help="Max exemplar glyphs to plate-fit per master (auto-capped by sample-size tier)")
    p_sp.add_argument("--write-style-pack", action="store_true", help="Embed physics_prior into L2 style_pack.json")
    p_sp.add_argument("--skip-fresh", action="store_true", help="Skip single master when embedded physics_prior input fingerprint is unchanged")
    p_sp.add_argument("--no-skip-fresh", action="store_true", help="In --all-corpus mode, recompute all masters (default: skip fresh)")
    p_sp.add_argument("--fit-bin", default=None)
    p_sp.add_argument("--work-size", type=int, default=128)
    p_sp.add_argument("--passes", type=int, default=4)
    p_sp.add_argument("--run-dir", default=None)
    p_sp.add_argument("--quiet", action="store_true")
    p_sp.add_argument("--out", default=None)
    p_sp.set_defaults(func=_cmd_stats)

    p_sr = stats_sub.add_parser("refresh")
    p_sr.add_argument("--since", default="")
    p_sr.add_argument("--scripts", default="kai,running,clerical,seal,cursive")
    p_sr.add_argument("--full-charset", action="store_true")
    p_sr.set_defaults(func=_cmd_stats)

    p_sa = stats_sub.add_parser("audit")
    p_sa.add_argument("--script", required=True)
    p_sa.add_argument("--out", default=None)
    p_sa.set_defaults(func=_cmd_stats)

    p_sas = stats_sub.add_parser("audit-style")
    p_sas.add_argument("--master", required=True)
    p_sas.add_argument("--script", default="kai")
    p_sas.add_argument("--samples-dir", required=True)
    p_sas.add_argument("--refs-dir", required=True)
    p_sas.add_argument("--out-dir", default=None)
    p_sas.set_defaults(func=_cmd_stats)

    p_comp = sub.add_parser("compose", help="Unseen character style_fit request generation & BlindRank")
    comp_sub = p_comp.add_subparsers(dest="comp_cmd", required=True)
    p_cu = comp_sub.add_parser("unseen")
    p_cu.add_argument("--master", required=True)
    p_cu.add_argument("--chars", required=True)
    p_cu.add_argument("--script", default=None, help="Optional script override (default: infer from master style pack/id)")
    p_cu.add_argument("--candidates", type=int, default=3)
    p_cu.add_argument("--allow-imitation", action="store_true")
    p_cu.add_argument("--out-dir", default=None)
    p_cu.set_defaults(func=_cmd_compose)

    p_cbr = comp_sub.add_parser("blind-rank")
    p_cbr.add_argument("--master", required=True)
    p_cbr.add_argument("--char", required=True)
    p_cbr.add_argument("--script", default=None, help="Optional script override (default: infer from master style pack/id)")
    p_cbr.add_argument("--candidates-dir", required=True)
    p_cbr.add_argument("--refs-dir", default=None)
    p_cbr.add_argument("--out-dir", default=None)
    p_cbr.add_argument("--seed", type=int, default=42)
    p_cbr.set_defaults(func=_cmd_compose)

    p_font = sub.add_parser("font", help="Font compilation & QA")
    font_sub = p_font.add_subparsers(dest="font_cmd", required=True)
    p_fb = font_sub.add_parser("build")
    p_fb.add_argument("--master", required=True)
    p_fb.add_argument("--script", default=None, help="Optional script override (default: infer from ingested glyphs)")
    p_fb.add_argument("--charset", default="gb2312")
    p_fb.add_argument("--weight", default="Regular")
    p_fb.add_argument(
        "--skeletons",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bridge L1 category skeletons for chars without accepted observed glyphs (default: on)",
    )
    p_fb.set_defaults(func=_cmd_font)

    p_fq = font_sub.add_parser("qa")
    p_fq.add_argument("--build-id", required=True)
    p_fq.add_argument("--render-only", action="store_true")
    p_fq.set_defaults(func=_cmd_font)

    p_fyq = font_sub.add_parser(
        "yanshi-qa",
        help="Sample compiled TTF glyphs, fit them with yanshi-fit and flag structural/energy outliers",
    )
    p_fyq.add_argument("--build-id", required=True)
    p_fyq.add_argument("--script", default=None, help="Optional script override (default: manifest style)")
    p_fyq.add_argument("--chars", default=None, help="Optional explicit characters to sample")
    p_fyq.add_argument("--limit", type=int, default=8, help="Deterministic sample size across compiled charset")
    p_fyq.add_argument("--fit-bin", default=None)
    p_fyq.add_argument("--work-size", type=int, default=160)
    p_fyq.add_argument("--passes", type=int, default=4)
    p_fyq.add_argument("--max-loss", type=float, default=0.38)
    p_fyq.add_argument("--min-iou", type=float, default=0.78)
    p_fyq.add_argument("--min-confidence", type=float, default=0.62)
    p_fyq.add_argument("--max-width-err", type=float, default=0.45)
    p_fyq.add_argument("--apply", action="store_true", help="Write manifest flag and enqueue flagged glyphs for human review")
    p_fyq.add_argument("--quiet", action="store_true")
    p_fyq.add_argument("--out", default=None)
    p_fyq.set_defaults(func=_cmd_font)

    p_rev = sub.add_parser("review", help="Human review queue")
    rev_sub = p_rev.add_subparsers(dest="review_cmd", required=True)
    p_rl = rev_sub.add_parser("list")
    p_rl.add_argument("--all", action="store_true")
    p_rl.set_defaults(func=_cmd_review)

    p_ra = rev_sub.add_parser("apply")
    p_ra.add_argument("--item", required=True)
    p_ra.add_argument("--verdict", choices=["pass", "reject", "revise"], required=True)
    p_ra.add_argument("--note", default="")
    p_ra.set_defaults(func=_cmd_review)

    p_rr = rev_sub.add_parser("retry")
    p_rr.add_argument("--item", required=True)
    p_rr.add_argument("--note", default="")
    p_rr.set_defaults(func=_cmd_review)

    p_rs = rev_sub.add_parser("stats", help="Summarize queue counts by status/reason/build")
    p_rs.set_defaults(func=_cmd_review)

    p_rt = rev_sub.add_parser("triage", help="Mark font review items from outdated builds as superseded")
    p_rt.add_argument("--dry-run", action="store_true")
    p_rt.set_defaults(func=_cmd_review)

    p_rb = rev_sub.add_parser("apply-batch", help="Resolve pending items selected by ids/reason/build")
    p_rb.add_argument("--verdict", choices=["pass", "reject", "revise"], required=True)
    p_rb.add_argument("--note", default="")
    p_rb.add_argument("--items", default=None, help="Comma-separated item ids")
    p_rb.add_argument("--reason-code", default=None)
    p_rb.add_argument("--reason-contains", default=None)
    p_rb.add_argument("--build-id", default=None)
    p_rb.add_argument("--dry-run", action="store_true")
    p_rb.set_defaults(func=_cmd_review)

    p_bm = sub.add_parser("benchmark", help="Run benchmarks")
    bm_sub = p_bm.add_subparsers(dest="bm_cmd", required=True)
    p_bmr = bm_sub.add_parser("run")
    p_bmr.add_argument("--suite", choices=["golden", "fit", "style", "font"], required=True)
    p_bmr.add_argument("--path", default=None)
    p_bmr.set_defaults(func=_cmd_benchmark)

    p_val = sub.add_parser("validate", help="Schema & IR validation")
    val_sub = p_val.add_subparsers(dest="val_cmd", required=True)
    p_vir = val_sub.add_parser("ir")
    p_vir.add_argument("--path", default=None)
    p_vir.add_argument("--root", default=None)
    p_vir.set_defaults(func=_cmd_validate)

    p_pipe = sub.add_parser("pipeline", help="Unified end-to-end production pipelines")
    pipe_sub = p_pipe.add_subparsers(dest="pipe_cmd", required=True)

    p_pp = pipe_sub.add_parser("plate")
    p_pp.add_argument("--plate", required=True)
    p_pp.add_argument("--image", required=True)
    p_pp.add_argument("--master", required=True)
    p_pp.add_argument("--work", required=True)
    p_pp.add_argument("--script", default="kai")
    p_pp.add_argument("--grade", default="authentic")
    p_pp.add_argument("--manifest-in", default=None)
    p_pp.add_argument("--use-curator-crops", action="store_true", help="Crop each Curator-approved box and fit individually")
    p_pp.set_defaults(func=_cmd_pipeline)

    p_pu = pipe_sub.add_parser("unseen")
    p_pu.add_argument("--master", required=True)
    p_pu.add_argument("--chars", required=True)
    p_pu.add_argument("--script", default="kai")
    p_pu.add_argument("--candidates", type=int, default=3)
    p_pu.add_argument("--allow-imitation", action="store_true")
    p_pu.set_defaults(func=_cmd_pipeline)

    p_pf = pipe_sub.add_parser("font")
    p_pf.add_argument("--master", default=None)
    p_pf.add_argument("--all-masters", action="store_true", help="Build + QA every L2 master with a style_pack.json")
    p_pf.add_argument("--master-limit", type=int, default=None, help="Optional master count cap for --all-masters")
    p_pf.add_argument("--workers", type=int, default=None, help="Process workers for --all-masters font builds (default: all CPUs, or $MOGU_WORKERS)")
    p_pf.add_argument("--shard-index", type=int, default=0, help="Shard index for parallel --all-masters exports")
    p_pf.add_argument("--shard-count", type=int, default=1, help="Number of shards for parallel --all-masters exports")
    p_pf.add_argument("--out", default=None, help="Optional JSON summary path for --all-masters")
    p_pf.add_argument("--script", default=None, help="Optional script override (default: infer from ingested glyphs)")
    p_pf.add_argument("--weight", default="Regular")
    p_pf.add_argument("--charset", default="gb2312")
    p_pf.add_argument("--render-only", action="store_true")
    p_pf.add_argument("--authentic-only", action="store_true", help="Exclude synthetic/imitation glyphs from font build")
    p_pf.add_argument("--max-overview-pages", type=int, default=None, help="Cap overview specimen pages rendered")
    p_pf.add_argument("--yanshi-qa", dest="yanshi_qa", action="store_true", default=True,
                      help="Run chained yanshi-fit structure/energy QA on the compiled TTF when the binary is available")
    p_pf.add_argument("--no-yanshi-qa", dest="yanshi_qa", action="store_false", help="Disable chained yanshi-fit QA")
    p_pf.add_argument("--yanshi-qa-limit", type=int, default=24, help="Sampled glyph count for chained yanshi QA")
    p_pf.add_argument("--yanshi-qa-fit-bin", default=None, help="Explicit yanshi-fit binary path for chained QA")
    p_pf.add_argument("--yanshi-qa-workers", type=int, default=None)
    p_pf.add_argument("--yanshi-qa-apply", dest="yanshi_qa_apply", action="store_true", default=True,
                      help="Enqueue flagged glyphs into the human review queue (default: on)")
    p_pf.add_argument("--no-yanshi-qa-apply", dest="yanshi_qa_apply", action="store_false",
                      help="Do not enqueue flagged glyphs")
    p_pf.add_argument("--skeletons", dest="include_skeletons", action=argparse.BooleanOptionalAction, default=True,
                      help="Bridge L1 category skeletons for uncovered chars (default: on)")
    p_pf.add_argument("--borrow-cross-master", dest="borrow_cross_master", action=argparse.BooleanOptionalAction,
                      default=True,
                      help="For chars this master never wrote, borrow real observed glyphs from other masters "
                           "of the same script before falling back to synthetic L1 skeletons (default: on)")
    p_pf.add_argument("--corner-dwell-gain", type=float, default=0.2,
                      help="Corner-dwell pressure width gain at 折/钩 turns (default: 0.2; 0 disables)")
    p_pf.add_argument("--chisel", default=None,
                      help="Single-blade stone carving preset or preset:k=v override (jiuchenggong_stele, qingtian_biankuan, shoushan_soft)")
    p_pf.add_argument("--decarve", default=None,
                      help="Analytical inverse de-carving preset or preset:k=v override (decarve_rubbing_font, decarve_stele, decarve_weathered_rubbing)")
    p_pf.add_argument("--export-ink-recordings", action=argparse.BooleanOptionalAction, default=True,
                      help="Export sampled Hanmo-compatible stroke recordings into the build dir")
    p_pf.add_argument("--export-bare-ink", action=argparse.BooleanOptionalAction, default=True,
                      help="Export bare transparent-background ink PNGs for QA specimen sheets")
    p_pf.set_defaults(func=_cmd_pipeline)

    p_corpus = sub.add_parser("corpus", help="External calligraphy corpus harvest, SQLite registry, stats & queries")
    corpus_sub = p_corpus.add_subparsers(dest="corpus_cmd", required=True)

    p_ch = corpus_sub.add_parser("harvest", help="Harvest open-license calligraphy metadata + ground-truth text (no images)")
    p_ch.add_argument("--out", default=None)
    p_ch.add_argument("--summary", default=None)
    p_ch.add_argument("--limit", type=int, default=100000)
    p_ch.add_argument("--all", action="store_true", help="Harvest ALL valid records from HCSU + CalliTrain + CalliBench (ignores --limit)")
    p_ch.add_argument("--skip-callibench", action="store_true", help="Skip CalliBench configs (legacy HCSU + CalliTrain only)")
    p_ch.add_argument("--cache-dir", default=None)
    p_ch.add_argument("--seed", type=int, default=2026)
    p_ch.add_argument("--workers", type=int, default=8)
    p_ch.add_argument("--offline", action="store_true")
    p_ch.add_argument("--import-db", action="store_true")
    p_ch.add_argument("--append-db", action="store_true", help="Append instead of replacing corpus tables when importing")
    p_ch.add_argument("--db", default=None)
    p_ch.set_defaults(func=_cmd_corpus)

    p_ci = corpus_sub.add_parser("import", help="Import harvested corpus JSONL(.gz) into SQLite")
    p_ci.add_argument("--path", required=True)
    p_ci.add_argument("--replace", action="store_true", help="Clear corpus tables before import (fresh snapshot)")
    p_ci.add_argument("--db", default=None)
    p_ci.set_defaults(func=_cmd_corpus)

    p_cs = corpus_sub.add_parser("stats", help="Corpus registry coverage statistics")
    p_cs.add_argument("--db", default=None)
    p_cs.set_defaults(func=_cmd_corpus)

    p_cq = corpus_sub.add_parser("query", help="Query character metadata records")
    for name in ("char", "calligrapher", "script", "dynasty", "dataset-id"):
        p_cq.add_argument(f"--{name}", default=None)
    p_cq.add_argument("--commercial-only", action="store_true")
    p_cq.add_argument("--limit", type=int, default=20)
    p_cq.add_argument("--db", default=None)
    p_cq.set_defaults(func=_cmd_corpus)

    p_ca = corpus_sub.add_parser("annotations", help="Query benchmark annotation records (VQA/region)")
    p_ca.add_argument("--config", default=argparse.SUPPRESS)
    p_ca.add_argument("--page-id", default=None)
    p_ca.add_argument("--source-id", default=None)
    p_ca.add_argument("--dataset-id", default=None)
    p_ca.add_argument("--target-label", default=None)
    p_ca.add_argument("--limit", type=int, default=100)
    p_ca.add_argument("--db", default=None)
    p_ca.set_defaults(func=_cmd_corpus)

    p_ce = corpus_sub.add_parser("export", help="Export filtered records as JSON")
    for name in ("char", "calligrapher", "script", "dynasty", "dataset-id"):
        p_ce.add_argument(f"--{name}", default=None)
    p_ce.add_argument("--commercial-only", action="store_true")
    p_ce.add_argument("--limit", type=int, default=100000)
    p_ce.add_argument("--out", default=None)
    p_ce.add_argument("--db", default=None)
    p_ce.set_defaults(func=_cmd_corpus)

    p_cf = corpus_sub.add_parser("fetch-images", help="Fetch original corpus images into an external cache (never stored in repo)")
    p_cf.add_argument("--cache-dir", default=None)
    p_cf.add_argument("--datasets", default=None, help="Comma-separated: callitrain,callibench,hcsu (default: all)")
    p_cf.add_argument("--workers", type=int, default=16)
    p_cf.add_argument("--limit", type=int, default=None)
    p_cf.add_argument("--out", default=None)
    p_cf.add_argument("--db", default=None)
    p_cf.set_defaults(func=_cmd_corpus)

    p_vg = corpus_sub.add_parser(
        "visual-grade",
        help="Validate/summarize a per-glyph visual source-grade registry and optionally apply it to Stage 0",
    )
    p_vg.add_argument("--registry", required=True, help="JSONL visual source-grade registry")
    p_vg.add_argument("--apply", action="store_true", help="Apply grades to corpus_stage0 rows in SQLite")
    p_vg.add_argument("--out", default=None)
    p_vg.add_argument("--db", default=None)
    p_vg.set_defaults(func=_cmd_corpus)

    for stage_name, stage_help in (
        ("stage0", "Run Stage 0 provenance + visual quality screening for harvested character crops"),
        ("stage1", "Run Stage 1 skeleton/stroke/style feature-point extraction for harvested character crops"),
        ("stage01", "Run Stage 0 and Stage 1 together for all harvested character crops"),
        ("stage-summary", "Print Stage 0/1 coverage and statistics summary from SQLite"),
    ):
        p_st = corpus_sub.add_parser(stage_name, help=stage_help)
        p_st.add_argument("--cache-dir", default=None, help="External original-image cache dir (default: ~/.cache/mogu_corpus_images)")
        p_st.add_argument("--datasets", default=None, help="Comma-separated dataset_id filter, e.g. gtang666/CalliTrain,Tongji209/HCSU")
        p_st.add_argument("--workers", type=int, default=None)
        p_st.add_argument("--limit", type=int, default=None, help="Limit number of source images (debug/verification only)")
        p_st.add_argument("--resume", action="store_true", help="Skip characters already present in the target stage table")
        p_st.add_argument("--chassis", default=None, help="Path to layer0 chassis_10k.jsonl (auto-detected by default)")
        p_st.add_argument(
            "--char-prior-snapshot",
            default=None,
            help="Optional frozen JSONL char-prior snapshot (auto-detected at os/v2/layer0_structural/char_prior_snapshot.jsonl)",
        )
        p_st.add_argument("--quiet", action="store_true")
        p_st.add_argument("--out", default=None)
        p_st.add_argument("--db", default=None)
        p_st.add_argument("--lake-dir", default=None, help="Parquet-native lake dir (default: <db_dir>/lake)")
        p_st.add_argument("--stage-store", choices=["auto", "sqlite", "parquet"], default="auto")
        p_st.add_argument(
            "--repair-agent",
            action="store_true",
            help="Enable Vision repair agent visual review and agent-participatory Stage0 repair (noise curator + repair critic)",
        )
        p_st.add_argument("--repair-agent-out-dir", default=None)
        p_st.add_argument(
            "--visual-grades",
            default=None,
            help="Path to visual_source_grades.jsonl registry (auto-detected next to DB when omitted)",
        )
        p_st.set_defaults(func=_cmd_corpus)

    p_snap = corpus_sub.add_parser(
        "build-char-prior-snapshot",
        help="Assemble frozen char_prior_snapshot.jsonl (chassis anchor + Stage 3 component slots) for prior-aware Stage 0 cleaning",
    )
    p_snap.add_argument("--chassis", default=None, help="Path to layer0 chassis_10k.jsonl (auto-detected by default)")
    p_snap.add_argument("--stage3", default=None, help="Stage 3 parquet dir/file or JSONL (default: <lake>/tables/corpus_stage3)")
    p_snap.add_argument("--lake-dir", default=None, help="Stage lake dir override (auto-detected by default)")
    p_snap.add_argument("--out", default=None, help="Output JSONL path (default: <layer0>/char_prior_snapshot.jsonl)")
    p_snap.add_argument("--out-json", default=None, help="Optional path for build summary JSON")
    p_snap.add_argument("--limit", type=int, default=None, help="Optional debug row limit on Stage 3 rows")
    p_snap.add_argument("--config", default=argparse.SUPPRESS)
    p_snap.set_defaults(func=_cmd_corpus)

    p_cig = corpus_sub.add_parser(
        "ingest-glyphs",
        help="Bridge production-eligible Stage 2 strokes into canonical callig-ir/2.0 GlyphIR rows for L1/L2/font",
    )
    p_cig.add_argument("--scripts", default=None, help="Comma-separated canonical scripts filter")
    p_cig.add_argument("--master", default=None, help="Optional Stage 3 master_key or calligrapher filter")
    p_cig.add_argument("--limit", type=int, default=None, help="Debug limit on scanned eligible records")
    p_cig.add_argument("--force", action="store_true", help="Rewrite existing bridged glyphs instead of skipping")
    p_cig.add_argument("--batch-size", type=int, default=1000, help="Rows per fetch/DB transaction batch")
    p_cig.add_argument("--workers", type=int, default=None, help="Worker processes for Stage2->GlyphIR conversion and IO threads (default: all CPUs, or $MOGU_WORKERS)")
    p_cig.add_argument("--lake-dir", default=None, help="Lake directory for auto glyphs export (default: <db_dir>/lake)")
    p_cig.add_argument("--no-lake-export", action="store_true", help="Skip auto-refreshing lake/tables/glyphs.parquet after ingest")
    p_cig.add_argument("--quiet", action="store_true")
    p_cig.add_argument("--out", default=None)
    p_cig.set_defaults(func=_cmd_corpus)

    p_ps = corpus_sub.add_parser("partial-stats", help="Derive auditable partial-source consumption scopes (partial_stroke stroke ids/bboxes, partial_detail width/ink samples) and summarize")
    p_ps.add_argument("--db", default=None)
    p_ps.add_argument("--lake-dir", default=None)
    p_ps.add_argument("--stage-store", choices=["auto", "sqlite", "parquet"], default="auto")
    p_ps.add_argument("--scopes-out", default=None, help="Write per-record partial scope JSONL")
    p_ps.add_argument("--out", default=None, help="Write summary JSON")
    p_ps.set_defaults(func=_cmd_corpus)

    p_s2 = corpus_sub.add_parser("stage2", help="Run Stage 2 script-specific prior optimisation over Stage 1 feature points")
    p_s2.add_argument("--datasets", default=None, help="Comma-separated dataset_id filter")
    p_s2.add_argument("--workers", type=int, default=None)
    p_s2.add_argument("--limit", type=int, default=None, help="Limit characters processed (debug only)")
    p_s2.add_argument("--resume", action="store_true", help="Skip characters already present in corpus_stage2")
    p_s2.add_argument("--quiet", action="store_true")
    p_s2.add_argument("--out", default=None)
    p_s2.add_argument("--db", default=None)
    p_s2.add_argument("--lake-dir", default=None, help="Parquet-native lake dir (default: <db_dir>/lake)")
    p_s2.add_argument("--stage-store", choices=["auto", "sqlite", "parquet"], default="auto")
    p_s2.set_defaults(func=_cmd_corpus)

    for stage_name, stage_help in (
        ("stage3", "Build Stage 3 five-category full-charset statistical skeletons and calligrapher master assets"),
        ("stage23", "Run Stage 2 and Stage 3 together"),
    ):
        p_s3 = corpus_sub.add_parser(stage_name, help=stage_help)
        p_s3.add_argument("--chassis", default=None, help="Path to layer0 chassis_10k.jsonl (auto-detected next to DB by default)")
        p_s3.add_argument("--export-dir", default=None, help="Optional export root (default: gitignored layer1/layer2 dirs next to DB)")
        p_s3.add_argument(
            "--include-low-geometry",
            action="store_true",
            help="Opt-in legacy behavior: include Stage1 geometry_confidence.level='low' rows (excluded by default)",
        )
        p_s3.add_argument("--include-reference", action="store_true", help="Include Stage 0 B/reference rows (default: production-eligible A only)")
        p_s3.add_argument("--cache-dir", default=None, help="External original-image cache dir (stage23 morphology pass)")
        p_s3.add_argument("--datasets", default=None, help="Comma-separated dataset_id filter (stage23 only)")
        p_s3.add_argument("--workers", type=int, default=None)
        p_s3.add_argument("--limit", type=int, default=None, help="Limit Stage 2 characters (stage23 only)")
        p_s3.add_argument("--resume", action="store_true", help="Skip Stage 2 rows already present (stage23 only)")
        p_s3.add_argument("--quiet", action="store_true")
        p_s3.add_argument("--lake-dir", default=None, help="Parquet+DuckDB lake dir (default: auto if fresh lake exists next to DB)")
        p_s3.add_argument("--stage-store", choices=["auto", "sqlite", "parquet"], default="auto", help="Stage table storage mode (auto uses native lake when migrated)")
        p_s3.add_argument("--no-lake", action="store_true", help="Force SQLite reader/writer even if a fresh Parquet lake exists")
        p_s3.add_argument("--out", default=None)
        p_s3.add_argument("--db", default=None)
        p_s3.set_defaults(func=_cmd_corpus)

    p_is = corpus_sub.add_parser(
        "infer-scripts",
        help="Conservatively infer missing script labels from each calligrapher's dominant labeled script",
    )
    p_is.add_argument("--db", default=None)
    p_is.add_argument("--min-support", type=int, default=3)
    p_is.add_argument("--purity", type=float, default=0.8)
    p_is.add_argument("--masters", default=None, help="Optional comma-separated calligrapher filter")
    p_is.add_argument("--write", action="store_true", help="Update corpus_characters.script/script_source and native corpus_stage1")
    p_is.add_argument("--lake-dir", default=None, help="Explicit lake dir (default: auto resolve from DB)")
    p_is.add_argument("--stage-store", choices=["auto", "sqlite", "parquet"], default="auto")
    p_is.add_argument("--out", default=None)
    p_is.set_defaults(func=_cmd_corpus)

    p_yr = corpus_sub.add_parser(
        "yanshi-refine",
        help="Route low-confidence Stage 1 skeletons through yanshi-fit fit-single and map refined strokes back",
    )
    p_yr.add_argument("--cache-dir", default=None, help="External original-image cache dir (default: ~/.cache/mogu_corpus_images)")
    p_yr.add_argument("--db", default=None)
    p_yr.add_argument("--chars", default=None, help="Optional character filter, e.g. 不 or 永字")
    p_yr.add_argument("--datasets", default=None, help="Comma-separated dataset_id filter")
    p_yr.add_argument("--calligrapher", default=None)
    p_yr.add_argument("--threshold", type=float, default=0.58, help="Select rows with geometry confidence below this score")
    p_yr.add_argument("--limit", type=int, default=8, help="Maximum low-confidence rows to refine")
    p_yr.add_argument("--scan-limit", type=int, default=20000, help="Maximum Stage 1 rows to scan for ranking")
    p_yr.add_argument("--write", action="store_true", help="Write accepted refined strokes back to corpus_stage1")
    p_yr.add_argument("--fit-bin", default=None)
    p_yr.add_argument("--work-size", type=int, default=128)
    p_yr.add_argument("--passes", type=int, default=4)
    p_yr.add_argument("--run-dir", default=None)
    p_yr.add_argument("--lake-dir", default=None, help="Parquet-native lake dir (default: <db_dir>/lake)")
    p_yr.add_argument("--stage-store", choices=["auto", "sqlite", "parquet"], default="auto")
    p_yr.add_argument("--repair-agent", action="store_true", help="Use Stage 1 Stroke Repair Critic to propose constrained yanshi actions and review candidates")
    p_yr.add_argument("--agent-rounds", type=int, default=2, help="Bounded agent refine rounds per glyph")
    p_yr.add_argument("--quiet", action="store_true")
    p_yr.add_argument("--out", default=None)
    p_yr.set_defaults(func=_cmd_corpus)

    p_mig = corpus_sub.add_parser(
        "migrate-stage-tables",
        help="Migrate bulk SQLite stage tables (Stage0/1/2, morphology, Stage3 banks) to Parquet-native lake storage",
    )
    p_mig.add_argument("--db", default=None)
    p_mig.add_argument("--lake-dir", default=None, help="Lake output dir (default: <db_dir>/lake)")
    p_mig.add_argument("--tables", default=None, help="Comma-separated table subset (default: all stage tables)")
    p_mig.add_argument("--keep-sqlite", action="store_true", help="Keep migrated tables in SQLite (rollback copy; no drop/VACUUM)")
    p_mig.add_argument("--no-vacuum", action="store_true", help="Skip SQLite VACUUM after dropping tables")
    p_mig.add_argument("--no-reuse-legacy", action="store_true", help="Always re-export from SQLite instead of reusing fresh legacy Parquet")
    p_mig.add_argument("--no-verify", action="store_true", help="Skip row-count verification before dropping SQLite tables")
    p_mig.add_argument("--batch-size", type=int, default=5000)
    p_mig.add_argument("--verify-only", action="store_true", help="Only verify an existing migration")
    p_mig.add_argument("--out", default=None)
    p_mig.set_defaults(func=_cmd_corpus)

    p_lake = corpus_sub.add_parser(
        "lake-export",
        aliases=["lake-sync"],
        help="Export SQLite tables to Parquet and build persistent DuckDB views",
    )
    p_lake.add_argument("--db", default=None)
    p_lake.add_argument("--lake-dir", default=None, help="Lake output dir (default: <db_dir>/lake)")
    p_lake.add_argument("--tables", default=None, help="Comma-separated table subset (default: all Mogu tables)")
    p_lake.add_argument("--engine", choices=["auto", "duckdb", "pyarrow"], default="auto")
    p_lake.add_argument("--no-overwrite", action="store_true", help="Reuse existing Parquet files when present")
    p_lake.add_argument("--incremental", action="store_true", help="Re-export only tables whose source signature changed")
    p_lake.add_argument("--quiet", action="store_true")
    p_lake.add_argument("--out", default=None)
    p_lake.set_defaults(func=_cmd_corpus)

    p_ls = corpus_sub.add_parser("lake-stats", help="Show Parquet+DuckDB lake freshness and row/byte statistics")
    p_ls.add_argument("--db", default=None)
    p_ls.add_argument("--lake-dir", default=None)
    p_ls.add_argument("--check-fresh", action="store_true", help="Compare lake manifest against current SQLite size/mtime")
    p_ls.add_argument("--out", default=None)
    p_ls.set_defaults(func=_cmd_corpus)

    p_lc = corpus_sub.add_parser(
        "lake-compact",
        help="Merge base + append-only parts of native Parquet stage tables into one compacted base",
    )
    p_lc.add_argument("--db", default=None)
    p_lc.add_argument("--lake-dir", default=None, help="Lake dir (default: <db_dir>/lake)")
    p_lc.add_argument("--tables", default=None, help="Comma-separated native tables (default: all native tables)")
    p_lc.add_argument("--out", default=None)
    p_lc.set_defaults(func=_cmd_corpus)

    p_lq = corpus_sub.add_parser("lake-query", help="Run read-only SQL against the DuckDB/Parquet analytics lake")
    p_lq.add_argument("--db", default=None)
    p_lq.add_argument("--lake-dir", default=None)
    p_lq.add_argument("--sql", required=True)
    p_lq.add_argument("--limit", type=int, default=100)
    p_lq.add_argument("--out", default=None)
    p_lq.set_defaults(func=_cmd_corpus)

    p_s2s = corpus_sub.add_parser("stage2-summary", help="Print Stage 2 coverage and statistics summary")
    p_s2s.add_argument("--db", default=None)
    p_s2s.add_argument("--lake-dir", default=None)
    p_s2s.add_argument("--stage-store", choices=["auto", "sqlite", "parquet"], default="auto")
    p_s2s.add_argument("--out", default=None)
    p_s2s.set_defaults(func=_cmd_corpus)

    p_s3s = corpus_sub.add_parser("stage3-summary", help="Print Stage 3 coverage and statistics summary")
    p_s3s.add_argument("--db", default=None)
    p_s3s.add_argument("--lake-dir", default=None)
    p_s3s.add_argument("--stage-store", choices=["auto", "sqlite", "parquet"], default="auto")
    p_s3s.add_argument("--out", default=None)
    p_s3s.set_defaults(func=_cmd_corpus)

    p_mo = corpus_sub.add_parser("morphology", help="Stage 2B: expert-dimension morphology extraction (stroke action/topology, page layout, ink tone)")
    p_mo.add_argument("--cache-dir", default=None, help="External original-image cache dir (default: ~/.cache/mogu_corpus_images)")
    p_mo.add_argument("--datasets", default=None, help="Comma-separated dataset_id filter")
    p_mo.add_argument("--workers", type=int, default=2)
    p_mo.add_argument("--limit", type=int, default=None, help="Limit number of source pages (debug only)")
    p_mo.add_argument("--resume", action="store_true", help="Skip sources whose Stage 2 ok rows are already in corpus_morphology")
    p_mo.add_argument("--quiet", action="store_true")
    p_mo.add_argument("--out", default=None)
    p_mo.add_argument("--db", default=None)
    p_mo.add_argument("--lake-dir", default=None)
    p_mo.add_argument("--stage-store", choices=["auto", "sqlite", "parquet"], default="auto")
    p_mo.set_defaults(func=_cmd_corpus)

    p_ms = corpus_sub.add_parser("morphology-summary", help="Print morphology coverage/status summary")
    p_ms.add_argument("--db", default=None)
    p_ms.add_argument("--lake-dir", default=None)
    p_ms.add_argument("--stage-store", choices=["auto", "sqlite", "parquet"], default="auto")
    p_ms.add_argument("--out", default=None)
    p_ms.set_defaults(func=_cmd_corpus)

    p_cache = sub.add_parser("cache", help="Cache maintenance utilities")
    cache_sub = p_cache.add_subparsers(dest="cache_cmd", required=True)
    p_cgc = cache_sub.add_parser("gc", help="Garbage-collect outline and idempotency caches")
    p_cgc.add_argument("--max-outline-files", type=int, default=10000)
    p_cgc.add_argument("--max-outline-days", type=float, default=30.0)
    p_cgc.add_argument("--max-idempotency-entries", type=int, default=5000)
    p_cgc.add_argument("--max-idempotency-days", type=float, default=30.0)
    p_cgc.set_defaults(func=_cmd_cache)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
