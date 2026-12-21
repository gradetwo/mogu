"""Command-line interface for the Mogu Calligraphy Asset Platform (python -m mogu.cli)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from mogu.benchmark.golden import run_golden_benchmark
from mogu.benchmark.metrics import compute_pipeline_diagnostics
from mogu.compose.request_builder import build_style_fit_request
from mogu.config import load_config
from mogu.font.builder import build_ttf_font
from mogu.font.coverage import analyze_ttf_coverage
from mogu.font.render import render_font_qa_sheets
from mogu.ingest.curator import consume_crop_manifest
from mogu.ingest.fit_ingest import ingest_fit_run
from mogu.ir.migrate import migrate_l0_chassis
from mogu.ir.validate import validate_ir
from mogu.ir.canonical import canonical_script
from mogu.stats.category import audit_category_skeleton, build_category_skeleton
from mogu.stats.master_style import build_master_style_pack
from mogu.store.blobs import BlobStore
from mogu.store.repository import Repository
from mogu.vision.provider import create_vlm_provider
from mogu.vision.queue import HumanReviewQueue
from mogu.vision.roles.curator import run_vision_curator
from mogu.vision.roles.font_qa import run_font_qa


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _open_repo(cfg) -> Repository:
    cfg.ensure_dirs()
    return Repository(cfg.paths.db_path, cfg.paths.os_v2)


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
    _print_json({"status": "ok", "out": str(out_path), "char_count": len(manifest.get("chars", []))})
    return 0


def _cmd_fit_ingest(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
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


def _cmd_stats(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.stats_cmd == "build-category":
        repo = _open_repo(cfg)
        try:
            res = build_category_skeleton(
                cfg,
                repo,
                script=args.script,
                full_charset=args.full_charset,
                version=args.out_version or "2.0.0",
            )
            _print_json(res)
            return 0
        finally:
            repo.close()

    if args.stats_cmd == "build-style":
        repo = _open_repo(cfg)
        try:
            res = build_master_style_pack(
                cfg,
                repo,
                master_id=args.master,
                version=args.out_version or "2.0.0",
            )
            _print_json(res)
            return 0
        finally:
            repo.close()

    if args.stats_cmd == "refresh":
        repo = _open_repo(cfg)
        try:
            scripts = [s.strip() for s in args.scripts.split(",") if s.strip()]
            results = {}
            for sc in scripts:
                results[sc] = build_category_skeleton(cfg, repo, script=sc, full_charset=args.full_charset)
            _print_json({"status": "refreshed", "since": args.since, "scripts": results})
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
                f"- Total entries: **{report.get('n_entries', 0)}**",
                f"- Passed degeneracy check: **{report.get('passed', False)}**",
                f"- Failures: `{report.get('failures', [])}`",
                "",
                "## Details",
                "```json",
                json.dumps(report, ensure_ascii=False, indent=2),
                "```",
            ]
            out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        _print_json(report)
        return 0 if report.get("passed") else 2

    return 1


def _cmd_compose(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    cfg.ensure_dirs()
    chars = list(args.chars)
    out_dir = Path(args.out_dir) if args.out_dir else (cfg.paths.runs / f"compose_{args.master}")
    out_dir.mkdir(parents=True, exist_ok=True)
    requests_out = []
    for ch in chars:
        req = build_style_fit_request(
            cfg,
            master_id=args.master,
            char=ch,
            script=args.script,
            num_candidates=args.candidates,
            allow_imitation=args.allow_imitation,
        )
        req_file = out_dir / f"style_fit_{ord(ch):04X}.json"
        req_file.write_text(json.dumps(req, ensure_ascii=False, indent=2), encoding="utf-8")
        requests_out.append({"char": ch, "request_path": str(req_file), "request_sha256": req["request_sha256"]})
    _print_json({"master": args.master, "script": args.script, "requests": requests_out})
    return 0


def _cmd_font(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.font_cmd == "build":
        repo = _open_repo(cfg)
        try:
            glyph_rows = repo.query_glyphs(master_id=args.master, accepted=True)
            glyph_irs = [repo.load_ir(r) for r in glyph_rows]
            if not glyph_irs:
                _print_json({"status": "no_accepted_glyphs", "master": args.master})
                return 2
            res = build_ttf_font(
                cfg,
                master_id=args.master,
                glyph_irs=glyph_irs,
                weight=args.weight,
            )
            repo.create_font_build(
                build_id=res.build_id,
                master_id=args.master,
                weight=args.weight,
                version=cfg.yanshi.version,
                charset=args.charset,
                glyph_count=res.compiled_count,
                ttf_path=str(res.ttf_path),
                ttf_sha256=res.ttf_sha256,
                manifest_path=str(res.manifest_path),
            )
            _print_json(
                {
                    "build_id": res.build_id,
                    "ttf_path": str(res.ttf_path),
                    "manifest_path": str(res.manifest_path),
                    "compiled_count": res.compiled_count,
                    "failed_count": len(res.failed_glyphs),
                    "gb2312_covered": res.coverage["gb2312_covered"],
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
        sheets = render_font_qa_sheets(ttf_path, build_dir / "qa_sheets")
        coverage = analyze_ttf_coverage(ttf_path)
        if args.render_only:
            _print_json({"build_id": args.build_id, "sheets": sheets, "coverage": coverage})
            return 0
        provider = create_vlm_provider(cfg.vision, role="font_qa", cache_dir=cfg.vision.cache_dir)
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
        _print_json(verdict)
        return 0 if verdict.get("verdict") == "pass" else 2

    return 1


def _cmd_review(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    queue = HumanReviewQueue(cfg.paths.review_queue_path)
    if args.review_cmd == "list":
        _print_json(queue.list_items(status=None if args.all else "pending"))
        return 0
    if args.review_cmd == "apply":
        repo = _open_repo(cfg)
        try:
            updated = queue.apply_human_verdict(args.item, verdict=args.verdict, note=args.note or "", repo=repo)
            _print_json(updated)
            return 0
        finally:
            repo.close()
    return 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.suite == "golden":
        golden_path = Path(args.path) if args.path else (cfg.paths.os_v2 / "calibration" / "golden.jsonl")
        _print_json(run_golden_benchmark(golden_path, min_agreement=cfg.gates.calibration_min_agreement))
        return 0
    repo = _open_repo(cfg)
    try:
        _print_json({"suite": args.suite, "diagnostics": compute_pipeline_diagnostics(repo)})
        return 0
    finally:
        repo.close()


def _cmd_validate(args: argparse.Namespace) -> int:
    if args.path:
        doc = json.loads(Path(args.path).read_text(encoding="utf-8"))
        validate_ir(doc)
        _print_json({"status": "valid", "path": args.path})
        return 0
    if args.root:
        root = Path(args.root)
        valid = 0
        invalid = 0
        errors: list[dict[str, str]] = []
        for p in sorted(root.rglob("*.json")):
            try:
                validate_ir(json.loads(p.read_text(encoding="utf-8")))
                valid += 1
            except Exception as exc:  # noqa: BLE001
                invalid += 1
                errors.append({"path": str(p), "error": str(exc)})
        _print_json({"root": str(root), "valid": valid, "invalid": invalid, "errors": errors[:50]})
        return 0 if invalid == 0 else 2
    print("Specify either --path or --root", file=sys.stderr)
    return 2


def _cmd_pipeline(args: argparse.Namespace) -> int:
    _print_json(
        {
            "pipeline": args.pipe_cmd,
            "status": "ready",
            "note": "Use orchestrator JobStateMachine with configured yanshi-fit and VLM provider for full production execution.",
        }
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mogu", description="Mogu Calligraphy Asset Platform v2 CLI")
    parser.add_argument("--config", default=None, help="Path to mogu.toml")
    sub = parser.add_subparsers(dest="cmd", required=True)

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

    p_fit = sub.add_parser("fit", help="Fitting ingestion operations")
    fit_sub = p_fit.add_subparsers(dest="fit_cmd", required=True)
    p_fit_ing = fit_sub.add_parser("ingest")
    p_fit_ing.add_argument("--run-dir", required=True)
    p_fit_ing.add_argument("--master", required=True)
    p_fit_ing.add_argument("--work", required=True)
    p_fit_ing.add_argument("--grade", default="authentic")
    p_fit_ing.set_defaults(func=_cmd_fit_ingest)

    p_stats = sub.add_parser("stats", help="L1/L2 statistical asset building & audit")
    stats_sub = p_stats.add_subparsers(dest="stats_cmd", required=True)
    p_sb = stats_sub.add_parser("build-category")
    p_sb.add_argument("--script", required=True)
    p_sb.add_argument("--full-charset", action="store_true")
    p_sb.add_argument("--out-version", default=None)
    p_sb.set_defaults(func=_cmd_stats)

    p_ss = stats_sub.add_parser("build-style")
    p_ss.add_argument("--master", required=True)
    p_ss.add_argument("--out-version", default=None)
    p_ss.set_defaults(func=_cmd_stats)

    p_sr = stats_sub.add_parser("refresh")
    p_sr.add_argument("--since", default="")
    p_sr.add_argument("--scripts", default="kai,running,clerical,seal,cursive")
    p_sr.add_argument("--full-charset", action="store_true")
    p_sr.set_defaults(func=_cmd_stats)

    p_sa = stats_sub.add_parser("audit")
    p_sa.add_argument("--script", required=True)
    p_sa.add_argument("--out", default=None)
    p_sa.set_defaults(func=_cmd_stats)

    p_comp = sub.add_parser("compose", help="Unseen character style_fit request generation")
    comp_sub = p_comp.add_subparsers(dest="comp_cmd", required=True)
    p_cu = comp_sub.add_parser("unseen")
    p_cu.add_argument("--master", required=True)
    p_cu.add_argument("--chars", required=True)
    p_cu.add_argument("--script", default="kai")
    p_cu.add_argument("--candidates", type=int, default=3)
    p_cu.add_argument("--allow-imitation", action="store_true")
    p_cu.add_argument("--out-dir", default=None)
    p_cu.set_defaults(func=_cmd_compose)

    p_font = sub.add_parser("font", help="Font compilation & QA")
    font_sub = p_font.add_subparsers(dest="font_cmd", required=True)
    p_fb = font_sub.add_parser("build")
    p_fb.add_argument("--master", required=True)
    p_fb.add_argument("--charset", default="gb2312")
    p_fb.add_argument("--weight", default="Regular")
    p_fb.set_defaults(func=_cmd_font)

    p_fq = font_sub.add_parser("qa")
    p_fq.add_argument("--build-id", required=True)
    p_fq.add_argument("--render-only", action="store_true")
    p_fq.set_defaults(func=_cmd_font)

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

    p_pipe = sub.add_parser("pipeline", help="Unified pipeline entrypoints")
    pipe_sub = p_pipe.add_subparsers(dest="pipe_cmd", required=True)
    for name in ("plate", "unseen", "font"):
        sp = pipe_sub.add_parser(name)
        sp.add_argument("--master", default="")
        sp.add_argument("--plate", default="")
        sp.add_argument("--charset", default="gb2312")
        sp.set_defaults(func=_cmd_pipeline)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
