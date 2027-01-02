"""Production orchestrator pipelines: plate ingestion/critic/refine, unseen compose/rank, and font build/QA."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import logging
import multiprocessing
import os
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from mogu.compose.candidates import (
    CandidateRecord,
    collect_and_deduplicate_candidates,
    compute_dhash,
    dhash_similarity,
    pixel_similarity,
)
from mogu.compose.constraints import build_agent_constraints
from mogu.compose.request_builder import _load_style_pack, build_style_fit_request, load_skeleton_index
from mogu.config import MoguConfig
from mogu.font.builder import build_ttf_font, glyph_ir_is_better
from mogu.font.coverage import analyze_ttf_coverage, detect_near_duplicate_glyphs
from mogu.font.chisel import (
    apply_chisel_physics_to_glyph_ir,
    decarve_glyph_ir,
    resolve_chisel_profile,
    resolve_decarve_profile,
)
from mogu.font.outlines import glyph_ir_to_stroke_polygons
from mogu.font.recording import glyph_ir_to_ink_recording, save_ink_recording
from mogu.font.render import export_bare_transparent_png, render_font_qa_sheets
from mogu.ingest.curator import consume_crop_manifest
from mogu.ingest.fit_ingest import ingest_fit_run
from mogu.ir.canonical import atomic_write_json, canonical_script, canonical_sha256, make_glyph_id, sha256_file
from mogu.ir.validate import validate_ir
from mogu.orchestrator.cache import IdempotencyCache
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
from mogu.vision.roles.style_critic import (
    run_batch_style_auditor,
    run_style_critic,
    translate_style_adjustment_to_request,
)


logger = logging.getLogger(__name__)


def _export_ink_artifacts(
    build_dir: Path,
    manifest_path: Path,
    glyph_irs: list[dict[str, Any]],
    sheets: dict[str, Any],
    *,
    sample_limit: int = 24,
    export_recordings: bool = True,
    export_bare_ink: bool = True,
    chisel: Any = None,
    decarve: Any = None,
) -> dict[str, Any]:
    """Wire Hanmo-compatible ink recordings and bare transparent QA ink exports into font releases."""
    out: dict[str, Any] = {"ink_recordings": None, "bare_transparent_exports": []}
    if export_recordings:
        best: dict[str, dict[str, Any]] = {}
        for ir in glyph_irs:
            ch = str(ir.get("char") or "")
            if len(ch) != 1:
                continue
            cur = best.get(ch)
            if cur is None or glyph_ir_is_better(ir, cur):
                best[ch] = ir
        all_chars = sorted(best)
        if all_chars:
            n = max(1, min(int(sample_limit), len(all_chars)))
            if len(all_chars) <= n:
                sampled = all_chars
            else:
                idxs = sorted({int(round(i * (len(all_chars) - 1) / max(1, n - 1))) for i in range(n)})
                sampled = [all_chars[i] for i in idxs]
            rec_dir = build_dir / "ink_recordings"
            rec_dir.mkdir(parents=True, exist_ok=True)
            index_rows: list[dict[str, Any]] = []
            for ch in sampled:
                try:
                    rec_ir = best[ch]
                    if chisel is not None:
                        rec_ir = apply_chisel_physics_to_glyph_ir(rec_ir, chisel)
                    if decarve is not None:
                        rec_ir = decarve_glyph_ir(rec_ir, decarve)
                    rec = glyph_ir_to_ink_recording(rec_ir, canvas_size=512.0, jitter_seed=ord(ch))
                    rec_path = rec_dir / f"u{ord(ch):04x}.recording.json"
                    save_ink_recording(rec_path, rec)
                    strokes = rec.get("strokes") or []
                    index_rows.append({
                        "char": ch,
                        "path": str(rec_path.relative_to(build_dir)),
                        "stroke_count": len(strokes),
                        "sample_count": int(sum(int(s.get("count") or 0) for s in strokes)),
                        "brush_size": rec.get("brushSize"),
                    })
                except Exception as exc:  # noqa: BLE001 - export is additive
                    index_rows.append({"char": ch, "error": f"{type(exc).__name__}: {exc}"[:160]})
            idx_path = rec_dir / "index.json"
            atomic_write_json(idx_path, {
                "schema_version": "mogu-ink-recording-index/1.0",
                "canvas_size": 512.0,
                "count": len(index_rows),
                "items": index_rows,
            })
            out["ink_recordings"] = {
                "dir": str(rec_dir.relative_to(build_dir)),
                "index": str(idx_path.relative_to(build_dir)),
                "count": len(index_rows),
            }
    if export_bare_ink:
        bare_dir = build_dir / "qa_sheets" / "bare_transparent"
        src_paths: list[str] = []
        for key in ("multisize_path", "vertical_path"):
            if sheets.get(key):
                src_paths.append(str(sheets[key]))
        src_paths.extend(str(p) for p in (sheets.get("overview_paths") or [])[:2])
        seen: set[str] = set()
        for src in src_paths:
            if src in seen or not Path(src).exists():
                continue
            seen.add(src)
            try:
                dst = bare_dir / f"{Path(src).stem}.bare.png"
                export_bare_transparent_png(src, dst)
                out["bare_transparent_exports"].append(str(dst.relative_to(build_dir)))
            except Exception:  # noqa: BLE001 - additive export
                continue
    if out["ink_recordings"] is not None or out["bare_transparent_exports"]:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if out["ink_recordings"] is not None:
                manifest["ink_recordings"] = out["ink_recordings"]
            if out["bare_transparent_exports"]:
                manifest["bare_transparent_exports"] = out["bare_transparent_exports"]
            atomic_write_json(manifest_path, manifest)
        except Exception:  # noqa: BLE001
            pass
    return out


def _render_ir_preview(ir_doc: dict[str, Any], out_path: Path, size: int = 512) -> Path:
    """Deterministically render a GlyphIR to a clean white-background PNG for visual QA."""
    polys = glyph_ir_to_stroke_polygons(ir_doc)
    img = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    s = size / 1000.0
    for poly in polys:
        if len(poly) >= 3:
            pts = [(p[0] * s, p[1] * s) for p in poly]
            draw.polygon(pts, fill=(18, 18, 18))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def _extract_crop_box(ir_doc: dict[str, Any]) -> dict[str, Any] | None:
    src = ir_doc.get("source") or {}
    sc = src.get("source_crop") or {}
    if isinstance(sc, dict):
        if all(k in sc for k in ("x", "y", "w", "h")):
            return sc
        cb = sc.get("crop_box")
        if isinstance(cb, dict) and all(k in cb for k in ("x", "y", "w", "h")):
            return cb
        bbox = sc.get("bbox_px")
        if isinstance(bbox, list) and len(bbox) == 4:
            return {"x": bbox[0], "y": bbox[1], "w": bbox[2], "h": bbox[3]}
    return None


def _build_yanshi_glyph_dir_map(out_dir: Path) -> dict[str, Path]:
    """Map glyph_id -> out_dir/glyphs/{idx:03d} for real yanshi --out-dir layout."""
    g_root = out_dir / "glyphs"
    if not g_root.exists():
        return {}
    mapping: dict[str, Path] = {}
    for ir_name in ("plate_ir.json", "ir.json"):
        ir_p = out_dir / ir_name
        if ir_p.exists():
            try:
                doc = json.loads(ir_p.read_text(encoding="utf-8"))
                for i, g in enumerate(doc.get("glyphs") or []):
                    gid = str(g.get("glyph_id") or "")
                    g_dir = g_root / f"{i:03d}"
                    if gid and g_dir.exists():
                        mapping[gid] = g_dir
            except Exception:  # noqa: BLE001
                pass
            break
    return mapping


def _find_glyph_images(
    out_dir: Path, glyph_id: str, char: str
) -> tuple[Path | None, Path | None]:
    """Locate target and render PNGs for a glyph by exact glyph_id (never DB enumeration index)."""
    safe_gid = glyph_id.replace("/", "__")

    # 1. Curator-crops index.json keyed by exact glyph_id
    idx_file = out_dir / "crops" / "index.json"
    if idx_file.exists():
        try:
            idx_map = json.loads(idx_file.read_text(encoding="utf-8"))
            entry = idx_map.get(glyph_id)
            if isinstance(entry, dict):
                tp = Path(entry["target"]) if entry.get("target") else None
                rp = Path(entry["render"]) if entry.get("render") else None
                tp = tp if (tp is not None and tp.exists()) else None
                rp = rp if (rp is not None and rp.exists()) else None
                if tp is not None or rp is not None:
                    return tp, rp
        except Exception:  # noqa: BLE001
            pass

    # 2. Curator-crops safe_gid files
    c_t = out_dir / "crops" / f"{safe_gid}_target.png"
    c_r = out_dir / "crops" / f"{safe_gid}_render.png"
    if c_t.exists() and c_r.exists():
        return c_t, c_r
    if c_t.exists():
        return c_t, None

    # 3. Real yanshi --out-dir glyphs/NNN/{target,render}.png keyed by plate_ir glyph_id
    g_map = _build_yanshi_glyph_dir_map(out_dir)
    if glyph_id in g_map:
        g_dir = g_map[glyph_id]
        yt, yr = g_dir / "target.png", g_dir / "render.png"
        if yt.exists() and yr.exists():
            return yt, yr
        if yr.exists():
            return (yt if yt.exists() else None), yr

    # 4. Flat / single-glyph standard filenames
    candidates = [
        (out_dir / f"{safe_gid}_target.png", out_dir / f"{safe_gid}_render.png"),
        (out_dir / f"{glyph_id}_target.png", out_dir / f"{glyph_id}_render.png"),
        (out_dir / "target.png", out_dir / "render.png"),
        (out_dir / "target_1024.png", out_dir / "render_1024.png"),
        (out_dir / f"{char}_target.png", out_dir / f"{char}_render.png"),
    ]
    for t_path, r_path in candidates:
        if t_path.exists() and r_path.exists():
            return t_path, r_path
    return None, None


def _find_fit_state(
    run_dir: Path,
    glyph_id: str,
    *,
    state_glyph_id: str | None = None,
) -> tuple[Path | None, str | None]:
    """Locate a glyph's fit_state.bin and the raw glyph_id yanshi uses inside that state.

    Supports Curator merged crops index, crop-level legacy names, yanshi's root-level
    ``out_dir/fit_state.bin`` (written by both fit-plate and refine), and per-glyph dirs.
    """
    safe_gid = glyph_id.replace("/", "__")
    crops_dir = run_dir / "crops"
    idx_file = crops_dir / "index.json"
    if idx_file.exists():
        try:
            idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
            entry = idx_data.get(glyph_id) if isinstance(idx_data, dict) else None
            if isinstance(entry, dict) and entry.get("fit_state"):
                p = Path(entry["fit_state"])
                if p.exists():
                    sid = str(entry.get("state_glyph_id") or entry.get("yanshi_glyph_id") or state_glyph_id or glyph_id)
                    return p, sid
        except Exception:  # noqa: BLE001
            pass
    direct = crops_dir / f"{safe_gid}_fit_state.bin"
    if direct.exists():
        return direct, state_glyph_id or glyph_id

    raw_gid: str | None = state_glyph_id
    legacy_state: Path | None = None
    char = glyph_id.split("/")[2] if len(glyph_id.split("/")) >= 3 else None
    for ir_name in ("plate_ir.json", "ir.json"):
        ir_p = run_dir / ir_name
        if not ir_p.exists():
            continue
        try:
            doc = json.loads(ir_p.read_text(encoding="utf-8"))
            glyphs = doc.get("glyphs") or []
            chosen_idx: int | None = None
            for i, g in enumerate(glyphs):
                g_raw = str(g.get("glyph_id") or "")
                if g_raw == glyph_id or (raw_gid and g_raw == raw_gid):
                    chosen_idx = i
                    raw_gid = raw_gid or g_raw
                    break
            if chosen_idx is None and state_glyph_id:
                for i, g in enumerate(glyphs):
                    if str(g.get("glyph_id") or "") == state_glyph_id:
                        chosen_idx = i
                        raw_gid = state_glyph_id
                        break
            if chosen_idx is None and char:
                for i, g in enumerate(glyphs):
                    if str(g.get("char") or "") == char:
                        chosen_idx = i
                        raw_gid = raw_gid or str(g.get("glyph_id") or "")
                        break
            if chosen_idx is None and len(glyphs) == 1:
                chosen_idx = 0
                raw_gid = raw_gid or str(glyphs[0].get("glyph_id") or "")
            if chosen_idx is not None:
                cand = run_dir / "glyphs" / f"{chosen_idx:03d}" / "fit_state.bin"
                if cand.exists():
                    legacy_state = cand
        except Exception:  # noqa: BLE001
            pass
        break

    root_state = run_dir / "fit_state.bin"
    if root_state.exists():
        return root_state, raw_gid or glyph_id
    if legacy_state is not None and legacy_state.exists():
        return legacy_state, raw_gid or glyph_id
    return None, raw_gid or state_glyph_id or glyph_id


def _ensure_glyph_evidence_images(
    out_dir: Path,
    glyph_id: str,
    ir_doc: dict[str, Any],
    plate_image: Path | None,
    evidence_cache_dir: Path,
    *,
    plate_img_obj: Image.Image | None = None,
    reuse_target_path: Path | None = None,
) -> tuple[Path | None, Path | None, str]:
    """Find yanshi-emitted target/render PNGs, or synthesize fallback from plate crop + IR.

    Returns `(target_path, render_path, render_source)` where `render_source` is
    `"yanshi"` or `"mogu_polygon_preview"`.
    """
    ch = str(ir_doc.get("char") or "")
    t_path, r_path = _find_glyph_images(out_dir, glyph_id, ch)
    render_source = "yanshi" if r_path is not None else "mogu_polygon_preview"
    if t_path is not None and r_path is not None:
        return t_path, r_path, render_source

    evidence_cache_dir.mkdir(parents=True, exist_ok=True)
    if t_path is None and reuse_target_path is not None and reuse_target_path.exists():
        t_path = reuse_target_path
    if t_path is None and (plate_img_obj is not None or (plate_image is not None and plate_image.exists())):
        cb = _extract_crop_box(ir_doc)
        if cb is not None:
            img = plate_img_obj if plate_img_obj is not None else Image.open(plate_image).convert("RGB")  # type: ignore[arg-type]
            iw, ih = img.size
            x0 = max(0, int(round(float(cb["x"]))))
            y0 = max(0, int(round(float(cb["y"]))))
            x1 = min(iw, max(x0 + 4, x0 + int(round(float(cb["w"])))))
            y1 = min(ih, max(y0 + 4, y0 + int(round(float(cb["h"])))))
            t_path = evidence_cache_dir / "auto_target.png"
            img.crop((x0, y0, x1, y1)).save(t_path)

    if r_path is None and ir_doc.get("strokes"):
        r_path = _render_ir_preview(ir_doc, evidence_cache_dir / "auto_render.png")
        render_source = "mogu_polygon_preview"

    if t_path is not None and r_path is not None:
        return t_path, r_path, render_source
    return None, None, render_source


def _normalize_residual_report(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize yanshi ResidualReport so `max_hotspot_residual` is always populated from `hotspots[].score`."""
    doc = dict(raw)
    existing = float(doc.get("max_hotspot_residual", 0.0) or 0.0)
    if existing <= 0.0 and isinstance(doc.get("hotspots"), list):
        scores = [
            float(h.get("score", 0.0))
            for h in doc["hotspots"]
            if isinstance(h, dict) and h.get("score") is not None
        ]
        if scores:
            doc["max_hotspot_residual"] = round(max(scores), 4)
    return doc


def _index_residual_reports(out_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[int, dict[str, Any]], dict[str, Any] | None]:
    """Index all yanshi-fit residual JSON files once per output directory by glyph_id and index."""
    by_gid: dict[str, dict[str, Any]] = {}
    by_idx: dict[int, dict[str, Any]] = {}
    fallback_single: dict[str, Any] | None = None
    search_dirs = [d for d in (out_dir / "residuals", out_dir) if d.exists()]
    residual_files: list[Path] = []
    for sdir in search_dirs:
        residual_files.extend(sorted(sdir.glob("*residual*.json")))
    glyphs_dir = out_dir / "glyphs"
    if glyphs_dir.exists():
        residual_files.extend(sorted(glyphs_dir.glob("*/residual*.json")))
    for p in residual_files:
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(raw, dict):
            continue
        norm = _normalize_residual_report(raw)
        gid = str(norm.get("glyph_id") or "")
        if gid:
            by_gid[gid] = norm
        name = p.name
        if name.startswith("glyph_") and name.endswith("_residual.json"):
            middle = name[len("glyph_") : -len("_residual.json")]
            if middle.isdigit():
                by_idx[int(middle)] = norm
        elif p.parent.parent.name == "glyphs" and p.parent.parent.parent == out_dir and p.parent.name.isdigit():
            by_idx[int(p.parent.name)] = norm
        if fallback_single is None:
            fallback_single = norm
    return by_gid, by_idx, fallback_single


def _lookup_residual_summary(
    index_tuple: tuple[dict[str, dict[str, Any]], dict[int, dict[str, Any]], dict[str, Any] | None],
    glyph_id: str,
    idx: int,
    *,
    single_glyph: bool = False,
) -> dict[str, Any] | None:
    by_gid, by_idx, fallback_single = index_tuple
    if glyph_id in by_gid:
        return by_gid[glyph_id]
    # Only fall back to numeric index when there are no glyph_id-keyed entries (legacy/single-glyph runs)
    if not by_gid and idx in by_idx:
        return by_idx[idx]
    if single_glyph and not by_gid:
        return fallback_single
    return None


def _discover_unseen_candidates(out_dir: Path, char: str) -> tuple[list[CandidateRecord], list[CandidateRecord]]:
    """Collect and deduplicate style-fit candidates (supports yanshi@next PlateIR, subdirs, and flat cand_*)."""
    # 1. yanshi@next real output: single ir.json / plate_ir.json with glyphs[] + glyphs/NNN/render.png
    from mogu.ir.plate_adapter import is_plate_ir, split_plate_ir_to_glyph_irs
    from mogu.compose.candidates import canonicalize_candidate_ir, extract_energy_fields

    for plate_name in ("ir.json", "plate_ir.json"):
        plate_p = out_dir / plate_name
        if plate_p.exists():
            try:
                raw_plate = json.loads(plate_p.read_text(encoding="utf-8"))
                if is_plate_ir(raw_plate) and raw_plate.get("glyphs"):
                    raw_glyphs = raw_plate.get("glyphs") or []
                    canonical_glyphs = split_plate_ir_to_glyph_irs(raw_plate)
                    split_dir = out_dir / "_split_candidates"
                    split_dir.mkdir(parents=True, exist_ok=True)
                    plate_records: list[CandidateRecord] = []
                    for i, (raw_g, can_g) in enumerate(zip(raw_glyphs, canonical_glyphs)):
                        ir_out = split_dir / f"cand_{i + 1:03d}_ir.json"
                        ir_out.write_text(json.dumps(can_g, ensure_ascii=False, indent=2), encoding="utf-8")
                        png_cand = out_dir / "glyphs" / f"{i:03d}" / "render.png"
                        if not png_cand.exists():
                            png_cand = split_dir / f"cand_{i + 1:03d}.png"
                            _render_ir_preview(can_g, png_cand)
                        sc_meta = raw_g.get("style_candidate") if isinstance(raw_g.get("style_candidate"), dict) else {}
                        energy_val, breakdown = extract_energy_fields(sc_meta)
                        for src_key in ("energy_breakdown", "breakdown"):
                            raw_bd = sc_meta.get(src_key)
                            if isinstance(raw_bd, dict):
                                for bk, bv in raw_bd.items():
                                    if isinstance(bv, (int, float)):
                                        breakdown.setdefault(str(bk), float(bv))
                        plate_records.append(
                            CandidateRecord(
                                candidate_id=f"{char}_c{i + 1}",
                                ir_path=ir_out,
                                render_path=png_cand,
                                energy=energy_val,
                                dhash=compute_dhash(png_cand),
                                energy_breakdown=breakdown,
                            )
                        )
                    plate_records.sort(key=lambda r: (r.energy, r.candidate_id))
                    kept_p: list[CandidateRecord] = []
                    dups_p: list[CandidateRecord] = []
                    for rec in plate_records:
                        dup_of: str | None = None
                        for existing in kept_p:
                            if (
                                dhash_similarity(rec.dhash, existing.dhash) >= 0.98
                                and pixel_similarity(rec.render_path, existing.render_path) >= 0.98
                            ):
                                dup_of = existing.candidate_id
                                break
                        if dup_of is not None:
                            rec.duplicate_of = dup_of
                            dups_p.append(rec)
                        else:
                            kept_p.append(rec)
                    if kept_p or dups_p:
                        return kept_p, dups_p
            except Exception:  # noqa: BLE001
                pass

    kept, dups = collect_and_deduplicate_candidates(out_dir, char=char)
    if kept or dups:
        return kept, dups

    raw_records: list[CandidateRecord] = []
    ir_files = sorted(out_dir.glob("cand_*_ir.json"))
    if not ir_files:
        excluded = {"style_fit_request.json", "manifest.json", "energy.json", "evidence.json"}
        ir_files = [p for p in sorted(out_dir.glob("cand_*.json")) if p.name not in excluded]
    for idx, ir_file in enumerate(ir_files):
        stem = ir_file.stem.replace("_ir", "")
        png_file = out_dir / f"{stem}.png"
        if not png_file.exists():
            png_file = out_dir / f"{stem}_render.png"
        if not png_file.exists():
            continue
        energy_val = 0.0
        breakdown: dict[str, float] = {}
        e_file = out_dir / f"{stem}_energy.json"
        if e_file.exists():
            try:
                meta = json.loads(e_file.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                meta = {}
            energy_val, breakdown = extract_energy_fields(meta)
        ir_file = canonicalize_candidate_ir(ir_file, out_dir=out_dir, cand_id=f"{stem}_{idx}", char=char)
        raw_records.append(
            CandidateRecord(
                candidate_id=f"{char}_c{idx + 1}",
                ir_path=ir_file,
                render_path=png_file,
                energy=energy_val,
                dhash=compute_dhash(png_file),
                energy_breakdown=breakdown,
            )
        )

    raw_records.sort(key=lambda r: (r.energy, r.candidate_id))
    kept_flat: list[CandidateRecord] = []
    dups_flat: list[CandidateRecord] = []
    for rec in raw_records:
        dup_of: str | None = None
        for existing in kept_flat:
            if (
                dhash_similarity(rec.dhash, existing.dhash) >= 0.98
                and pixel_similarity(rec.render_path, existing.render_path) >= 0.98
            ):
                dup_of = existing.candidate_id
                break
        if dup_of is not None:
            rec.duplicate_of = dup_of
            dups_flat.append(rec)
        else:
            kept_flat.append(rec)
    return kept_flat, dups_flat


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
    use_curator_crops: bool = False,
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
        atomic_write_json(manifest_path, manifest)

        # 2. Initial fit-plate
        sm.transition("fit_queued", payload={"glyph_count": len(manifest.get("chars") or manifest.get("glyphs") or [])})
        sm.transition("fitting", payload={"round": 1})
        existing_rows = repo.query_glyphs(master_id=master_id)
        existing_glyph_ids = {str(r["glyph_id"]) for r in existing_rows}
        fit_res = fit_runner.fit_plate(
            manifest,
            run_dir / "round_1",
            plate_image=plate_image,
            script=script,
            master=master_id,
            use_curator_crops=use_curator_crops,
            work_id=work_id,
            existing_glyph_ids=existing_glyph_ids,
        )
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
            enqueue_topology_failures=False,
        )

        # 3b. Escalate any glyphs that failed validation/ingest instead of silently dropping them.
        verdicts: list[dict[str, Any]] = []
        escalated_glyphs: list[str] = []
        for failed in ingest_summary.get("failed_glyphs", []) or []:
            fgid = str(failed.get("glyph_id") or f"{master_id}/{work_id}/{failed.get('char', '?')}/ingest_failed")
            if fgid not in escalated_glyphs:
                escalated_glyphs.append(fgid)
            item_type = str(failed.get("reason_code") or "fit_ingest_failure")
            meta = {
                "item_type": item_type,
                "run_id": run_id,
                "error": failed.get("error"),
                "needs_refit": bool(failed.get("needs_refit", item_type == "topology_validation_failed")),
            }
            if failed.get("expected_strokes") is not None:
                meta["expected_strokes"] = failed.get("expected_strokes")
            if failed.get("actual_strokes") is not None:
                meta["actual_strokes"] = failed.get("actual_strokes")
            queue.enqueue(
                glyph_id=fgid,
                reason=f"fit_ingest_failed:{failed.get('error', 'unknown')}",
                evidence_paths=[str(fit_res.out_dir)],
                agent_verdict_id=None,
                metadata=meta,
            )

        # 4. FitCritic <-> Refine loop on ingested glyphs (NEVER auto-accept if critic/evidence is missing!)
        critic = critic_provider
        if critic is None and cfg.vision.model_fit_critic:
            critic = create_vlm_provider(
                cfg.vision, role="fit_critic", cache_dir=cfg.vision.cache_dir, raw_log_dir=run_dir / "vlm_raw"
            )

        sm.transition("critic_reviewing", payload={"ingested": ingest_summary["ingested"]})
        ingested_ids = list(ingest_summary.get("ingested", []))
        ingested_set = set(ingested_ids)
        all_master_rows = repo.query_glyphs(master_id=master_id)
        glyph_rows = [r for r in all_master_rows if r["glyph_id"] in ingested_set] if ingested_set else []

        if critic is None:
            for row in glyph_rows:
                gid = row["glyph_id"]
                escalated_glyphs.append(gid)
                queue.enqueue(
                    glyph_id=gid,
                    reason="vision_critic_not_configured",
                    evidence_paths=[str(fit_res.out_dir)],
                    agent_verdict_id=None,
                    metadata={"item_type": "fit_critic_missing_provider", "run_id": run_id},
                )
        else:
            plate_img_cached = Image.open(plate_image).convert("RGB") if plate_image.exists() else None
            plate_sha256 = sha256_file(plate_image) if plate_image.exists() else None
            initial_res_index = _index_residual_reports(fit_res.out_dir)

            # Prepare Round-1 evidence & metadata on main thread (SQLite-safe)
            prepared_glyphs: list[dict[str, Any]] = []
            for g_idx, row in enumerate(glyph_rows):
                gid = row["glyph_id"]
                safe_gid = gid.replace("/", "_")
                ir_doc = repo.load_ir(row)
                orig_crop_box = _extract_crop_box(ir_doc)
                t_path, r_path, render_src = _ensure_glyph_evidence_images(
                    fit_res.out_dir,
                    gid,
                    ir_doc,
                    plate_image,
                    run_dir / "evidence_cache" / safe_gid / "r1",
                    plate_img_obj=plate_img_cached,
                )
                prepared_glyphs.append(
                    {
                        "g_idx": g_idx,
                        "row": row,
                        "gid": gid,
                        "safe_gid": safe_gid,
                        "ir_doc": ir_doc,
                        "orig_crop_box": orig_crop_box,
                        "t_path": t_path,
                        "r_path": r_path,
                        "render_source": render_src,
                        "res_summary": _lookup_residual_summary(
                            initial_res_index, gid, g_idx, single_glyph=(len(glyph_rows) == 1)
                        ),
                    }
                )

            # Escalate any skipped invalid curator crops to human_queue
            for bad_crop in (fit_res.skipped_invalid_crops or []):
                bad_id = f"{master_id}/{work_id}/{bad_crop.get('char', '?')}/invalid_crop_{bad_crop.get('index', 0)}"
                escalated_glyphs.append(bad_id)
                queue.enqueue(
                    glyph_id=bad_id,
                    reason=f"invalid_curator_crop:{bad_crop.get('reason', 'unknown')}",
                    evidence_paths=[str(plate_image)],
                    agent_verdict_id=None,
                    metadata={"item_type": "curator_invalid_crop", "crop_box": bad_crop.get("crop_box"), "run_id": run_id},
                )

            # Execute Round-1 FitCritic concurrently up to max_vlm_concurrency (isolated per-glyph error handling)
            r1_results: dict[str, tuple[dict[str, Any], Any, dict[str, Any]]] = {}
            r1_errors: dict[str, str] = {}
            ready_items = [item for item in prepared_glyphs if item["t_path"] is not None and item["r_path"] is not None]
            max_workers = max(1, int(cfg.vision.max_vlm_concurrency))
            if max_workers > 1 and len(ready_items) > 1:
                def _run_r1(item: dict[str, Any]) -> tuple[str, tuple[dict[str, Any], Any, dict[str, Any]] | None, str | None]:
                    try:
                        res_t = run_fit_critic(
                            critic,
                            glyph_id=item["gid"],
                            ir_doc=item["ir_doc"],
                            target_path=item["t_path"],
                            render_path=item["r_path"],
                            out_dir=run_dir / "critic" / item["safe_gid"] / "r1",
                            gates=cfg.gates,
                            round_num=1,
                            residual_summary=item["res_summary"],
                            prev_overall=None,
                        )
                        return item["gid"], res_t, None
                    except Exception as exc:  # noqa: BLE001
                        return item["gid"], None, str(exc)

                with ThreadPoolExecutor(max_workers=min(max_workers, len(ready_items))) as pool:
                    for gid_done, r1_tuple, err_msg in pool.map(_run_r1, ready_items):
                        if err_msg is not None or r1_tuple is None:
                            r1_errors[gid_done] = err_msg or "unknown_critic_error"
                        else:
                            r1_results[gid_done] = r1_tuple

            for item in prepared_glyphs:
                g_idx = item["g_idx"]
                row = item["row"]
                gid = item["gid"]
                safe_gid = item["safe_gid"]
                ir_doc = item["ir_doc"]
                orig_crop_box = item["orig_crop_box"]
                t_path = item["t_path"]
                r_path = item["r_path"]
                if t_path is None or r_path is None:
                    escalated_glyphs.append(gid)
                    queue.enqueue(
                        glyph_id=gid,
                        reason="missing_evidence_images",
                        evidence_paths=[str(fit_res.out_dir)],
                        agent_verdict_id=None,
                        metadata={"item_type": "fit_critic_missing_evidence", "run_id": run_id},
                    )
                    continue

                if gid in r1_errors:
                    escalated_glyphs.append(gid)
                    queue.enqueue(
                        glyph_id=gid,
                        reason=f"fit_critic_error:{r1_errors[gid]}",
                        evidence_paths=[str(run_dir / "critic" / safe_gid)],
                        agent_verdict_id=None,
                        metadata={"item_type": "fit_critic_runtime_error", "run_id": run_id},
                    )
                    continue

                current_out = fit_res.out_dir
                current_res_index = initial_res_index
                current_render_source = item["render_source"]
                current_state_gid: str | None = None
                passed = False
                prev_overall = None
                for r_num in range(1, rounds_limit + 1):
                    if r_num == 1 and gid in r1_results:
                        v, decision, _panel_info = r1_results[gid]
                    else:
                        res_summary = _lookup_residual_summary(
                            current_res_index, gid, g_idx, single_glyph=(r_num > 1 or len(glyph_rows) == 1)
                        )
                        try:
                            v, decision, _panel_info = run_fit_critic(
                                critic,
                                glyph_id=gid,
                                ir_doc=ir_doc,
                                target_path=t_path,
                                render_path=r_path,
                                out_dir=run_dir / "critic" / safe_gid / f"r{r_num}",
                                gates=cfg.gates,
                                round_num=r_num,
                                residual_summary=res_summary,
                                prev_overall=prev_overall,
                            )
                        except Exception as critic_exc:  # noqa: BLE001
                            repo.mark_accepted(gid, False, agent_review=None)
                            repo.record_event(run_id, gid, "fit_critic_runtime_error", {"round": r_num, "error": str(critic_exc)})
                            queue.enqueue(
                                glyph_id=gid,
                                reason=f"fit_critic_runtime_error_r{r_num}: {critic_exc}",
                                evidence_paths=[str(run_dir / "critic" / safe_gid / f"r{r_num}")],
                                agent_verdict_id=None,
                                metadata={"item_type": "fit_critic_runtime_error", "round": r_num},
                            )
                            break
                    v.setdefault("inputs", {})["render_source"] = current_render_source
                    prev_overall = float((v.get("scores") or {}).get("overall", 0.0))
                    verdicts.append(v)
                    repo.set_verdict(v, evidence_dir=str(run_dir / "critic" / safe_gid / f"r{r_num}"))
                    if decision.action == "pass":
                        repo.mark_accepted(gid, True, agent_review=v)
                        passed = True
                        break
                    if decision.action in ("revise", "re_review") and r_num < rounds_limit:
                        sm.transition("revise", payload={"glyph_id": gid, "round": r_num})
                        sm.transition("refining", payload={"glyph_id": gid, "round": r_num + 1})
                        wm_path = run_dir / f"refine_{safe_gid}_r{r_num + 1}" / "weight_map.png"
                        constraints, _needs_rev = build_agent_constraints(
                            v,
                            ir_doc,
                            wm_path,
                        )
                        ref_cb = _extract_crop_box(ir_doc) or orig_crop_box
                        fs_path, state_gid = _find_fit_state(
                            current_out, gid, state_glyph_id=current_state_gid
                        )
                        ref_res = fit_runner.refine(
                            constraints,
                            run_dir / f"refine_{safe_gid}_r{r_num + 1}",
                            plate_image=plate_image,
                            char=row["char"],
                            script=row["script"],
                            master=master_id,
                            crop_box=ref_cb,
                            ir_doc=ir_doc,
                            fit_state_path=fs_path,
                            weight_map_path=wm_path if wm_path.exists() else None,
                            state_glyph_id=state_gid,
                        )
                        current_out = ref_res.out_dir
                        current_state_gid = ref_res.state_glyph_id or state_gid
                        current_res_index = _index_residual_reports(current_out)
                        refine_ingest = ingest_fit_run(
                            cfg,
                            repo,
                            blobs,
                            run_dir=current_out,
                            master_id=master_id,
                            work_id=work_id,
                            provenance_grade=provenance_grade,
                            allow_update=True,
                            target_glyph_id=gid,
                            source_glyph_id=state_gid,
                            roi_origin=ref_res.roi_origin,
                            original_crop_box=ref_res.original_crop_box or ref_cb,
                            plate_id_override=plate_id,
                            original_image_sha256=plate_sha256,
                            fit_round=r_num + 1,
                        )
                        for failed in refine_ingest.get("failed_glyphs", []) or []:
                            fgid = gid
                            if fgid not in escalated_glyphs:
                                escalated_glyphs.append(fgid)
                            queue.enqueue(
                                glyph_id=fgid,
                                reason=f"refine_ingest_failed:{failed.get('error', 'unknown')}",
                                evidence_paths=[str(current_out)],
                                agent_verdict_id=None,
                                metadata={"item_type": "refine_ingest_failure", "run_id": run_id, "round": r_num + 1},
                            )
                        if not refine_ingest.get("ingested"):
                            break
                        # Reload exact glyph_id row so next round reviews the newly refined IR
                        exact_rows = [r for r in repo.query_glyphs(master_id=master_id, char=row["char"]) if r["glyph_id"] == gid]
                        if exact_rows:
                            ir_doc = repo.load_ir(exact_rows[0])
                        same_cb = (_extract_crop_box(ir_doc) == orig_crop_box)
                        new_t, new_r, new_r_src = _ensure_glyph_evidence_images(
                            current_out,
                            gid,
                            ir_doc,
                            plate_image,
                            run_dir / "evidence_cache" / safe_gid / f"r{r_num + 1}",
                            plate_img_obj=plate_img_cached,
                            reuse_target_path=t_path if same_cb else None,
                        )
                        if new_t and new_r:
                            t_path, r_path, current_render_source = new_t, new_r, new_r_src
                        sm.transition("critic_reviewing", payload={"glyph_id": gid, "round": r_num + 1})
                        continue
                    break

                if not passed:
                    escalated_glyphs.append(gid)
                    queue.enqueue(
                        glyph_id=gid,
                        reason=f"Did not pass FitCritic within {rounds_limit} rounds",
                        evidence_paths=[str(run_dir / "critic" / safe_gid)],
                        agent_verdict_id=verdicts[-1]["verdict_id"] if verdicts else None,
                        metadata={"item_type": "fit_critic_escalation", "run_id": run_id},
                    )

        final_state = "human_queue" if (escalated_glyphs or not glyph_rows) else "accepted"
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


def _localize_style_audit_offenders(
    verdict: dict[str, Any],
    accepted_glyph_ids: list[str],
    gid_to_char: dict[str, str],
) -> list[str]:
    """Map batch StyleAuditor defect entries back to specific accepted glyph IDs."""
    offenders: set[str] = set()
    for defect in verdict.get("defects") or []:
        if not isinstance(defect, dict):
            continue
        for gid_ref in defect.get("affected_glyph_ids") or []:
            if gid_ref in accepted_glyph_ids:
                offenders.add(str(gid_ref))
        for ch_ref in defect.get("affected_chars") or []:
            ch_text = str(ch_ref)
            for gid, gch in gid_to_char.items():
                if gid in accepted_glyph_ids and gch and (gch in ch_text or ch_text == gch):
                    offenders.add(gid)
    return [gid for gid in accepted_glyph_ids if gid in offenders]



def evaluate_three_tier_funnel(
    candidates_by_char: dict[str, list[CandidateRecord]],
    *,
    batch_auditor_provider: VLMProvider | None = None,
    reference_paths: list[Path] | None = None,
    out_dir: Path | None = None,
    master_id: str = "",
    script: str = "kai",
    max_energy_tier1: float = 0.28,
    allow_unverified_fast_pass: bool = False,
) -> dict[str, Any]:
    """Stage 5 Three-Tier Funnel:
    - Tier 1: Zero-cost deterministic geometry gate (topology ok + low style energy) -> fast-pass to Tier 2.
    - Tier 2: 4x4 grid batch VLM audit (`run_batch_style_auditor`) -> unflagged chars accepted, flagged -> Tier 3.
    - Tier 3: Remaining hard/flagged chars routed to single-char BlindRank + StyleCritic loop.
    """
    tier1_fast: list[tuple[str, CandidateRecord]] = []
    tier3_queue: list[str] = []
    for ch, cands in candidates_by_char.items():
        if not cands:
            tier3_queue.append(ch)
            continue
        best = min(cands, key=lambda c: float(c.energy_total if c.energy_total is not None else 9.9))
        e_val = float(best.energy_total if best.energy_total is not None else 9.9)
        if best.topology_ok and e_val <= max_energy_tier1:
            tier1_fast.append((ch, best))
        else:
            tier3_queue.append(ch)

    tier2_accepted: list[tuple[str, CandidateRecord]] = []
    if batch_auditor_provider is not None and tier1_fast:
        for start in range(0, len(tier1_fast), 16):
            batch = tier1_fast[start : start + 16]
            items = [(ch, rec.render_path) for ch, rec in batch if rec.render_path is not None]
            if not items:
                tier3_queue.extend(ch for ch, _ in batch)
                continue
            b_dir = (out_dir / f"tier2_batch_{start // 16:03d}") if out_dir else Path("tier2_batch")
            audit_res = run_batch_style_auditor(
                batch_auditor_provider,
                master_id=master_id,
                script=script,
                glyph_items=items,
                reference_paths=list(reference_paths or []),
                out_dir=b_dir,
            )
            flagged = set(audit_res.get("flagged_chars") or [])
            for ch, rec in batch:
                if ch in flagged:
                    tier3_queue.append(ch)
                else:
                    tier2_accepted.append((ch, rec))
    elif allow_unverified_fast_pass:
        tier2_accepted = list(tier1_fast)
    else:
        # Fail-closed: never silently auto-accept Tier 1 candidates without a Tier 2 auditor.
        tier3_queue.extend(ch for ch, _ in tier1_fast)

    return {
        "tier1_fast_count": len(tier1_fast),
        "tier2_accepted": tier2_accepted,
        "tier3_chars": tier3_queue,
    }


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
    allow_unverified_style_audit: bool = False,
    max_style_retry_rounds: int = 2,
) -> dict[str, Any]:
    """Full unseen character pipeline: StyleFitRequest -> style-fit -> Dedup -> BlindRank -> Persist -> StyleAuditor.

    When StyleAuditor rejects a batch (or localized defect glyphs), offending characters are
    automatically regenerated with a fresh seed / perturbed style_strength and re-audited for up to
    ``max_style_retry_rounds`` extra rounds. Only characters that still fail after the retry budget
    are escalated to the human review queue.
    """
    cfg.ensure_dirs()
    run_id = f"unseen_{master_id}_{uuid.uuid4().hex[:8]}"
    run_dir = cfg.paths.runs / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    sm = JobStateMachine(repo, kind="unseen", run_id=run_id)
    queue = HumanReviewQueue(cfg.paths.review_queue_path)
    fit_runner = runner or YanshiFitRunner(cfg.yanshi)
    retry_budget = max(0, min(int(max_style_retry_rounds), 5))
    strength_cycle = [0.5, 0.85, 0.25, 1.20, 0.65, 1.0]

    # Resolve authentic reference images (never self-compare against newly generated candidates!)
    refs = list(reference_paths or [])
    if not refs:
        auth_rows = repo.query_glyphs(master_id=master_id, accepted=True)
        auth_ref_dir = run_dir / "authentic_refs"
        ref_count = 0
        for a_row in auth_rows:
            if a_row.get("provenance_grade") not in ("authentic", "tracing_copy"):
                continue
            a_ir = repo.load_ir(a_row)
            if a_ir.get("strokes"):
                ref_count += 1
                refs.append(_render_ir_preview(a_ir, auth_ref_dir / f"ref_{ref_count}.png"))
                if ref_count >= 4:
                    break

    results_by_char: dict[str, dict[str, Any]] = {}
    persisted_glyph_ids: list[str] = []
    accepted_glyph_ids: list[str] = []
    escalated: list[str] = []
    gid_to_char: dict[str, str] = {}
    char_to_gid: dict[str, str] = {}
    attempt_count_by_char: dict[str, int] = {ch: 0 for ch in chars}
    last_verdict_by_char: dict[str, str | None] = {}
    audit_verdict: dict[str, Any] | None = None
    audit_blocked = False

    try:
        sm.transition("composed", payload={"master_id": master_id, "char_count": len(chars)})
        sm.transition("style_fit_queued", payload={"chars": "".join(chars)})

        skeleton_index, skeleton_ver = load_skeleton_index(cfg, script)
        style_pack_doc = _load_style_pack(cfg, master_id)
        idem_cache = IdempotencyCache(cfg.paths.runs / "_idempotency_cache" / "style_fit")
        cache_data_root = cfg.paths.runs / "_idempotency_cache" / "style_fit_data"
        cache_install_lock = threading.Lock()

        def _prepare_unseen_char(
            ch: str, attempt_idx: int
        ) -> tuple[str, dict[str, Any], Path, list[CandidateRecord], int]:
            retry_seed = 2026 + attempt_idx * 104729
            retry_strength = strength_cycle[attempt_idx % len(strength_cycle)]
            req = build_style_fit_request(
                cfg,
                master_id=master_id,
                char=ch,
                script=script,
                num_candidates=num_candidates,
                allow_imitation=allow_imitation,
                skeleton_index=skeleton_index,
                skeleton_version_override=skeleton_ver,
                style_pack_doc=style_pack_doc,
                seed=retry_seed,
                style_strength=retry_strength,
            )
            char_dir = run_dir / f"attempt{attempt_idx}" / f"u{ord(ch):04X}"
            cache_key = canonical_sha256({
                "stage": "unseen_style_fit",
                "request": req,
                "fit_bin": cfg.yanshi.fit_bin,
                "jobs": cfg.yanshi.jobs,
                "attempt": attempt_idx,
            })
            cached = idem_cache.get(cache_key)
            cached_out = Path(str(cached.get("out_dir", ""))) if isinstance(cached, dict) else None
            if cached_out is not None and cached_out.is_dir():
                sf_out = cached_out
            else:
                fit_res = fit_runner.style_fit(req, char_dir)
                cache_data_root.mkdir(parents=True, exist_ok=True)
                tmp_out = cache_data_root / f"{cache_key}.tmp.{uuid.uuid4().hex[:8]}"
                if tmp_out.exists():
                    shutil.rmtree(tmp_out)
                shutil.copytree(fit_res.out_dir, tmp_out)
                dest_out = cache_data_root / cache_key
                with cache_install_lock:
                    if dest_out.is_dir():
                        shutil.rmtree(tmp_out, ignore_errors=True)
                    else:
                        if dest_out.exists():
                            dest_out.unlink()
                        try:
                            tmp_out.replace(dest_out)
                        except OSError:
                            if dest_out.is_dir():
                                shutil.rmtree(tmp_out, ignore_errors=True)
                            else:
                                raise
                idem_cache.put(cache_key, {
                    "out_dir": str(dest_out),
                    "request_sha256": req.get("request_sha256") if isinstance(req, dict) else None,
                    "char": ch,
                    "attempt": attempt_idx,
                })
                sf_out = dest_out
            kept_cands, dup_cands = _discover_unseen_candidates(sf_out, ch)
            return (ch, req, char_dir, kept_cands, len(dup_cands))

        def _safe_prepare_unseen_char(
            ch: str, attempt_idx: int
        ) -> tuple[str, dict[str, Any] | None, Path, list[CandidateRecord], int, str | None]:
            try:
                ch_, req_, cdir_, kept_, dup_ = _prepare_unseen_char(ch, attempt_idx)
                return ch_, req_, cdir_, kept_, dup_, None
            except Exception as exc:  # noqa: BLE001
                logger.warning("style fit failed for unseen char %s (attempt %s): %s", ch, attempt_idx, exc)
                return ch, None, run_dir / f"attempt{attempt_idx}" / f"u{ord(ch):04X}", [], 0, str(exc)

        def _enqueue_escalation(
            ch: str, reason: str, char_dir: Path, verdict_id: str | None, item_type: str, extra: dict[str, Any] | None = None
        ) -> None:
            if ch not in escalated:
                escalated.append(ch)
            meta = {"item_type": item_type, "run_id": run_id, "char": ch, "retry_rounds": attempt_count_by_char.get(ch, 0)}
            if extra:
                meta.update(extra)
            queue.enqueue(
                glyph_id=f"unseen:{master_id}:{ch}",
                reason=reason,
                evidence_paths=[str(char_dir)],
                agent_verdict_id=verdict_id,
                metadata=meta,
            )

        pending_chars: list[str] = [ch for ch in dict.fromkeys(chars)]
        final_accepted_chars: set[str] = set()

        for attempt_idx in range(retry_budget + 1):
            if not pending_chars:
                break
            if attempt_idx > 0:
                sm.transition("style_fit_queued", payload={"attempt": attempt_idx, "chars": "".join(pending_chars)})

            for ch in pending_chars:
                attempt_count_by_char[ch] = attempt_count_by_char.get(ch, 0) + 1

            max_unseen_workers = min(max(1, int(cfg.yanshi.jobs)), max(1, len(pending_chars)))
            if max_unseen_workers > 1 and len(pending_chars) > 1:
                with ThreadPoolExecutor(max_workers=max_unseen_workers) as pool:
                    per_char_cands = list(
                        pool.map(lambda c: _safe_prepare_unseen_char(c, attempt_idx), pending_chars)
                    )
            else:
                per_char_cands = [_safe_prepare_unseen_char(ch, attempt_idx) for ch in pending_chars]

            sm.transition("candidates_ready", payload={"attempt": attempt_idx, "chars": len(pending_chars)})
            sm.transition("blind_ranking", payload={"attempt": attempt_idx, "master_id": master_id})

            retry_next: list[str] = []
            non_retryable_chars: set[str] = set()
            retry_reasons: dict[str, tuple[str, Path, str | None, str, dict[str, Any] | None]] = {}
            attempt_accepted: list[dict[str, Any]] = []
            attempt_gids: list[str] = []
            attempt_gid_to_char: dict[str, str] = {}
            attempt_renders: list[Path] = []
            attempt_chars: list[str] = []
            batch_error_escalation: tuple[str, Path, str | None] | None = None

            br_eligible: list[tuple[str, dict[str, Any], Path, list[CandidateRecord], int]] = []
            for ch, req, char_dir, cand_records, dup_count, prep_error in per_char_cands:
                if req is None:
                    retry_next.append(ch)
                    retry_reasons[ch] = (
                        f"style_fit_failed:{prep_error or 'unknown'}", char_dir, None,
                        "style_fit_runtime_error", {"error": prep_error},
                    )
                    last_verdict_by_char[ch] = None
                elif not cand_records:
                    retry_next.append(ch)
                    retry_reasons[ch] = (
                        "no_valid_style_fit_candidates", char_dir, None, "blind_rank_no_candidates", None
                    )
                    last_verdict_by_char[ch] = None
                elif blind_rank_provider is None and not cfg.vision.model_blind_rank:
                    # Missing BlindRank provider is a permanent config error; escalate immediately without retrying.
                    non_retryable_chars.add(ch)
                    _enqueue_escalation(ch, "blind_rank_provider_not_configured", char_dir, None, "blind_rank_missing_provider")
                    last_verdict_by_char[ch] = None
                else:
                    br_eligible.append((ch, req, char_dir, cand_records, dup_count))

            if br_eligible:
                br_prov = blind_rank_provider or create_vlm_provider(
                    cfg.vision, role="blind_rank", cache_dir=cfg.vision.cache_dir, raw_log_dir=run_dir / "vlm_raw"
                )

                def _run_br_item(
                    item: tuple[str, dict[str, Any], Path, list[CandidateRecord], int],
                ) -> tuple[str, dict[str, Any], Path, list[CandidateRecord], int, dict[str, Any] | None, str | None, str | None]:
                    ch_, req_, cdir_, cands_, dup_ = item
                    try:
                        v_, win_id_, _ = run_blind_rank(
                            br_prov,
                            char=ch_,
                            script=script,
                            master_id=master_id,
                            candidates=cands_,
                            reference_paths=refs,
                            out_dir=cdir_ / "blind_rank",
                            swap_test=True,
                        )
                        return ch_, req_, cdir_, cands_, dup_, v_, win_id_, None
                    except Exception as br_exc:  # noqa: BLE001
                        logger.warning("BlindRank failed for unseen char %s (attempt %s): %s", ch_, attempt_idx, br_exc)
                        return ch_, req_, cdir_, cands_, dup_, None, None, str(br_exc)

                max_br_workers = min(max(1, int(cfg.vision.max_vlm_concurrency)), len(br_eligible))
                if max_br_workers > 1 and len(br_eligible) > 1:
                    with ThreadPoolExecutor(max_workers=max_br_workers) as br_pool:
                        br_results = list(br_pool.map(_run_br_item, br_eligible))
                else:
                    br_results = [_run_br_item(item) for item in br_eligible]

                for ch, req, char_dir, cand_records, dup_count, v, winner_id, br_error in br_results:
                    verdict_id: str | None = None
                    persisted_gid: str | None = None
                    if v is None:
                        retry_next.append(ch)
                        retry_reasons[ch] = (
                            f"blind_rank_failed:{br_error or 'unknown'}",
                            char_dir / "blind_rank", None, "blind_rank_runtime_error", {"error": br_error},
                        )
                    else:
                        verdict_id = v["verdict_id"]
                        repo.set_verdict(v, evidence_dir=str(char_dir / "blind_rank"))
                        win_rec = next((c for c in cand_records if c.candidate_id == winner_id), None) if winner_id else None
                        if win_rec:
                            try:
                                win_ir = json.loads(win_rec.ir_path.read_text(encoding="utf-8"))
                                win_ir["char"] = ch
                                win_ir["script"] = canonical_script(win_ir.get("script") or script)
                                if ch in char_to_gid:
                                    persisted_gid = char_to_gid[ch]
                                else:
                                    existing_unseen = [
                                        r
                                        for r in repo.query_glyphs(master_id=master_id, char=ch)
                                        if r.get("work_id") == "unseen_synth"
                                    ]
                                    persisted_gid = make_glyph_id(master_id, "unseen_synth", ch, len(existing_unseen))
                                    char_to_gid[ch] = persisted_gid
                                win_ir["glyph_id"] = persisted_gid
                                prov = win_ir.setdefault("provenance", {})
                                prov["master_id"] = master_id
                                prov["work_id"] = "unseen_synth"
                                prov["provenance_grade"] = "synthetic"
                                prov.setdefault("license", cfg.fonts.license)
                                prov["style_audit_retry_round"] = attempt_idx
                                qual = win_ir.setdefault("quality", {})
                                qual["accepted"] = True
                                qual["agent_review"] = v
                                validate_ir(win_ir)
                                safe_name = persisted_gid.replace("/", "__") + ".json"
                                dest_path = cfg.paths.glyphs_dir / master_id / "unseen_synth" / safe_name
                                repo.insert_glyph(win_ir, dest_path, fit_run_id=run_id)
                                repo.mark_accepted(persisted_gid, True, agent_review=v)
                                if persisted_gid not in persisted_glyph_ids:
                                    persisted_glyph_ids.append(persisted_gid)
                                gid_to_char[persisted_gid] = ch
                                attempt_accepted.append({
                                    "char": ch, "gid": persisted_gid, "render": win_rec.render_path,
                                    "verdict_id": verdict_id, "char_dir": char_dir, "candidates": len(cand_records), "dup": dup_count,
                                })
                                attempt_gids.append(persisted_gid)
                                attempt_gid_to_char[persisted_gid] = ch
                                attempt_renders.append(win_rec.render_path)
                                attempt_chars.append(ch)
                            except Exception as persist_exc:  # noqa: BLE001
                                persisted_gid = None
                                retry_next.append(ch)
                                retry_reasons[ch] = (
                                    f"candidate_persist_failed:{persist_exc}", char_dir, verdict_id,
                                    "unseen_persist_failure", {"error": str(persist_exc)},
                                )
                        else:
                            retry_next.append(ch)
                            retry_reasons[ch] = (
                                "BlindRank did not select a passing candidate",
                                char_dir / "blind_rank", verdict_id, "blind_rank_escalation", None,
                            )

                    last_verdict_by_char[ch] = verdict_id
                    if persisted_gid is not None:
                        results_by_char[ch] = {
                            "char": ch,
                            "request_sha256": req.get("request_sha256") if isinstance(req, dict) else None,
                            "candidate_count": len(cand_records),
                            "deduplicated_count": dup_count,
                            "winner_id": winner_id,
                            "persisted_glyph_id": persisted_gid,
                            "verdict_id": verdict_id,
                            "retry_round": attempt_idx,
                        }

            # --- StyleAuditor gate for accepted candidates in this attempt ---
            audit_pass_chars: list[str] = []
            if attempt_accepted:
                sa_missing = style_auditor_provider is None and not cfg.vision.model_style_auditor
                if sa_missing and not allow_unverified_style_audit:
                    audit_blocked = True
                    for gid in attempt_gids:
                        repo.mark_accepted(gid, False, agent_review=None)
                        repo.record_event(run_id, gid, "style_audit_missing_provider", {"reason": "style_auditor_not_configured"})
                        retry_reasons[gid_to_char.get(gid, gid)] = (
                            "style_auditor_not_configured", run_dir, None, "style_audit_missing_provider", None
                        )
                    batch_error_escalation = ("style_auditor_not_configured", run_dir, None)
                elif not refs:
                    audit_blocked = True
                    for gid in attempt_gids:
                        repo.mark_accepted(gid, False, agent_review=None)
                        repo.record_event(run_id, gid, "style_audit_missing_refs", {"reason": "no_authentic_references_for_style_audit"})
                        retry_reasons[gid_to_char.get(gid, gid)] = (
                            "no_authentic_references_for_style_audit", run_dir, None, "style_audit_missing_refs", None
                        )
                    batch_error_escalation = ("no_authentic_references_for_style_audit", run_dir, None)
                else:
                    sa_prov = style_auditor_provider or create_vlm_provider(
                        cfg.vision, role="style_auditor", cache_dir=cfg.vision.cache_dir, raw_log_dir=run_dir / "vlm_raw"
                    )
                    audit_out_dir = run_dir / f"style_audit_attempt{attempt_idx}"
                    audit_verdict = run_style_auditor(
                        sa_prov,
                        master_id=master_id,
                        script=script,
                        sample_paths=attempt_renders,
                        reference_paths=refs,
                        factual_stats={"accepted_count": len(attempt_renders), "total_requested": len(chars), "attempt": attempt_idx},
                        out_dir=audit_out_dir,
                    )
                    repo.set_verdict(audit_verdict, evidence_dir=str(audit_out_dir))
                    verdict_ok = str(audit_verdict.get("verdict", "")).lower() == "pass"
                    if verdict_ok:
                        audit_blocked = False
                        for item in attempt_accepted:
                            ch = item["char"]
                            final_accepted_chars.add(ch)
                            if item["gid"] not in accepted_glyph_ids:
                                accepted_glyph_ids.append(item["gid"])
                            audit_pass_chars.append(ch)
                    else:
                        audit_blocked = True
                        localized = _localize_style_audit_offenders(
                            audit_verdict, attempt_gids, attempt_gid_to_char
                        )
                        if localized and len(localized) < len(attempt_gids):
                            kept_gids = [gid for gid in attempt_gids if gid not in localized]
                            for item in attempt_accepted:
                                if item["gid"] in kept_gids:
                                    final_accepted_chars.add(item["char"])
                                    if item["gid"] not in accepted_glyph_ids:
                                        accepted_glyph_ids.append(item["gid"])
                                    audit_pass_chars.append(item["char"])
                            for gid in localized:
                                ch_bad = attempt_gid_to_char.get(gid, gid)
                                repo.mark_accepted(gid, False, agent_review=audit_verdict)
                                repo.record_event(run_id, gid, "style_audit_localized_reject", {"verdict_id": audit_verdict.get("verdict_id"), "attempt": attempt_idx})
                                retry_reasons[ch_bad] = (
                                    f"StyleAuditor localized rejection: verdict={audit_verdict.get('verdict')}",
                                    audit_out_dir, audit_verdict.get("verdict_id"), "style_audit_localized_rejection", None,
                                )
                                if ch_bad not in retry_next:
                                    retry_next.append(ch_bad)
                        else:
                            # Batch rejection: roll back all synthetic candidates from this attempt and retry them.
                            for gid in attempt_gids:
                                ch_bad = attempt_gid_to_char.get(gid, gid)
                                repo.mark_accepted(gid, False, agent_review=audit_verdict)
                                retry_reasons[ch_bad] = (
                                    f"StyleAuditor blocked batch: verdict={audit_verdict.get('verdict')}",
                                    audit_out_dir, audit_verdict.get("verdict_id"), "style_audit_rejection", None,
                                )
                                if ch_bad not in retry_next:
                                    retry_next.append(ch_bad)
                        # Update result records with audit outcome for this attempt.
                        for item in attempt_accepted:
                            rec = results_by_char.get(item["char"])
                            if rec is not None:
                                rec["style_audit_verdict_id"] = audit_verdict.get("verdict_id")
                                rec["accepted_after_audit"] = item["char"] in audit_pass_chars

            # Characters that failed before audit also join the next regeneration round.
            for ch in per_char_cands:
                ch_name = ch[0]
                if ch_name in retry_next or ch_name in audit_pass_chars or ch_name in non_retryable_chars:
                    continue
                if ch_name in results_by_char and ch_name in attempt_chars and ch_name not in audit_pass_chars:
                    # Was accepted but audit rejected without explicit list (should be in retry_next already)
                    retry_next.append(ch_name)
                elif ch_name not in results_by_char and ch_name not in retry_next:
                    # Failed before persistence (prep/blindrank) but no reason recorded: retry generically.
                    retry_reasons.setdefault(ch_name, ("unseen_attempt_failed", run_dir, last_verdict_by_char.get(ch_name), "unseen_attempt_failed", None))
                    retry_next.append(ch_name)

            if batch_error_escalation is not None:
                # Missing provider/reference config cannot be fixed by retrying generation.
                reason, ev_dir, vid = batch_error_escalation
                for ch in pending_chars:
                    if ch in non_retryable_chars:
                        # Already escalated individually (e.g. missing BlindRank provider); avoid duplicate queue items.
                        continue
                    _enqueue_escalation(ch, reason, ev_dir, vid, "style_audit_missing_provider" if "provider" in reason else "style_audit_missing_refs")
                    if ch in char_to_gid:
                        repo.mark_accepted(char_to_gid[ch], False, agent_review=None)
                pending_chars = []
                break

            # Deduplicate while preserving order and excluding chars already finally accepted.
            retry_next = [c for c in dict.fromkeys(retry_next) if c not in final_accepted_chars]
            if not retry_next:
                pending_chars = []
                break
            if attempt_idx >= retry_budget:
                # Retry budget exhausted: enqueue each character with its last failure reason.
                for ch in retry_next:
                    reason, ev_dir, vid, item_type, extra = retry_reasons.get(
                        ch, ("unseen_retry_budget_exhausted", run_dir, None, "unseen_retry_exhausted", None)
                    )
                    _enqueue_escalation(ch, reason, ev_dir, vid, item_type, extra)
                    if ch in char_to_gid:
                        repo.mark_accepted(char_to_gid[ch], False, agent_review=audit_verdict)
                pending_chars = []
                break
            sm.transition("retry_with_constraints", payload={"retry_round": attempt_idx + 1, "chars": "".join(retry_next)})
            pending_chars = retry_next

        results = [
            results_by_char.get(
                ch,
                {
                    "char": ch,
                    "request_sha256": None,
                    "candidate_count": 0,
                    "deduplicated_count": 0,
                    "winner_id": None,
                    "persisted_glyph_id": char_to_gid.get(ch),
                    "verdict_id": last_verdict_by_char.get(ch),
                    "retry_round": max(0, attempt_count_by_char.get(ch, 1) - 1),
                },
            )
            for ch in dict.fromkeys(chars)
        ]
        final_state = "human_queue" if (escalated or audit_blocked) else "accepted"
        sm.transition(
            final_state,
            payload={
                "chars": len(chars),
                "persisted": len(persisted_glyph_ids),
                "accepted": len(accepted_glyph_ids),
                "audit_blocked": audit_blocked,
                "retry_rounds": attempt_count_by_char,
            },
        )
        return {
            "run_id": run_id,
            "state": final_state,
            "master_id": master_id,
            "script": script,
            "results": results,
            "persisted_glyph_ids": persisted_glyph_ids,
            "accepted_glyph_ids": accepted_glyph_ids,
            "escalated_chars": escalated,
            "style_audit": audit_verdict,
            "audit_blocked": audit_blocked,
            "retry_rounds": dict(attempt_count_by_char),
        }
    except Exception as exc:  # noqa: BLE001
        if sm.state not in ("accepted", "human_queue"):
            sm.transition("human_queue", payload={"error": str(exc)})
        raise

def _executable_available(bin_spec: str | None) -> bool:
    if not bin_spec:
        return False
    s = str(bin_spec)
    p = Path(s)
    if p.is_absolute() or "/" in s or os.sep in s:
        return p.exists() and os.access(p, os.X_OK)
    return shutil.which(s) is not None


_TIERED_STYLE_STRENGTHS: dict[str, float] = {
    "tier2_borrowed_stylefit": 0.70,
    "tier3_l1_stylefit": 0.82,
    "tier4_canonical_stylefit": 0.90,
}


def _classify_generation_tier(ir_doc: dict[str, Any]) -> str:
    prov = ir_doc.get("provenance") if isinstance(ir_doc.get("provenance"), dict) else {}
    if prov.get("borrowed_from_master"):
        return "tier2_borrowed_stylefit"
    gen_from = str(prov.get("generated_from") or "")
    if gen_from == "mogu_canonical_medians_fallback" or prov.get("skeleton_source") == "canonical_medians":
        return "tier4_canonical_stylefit"
    if gen_from == "mogu_l1_category_skeleton" or prov.get("skeleton_source") == "l1_skeleton":
        return "tier3_l1_stylefit"
    if prov.get("generation_tier") in _TIERED_STYLE_STRENGTHS or prov.get("generation_tier") == "tier1_authentic":
        return str(prov.get("generation_tier"))
    return "tier1_authentic"


def _prepare_tiered_style_context(
    cfg: MoguConfig,
    *,
    master_id: str,
    style_pack: dict[str, Any] | None,
    fit_bin: str | None = None,
    style_transfer_enabled: bool = True,
) -> tuple[Any | None, Path, bool]:
    runner = None
    can_transfer = False
    if style_transfer_enabled and isinstance(style_pack, dict) and style_pack:
        try:
            y_cfg = cfg.yanshi if not fit_bin else cfg.yanshi.__class__(
                fit_bin=fit_bin,
                version=cfg.yanshi.version,
                timeout_sec=cfg.yanshi.timeout_sec,
                jobs=cfg.yanshi.jobs,
                cli_protocol=cfg.yanshi.cli_protocol,
                work_size=cfg.yanshi.work_size,
            )
            runner = YanshiFitRunner(y_cfg)
            caps = runner.probe_capabilities()
            can_transfer = bool(caps.get("style_fit", False))
        except Exception as exc:  # noqa: BLE001
            logger.warning("tiered style transfer unavailable for %s: %s", master_id, exc)
            can_transfer = False
    cache_root = cfg.paths.runs / "_idempotency_cache" / "tiered_style_fit"
    return runner, cache_root, can_transfer


def _style_fit_ir_cached(
    cfg: MoguConfig,
    *,
    runner: Any | None,
    cache_root: Path,
    master_id: str,
    script: str,
    style_pack: dict[str, Any] | None,
    ir_doc: dict[str, Any],
    tier: str,
    style_strength_override: float | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Run (or reuse cached) yanshi style-fit transfer for one non-authentic IR.

    Returns ``(new_ir_or_None, status)`` where status is ``cached``/``applied``/``skipped``.
    """
    if runner is None or tier == "tier1_authentic":
        return None, "skipped"
    strength = (
        float(style_strength_override)
        if style_strength_override is not None
        else _TIERED_STYLE_STRENGTHS.get(tier)
    )
    if strength is None:
        return None, "skipped"
    ch = str(ir_doc.get("char") or "")
    if len(ch) != 1:
        return None, "skipped"
    from mogu.ir.canonical import canonical_sha256 as _csha

    sp_fp = str((style_pack or {}).get("input_fingerprint") or "none")
    prog_fp = str((style_pack or {}).get("style_program_fingerprint") or "none")
    src_hash = _csha(ir_doc)
    ckey = (
        f"{master_id}_{ord(ch):04X}_{tier}_{src_hash[:12]}_"
        f"{sp_fp[:12]}_{prog_fp[:12]}_{int(strength * 100)}"
    )
    cfile = cache_root / f"{ckey}.json"
    if cfile.exists():
        try:
            cached_ir = json.loads(cfile.read_text(encoding="utf-8"))
            cached_ir.setdefault("provenance", {})["generation_tier"] = tier
            return cached_ir, "cached"
        except Exception:  # noqa: BLE001
            try:
                cfile.unlink(missing_ok=True)
            except OSError:
                pass
    try:
        import tempfile as _tf

        req = build_style_fit_request(
            cfg,
            master_id=master_id,
            char=ch,
            script=script,
            variant="simplified",
            num_candidates=1,
            allow_imitation=False,
            style_pack_doc=style_pack,
            style_strength=strength,
            base_skeleton_ir=ir_doc,
            generation_tier=tier,
            seed=2026,
        )
        with _tf.TemporaryDirectory(prefix="mogu_tsf_") as td:
            runner.style_fit(req, Path(td))
            ir_p = Path(td) / "style-fit_out" / "cand_000" / "ir.json"
            if not ir_p.exists():
                ir_p = Path(td) / "style-fit_out" / "ir.json"
            if not ir_p.exists():
                return None, "skipped"
            out_doc = json.loads(ir_p.read_text(encoding="utf-8"))
            new_ir = (out_doc.get("glyphs") or [None])[0]
            if not isinstance(new_ir, dict) or not (new_ir.get("strokes") or []):
                return None, "skipped"
            old_prov = ir_doc.get("provenance") if isinstance(ir_doc.get("provenance"), dict) else {}
            nprov = new_ir.setdefault("provenance", {})
            nprov["master_id"] = master_id
            nprov["style_master_id"] = master_id
            nprov["generation_tier"] = tier
            nprov["style_transfer_strength"] = strength
            if old_prov.get("borrowed_from_master"):
                nprov["borrowed_from_master"] = old_prov["borrowed_from_master"]
            for _pk in ("generated_from", "skeleton_source", "canonical_fallback", "skeleton_quality_issue"):
                if _pk in old_prov:
                    nprov[_pk] = old_prov[_pk]
            cache_root.mkdir(parents=True, exist_ok=True)
            # Atomic write: concurrent transfer workers may finish the same cache
            # key at once; a half-written JSON would be discarded and recomputed.
            _payload = json.dumps(new_ir, ensure_ascii=False)
            _fd, _tmp_name = _tf.mkstemp(dir=str(cache_root), prefix=".tmp_tsf_", suffix=".json")
            try:
                with os.fdopen(_fd, "w", encoding="utf-8") as _fh:
                    _fh.write(_payload)
                os.replace(_tmp_name, cfile)
            except Exception:
                try:
                    os.unlink(_tmp_name)
                except OSError:
                    pass
                raise
            return new_ir, "applied"
    except Exception as exc:  # noqa: BLE001 - additive transfer must not break font build
        logger.debug("tiered style-fit skipped for %s/%s (%s): %s", master_id, ch, tier, exc)
        return None, "skipped"


_HEURISTIC_T3_RETRY_STRENGTHS: tuple[float, ...] = (0.65, 0.48, 0.35, 0.22)
_HEURISTIC_T4_RETRY_STRENGTHS: tuple[float, ...] = (0.80, 0.60, 0.42, 0.28)


def _build_canonical_topology_ir(ch: str, script: str) -> dict[str, Any] | None:
    """Build a clean canonical scaffold enhanced with script_topology grammar."""
    try:
        from mogu.corpus.bridge import skeleton_row_to_glyph_ir
        from mogu.stats.canonical_medians import canonical_skeleton_strokes
        from mogu.stats.script_topology import apply_script_topology_grammar

        raw = canonical_skeleton_strokes(ch)
        if not raw:
            return None
        # apply_script_topology_grammar expects a skeleton row dict (with script and
        # canonical_medians evidence), not a bare stroke list.  Passing the list and
        # ``script=`` raised TypeError silently caught below, so Tier-4 recovery
        # always emitted raw Kai topology for every non-Kai script.
        row = {
            "char": ch,
            "script": script,
            "source": "canonical_medians",
            "strokes": json.loads(json.dumps(raw)),
            "evidence": {"canonical_medians": {"source": "heuristic_t4"}},
            "builder_version": "heuristic-t4",
        }
        try:
            topo_res = apply_script_topology_grammar(row, force=True, reapply=True)
            topo_strokes = topo_res.get("strokes") if isinstance(topo_res, dict) else row.get("strokes")
            if isinstance(topo_strokes, list) and topo_strokes:
                row["strokes"] = topo_strokes
        except Exception:  # noqa: BLE001
            pass
        ir, reason = skeleton_row_to_glyph_ir(row, script=script)
        if reason is not None or ir is None:
            row["strokes"] = raw
            ir, reason = skeleton_row_to_glyph_ir(row, script=script)
            if reason is not None or ir is None:
                return None
        ir["glyph_id"] = f"canonical_topo/{script}/{ch}"
        prov = ir.setdefault("provenance", {})
        prov["generation_tier"] = "tier4_canonical_stylefit"
        # Keep the provenance recognizable to brush_prior's synthetic-glyph gate so
        # recovered Tier-4 glyphs still receive measured brush priors.
        prov["generated_from"] = "mogu_canonical_medians_fallback"
        prov["synthetic_topology"] = True
        return ir
    except Exception:  # noqa: BLE001
        return None


def _heuristic_recover_style_fit_ir(
    cfg: MoguConfig,
    *,
    runner: Any | None,
    cache_root: Path,
    master_id: str,
    script: str,
    style_pack: dict[str, Any] | None,
    base_ir: dict[str, Any],
    tier: str,
    guard_probe: Any,
) -> tuple[dict[str, Any] | None, str | None, float | None]:
    """Two-stage heuristic recovery for a glyph that failed builder guards.

    Stage 1: Anneal style_strength on the original Tier 2/3 IR.
    Stage 2: Rebuild a clean canonical + script_topology scaffold and search
             Tier-4 style_strength values from highest style fidelity down.
    """
    ch = str(base_ir.get("char") or "")
    if runner is None or len(ch) != 1:
        return None, None, None
    for st_val in _HEURISTIC_T3_RETRY_STRENGTHS:
        cand_ir, _ = _style_fit_ir_cached(
            cfg,
            runner=runner,
            cache_root=cache_root,
            master_id=master_id,
            script=script,
            style_pack=style_pack,
            ir_doc=base_ir,
            tier=tier,
            style_strength_override=st_val,
        )
        if cand_ir is not None and guard_probe(cand_ir):
            cand_ir.setdefault("provenance", {})["heuristic_recovery"] = f"t3_retry:{st_val:.2f}"
            return cand_ir, "t3_retry", st_val

    t4_base = _build_canonical_topology_ir(ch, script)
    if t4_base is None:
        return None, None, None
    for st_val in _HEURISTIC_T4_RETRY_STRENGTHS:
        cand_ir, _ = _style_fit_ir_cached(
            cfg,
            runner=runner,
            cache_root=cache_root,
            master_id=master_id,
            script=script,
            style_pack=style_pack,
            ir_doc=t4_base,
            tier="tier4_canonical_stylefit",
            style_strength_override=st_val,
        )
        if cand_ir is not None and guard_probe(cand_ir):
            cand_ir.setdefault("provenance", {})["heuristic_recovery"] = f"t4_topo:{st_val:.2f}"
            return cand_ir, "t4_topo", st_val
    return None, None, None


def _resolve_base_style_program(
    cfg: MoguConfig,
    *,
    master_id: str,
    script: str,
    cache_root: Path,
) -> dict[str, Any] | None:
    """Find a larger same-script reference style program for residual adaptation."""
    from mogu.compose.style_program import resolve_base_style_program

    try:
        return resolve_base_style_program(
            master_id=master_id,
            script=script,
            layer2_dir=Path(cfg.paths.layer2_dir),
            cache_root=cache_root,
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("base style program resolution skipped: %s", exc)
        return None

_STYLE_TRANSFER_WORKER_STATE: dict[str, Any] = {}


def _resolve_style_transfer_workers() -> int:
    """Worker count for the process-parallel style-transfer stage.

    ``yanshi-fit`` style-fit is an external subprocess (~0.25 s, ~900 MB RSS each)
    while the main loop around it is serial; a modest process pool keeps memory in
    check on a shared 88-core server (5 masters build concurrently).  Override with
    ``MOGU_STYLE_TRANSFER_WORKERS``.
    """
    cpu = os.cpu_count() or 1
    raw = os.environ.get("MOGU_STYLE_TRANSFER_WORKERS", "").strip()
    if raw:
        try:
            n = int(raw)
            if n > 0:
                return max(1, min(n, max(1, cpu)))
        except ValueError:
            pass
    if cpu >= 8:
        return max(2, min(24, cpu // 4))
    return max(1, cpu)


def _style_transfer_worker_init(payload: dict[str, Any]) -> None:
    """Initialise per-process runner/guard context for style-transfer workers."""
    cfg = payload["cfg"]
    master_id = str(payload["master_id"])
    script = str(payload["script"])
    style_pack = payload.get("style_pack")
    if not isinstance(style_pack, dict):
        style_pack = None
    runner, cache_root, can_transfer = _prepare_tiered_style_context(
        cfg,
        master_id=master_id,
        style_pack=style_pack,
        fit_bin=payload.get("fit_bin"),
        style_transfer_enabled=True,
    )
    raw_guard_probe = None
    if payload.get("guard_probe_enabled"):
        try:
            from mogu.font.builder import make_font_guard_probe

            raw_guard_probe = make_font_guard_probe(cfg, script)
        except Exception:  # noqa: BLE001 - guard probe is best-effort optional
            raw_guard_probe = None

    def _guard_probe(ir_doc: dict[str, Any], ch: str | None = None) -> bool:
        if raw_guard_probe is None:
            return True
        try:
            return bool(raw_guard_probe(ir_doc, ch or (str(ir_doc.get("char") or "") or None)))
        except Exception:  # noqa: BLE001
            return True

    _STYLE_TRANSFER_WORKER_STATE.clear()
    _STYLE_TRANSFER_WORKER_STATE.update(
        {
            "cfg": cfg,
            "master_id": master_id,
            "script": script,
            "style_pack": style_pack,
            "runner": runner,
            "cache_root": cache_root,
            "can_transfer": can_transfer,
            "guard_probe": _guard_probe if raw_guard_probe is not None else None,
            "enable_recovery": bool(payload.get("enable_heuristic_recovery", True)),
        }
    )


def _style_transfer_worker_chunk(
    items: list[tuple[int, dict[str, Any]]],
) -> list[tuple[int, str, str, str | None, dict[str, Any] | None]]:
    """Run style-fit transfer for one chunk of glyph IRs inside a worker process.

    Returns ``(index, tier, status, recovery_stage, new_ir_or_None)`` records in
    input order.  Pure per-item work: the cache is shared on disk via atomic
    replace, and provenance tagging is mirrored from the serial loop.
    """
    st = _STYLE_TRANSFER_WORKER_STATE
    cfg = st["cfg"]
    master_id = st["master_id"]
    script = st["script"]
    style_pack = st["style_pack"]
    runner = st["runner"]
    cache_root = st["cache_root"]
    can_transfer = st["can_transfer"]
    guard_probe = st["guard_probe"]
    enable_recovery = st["enable_recovery"]
    out: list[tuple[int, str, str, str | None, dict[str, Any] | None]] = []
    for idx, g_ir in items:
        tier = _classify_generation_tier(g_ir)
        prov = g_ir.setdefault("provenance", {})
        prov["generation_tier"] = tier
        if tier == "tier1_authentic" or not can_transfer or runner is None:
            out.append((idx, tier, "skipped", None, None))
            continue
        new_ir, status = _style_fit_ir_cached(
            cfg,
            runner=runner,
            cache_root=cache_root,
            master_id=master_id,
            script=script,
            style_pack=style_pack,
            ir_doc=g_ir,
            tier=tier,
        )
        if new_ir is None:
            out.append((idx, tier, "skipped", None, None))
            continue
        rec_stage: str | None = None
        if enable_recovery and guard_probe is not None and not guard_probe(new_ir):
            rec_ir, rec_stage_val, _ = _heuristic_recover_style_fit_ir(
                cfg,
                runner=runner,
                cache_root=cache_root,
                master_id=master_id,
                script=script,
                style_pack=style_pack,
                base_ir=g_ir,
                tier=tier,
                guard_probe=guard_probe,
            )
            if rec_ir is not None and rec_stage_val is not None:
                new_ir = rec_ir
                rec_stage = rec_stage_val
        out.append((idx, tier, status, rec_stage, new_ir))
    return out


def _apply_tiered_style_transfer_fill(
    cfg: MoguConfig,
    *,
    master_id: str,
    script: str,
    glyph_irs: list[dict[str, Any]],
    style_pack: dict[str, Any] | None,
    fit_bin: str | None = None,
    style_transfer_enabled: bool = True,
    runner_ctx: tuple[Any | None, Path, bool] | None = None,
    guard_probe: Any | None = None,
    enable_heuristic_recovery: bool = True,
) -> dict[str, int]:
    """Tag Tier 1..4 provenance and run style-fit transfer for Tiers 2..4 when available.

    Also compiles a compact ``style_program.json`` reflex cache when a style_pack
    is present, and when ``guard_probe`` is supplied runs two-stage heuristic
    recovery (T3 annealing -> T4 canonical+script_topology+style-fit) on failures.
    """
    counts = {
        "tier1_authentic": 0,
        "tier2_borrowed_stylefit": 0,
        "tier3_l1_stylefit": 0,
        "tier4_canonical_stylefit": 0,
        "style_transfer_applied": 0,
        "style_transfer_cached": 0,
        "style_transfer_skipped": 0,
        "heuristic_t3_recovered": 0,
        "heuristic_t4_recovered": 0,
        "style_program_bytes": 0,
    }
    if runner_ctx is None:
        runner, cache_root, can_transfer = _prepare_tiered_style_context(
            cfg,
            master_id=master_id,
            style_pack=style_pack,
            fit_bin=fit_bin,
            style_transfer_enabled=style_transfer_enabled,
        )
    else:
        runner, cache_root, can_transfer = runner_ctx
    if isinstance(style_pack, dict) and style_pack:
        try:
            from mogu.compose.style_program import (
                adapt_style_program_residual,
                compile_style_program,
                program_byte_size,
            )

            prog = compile_style_program(style_pack, master_id=master_id, script=script)
            try:
                target_n = int(prog.get("glyph_count") or 0)
                want_adapt = target_n > 0 and (
                    target_n < 500 or bool(style_pack.get("low_sample"))
                )
                base_prog = (
                    _resolve_base_style_program(
                        cfg, master_id=master_id, script=script, cache_root=cache_root
                    )
                    if want_adapt
                    else None
                )
                base_n = int((base_prog or {}).get("glyph_count") or 0)
                if isinstance(base_prog, dict) and target_n > 0 and base_n > target_n:
                    adapted, _deltas, _ms = adapt_style_program_residual(
                        base_prog, style_pack, target_master_id=master_id
                    )
                    adapted["script"] = str(script)
                    prog = adapted
            except Exception as exc:  # noqa: BLE001 - residual adaptation is optional
                logger.debug("style_program residual adaptation skipped for %s: %s", master_id, exc)
            prog_bytes = program_byte_size(prog)
            counts["style_program_bytes"] = prog_bytes
            cache_root.mkdir(parents=True, exist_ok=True)
            (cache_root / f"{master_id}_style_program.json").write_text(
                json.dumps(prog, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            # Consume the freshly compiled program immediately: fill only missing
            # style-pack tokens / canonical aliases so downstream style-fit
            # requests and builder brush priors use the compact representation.
            from mogu.compose.style_program import merge_style_program_into_style_pack

            style_pack = merge_style_program_into_style_pack(style_pack, prog)
        except Exception as exc:  # noqa: BLE001 - cache artifact must not block pipeline
            logger.debug("style_program compile skipped for %s: %s", master_id, exc)
    def _record_result(
        idx_ir: int,
        status: str,
        rec_stage: str | None,
        new_ir: dict[str, Any] | None,
    ) -> None:
        if new_ir is None:
            counts["style_transfer_skipped"] += 1
            return
        if rec_stage == "t3_retry":
            counts["heuristic_t3_recovered"] += 1
        elif rec_stage == "t4_topo":
            counts["heuristic_t4_recovered"] += 1
        glyph_irs[idx_ir] = new_ir
        if status == "cached":
            counts["style_transfer_cached"] += 1
        counts["style_transfer_applied"] += 1

    tiers: list[str] = []
    pending: list[tuple[int, dict[str, Any]]] = []
    for idx_ir, g_ir in enumerate(glyph_irs):
        tier = _classify_generation_tier(g_ir)
        prov = g_ir.setdefault("provenance", {})
        prov["generation_tier"] = tier
        counts[tier] += 1
        tiers.append(tier)
        if tier == "tier1_authentic" or not can_transfer or runner is None:
            if tier != "tier1_authentic":
                counts["style_transfer_skipped"] += 1
            continue
        pending.append((idx_ir, g_ir))

    workers = _resolve_style_transfer_workers()
    if pending and workers > 1 and len(pending) >= 16:
        payload = {
            "cfg": cfg,
            "master_id": master_id,
            "script": script,
            "style_pack": style_pack if isinstance(style_pack, dict) else None,
            "fit_bin": fit_bin,
            "guard_probe_enabled": guard_probe is not None,
            "enable_heuristic_recovery": bool(enable_heuristic_recovery),
        }
        try:
            chunk_count = max(workers, min(len(pending), workers * 4))
            chunk_items = [pending[k::chunk_count] for k in range(chunk_count)]
            chunk_items = [c for c in chunk_items if c]
            mp_ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=min(workers, len(chunk_items)),
                mp_context=mp_ctx,
                initializer=_style_transfer_worker_init,
                initargs=(payload,),
            ) as pool:
                chunk_results = list(pool.map(_style_transfer_worker_chunk, chunk_items))
            for chunk in chunk_results:
                for idx_ir, tier, status, rec_stage, new_ir in chunk:
                    _record_result(idx_ir, status, rec_stage, new_ir)
            logger.info(
                "tiered style transfer: %d glyphs processed by %d worker processes",
                len(pending), min(workers, len(chunk_items)),
            )
            return counts
        except Exception as exc:  # noqa: BLE001 - fall back to serial deterministically
            logger.warning(
                "parallel tiered style transfer failed for %s (%s); falling back to serial",
                master_id, exc,
            )

    for idx_ir, g_ir in pending:
        tier = tiers[idx_ir]
        new_ir, status = _style_fit_ir_cached(
            cfg,
            runner=runner,
            cache_root=cache_root,
            master_id=master_id,
            script=script,
            style_pack=style_pack,
            ir_doc=g_ir,
            tier=tier,
        )
        if new_ir is None:
            counts["style_transfer_skipped"] += 1
            continue
        rec_stage = None
        if (
            enable_heuristic_recovery
            and guard_probe is not None
            and not guard_probe(new_ir)
        ):
            rec_ir, rec_stage_val, _ = _heuristic_recover_style_fit_ir(
                cfg,
                runner=runner,
                cache_root=cache_root,
                master_id=master_id,
                script=script,
                style_pack=style_pack,
                base_ir=g_ir,
                tier=tier,
                guard_probe=guard_probe,
            )
            if rec_ir is not None and rec_stage_val is not None:
                new_ir = rec_ir
                rec_stage = rec_stage_val
        _record_result(idx_ir, status, rec_stage, new_ir)
    return counts


def run_font_pipeline(
    cfg: MoguConfig,
    repo: Repository,
    *,
    master_id: str,
    style: str | None = None,
    weight: str = "Regular",
    charset: str = "gb2312",
    qa_provider: VLMProvider | None = None,
    render_only: bool = False,
    max_pages_per_qa_batch: int = 4,
    authentic_only: bool = False,
    max_overview_pages: int | None = None,
    auto_quarantine_structural: bool = True,
    homogenize: bool = True,
    yanshi_qa: bool = True,
    yanshi_qa_limit: int = 24,
    yanshi_qa_fit_bin: str | None = None,
    yanshi_qa_workers: int | None = None,
    yanshi_qa_apply: bool = True,
    yanshi_qa_auto_repair: bool = True,
    include_skeletons: bool = True,
    borrow_cross_master: bool = True,
    corner_dwell_gain: float = 0.2,
    chisel: str | dict[str, Any] | None = None,
    decarve: str | dict[str, Any] | None = None,
    export_ink_recordings: bool = True,
    export_bare_ink: bool = True,
    enable_style_transfer_fill: bool = True,
) -> dict[str, Any]:
    """Full font release pipeline: Collect -> Build TTF -> DB register -> Specimens -> Raster Veto -> Batched FontQA."""
    # Fail-fast validation before expensive DB queries or L1 skeleton loading
    resolve_chisel_profile(chisel)
    resolve_decarve_profile(decarve)
    cfg.ensure_dirs()
    queue = HumanReviewQueue(cfg.paths.review_queue_path)
    sm = JobStateMachine(repo, kind="font")
    try:
        glyph_rows = repo.query_glyphs(master_id=master_id, accepted=True)
        if authentic_only:
            glyph_rows = [r for r in glyph_rows if r.get("provenance_grade") in ("authentic", "tracing_copy")]
        from mogu.ir.geometry_quality import is_geometry_acceptable_for_font

        geometry_filtered_observed_count = 0
        min_geometry_score = float(cfg.gates.font_min_geometry_score)
        kept_rows: list[dict[str, Any]] = []
        glyph_irs: list[dict[str, Any]] = []
        for _row in glyph_rows:
            _ir = repo.load_ir(_row)
            if not is_geometry_acceptable_for_font(
                _ir, script=str(style or _row.get("script") or ""), min_score=min_geometry_score
            ):
                geometry_filtered_observed_count += 1
                continue
            kept_rows.append(_row)
            glyph_irs.append(_ir)
        glyph_rows = kept_rows
        if not glyph_irs:
            raise ValueError(f"No accepted glyphs found for master '{master_id}'")
        # Infer script from the master's own glyphs when not explicitly supplied; the old
        # hard-coded "kai" default mislabeled running/cursive/clerical/seal masters and
        # loaded the wrong morphology/layout priors during font compilation.
        resolved_style = str(style or glyph_rows[0].get("script") or glyph_irs[0].get("script") or "kai")
        from mogu.ir.canonical import canonical_script
        resolved_style = canonical_script(resolved_style)

        # Cross-character duplicate source guard: drop source IRs L1 marked as
        # near-identical duplicates of a different character (mislabelled corpus
        # glyphs) before they can pollute this font or be borrowed to peers.
        from mogu.stats.cross_char_guard import load_ambiguous_source_ids
        ambiguous_source_ids = load_ambiguous_source_ids(cfg, resolved_style)
        cross_char_ambiguous_filtered = 0
        if ambiguous_source_ids and glyph_irs:
            _pairs = [
                (_row, _ir)
                for _row, _ir in zip(glyph_rows, glyph_irs)
                if str(_ir.get("glyph_id") or _row.get("glyph_id") or "") not in ambiguous_source_ids
            ]
            if len(_pairs) != len(glyph_irs):
                cross_char_ambiguous_filtered = len(glyph_irs) - len(_pairs)
                glyph_rows = [_p[0] for _p in _pairs]
                glyph_irs = [_p[1] for _p in _pairs]

        # Cross-master borrowing: for characters this master never wrote, take the best
        # real observed glyph from other masters of the SAME script instead of letting
        # them fall through to the synthetic L1 category skeleton (a cross-calligrapher
        # median that loses stroke topology).  Borrowed IRs keep provenance pointing at
        # the source master so QA can report the mixing ratio.
        cross_master_borrowed_count = 0
        if borrow_cross_master and not authentic_only:
            try:
                covered = {str(g.get("char") or "") for g in glyph_irs if len(str(g.get("char") or "")) == 1}
                pool_rows = repo.query_glyphs(script=resolved_style, accepted=True)
                candidates_by_char: dict[str, list[dict[str, Any]]] = {}
                for _row in pool_rows:
                    _ch = str(_row.get("char") or "")
                    if len(_ch) != 1 or _ch in covered:
                        continue
                    if str(_row.get("master_id") or "") == master_id:
                        continue
                    candidates_by_char.setdefault(_ch, []).append(_row)
                for _ch, _cands in candidates_by_char.items():
                    _cands = [
                        r for r in _cands
                        if str(r.get("glyph_id") or "") not in ambiguous_source_ids
                    ]
                    _cands.sort(
                        key=lambda r: (
                            str(r.get("provenance_grade") or "") in ("authentic", "tracing_copy"),
                            float(r.get("confidence") or 0.0),
                        ),
                        reverse=True,
                    )
                    for _cand in _cands[:3]:
                        try:
                            _ir = repo.load_ir(_cand)
                        except Exception:  # noqa: BLE001
                            continue
                        # Guard against shared IR files / mislabelled rows: a borrowed
                        # glyph must actually belong to the character being filled.
                        if str(_ir.get("char") or "") != _ch:
                            continue
                        if not is_geometry_acceptable_for_font(
                            _ir, script=resolved_style, min_score=min_geometry_score
                        ):
                            continue
                        _prov = _ir.setdefault("provenance", {})
                        _prov["master_id"] = master_id
                        _prov["style_master_id"] = master_id
                        _prov["calligrapher"] = _prov.get("calligrapher") or ""
                        _prov["borrowed_from_master"] = str(_cand.get("master_id") or "")
                        _prov["borrowed_from_glyph"] = str(_cand.get("glyph_id") or "")
                        glyph_irs.append(_ir)
                        cross_master_borrowed_count += 1
                        break
                if cross_master_borrowed_count:
                    logger.info(
                        "borrowed %d observed glyphs from peer %s masters for %s",
                        cross_master_borrowed_count, resolved_style, master_id,
                    )
            except Exception as exc:  # noqa: BLE001 - borrowing is additive
                logger.warning("cross-master borrow skipped for %s: %s", master_id, exc)

        # Bridge L1 category skeletons (10,200 chars) into the compile set for characters
        # that have no accepted observed glyph.  Without this, assembled/mixed skeletons
        # never reach font compilation and families silently cover only observed chars.
        skeleton_bridged_count = 0
        skeleton_fallback_irs: dict[str, dict[str, Any]] = {}
        if include_skeletons and not authentic_only:
            try:
                from mogu.corpus.bridge import load_category_skeleton_irs

                skel_path = cfg.paths.layer1_dir / resolved_style / "skeleton.jsonl"
                existing_chars = {str(g.get("char") or "") for g in glyph_irs}
                all_skel_irs = load_category_skeleton_irs(skel_path, script=resolved_style)
                skel_irs = []
                observed_fallback_count = 0
                for sk_ir in all_skel_irs:
                    sk_ch = str(sk_ir.get("char") or "")
                    # Retain a full L1 skeleton fallback for EVERY character, not just
                    # those with observed glyphs.  QA structural quarantine re-compiles
                    # from skeleton_fallback_irs after removing flagged glyph_irs; if a
                    # bridged skeleton char is quarantined, its only IR would otherwise
                    # disappear and permanently shrink GB2312 coverage.
                    fb_ir = json.loads(json.dumps(sk_ir))
                    prov = fb_ir.setdefault("provenance", {})
                    prov["master_id"] = master_id
                    prov["calligrapher"] = prov.get("calligrapher") or ""
                    prov["style_master_id"] = master_id
                    skeleton_fallback_irs[sk_ch] = fb_ir
                    if sk_ch in existing_chars:
                        observed_fallback_count += 1
                    else:
                        skel_irs.append(sk_ir)
                for sk_ir in skel_irs:
                    prov = sk_ir.setdefault("provenance", {})
                    prov["master_id"] = master_id
                    prov["calligrapher"] = prov.get("calligrapher") or ""
                    prov["style_master_id"] = master_id
                if skel_irs:
                    glyph_irs.extend(skel_irs)
                    skeleton_bridged_count = len(skel_irs)
                    logger.info(
                        "bridged %d L1 skeletons for %s (%s), %d compile fallbacks available",
                        skeleton_bridged_count, master_id, resolved_style, observed_fallback_count,
                    )
            except Exception as exc:  # noqa: BLE001 - skeleton bridge is additive, observed glyphs still compile
                logger.warning("L1 skeleton bridge skipped for %s: %s", master_id, exc)

        from mogu.ir.canonical import canonical_sha256 as _canon_sha

        def _pick_alt_ir(vars_list: list[dict[str, Any]]) -> dict[str, Any] | None:
            if len(vars_list) < 2:
                return None
            primary_hash = _canon_sha(vars_list[0])
            for _v in vars_list[1:]:
                if _canon_sha(_v) != primary_hash:
                    return _v
            return None

        by_char_variants: dict[str, list[dict[str, Any]]] = {}
        for g_ir in glyph_irs:
            ch_k = str(g_ir.get("char") or "")
            if len(ch_k) == 1:
                by_char_variants.setdefault(ch_k, []).append(g_ir)
        alt_glyph_irs: dict[str, dict[str, Any]] = {}
        for ch_k, vars_list in by_char_variants.items():
            picked = _pick_alt_ir(vars_list)
            if picked is not None:
                alt_glyph_irs[ch_k] = picked
        physics_prior = None
        style_pack = None
        try:
            style_pack = _load_style_pack(cfg, master_id)
            if isinstance(style_pack, dict) and isinstance(style_pack.get("physics_prior"), dict):
                physics_prior = style_pack["physics_prior"]
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.warning("style_pack physics_prior ignored for %s: %s", master_id, exc)
        runner_ctx = _prepare_tiered_style_context(
            cfg,
            master_id=master_id,
            style_pack=style_pack if isinstance(style_pack, dict) else None,
            fit_bin=yanshi_qa_fit_bin,
            style_transfer_enabled=enable_style_transfer_fill,
        )
        try:
            from mogu.font.builder import make_font_guard_probe

            _raw_guard_probe = make_font_guard_probe(cfg, resolved_style)
        except Exception as exc:  # noqa: BLE001 - guard probe is best-effort optional
            logger.debug("font guard probe unavailable for %s: %s", master_id, exc)
            _raw_guard_probe = None

        def _guard_probe(ir_doc: dict[str, Any], ch: str | None = None) -> bool:
            if _raw_guard_probe is None:
                return True
            try:
                return bool(_raw_guard_probe(ir_doc, ch or (str(ir_doc.get("char") or "") or None)))
            except Exception:  # noqa: BLE001
                return True

        tier_stats = _apply_tiered_style_transfer_fill(
            cfg,
            master_id=master_id,
            script=resolved_style,
            glyph_irs=glyph_irs,
            style_pack=style_pack if isinstance(style_pack, dict) else None,
            fit_bin=yanshi_qa_fit_bin,
            style_transfer_enabled=enable_style_transfer_fill,
            runner_ctx=runner_ctx,
            guard_probe=_guard_probe,
        )
        _tf_runner, _tf_cache_root, _tf_can_transfer = runner_ctx
        style_program = None
        try:
            from mogu.compose.style_program import (
                load_style_program,
                merge_style_program_into_style_pack,
            )

            style_program = load_style_program(_tf_cache_root, master_id)
            if isinstance(style_program, dict) and isinstance(style_pack, dict):
                style_pack = merge_style_program_into_style_pack(style_pack, style_program)
        except Exception as exc:  # noqa: BLE001 - compact program is optional enhancement
            logger.debug("style_program consumer skipped for %s: %s", master_id, exc)

        def _builder_style_transfer(ir_doc: dict[str, Any], ch: str, tier: str) -> dict[str, Any] | None:
            if not _tf_can_transfer or _tf_runner is None:
                return None
            styled, _status = _style_fit_ir_cached(
                cfg,
                runner=_tf_runner,
                cache_root=_tf_cache_root,
                master_id=master_id,
                script=resolved_style,
                style_pack=style_pack if isinstance(style_pack, dict) else None,
                ir_doc=ir_doc,
                tier=tier,
            )
            if styled is not None and not _guard_probe(styled, ch):
                rec_ir, rec_stage, _ = _heuristic_recover_style_fit_ir(
                    cfg,
                    runner=_tf_runner,
                    cache_root=_tf_cache_root,
                    master_id=master_id,
                    script=resolved_style,
                    style_pack=style_pack if isinstance(style_pack, dict) else None,
                    base_ir=ir_doc,
                    tier=tier,
                    guard_probe=lambda _ir: _guard_probe(_ir, ch),
                )
                if rec_ir is not None and rec_stage is not None:
                    styled = rec_ir
            return styled

        def _styled_l1_replacement(fb_doc: dict[str, Any], ch: str) -> tuple[dict[str, Any], bool]:
            """Prepare a raw L1 fallback inserted as a PRIMARY glyph after QA/quarantine.

            Builder's lazy fallback style transfer only covers glyphs selected through
            ``fallback_glyphs``; a replacement placed directly into ``glyph_irs`` is a
            primary candidate and would otherwise ship without style-fit.  Run the
            same cached tier-3 style transfer + guard now so swapped-in glyphs keep
            master style (and fall back to the raw L1 skeleton when transfer fails).
            """
            fb = json.loads(json.dumps(fb_doc))
            if _tf_can_transfer:
                try:
                    styled = _builder_style_transfer(fb, ch, "tier3_l1_stylefit")
                except Exception:  # noqa: BLE001 - additive; raw fallback still valid
                    styled = None
                if isinstance(styled, dict) and (styled.get("strokes") or []):
                    return styled, True
            return fb, False
        sm.transition(
            "outline_building",
            payload={
                "master_id": master_id,
                "glyph_count": len(glyph_irs),
                "skeleton_bridged_count": skeleton_bridged_count,
                "style_transfer_tiers": tier_stats,
            },
        )
        res = build_ttf_font(
            cfg,
            master_id=master_id,
            glyph_irs=glyph_irs,
            physics_prior=physics_prior,
            style_pack=style_pack if isinstance(style_pack, dict) else None,
            style_program=style_program,
            weight=weight,
            charset=charset,
            script=resolved_style,
            homogenize=homogenize,
            alt_glyph_irs=alt_glyph_irs or None,
            fallback_glyph_irs=skeleton_fallback_irs,
            style_transfer_fn=_builder_style_transfer if _tf_can_transfer else None,
            corner_dwell_gain=float(corner_dwell_gain or 0.0),
            chisel=chisel,
            decarve=decarve,
        )
        for fg in res.failed_glyphs:
            queue.enqueue(
                glyph_id=str(fg.get("glyph_id") or f"font_build:{master_id}:{fg.get('char', '?')}"),
                reason=f"font_build_failed:{fg.get('reason', 'unknown')}",
                evidence_paths=[str(res.manifest_path)],
                agent_verdict_id=None,
                metadata={"item_type": "font_glyph_build_failure", "build_id": res.build_id, "master_id": master_id, "char": fg.get("char")},
            )
        repo.create_font_build(
            build_id=res.build_id,
            master_id=master_id,
            style=resolved_style,
            weight=weight,
            ttf_path=res.ttf_path,
            glyph_count=res.compiled_count,
            gb2312_coverage=int(res.coverage["gb2312_covered"]),
            qa_status="pending_qa",
            manifest_path=res.manifest_path,
        )
        sm.transition("compiled", payload={"build_id": res.build_id, "compiled_count": res.compiled_count})

        build_dir = res.manifest_path.parent
        if skeleton_bridged_count or geometry_filtered_observed_count or cross_master_borrowed_count:
            try:
                _m = json.loads(res.manifest_path.read_text(encoding="utf-8"))
                if cross_master_borrowed_count:
                    _m["cross_master_borrowed_count"] = cross_master_borrowed_count
                    _m["cross_char_ambiguous_filtered_count"] = cross_char_ambiguous_filtered
                if skeleton_bridged_count:
                    _m["l1_skeleton_bridged_count"] = skeleton_bridged_count
                    _m["l1_skeleton_fallback_available_count"] = len(skeleton_fallback_irs)
                    _m["l1_skeleton_source"] = f"layer1_categories/{resolved_style}/skeleton.jsonl"
                if geometry_filtered_observed_count:
                    _m["geometry_filtered_observed_count"] = geometry_filtered_observed_count
                    _m["geometry_filter_min_score"] = min_geometry_score
                atomic_write_json(res.manifest_path, _m)
            except Exception:
                pass
        sheets = render_font_qa_sheets(
            res.ttf_path,
            build_dir / "qa_sheets",
            max_overview_pages=max_overview_pages,
            glyph_irs=glyph_irs,
            script=resolved_style,
        )
        coverage = analyze_ttf_coverage(res.ttf_path)
        near_dup_report = detect_near_duplicate_glyphs(res.ttf_path)
        coverage["near_duplicate_pairs"] = near_dup_report["near_duplicate_pairs"]
        coverage["normalized_raster_exact_groups"] = near_dup_report["exact_groups"]
        raster_check = sheets.get("raster_check") or {}

        qa_verdict: dict[str, Any] | None = None
        qa_status = "pending_qa"
        quarantined_glyphs: list[dict[str, Any]] = []

        # Hard-veto if FreeType rasterization found blank glyphs.  For a small fraction of
        # genuinely fragmented source glyphs (e.g. Hough spine fragmentation on one dense
        # character), quarantine those glyphs and rebuild the same build_id so the font
        # release is not blocked by a tiny known-bad subset.  Keep filing review items for
        # each quarantined glyph so Stage 1 segmentation can be improved later.
        structural_issues = raster_check.get("structural_issues") or {}
        blank_count = int(raster_check.get("blank_count", 0))
        structural_count = int(raster_check.get("structural_failed_count", 0))
        if (
            auto_quarantine_structural
            and blank_count == 0
            and structural_count > 0
        ):
            # Quarantine at most 1% of the compile set (hard cap 64) so normal
            # script-specific dense-glyph outliers cannot block the entire font,
            # while a systemic defect (>1%) still fails the release gate.
            max_q = max(1, min(64, int(len(glyph_irs) * 0.01)))
            quarantined_set: set[str] = set()
            # Raster density thresholds are relative to the run's mean ink ratio;
            # excluding the first batch lowers the mean slightly and can expose a
            # second small outlier batch. Iterate (bounded) until the rebuilt font
            # is clean or the cap/systemic-defect condition is reached.
            for _qpass in range(4):
                q_chars = sorted(
                    {
                        str(ch)
                        for ch, reasons in (structural_issues or {}).items()
                        if reasons and reasons != ["blank"] and str(ch) not in quarantined_set
                    }
                )
                if not q_chars or len(quarantined_set) + len(q_chars) > max_q:
                    break
                if len(glyph_irs) <= len(q_chars):
                    break
                q_set = set(q_chars)
                kept_irs = [ir for ir in glyph_irs if str(ir.get("char") or "") not in q_set]
                # Do not drop the codepoint: substitute the L1 skeleton fallback for the
                # quarantined glyph so GB2312 coverage never shrinks.
                for _qch in q_chars:
                    _fb = skeleton_fallback_irs.get(_qch)
                    if isinstance(_fb, dict):
                        _fb_prepared, _ = _styled_l1_replacement(_fb, _qch)
                        kept_irs.append(_fb_prepared)
                kept_by_char: dict[str, list[dict[str, Any]]] = {}
                for g_ir in kept_irs:
                    ch_k = str(g_ir.get("char") or "")
                    if len(ch_k) == 1:
                        kept_by_char.setdefault(ch_k, []).append(g_ir)
                kept_alts = {}
                for ch_k, vs in kept_by_char.items():
                    _p = _pick_alt_ir(vs)
                    if _p is not None:
                        kept_alts[ch_k] = _p
                rebuilt = build_ttf_font(
                    cfg,
                    master_id=master_id,
                    glyph_irs=kept_irs,
                    build_id=res.build_id,
                    weight=weight,
                    charset=charset,
                    script=resolved_style,
                    homogenize=homogenize,
                    alt_glyph_irs=kept_alts or None,
                    fallback_glyph_irs=skeleton_fallback_irs,
                    corner_dwell_gain=float(corner_dwell_gain or 0.0),
                    chisel=chisel,
                    decarve=decarve,
                    physics_prior=physics_prior,
                    style_pack=style_pack if isinstance(style_pack, dict) else None,
                    style_program=style_program,
                    style_transfer_fn=_builder_style_transfer if _tf_can_transfer else None,
                )
                glyph_irs = kept_irs
                res = rebuilt
                repo.create_font_build(
                    build_id=res.build_id,
                    master_id=master_id,
                    style=resolved_style,
                    weight=weight,
                    ttf_path=res.ttf_path,
                    glyph_count=res.compiled_count,
                    gb2312_coverage=int(res.coverage["gb2312_covered"]),
                    qa_status="pending_qa",
                    manifest_path=res.manifest_path,
                )
                sheets = render_font_qa_sheets(
                    res.ttf_path,
                    build_dir / "qa_sheets",
                    max_overview_pages=max_overview_pages,
                    glyph_irs=glyph_irs,
                    script=resolved_style,
                )
                coverage = analyze_ttf_coverage(res.ttf_path)
                near_dup_report = detect_near_duplicate_glyphs(res.ttf_path)
                coverage["near_duplicate_pairs"] = near_dup_report["near_duplicate_pairs"]
                coverage["normalized_raster_exact_groups"] = near_dup_report["exact_groups"]
                raster_check = sheets.get("raster_check") or {}
                for ch in q_chars:
                    qg = {
                        "char": ch,
                        "issues": list(structural_issues.get(ch) or []),
                        "reason": "raster_structural_quarantine",
                    }
                    quarantined_glyphs.append(qg)
                    queue.enqueue(
                        glyph_id=f"font_quarantine:{master_id}:{ch}",
                        reason="font_raster_structural_quarantined:" + ",".join(str(x) for x in qg["issues"]),
                        evidence_paths=[str(build_dir / "qa_sheets")],
                        agent_verdict_id=None,
                        metadata={"item_type": "font_raster_quarantine", "build_id": res.build_id, "master_id": master_id, "char": ch, "issues": qg["issues"]},
                    )
                    quarantined_set.add(ch)
                structural_issues = raster_check.get("structural_issues") or {}
                blank_count = int(raster_check.get("blank_count", 0))
                structural_count = int(raster_check.get("structural_failed_count", 0))
                if blank_count > 0 or structural_count == 0:
                    break

        ink_artifacts = _export_ink_artifacts(
            build_dir,
            res.manifest_path,
            glyph_irs,
            sheets,
            export_recordings=export_ink_recordings,
            export_bare_ink=export_bare_ink,
            chisel=chisel,
            decarve=decarve,
        )

        # Unified structural/energy QA on the *compiled* TTF: automatically chain
        # yanshi-fit scoring when a fit binary is available (formerly only reachable via
        # the separate `font yanshi-qa` command, which let pipeline fonts claim
        # pending_qa while real outline/topology defects existed).
        yanshi_qa_report: dict[str, Any] | None = None
        yanshi_qa_status = "skipped"
        yanshi_qa_report_path: str | None = None
        if yanshi_qa and blank_count == 0 and structural_count == 0:
            fit_bin = str(yanshi_qa_fit_bin or getattr(cfg.yanshi, "fit_bin", None) or "yanshi-fit")
            if _executable_available(fit_bin):
                try:
                    from mogu.font.yanshi_qa import attach_yanshi_qa_to_manifest, run_yanshi_font_qa

                    qa_workers = int(
                        yanshi_qa_workers
                        if yanshi_qa_workers is not None
                        else max(1, min(4, int(getattr(cfg.yanshi, "jobs", 2) or 2)))
                    )
                    yanshi_qa_report = run_yanshi_font_qa(
                        res.ttf_path,
                        out_dir=build_dir / "yanshi_qa",
                        script=resolved_style,
                        limit=int(yanshi_qa_limit),
                        fit_bin=fit_bin,
                        progress=False,
                        workers=qa_workers,
                    )
                    yanshi_qa_status = str(yanshi_qa_report.get("status") or "error")
                    yanshi_qa_report_path = str(yanshi_qa_report.get("report_path") or "")
                    attach_yanshi_qa_to_manifest(build_dir, yanshi_qa_report, repo=repo)
                    if yanshi_qa_apply and yanshi_qa_auto_repair and yanshi_qa_status == "flagged":
                        # Bounded auto-repair loop: replace flagged compiled glyphs with
                        # their script-aware L1 skeleton fallback and recompile the same
                        # build_id, then rerun yanshi_qa.  Only unrepaired flags reach the
                        # human queue below; every auto-repair is recorded in the manifest.
                        from mogu.ir.canonical import atomic_write_json as _atomic_json
                        auto_repaired: list[dict[str, Any]] = []
                        repaired_chars: set[str] = set()
                        for _ar_pass in range(3):
                            _flagged = [it for it in (yanshi_qa_report.get("results") or []) if it.get("flagged")]
                            _repairable = [
                                it for it in _flagged
                                if str(it.get("char") or "") in skeleton_fallback_irs and str(it.get("char") or "") not in repaired_chars
                            ]
                            if not _repairable or not glyph_irs:
                                break
                            _cap = max(1, min(64, int(yanshi_qa_limit)))
                            _batch = _repairable[:_cap]
                            _batch_chars = {str(it.get("char")) for it in _batch}
                            _kept_irs: list[dict[str, Any]] = []
                            _review_repair_styled: dict[str, bool] = {}
                            _replaced = 0
                            for _gir in glyph_irs:
                                _gch = str(_gir.get("char") or "")
                                if _gch in _batch_chars and _gch in skeleton_fallback_irs:
                                    _fb_prepared, _fb_styled = _styled_l1_replacement(
                                        skeleton_fallback_irs[_gch], _gch
                                    )
                                    _kept_irs.append(_fb_prepared)
                                    if _fb_styled:
                                        _review_repair_styled[_gch] = True
                                    _replaced += 1
                                else:
                                    _kept_irs.append(_gir)
                            if _replaced == 0:
                                break
                            _kept_by_char: dict[str, list[dict[str, Any]]] = {}
                            for _gir in _kept_irs:
                                _ch = str(_gir.get("char") or "")
                                if len(_ch) == 1:
                                    _kept_by_char.setdefault(_ch, []).append(_gir)
                            _kept_alts: dict[str, dict[str, Any]] = {}
                            for _ch, _vs in _kept_by_char.items():
                                _picked = _pick_alt_ir(_vs)
                                if _picked is not None:
                                    _kept_alts[_ch] = _picked
                            _rebuilt = build_ttf_font(
                                cfg,
                                master_id=master_id,
                                glyph_irs=_kept_irs,
                                physics_prior=physics_prior,
                                style_pack=style_pack if isinstance(style_pack, dict) else None,
                                style_program=style_program,
                                build_id=res.build_id,
                                weight=weight,
                                charset=charset,
                                script=resolved_style,
                                homogenize=homogenize,
                                alt_glyph_irs=_kept_alts or None,
                                fallback_glyph_irs=skeleton_fallback_irs,
                                style_transfer_fn=_builder_style_transfer if _tf_can_transfer else None,
                                corner_dwell_gain=float(corner_dwell_gain or 0.0),
                                chisel=chisel,
                                decarve=decarve,
                            )
                            glyph_irs = _kept_irs
                            res = _rebuilt
                            repo.create_font_build(
                                build_id=res.build_id, master_id=master_id, style=resolved_style,
                                weight=weight, ttf_path=res.ttf_path, glyph_count=res.compiled_count,
                                gb2312_coverage=int(res.coverage["gb2312_covered"]), qa_status="pending_qa",
                                manifest_path=res.manifest_path,
                            )
                            sheets = render_font_qa_sheets(
                                res.ttf_path, build_dir / "qa_sheets",
                                max_overview_pages=max_overview_pages, glyph_irs=glyph_irs, script=resolved_style,
                            )
                            coverage = analyze_ttf_coverage(res.ttf_path)
                            near_dup_report = detect_near_duplicate_glyphs(res.ttf_path)
                            coverage["near_duplicate_pairs"] = near_dup_report["near_duplicate_pairs"]
                            coverage["normalized_raster_exact_groups"] = near_dup_report["exact_groups"]
                            raster_check = sheets.get("raster_check") or {}
                            blank_count = int(raster_check.get("blank_count", 0))
                            structural_count = int(raster_check.get("structural_failed_count", 0))
                            structural_issues = raster_check.get("structural_issues") or {}
                            for it in _batch:
                                _ch = str(it.get("char"))
                                repaired_chars.add(_ch)
                                _rec = {
                                    "char": _ch,
                                    "action": "l1_skeleton_fallback_rebuild",
                                    "flags_before": list(it.get("flags") or []),
                                    "repair_hints": list(it.get("repair_hints") or []),
                                    "l1_style_transfer_applied": bool(_review_repair_styled.get(_ch, False)),
                                    "pass": _ar_pass + 1,
                                }
                                auto_repaired.append(_rec)
                            yanshi_qa_report = run_yanshi_font_qa(
                                res.ttf_path,
                                out_dir=build_dir / "yanshi_qa",
                                script=resolved_style,
                                limit=int(yanshi_qa_limit),
                                fit_bin=fit_bin,
                                progress=False,
                                workers=qa_workers,
                            )
                            yanshi_qa_status = str(yanshi_qa_report.get("status") or "error")
                            yanshi_qa_report_path = str(yanshi_qa_report.get("report_path") or "")
                            attach_yanshi_qa_to_manifest(build_dir, yanshi_qa_report, repo=repo)
                            for _rec in auto_repaired:
                                if _rec.get("pass") == _ar_pass + 1:
                                    _rec["flags_after"] = next(
                                        (list(new_it.get("flags") or []) for new_it in (yanshi_qa_report.get("results") or []) if str(new_it.get("char")) == _rec["char"]),
                                        [],
                                    )
                                    _rec["resolved"] = len(_rec["flags_after"]) == 0
                        if auto_repaired:
                            try:
                                _m_ar = json.loads(res.manifest_path.read_text(encoding="utf-8"))
                                _m_ar["yanshi_qa_auto_repaired"] = auto_repaired
                                _m_ar["yanshi_qa_auto_repaired_count"] = len(auto_repaired)
                                _m_ar["yanshi_qa_status"] = yanshi_qa_status
                                _atomic_json(res.manifest_path, _m_ar)
                            except Exception:
                                pass
                    if yanshi_qa_apply:
                        for item in yanshi_qa_report.get("results") or []:
                            if not item.get("flagged"):
                                continue
                            queue.enqueue(
                                glyph_id=f"font_yanshi_qa:{master_id}:{item.get('char', '?')}",
                                reason="font_yanshi_energy_flags:" + ",".join(str(x) for x in (item.get("flags") or [])),
                                evidence_paths=[str(yanshi_qa_report.get("report_path") or build_dir / "yanshi_qa")],
                                agent_verdict_id=None,
                                metadata={
                                    "item_type": "font_yanshi_qa",
                                    "build_id": res.build_id,
                                    "master_id": master_id,
                                    "char": item.get("char"),
                                    "flags": item.get("flags") or [],
                                    "repair_hints": item.get("repair_hints") or [],
                                },
                            )
                except Exception as exc:  # noqa: BLE001 - QA auxiliary stage must not crash font build
                    yanshi_qa_status = "error"
                    yanshi_qa_report = {"status": "error", "failure_reason": f"{type(exc).__name__}: {exc}"[:300]}
                    manifest_err = json.loads(res.manifest_path.read_text(encoding="utf-8"))
                    manifest_err["yanshi_qa_status"] = "error"
                    manifest_err["yanshi_qa"] = {"status": "error", "failure_reason": yanshi_qa_report["failure_reason"]}
                    atomic_write_json(res.manifest_path, manifest_err)
            else:
                yanshi_qa_status = "skipped_no_binary"
                manifest_skip = json.loads(res.manifest_path.read_text(encoding="utf-8"))
                manifest_skip["yanshi_qa_status"] = "skipped_no_binary"
                manifest_skip["yanshi_qa"] = {"status": "skipped_no_binary"}
                atomic_write_json(res.manifest_path, manifest_skip)

        near_dup_pairs = coverage.get("near_duplicate_pairs") or []
        if blank_count > 0 or structural_count > 0 or near_dup_pairs:
            qa_status = "failed"
            for blank_ch in (raster_check.get("blank_chars") or [])[:100]:
                queue.enqueue(
                    glyph_id=f"font_blank:{master_id}:{blank_ch}",
                    reason="font_raster_blank_glyph",
                    evidence_paths=[str(build_dir / "qa_sheets")],
                    agent_verdict_id=None,
                    metadata={"item_type": "font_raster_blank", "build_id": res.build_id, "master_id": master_id, "char": blank_ch},
                )
            for bad_ch, reasons in list(structural_issues.items())[:200]:
                if reasons == ["blank"]:
                    continue
                queue.enqueue(
                    glyph_id=f"font_struct:{master_id}:{bad_ch}",
                    reason="font_raster_structural_issue:" + ",".join(str(x) for x in reasons),
                    evidence_paths=[str(build_dir / "qa_sheets")],
                    agent_verdict_id=None,
                    metadata={"item_type": "font_raster_structural", "build_id": res.build_id, "master_id": master_id, "char": bad_ch, "issues": reasons},
                )
            manifest_data = json.loads(res.manifest_path.read_text(encoding="utf-8"))
            manifest_data["qa_status"] = qa_status
            manifest_data["overall_qa_status"] = qa_status
            manifest_data["qa_updated_at"] = datetime.now(timezone.utc).isoformat()
            manifest_data["raster_check"] = raster_check
            manifest_data["near_duplicate_pairs"] = near_dup_pairs
            manifest_data["normalized_raster_exact_groups"] = coverage.get("normalized_raster_exact_groups") or []
            manifest_data["qa_failure_reason"] = (
                f"blank_or_structural_glyph_defects:blank={raster_check.get('blank_chars', [])[:10]} "
                f"structural={list(structural_issues.items())[:10]} "
                f"near_duplicates={near_dup_pairs[:10]}"
            )
            for pair in near_dup_pairs[:100]:
                p_chars = pair.get("chars") or []
                queue.enqueue(
                    glyph_id=f"font_near_dup:{master_id}:{'-'.join(p_chars)}",
                    reason=f"font_raster_near_duplicate:iou={pair.get('iou')}",
                    evidence_paths=[str(build_dir / "qa_sheets")],
                    agent_verdict_id=None,
                    metadata={
                        "item_type": "font_raster_near_duplicate",
                        "build_id": res.build_id,
                        "master_id": master_id,
                        "chars": p_chars,
                        "iou": pair.get("iou"),
                        "dhash_distance": pair.get("dhash_distance"),
                    },
                )
            if quarantined_glyphs:
                manifest_data["quarantined_glyphs"] = quarantined_glyphs
            atomic_write_json(res.manifest_path, manifest_data)
            repo.update_font_qa_status(res.build_id, qa_status)
            sm.transition("failed", payload={"qa_status": qa_status, "blank_count": raster_check.get("blank_count")})
        elif render_only or (qa_provider is None and not cfg.vision.model_font_qa):
            # Persist the actual raster veto result and any quarantined glyphs for offline/manual QA.
            # Fold the chained yanshi structural QA into the release status when it ran:
            # passed -> passed_structural, flagged -> flagged, error -> pending_qa.
            if yanshi_qa_status == "passed":
                qa_status = "passed_structural"
            elif yanshi_qa_status == "flagged":
                qa_status = "flagged"
            else:
                qa_status = "pending_qa"
            manifest_data = json.loads(res.manifest_path.read_text(encoding="utf-8"))
            manifest_data["qa_status"] = qa_status
            manifest_data["overall_qa_status"] = qa_status
            manifest_data["qa_updated_at"] = datetime.now(timezone.utc).isoformat()
            manifest_data["raster_check"] = raster_check
            manifest_data["near_duplicate_pairs"] = near_dup_pairs
            manifest_data["normalized_raster_exact_groups"] = coverage.get("normalized_raster_exact_groups") or []
            if quarantined_glyphs:
                manifest_data["quarantined_glyphs"] = quarantined_glyphs
            atomic_write_json(res.manifest_path, manifest_data)
            repo.update_font_qa_status(res.build_id, qa_status)
        elif not render_only and (qa_provider is not None or cfg.vision.model_font_qa):
            sm.transition("font_qa_reviewing", payload={"build_id": res.build_id})
            prov = qa_provider or create_vlm_provider(
                cfg.vision, role="font_qa", cache_dir=cfg.vision.cache_dir, raw_log_dir=build_dir / "vlm_raw"
            )
            manifest_data = json.loads(res.manifest_path.read_text(encoding="utf-8"))
            overview_paths = [Path(p) for p in sheets["overview_paths"]]
            base_sheets = [Path(sheets["multisize_path"]), Path(sheets["vertical_path"])]
            batch_size = max(1, int(max_pages_per_qa_batch))
            page_batches = [
                overview_paths[i : i + batch_size] for i in range(0, max(1, len(overview_paths)), batch_size)
            ]
            def _run_qa_batch(args_tuple: tuple[int, list[Path]]) -> dict[str, Any]:
                b_i, ov_b = args_tuple
                return run_font_qa(
                    prov,
                    build_id=res.build_id,
                    master_id=master_id,
                    specimen_paths=base_sheets + ov_b,
                    coverage_report=coverage,
                    manifest_summary={**manifest_data, "qa_page_batch": b_i + 1, "qa_page_batches": len(page_batches)},
                    round_num=b_i + 1,
                    batch_index=b_i + 1,
                )

            max_qa_workers = max(1, int(cfg.vision.max_vlm_concurrency))
            indexed_batches = list(enumerate(page_batches))
            if max_qa_workers > 1 and len(indexed_batches) > 1:
                with ThreadPoolExecutor(max_workers=min(max_qa_workers, len(indexed_batches))) as pool:
                    batch_verdicts = list(pool.map(_run_qa_batch, indexed_batches))
            else:
                batch_verdicts = [_run_qa_batch(ib) for ib in indexed_batches]

            with repo.transaction():
                for v_batch in batch_verdicts:
                    repo.set_verdict(v_batch, evidence_dir=str(build_dir / "qa_sheets"))

            all_passed = all(v.get("verdict") == "pass" for v in batch_verdicts)
            qa_verdict = batch_verdicts[0] if all_passed else next(v for v in batch_verdicts if v.get("verdict") != "pass")
            full_cov = bool(sheets.get("full_overview_coverage", True))
            if all_passed:
                qa_status = "passed" if full_cov else "passed_sampled"
            else:
                qa_status = str(qa_verdict.get("verdict", "failed"))
            # Gate composition: a VLM visual pass cannot override a failed structural
            # yanshi energy/topology veto on the compiled outline.
            if qa_status in ("passed", "passed_sampled"):
                if yanshi_qa_status == "flagged":
                    qa_status = "flagged"
                elif yanshi_qa_status == "error":
                    qa_status = "pending_qa"

            manifest_data["qa_verdict_id"] = qa_verdict["verdict_id"]
            manifest_data["qa_batch_verdict_ids"] = [v["verdict_id"] for v in batch_verdicts]
            manifest_data["qa_status"] = qa_status
            manifest_data["overall_qa_status"] = qa_status
            manifest_data["qa_full_overview_coverage"] = full_cov
            manifest_data["qa_overview_pages_sampled"] = int(sheets.get("overview_page_count", 0))
            manifest_data["qa_total_overview_pages"] = int(sheets.get("total_overview_pages", 0))
            manifest_data["qa_updated_at"] = datetime.now(timezone.utc).isoformat()
            manifest_data["raster_check"] = raster_check
            manifest_data["near_duplicate_pairs"] = near_dup_pairs
            manifest_data["normalized_raster_exact_groups"] = coverage.get("normalized_raster_exact_groups") or []
            if quarantined_glyphs:
                manifest_data["quarantined_glyphs"] = quarantined_glyphs
            atomic_write_json(res.manifest_path, manifest_data)

            repo.update_font_qa_status(res.build_id, qa_status)
            sm.transition("published" if qa_status in ("passed", "passed_sampled") else "failed", payload={"qa_status": qa_status})

        if skeleton_bridged_count or skeleton_fallback_irs:
            try:
                _m2 = json.loads(res.manifest_path.read_text(encoding="utf-8"))
                _m2["cross_master_borrowed_count"] = cross_master_borrowed_count
                _m2["cross_char_ambiguous_filtered_count"] = cross_char_ambiguous_filtered
                _m2["l1_skeleton_bridged_count"] = skeleton_bridged_count
                _m2["l1_skeleton_fallback_available_count"] = len(skeleton_fallback_irs)
                _m2["l1_skeleton_source"] = f"layer1_categories/{resolved_style}/skeleton.jsonl"
                atomic_write_json(res.manifest_path, _m2)
            except Exception:
                pass
        # This new build is now the latest artifact for the master; older
        # build-specific review items are stale and should not stay pending.
        try:
            queue.triage_stale_builds(cfg.paths.fonts_dir)
        except Exception:
            pass
        return {
            "run_id": sm.run_id,
            "state": sm.state,
            "build_id": res.build_id,
            "ttf_path": str(res.ttf_path),
            "woff2_path": str(res.woff2_path) if res.woff2_path else None,
            "woff_path": str(res.woff_path) if res.woff_path else None,
            "manifest_path": str(res.manifest_path),
            "compiled_count": res.compiled_count,
            "cross_master_borrowed_count": cross_master_borrowed_count,
            "cross_char_ambiguous_filtered_count": cross_char_ambiguous_filtered,
            "l1_skeleton_bridged_count": skeleton_bridged_count,
            "l1_skeleton_fallback_available_count": len(skeleton_fallback_irs),
            "fallback_count": len(res.fallback_glyphs),
            "failed_count": len(res.failed_glyphs),
            "gb2312_covered": res.coverage["gb2312_covered"],
            "sheets": sheets,
            "qa_status": qa_status,
            "overall_qa_status": qa_status,
            "raster_status": "failed" if (blank_count > 0 or structural_count > 0 or near_dup_pairs) else "passed",
            "near_duplicate_pairs": near_dup_pairs,
            "near_duplicate_count": len(near_dup_pairs),
            "yanshi_qa_status": yanshi_qa_status,
            "yanshi_qa_report_path": yanshi_qa_report_path,
            "yanshi_qa_summary": (
                {
                    "status": yanshi_qa_report.get("status"),
                    "sampled_count": yanshi_qa_report.get("sampled_count"),
                    "flagged_count": yanshi_qa_report.get("flagged_count"),
                    "error_count": yanshi_qa_report.get("error_count"),
                    "mean_score": yanshi_qa_report.get("mean_score"),
                    "flagged_chars": [
                        r.get("char") for r in (yanshi_qa_report.get("results") or []) if r.get("flagged")
                    ],
                }
                if isinstance(yanshi_qa_report, dict)
                else {"status": yanshi_qa_status}
            ),
            "qa_verdict": qa_verdict,
            "quarantined_glyphs": quarantined_glyphs,
            "quarantined_count": len(quarantined_glyphs),
            "corner_dwell_gain": float(corner_dwell_gain or 0.0),
            "chisel": chisel,
            "decarve": decarve,
            "ink_recordings": ink_artifacts.get("ink_recordings"),
            "bare_transparent_exports": ink_artifacts.get("bare_transparent_exports") or [],
        }
    except Exception as exc:  # noqa: BLE001
        if sm.state not in ("published", "failed"):
            sm.transition("failed", payload={"error": str(exc)})
        raise


def run_font_pipeline_job(payload: tuple[Any, ...]) -> dict[str, Any]:
    """Top-level picklable job for parallel ``pipeline font --all-masters``.

    Each worker owns its Repository connection so SQLite reads and per-master
    build directories stay isolated; failures are returned per master instead
    of aborting the whole batch.
    """
    cfg, master_id, kwargs = payload
    repo = None
    try:
        repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
        res = run_font_pipeline(cfg, repo, master_id=str(master_id), **dict(kwargs))
        return {"ok": True, "master_id": str(master_id), "result": res}
    except Exception as exc:  # noqa: BLE001 - batch isolates per-master failures
        return {"ok": False, "master_id": str(master_id), "error": f"{type(exc).__name__}: {exc}"[:500]}
    finally:
        if repo is not None:
            repo.close()
