"""Ingest yanshi-fit run outputs (single-glyph IR or PlateIR) into Mogu v2 store and SQLite index."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from mogu.config import MoguConfig
from mogu.ingest.provenance import ProvenanceGrade
from mogu.ir.canonical import canonical_script, make_glyph_id, sha256_json
from mogu.ir.plate_adapter import is_plate_ir, split_plate_ir_to_glyph_irs
from mogu.ir.validate import ValidationError, validate_ir
from mogu.store.blobs import BlobStore
from mogu.store.repository import Repository


def compute_ingest_confidence(
    metrics: dict[str, Any] | None,
    *,
    fit_confidence: float | None = None,
) -> float:
    """Ingest confidence calibrated for real yanshi IR metrics.

    Real callig-fit IR reports `edge_chamfer_em` / `skeleton_dist_em` in the 1000-em
    coordinate space (typically ~5-30 em, not ~1 em) and `width_rel_err` ~0.2-0.6 on
    rubbings/cursive hands. The original fixed scales (12 em / 10 em / 0.25) collapsed
    every genuine fit to ~0.4, below `skeleton_min_confidence` (0.65), so real glyphs
    could never enter L1/L2 statistics even after approval. Keep visual IoU primary,
    use realistic robust scales, and blend yanshi's own fit confidence when available.
    """
    m = metrics or {}
    def _clean(v: Any, default: float) -> float:
        if v is None or isinstance(v, bool):
            return default
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return default
        return fv if math.isfinite(fv) else default

    soft_iou = _clean(m.get("soft_iou", m.get("iou", 0.0)), 0.0)
    edge_chamfer = _clean(m.get("edge_chamfer_em", 18.0), 45.0)
    skel_dist = _clean(m.get("skeleton_dist_em", 8.0), 15.0)
    width_err = _clean(m.get("width_rel_err", 0.35), 0.80)
    kin_stab_raw = m.get("kinematics_stability")
    if kin_stab_raw is None:
        kin_stab_raw = fit_confidence if fit_confidence is not None else 0.5
    kin_stab = _clean(kin_stab_raw, 0.0)

    raw = (
        0.40 * min(1.0, max(0.0, soft_iou) / 0.80)
        + 0.15 * (1.0 - min(1.0, max(0.0, edge_chamfer) / 45.0))
        + 0.15 * (1.0 - min(1.0, max(0.0, skel_dist) / 15.0))
        + 0.15 * (1.0 - min(1.0, max(0.0, width_err) / 0.80))
        + 0.15 * min(1.0, max(0.0, kin_stab))
    )
    return round(min(1.0, max(0.0, raw)), 4)


def _discover_ir_files(run_dir: Path) -> list[Path]:
    if run_dir.is_file():
        return [run_dir]
    found = sorted(run_dir.glob("**/ir.json"))
    if not found:
        found = sorted(run_dir.glob("**/*_ir.json"))
    if not found:
        found = sorted(
            p
            for p in run_dir.glob("*.json")
            if p.name not in ("evidence.json", "energy.json", "manifest.json", "crop_manifest.json")
        )
    return found


def ingest_fit_run(
    cfg: MoguConfig,
    repo: Repository,
    blobs: BlobStore,
    run_dir: str | Path,
    *,
    master_id: str,
    work_id: str,
    provenance_grade: str = ProvenanceGrade.AUTHENTIC.value,
    expected_image_sha256: str | None = None,
    run_id: str | None = None,
    allow_update: bool = False,
    target_glyph_id: str | None = None,
    source_glyph_id: str | None = None,
    roi_origin: tuple[int, int] | None = None,
    original_crop_box: dict[str, Any] | None = None,
    plate_id_override: str | None = None,
    original_image_sha256: str | None = None,
    fit_round: int | None = None,
    enqueue_topology_failures: bool = True,
) -> dict[str, Any]:
    """Validate and ingest single-glyph or PlateIR JSON files from a yanshi-fit run directory."""
    rdir = Path(run_dir)
    if not rdir.exists():
        raise FileNotFoundError(f"yanshi-fit run_dir not found: {rdir}")
    if provenance_grade not in {g.value for g in ProvenanceGrade}:
        raise ValueError(f"Invalid provenance_grade: {provenance_grade}")

    ir_files = _discover_ir_files(rdir)
    if not ir_files:
        raise FileNotFoundError(f"No IR JSON files found in {rdir}")

    rid = run_id or f"ingest_{rdir.name}"
    repo.insert_run(
        rid,
        "fit_ingest",
        status="running",
        params={"run_dir": str(rdir), "master_id": master_id, "work_id": work_id},
    )

    ingested: list[str] = []
    skipped_duplicates: list[str] = []
    low_confidence: list[str] = []
    failed_glyphs: list[dict[str, Any]] = []
    warnings: list[str] = []
    instance_counter: dict[str, int] = {}
    seen_gids_in_run: set[str] = set()
    first_glyph_err: Exception | None = None
    total_seen = 0

    try:
        with repo.transaction():
            for ir_file in ir_files:
                raw_doc = json.loads(ir_file.read_text(encoding="utf-8"))
                selected_orig_indices: list[int | None] | None = None
                if is_plate_ir(raw_doc):
                    raw_glyphs = raw_doc.get("glyphs") or []
                    raw_gid_to_idx = {
                        str(g.get("glyph_id") or ""): i for i, g in enumerate(raw_glyphs)
                    }
                    wanted = source_glyph_id or (
                        target_glyph_id if target_glyph_id and len(raw_glyphs) > 1 else None
                    )
                    if wanted:
                        matched = [
                            (i, g)
                            for i, g in enumerate(raw_glyphs)
                            if str(g.get("glyph_id") or "") == wanted
                        ]
                        if matched:
                            raw_doc = {**raw_doc, "glyphs": [g for _, g in matched]}
                            selected_orig_indices = [i for i, _ in matched]
                        elif source_glyph_id and len(raw_glyphs) > 1:
                            # Multi-glyph state: never ingest sibling glyphs into the target glyph row.
                            alt = [
                                (i, g)
                                for i, g in enumerate(raw_glyphs)
                                if target_glyph_id and str(g.get("glyph_id") or "") == target_glyph_id
                            ]
                            if alt:
                                raw_doc = {**raw_doc, "glyphs": [g for _, g in alt]}
                                selected_orig_indices = [i for i, _ in alt]
                            else:
                                raise ValidationError(
                                    f"source_glyph_id {source_glyph_id!r} not found in {ir_file} (available: {list(raw_gid_to_idx)[:6]})"
                                )
                    if selected_orig_indices is None:
                        selected_orig_indices = [
                            raw_gid_to_idx.get(str(g.get("glyph_id") or ""))
                            for g in (raw_doc.get("glyphs") or [])
                        ]
                glyph_docs = (
                    split_plate_ir_to_glyph_irs(
                        raw_doc,
                        default_master_id=master_id,
                        default_work_id=work_id,
                        default_provenance_grade=provenance_grade,
                    )
                    if is_plate_ir(raw_doc)
                    else [raw_doc]
                )

                all_pngs = sorted(ir_file.parent.glob("*.png"))
                is_multi = len(glyph_docs) > 1
                for doc_pos, ir in enumerate(glyph_docs):
                    ir["script"] = canonical_script(ir["script"])
                    prov = ir.setdefault("provenance", {})
                    prov["master_id"] = master_id
                    prov["work_id"] = work_id
                    prov["provenance_grade"] = provenance_grade
                    prov["ingest_run_id"] = rid
                    prov.setdefault("license", cfg.fonts.license)

                    ch = ir["char"]
                    idx = instance_counter.get(ch, 0)
                    instance_counter[ch] = idx + 1
                    if target_glyph_id and len(glyph_docs) == 1:
                        ir["glyph_id"] = target_glyph_id
                    elif source_glyph_id and len(glyph_docs) == 1 and target_glyph_id:
                        ir["glyph_id"] = target_glyph_id
                    elif not ir.get("glyph_id") or "/" not in str(ir["glyph_id"]) or str(ir["glyph_id"]) in seen_gids_in_run:
                        cand_gid = make_glyph_id(master_id, work_id, ch, idx)
                        while cand_gid in seen_gids_in_run:
                            idx += 1
                            instance_counter[ch] = idx + 1
                            cand_gid = make_glyph_id(master_id, work_id, ch, idx)
                        ir["glyph_id"] = cand_gid
                    seen_gids_in_run.add(str(ir["glyph_id"]))

                    src = ir.setdefault("source", {})
                    if plate_id_override:
                        src["plate_id"] = plate_id_override
                    if roi_origin is not None:
                        ox, oy = int(roi_origin[0]), int(roi_origin[1])
                        if original_image_sha256:
                            if src.get("image_sha256") and src["image_sha256"] != original_image_sha256:
                                src["refine_roi_image_sha256"] = src["image_sha256"]
                            src["image_sha256"] = original_image_sha256
                        # Shift 2x3 source_to_em affine from ROI-local to full-plate pixel coordinates:
                        # x_em = a*(x_plate - ox) + b*(y_plate - oy) + tx = a*x_plate + b*y_plate + (tx - a*ox - b*oy)
                        affine = ir.get("source_to_em") if ir.get("source_to_em") is not None else src.get("source_to_em")
                        if isinstance(affine, list) and len(affine) in (2, 3) and all(isinstance(r, list) and len(r) == 3 for r in affine):
                            a, b, tx = float(affine[0][0]), float(affine[0][1]), float(affine[0][2])
                            c, d, ty = float(affine[1][0]), float(affine[1][1]), float(affine[1][2])
                            shifted_affine = [
                                [round(a, 6), round(b, 6), round(tx - a * ox - b * oy, 4)],
                                [round(c, 6), round(d, 6), round(ty - c * ox - d * oy, 4)],
                            ]
                            if len(affine) == 3:
                                shifted_affine.append([float(v) for v in affine[2]])
                            if "source_to_em" in ir:
                                ir["source_to_em"] = shifted_affine
                            else:
                                src["source_to_em"] = shifted_affine
                        sc = src.get("source_crop")
                        if isinstance(sc, dict):
                            if all(k in sc for k in ("x", "y", "w", "h")):
                                sc["x"] = int(round(float(sc["x"]))) + ox
                                sc["y"] = int(round(float(sc["y"]))) + oy
                            elif isinstance(sc.get("crop_box"), dict) and all(k in sc["crop_box"] for k in ("x", "y", "w", "h")):
                                sc["crop_box"]["x"] = int(round(float(sc["crop_box"]["x"]))) + ox
                                sc["crop_box"]["y"] = int(round(float(sc["crop_box"]["y"]))) + oy
                            elif isinstance(sc.get("crop_box"), list) and len(sc["crop_box"]) == 4:
                                sc["crop_box"] = [
                                    int(round(float(sc["crop_box"][0]))) + ox,
                                    int(round(float(sc["crop_box"][1]))) + oy,
                                    int(round(float(sc["crop_box"][2]))),
                                    int(round(float(sc["crop_box"][3]))),
                                ]
                            elif isinstance(sc.get("bbox_px"), list) and len(sc["bbox_px"]) == 4:
                                # Preserve xywh convention; if explicit bbox_format == "xyxy" shift x1/y1 too
                                b0, b1, b2, b3 = [int(round(float(v))) for v in sc["bbox_px"]]
                                if sc.get("bbox_format") == "xyxy":
                                    sc["bbox_px"] = [b0 + ox, b1 + oy, b2 + ox, b3 + oy]
                                else:
                                    sc["bbox_px"] = [b0 + ox, b1 + oy, b2, b3]
                            elif original_crop_box is not None:
                                src["source_crop"] = dict(original_crop_box)
                        elif original_crop_box is not None:
                            src["source_crop"] = dict(original_crop_box)
                    elif original_crop_box is not None and not src.get("source_crop"):
                        src["source_crop"] = dict(original_crop_box)
                    if expected_image_sha256 and src.get("image_sha256") and src["image_sha256"] != expected_image_sha256:
                        raise ValidationError(
                            f"Source image sha256 mismatch for {ir['glyph_id']}: {src['image_sha256']} != {expected_image_sha256}"
                        )

                    total_seen += 1
                    _early_metrics = (ir.get("quality") or {}).get("metrics") or ir.get("metrics") or {}
                    if _early_metrics.get("topology_count_ok") is False or _early_metrics.get("topology_ok") is False:
                        exp_n = _early_metrics.get("expected_strokes")
                        act_n = _early_metrics.get("actual_strokes", len(ir.get("strokes") or []))
                        _topo_err = (
                            f"topology_validation_failed: expected_strokes={exp_n} actual_strokes={act_n} "
                            f"topology_count_ok={_early_metrics.get('topology_count_ok')} topology_ok={_early_metrics.get('topology_ok')}"
                        )
                        failed_entry = {
                            "glyph_id": ir.get("glyph_id"),
                            "char": ch,
                            "reason_code": "topology_validation_failed",
                            "expected_strokes": exp_n,
                            "actual_strokes": act_n,
                            "ir_path": str(ir_file),
                            "needs_refit": True,
                            "error": _topo_err,
                        }
                        failed_glyphs.append(failed_entry)
                        try:
                            repo.record_event(rid, str(ir.get("glyph_id") or ch), "topology_validation_failed", {
                                "expected_strokes": exp_n, "actual_strokes": act_n, "run_dir": str(rdir)
                            })
                        except Exception:  # noqa: BLE001
                            pass
                        if enqueue_topology_failures:
                            try:
                                from mogu.vision.queue import HumanReviewQueue

                                HumanReviewQueue(cfg.paths.review_queue_path).enqueue(
                                    glyph_id=str(ir.get("glyph_id") or f"{master_id}/{work_id}/{ch}/topology_failed"),
                                    reason=_topo_err,
                                    evidence_paths=[str(ir_file)],
                                    agent_verdict_id=None,
                                    metadata={
                                        "item_type": "topology_validation_failed",
                                        "char": ch,
                                        "expected_strokes": exp_n,
                                        "actual_strokes": act_n,
                                        "needs_refit": True,
                                        "ingest_run_id": rid,
                                        "run_dir": str(rdir),
                                    },
                                )
                            except Exception as qexc:  # noqa: BLE001
                                warnings.append(f"human_review_enqueue_failed:{ir.get('glyph_id') or ch}:{qexc}")
                        continue
                    try:
                        with repo.transaction():
                            validate_ir(ir)

                            # Collision-proof deduplication key even when crop_sha256 is empty
                            crop_sha = str(src.get("crop_sha256") or "")
                            if not crop_sha:
                                crop_sha = sha256_json(
                                    {
                                        "source_crop": src.get("source_crop") or src.get("crop_box") or ir["glyph_id"],
                                        "stroke_count": len(ir.get("strokes", [])),
                                    }
                                )[:32]
                                src["crop_sha256"] = crop_sha

                            existing = repo.find_duplicate_glyph(master_id, work_id, ch, crop_sha)
                            if existing is not None and not allow_update and not target_glyph_id:
                                skipped_duplicates.append(existing["glyph_id"])
                                continue

                            # Read metrics from quality.metrics (yanshi PlateIR) or top-level metrics
                            qual = ir.setdefault("quality", {})
                            metrics_src = qual.get("metrics") or ir.get("metrics")
                            prev_conf = qual.get("confidence")
                            fit_conf = float(prev_conf) if (isinstance(prev_conf, (int, float)) and not isinstance(prev_conf, bool) and math.isfinite(float(prev_conf))) else None
                            conf = compute_ingest_confidence(metrics_src, fit_confidence=fit_conf)
                            qual["confidence"] = conf
                            qual["accepted"] = None  # Pending Vision Fit Critic review (NEVER auto-accepted!)
                            qual.setdefault("agent_review", None)
                            if fit_round is not None:
                                qual["fit_round"] = int(fit_round)

                            ev_blobs: dict[str, str] = {}
                            safe_gid_prefix = ir["glyph_id"].replace("/", "__")
                            ev_pngs: list[Path] = []
                            for img_p in all_pngs:
                                if is_multi and not (
                                    safe_gid_prefix in img_p.name
                                    or f"u{ord(ch):04X}" in img_p.name
                                    or img_p.name.startswith(f"{ch}_")
                                    or img_p.name == "compare.png"
                                ):
                                    continue
                                ev_pngs.append(img_p)
                            orig_idx = (
                                selected_orig_indices[doc_pos]
                                if selected_orig_indices and doc_pos < len(selected_orig_indices)
                                else None
                            )
                            if orig_idx is not None:
                                gdir = ir_file.parent / "glyphs" / f"{orig_idx:03d}"
                                ev_pngs.extend(sorted(gdir.glob("*.png")))
                            seen_ev_names: set[str] = set()
                            for img_p in ev_pngs:
                                if img_p.name in seen_ev_names:
                                    continue
                                seen_ev_names.add(img_p.name)
                                digest, _ = blobs.put_file(img_p)
                                ev_blobs[img_p.name] = digest
                            if ev_blobs:
                                ir["evidence_blobs"] = ev_blobs

                            safe_name = ir["glyph_id"].replace("/", "__") + ".json"
                            dest_path = cfg.paths.glyphs_dir / master_id / work_id / safe_name
                            repo.insert_glyph(ir, dest_path, fit_run_id=rid)
                            repo.record_event(rid, ir["glyph_id"], "pending_review", {"confidence": conf, "blobs": len(ev_blobs)})
                            ingested.append(ir["glyph_id"])
                            if conf < cfg.gates.ingest_min_confidence:
                                low_confidence.append(ir["glyph_id"])
                    except ValidationError as verr:
                        if not is_multi and len(ir_files) == 1:
                            raise
                        if first_glyph_err is None:
                            first_glyph_err = verr
                        failed_glyphs.append({"glyph_id": ir.get("glyph_id"), "char": ch, "error": str(verr)})

        if total_seen > 0 and not ingested and not skipped_duplicates and first_glyph_err is not None:
            raise first_glyph_err

    except Exception as exc:
        repo.finish_run(rid, "failed", error=str(exc))
        raise

    repo.finish_run(rid, "completed")
    return {
        "run_id": rid,
        "ingested": ingested,
        "skipped_duplicates": skipped_duplicates,
        "low_confidence": low_confidence,
        "failed_glyphs": failed_glyphs,
        "warnings": warnings,
    }
