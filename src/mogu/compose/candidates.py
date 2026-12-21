"""Candidate management: collection, dHash deduplication, and blind-ranking preparation."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from mogu.ir.canonical import atomic_write_json
from mogu.ir.plate_adapter import is_plate_ir, split_plate_ir_to_glyph_irs


@dataclass
class CandidateRecord:
    candidate_id: str
    ir_path: Path
    render_path: Path
    energy: float
    dhash: int
    energy_breakdown: dict[str, float]
    duplicate_of: str | None = None



def extract_energy_fields(meta: Any) -> tuple[float, dict[str, float]]:
    """Extract (total, breakdown) from legacy mogu or real yanshi energy.json payloads.

    yanshi writes ``{"energy": {"total": ..., "struct_e": ..., "layout": ..., ...}}`` while
    older fixtures/mogu used ``{"total_energy": ..., "breakdown": {...}}``. Both are accepted.
    """
    if not isinstance(meta, dict):
        return 0.0, {}
    raw_energy = meta.get("energy")
    if isinstance(raw_energy, dict):
        total = float(raw_energy.get("total", 0.0) or 0.0)
        breakdown = {
            str(k): float(v)
            for k, v in raw_energy.items()
            if k != "total" and isinstance(v, (int, float))
        }
        return total, breakdown
    if isinstance(raw_energy, (int, float)):
        total = float(raw_energy)
    else:
        total = float(meta.get("total_energy", meta.get("total", 0.0)) or 0.0)
    raw_bd = meta.get("breakdown")
    if not isinstance(raw_bd, dict):
        raw_bd = {}
        for k in ("struct_e", "layout", "stroke", "radical", "smooth", "layout_e"):
            if isinstance(meta.get(k), (int, float)):
                raw_bd[k] = meta[k]
    breakdown = {str(k): float(v) for k, v in raw_bd.items() if isinstance(v, (int, float))}
    return total, breakdown


def canonicalize_candidate_ir(
    ir_path: Path,
    *,
    out_dir: Path,
    cand_id: str,
    char: str | None = None,
) -> Path:
    """Return a single-glyph canonical IR path, splitting yanshi PlateIR candidates if needed."""
    try:
        doc = json.loads(ir_path.read_text(encoding="utf-8"))
    except Exception:
        return ir_path
    if not isinstance(doc, dict) or not is_plate_ir(doc):
        return ir_path
    glyphs = split_plate_ir_to_glyph_irs(doc)
    if not glyphs:
        return ir_path
    chosen = None
    if char:
        for g_doc in glyphs:
            if str(g_doc.get("char")) == char:
                chosen = g_doc
                break
    if chosen is None:
        chosen = glyphs[0]
    split_dir = out_dir / "_split_candidates"
    split_dir.mkdir(parents=True, exist_ok=True)
    dst = split_dir / f"{cand_id}.ir.json"
    atomic_write_json(dst, chosen)
    return dst

def compute_dhash(image_path: Path, hash_size: int = 8) -> int:
    """Compute a deterministic 64-bit difference hash (dHash) of an image."""
    img = Image.open(image_path).convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def dhash_similarity(h1: int, h2: int, bits: int = 64) -> float:
    dist = (h1 ^ h2).bit_count()
    return 1.0 - (dist / float(bits))


def pixel_similarity(path1: Path, path2: Path, size: int = 64) -> float:
    a = np.asarray(Image.open(path1).convert("L").resize((size, size)), dtype=np.float32) / 255.0
    b = np.asarray(Image.open(path2).convert("L").resize((size, size)), dtype=np.float32) / 255.0
    return float(1.0 - np.mean(np.abs(a - b)))


def collect_and_deduplicate_candidates(
    out_dir: Path,
    *,
    similarity_threshold: float = 0.98,
    char: str | None = None,
) -> tuple[list[CandidateRecord], list[CandidateRecord]]:
    """Collect candidate IR/renders from out_dir and deduplicate near-identical renders.

    When two candidates exceed `similarity_threshold` (both dHash and pixel similarity),
    keep the one with lower energy and record the other in `duplicates`.
    """
    raw_records: list[CandidateRecord] = []
    for cand_dir in sorted(p for p in out_dir.iterdir() if p.is_dir()):
        ir_path = cand_dir / "ir.json"
        render_path = cand_dir / "render.png"
        if not ir_path.exists() or not render_path.exists():
            continue
        meta_path = cand_dir / "energy.json"
        energy = 0.0
        breakdown: dict[str, float] = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
            energy, breakdown = extract_energy_fields(meta)
        ir_path = canonicalize_candidate_ir(ir_path, out_dir=out_dir, cand_id=cand_dir.name, char=char)
        raw_records.append(
            CandidateRecord(
                candidate_id=cand_dir.name,
                ir_path=ir_path,
                render_path=render_path,
                energy=energy,
                dhash=compute_dhash(render_path),
                energy_breakdown=breakdown,
            )
        )

    # Sort by ascending energy so the lower-energy candidate is always kept
    raw_records.sort(key=lambda r: (r.energy, r.candidate_id))
    kept: list[CandidateRecord] = []
    duplicates: list[CandidateRecord] = []

    for rec in raw_records:
        dup_of: str | None = None
        for existing in kept:
            if (
                dhash_similarity(rec.dhash, existing.dhash) >= similarity_threshold
                and pixel_similarity(rec.render_path, existing.render_path) >= similarity_threshold
            ):
                dup_of = existing.candidate_id
                break
        if dup_of is not None:
            rec.duplicate_of = dup_of
            duplicates.append(rec)
        else:
            kept.append(rec)

    return kept, duplicates


def anonymize_candidates_for_blind_rank(
    candidates: list[CandidateRecord],
    *,
    seed: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Randomly assign anonymous labels (A, B, C...) and strip energy scores."""
    labels = [chr(ord("A") + i) for i in range(len(candidates))]
    rng = random.Random(seed)
    order = list(candidates)
    rng.shuffle(order)

    blind_items: list[dict[str, Any]] = []
    label_to_id: dict[str, str] = {}
    for label, rec in zip(labels, order):
        label_to_id[label] = rec.candidate_id
        blind_items.append(
            {
                "label": label,
                "render_path": str(rec.render_path),
            }
        )
    return blind_items, label_to_id
