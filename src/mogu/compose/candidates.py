"""Candidate management: collection, dHash deduplication, and blind-ranking preparation."""

from __future__ import annotations

import json
import logging
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from mogu.ir.canonical import atomic_write_json
_log = logging.getLogger(__name__)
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


def _finite_number(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def extract_energy_fields(meta: Any) -> tuple[float, dict[str, float]]:
    """Extract (total, breakdown) from legacy mogu or real yanshi energy.json payloads.

    yanshi writes ``{"energy": {"total": ..., "struct_e": ..., "layout": ..., ...}}`` while
    older fixtures/mogu used ``{"total_energy": ..., "breakdown": {...}}``. Both are accepted.
    """
    if not isinstance(meta, dict):
        return 0.0, {}
    raw_energy = meta.get("energy")
    if isinstance(raw_energy, dict):
        t = _finite_number(raw_energy.get("total"))
        total = t if t is not None else 0.0
        breakdown: dict[str, float] = {}
        for k, v in raw_energy.items():
            if k == "total":
                continue
            fv = _finite_number(v)
            if fv is not None:
                breakdown[str(k)] = fv
        return total, breakdown
    t = _finite_number(raw_energy)
    if t is not None:
        total = t
    else:
        t2 = _finite_number(meta.get("total_energy"))
        if t2 is None:
            t2 = _finite_number(meta.get("total"))
        total = t2 if t2 is not None else 0.0
    raw_bd = meta.get("breakdown")
    if not isinstance(raw_bd, dict):
        raw_bd = {}
        for k in ("struct_e", "layout", "stroke", "radical", "smooth", "layout_e"):
            fv = _finite_number(meta.get(k))
            if fv is not None:
                raw_bd[k] = fv
    breakdown = {}
    for k, v in raw_bd.items():
        fv = _finite_number(v)
        if fv is not None:
            breakdown[str(k)] = fv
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
    except Exception as exc:
        _log.warning("Failed to parse candidate IR %s: %s", ir_path, exc)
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
    with Image.open(image_path) as im:
        img = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def dhash_similarity(h1: int, h2: int, bits: int = 64) -> float:
    dist = (h1 ^ h2).bit_count()
    return 1.0 - (dist / float(bits))


def _load_pixel_array(path: Path, size: int = 64) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((size, size)), dtype=np.float32) / 255.0


def pixel_similarity(path1: Path, path2: Path, size: int = 64) -> float:
    a = _load_pixel_array(path1, size=size)
    b = _load_pixel_array(path2, size=size)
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
    for cand_dir in sorted(p for p in out_dir.iterdir() if p.is_dir() and not p.name.startswith("_")):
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
    pixel_cache: dict[Path, np.ndarray] = {}

    def _get_pixels(p: Path) -> np.ndarray:
        arr = pixel_cache.get(p)
        if arr is None:
            arr = _load_pixel_array(p, size=64)
            pixel_cache[p] = arr
        return arr

    for rec in raw_records:
        dup_of: str | None = None
        for existing in kept:
            if dhash_similarity(rec.dhash, existing.dhash) >= similarity_threshold:
                sim = float(1.0 - np.mean(np.abs(_get_pixels(rec.render_path) - _get_pixels(existing.render_path))))
                if sim >= similarity_threshold:
                    dup_of = existing.candidate_id
                    break
        if dup_of is not None:
            rec.duplicate_of = dup_of
            duplicates.append(rec)
        else:
            kept.append(rec)

    return kept, duplicates


def _alpha_label(index: int) -> str:
    """Convert 0-based index to Excel-style alphabetical label: A..Z, AA..AZ, BA..."""
    chars: list[str] = []
    n = index
    while True:
        chars.append(chr(ord("A") + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(reversed(chars))


def anonymize_candidates_for_blind_rank(
    candidates: list[CandidateRecord],
    *,
    seed: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Randomly assign anonymous labels (A, B, C...) and strip energy scores."""
    labels = [_alpha_label(i) for i in range(len(candidates))]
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
