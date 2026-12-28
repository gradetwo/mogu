"""Cross-character duplicate source guard for corpus GlyphIRs.

Some upstream corpora store the same visual glyph under two different character
labels (or duplicate a glyph across variant pages).  Median aggregation and
cross-master borrowing then trust a mislabeled source twice and can emit two
visually identical glyphs or corrupt an observed skeleton.  This module renders
each source IR cheaply from its stroke centerlines, normalises the ink bbox,
and flags source glyphs whose normalised raster is near-identical to a glyph of
a *different* character.  Ambiguous sources are excluded from L1 observed
aggregation and from font borrowing instead of blindly choosing a label.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

_GUARD_SCHEMA = "mogu-cross-char-duplicate-guard/1"


def _render_ir_stroke_mask(ir: dict[str, Any], size: int = 96) -> np.ndarray:
    img = Image.new("L", (int(size), int(size)), 0)
    draw = ImageDraw.Draw(img)
    scale = float(size) / 1000.0
    for st in ir.get("strokes") or []:
        if not isinstance(st, dict):
            continue
        cl = st.get("centerline_em") or []
        if not cl:
            continue
        try:
            pts = [(float(p[0]) * scale, float(p[1]) * scale) for p in cl if p and len(p) >= 2]
        except (TypeError, ValueError, IndexError):
            continue
        if len(pts) < 1:
            continue
        widths = st.get("widths_em") or []
        try:
            w = float(np.mean([float(x) for x in widths if x is not None])) if widths else 24.0
        except (TypeError, ValueError):
            w = 24.0
        lw = max(1, int(round(max(4.0, w) * scale)))
        if len(pts) >= 2:
            draw.line(pts, fill=255, width=lw, joint="curve")
        for x, y in (pts[0], pts[-1]):
            r = max(1, lw // 2)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=255)
    return np.asarray(img, dtype=np.uint8)


def _normalize_mask(mask: np.ndarray, *, norm_size: int = 48) -> tuple[np.ndarray | None, int | None]:
    ys, xs = np.nonzero(mask > 40)
    if len(xs) == 0:
        return None, None
    crop = mask[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    inner = max(8, norm_size - 4)
    hh, ww = crop.shape[:2]
    scale = min(inner / max(1, ww), inner / max(1, hh))
    nw = max(1, int(round(ww * scale)))
    nh = max(1, int(round(hh * scale)))
    resample = getattr(Image, "Resampling", Image).BOX
    rz = np.asarray(Image.fromarray(crop.astype(np.uint8)).resize((nw, nh), resample), dtype=np.uint8)
    canvas = np.zeros((norm_size, norm_size), dtype=np.uint8)
    oy = (norm_size - nh) // 2
    ox = (norm_size - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = rz
    binary = canvas > 40
    small = np.asarray(Image.fromarray(canvas).resize((9, 8), resample), dtype=np.uint8)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    dhash = int("".join("1" if bool(b) else "0" for b in bits), 2)
    return binary, dhash


def _signature_worker(items: list[tuple[str, str, str]]) -> list[tuple[str, str, int | None, bytes | None]]:
    out: list[tuple[str, str, int | None, bytes | None]] = []
    for glyph_id, char, ir_path in items:
        try:
            with open(ir_path, "r", encoding="utf-8") as fh:
                ir = json.load(fh)
            mask = _render_ir_stroke_mask(ir)
            binary, dhash = _normalize_mask(mask)
            if binary is None or dhash is None:
                out.append((glyph_id, char, None, None))
            else:
                out.append((glyph_id, char, int(dhash), np.packbits(binary.astype(np.uint8)).tobytes()))
        except Exception:  # noqa: BLE001 - bad IRs are handled by core gates elsewhere
            out.append((glyph_id, char, None, None))
    return out


def _load_cached_report(path: Path, fingerprint: str, iou_threshold: float) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if (
            doc.get("schema") == _GUARD_SCHEMA
            and doc.get("fingerprint") == fingerprint
            and float(doc.get("iou_threshold", -1.0)) == float(iou_threshold)
        ):
            return doc
    except Exception:  # noqa: BLE001
        pass
    return None


def compute_cross_char_duplicate_sources(
    by_char_rows: dict[str, list[tuple[str, str, float]]],
    *,
    cache_path: Path,
    fingerprint: str,
    iou_threshold: float = 0.88,
    norm_size: int = 48,
    max_pairs: int = 2000,
    max_bucket_size: int = 512,
    workers: int | None = None,
) -> dict[str, Any]:
    """Return cached or freshly computed cross-character near-duplicate source report."""
    cached = _load_cached_report(cache_path, fingerprint, iou_threshold)
    if cached is not None:
        return cached

    specs: list[tuple[str, str, str]] = []
    seen_ids: set[str] = set()
    for ch, rows in by_char_rows.items():
        for glyph_id, ir_path, _w in rows:
            gid = str(glyph_id)
            if gid in seen_ids:
                continue
            seen_ids.add(gid)
            specs.append((gid, str(ch), str(ir_path)))

    sigs: list[tuple[str, str, int | None, bytes | None]] = []
    n_workers = workers
    if n_workers is None:
        import os
        n_workers = max(1, min(16, os.cpu_count() or 1))
    if n_workers > 1 and len(specs) >= 64:
        import multiprocessing as _mp
        import sys as _sys
        from concurrent.futures import ProcessPoolExecutor
        chunk = max(128, min(1024, (len(specs) + n_workers * 4 - 1) // (n_workers * 4)))
        chunks = [specs[i : i + chunk] for i in range(0, len(specs), chunk)]
        try:
            mp_ctx = _mp.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=min(n_workers, len(chunks)), mp_context=mp_ctx
            ) as pool:
                for part in pool.map(_signature_worker, chunks):
                    sigs.extend(part)
        except Exception as exc:  # noqa: BLE001 - fallback to serial
            print(
                f"[mogu.cross_char_guard] pool failed ({type(exc).__name__}: {str(exc)[:300]}); serial fallback",
                file=_sys.stderr,
                flush=True,
            )
            sigs = _signature_worker(specs)
    else:
        sigs = _signature_worker(specs)

    kept = [(gid, ch, dh, packed) for gid, ch, dh, packed in sigs if dh is not None and packed is not None]
    # Pre-unpack masks to Python int bitsets once so pair IoU is a few C-level bit ops
    # instead of allocating numpy arrays for every candidate pair.
    mask_ints = [int.from_bytes(packed, "big") for _gid, _ch, _dh, packed in kept]
    bit_counts = [m.bit_count() for m in mask_ints]

    buckets: dict[tuple[int, int], set[int]] = defaultdict(set)
    for i, (_gid, _ch, dh, _packed) in enumerate(kept):
        for k in range(4):
            buckets[(k, (int(dh) >> (16 * k)) & 0xFFFF)].add(i)

    nbytes = (norm_size * norm_size + 7) // 8
    checked: set[tuple[int, int]] = set()
    pairs: list[dict[str, Any]] = []
    ambiguous: set[str] = set()
    truncated = False
    skipped_large_buckets = 0
    max_bucket_seen = 0
    for bucket in buckets.values():
        n_bucket = len(bucket)
        if n_bucket > max_bucket_seen:
            max_bucket_seen = n_bucket
        if n_bucket < 2:
            continue
        # Degenerate dHash segments (e.g. many tiny/simple glyphs collapsing to
        # the same 16-bit prefix) would otherwise make the candidate loop
        # quadratic and blow up memory.  Genuine near-duplicates share multiple
        # segments and are still caught through the remaining small buckets.
        if n_bucket > int(max_bucket_size):
            skipped_large_buckets += 1
            continue
        ids = sorted(bucket)
        for ai in range(len(ids)):
            i = ids[ai]
            for bi in range(ai + 1, len(ids)):
                j = ids[bi]
                key = (i, j) if i < j else (j, i)
                if key in checked:
                    continue
                checked.add(key)
                gid_i, ch_i, dh_i, packed_i = kept[i]
                gid_j, ch_j, dh_j, packed_j = kept[j]
                if ch_i == ch_j:
                    continue
                try:
                    inter = (mask_ints[i] & mask_ints[j]).bit_count()
                    union = bit_counts[i] + bit_counts[j] - inter
                    iou = float(inter / max(1, union))
                except Exception:  # noqa: BLE001
                    continue
                if iou >= float(iou_threshold):
                    ambiguous.add(gid_i)
                    ambiguous.add(gid_j)
                    if len(pairs) < int(max_pairs):
                        pairs.append({
                            "chars": sorted([ch_i, ch_j]),
                            "glyph_ids": sorted([gid_i, gid_j]),
                            "iou": round(iou, 4),
                        })
                    else:
                        truncated = True
    pairs.sort(key=lambda p: (-float(p["iou"]), p["chars"], p["glyph_ids"]))
    doc = {
        "schema": _GUARD_SCHEMA,
        "fingerprint": fingerprint,
        "iou_threshold": float(iou_threshold),
        "norm_size": int(norm_size),
        "checked_glyphs": len(kept),
        "truncated": truncated,
        "max_bucket_size": int(max_bucket_size),
        "max_bucket_seen": int(max_bucket_seen),
        "skipped_large_buckets": int(skipped_large_buckets),
        "pair_count": len(pairs),
        "ambiguous_glyph_ids": sorted(ambiguous),
        "pairs": pairs,
    }
    try:
        fd_tmp_dir = cache_path.parent
        fd_tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
        tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(cache_path)
    except Exception:  # noqa: BLE001
        pass
    return doc


def load_ambiguous_source_ids(cfg: Any, script: str) -> set[str]:
    """Read L1's ambiguous source glyph set for font borrowing/filtering."""
    try:
        p = Path(cfg.paths.layer1_dir) / str(script) / "cross_char_duplicate_sources.json"
        if not p.exists():
            return set()
        doc = json.loads(p.read_text(encoding="utf-8"))
        if doc.get("schema") != _GUARD_SCHEMA:
            return set()
        return {str(x) for x in (doc.get("ambiguous_glyph_ids") or []) if x}
    except Exception:  # noqa: BLE001
        return set()
