"""Canonical MakeMeAHanzi stroke-median prior (9,574 CJK glyphs, 100% GB2312).

The compressed table (``registry/reference/hanzi_medians.bin.zlib``) stores the
standard stroke centerlines, component slots and IDS structure kind for every
GB2312 character.  It is used as a *structural ground truth* to:

* supply clean component/whole-character scaffolds when observed plates are
  missing or geometrically corrupted (Hough spine fragmentation, collapsed
  radicals, mis-assigned component slots), and
* validate observed IRs before they enter the reusable component template bank,
  so a single mis-segmented plate can never poison hundreds of assembled chars.

The table is never emitted as raw final outlines: callers rescale stroke widths
and apply script-specific geometry grammar so the resulting L1 skeleton stays in
the target script's weight/proportion family.
"""

from __future__ import annotations

import bisect
import json
import math
import struct
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

_MAGIC = b"YSHZ"
_VERSION = 3
_DEFAULT_PATH = Path(__file__).resolve().parents[3] / "registry" / "reference" / "hanzi_medians.bin.zlib"

# Map YSHZ structure_kind to the IDS operator used by chassis_10k.jsonl.
_STRUCTURE_KIND_TO_OP: dict[int, str] = {
    0: "single", 1: "⿰", 2: "⿱", 3: "⿲", 4: "⿳",
    5: "⿴", 6: "⿵", 7: "⿶", 8: "⿷", 9: "⿸",
    10: "⿹", 11: "⿺", 12: "⿻",
}

# Canonical IR safe box (matches mogu.font.homogenize / builder guards).
_BOX_MIN = 70.0
_BOX_SPAN = 860.0
_NORM = 255.0


class _CanonicalDb:
    __slots__ = ("raw", "count", "cps", "offs", "payload")

    def __init__(self, path: Path | None = None) -> None:
        p = path or _DEFAULT_PATH
        raw = zlib.decompress(p.read_bytes())
        if raw[:4] != _MAGIC or struct.unpack_from("<H", raw, 4)[0] != _VERSION:
            raise ValueError("invalid hanzi_medians.bin.zlib header")
        count = struct.unpack_from("<I", raw, 8)[0]
        cps = struct.unpack_from(f"<{count}I", raw, 12)
        offs = struct.unpack_from(f"<{count}I", raw, 12 + count * 4)
        self.raw = raw
        self.count = count
        self.cps = cps
        self.offs = offs
        self.payload = 12 + count * 8

    def decode(self, ch: str) -> dict[str, Any] | None:
        if not ch or len(ch) != 1:
            return None
        cp = ord(ch)
        idx = bisect.bisect_left(self.cps, cp)
        if idx >= self.count or self.cps[idx] != cp:
            return None
        p = self.payload + self.offs[idx]
        sk = self.raw[p]
        n = self.raw[p + 1]
        p += 2
        strokes: list[dict[str, Any]] = []
        for _ in range(n):
            slot = self.raw[p]
            npts = self.raw[p + 1]
            x0, y0 = self.raw[p + 2], self.raw[p + 3]
            p += 4
            pts = [[x0, y0]]
            for _ in range(npts - 1):
                dx = struct.unpack_from("<b", self.raw, p)[0]
                dy = struct.unpack_from("<b", self.raw, p + 1)[0]
                p += 2
                pts.append([(pts[-1][0] + dx) & 0xFF, (pts[-1][1] + dy) & 0xFF])
            strokes.append({
                "slot": int(slot) if slot < 250 else 255,
                "pts": pts,
            })
        return {
            "char": ch,
            "structure_kind": sk,
            "structure_op": _STRUCTURE_KIND_TO_OP.get(sk, "single"),
            "strokes": strokes,
        }


_DB: _CanonicalDb | None = None


def get_db() -> _CanonicalDb:
    global _DB
    if _DB is None:
        _DB = _CanonicalDb()
    return _DB


def decode_canonical(ch: str) -> dict[str, Any] | None:
    """Return raw canonical MMAH record for ``ch`` (points in [0,255] y-down)."""
    return get_db().decode(ch)


@lru_cache(maxsize=16384)
def canonical_centerlines(ch: str) -> list[tuple[int, list[list[float]]]] | None:
    """Return ``(component_slot, centerline_em)`` pairs mapped into the IR safe box."""
    rec = (
        _all_records().get(ch)
        if _all_records.cache_info().currsize > 0
        else decode_canonical(ch)
    )
    if rec is None:
        return None
    out: list[tuple[int, list[list[float]]]] = []
    for st in rec["strokes"]:
        pts = [
            [_BOX_MIN + p[0] / _NORM * _BOX_SPAN, _BOX_MIN + p[1] / _NORM * _BOX_SPAN]
            for p in st["pts"]
        ]
        if len(pts) >= 2:
            out.append((int(st["slot"]), [[round(x, 2), round(y, 2)] for x, y in pts]))
    return out or None


def infer_stroke_kind(centerline: list[list[float]]) -> str:
    """Classify a canonical stroke centerline into an L1 stroke kind."""
    from mogu.stats.component_templates import infer_stroke_kind as _infer

    return _infer(centerline)


def _median_width(stroke_stats: dict[str, Any] | None, kind: str) -> float:
    try:
        st = (stroke_stats or {}).get(kind) or {}
        wm = st.get("width_mean_em") or {}
        if isinstance(wm, dict) and wm.get("median") is not None:
            return float(wm["median"])
    except (TypeError, ValueError, AttributeError):
        pass
    return 62.0


def canonical_skeleton_strokes(
    ch: str,
    stroke_stats: dict[str, Any] | None = None,
    *,
    width_scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Build L1-compatible thin stroke records from the canonical medians.

    ``width_scale`` lets callers keep the assembled scaffold slightly lighter than
    full-weight observed brush strokes, preventing local ink blobs.
    """
    lines = canonical_centerlines(ch)
    if not lines:
        return []
    out: list[dict[str, Any]] = []
    # Deterministic slot numbering: map distinct MMAH slots in order of appearance to 0..n-1.
    seen_slots: dict[int, int] = {}
    for raw_slot, pts in lines:
        if raw_slot not in seen_slots:
            seen_slots[raw_slot] = len(seen_slots)
        kind = infer_stroke_kind(pts)
        w = max(18.0, min(88.0, _median_width(stroke_stats, kind) * width_scale))
        out.append({
            "index": len(out) + 1,
            "kind": kind,
            "slot": seen_slots[raw_slot],
            "n": 0,
            "centerline_mean_em": [list(p) for p in pts],
            "centerline_std_em": 0.0,
            "width_mean_em": round(w, 2),
            "fallback": True,
            "canonical_median": True,
            "pca_modes": [],
        })
    return out


def canonical_component_bboxes(ch: str) -> dict[int, list[float]]:
    """Return per-slot bounding boxes in IR em coordinates."""
    lines = canonical_centerlines(ch)
    if not lines:
        return {}
    boxes: dict[int, list[float]] = {}
    for slot, pts in lines:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        b = [min(xs), min(ys), max(xs), max(ys)]
        if slot not in boxes:
            boxes[slot] = b
        else:
            prev = boxes[slot]
            boxes[slot] = [
                min(prev[0], b[0]), min(prev[1], b[1]),
                max(prev[2], b[2]), max(prev[3], b[3]),
            ]
    return boxes


def _rasterize_strokes(
    strokes: list[list[list[float]]],
    size: int = 64,
    width: float = 3.0,
) -> np.ndarray:
    from PIL import Image, ImageDraw

    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    scale = size / 1000.0
    for pts in strokes:
        xy = [(p[0] * scale, p[1] * scale) for p in pts]
        if len(xy) >= 2:
            draw.line(xy, fill=255, width=max(1, int(round(width))), joint="curve")
    return np.asarray(img, dtype=np.uint8) > 0


def _normalize_polylines_to_grid(
    lines: list[list[list[float]]],
    *,
    size: int = 64,
    margin: float | None = None,
    preserve_aspect: bool = True,
) -> list[list[list[float]]] | None:
    """Uniformly scale+center polylines into the raster grid (shape-only comparison).

    Observed/master glyphs are normalized to fill the em box (~900x900), while
    MakeMeAHanzi canonical medians have smaller native proportions (e.g. 口 is
    ~445x381).  Comparing raw em coordinates therefore penalizes healthy observed
    glyphs and blurs Simplified/Traditional differences.  This helper maps both
    sides by a single uniform scale + translation, preserving aspect ratio and
    topology while removing absolute em-box occupancy.
    """
    all_pts = [p for line in lines for p in line]
    if not all_pts:
        return None
    xs = [float(p[0]) for p in all_pts]
    ys = [float(p[1]) for p in all_pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    span = max(x1 - x0, y1 - y0)
    if margin is None:
        margin = float(max(2.0, size * 0.065))
    usable = max(1.0, float(size) - 2.0 * margin)
    scale_x = usable / max(1e-6, x1 - x0)
    scale_y = usable / max(1e-6, y1 - y0)
    if preserve_aspect:
        uniform = usable / span if span > 1e-6 else 1.0
        scale_x = scale_y = uniform
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    half = 0.5 * float(size)
    out: list[list[list[float]]] = []
    for line in lines:
        if len(line) < 2:
            continue
        out.append([
            [
                round((float(p[0]) - cx) * scale_x + half, 3),
                round((float(p[1]) - cy) * scale_y + half, 3),
            ]
            for p in line
        ])
    return out or None


def _rasterize_grid_strokes(
    strokes: list[list[list[float]]],
    *,
    size: int = 64,
    width: float = 3.0,
) -> np.ndarray | None:
    """Rasterize polylines already expressed in grid coordinates."""
    from PIL import Image, ImageDraw

    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    for pts in strokes:
        if len(pts) >= 2:
            draw.line([(p[0], p[1]) for p in pts], fill=255, width=max(1, int(round(width))), joint="curve")
    arr = np.asarray(img, dtype=np.uint8) > 0
    return arr if arr.any() else None


@lru_cache(maxsize=8192)
def _canonical_raster_and_edt(ch: str, size: int, width: float) -> tuple[np.ndarray, np.ndarray] | None:
    from scipy.ndimage import distance_transform_edt

    ref = canonical_centerlines(ch)
    if not ref:
        return None
    a = _rasterize_strokes([pts for _, pts in ref], size=size, width=width)
    if not a.any():
        return None
    return a, distance_transform_edt(~a)


@lru_cache(maxsize=8192)
def _canonical_normalized_raster_and_edt(
    ch: str, size: int, width: float, margin_key: int, preserve_aspect: bool = True
) -> tuple[np.ndarray, np.ndarray] | None:
    from scipy.ndimage import distance_transform_edt

    ref = canonical_centerlines(ch)
    if not ref:
        return None
    margin = float(margin_key) / 100.0 if margin_key >= 0 else None
    norm = _normalize_polylines_to_grid(
        [pts for _, pts in ref], size=size, margin=margin, preserve_aspect=preserve_aspect
    )
    if not norm:
        return None
    a = _rasterize_grid_strokes(norm, size=size, width=width)
    if a is None:
        return None
    return a, distance_transform_edt(~a)


def canonical_chamfer_distance(
    ch: str,
    strokes: list[dict[str, Any]],
    size: int = 64,
    width: float = 3.0,
    *,
    normalize: bool = False,
    preserve_aspect: bool = True,
) -> float | None:
    """Symmetric Chamfer distance (in 64px grid cells) between an IR and canonical medians.

    With ``normalize=True`` both shapes are uniformly centered/scaled to the grid
    (translation + uniform scale invariant), so healthy observed glyphs scaled to
    the em box are not rejected against smaller canonical medians and Traditional
    forms remain clearly closer to their Traditional canonical scaffold.
    """
    from scipy.ndimage import distance_transform_edt

    if not strokes:
        return None
    cand = [
        st.get("centerline_mean_em") or st.get("centerline_em") or []
        for st in strokes
    ]
    cand = [pts for pts in cand if len(pts) >= 2]
    if not cand:
        return None
    if normalize:
        margin = float(max(2.0, size * 0.065))
        cached = _canonical_normalized_raster_and_edt(
            ch, size, width, int(round(margin * 100)), preserve_aspect
        )
        if cached is None:
            return None
        a, da = cached
        norm_cand = _normalize_polylines_to_grid(
            cand, size=size, margin=margin, preserve_aspect=preserve_aspect
        )
        if not norm_cand:
            return None
        b = _rasterize_grid_strokes(norm_cand, size=size, width=width)
        if b is None:
            return None
        db = distance_transform_edt(~b)
        return float(0.5 * (da[b].mean() + db[a].mean()))
    cached = _canonical_raster_and_edt(ch, size, width)
    if cached is None:
        return None
    a, da = cached
    b = _rasterize_strokes(cand, size=size, width=width)
    if not b.any():
        return None
    db = distance_transform_edt(~b)
    return float(0.5 * (da[b].mean() + db[a].mean()))


def _stroke_polylines(strokes: list[dict[str, Any]]) -> list[list[list[float]]]:
    out: list[list[list[float]]] = []
    for st in strokes or []:
        if not isinstance(st, dict):
            continue
        pts = (
            st.get("centerline_mean_em")
            or st.get("centerline_em")
            or st.get("centerline")
            or []
        )
        clean: list[list[float]] = []
        for p in pts:
            try:
                x, y = float(p[0]), float(p[1])
            except (TypeError, ValueError, IndexError):
                continue
            if np.isfinite(x) and np.isfinite(y):
                clean.append([x, y])
        if len(clean) >= 2:
            out.append(clean)
    return out


def chamfer_distance_to_strokes(
    reference_strokes: list[dict[str, Any]],
    strokes: list[dict[str, Any]],
    size: int = 64,
    width: float = 3.0,
    *,
    normalize: bool = True,
    preserve_aspect: bool = True,
) -> float | None:
    """Symmetric Chamfer distance between two stroke lists.

    Mirrors :func:`canonical_chamfer_distance` so script-specific topology
    references (e.g. seal-rounded or cursive-linked canonical skeletons) can be
    used as drop-in structural references without touching the Kai DB.
    """
    from scipy.ndimage import distance_transform_edt

    ref = _stroke_polylines(reference_strokes)
    cand = _stroke_polylines(strokes)
    if not ref or not cand:
        return None
    if normalize:
        margin = float(max(2.0, size * 0.065))
        norm_ref = _normalize_polylines_to_grid(
            ref, size=size, margin=margin, preserve_aspect=preserve_aspect
        )
        norm_cand = _normalize_polylines_to_grid(
            cand, size=size, margin=margin, preserve_aspect=preserve_aspect
        )
        if not norm_ref or not norm_cand:
            return None
        a = _rasterize_grid_strokes(norm_ref, size=size, width=width)
        b = _rasterize_grid_strokes(norm_cand, size=size, width=width)
        if a is None or b is None:
            return None
        da = distance_transform_edt(~a)
        db = distance_transform_edt(~b)
        return float(0.5 * (da[b].mean() + db[a].mean()))
    a = _rasterize_strokes(ref, size=size, width=width)
    b = _rasterize_strokes(cand, size=size, width=width)
    if not a.any() or not b.any():
        return None
    da = distance_transform_edt(~a)
    db = distance_transform_edt(~b)
    return float(0.5 * (da[b].mean() + db[a].mean()))


def canonical_records() -> dict[str, dict[str, Any]]:
    """Decode all canonical records into a char-keyed map (cached)."""
    return _all_records()


@lru_cache(maxsize=1)
def _all_records() -> dict[str, dict[str, Any]]:
    db = get_db()
    out: dict[str, dict[str, Any]] = {}
    for cp in db.cps:
        out[chr(cp)] = db.decode(chr(cp))  # type: ignore[assignment]
    return out


def canonical_stroke_counts() -> dict[str, int]:
    return {ch: len(rec["strokes"]) for ch, rec in canonical_records().items() if rec}


_SIMP_TRAD_MAP_PATH = Path(__file__).resolve().parents[1] / "font" / "simp_trad_map.json"


@lru_cache(maxsize=1)
def simplified_traditional_map() -> dict[str, tuple[str, ...]]:
    """OpenCC Simplified->Traditional single-character map (GB2312 keys).

    The resource is a compact subset of OpenCC ``STCharacters.txt`` (Apache-2.0)
    restricted to GB2312 single characters with at least one distinct Traditional
    form.  Values are tuples because a Simplified character can map to several
    Traditional variants (e.g. 发 -> 發 / 髮).
    """
    if not _SIMP_TRAD_MAP_PATH.exists():
        return {}
    try:
        raw = json.loads(_SIMP_TRAD_MAP_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {str(k): tuple(str(v) for v in vals if len(str(v)) == 1) for k, vals in raw.items() if len(k) == 1}


def canonical_traditional_variants(ch: str) -> tuple[str, ...]:
    """Return Traditional forms of ``ch`` that exist in the canonical medians table."""
    variants = simplified_traditional_map().get(ch, ())
    if not variants:
        return ()
    records = canonical_records()
    return tuple(v for v in variants if v in records)


@lru_cache(maxsize=1)
def simplified_traditional_stroke_deltas() -> dict[str, tuple[int, int]]:
    """Simplified -> (simplified_stroke_count, traditional_stroke_count) for guards."""
    counts = canonical_stroke_counts()
    out: dict[str, tuple[int, int]] = {}
    for simp, variants in simplified_traditional_map().items():
        sn = counts.get(simp)
        if not sn:
            continue
        tns = [counts[v] for v in variants if v in counts and counts[v] != sn]
        if not tns:
            continue
        tn = max(tns)
        if tn > sn:
            out[simp] = (int(sn), int(tn))
    return out


@lru_cache(maxsize=1)
def canonical_bboxes() -> dict[str, tuple[float, float, float, float]]:
    """Whole-glyph canonical centerline bbox (x0, y0, x1, y1) in IR em units."""
    out: dict[str, tuple[float, float, float, float]] = {}
    for ch, rec in canonical_records().items():
        if not rec:
            continue
        # Use the same safe-box mapping as canonical_centerlines().
        xs: list[float] = []
        ys: list[float] = []
        for st in rec["strokes"]:
            for p in st["pts"]:
                xs.append(_BOX_MIN + p[0] / _NORM * _BOX_SPAN)
                ys.append(_BOX_MIN + p[1] / _NORM * _BOX_SPAN)
        if xs and ys:
            out[ch] = (min(xs), min(ys), max(xs), max(ys))
    return out


def canonical_bbox(ch: str) -> tuple[float, float, float, float] | None:
    return canonical_bboxes().get(ch)


@lru_cache(maxsize=1)
def canonical_ink_proxies() -> dict[str, float]:
    """Rough canonical ink area proxy (centerline length * nominal 62 UPM width)."""
    out: dict[str, float] = {}
    for ch in canonical_records():
        lines = canonical_centerlines(ch)
        if not lines:
            continue
        total = 0.0
        for _slot, pts in lines:
            for a, b in zip(pts, pts[1:]):
                total += math.hypot(b[0] - a[0], b[1] - a[1])
        out[ch] = total * 62.0
    return out


def canonical_ink_proxy(ch: str) -> float | None:
    return canonical_ink_proxies().get(ch)


def canonical_simplified_traditional_distances(
    ch: str,
    strokes: list[dict[str, Any]],
    *,
    size: int = 64,
    width: float = 3.0,
    normalize: bool = False,
    preserve_aspect: bool = True,
) -> tuple[float | None, float | None]:
    """Return symmetric Chamfer distances from ``strokes`` to Simplified/Traditional medians.

    The Simplified distance is to the canonical record of ``ch`` itself; the
    Traditional distance is the best match among its Traditional variants that
    exist in the canonical table.  Returns ``(d_simp, d_trad)`` where either
    element may be ``None`` when the corresponding canonical record is missing.
    """
    d_simp = canonical_chamfer_distance(
        ch, strokes, size=size, width=width, normalize=normalize, preserve_aspect=preserve_aspect
    )
    variants = canonical_traditional_variants(ch)
    if not variants:
        return d_simp, None
    dists = [
        canonical_chamfer_distance(
            v, strokes, size=size, width=width, normalize=normalize, preserve_aspect=preserve_aspect
        )
        for v in variants
    ]
    dists = [d for d in dists if d is not None]
    return d_simp, (min(dists) if dists else None)


def canonical_slot_count(ch: str) -> int:
    rec = decode_canonical(ch)
    if not rec:
        return 1
    slots = {s["slot"] for s in rec["strokes"] if s["slot"] < 250}
    return max(1, len(slots))


def stroke_direction_kinds(centerline: list[list[float]]) -> tuple[float, float]:
    """Return (mean angle degrees, arc/chord ratio) for a centerline."""
    if len(centerline) < 2:
        return 0.0, 1.0
    pts = np.asarray(centerline, dtype=np.float64)
    seg = np.diff(pts, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    total = float(seg_len.sum())
    dx = float(pts[-1, 0] - pts[0, 0])
    dy = float(pts[-1, 1] - pts[0, 1])
    chord = math.hypot(dx, dy)
    angle = math.degrees(math.atan2(dy, dx))
    return angle, (total / max(1e-6, chord) if chord > 1e-6 else 1.0)
