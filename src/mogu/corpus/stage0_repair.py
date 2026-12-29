"""Stage-0 restoration helpers: make dirty-but-informative crops usable.

The Stage-0 visual gate is a *triage* signal: it tags crops that are inverted,
low contrast, blurred, tiny, noisy/fragmented or clipped.  Rather than throwing
those records away, these helpers attempt a bounded restoration and let Stage 0
re-evaluate the restored crop.  Restoration never changes the character identity
and only touches the crop pixels / binary mask; original metrics are preserved in
``metrics_json['repair']`` for auditability.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def upscale_small_crop(gray: np.ndarray, *, target_min_side: int = 72, max_scale: float = 3.0) -> tuple[np.ndarray, float]:
    """Upscale tiny crops so thinning / width sampling has sub-pixel room."""
    h, w = gray.shape[:2]
    short = max(1, min(h, w))
    if short >= target_min_side:
        return gray, 1.0
    scale = min(max_scale, float(target_min_side) / float(short))
    if scale <= 1.02:
        return gray, 1.0
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    up = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_CUBIC)
    # Mild unsharp mask to restore edge acutance lost by cubic interpolation.
    soft = cv2.GaussianBlur(up, (0, 0), 1.1)
    up = cv2.addWeighted(up, 1.35, soft, -0.35, 0)
    return up, round(scale, 3)


def _estimate_polarity(gray: np.ndarray) -> str | None:
    h, w = gray.shape[:2]
    k = max(1, min(h, w) // 48)
    ring = np.concatenate(
        [gray[:k].ravel(), gray[-k:].ravel(), gray[:, :k].ravel(), gray[:, -k:].ravel()]
    )
    med = float(np.median(ring))
    if med < 115.0:
        return "light_ink"
    if med > 150.0:
        return "dark_ink"
    return None


def enhance_gray(gray: np.ndarray, *, mode: str) -> np.ndarray:
    """Contrast/flatten/unsharp enhancement for low-contrast or soft-blur crops.

    ``mode`` is one of ``contrast``, ``blur`` or ``denoise``.  The output stays a
    regular uint8 grayscale image so the standard Stage-0 mask selector can run on
    it unchanged (polarity is preserved).
    """
    g = gray
    h, w = g.shape[:2]
    short = max(1, min(h, w))
    if mode in ("denoise", "contrast") and short >= 12:
        med = cv2.medianBlur(g, 3)
    else:
        med = g
    if mode == "blur":
        # Gently denoise then sharpen; keeps thin strokes from ringing.
        base = cv2.bilateralFilter(med, d=5, sigmaColor=28, sigmaSpace=3)
        sharp = cv2.addWeighted(base, 1.7, cv2.GaussianBlur(base, (0, 0), 1.4), -0.7, 0)
        out = np.clip(sharp, 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))
        out = clahe.apply(out)
        return _stretch_contrast(out)

    pol = _estimate_polarity(med)
    if mode == "contrast" and pol is not None and short >= 10:
        # Flatten uneven lighting/halftone with a smooth local background estimate.
        k = max(3.0, short / 9.0)
        bg = cv2.GaussianBlur(med, (0, 0), k)
        mf = med.astype(np.float32)
        bf = bg.astype(np.float32)
        if pol == "dark_ink":
            rel = (bf - mf) / np.maximum(bf, 24.0)
        else:
            rel = (mf - bf) / np.maximum(255.0 - bf, 24.0)
        rel = np.clip(rel, 0.0, 1.5) / 1.5
        # Put the flat background back at the paper/stone extreme so polarity stays obvious.
        if pol == "dark_ink":
            flat = (255.0 * (1.0 - rel)).astype(np.uint8)
        else:
            flat = (10.0 + 245.0 * rel).astype(np.uint8)
        med = flat
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    out = clahe.apply(med)
    if mode == "contrast":
        sharp = cv2.addWeighted(out, 1.45, cv2.GaussianBlur(out, (0, 0), 1.2), -0.45, 0)
        out = np.clip(sharp, 0, 255).astype(np.uint8)
    return _stretch_contrast(out)


def _stretch_contrast(gray: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.0) -> np.ndarray:
    lo = float(np.percentile(gray, low_pct))
    hi = float(np.percentile(gray, high_pct))
    if hi - lo < 8.0:
        return gray
    out = (gray.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(out, 0, 255).astype(np.uint8)


def _component_gap_to_core(labels: np.ndarray, core_lut: np.ndarray) -> cv2.typing.MatLike:
    core_px = core_lut[labels]
    return cv2.distanceTransform((~core_px).astype(np.uint8), cv2.DIST_L2, 3)


def repair_mask_specks(
    mask: np.ndarray,
    *,
    tiny_area_ratio: float = 0.0025,
    isolated_area_ratio: float = 0.012,
    isolated_gap_frac: float = 0.10,
    bbox_pad_frac: float = 0.05,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Remove paper-grain flecks while protecting genuine detached strokes/dots.

    A small component is kept when it is a plausible detached stroke: either it is
    reasonably large (>= 1.2% of ink) or it sits inside the padded glyph bounding
    box AND close to the main ink.  Isolated tiny flecks far from the glyph body
    are deleted.  Only components <= 1 tiny threshold ratio are always removed.
    """
    info: dict[str, Any] = {"removed": 0, "removed_area_ratio": 0.0}
    if not mask.any():
        return mask, info
    u = mask.astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(u, 8)
    if n <= 2:
        return mask, info
    h, w = mask.shape[:2]
    short = max(1, min(h, w))
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    total = float(areas.sum())
    if total <= 0:
        return mask, info
    main_idx = int(np.argmax(areas)) + 1
    # Core components: main + any component >= 2% ink (radicals).
    core_ids = [i for i in range(1, n) if i == main_idx or areas[i - 1] >= 0.02 * total]
    core_lut = np.zeros(n, dtype=bool)
    core_lut[core_ids] = True
    dist_to_core = _component_gap_to_core(labels, core_lut)
    # Padded bbox of core ink.
    xs = stats[core_ids, cv2.CC_STAT_LEFT]
    ys = stats[core_ids, cv2.CC_STAT_TOP]
    xr = xs + stats[core_ids, cv2.CC_STAT_WIDTH]
    yb = ys + stats[core_ids, cv2.CC_STAT_HEIGHT]
    pad = bbox_pad_frac * short
    bx0, by0 = float(xs.min()) - pad, float(ys.min()) - pad
    bx1, by1 = float(xr.max()) + pad, float(yb.max()) + pad
    remove: list[int] = []
    removed_px = 0
    for idx in range(1, n):
        if idx == main_idx:
            continue
        x, y, ww, hh, area = [int(v) for v in stats[idx]]
        area_ratio = float(area) / max(1.0, total)
        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        sub_lbl = labels[y : y + hh, x : x + ww]
        sub_dist = dist_to_core[y : y + hh, x : x + ww]
        hit = sub_lbl == idx
        gap = float(sub_dist[hit].min()) if hit.any() else float("inf")
        gap_frac = gap / float(short)
        in_box = bx0 <= cx <= bx1 and by0 <= cy <= by1
        if idx in core_ids:
            continue
        if area_ratio < tiny_area_ratio:
            remove.append(idx)
            removed_px += area
        elif area_ratio < isolated_area_ratio and not (in_box and gap_frac <= isolated_gap_frac):
            remove.append(idx)
            removed_px += area
    if not remove:
        return mask, info
    lut = np.ones(n, dtype=bool)
    lut[0] = False
    for idx in remove:
        lut[idx] = False
    cleaned = lut[labels]
    info.update(
        {
            "removed": int(len(remove)),
            "removed_area_ratio": round(float(removed_px) / max(1.0, total), 5),
        }
    )
    return cleaned, info


def repair_mask_close_fragments(mask: np.ndarray, *, ksize: int = 3) -> tuple[np.ndarray, dict[str, Any]]:
    """Bridge 1-2 px gaps in broken strokes (rubbings / faded ink)."""
    if ksize <= 1 or not mask.any():
        return mask, {"closed": False, "merged_components": 0}
    u = mask.astype(np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    closed = cv2.morphologyEx(u, cv2.MORPH_CLOSE, ker)
    # Never allow closing to reduce ink; keep original ink union closed result.
    closed = np.maximum(closed, u).astype(bool)
    before = cv2.connectedComponentsWithStats(u, 8)[0] - 1
    after = cv2.connectedComponentsWithStats(closed.astype(np.uint8), 8)[0] - 1
    return closed, {"closed": True, "merged_components": int(max(0, before - after)), "ink_gain_ratio": round(float((closed.sum() - mask.sum()) / max(1, mask.sum())), 4)}


def noise_speck_stats(mask: np.ndarray, *, core_area_ratio: float = 0.05, small_area_ratio: float = 0.012, gap_frac_min: float = 0.06, bbox_pad_frac: float = 0.05) -> dict[str, Any]:
    """Quantify speckle-like residual components (tiny, isolated from glyph body)."""
    if not mask.any():
        return {"count": 0, "area_ratio": 0.0, "largest_speck_ratio": 0.0}
    u = mask.astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(u, 8)
    if n <= 2:
        return {"count": 0, "area_ratio": 0.0, "largest_speck_ratio": 0.0}
    h, w = mask.shape[:2]
    short = max(1, min(h, w))
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    total = float(areas.sum())
    if total <= 0:
        return {"count": 0, "area_ratio": 0.0, "largest_speck_ratio": 0.0}
    main_idx = int(np.argmax(areas)) + 1
    # Treat components >= 2% ink as glyph body too (legit multiple radical/strokes).
    core_ids = [i for i in range(1, n) if i == main_idx or areas[i - 1] >= max(core_area_ratio, 0.02) * total]
    core_lut = np.zeros(n, dtype=bool)
    core_lut[core_ids] = True
    dist = _component_gap_to_core(labels, core_lut)
    xs = stats[core_ids, cv2.CC_STAT_LEFT]
    ys = stats[core_ids, cv2.CC_STAT_TOP]
    xr = xs + stats[core_ids, cv2.CC_STAT_WIDTH]
    yb = ys + stats[core_ids, cv2.CC_STAT_HEIGHT]
    pad = bbox_pad_frac * short
    bx0, by0 = float(xs.min()) - pad, float(ys.min()) - pad
    bx1, by1 = float(xr.max()) + pad, float(yb.max()) + pad
    count = 0
    speck_px = 0.0
    largest = 0.0
    for idx in range(1, n):
        if core_lut[idx]:
            continue
        x, y, ww, hh, area = [int(v) for v in stats[idx]]
        ar = float(area) / total
        if ar >= small_area_ratio:
            continue
        cx, cy = float(cents[idx][0]), float(cents[idx][1])
        sub_lbl = labels[y : y + hh, x : x + ww]
        sub_dist = dist[y : y + hh, x : x + ww]
        hit = sub_lbl == idx
        gap = float(sub_dist[hit].min()) if hit.any() else float("inf")
        gap_frac = gap / float(short)
        in_box = bx0 <= cx <= bx1 and by0 <= cy <= by1
        if (not in_box) or gap_frac > gap_frac_min:
            count += 1
            speck_px += area
            largest = max(largest, ar)
    return {"count": int(count), "area_ratio": round(speck_px / total, 4) if total > 0 else 0.0, "largest_speck_ratio": round(largest, 4)}


def fragment_profile(mask: np.ndarray, *, small_area_ratio: float = 0.01) -> dict[str, float]:
    """Describe component-size profile to distinguish legitimate multi-stroke glyphs
    (several sizeable detached stroke islands) from fragmented/noisy masks (many
    sub-1% flecks)."""
    if not mask.any():
        return {"small_area_frac": 0.0, "small_count": 0, "n_components": 0, "largest_ratio": 0.0}
    n, _labels, stats, _cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return {"small_area_frac": 0.0, "small_count": 0, "n_components": 0, "largest_ratio": 0.0}
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    total = float(areas.sum())
    if total <= 0:
        return {"small_area_frac": 0.0, "small_count": 0, "n_components": 0, "largest_ratio": 0.0}
    small_mask = areas < small_area_ratio * total
    return {
        "small_area_frac": round(float(areas[small_mask].sum()) / total, 4),
        "small_count": int(small_mask.sum()),
        "n_components": int(len(areas)),
        "largest_ratio": round(float(areas.max()) / total, 4),
    }


def detect_stripe_or_grid_artifact(
    mask: np.ndarray,
    *,
    score_threshold: float = 0.62,
    min_tall_cols: int = 6,
) -> dict[str, Any]:
    """Detect periodic vertical/horizontal stripe or rubbing-scratch artifacts.

    Distinguishes dense vertical-bar / fence artifacts (e.g. corrupted stele
    rubbings like 函/菌/痼) from legitimate multi-stroke glyphs (川/州/目) by
    requiring high periodic FFT energy in the 3..16 px band combined with
    multiple tall continuous ink columns or rows.
    """
    bin_m = (mask > 0).astype(np.float32)
    h, w = bin_m.shape[:2]
    ink_px = float(bin_m.sum())
    if h < 16 or w < 16 or ink_px < 24.0:
        return {
            "stripe_score": 0.0,
            "col_periodic_energy": 0.0,
            "row_periodic_energy": 0.0,
            "tall_cols": 0,
            "is_stripe_artifact": False,
        }

    col_profile = bin_m.mean(axis=0)
    row_profile = bin_m.mean(axis=1)

    def _periodic_energy(profile: np.ndarray) -> float:
        centered = profile - float(profile.mean())
        spec = np.abs(np.fft.rfft(centered)) ** 2
        total = float(spec[1:].sum())
        if total < 1e-8:
            return 0.0
        lo = min(6, len(spec) - 1)
        hi = min(40, len(spec))
        if hi <= lo:
            return 0.0
        return float(spec[lo:hi].sum()) / total

    col_e = _periodic_energy(col_profile)
    row_e = _periodic_energy(row_profile)
    tall_mask = col_profile > 0.68
    wide_mask = row_profile > 0.68
    tall_cols = int(np.count_nonzero(tall_mask))
    wide_rows = int(np.count_nonzero(wide_mask))
    tall_ratio = max(tall_cols / max(1, w), wide_rows / max(1, h))
    # Count high-frequency ink transitions across the middle horizontal band
    mid = bin_m[h // 4 : (3 * h) // 4, :]
    col_transitions = float(np.abs(np.diff(mid, axis=1)).sum(axis=1).mean()) if mid.size else 0.0

    def _run_stats(flags: np.ndarray) -> tuple[int, float, float]:
        idx = np.flatnonzero(flags)
        if idx.size == 0:
            return 0, 0.0, 0.0
        starts = idx[np.r_[True, np.diff(idx) > 1]]
        ends = idx[np.r_[np.diff(idx) > 1, True]]
        widths = (ends - starts + 1).astype(np.float32)
        if widths.size <= 1:
            return int(widths.size), 0.0, 0.0
        centers = (starts + ends + 1).astype(np.float32) / 2.0
        gaps = np.diff(centers)

        def _cv(x: np.ndarray) -> float:
            mean = float(x.mean())
            return float(x.std() / mean) if mean > 1e-6 else 0.0

        return int(widths.size), _cv(widths), _cv(gaps)

    tall_runs, tall_wcv, tall_gapcv = _run_stats(tall_mask)

    stripe_score = round(float(max(col_e, row_e) * 0.7 + min(1.0, tall_ratio * 2.5) * 0.3), 4)
    # Real dense seal/calligraphic glyphs often have several tall, irregularly
    # spaced vertical strokes (e.g. 沛/涤/咫); a rubbing fence artifact has many
    # uniformly sized, evenly spaced bars with high column periodicity.  Requiring
    # spacing/width regularity or a very strong tall-column ratio avoids those
    # dense-legitimate false positives while keeping the synthetic fence caught.
    regular_vertical_fence = bool(
        tall_runs >= 5
        and tall_wcv <= 0.28
        and tall_gapcv <= 0.30
        and col_e >= 0.55
        and tall_cols >= max(min_tall_cols, 8)
    )
    strong_vertical_fence = bool(
        col_e >= 0.62
        and stripe_score >= 0.72
        and tall_cols >= max(12, int(round(w * 0.30)))
    )
    dense_vertical_fence = regular_vertical_fence
    # Horizontal grids need a stricter bar count because legitimate dense
    # characters such as seal-script 圆 (囗 + 員) naturally have 6-7 wide
    # horizontal strokes and high row periodicity without being a rubbing artifact.
    horizontal_grid = bool(
        stripe_score >= 0.72 and row_e >= 0.55 and wide_rows >= max(min_tall_cols, 8)
    )
    is_artifact = bool(regular_vertical_fence or strong_vertical_fence or horizontal_grid)
    return {
        "stripe_score": stripe_score,
        "col_periodic_energy": round(col_e, 4),
        "row_periodic_energy": round(row_e, 4),
        "tall_cols": tall_cols,
        "wide_rows": wide_rows,
        "tall_runs": tall_runs,
        "col_transitions": round(col_transitions, 2),
        "dense_vertical_fence": dense_vertical_fence,
        "is_stripe_artifact": is_artifact,
    }
