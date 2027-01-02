"""Image-derived Stage 0 screening and Stage 1 feature points for the harvested corpus.

Stage 0 measures visual quality and provenance for every harvested character crop.
Stage 1 normalises the crop, extracts a glyph skeleton/radius field, fits stroke spines
with Hough segments, and writes explicit structural / stroke / style keypoints compatible
with the legacy ``mogu_feature_points.json`` field names (schema 1.1.0 fields).

Original image binaries stay in an external cache (``corpus_images``); only metrics,
feature JSON and compressed stroke polylines are persisted to SQLite.
"""

from __future__ import annotations

from mogu.parallel import resolve_workers
import concurrent.futures
import json
import math
import os
import sqlite3
import sys
import time
import tempfile
import re
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from mogu.store.db import connect, init_db
from mogu.corpus.geometry_confidence import score_stage1_geometry
from mogu.corpus.resolution import (
    classify_resolution_tier,
    build_resolution_meta,
)
from mogu.corpus.stage0_repair import (
    detect_stripe_or_grid_artifact,
    enhance_gray,
    fragment_profile,
    repair_mask_close_fragments,
    repair_mask_specks,
    upscale_small_crop,
)
from mogu.corpus.repair_agent import (
    agent_verdict_accepted,
    review_stage0_candidate,
    run_stage0_noise_curator,
    should_run_stage0_repair_agent,
    stage0_defects,
)
from mogu.corpus.char_prior import (
    apply_char_prior_cleanup,
    build_char_prior,
    load_char_prior_snapshot,
    stage1_prior_status,
)
from mogu.corpus.stroke_geometry import (
    _path_length,
    _resample_polyline,
    disentangle_junction_graph,
    extract_merged_strokes,
    simplify_and_fit_em,
)

try:  # pragma: no cover - optional dependency with deterministic OpenCV fallback
    from skimage.morphology import skeletonize as _skimage_skeletonize

    HAS_SKIMAGE = True
except Exception:  # pragma: no cover
    _skimage_skeletonize = None
    HAS_SKIMAGE = False

SCHEMA_VERSION = "mogu-corpus-stage01/1.0"
FEATURE_SCHEMA_VERSION = "1.1.0"

# ---- calibrated Stage 0 thresholds (from 320-sample CalliTrain audit, 2026-12-22) ----
THRESHOLDS = {
    "min_crop_side_fatal": 16,
    "min_crop_side_warn": 30,
    "min_ink_ratio_fatal": 0.006,
    "sparse_ink_ratio_warn": 0.03,
    "max_ink_ratio_fatal": 0.82,
    "heavy_ink_ratio_warn": 0.62,
    "min_contrast_fatal": 10.0,
    "low_contrast_warn": 26.0,
    "min_blur_fatal": 15.0,
    "soft_blur_warn": 180.0,
    "edge_ink_warn": 0.25,
    "bbox_clip_fatal": 0.50,
    "bbox_clip_warn": 0.02,
    "fragmented_largest_ratio_warn": 0.35,
    "fragmented_min_components": 3,
    "many_components_warn": 14,
    "sparse_bbox_fill_warn": 0.06,
}

# ---- Stage 1 normalisation constants ----
# Unified high-resolution normalisation canvas (512x512 with a 480px tight-ink box).
# All pixel-based skeleton thresholds are expressed relative to the legacy 128px
# canvas via RES_SCALE so behaviour remains resolution-invariant.
CANVAS = 512
INNER = 480
PAD = (CANVAS - INNER) // 2
RES_SCALE = INNER / 108.0
MASK_MAX_SIDE = 512
SAMPLE_TS = [i / 11.0 for i in range(12)]
BODY_TS = [i / 9.0 for i in range(1, 9)]
MAX_STROKES = 16
PROVENANCE_ELIGIBLE = ("authentic", "copy_A")

_WORKER: dict[str, Any] = {}
# Populated once in the parent before forking Stage-0/1 workers so a 750k-row visual
# grade registry is parsed only once and inherited copy-on-write on Linux.
_STAGE0_VISUAL_GRADE_MAP: dict[str, dict[str, Any]] = {}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _round1(v: float) -> float:
    return round(float(v), 1)


# ---------------------------------------------------------------------------
# image loading / crop helpers
# ---------------------------------------------------------------------------
def load_gray_image(path: str | Path) -> np.ndarray | None:
    """Load an image as uint8 grayscale, compositing transparent PNGs onto white paper.

    JPEG EXIF orientation is honoured (Pillow ``exif_transpose``) because ``cv2.imread``
    ignores the Orientation tag; a handful of source scans carry Orientation=2 (mirror)
    or 6/8 (90/270 deg rotation) and must be corrected before bbox cropping.
    """
    p = str(path)
    orient = 1
    if p.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff")):
        try:
            from PIL import Image

            with Image.open(p) as _im:
                orient = int(_im.getexif().get(274, 1) or 1)
        except Exception:  # noqa: BLE001 - EXIF is optional metadata
            orient = 1
    if orient != 1:
        try:
            from PIL import Image, ImageOps

            with Image.open(p) as _im:
                fixed = ImageOps.exif_transpose(_im)
                if fixed.mode in ("RGBA", "LA", "P"):
                    rgba = fixed.convert("RGBA")
                    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    bg.alpha_composite(rgba)
                    return np.asarray(bg.convert("L"), dtype=np.uint8)
                return np.asarray(fixed.convert("L"), dtype=np.uint8)
        except Exception:  # noqa: BLE001 - fall back to raw cv2 decode
            pass
    arr = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if arr is None:
        return None
    if arr.ndim == 2:
        return arr.astype(np.uint8, copy=False)
    if arr.shape[2] == 4:
        alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
        rgb = arr[:, :, :3].astype(np.float32)
        comp = np.clip(rgb * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
        return cv2.cvtColor(comp, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2GRAY)


def crop_with_bbox(
    gray: np.ndarray,
    bbox_norm: list[float] | None,
) -> tuple[np.ndarray, float, tuple[int, int, int, int] | None]:
    """Return (crop, bbox_clip_ratio, clipped_bbox_px)."""
    h, w = gray.shape[:2]
    if not bbox_norm or len(bbox_norm) != 4:
        return gray, 0.0, None
    try:
        x0f, y0f, x1f, y1f = [float(v) for v in bbox_norm]
    except Exception:
        return gray, 1.0, None
    if not all(math.isfinite(v) for v in (x0f, y0f, x1f, y1f)):
        return gray, 1.0, None
    ox0, oy0, ox1, oy1 = int(round(x0f * w)), int(round(y0f * h)), int(round(x1f * w)), int(round(y1f * h))
    orig_w, orig_h = max(0, ox1 - ox0), max(0, oy1 - oy0)
    cx0, cy0 = max(0, min(w, ox0)), max(0, min(h, oy0))
    cx1, cy1 = max(0, min(w, ox1)), max(0, min(h, oy1))
    if orig_w <= 0 or orig_h <= 0:
        return np.zeros((0, 0), dtype=np.uint8), 1.0, (cx0, cy0, cx1, cy1)
    clipped_area = max(0, cx1 - cx0) * max(0, cy1 - cy0)
    clip_ratio = 1.0 - clipped_area / float(orig_w * orig_h)
    crop = gray[cy0:cy1, cx0:cx1]
    return crop, max(0.0, min(1.0, clip_ratio)), (cx0, cy0, cx1, cy1)


# ---------------------------------------------------------------------------
# Stage 0 visual screening
# ---------------------------------------------------------------------------
def _mask_component_stats(mask: np.ndarray) -> tuple[int, int, float, int]:
    """Return ``(total_components, significant_components, largest_ratio, ink_px)``."""
    total_px = int(mask.sum())
    if total_px <= 0:
        return 0, 0, 0.0, 0
    n, _labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return 0, 0, 0.0, total_px
    areas = stats[1:, cv2.CC_STAT_AREA]
    significant = int(np.count_nonzero(areas >= max(3, int(total_px * 0.005))))
    largest_ratio = float(areas.max()) / max(1, total_px)
    return int(len(areas)), significant, largest_ratio, total_px


def _background_normalized_ink_mask(mg: np.ndarray, polarity: str) -> np.ndarray:
    """Estimate paper/stone background and threshold ink relative to it.

    Global Otsu over the whole crop captures halftone/paper grain as hundreds of
    isolated ink specks when the crop is small or the paper texture is rough (classic
    ``CalliTrain`` row 949 style scans).  A large morphological background estimate
    followed by delta-Otsu keeps solid ink interiors while removing textured
    background, then a 3x3 open/close and relative component filter removes residual
    flecks without harming real dots (typically >0.5% of ink area).

    Median prefilter + wide Gaussian baseline (instead of a raw max/min filter) is
    critical for speckled paper: dense bright paper flecks otherwise dominate a
    large dilate and turn the whole page into "ink" (which used to invert dark
    glyphs to light).
    """
    h, w = mg.shape[:2]
    if min(h, w) < 6 or mg.size < 64:
        return np.zeros(mg.shape, dtype=bool)
    k = int(max(9, min(h, w) * 0.22)) | 1
    k = max(3, min(k, (min(h, w) // 2) * 2 - 1))
    med_cap = 5 if min(h, w) < 64 else 7
    med_k = max(3, min(med_cap, (min(h, w) // 2) * 2 - 1))
    med = cv2.medianBlur(mg, int(med_k))
    # A wide Gaussian is the robust local paper/stone baseline.  Morphological
    # dilation/closing was too easily saturated by bright speckles on rough paper
    # (whole page became "background"), while opening failed on light ink.
    bg = cv2.GaussianBlur(med, (0, 0), max(1.0, k / 2.0))
    if polarity == "light_ink":
        diff = med.astype(np.float32) - bg.astype(np.float32)
    else:
        diff = bg.astype(np.float32) - med.astype(np.float32)
    diff8 = np.clip(diff, 0.0, 255.0).astype(np.uint8)
    if int(diff8.max()) < 6:
        return np.zeros(mg.shape, dtype=bool)
    thr, _ = cv2.threshold(diff8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cut = max(float(thr), 5.0)
    m = diff8 > cut
    u = m.astype(np.uint8) * 255
    ker3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    u = cv2.morphologyEx(u, cv2.MORPH_OPEN, ker3)
    u = cv2.morphologyEx(u, cv2.MORPH_CLOSE, ker3)
    m = u > 0
    total = int(m.sum())
    if total <= 0:
        return m
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n <= 1:
        return m
    min_area = max(5, int(total * 0.0025))
    keep_idx = [i for i in range(1, n) if int(stats[i, cv2.CC_STAT_AREA]) >= min_area]
    if not keep_idx:
        return np.zeros(mg.shape, dtype=bool)
    lut = np.zeros(n, dtype=bool)
    lut[keep_idx] = True
    return lut[labels]


def _ink_candidate_quality(m: np.ndarray) -> float:
    """Rank candidate ink masks by glyph coherence, not border contact.

    Textured paper scattered around a dark glyph can make the anti-polarity
    mask look attractive to the legacy border-penalty score even though it is
    hundreds of tiny paper-grain flecks.  Prefer masks with one/few coherent
    components, plausible coverage and low border dominance.
    """
    ir = float(m.mean())
    if ir < 0.004:
        return 10.0 + (0.004 - ir) * 100.0
    n_comp, sig, lr, _ink = _mask_component_stats(m)
    er = float(m[:2].mean() + m[-2:].mean() + m[:, :2].mean() + m[:, -2:].mean()) / 4.0
    score = (
        (1.0 - min(1.0, lr)) * 1.4
        + min(sig, 12) * 0.045
        + max(0.0, er - 0.45) * 1.2
        + er * 0.15
        + abs(ir - 0.22) * 0.8
        + max(0.0, 0.05 - ir) * (21.0 if (sig <= 4 and lr >= 0.70) else 60.0)
        + min(int(n_comp), 60) * 0.005
    )
    if ir > 0.62:
        score += 2.5 + (ir - 0.62) * 4.0
    elif ir > 0.52:
        score += 0.7
    if er > 0.65 and ir > 0.38:
        score += 0.8
    return float(score)


def _border_background_median(mg: np.ndarray) -> float:
    """Median gray of the outer ring: estimates the paper/stone surface polarity.

    Calligraphy crops are tight around the glyph, so the glyph ink is a minority of
    the image and the crop border is dominated by the writing surface.  A white-on-
    black stele rubbing therefore has a dark border (ink must be ``light_ink``), while
    ordinary ink-on-paper has a bright border (ink must be ``dark_ink``).  Using this
    prior prevents the candidate scorer from choosing the dark background as "ink" on
    rubbings (which used to paste the whole inverted background into the glyph).
    """
    h, w = mg.shape[:2]
    k = max(1, min(h, w) // 48)
    ring = np.concatenate(
        [mg[:k].ravel(), mg[-k:].ravel(), mg[:, :k].ravel(), mg[:, -k:].ravel()]
    )
    return float(np.median(ring))


def _select_ink_mask_details(
    gray: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, str, dict[str, Any]]:
    """Like :func:`_select_ink_mask` but also report binarisation diagnostics."""
    h, w = gray.shape[:2]
    if max(h, w) > MASK_MAX_SIDE:
        sc = MASK_MAX_SIDE / max(h, w)
        nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
        mg = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        mg = gray
    # Keep the sharpness threshold calibrated to the legacy 192px metric scale;
    # otherwise raising MASK_MAX_SIDE to 512 changes Laplacian variance purely due
    # to sampling density and shifts Stage-0 grades.
    if max(gray.shape[:2]) > 192:
        bsc = 192.0 / max(gray.shape[:2])
        mg_blur = cv2.resize(
            gray,
            (max(1, int(round(gray.shape[1] * bsc))), max(1, int(round(gray.shape[0] * bsc)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        mg_blur = gray
    blur = float(cv2.Laplacian(mg_blur, cv2.CV_64F).var())
    contrast = float(mg.std())
    if float(mg.max()) - float(mg.min()) < 8.0:
        return mg, np.zeros(mg.shape, dtype=bool), blur, contrast, "flat", {"binarization": "flat"}
    bg_med = _border_background_median(mg)
    p5_mg, p95_mg = float(np.percentile(mg, 5)), float(np.percentile(mg, 95))
    # White-on-black stele rubbings have a genuinely dark stone border (bg_med < 70)
    # or bright carved ink standing strongly above a dark-grey border; aged/laid paper
    # with tight dark strokes touching the border can have bg_med in 70..115 without
    # being a light-ink rubbing.
    if bg_med < 70.0 or (bg_med < 115.0 and (p95_mg - bg_med) > 1.35 * max(1.0, bg_med - p5_mg)):
        border_pol = "light_ink"
    elif bg_med > 150.0:
        border_pol = "dark_ink"
    else:
        border_pol = None
    thr_val, _ = cv2.threshold(mg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = mg <= thr_val
    light = mg > thr_val

    def score(m: np.ndarray) -> float:
        ir = float(m.mean())
        if ir < 0.004 or ir > 0.78:
            return 99.0 + abs(ir - 0.20)
        er = float(m[:2].mean() + m[-2:].mean() + m[:, :2].mean() + m[:, -2:].mean()) / 4.0
        return er * 2.0 + abs(ir - 0.22) * 0.4 + (0.3 if ir > 0.55 else 0.0)

    sd, sl = score(dark), score(light)
    if border_pol == "light_ink":
        m, pol = light, "light_ink"
    elif border_pol == "dark_ink":
        m, pol = dark, "dark_ink"
    elif sd <= sl:
        m, pol = dark, "dark_ink"
    else:
        m, pol = light, "light_ink"
    if score(m) >= 99.0 and min(sd, sl) < 99.0:
        m, pol = (dark, "dark_ink") if sd <= sl else (light, "light_ink")

    n0, sig0, lr0, ink0 = _mask_component_stats(m)
    mode = "otsu"
    n1 = n0
    polarity_guard: dict[str, Any] | None = None
    # Switch to background-normalized binarisation only when global Otsu looks
    # fragmented/noisy, and accept the candidate only when it preserves the main ink
    # mass.  Clean crops keep byte-identical masks to previous pipeline revisions.
    noisy = (n0 > 12) or (sig0 > 6) or (lr0 < 0.55) or (ink0 > 0.50 * mg.size)
    er0 = float(m[:2].mean() + m[-2:].mean() + m[:, :2].mean() + m[:, -2:].mean()) / 4.0
    ir0 = float(ink0) / max(1, mg.size)
    if pol == "light_ink" and (noisy or er0 > 0.35 or ir0 < 0.06):
        # Legacy border-penalty scoring can invert tightly cropped dark glyphs on
        # textured paper (it selects the paper-grain as "light_ink").  For noisy
        # or border-heavy light-ink candidates compare both polarities and both
        # binarisers by glyph coherence before committing to a mask.
        candidates: dict[str, tuple[np.ndarray, str]] = {
            "otsu_dark": (dark, "dark_ink"),
            "otsu_light": (light, "light_ink"),
            "bg_dark": (_background_normalized_ink_mask(mg, "dark_ink"), "dark_ink"),
            "bg_light": (_background_normalized_ink_mask(mg, "light_ink"), "light_ink"),
        }
        raw_scores: dict[str, float] = {}
        for name, (cm, _cp) in candidates.items():
            val = _ink_candidate_quality(cm)
            # Background-polarity prior: the crop border is mostly paper/stone, so a
            # candidate whose "ink" polarity matches the dark border is almost surely
            # the inverted background (stele rubbings).  Penalise contradictions heavily.
            if border_pol is not None and _cp != border_pol:
                val += 2.0
            raw_scores[name] = val
        scores = {name: round(val, 4) for name, val in raw_scores.items()}
        best_name = min(raw_scores, key=lambda name: (raw_scores[name], 0 if name == "bg_" + pol else 1))
        best_m, best_pol = candidates[best_name]
        orig_score = raw_scores["otsu_light"]
        switched = bool(best_name != "otsu_light" and raw_scores[best_name] + 1e-6 < orig_score)
        if switched:
            m, pol = best_m, best_pol
            n1, _sig1, _lr1, _ink1 = _mask_component_stats(m)
            mode = "background_normalized" if best_name.startswith("bg_") else "otsu"
        polarity_guard = {
            "decided": best_name if switched else ("otsu_" + pol),
            "chosen": best_name if switched else ("otsu_" + pol),
            "switched": switched,
            "candidate_scores": scores,
            "original_polarity": "light_ink",
        }
    elif noisy and pol != "flat":
        cand = _background_normalized_ink_mask(mg, pol)
        cn1, sig1, lr1, ink1 = _mask_component_stats(cand)
        if (
            ink1 > 0
            and 0.004 <= (ink1 / max(1, mg.size)) <= 0.60
            and (ink0 <= 0 or float(lr1) >= 0.55 * max(float(lr0), 1e-6))
            and ink1 >= 0.25 * max(1, ink0)
            and (cn1 < n0 or sig1 < sig0)
            and lr1 >= 0.55
        ):
            m = cand
            n1 = cn1
            mode = "background_normalized"
    meta = {
        "binarization": mode,
        "raw_components": n0,
        "raw_significant_components": sig0,
        "raw_largest_component_ratio": round(float(lr0), 4),
        "selected_components": n1,
        "border_bg_median": round(bg_med, 2),
        "border_polarity_prior": border_pol,
    }
    if polarity_guard is not None:
        meta["polarity_guard"] = polarity_guard
    return mg, m, blur, contrast, pol, meta


def _select_ink_mask(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, str]:
    """Downscale for metrics, choose dark-ink vs light-ink polarity, return mask."""
    mg, m, blur, contrast, pol, _meta = _select_ink_mask_details(gray)
    return mg, m, blur, contrast, pol


def _strip_isolated_border_fragments(mask: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Remove small ink components clipped by the crop border and far from the main glyph.

    OCR character boxes occasionally include a sliver of the neighbouring glyph or
    the adjacent line (e.g. a stray bottom dot under ``火``).  The main glyph stays
    one dominant connected component; such a sliver is a small border-touching
    component separated from the main body by a clear ink-free gap.  Real detached
    strokes (``主``/``心``/``灬``) normally live inside the glyph body and are not
    clipped at the crop edge; requiring all three conditions keeps them intact.

    Returns ``(cleaned_mask, info)`` where ``info`` reports removed component count,
    removed ink fraction and maximum gap (fraction of the crop's shorter side).
    """
    total_px = int(mask.sum())
    if total_px <= 0:
        return mask, {"removed": 0, "area_ratio": 0.0, "max_gap_frac": 0.0}
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 2:
        return mask, {"removed": 0, "area_ratio": 0.0, "max_gap_frac": 0.0}
    areas = stats[1:, cv2.CC_STAT_AREA]
    main_idx = int(np.argmax(areas)) + 1
    main_area = int(areas[main_idx - 1])
    # Multi-component glyphs (三/川/心 with top/bottom balance) are left untouched.
    if main_area / max(1, total_px) < 0.55:
        return mask, {"removed": 0, "area_ratio": 0.0, "max_gap_frac": 0.0}
    h, w = mask.shape[:2]
    shorter = max(1, min(h, w))
    gap_min = max(2.0, 0.06 * shorter)
    dist_to_main = cv2.distanceTransform((labels != main_idx).astype(np.uint8), cv2.DIST_L2, 3)
    max_area = 0.12 * total_px
    remove_idx: list[int] = []
    removed_px = 0
    max_gap_frac = 0.0
    for idx in range(1, n):
        if idx == main_idx:
            continue
        x, y, ww, hh, area = [int(v) for v in stats[idx]]
        if area > max_area:
            continue
        touches_border = x <= 0 or y <= 0 or x + ww >= w or y + hh >= h
        if not touches_border:
            continue
        sub_lbl = labels[y : y + hh, x : x + ww]
        sub_dist = dist_to_main[y : y + hh, x : x + ww]
        gap = float(sub_dist[sub_lbl == idx].min())
        if gap < gap_min:
            continue
        remove_idx.append(idx)
        removed_px += area
        max_gap_frac = max(max_gap_frac, gap / shorter)
    if not remove_idx:
        return mask, {"removed": 0, "area_ratio": 0.0, "max_gap_frac": 0.0}
    lut = np.ones(n, dtype=bool)
    lut[0] = False
    for idx in remove_idx:
        lut[idx] = False
    cleaned = lut[labels]
    return cleaned, {
        "removed": int(len(remove_idx)),
        "area_ratio": round(float(removed_px) / max(1, total_px), 5),
        "max_gap_frac": round(float(max_gap_frac), 4),
    }


def _strip_border_frame_lines(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Clear thin solid frame/border lines glued to the crop edge (scan borders, rubbings frames).

    A real stroke does not fill an entire border row/column at the very edge of a loose
    character crop; when the first 1-4 px band is >55% ink across the full span it is a
    page/scan frame line, not part of the glyph.
    """
    h, w = mask.shape[:2]
    if h < 12 or w < 12 or not mask.any():
        return mask, 0
    orig_ink = int(mask.sum())
    cleared = 0
    out = mask.copy()
    max_scan_h = max(5, min(14, int(round(h * 0.12))))
    max_thick_h = max(3, min(6, int(round(h * 0.06))))
    for _side in range(2):  # top / bottom (handles both edge-flush and slightly inset frame bars)
        band = out[:max_scan_h] if _side == 0 else out[-max_scan_h:][::-1]
        fracs = band.mean(axis=1)
        # Skip leading whitespace up to 4 px to catch inset page/box frame lines (e.g. 雀/鬟/露)
        start = 0
        while start < min(5, len(fracs) - 2) and fracs[start] < 0.05:
            start += 1
        thresh = 0.55 if start == 0 else 0.72
        run = start
        while run < len(fracs) and fracs[run] > thresh:
            run += 1
        thick = run - start
        if 1 <= thick <= max_thick_h and run < len(fracs) and fracs[run] < 0.35:
            if _side == 0:
                cleared += int(out[start:run].sum()); out[start:run] = False
            else:
                cleared += int(out[h - run : h - start].sum()); out[h - run : h - start] = False
    max_scan_w = max(5, min(14, int(round(w * 0.12))))
    max_thick_w = max(3, min(6, int(round(w * 0.06))))
    for _side in range(2):  # left / right
        band = out[:, :max_scan_w] if _side == 0 else out[:, -max_scan_w:][:, ::-1]
        fracs = band.mean(axis=0)
        start = 0
        while start < min(5, len(fracs) - 2) and fracs[start] < 0.05:
            start += 1
        thresh = 0.55 if start == 0 else 0.72
        run = start
        while run < len(fracs) and fracs[run] > thresh:
            run += 1
        thick = run - start
        if 1 <= thick <= max_thick_w and run < len(fracs) and fracs[run] < 0.35:
            if _side == 0:
                cleared += int(out[:, start:run].sum()); out[:, start:run] = False
            else:
                cleared += int(out[:, w - run : w - start].sum()); out[:, w - run : w - start] = False
    if cleared and int(out.sum()) < int(orig_ink * 0.5):
        return mask, 0
    return out, cleared


def _cleanup_mask(mask: np.ndarray) -> tuple[np.ndarray, int, int, float]:
    """Remove specks and boundary fragments; return mask, total, significant, largest ratio."""
    u = mask.astype(np.uint8) * 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats(u, 8)
    total_px = int(mask.sum())
    if n <= 1 or total_px <= 0:
        return mask, 0, 0, 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    significant = int(np.count_nonzero(areas >= max(3, int(total_px * 0.005))))
    largest_ratio = float(areas.max()) / max(1, total_px)
    # Suppress paper-grain specks (<0.15% ink area).  Keep every larger component
    # (including detached dots and strokes touching the crop edge): a real short stroke
    # can be <1% of the glyph's ink mass, and the background-normalised path already
    # removes neighbour/paper fragments before this conservative pass.
    min_area = max(3, int(total_px * 0.0015))
    keep_idx = [idx for idx in range(1, n) if int(stats[idx, cv2.CC_STAT_AREA]) >= min_area]
    if not keep_idx:
        keep_idx = [int(np.argmax(areas)) + 1]
    if len(keep_idx) == len(areas):
        return mask, int(len(areas)), significant, largest_ratio
    lut = np.zeros(n, dtype=np.uint8)
    lut[keep_idx] = 1
    cleaned = lut[labels].astype(bool)
    return cleaned, int(len(areas)), significant, largest_ratio


def _quality_from_source_meta(source_meta: dict[str, Any]) -> str | None:
    q = source_meta.get("quality")
    if q is None:
        return None
    qs = str(q).strip().lower()
    return qs if qs in ("blurry", "clear", "missing") else None


def _provenance_class(dataset_id: str | None, source_meta: dict[str, Any]) -> str:
    ds = str(dataset_id or "")
    raw = source_meta.get("provenance_class") or source_meta.get("provenance")
    if raw in ("authentic", "copy_A", "copy_B", "synthetic"):
        return str(raw)
    if ds == "Tongji209/HCSU":
        subset = str(source_meta.get("subset") or "").lower()
        if subset == "tie":
            return "copy_A"  # 法帖拓本/摹刻本, still a high-fidelity historical reference
        if subset == "bei":
            return "authentic"
    if ds in ("gtang666/CalliTrain", "gtang666/CalliBench"):
        return "authentic"
    return "authentic"


def _failed_stage0_row(
    record: sqlite3.Row,
    *,
    provenance_class: str,
    defect: str,
    image_w: int | None,
    image_h: int | None,
    now: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metrics = {"thresholds_version": "stage0-v1", "error": defect}
    if extra:
        metrics.update(extra)
    return {
        "record_id": record["record_id"],
        "source_id": record["source_id"],
        "dataset_id": record["dataset_id"],
        "char": record["char"],
        "provenance_class": provenance_class,
        "quality_grade": "C",
        "clarity_score": 0.0,
        "damage_score": 1.0,
        "visual_gate_status": "FAIL",
        "production_eligible": 0,
        "reference_only": 0,
        "defect_tags_json": _json_compact([defect]),
        "crop_px_w": 0,
        "crop_px_h": 0,
        "image_width": image_w,
        "image_height": image_h,
        "ink_ratio": 0.0,
        "edge_ink_ratio": 0.0,
        "blur_score": 0.0,
        "contrast": 0.0,
        "ink_components": 0,
        "bbox_clip_ratio": 1.0 if defect == "bbox_invalid" else 0.0,
        "metrics_json": _json_compact(metrics),
        "created_at": now,
    }


def _stage0_assemble(
    crop_shape: tuple[int, int],
    mask: np.ndarray,
    *,
    metrics_gray: np.ndarray,
    blur: float,
    contrast: float,
    polarity: str,
    mask_meta: dict[str, Any],
    border_fragment_info: dict[str, Any],
    prior_info: dict[str, Any],
    total_comps: int,
    sig_comps: int,
    largest_ratio: float,
    ink_px: int,
    bbox_clip_ratio: float,
    source_meta: dict[str, Any],
    dataset_id: str | None,
    image_w: int | None,
    image_h: int | None,
    mask_repair_info: dict[str, Any] | None = None,
    resolved_source_quality: bool = False,
) -> dict[str, Any]:
    h, w = crop_shape
    prior_conflict = prior_info.get("prior_decision") == "protected_over_budget_conflict"
    ink_ratio = float(ink_px) / max(1, mask.size)
    if ink_px > 0:
        border = np.concatenate([mask[:2].ravel(), mask[-2:].ravel(), mask[:, :2].ravel(), mask[:, -2:].ravel()])
        edge_ratio = float(border.mean())
        ys, xs = np.nonzero(mask)
        bw = int(xs.max() - xs.min() + 1)
        bh = int(ys.max() - ys.min() + 1)
        bbox_fill = float(bw * bh) / max(1, mask.size)
    else:
        edge_ratio = 0.0
        bbox_fill = 0.0
    min_side = min(h, w)
    src_quality = _quality_from_source_meta(source_meta)

    fatal: list[str] = []
    warnings: list[str] = []
    th = THRESHOLDS
    if min_side < th["min_crop_side_fatal"]:
        fatal.append("crop_too_small")
    elif min_side < th["min_crop_side_warn"]:
        warnings.append("low_resolution")
    if bbox_clip_ratio > th["bbox_clip_fatal"]:
        fatal.append("bbox_mostly_clipped")
    elif bbox_clip_ratio > th["bbox_clip_warn"]:
        warnings.append("bbox_partial_clip")
    gray_range = float(metrics_gray.max()) - float(metrics_gray.min())
    if polarity == "flat" or gray_range < 12.0:
        fatal.append("flat_or_empty_image")
    elif ink_px > 0 and (ink_ratio > 0.96 or ink_ratio < 0.004):
        fatal.append("solid_or_blank_ink")
    elif ink_px == 0 or ink_ratio < th["min_ink_ratio_fatal"]:
        fatal.append("empty_ink")
    elif ink_ratio < th["sparse_ink_ratio_warn"]:
        warnings.append("sparse_ink")
    if ink_ratio > th["max_ink_ratio_fatal"]:
        fatal.append("ink_saturated")
    elif ink_ratio > th["heavy_ink_ratio_warn"]:
        warnings.append("heavy_ink")
    if contrast < th["min_contrast_fatal"]:
        fatal.append("severe_low_contrast")
    elif contrast < th["low_contrast_warn"]:
        warnings.append("low_contrast")
    if blur < th["min_blur_fatal"]:
        fatal.append("severe_blur")
    elif blur < th["soft_blur_warn"]:
        warnings.append("soft_blur")
    if edge_ratio > th["edge_ink_warn"]:
        warnings.append("edge_clipping")
    frag_prof = fragment_profile(mask) if ink_px > 0 else {"small_area_frac": 0.0, "small_count": 0, "n_components": 0, "largest_ratio": 0.0}
    if ink_px > 0:
        if polarity == "light_ink":
            # White-on-black stele rubbings / carved inscriptions are naturally multi-
            # component (every stroke is a separate carved island).  The dark-paper
            # speckle heuristic (>=3 comps, largest <0.35) would discard perfectly
            # legible glyphs such as 徐/通/祭 as REVIEW; only flag really fragmented
            # speckle noise for light-ink masks.
            frag_warn = sig_comps >= 10 and largest_ratio < 0.15
        else:
            # Many components alone are NOT fragmentation: brush-written glyphs such
            # as 湖/鹊/朝 naturally consist of numerous separate stroke islands of
            # comparable size.  Only treat it as fragmented_ink when a meaningful
            # share of ink sits in sub-1% flecks (paper grain / broken speckles).
            frag_warn = (
                sig_comps >= th["fragmented_min_components"]
                and largest_ratio < th["fragmented_largest_ratio_warn"]
                and frag_prof["small_area_frac"] >= 0.05
            )
        if frag_warn:
            warnings.append("fragmented_ink")
    if sig_comps > th["many_components_warn"]:
        warnings.append("many_ink_components")
    if ink_px > 0 and bbox_fill < th["sparse_bbox_fill_warn"]:
        warnings.append("sparse_glyph_in_crop")
    if not resolved_source_quality:
        measured_clear = (blur >= th["soft_blur_warn"]) and (contrast >= th["low_contrast_warn"])
        if src_quality == "blurry":
            # Dataset annotation "blurry" is a global label, not per-crop evidence;
            # only block when the measured sharpness/contrast also fails.
            if not measured_clear:
                warnings.append("source_quality_blurry")
        elif src_quality == "missing":
            if not measured_clear:
                fatal.append("source_quality_missing")
    stripe_info = detect_stripe_or_grid_artifact(mask) if ink_px > 0 else {"stripe_score": 0.0, "is_stripe_artifact": False}
    if stripe_info.get("is_stripe_artifact"):
        fatal.append("stripe_grid_artifact")
    if prior_conflict:
        warnings.append("prior_protected_over_budget_conflict")

    if fatal:
        grade, gate = "C", "FAIL"
    elif warnings:
        grade, gate = "B", "REVIEW"
    else:
        grade, gate = "A", "PASS"

    provenance = _provenance_class(dataset_id, source_meta)
    production_eligible = int(grade == "A" and provenance in PROVENANCE_ELIGIBLE)
    reference_only = int((grade == "B" or provenance not in PROVENANCE_ELIGIBLE) and grade != "C")

    clarity = 0.45 * min(1.0, blur / 300.0) + 0.20 * min(1.0, contrast / 45.0) + 0.20 * min(1.0, min_side / 48.0) + 0.15 * min(1.0, ink_ratio / 0.08)
    if src_quality == "blurry" and not resolved_source_quality:
        clarity *= 0.7
    clarity = max(0.0, min(1.0, clarity))
    damage = 0.45 * min(1.0, bbox_clip_ratio) + 0.35 * min(1.0, max(0.0, edge_ratio - 0.02) / 0.30) + 0.20 * min(1.0, max(0, sig_comps - 1) / 6.0)
    damage = max(0.0, min(1.0, damage))

    res_meta = build_resolution_meta(max(w, h), min(w, h))
    metrics_payload = {
        "thresholds_version": "stage0-v1",
        "native_max_side": res_meta["native_max_side"],
        "native_min_side": res_meta["native_min_side"],
        "native_px_per_em": res_meta["native_px_per_em"],
        "resolution_tier": res_meta["resolution_tier"],
        "resolution_weight": res_meta["resolution_weight"],
        "detail_confidence": res_meta["detail_confidence"],
        "polarity": polarity,
        "binarization": mask_meta.get("binarization", "otsu"),
        "polarity_guard": mask_meta.get("polarity_guard"),
        "raw_ink_components": int(mask_meta.get("raw_components", 0)),
        "raw_ink_components_significant": int(mask_meta.get("raw_significant_components", 0)),
        "raw_largest_component_ratio": float(mask_meta.get("raw_largest_component_ratio", 0.0)),
        "border_fragments_removed": int(border_fragment_info.get("removed", 0)),
        "border_fragment_area_ratio": float(border_fragment_info.get("area_ratio", 0.0)),
        "border_fragment_max_gap_frac": float(border_fragment_info.get("max_gap_frac", 0.0)),
        "min_side": int(min_side),
        "blur_score": round(blur, 3),
        "contrast": round(contrast, 3),
        "ink_ratio": round(ink_ratio, 5),
        "edge_ink_ratio": round(edge_ratio, 5),
        "ink_components_total": int(total_comps),
        "ink_components_significant": int(sig_comps),
        "largest_component_ratio": round(float(largest_ratio), 4),
        "fragment_small_area_frac": float(frag_prof.get("small_area_frac", 0.0)),
        "fragment_small_count": int(frag_prof.get("small_count", 0)),
        "bbox_fill": round(float(bbox_fill), 4),
        "source_quality": src_quality,
        "bbox_clip_ratio": round(float(bbox_clip_ratio), 5),
        "stripe_score": float(stripe_info.get("stripe_score", 0.0)),
        **prior_info,
    }
    if mask_repair_info:
        metrics_payload["mask_repair"] = mask_repair_info
    fields = {
        "provenance_class": provenance,
        "quality_grade": grade,
        "clarity_score": round(clarity, 4),
        "damage_score": round(damage, 4),
        "visual_gate_status": gate,
        "production_eligible": production_eligible,
        "reference_only": reference_only,
        "defect_tags_json": _json_compact(fatal + warnings),
        "crop_px_w": int(w),
        "crop_px_h": int(h),
        "image_width": image_w,
        "image_height": image_h,
        "ink_ratio": round(ink_ratio, 5),
        "edge_ink_ratio": round(edge_ratio, 5),
        "blur_score": round(blur, 3),
        "contrast": round(contrast, 3),
        "ink_components": int(sig_comps),
        "bbox_clip_ratio": round(float(bbox_clip_ratio), 5),
        "metrics_json": _json_compact(metrics_payload),
    }
    return fields


def _stage0_run_pass(
    crop: np.ndarray,
    bbox_clip_ratio: float,
    source_meta: dict[str, Any],
    dataset_id: str | None,
    image_w: int | None,
    image_h: int | None,
    char_prior: dict[str, Any] | None,
    *,
    mask_repair: dict[str, Any] | None = None,
    resolved_source_quality: bool = False,
    mask_override: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    metrics_gray, mask_sel, blur, contrast, polarity, mask_meta = _select_ink_mask_details(crop)
    mask_repair_info: dict[str, Any] | None = None
    changed = False
    if mask_override is not None:
        ov = np.asarray(mask_override, dtype=bool)
        if ov.shape != mask_sel.shape:
            ov = cv2.resize(ov.astype(np.uint8), (mask_sel.shape[1], mask_sel.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        mask = ov
        total_comps, sig_comps, largest_ratio, ink_px = _mask_component_stats(mask)
        changed = True
        mask_repair_info = {"external_mask": True}
    else:
        mask, total_comps, sig_comps, largest_ratio = _cleanup_mask(mask_sel)
    if mask_override is None and mask_repair:
        mask_repair_info = {}
        if mask_repair.get("specks"):
            mask, sp_info = repair_mask_specks(mask)
            mask_repair_info["specks"] = sp_info
            changed = changed or sp_info.get("removed", 0) > 0
        close_k = int(mask_repair.get("close_ksize", 0) or 0)
        if close_k >= 2:
            # Recalibrate the legacy 192px-mask closing kernel to the current mask scale.
            k_scale = max(1.0, max(mask.shape[:2]) / 192.0)
            eff_k = max(3, int(round(close_k * k_scale)))
            if eff_k % 2 == 0:
                eff_k += 1
            mask, cl_info = repair_mask_close_fragments(mask, ksize=eff_k)
            cl_info = dict(cl_info or {})
            cl_info["ksize_requested"] = close_k
            cl_info["ksize_effective"] = eff_k
            mask_repair_info["close"] = cl_info
            changed = changed or bool(cl_info.get("closed"))
        if changed:
            total_comps, sig_comps, largest_ratio, ink_px = _mask_component_stats(mask)
            if total_comps == 0 and mask.any():
                total_comps, sig_comps, largest_ratio, ink_px = 1, 1, 1.0, int(mask.sum())
        else:
            ink_px = int(mask.sum())
    mask, _frame_cleared = _strip_border_frame_lines(mask)
    if _frame_cleared:
        total_comps, sig_comps, largest_ratio, ink_px = _mask_component_stats(mask)
    mask, border_fragment_info = _strip_isolated_border_fragments(mask)
    if _frame_cleared:
        border_fragment_info = dict(border_fragment_info or {})
        border_fragment_info["frame_line_px"] = int(_frame_cleared)
    mask, prior_info = apply_char_prior_cleanup(mask, char_prior)
    prior_conflict = prior_info.get("prior_decision") == "protected_over_budget_conflict"
    if border_fragment_info.get("removed", 0) > 0 or prior_info.get("prior_removed_noise", 0) > 0:
        final_comps, final_sig, final_lr, ink_px = _mask_component_stats(mask)
        if final_comps > 0:
            total_comps = final_comps
            sig_comps = final_sig
            largest_ratio = final_lr
    elif not changed:
        ink_px = int(mask.sum())
    fields = _stage0_assemble(
        crop.shape[:2],
        mask,
        metrics_gray=metrics_gray,
        blur=blur,
        contrast=contrast,
        polarity=polarity,
        mask_meta=mask_meta,
        border_fragment_info=border_fragment_info,
        prior_info=prior_info,
        total_comps=total_comps,
        sig_comps=sig_comps,
        largest_ratio=largest_ratio,
        ink_px=ink_px,
        bbox_clip_ratio=bbox_clip_ratio,
        source_meta=source_meta,
        dataset_id=dataset_id,
        image_w=image_w,
        image_h=image_h,
        mask_repair_info=mask_repair_info,
        resolved_source_quality=resolved_source_quality,
    )
    return fields, metrics_gray, (mask if polarity != "flat" else np.zeros_like(mask))


def compute_stage0_from_crop(
    crop: np.ndarray,
    bbox_clip_ratio: float,
    source_meta: dict[str, Any],
    dataset_id: str | None,
    image_w: int | None,
    image_h: int | None,
    char_prior: dict[str, Any] | None = None,
    *,
    allow_repair: bool = True,
    repair_context: dict[str, Any] | None = None,
    repair_agent_provider: Any | None = None,
    repair_agent_out_dir: str | Path | None = None,
    repair_agent_glyph_id: str = "",
    repair_agent_char: str = "",
    repair_agent_script: str | None = None,
    repair_agent_prior_decision: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Compute Stage 0 metrics on a crop.

    Returns ``(stage0_fields_without_identity, metric_gray, grayscale_mask_or_empty)``.
    The mask is reused by Stage 1 to avoid a second threshold pass.

    When a crop fails the visual gate only due to repairable degradation
    (low resolution / blur / low contrast / speckle fragmentation), bounded
    restoration is attempted and the restored crop is re-screened; the accepted
    repair provenance is recorded in ``metrics_json['repair']``.
    """
    base_fields, base_gray, base_mask = _stage0_run_pass(
        crop, bbox_clip_ratio, source_meta, dataset_id, image_w, image_h, char_prior
    )
    if not allow_repair or base_fields.get("quality_grade") == "A":
        return base_fields, base_gray, base_mask
    try:
        base_defects = json.loads(base_fields.get("defect_tags_json") or "[]")
    except Exception:
        base_defects = []
    defect_set = set(base_defects)
    h0, w0 = crop.shape[:2]
    th = THRESHOLDS
    attempts: list[tuple[str, np.ndarray, dict[str, Any] | None, bool, dict[str, Any]]] = []

    def add_attempt(action: str, img: np.ndarray, mask_repair: dict[str, Any] | None, resolved: bool, params: dict[str, Any]) -> None:
        attempts.append((action, img, mask_repair, resolved, params))

    tiny = (min(h0, w0) < th["min_crop_side_warn"]) or ("crop_too_small" in defect_set) or ("low_resolution" in defect_set)
    needs_contrast = bool(defect_set & {"low_contrast", "sparse_ink"})
    needs_blur = bool(defect_set & {"soft_blur", "source_quality_blurry", "source_quality_missing", "severe_blur", "severe_low_contrast"})
    needs_clean = bool(defect_set & {"fragmented_ink", "many_ink_components", "prior_protected_over_budget_conflict", "edge_clipping", "sparse_glyph_in_crop"})
    src_blurry = bool(defect_set & {"source_quality_blurry", "source_quality_missing"})

    up_gray = crop
    up_scale = 1.0
    if tiny:
        up_gray, up_scale = upscale_small_crop(crop)
        if up_scale > 1.0:
            add_attempt("upscale", up_gray, None, False, {"upscale_scale": up_scale})
            if "fragmented_ink" in defect_set or "many_ink_components" in defect_set:
                add_attempt("upscale+specks", up_gray, {"specks": True}, False, {"upscale_scale": up_scale})
            # Cubic upscaling flattens gradients (blur_score drops), which can turn a
            # tiny-crop warning into a soft_blur warning; pair upscale with a
            # sharpen/contrast pass so it can genuinely re-pass the gate.
            for mode in ("blur", "contrast"):
                add_attempt(
                    f"upscale+enhance_{mode}",
                    enhance_gray(up_gray, mode=mode),
                    None,
                    src_blurry,
                    {"enhance_mode": mode, "upscale_scale": up_scale},
                )

    if needs_blur:
        for mode in ("blur", "contrast"):
            enh = enhance_gray(crop, mode=mode)
            add_attempt(f"enhance_{mode}", enh, None, src_blurry, {"enhance_mode": mode})
            if up_scale > 1.0:
                enh_up = enhance_gray(up_gray, mode=mode)
                add_attempt(f"upscale+enhance_{mode}", enh_up, None, src_blurry, {"enhance_mode": mode, "upscale_scale": up_scale})
        if needs_clean:
            for mode in ("contrast",):
                enh = enhance_gray(crop, mode=mode)
                add_attempt(f"enhance_{mode}+specks", enh, {"specks": True}, src_blurry, {"enhance_mode": mode})
                add_attempt(
                    "enhance_contrast+specks+close5",
                    enh,
                    {"specks": True, "close_ksize": 5},
                    src_blurry,
                    {"enhance_mode": mode, "close_ksize": 5},
                )
    elif needs_contrast:
        for mode in ("contrast", "blur"):
            enh = enhance_gray(crop, mode=mode)
            add_attempt(f"enhance_{mode}", enh, None, src_blurry, {"enhance_mode": mode})
            if needs_clean:
                add_attempt(f"enhance_{mode}+specks", enh, {"specks": True}, src_blurry, {"enhance_mode": mode})
                if mode == "contrast":
                    add_attempt(
                        "enhance_contrast+specks+close5",
                        enh,
                        {"specks": True, "close_ksize": 5},
                        src_blurry,
                        {"enhance_mode": mode, "close_ksize": 5},
                    )
            if up_scale > 1.0:
                enh_up = enhance_gray(up_gray, mode=mode)
                add_attempt(f"upscale+enhance_{mode}", enh_up, None, src_blurry, {"enhance_mode": mode, "upscale_scale": up_scale})

    if needs_clean:
        add_attempt("mask_specks", crop, {"specks": True}, False, {})
        if defect_set & {"fragmented_ink", "prior_protected_over_budget_conflict", "many_ink_components"}:
            # Bounded morphological closing: bridges 1-3 px stroke breaks / merges
            # speckle clusters while preserving glyph shape (ink gain stays small).
            for k in (3, 5, 7):
                add_attempt(f"mask_specks+close{k}", crop, {"specks": True, "close_ksize": k}, False, {"close_ksize": k})

    if not attempts:
        # Generic fallback for remaining C-grade rows (e.g. flat/empty due to faded ink):
        add_attempt("enhance_blur", enhance_gray(crop, mode="blur"), None, src_blurry, {"enhance_mode": "blur"})
        add_attempt("enhance_contrast", enhance_gray(crop, mode="contrast"), None, src_blurry, {"enhance_mode": "contrast"})

    grade_rank = {"A": 0, "B": 1, "C": 2}
    base_key = (grade_rank.get(base_fields.get("quality_grade"), 3), len(base_defects))
    best_fields: dict[str, Any] | None = None
    best_gray: np.ndarray | None = None
    best_mask: np.ndarray | None = None
    best_key = base_key
    best_meta: dict[str, Any] | None = None
    seen: set[str] = set()
    for action, img, mask_repair, resolved, params in attempts:
        if img is None or img.size == 0:
            continue
        sig = f"{action}:{img.shape}:{sorted((mask_repair or {}).items())}"
        if sig in seen:
            continue
        seen.add(sig)
        try:
            fields, mgray, mmask = _stage0_run_pass(
                img,
                bbox_clip_ratio,
                source_meta,
                dataset_id,
                image_w,
                image_h,
                char_prior,
                mask_repair=mask_repair,
                resolved_source_quality=resolved,
            )
        except Exception:
            continue
        try:
            per_defects = json.loads(fields.get("defect_tags_json") or "[]")
        except Exception:
            per_defects = []
        key = (grade_rank.get(fields.get("quality_grade"), 3), len(per_defects))
        if key < best_key or (key == best_key and best_fields is not None and fields.get("clarity_score", 0) > best_fields.get("clarity_score", 0)):
            best_key = key
            best_fields, best_gray, best_mask = fields, mgray, mmask
            best_meta = {
                "action": action,
                "original_grade": base_fields.get("quality_grade"),
                "original_defects": base_defects,
                "restored_grade": fields.get("quality_grade"),
                "restored_defects": per_defects,
                "params": params,
            }
    repair_changed = best_fields is not None and best_key < base_key
    if not repair_changed:
        # Nothing strictly better: keep baseline but note attempted repairs for audit.
        try:
            mj = json.loads(base_fields.get("metrics_json") or "{}")
        except Exception:
            mj = {}
        mj["repair_attempted"] = {"tried": [a[0] for a in attempts], "outcome": "no_improvement"}
        base_fields["metrics_json"] = _json_compact(mj)
        chosen_fields, chosen_gray, chosen_mask = base_fields, base_gray, base_mask
        chosen_meta = None
    else:
        try:
            mj = json.loads(best_fields.get("metrics_json") or "{}")
        except Exception:
            mj = {}
        repair_info = dict(best_meta or {})
        if repair_context:
            repair_info.update(repair_context)
        mj["repair"] = repair_info
        best_fields["metrics_json"] = _json_compact(mj)
        chosen_fields, chosen_gray, chosen_mask = best_fields, best_gray, best_mask
        chosen_meta = best_meta

    if repair_agent_provider is None:
        return chosen_fields, chosen_gray, chosen_mask

    if repair_agent_prior_decision is None:
        try:
            _bm = json.loads(base_fields.get("metrics_json") or "{}")
        except Exception:
            _bm = {}
        _pd = {k: v for k, v in _bm.items() if k.startswith("prior_") or k == "char_prior_applied"}
        if _pd:
            repair_agent_prior_decision = _pd
    agent_reasons: list[str] = []
    agent_needed, agent_reasons = should_run_stage0_repair_agent(
        base_fields=base_fields,
        repair_changed=repair_changed,
        prior_decision=repair_agent_prior_decision,
        repair_action=(chosen_meta or {}).get("action"),
    )
    if not agent_needed:
        return chosen_fields, chosen_gray, chosen_mask

    out_root = Path(repair_agent_out_dir) if repair_agent_out_dir else Path(tempfile.gettempdir()) / "mogu_repair_agent"
    out_root.mkdir(parents=True, exist_ok=True)
    safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(repair_agent_glyph_id or repair_agent_char or "glyph"))[:64] or "glyph"
    crop_path = out_root / f"{safe_tag}_crop.png"
    try:
        cv2.imwrite(str(crop_path), crop)
    except Exception:
        crop_path = out_root / "crop.png"
        cv2.imwrite(str(crop_path), crop)
    agent_audit: dict[str, Any] = {
        "enabled": True,
        "triage_reasons": agent_reasons,
        "status": "no_change",
        "critic": None,
        "noise_curator": None,
    }
    prior_conflict = bool(
        repair_agent_prior_decision
        and repair_agent_prior_decision.get("prior_decision") == "protected_over_budget_conflict"
    ) or ("prior_protected_over_budget_conflict" in set(stage0_defects(base_fields)))
    reviewed_current = False
    try:
        # 1) Optional noise curator nomination on the baseline mask.  This is the
        # only path that can adjudicate a prior-protected-dot budget conflict, and
        # still enforces main-component / 8% erasure hard limits.
        nc_res = run_stage0_noise_curator(
            repair_agent_provider,
            image_path=crop_path,
            mask=base_mask,
            char=repair_agent_char,
            script=repair_agent_script,
            out_dir=out_root,
            glyph_id=repair_agent_glyph_id or safe_tag,
            char_prior=char_prior,
            prior_decision=repair_agent_prior_decision,
            binarization=(json.loads(base_fields.get("metrics_json") or "{}") or {}).get("binarization"),
            allow_protected_override=prior_conflict,
        )
        agent_audit["noise_curator"] = (nc_res or {}).get("audit") if isinstance(nc_res, dict) else None
        nc_mask = None
        if isinstance(nc_res, dict) and not nc_res.get("error") and nc_res.get("mask") is not None:
            cand_mask = np.asarray(nc_res["mask"], dtype=bool)
            if cand_mask.shape == base_mask.shape and not np.array_equal(cand_mask, base_mask):
                nc_verdict = (nc_res.get("verdict") or {})
                if str(nc_verdict.get("verdict") or "").lower() == "erase" or nc_verdict.get("protected_overrides"):
                    nc_fields, nc_gray, nc_mask = _stage0_run_pass(
                        crop,
                        bbox_clip_ratio,
                        source_meta,
                        dataset_id,
                        image_w,
                        image_h,
                        char_prior,
                        mask_repair={"noise_curator": nc_verdict.get("verdict_id") or "agent"},
                        mask_override=cand_mask,
                    )
                    nc_key = (grade_rank.get(nc_fields.get("quality_grade"), 3), len(stage0_defects(nc_fields)))
                    current_key = (grade_rank.get(chosen_fields.get("quality_grade"), 3), len(stage0_defects(chosen_fields)))
                    if nc_key < current_key:
                        crit = review_stage0_candidate(
                            repair_agent_provider,
                            image_path=crop_path,
                            baseline_mask=base_mask,
                            candidate_mask=cand_mask,
                            char=repair_agent_char,
                            script=repair_agent_script,
                            action="noise_curator",
                            out_dir=out_root,
                            glyph_id=repair_agent_glyph_id or safe_tag,
                            before_metrics={"quality_grade": base_fields.get("quality_grade"), "defects": stage0_defects(base_fields)},
                            after_metrics={"quality_grade": nc_fields.get("quality_grade"), "defects": stage0_defects(nc_fields)},
                        )
                        agent_audit["critic"] = (crit or {}).get("audit")
                        if agent_verdict_accepted(crit):
                            try:
                                nmj = json.loads(nc_fields.get("metrics_json") or "{}")
                            except Exception:
                                nmj = {}
                            nmj["repair"] = {
                                "action": "agent_noise_curator",
                                "original_grade": base_fields.get("quality_grade"),
                                "original_defects": stage0_defects(base_fields),
                                "restored_grade": nc_fields.get("quality_grade"),
                                "restored_defects": stage0_defects(nc_fields),
                                "params": {"noise_curator": nc_verdict.get("verdict_id"), "protected_overrides": nc_verdict.get("protected_overrides") or []},
                            }
                            if repair_context:
                                nmj["repair"].update(repair_context)
                            nc_fields["metrics_json"] = _json_compact(nmj)
                            chosen_fields, chosen_gray, chosen_mask = nc_fields, nc_gray, nc_mask
                            chosen_meta = nmj["repair"]
                            reviewed_current = True
                            agent_audit["status"] = "accepted_noise_curator"
                        else:
                            agent_audit["status"] = "rejected_noise_curator"
        # 2) Visual verification of the currently selected deterministic repair.
        if not reviewed_current and repair_changed and chosen_mask is not None and not np.array_equal(chosen_mask, base_mask):
            crit = review_stage0_candidate(
                repair_agent_provider,
                image_path=crop_path,
                baseline_mask=base_mask,
                candidate_mask=chosen_mask,
                char=repair_agent_char,
                script=repair_agent_script,
                action=str((chosen_meta or {}).get("action") or "deterministic_repair"),
                out_dir=out_root,
                glyph_id=repair_agent_glyph_id or safe_tag,
                before_metrics={"quality_grade": base_fields.get("quality_grade"), "defects": stage0_defects(base_fields)},
                after_metrics={"quality_grade": chosen_fields.get("quality_grade"), "defects": stage0_defects(chosen_fields)},
            )
            agent_audit["critic"] = (crit or {}).get("audit")
            if agent_verdict_accepted(crit):
                agent_audit["status"] = "accepted_deterministic_repair"
            else:
                # Agent rejects/reviews the repair: keep the untouched baseline and
                # record the rejected candidate for audit.
                try:
                    bmj = json.loads(base_fields.get("metrics_json") or "{}")
                except Exception:
                    bmj = {}
                bmj["repair_candidate_rejected"] = dict(chosen_meta or {})
                bmj["repair_attempted"] = {"tried": [a[0] for a in attempts], "outcome": "rejected_by_agent"}
                base_fields["metrics_json"] = _json_compact(bmj)
                chosen_fields, chosen_gray, chosen_mask = base_fields, base_gray, base_mask
                agent_audit["status"] = "reverted_after_agent_reject"
        elif not reviewed_current and agent_audit.get("status") == "no_change":
            agent_audit["status"] = "reviewed_keep_baseline"
    except Exception as exc:  # noqa: BLE001 - agent path must never break Stage0 scan
        agent_audit["status"] = "agent_error"
        agent_audit["error"] = f"{type(exc).__name__}: {exc}"[:300]

    try:
        cmj = json.loads(chosen_fields.get("metrics_json") or "{}")
    except Exception:
        cmj = {}
    cmj["repair_agent"] = agent_audit
    chosen_fields["metrics_json"] = _json_compact(cmj)
    return chosen_fields, chosen_gray, chosen_mask


# ---------------------------------------------------------------------------
# Stage 1 skeleton + keypoints
# ---------------------------------------------------------------------------
def _skeletonize_fallback(mask: np.ndarray) -> np.ndarray:
    """Topology-preserving Zhang-Suen thinning fallback when scikit-image is absent."""
    img = (mask > 0).astype(np.uint8)
    padded = np.pad(img, 1, mode="constant", constant_values=0)
    for _ in range(128):
        changed = False
        for step in (0, 1):
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]
            c = padded[1:-1, 1:-1]
            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond = (
                    (c == 1)
                    & (neighbors >= 2)
                    & (neighbors <= 6)
                    & (transitions == 1)
                    & ((p2 * p4 * p6) == 0)
                    & ((p4 * p6 * p8) == 0)
                )
            else:
                cond = (
                    (c == 1)
                    & (neighbors >= 2)
                    & (neighbors <= 6)
                    & (transitions == 1)
                    & ((p2 * p4 * p8) == 0)
                    & ((p2 * p6 * p8) == 0)
                )
            if np.any(cond):
                padded[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break
    return padded[1:-1, 1:-1] > 0


def _skeletonize(mask: np.ndarray) -> np.ndarray:
    if HAS_SKIMAGE and _skimage_skeletonize is not None:
        return _skimage_skeletonize(mask)
    try:
        from mogu._native import skeletonize_zhang_suen_native
        nat = skeletonize_zhang_suen_native(mask)
        if nat is not None:
            return nat
    except Exception:
        pass
    return _skeletonize_fallback(mask)


def _normalize_mask(mask_raw: np.ndarray) -> tuple[np.ndarray, int, int, int, int, int, int, float] | None:
    """Tight-crop ink and fit to INNER box inside CANVAS; return canvas + geometry."""
    ys, xs = np.nonzero(mask_raw)
    if len(xs) < 2:
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    tw, th = x1 - x0, y1 - y0
    tight = (mask_raw[y0:y1, x0:x1] > 0).astype(np.uint8) * 255
    scale = INNER / float(max(tw, th))
    nw = max(2, int(round(tw * scale)))
    nh = max(2, int(round(th * scale)))
    if scale < 1.0:
        resized_f = cv2.resize(tight.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
        resized = (resized_f >= 127.0).astype(np.uint8)
    else:
        resized_f = cv2.resize(tight.astype(np.float32), (nw, nh), interpolation=cv2.INTER_CUBIC)
        resized = (resized_f >= 127.0).astype(np.uint8)
    if int(resized.sum()) == 0:
        resized = (tight > 0).astype(np.uint8)
    canvas = np.zeros((CANVAS, CANVAS), dtype=np.uint8)
    ox = (CANVAS - nw) // 2
    oy = (CANVAS - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    # Boundary smoothing scaled to local stroke thickness: 512px skeletons otherwise
    # retain paper grain, JPEG blocks and upsampling staircases as loops/spurs (e.g.
    # 65 junctions where the real glyph has ~5).  Thick strokes tolerate sigma <=5px;
    # hairline strokes automatically use a smaller sigma and the ink-area guard prevents
    # any stroke from disappearing.
    ink_mask = canvas > 0
    if int(ink_mask.sum()) > 0:
        dt_ink = cv2.distanceTransform(canvas, cv2.DIST_L2, 5)
        med_r = float(np.median(dt_ink[ink_mask]))
        sigma = min(5.0, max(0.9, 0.50 * med_r + 0.8))
        sm = cv2.GaussianBlur(canvas.astype(np.float32) * 255.0, (0, 0), sigma)
        smoothed = (sm >= 127.0).astype(np.uint8)
        if int(smoothed.sum()) < 0.85 * int(canvas.sum()):
            sm = cv2.GaussianBlur(canvas.astype(np.float32) * 255.0, (0, 0), max(0.6, sigma * 0.55))
            smoothed = (sm >= 127.0).astype(np.uint8)
        if int(smoothed.sum()) > 0:
            canvas = smoothed
    return canvas, tw, th, nw, nh, ox, oy, scale


def _normalize_stroke_segment(x1: int, y1: int, x2: int, y2: int) -> tuple[int, int, int, int, float, float]:
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if abs(dx) >= abs(dy):
        if dx < 0:
            x1, y1, x2, y2 = x2, y2, x1, y1
    else:
        if dy < 0:
            x1, y1, x2, y2 = x2, y2, x1, y1
    dx, dy = x2 - x1, y2 - y1
    ang = math.degrees(math.atan2(dy, dx))
    if ang > 90.0:
        ang -= 180.0
    elif ang < -90.0:
        ang += 180.0
    return x1, y1, x2, y2, length, ang


def _classify_stroke(ang: float, chord_norm: float, dy: int, dx: int) -> str:
    """Classify one oriented stroke segment from its canonical angle/chord (0..1000 em).

    The input segment has already been direction-normalised for stable storage
    (horizontal: left->right; vertical: top->bottom), so the *line* orientation in the
    image frame (y down) is what matters, not the signed traversal vector:
      * gentle slope (|ang| <= 22 deg)          -> heng
      * near vertical (|ang| ~ 90 deg)          -> shu
      * short diagonal (< ~17% em)              -> dian
      * up-right diagonal (ang < -25, long)     -> pie  (short version -> ti)
      * down-right diagonal (ang > +25)         -> na
    Previously the direction-based branches (dy<0, dx<0) were unreachable after
    normalisation, collapsing almost all diagonals into na or dian and inflating
    heng/shu/ti while starving pie/dian.
    """
    abs_ang = abs(ang)
    if abs_ang <= 22.0:
        if chord_norm < 90.0 and abs_ang > 10.0:
            return "dian"
        return "heng"
    if abs(abs_ang - 90.0) <= 20.0:
        return "shu"
    # A short slanted stroke is a dot; longer negative-slope strokes are pie/ti.
    if chord_norm < 150.0 and abs_ang > 25.0:
        return "dian"
    if ang < -22.0:
        return "ti" if chord_norm < 240.0 else "pie"
    if ang > 22.0:
        return "na"
    # Small residual band around ±22 deg: treat as dot if short, else pie/na by sign.
    if chord_norm < 180.0:
        return "dian"
    return "pie" if ang < 0.0 else "na"


def _merge_collinear_segments(segs: list[tuple[float, int, int, int, int, float]]) -> list[tuple[float, int, int, int, int, float]]:
    """Merge Hough fragments that lie on the same centreline (split thick strokes)."""
    out: list[tuple[float, int, int, int, int, float]] = []
    for seg in segs:
        length, x1, y1, x2, y2, ang = seg
        merged = False
        for i, k in enumerate(out):
            da = abs(ang - k[5])
            da = min(da, 180.0 - da)
            if da > 15.0:
                continue
            kdx, kdy = k[3] - k[1], k[4] - k[2]
            klen = math.hypot(kdx, kdy)
            if klen < 1e-3:
                continue
            ux, uy = kdx / klen, kdy / klen
            p1 = abs(-(y1 - k[2]) * ux + (x1 - k[1]) * uy)
            p2 = abs(-(y2 - k[2]) * ux + (x2 - k[1]) * uy)
            if max(p1, p2) > 3.5:
                continue
            t1 = (x1 - k[1]) * ux + (y1 - k[2]) * uy
            t2 = (x2 - k[1]) * ux + (y2 - k[2]) * uy
            lo = min(0.0, t1, t2)
            hi = max(klen, t1, t2)
            if min(t1, t2) > klen + 8.0 or max(t1, t2) < -8.0:
                continue
            nx1 = int(round(k[1] + ux * lo))
            ny1 = int(round(k[2] + uy * lo))
            nx2 = int(round(k[1] + ux * hi))
            ny2 = int(round(k[2] + uy * hi))
            nx1, ny1, nx2, ny2, nlen, nang = _normalize_stroke_segment(nx1, ny1, nx2, ny2)
            out[i] = (nlen, nx1, ny1, nx2, ny2, nang)
            merged = True
            break
        if not merged:
            out.append(seg)
    out.sort(key=lambda s: s[0], reverse=True)
    return out


def _px_to_em(p: tuple[float, float]) -> tuple[float, float]:
    return (
        (float(p[0]) - PAD) / INNER * 1000.0,
        (float(p[1]) - PAD) / INNER * 1000.0,
    )


def _normal_radii_px(
    canvas: np.ndarray,
    pts_px: list[tuple[float, float]],
    *,
    step: float = 0.5,
    max_r: float | None = None,
    dist: np.ndarray | None = None,
    max_dist_factor: float = 1.5,
) -> tuple[list[float], list[float]]:
    """Measure ink extent to both sides of a centreline along its local normal.

    Returns ``(r_left_px, r_right_px)`` sampled at every centreline point.  Unlike a
    distance transform (which is symmetric by construction), normal ray casts capture
    side-brush asymmetry, slanted nib pressure and one-sided hook/flare bulges.

    When ``dist`` (Euclidean distance transform of ``canvas``) is supplied, each ray
    is capped at ``max_dist_factor * dist[y, x]`` so a ray that enters a crossing or
    neighbouring stroke cannot run away to ``max_r`` and fabricate a 4x-wide stroke.
    """
    if max_r is None:
        max_r = 26.0 * (max(canvas.shape[:2]) / 128.0)
    if not pts_px:
        return [], []
    try:
        from mogu._native import normal_radii_px_native
        nat = normal_radii_px_native(
            canvas, pts_px, step=step, max_r=max_r, dist=dist, max_dist_factor=max_dist_factor
        )
        if nat is not None:
            return nat
    except Exception:
        pass
    h, w = canvas.shape
    n = len(pts_px)
    if n == 0:
        return [], []
    pts_arr = np.asarray(pts_px, dtype=np.float64)
    idx_prev = np.maximum(0, np.arange(n) - 1)
    idx_next = np.minimum(n - 1, np.arange(n) + 1)
    t_vec = pts_arr[idx_next] - pts_arr[idx_prev]
    tlen = np.hypot(t_vec[:, 0], t_vec[:, 1])
    deg = tlen < 1e-6
    t_vec[deg] = [1.0, 0.0]
    tlen[deg] = 1.0
    nx = -t_vec[:, 1] / tlen
    ny = t_vec[:, 0] / tlen

    caps = np.full(n, float(max_r), dtype=np.float64)
    if dist is not None:
        xi0 = np.rint(np.clip(pts_arr[:, 0], 0.0, w - 1)).astype(np.int64)
        yi0 = np.rint(np.clip(pts_arr[:, 1], 0.0, h - 1)).astype(np.int64)
        caps = np.minimum(float(max_r), np.maximum(float(step), float(max_dist_factor) * dist[yi0, xi0].astype(np.float64)))

    max_cap = float(caps.max()) if n > 0 else float(max_r)
    steps = np.arange(float(step), max_cap + float(step) * 0.5, float(step), dtype=np.float64)
    if steps.size == 0:
        vals = [float(c) for c in caps]
        return vals, list(vals)

    def _ray_batch(sign: float) -> list[float]:
        px = np.rint(pts_arr[:, 0:1] + sign * nx[:, None] * steps[None, :]).astype(np.int64)
        py = np.rint(pts_arr[:, 1:2] + sign * ny[:, None] * steps[None, :]).astype(np.int64)
        oob = (px < 0) | (px >= w) | (py < 0) | (py >= h)
        px_safe = np.clip(px, 0, w - 1)
        py_safe = np.clip(py, 0, h - 1)
        hit = oob | (canvas[py_safe, px_safe] == 0)
        past_cap = steps[None, :] >= caps[:, None]
        stop = hit | past_cap
        has_stop = stop.any(axis=1)
        first_idx = np.argmax(stop, axis=1)
        hit_at_first = hit[np.arange(n), first_idx]
        d_first = steps[first_idx]
        out = np.where(
            has_stop & hit_at_first,
            np.maximum(float(step), d_first - 0.5 * float(step)),
            caps,
        )
        return [float(v) for v in out]

    return _ray_batch(+1.0), _ray_batch(-1.0)



def _infer_brushwork_fields(
    scls: str,
    script: str | None,
    widths_l: list[float],
    widths_r: list[float],
) -> dict[str, Any]:
    """Infer discrete brush priors + asymmetry from measured left/right widths.

    These labels mirror the yanshi EntryStyle/ExitStyle vocabulary consumed by
    bridge.py / font outlines.  They are deterministic pixel-geometry measurements
    (heavy=head -> cantou/cangfeng, pointed/tapered -> lufeng/chufeng, flared
    na -> yanwei, trailing shu tip -> xuanzhen, dewdrop shu -> chuilu) rather than
    guessed calligraphic labels, and the raw ratios stay attached for audit.
    """
    if len(widths_l) < 3 or len(widths_r) < 3:
        return {}
    eff_script = (script or "kai").strip().lower()
    totals = [max(0.5, float(a) + float(b)) for a, b in zip(widths_l, widths_r)]
    n = len(totals)
    interior = totals[1:-1] if n >= 4 else totals
    srt = sorted(interior)
    med = srt[len(srt) // 2] if srt else 1.0
    med = max(1e-3, float(med))
    k = min(2, max(1, n // 8))
    entry_w = sum(totals[:k]) / k
    exit_w = sum(totals[-k:]) / k
    entry_ratio = entry_w / med
    exit_ratio = exit_w / med
    asym = []
    for a, b in zip(widths_l, widths_r):
        denom = max(1e-6, float(a) + float(b))
        asym.append((float(a) - float(b)) / denom)
    face_asym = float(sum(asym) / max(1, len(asym)))
    face_abs = float(sum(abs(x) for x in asym) / max(1, len(asym)))
    # Entry: pointed exposed tip (lufeng), heavy pressed head (cantou/cangfeng), or
    # balanced/rounded hidden tip (cangfeng).
    if entry_ratio <= 0.62:
        entry_style = "lufeng"
    elif eff_script == "clerical" and scls == "heng" and entry_ratio >= 1.18:
        entry_style = "cantou"
    elif entry_ratio >= 1.20 and eff_script in ("clerical", "seal"):
        entry_style = "cantou"
    else:
        entry_style = "cangfeng"
    # Exit: script/shape-aware vocabulary.
    if eff_script == "seal":
        exit_style = "zhuan_round" if exit_ratio >= 0.70 else "chufeng"
    elif eff_script == "clerical" and scls == "na" and exit_ratio >= 1.12:
        exit_style = "yanwei"
    elif scls == "shu" and exit_ratio <= 0.55:
        exit_style = "xuanzhen"
    elif scls == "shu" and exit_ratio >= 1.14:
        exit_style = "chuilu"
    elif exit_ratio <= 0.62:
        exit_style = "chufeng"
    elif exit_ratio >= 1.12:
        exit_style = "huifeng"
    else:
        exit_style = "huifeng" if exit_ratio >= 0.88 else "chufeng"
    face_state = "zhongfeng" if face_abs <= 0.20 else "cefeng"
    return {
        "entry_style": entry_style,
        "exit_style": exit_style,
        "entry_width_ratio": round(entry_ratio, 4),
        "exit_width_ratio": round(exit_ratio, 4),
        "face_state": face_state,
        "face_asymmetry": round(face_asym, 4),
        "face_abs_asymmetry": round(face_abs, 4),
        "tips": {
            "entry": {"style": entry_style, "width_ratio": round(entry_ratio, 4)},
            "exit": {"style": exit_style, "width_ratio": round(exit_ratio, 4)},
        },
    }


def _annotate_stroke_dryness(
    stroke_kps: list[dict[str, Any]],
    gray_crop: np.ndarray,
    mask_raw: np.ndarray,
    norm_meta: tuple[Any, ...],
) -> None:
    """Attach centerline darkness / dryness / flying-silk priors from the crop gray.

    The normalized 512px skeleton is mapped back to the original crop pixels so
    dry-brush gaps and ink load are measured from the real image, not inferred
    from binary width alone.
    """
    if gray_crop is None or not isinstance(gray_crop, np.ndarray) or gray_crop.ndim != 2:
        return
    ys, xs = np.nonzero(mask_raw > 0)
    if len(xs) < 2:
        return
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    tw = max(1, x1 - x0)
    th = max(1, y1 - y0)
    _, _, _, nw, nh, ox, oy, _scale = norm_meta
    gh, gw = gray_crop.shape[:2]
    sx = float(nw) / float(tw)
    sy = float(nh) / float(th)
    # Darkness calibration from actual ink vs paper pixels in this crop.
    m = mask_raw > 0
    dark_all = 1.0 - gray_crop.astype(np.float32) / 255.0
    ink_vals = dark_all[m]
    paper_vals = dark_all[~m] if (~m).any() else ink_vals
    ink_hi = float(np.percentile(ink_vals, 90)) if ink_vals.size else 1.0
    paper_lo = float(np.percentile(paper_vals, 20)) if paper_vals.size else 0.0
    span = max(0.05, ink_hi - paper_lo)
    px_per_em = INNER / 1000.0
    try:
        dist_orig = cv2.distanceTransform((mask_raw > 0).astype(np.uint8), cv2.DIST_L2, 5)
    except Exception:
        dist_orig = None
    for st in stroke_kps:
        fine = st.get("centerline_fine") or []
        if not isinstance(fine, list) or len(fine) < 2:
            continue
        grays: list[float] = []
        for pt in fine:
            try:
                ex, ey = float(pt[0]), float(pt[1])
            except (TypeError, ValueError):
                grays.append(float(ink_hi))
                continue
            cx = ex * px_per_em + PAD
            cy = ey * px_per_em + PAD
            gx = x0 + (cx - ox) / max(1e-6, sx)
            gy = y0 + (cy - oy) / max(1e-6, sy)
            ix = int(round(max(0.0, min(gw - 1.0, gx))))
            iy = int(round(max(0.0, min(gh - 1.0, gy))))
            # 3x3 mean darkness suppresses JPEG noise but keeps thin dry streaks.
            ya, yb = max(0, iy - 1), min(gh, iy + 2)
            xa, xb = max(0, ix - 1), min(gw, ix + 2)
            grays.append(float(dark_all[ya:yb, xa:xb].mean()))
        if not grays:
            continue
        wetness = [max(0.0, min(1.0, (v - paper_lo) / span)) for v in grays]
        dryness = [round(1.0 - w, 4) for w in wetness]
        st["dryness_profile"] = dryness
        st["wetness_mean"] = round(float(sum(wetness) / len(wetness)), 4)
        st["dryness_mean"] = round(float(sum(dryness) / len(dryness)), 4)
        # Flying-silk proxy: fraction of centreline samples that are notably dry.
        st["flying_silk_strength"] = round(float(sum(1 for w in wetness if w < 0.55) / len(wetness)), 4)
        # Side-brush (侧锋) proxy from real ink density asymmetry across the
        # centreline normal.  Binary skeleton medial-axis widths are symmetric by
        # construction (almost all strokes looked zhongfeng before); gray ink
        # distribution on the two sides of the stroke carries the true loading.
        if dist_orig is not None and len(fine) >= 5:
            side_vals: list[float] = []
            em_pts = [(float(p[0]), float(p[1])) for p in fine]
            for i in range(2, len(em_pts) - 2):
                ex0, ey0 = em_pts[i]
                tx = em_pts[i + 1][0] - em_pts[i - 1][0]
                ty = em_pts[i + 1][1] - em_pts[i - 1][1]
                tn = math.hypot(tx, ty)
                if tn < 1e-6:
                    continue
                nx, ny = -ty / tn, tx / tn
                cx = ex0 * px_per_em + PAD
                cy = ey0 * px_per_em + PAD
                gx = x0 + (cx - ox) / max(1e-6, sx)
                gy = y0 + (cy - oy) / max(1e-6, sy)
                ix = int(round(max(0.0, min(gw - 1.0, gx))))
                iy = int(round(max(0.0, min(gh - 1.0, gy))))
                r_here = float(dist_orig[iy, ix])
                if r_here < 2.0:
                    continue
                d = max(2.0, 0.55 * r_here)
                dcx = nx * d * px_per_em / max(1e-6, sx)
                dcy = ny * d * px_per_em / max(1e-6, sy)
                dn = math.hypot(dcx, dcy)
                if dn < 1e-6:
                    continue
                dcx, dcy = dcx / dn * d, dcy / dn * d
                vals = []
                ok = True
                for sign in (-1.0, 1.0):
                    jx = int(round(gx + sign * dcx))
                    jy = int(round(gy + sign * dcy))
                    if jx < 0 or jy < 0 or jx >= gw or jy >= gh or mask_raw[jy, jx] <= 0:
                        ok = False
                        break
                    vals.append(float(dark_all[max(0, jy - 1):min(gh, jy + 2), max(0, jx - 1):min(gw, jx + 2)].mean()))
                if not ok:
                    continue
                dl, dr = vals
                if dl + dr > 1e-4:
                    side_vals.append((dl - dr) / (dl + dr))
            if len(side_vals) >= 3:
                side_asym = float(sum(side_vals) / len(side_vals))
                st["face_width_asymmetry"] = st.get("face_asymmetry", 0.0)
                st["face_asymmetry"] = round(side_asym, 4)
                st["face_ink_asymmetry"] = round(side_asym, 4)
                st["face_state"] = "cefeng" if abs(side_asym) >= 0.06 else "zhongfeng"

def _extract_skeleton_strokes(
    canvas: np.ndarray,
    dist: np.ndarray,
    skeleton: np.ndarray,
    *,
    expected_strokes: int | None = None,
    script: str | None = None,
) -> tuple[list[dict[str, Any]], list[float], list[float], list[float], list[float], float, float, int, int, dict[str, Any]]:
    """Return merged/simplified stroke keypoints and style accumulators.

    Primary path: trace the skeleton graph, pair branches at junctions by tangent
    continuity, normalise against the chassis stroke count, then RDP-simplify and fit
    piecewise cubic Béziers.  The Hough-only fallback below is retained for degenerate
    masks where graph tracing cannot yield a stroke.
    """
    skel_u8 = (skeleton > 0).astype(np.uint8)
    cn = _skeleton_crossing_number(skel_u8)
    n_end = int(np.count_nonzero(cn == 1))
    junction_px = (cn >= 3).astype(np.uint8)
    n_junc = int(cv2.connectedComponents(junction_px, 8)[0] - 1) if int(junction_px.sum()) else 0

    eff_script = (script or "kai").strip().lower()
    rdp_eps = {"kai": 10.0, "clerical": 10.0, "seal": 10.0, "running": 11.0, "cursive": 12.0}.get(eff_script, 10.0)
    bez_err = {"kai": 16.0, "clerical": 16.0, "seal": 16.0, "running": 18.0, "cursive": 20.0}.get(eff_script, 16.0)

    skel_radii = dist[skeleton] if int(skeleton.sum()) else np.zeros((0,), dtype=np.float32)
    stroke_radius_px = float(np.median(skel_radii)) if skel_radii.size else None
    paths_px, merge_meta = extract_merged_strokes(
        skeleton,
        expected_strokes=expected_strokes,
        script=eff_script,
        stroke_radius_px=stroke_radius_px,
        pixel_scale=RES_SCALE,
    )
    if n_junc > 0 and os.environ.get("MOGU_STAGE1_JUNCTION_DIAG") == "1":
        try:
            _junc_segs = disentangle_junction_graph(skeleton.astype(np.uint8), dist)
            merge_meta["junction_disentangled_count"] = sum(1 for s in _junc_segs if s.get("bridged"))
        except Exception:
            merge_meta["junction_disentangled_count"] = 0
    # Fallback: keep any skeleton path even if graph pruning was over-aggressive.
    if not paths_px and int(skeleton.sum()) > 0:
        coords = np.argwhere(skeleton)
        if len(coords) >= 2:
            i0 = int(np.argmin(coords[:, 0] + coords[:, 1]))
            i1 = int(np.argmax(coords[:, 0] + coords[:, 1]))
            paths_px = [[(float(coords[i0, 1]), float(coords[i0, 0])),
                         (float(coords[i1, 1]), float(coords[i1, 0]))]]

    stroke_kps: list[dict[str, Any]] = []
    heng_angles: list[float] = []
    short_heng_angles: list[float] = []
    arch_ratios: list[float] = []
    wobble_vals: list[float] = []

    for path_px in paths_px:
        if len(path_px) < 1:
            continue
        pts_px = [(float(x), float(y)) for x, y in path_px]
        pts_em = [_px_to_em(p) for p in pts_px]
        fit = simplify_and_fit_em(
            pts_em,
            rdp_epsilon_em=rdp_eps,
            bezier_error_em=bez_err,
        )
        simp = [(float(q[0]), float(q[1])) for q in fit.get("points") or []]
        if len(simp) < 2:
            if len(pts_em) >= 2:
                simp = [pts_em[0], pts_em[-1]]
            else:
                continue
        first, last = simp[0], simp[-1]
        dx, dy = last[0] - first[0], last[1] - first[1]
        chord = math.hypot(dx, dy)
        arc_len = _path_length(simp)
        if chord < 1e-3:
            if len(simp) >= 3 and arc_len >= 5.0:
                # Preserve closed loops (e.g., seal rings / cursive loops) using loop diameter.
                far = max(simp[1:], key=lambda q: (q[0] - first[0]) ** 2 + (q[1] - first[1]) ** 2)
                dx, dy = far[0] - first[0], far[1] - first[1]
                chord = math.hypot(dx, dy)
            if chord < 1e-3:
                continue
        ang = math.degrees(math.atan2(dy, dx))
        arc_ratio = max(1.0, arc_len / chord)
        scls = _classify_stroke(ang, chord, dy, dx)

        # Sample brush radius along the original skeleton-trace centreline, then
        # resample to 12 pressure stops (legacy feature contract) and per-point widths.
        max_c = float(CANVAS - 1)
        em_per_px = 1000.0 / INNER
        px_per_em = INNER / 1000.0
        sample_px = _resample_polyline(pts_px, 12)
        rs = []
        for sx, sy in sample_px:
            c_x = 0.0 if sx < 0.0 else (max_c if sx > max_c else sx)
            c_y = 0.0 if sy < 0.0 else (max_c if sy > max_c else sy)
            rs.append(float(dist[int(round(c_y)), int(round(c_x))]))
        # 保真稠密中心线：RDP 简化版(centerline_simplified)保留给上游契约，
        # 另输出 32 点平滑轨迹供桥接生成轮廓（512 画布下保留更细节的弯折/弧线）。
        fine = _resample_polyline(pts_em, 32)
        rmean = (sum(rs) / len(rs)) if rs else 1.0
        inv_rmean = 1.0 / max(1.0, rmean)
        press = [round(v * inv_rmean, 3) for v in rs] if rs else [1.0] * 12
        # 沿笔画法线分别测量左右墨迹半径，保留侧锋/提按/钩挑的非对称宽度。
        rl12, rr12 = _normal_radii_px(canvas, sample_px, dist=dist)
        # r_left_mean / r_right_mean are a legacy pixel contract consumed by bridge.py
        # and stage3.py with the 108-unit inner box; keep them in legacy-canvas units
        # while width_*_em carry the true 512px-sampled em widths.
        legacy_px_scale = 108.0 / INNER
        rl_mean = max(0.5, (sum(rl12) / len(rl12)) if rl12 else rmean) * legacy_px_scale
        rr_mean = max(0.5, (sum(rr12) / len(rr12)) if rr12 else rmean) * legacy_px_scale
        simp_px = []
        for ex, ey in fine:
            vx = ex * px_per_em + PAD
            vy = ey * px_per_em + PAD
            simp_px.append((
                0.0 if vx < 0.0 else (max_c if vx > max_c else vx),
                0.0 if vy < 0.0 else (max_c if vy > max_c else vy),
            ))
        rl_s, rr_s = _normal_radii_px(canvas, simp_px, dist=dist)
        width_left_samples_em = [round(max(1.5, r * em_per_px), 2) for r in rl_s]
        width_right_samples_em = [round(max(1.5, r * em_per_px), 2) for r in rr_s]
        width_samples_em = []
        two_em_per_px = 2.0 * em_per_px
        for ex, ey in simp:
            vx = ex * px_per_em + PAD
            vy = ey * px_per_em + PAD
            px = 0.0 if vx < 0.0 else (max_c if vx > max_c else vx)
            py = 0.0 if vy < 0.0 else (max_c if vy > max_c else vy)
            r = float(dist[int(round(py)), int(round(px))])
            width_samples_em.append(round(max(3.0, r * two_em_per_px), 2))

        if scls == "heng" and chord >= 110.0 and arc_ratio < 1.12:
            heng_angles.append(ang)
            arch_ratios.append(max(0.0, arc_ratio - 1.0))
        elif -18.0 <= ang <= 16.0 and 60.0 <= chord < 110.0 and arc_ratio < 1.12:
            short_heng_angles.append(ang)
        if scls in ("heng", "shu") and chord >= 75.0 and arc_ratio < 1.12:
            wobble_vals.append(max(0.0, arc_ratio - 1.0) * chord)

        _bw = _infer_brushwork_fields(
            scls, eff_script, width_left_samples_em, width_right_samples_em
        )
        stroke_kps.append(
            {
                "stroke_idx": len(stroke_kps),
                "stroke_class": scls,
                **_bw,
                "entry_pt": [round(first[0], 1), round(first[1], 1)],
                "body_samples": [[round(x, 1), round(y, 1)] for x, y in simp[1:-1]],
                "turn_pts": fit.get("turn_pts") or [],
                "exit_pt": [round(last[0], 1), round(last[1], 1)],
                "pressure_envelope": press,
                "r_left_mean": round(rl_mean, 2),
                "r_right_mean": round(rr_mean, 2),
                "width_samples_em": width_samples_em,
                "width_left_samples_em": width_left_samples_em,
                "width_right_samples_em": width_right_samples_em,
                "chord_angle_deg": round(ang, 2),
                "arc_chord_ratio": round(arc_ratio, 3),
                "centerline_simplified": fit.get("points") or [],
                "centerline_fine": [[round(x, 2), round(y, 2)] for x, y in fine],
                "centerline_bezier": fit.get("bezier") or [],
                "centerline_fit": fit.get("fit") or {},
            }
        )

    if not stroke_kps:
        coords = np.argwhere(skeleton)
        if len(coords) >= 2:
            sy0, sx0 = coords[0]
            sy1, sx1 = coords[-1]
            p0 = [(sx0 - PAD) / INNER * 1000.0, (sy0 - PAD) / INNER * 1000.0]
            p1 = [(sx1 - PAD) / INNER * 1000.0, (sy1 - PAD) / INNER * 1000.0]
            body = [
                [round(p0[0] + (p1[0] - p0[0]) * t, 1), round(p0[1] + (p1[1] - p0[1]) * t, 1)]
                for t in BODY_TS
            ]
            stroke_kps.append(
                {
                    "stroke_idx": 0,
                    "stroke_class": "dian",
                    "entry_pt": [round(p0[0], 1), round(p0[1], 1)],
                    "body_samples": body,
                    "turn_pts": [],
                    "exit_pt": [round(p1[0], 1), round(p1[1], 1)],
                    "pressure_envelope": [1.0] * 12,
                    "r_left_mean": 1.0,
                    "r_right_mean": 1.0,
                    "width_samples_em": [],
                    "chord_angle_deg": 0.0,
                    "arc_chord_ratio": 1.0,
                    "centerline_simplified": [p0, p1],
                    "centerline_bezier": [],
                    "centerline_fit": {},
                }
            )
    merge_meta = dict(merge_meta)
    merge_meta.update({
        "rdp_epsilon_em": rdp_eps,
        "bezier_error_em": bez_err,
        "input_points": int(skeleton.sum()),
    })
    return (
        stroke_kps,
        heng_angles,
        short_heng_angles,
        arch_ratios,
        wobble_vals,
        deg_junction_ratio(n_junc, len(stroke_kps)),
        0.0,
        n_end,
        n_junc,
        merge_meta,
    )


def deg_junction_ratio(n_junc: int, n_strokes: int) -> float:
    return float(n_junc) / max(1, n_strokes)


def _blur_mask_canvas(canvas: np.ndarray, sigma: float, threshold: float = 127.0) -> np.ndarray:
    """Gaussian boundary smoothing on a 512px normalized ink canvas."""
    sm = cv2.GaussianBlur(canvas.astype(np.float32) * 255.0, (0, 0), float(sigma))
    return (sm >= float(threshold)).astype(np.uint8)


def _stage1_scan(canvas: np.ndarray, *, expected_strokes: int | None, script: str | None):
    """Run the Stage-1 skeleton extraction once on a normalized canvas."""
    dist = cv2.distanceTransform(canvas, cv2.DIST_L2, 5)
    skeleton = _skeletonize(canvas > 0)
    if int(skeleton.sum()) == 0:
        return None
    result = _extract_skeleton_strokes(
        canvas, dist, skeleton, expected_strokes=expected_strokes, script=script
    )
    return canvas, dist, skeleton, result


def _refine_over_segmented_canvas(
    canvas: np.ndarray,
    dist: np.ndarray,
    skeleton: np.ndarray,
    result: tuple[Any, ...],
    *,
    expected_strokes: int | None,
    script: str | None,
):
    """Adaptive topology-preserving boundary smoothing for over-segmented glyphs.

    Stage-1 operates on a 512px canvas, so coarse source glyphs (47-64px native) have
    thick, staircase-like edges after upscaling.  The fixed sigma<=5px in
    ``_normalize_mask`` removes pixel noise but cannot suppress the *junction spurs*
    that split one brush stroke into several skeleton branches.  When the initial
    trace overshoots the canonical stroke count by a wide margin, try progressively
    stronger Gaussian boundary smoothing and accept the candidate whose stroke count
    is closer to the prior, as long as >=86% of ink area is retained, junction
    clusters do not increase, ink connected components do not merge, and >=82% of
    skeleton length survives.  Those last two guards are essential because the corpus
    labels traditional/variant forms as the simplified character (e.g. 雲 labelled 云,
    喬 labelled 乔, 開 labelled 开): heavy blur can collapse their legitimate 10-13
    strokes to the simplified canonical count 4-6 and silently destroy real strokes.
    Only over-segmented rows pay the extra skeletonization cost.
    """
    if not expected_strokes or expected_strokes <= 0:
        return canvas, dist, skeleton, result, {}
    stroke_kps = result[0]
    cur_n = len(stroke_kps)
    trigger = max(expected_strokes + 2, int(math.ceil(expected_strokes * 1.45)))
    if cur_n < trigger:
        return canvas, dist, skeleton, result, {}
    ink_mask = canvas > 0
    if not ink_mask.any():
        return canvas, dist, skeleton, result, {}
    med_r = float(np.median(dist[ink_mask])) if ink_mask.any() else 1.0
    base_sigma = min(5.0, max(0.9, 0.50 * med_r + 0.8))
    orig_area = float(canvas.sum())
    try:
        _orig_cc = int(cv2.connectedComponents((ink_mask).astype(np.uint8), connectivity=8)[0]) - 1
    except Exception:
        _orig_cc = 0
    orig_skel_px = int(np.count_nonzero(skeleton > 0))
    cur_junc = int(result[8])
    cur_err = abs(cur_n - expected_strokes)
    best = None
    evaluated: list[dict[str, Any]] = []
    seen_sigma: set[float] = set()
    for factor in (1.8, 2.8, 3.8):
        sigma = round(min(26.0, max(6.0, base_sigma * factor)), 2)
        if sigma in seen_sigma:
            continue
        seen_sigma.add(sigma)
        cand = _blur_mask_canvas(canvas, sigma)
        if int(cand.sum()) == 0:
            continue
        retention = float(cand.sum()) / max(1.0, orig_area)
        if retention < 0.86 or retention > 1.18:
            evaluated.append({"sigma": sigma, "retention": round(retention, 3), "rejected": "area_guard"})
            continue
        scan = _stage1_scan(cand, expected_strokes=expected_strokes, script=script)
        if scan is None:
            evaluated.append({"sigma": sigma, "retention": round(retention, 3), "rejected": "empty_skeleton"})
            continue
        c_canvas, c_dist, c_skel, c_res = scan
        cand_n = len(c_res[0])
        cand_junc = int(c_res[8])
        err = abs(cand_n - expected_strokes)
        try:
            _cand_cc = int(cv2.connectedComponents((c_canvas > 0).astype(np.uint8), connectivity=8)[0]) - 1
        except Exception:
            _cand_cc = _orig_cc
        cand_skel_px = int(np.count_nonzero(c_skel > 0))
        skel_len_ratio = float(cand_skel_px) / max(1.0, float(orig_skel_px))
        # Traditional/variant forms (萬/雲/書/無/喬/開 ...) legitimately have far
        # more strokes than the simplified canonical chassis count.  Heavy blur
        # can merge their real strokes into 3-5 branches while still passing the
        # global ink-area guard.  Reject any candidate that merges ink components
        # or loses >18% of skeleton length (spur removal keeps >90%).
        guard = ""
        if cand_skel_px <= 0:
            guard = "empty_skeleton"
        elif _cand_cc < _orig_cc:
            guard = "component_merge_guard"
        elif skel_len_ratio < 0.82:
            guard = "skeleton_length_guard"
        ok = (not guard) and (err < cur_err) and (cand_n >= 1) and (cand_junc <= cur_junc + 1)
        evaluated.append({
            "sigma": sigma, "retention": round(retention, 3),
            "stroke_count": cand_n, "junctions": cand_junc,
            "components": _cand_cc, "skeleton_len_ratio": round(skel_len_ratio, 3),
            "rejected": guard or None, "accepted": bool(ok),
        })
        if ok and (best is None or (err, -retention) < (best[0], -best[1])):
            best = (err, retention, sigma, c_canvas, c_dist, c_skel, c_res, cand_n)
    if best is None:
        return canvas, dist, skeleton, result, {"applied": False, "base_sigma": round(base_sigma, 2), "candidates": evaluated}
    _, retention, sigma, c_canvas, c_dist, c_skel, c_res, cand_n = best
    return c_canvas, c_dist, c_skel, c_res, {
        "applied": True,
        "base_sigma": round(base_sigma, 2),
        "sigma": sigma,
        "ink_retention": round(retention, 3),
        "stroke_count_before": cur_n,
        "stroke_count_after": cand_n,
        "expected_strokes": expected_strokes,
        "candidates": evaluated,
    }


def extract_stage1_from_mask(
    mask_raw: np.ndarray,
    char: str,
    script: str | None,
    chassis: dict[str, Any] | None,
    prior_decision: dict[str, Any] | None = None,
    resolution_meta: dict[str, Any] | None = None,
    gray_crop: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Extract Stage 1 keypoints from an ink mask. Returns None when mask is empty.

    ``resolution_meta`` carries the native crop dimensions so each row records its
    true source resolution independently of the 512px normalisation canvas.
    ``gray_crop`` optionally supplies the aligned grayscale crop for dryness /
    flying-silk brush priors.
    """
    norm = _normalize_mask(mask_raw)
    if norm is None:
        return None
    canvas, tw, th, nw, nh, ox, oy, _scale = norm
    if int(canvas.sum()) == 0:
        return None
    ref_sc_pre = int(chassis["stroke_count"]) if chassis and chassis.get("stroke_count") is not None else None
    scan0 = _stage1_scan(canvas, expected_strokes=ref_sc_pre, script=script)
    if scan0 is None:
        return None
    canvas, dist, skeleton, _res0 = scan0
    canvas, dist, skeleton, _res0, _smooth_meta = _refine_over_segmented_canvas(
        canvas, dist, skeleton, _res0, expected_strokes=ref_sc_pre, script=script
    )
    (
        stroke_kps,
        heng_angles,
        short_heng_angles,
        arch_ratios,
        wobble_vals,
        ligature_proxy,
        _,
        n_end,
        n_junc,
        merge_meta,
    ) = _res0
    if _smooth_meta:
        merge_meta = dict(merge_meta)
        merge_meta["adaptive_boundary_smoothing"] = _smooth_meta
    if gray_crop is not None:
        try:
            _annotate_stroke_dryness(
                stroke_kps, gray_crop, mask_raw, (canvas, tw, th, nw, nh, ox, oy, _scale)
            )
        except Exception:
            pass

    # structural features on normalised canvas
    ys_c, xs_c = np.nonzero(canvas)
    weights = np.maximum(dist[ys_c, xs_c], 0.1)
    ocx = float((xs_c * weights).sum() / weights.sum())
    ocy = float((ys_c * weights).sum() / weights.sum())
    cen_x = (ocx - PAD) / INNER * 1000.0
    cen_y = (ocy - PAD) / INNER * 1000.0
    bx0 = (ox - PAD) / INNER * 1000.0
    by0 = (oy - PAD) / INNER * 1000.0
    bx1 = (ox + nw - PAD) / INNER * 1000.0
    by1 = (oy + nh - PAD) / INNER * 1000.0

    midx = ox + nw * 0.5
    midy = oy + nh * 0.5
    half = INNER * 0.25
    xa, xb = max(0, int(midx - half)), min(CANVAS, int(midx + half))
    ya, yb = max(0, int(midy - half)), min(CANVAS, int(midy + half))
    core_ratio = float(canvas[ya:yb, xa:xb].sum()) / max(1.0, float(canvas.sum()))

    # component slots from normalised canvas components
    n_cc, labels_cc, stats_cc, cents_cc = cv2.connectedComponentsWithStats(canvas, 8)
    comp_slots: list[dict[str, Any]] = []
    if n_cc > 1:
        order = np.argsort(stats_cc[1:, cv2.CC_STAT_AREA])[::-1][:6] + 1
        total_area = max(1.0, float(canvas.sum()))
        for rank, cid in enumerate(order):
            bx = (float(stats_cc[cid, cv2.CC_STAT_LEFT]) - PAD) / INNER * 1000.0
            by = (float(stats_cc[cid, cv2.CC_STAT_TOP]) - PAD) / INNER * 1000.0
            bw = float(stats_cc[cid, cv2.CC_STAT_WIDTH]) / INNER * 1000.0
            bh = float(stats_cc[cid, cv2.CC_STAT_HEIGHT]) / INNER * 1000.0
            comp_slots.append(
                {
                    "slot_id": f"comp_{rank}",
                    "bbox": [round(bx, 1), round(by, 1), round(bx + bw, 1), round(by + bh, 1)],
                    "centroid": [
                        round((float(cents_cc[cid][0]) - PAD) / INNER * 1000.0, 1),
                        round((float(cents_cc[cid][1]) - PAD) / INNER * 1000.0, 1),
                    ],
                    "area_ratio": round(float(stats_cc[cid, cv2.CC_STAT_AREA]) / total_area, 4),
                }
            )

    # skeleton radii for thick/thin and junction stress
    sr = dist[skeleton]
    if sr.size:
        thick_thin = float(np.percentile(sr, 85) / max(1.2, np.percentile(sr, 25)))
    else:
        mat = dist[canvas > 0]
        thick_thin = float(np.percentile(mat, 85) / max(1.2, np.percentile(mat, 25))) if mat.size else 1.0
    thick_thin = max(1.0, min(4.0, thick_thin))

    if n_junc > 0:
        skel_u8 = (skeleton > 0).astype(np.uint8)
        jr = dist[_skeleton_crossing_number(skel_u8) >= 3]
        rmed = float(np.median(sr)) if sr.size else 1.0
        corner_pause = float(np.mean(jr) / max(1e-3, rmed)) if jr.size else 1.0
        corner_pause = max(0.5, min(2.5, corner_pause))
    else:
        corner_pause = 1.0

    ref_sc = int(chassis["stroke_count"]) if chassis and chassis.get("stroke_count") is not None else None
    ids_op = str(chassis.get("ids_operator") or "single") if chassis else "single"
    sc = len(stroke_kps)
    kang_deg = round(float(np.median(heng_angles or short_heng_angles)), 2) if (heng_angles or short_heng_angles) else 0.0
    has_heng = bool(any(s["stroke_class"] == "heng" for s in stroke_kps) or kang_deg != 0.0 or heng_angles or short_heng_angles)
    arch_ratio = round(float(np.median(arch_ratios)), 4) if arch_ratios else 0.0
    ink_density = round(min(0.95, float(canvas.sum()) / max(1.0, float(nw * nh) * 1.35)), 3)
    wobble_vals_filtered = [v for v in wobble_vals if v > 0.0]
    wavy_cnt = int(sum(1 for v in wobble_vals_filtered if v > 6.5))
    wobble_rms = round(float(np.median(wobble_vals_filtered)), 2) if wobble_vals_filtered else 0.0

    stage1_st = stage1_prior_status(prior_decision, sc)
    rmeta = resolution_meta if isinstance(resolution_meta, dict) else {}
    native_max_side = rmeta.get("native_max_side")
    native_min_side = rmeta.get("native_min_side")
    if native_max_side is None:
        native_max_side = int(max(mask_raw.shape[:2]))
    if native_min_side is None:
        native_min_side = int(min(mask_raw.shape[:2]))
    native_stroke_px = None
    all_widths_em: list[float] = []
    for st in stroke_kps:
        for wv in st.get("width_samples_em") or []:
            try:
                fv = float(wv)
            except (TypeError, ValueError):
                continue
            if fv > 0.0:
                all_widths_em.append(fv)
    if all_widths_em:
        all_widths_em.sort()
        med_w = all_widths_em[len(all_widths_em) // 2]
        native_stroke_px = med_w * float(native_max_side) / 1000.0
    res_info = build_resolution_meta(
        float(native_max_side),
        float(native_min_side),
        native_stroke_px=native_stroke_px,
        upscale_factor=max(1.0, INNER / max(1.0, float(native_max_side))),
    )
    res_info["resolution_tier_crop"] = classify_resolution_tier(float(native_max_side))
    structural = {
        "ink_bbox": [round(bx0, 1), round(by0, 1), round(bx1, 1), round(by1, 1)],
        "optical_centroid": [round(cen_x, 1), round(cen_y, 1)],
        "zhonggong_ratio": round(core_ratio, 3),
        "aspect_ratio": round(tw / max(1.0, float(th)), 3),
        "lr_ratio": round(float(np.count_nonzero(xs_c < ocx)) / max(1, len(xs_c)), 3),
        "tb_ratio": round(float(np.count_nonzero(ys_c < ocy)) / max(1, len(ys_c)), 3),
        "enclosure_leg_ratio": None,
        "ids_operator": ids_op,
        "component_slots": comp_slots,
        "avoidance_pairs": [],
        "benchmark_stroke_count": ref_sc,
        "stroke_count_delta": (sc - ref_sc) if ref_sc is not None else None,
        "prior_decision": stage1_st,
        "prior_under_stroke": bool(stage1_st.get("stage1_under_stroke", False)),
        "resolution": res_info,
    }
    _smoothing_meta = merge_meta.get("adaptive_boundary_smoothing") if isinstance(merge_meta, dict) else None
    if _smoothing_meta:
        structural["boundary_smoothing"] = _smoothing_meta
    ligature_rate = min(1.0, float(n_junc) / max(1.0, float(sc)))
    _entry_counts: dict[str, int] = {}
    _exit_counts: dict[str, int] = {}
    _face_counts: dict[str, int] = {}
    _dry_vals: list[float] = []
    _silk_vals: list[float] = []
    for _st in stroke_kps:
        for _key, _cnt in (("entry_style", _entry_counts), ("exit_style", _exit_counts), ("face_state", _face_counts)):
            _val = str(_st.get(_key) or "")
            if _val:
                _cnt[_val] = _cnt.get(_val, 0) + 1
        if _st.get("dryness_mean") is not None:
            try:
                _dry_vals.append(float(_st["dryness_mean"]))
            except (TypeError, ValueError):
                pass
        if _st.get("flying_silk_strength") is not None:
            try:
                _silk_vals.append(float(_st["flying_silk_strength"]))
            except (TypeError, ValueError):
                pass
    style = {
        "kangjian_deg": kang_deg,
        "arch_ratio": arch_ratio,
        "thick_thin_ratio": round(thick_thin, 3),
        "ligature_rate": round(ligature_rate, 3),
        "corner_pause_index": round(corner_pause, 3),
        "ink_density": ink_density,
        "reversed_strokes_count": 0,
        "wavy_strokes_count": wavy_cnt,
        "wobble_rms_px": wobble_rms,
        "has_horizontal_stroke": has_heng,
        "kangjian_deg_raw": kang_deg if has_heng else None,
        "entry_style_distribution": _entry_counts,
        "exit_style_distribution": _exit_counts,
        "face_state_distribution": _face_counts,
        "dryness_mean": round(float(sum(_dry_vals) / len(_dry_vals)), 4) if _dry_vals else None,
        "flying_silk_mean": round(float(sum(_silk_vals) / len(_silk_vals)), 4) if _silk_vals else None,
    }
    return {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "char": char,
        "script_category": script or "unknown",
        "structural_keypoints": structural,
        "stroke_keypoints": stroke_kps,
        "style_keypoints": style,
        "skeleton_stats": {
            "endpoints": n_end,
            "junctions": n_junc,
            "normalized_mask_px": int(canvas.sum()),
            "stroke_geometry": merge_meta,
        },
    }


def n8_for_canvas(canvas: np.ndarray) -> np.ndarray:
    p = np.pad(canvas, 1)
    return (
        p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
        + p[1:-1, :-2] + p[1:-1, 2:]
        + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    )


def _skeleton_crossing_number(skel_u8: np.ndarray) -> np.ndarray:
    """Rutovitz 8-neighborhood crossing number (0->1 transitions around clockwise ring).

    Unlike raw 8-neighbor degree, crossing number avoids counting 4-connected diagonal
    staircase L-corners on curved strokes as false topological junctions.
    """
    p = np.pad(skel_u8, 1)
    r0, r1, r2, r3 = p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:]
    r4, r5, r6, r7 = p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]
    cn = (
        ((r0 == 0) & (r1 > 0)).astype(np.uint8)
        + ((r1 == 0) & (r2 > 0)).astype(np.uint8)
        + ((r2 == 0) & (r3 > 0)).astype(np.uint8)
        + ((r3 == 0) & (r4 > 0)).astype(np.uint8)
        + ((r4 == 0) & (r5 > 0)).astype(np.uint8)
        + ((r5 == 0) & (r6 > 0)).astype(np.uint8)
        + ((r6 == 0) & (r7 > 0)).astype(np.uint8)
        + ((r7 == 0) & (r0 > 0)).astype(np.uint8)
    )
    return cn * skel_u8


# ---------------------------------------------------------------------------
# row constructors
# ---------------------------------------------------------------------------
def _stage1_ok_row(
    record: sqlite3.Row,
    grade: str,
    features: dict[str, Any],
    now: str,
) -> dict[str, Any]:
    sk = dict(features["structural_keypoints"])
    sz = features["style_keypoints"]
    strokes = features["stroke_keypoints"]
    if "geometry_confidence" not in sk:
        sk["geometry_confidence"] = score_stage1_geometry(
            strokes, sk, skeleton_stats=features.get("skeleton_stats")
        )
    comp = zlib.compress(json.dumps(strokes, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), 6)
    return {
        "record_id": record["record_id"],
        "source_id": record["source_id"],
        "dataset_id": record["dataset_id"],
        "char": record["char"],
        "script": record["script"],
        "calligrapher": record["calligrapher"],
        "status": "ok",
        "quality_grade": grade,
        "ink_bbox_json": _json_compact(sk["ink_bbox"]),
        "stroke_count": int(len(strokes)),
        "structural_json": _json_compact(sk),
        "style_json": _json_compact(sz),
        "stroke_keypoints_z": comp,
        "created_at": now,
    }


def _stage1_stub_row(record: sqlite3.Row, status: str, grade: str | None, now: str, detail: str | None = None) -> dict[str, Any]:
    return {
        "record_id": record["record_id"],
        "source_id": record["source_id"],
        "dataset_id": record["dataset_id"],
        "char": record["char"],
        "script": record["script"],
        "calligrapher": record["calligrapher"],
        "status": status,
        "quality_grade": grade,
        "ink_bbox_json": None,
        "stroke_count": 0,
        "structural_json": _json_compact({"detail": detail}) if detail else None,
        "style_json": None,
        "stroke_keypoints_z": None,
        "created_at": now,
    }


# ---------------------------------------------------------------------------
# worker (one task per source image; decodes page once for all its chars)
# ---------------------------------------------------------------------------
def _load_chassis(path: str | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path:
        return out
    p = Path(path)
    if not p.exists():
        return out
    try:
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                ch = r.get("char")
                if ch:
                    out[ch] = {
                        "ids_operator": r.get("ids_operator") or r.get("structure_op") or "single",
                        "stroke_count": r.get("stroke_count"),
                        "components": r.get("components") or [],
                        "stroke_order_priors": r.get("stroke_order_priors") or [],
                    }
    except Exception:
        return out
    return out


def _create_repair_agent_provider(vision_config: Any | None) -> Any | None:
    if vision_config is None:
        return None
    try:
        from dataclasses import replace as _dc_replace
        from mogu.vision.provider import create_vlm_provider
        model = str(getattr(vision_config, "model_repair_critic", "") or getattr(vision_config, "model_noise_curator", "") or "").strip()
        if not model:
            return None
        patched = _dc_replace(vision_config, model_repair_critic=model)
        cache = str(getattr(vision_config, "cache_dir", "") or "")
        return create_vlm_provider(patched, role="repair_critic", cache_dir=Path(cache) if cache else None)
    except Exception:
        return None


def _worker_init(
    db_path: str,
    cache_dir: str,
    mode: str,
    chassis_path: str | None,
    skip_existing: bool,
    lake_mode: bool = False,
    char_prior_snapshot_path: str | None = None,
    repair_agent: bool = False,
    vision_config: Any | None = None,
    repair_agent_out_dir: str | None = None,
    visual_grades_path: str | None = None,
) -> None:
    cv2.setNumThreads(1)
    dbp = Path(db_path).resolve()
    conn = sqlite3.connect(f"{dbp.as_uri()}?mode=ro", uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    _WORKER.clear()
    visual_map = _STAGE0_VISUAL_GRADE_MAP
    if not visual_map and visual_grades_path:
        from mogu.corpus.source_grading import build_stage0_visual_grade_map
        visual_map = build_stage0_visual_grade_map(visual_grades_path)
    agent_provider = _create_repair_agent_provider(vision_config) if repair_agent else None
    _WORKER.update(
        {
            "conn": conn,
            "visual_grade_map": visual_map,
            "cache_dir": Path(cache_dir),
            "mode": mode,
            "skip_existing": bool(skip_existing),
            "lake_mode": bool(lake_mode),
            "chassis": _load_chassis(chassis_path),
            "char_prior_snapshot": load_char_prior_snapshot(char_prior_snapshot_path),
            "repair_agent_provider": agent_provider,
            "repair_agent_out_dir": Path(repair_agent_out_dir) if repair_agent_out_dir else (dbp.parent / "repair_agent_evidence"),
        }
    )


def _process_source_task(args: tuple[Any, ...]) -> dict[str, Any]:
    """Pool worker entry: ``(source_id[, skip0_ids, skip1_ids])``."""
    return _process_source(*args)


def _parse_json_obj(raw: Any) -> dict[str, Any]:
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        v = json.loads(raw)
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}


def _parse_bbox(raw: Any) -> list[float] | None:
    if not raw:
        return None
    try:
        v = json.loads(raw) if isinstance(raw, str) else raw
        if isinstance(v, list) and len(v) == 4:
            vals = [float(x) for x in v]
            if all(math.isfinite(x) for x in vals):
                return vals
    except Exception:
        return None
    return None


def _process_source(
    source_id: str,
    skip0_ids: Iterable[str] | None = None,
    skip1_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    st = _WORKER
    conn: sqlite3.Connection = st["conn"]
    cache_dir: Path = st["cache_dir"]
    mode: str = st["mode"]
    skip_existing: bool = st["skip_existing"]
    chassis_map: dict[str, dict[str, Any]] = st["chassis"]

    now = _utc_now()
    source = conn.execute("SELECT * FROM corpus_sources WHERE source_id = ?", (source_id,)).fetchone()
    if source is None:
        return {"source_id": source_id, "stage0": [], "stage1": [], "processed": 0, "errors": 1}
    source_meta = _parse_json_obj(source["metadata_json"])
    provenance_default = _provenance_class(source["dataset_id"], source_meta)
    chars = conn.execute(
        "SELECT * FROM corpus_characters WHERE source_id = ? ORDER BY COALESCE(char_index, 0), record_id",
        (source_id,),
    ).fetchall()
    if not chars:
        return {"source_id": source_id, "stage0": [], "stage1": [], "processed": 0, "errors": 0}

    if skip_existing:
        existing0: set[str] = set()
        existing1: set[str] = set()
        if bool(st.get("lake_mode")):
            # Native Parquet lake mode: stage tables are not in SQLite.  The
            # parent precomputes already-present record ids and passes only the
            # (usually tiny) partial lists needed for this source.
            if mode in ("stage0", "stage01"):
                existing0 = set(skip0_ids or ())
            if mode in ("stage1", "stage01"):
                existing1 = set(skip1_ids or ())
        else:
            if mode in ("stage0", "stage01"):
                existing0 = {
                    r[0]
                    for r in conn.execute("SELECT record_id FROM corpus_stage0 WHERE source_id = ?", (source_id,))
                }
            if mode in ("stage1", "stage01"):
                existing1 = {
                    r[0]
                    for r in conn.execute("SELECT record_id FROM corpus_stage1 WHERE source_id = ?", (source_id,))
                }
        filtered = []
        for c in chars:
            rid = c["record_id"]
            need0 = (mode in ("stage0", "stage01")) and rid not in existing0
            need1 = (mode in ("stage1", "stage01")) and rid not in existing1
            if need0 or need1:
                filtered.append(c)
        chars = filtered
        if not chars:
            return {"source_id": source_id, "stage0": [], "stage1": [], "processed": 0, "errors": 0}

    image = conn.execute("SELECT * FROM corpus_images WHERE source_id = ?", (source_id,)).fetchone()
    image_path = None
    image_w = image_h = None
    if image is not None and str(image["status"]) == "ok":
        image_path = cache_dir / str(image["local_relpath"])
        image_w, image_h = image["image_width"], image["image_height"]

    def rows_for_failure(defect: str, status: str, detail: str | None = None) -> tuple[list[dict], list[dict]]:
        r0, r1 = [], []
        for c in chars:
            if mode in ("stage0", "stage01"):
                row = _failed_stage0_row(
                    c,
                    provenance_class=provenance_default,
                    defect=defect,
                    image_w=image_w,
                    image_h=image_h,
                    now=now,
                )
                r0.append(row)
            if mode in ("stage1", "stage01"):
                r1.append(_stage1_stub_row(c, status, "C" if mode == "stage01" else None, now, detail))
        return r0, r1

    if image_path is None:
        r0, r1 = rows_for_failure("image_unavailable", "no_image")
        return {"source_id": source_id, "stage0": r0, "stage1": r1, "processed": len(chars), "errors": len(chars)}
    gray = load_gray_image(image_path)
    if gray is None:
        r0, r1 = rows_for_failure("image_decode_failed", "image_decode_failed")
        return {"source_id": source_id, "stage0": r0, "stage1": r1, "processed": len(chars), "errors": len(chars)}
    if image_w is None or image_h is None:
        image_h, image_w = gray.shape[:2]

    out0: list[dict[str, Any]] = []
    out1: list[dict[str, Any]] = []
    errors = 0
    for c in chars:
        bbox = _parse_bbox(c["bbox_norm_json"])
        if bbox is not None:
            crop, clip_ratio, _ = crop_with_bbox(gray, bbox)
            if crop.ndim != 2 or crop.size == 0:
                if mode in ("stage0", "stage01"):
                    out0.append(
                        _failed_stage0_row(
                            c,
                            provenance_class=provenance_default,
                            defect="bbox_invalid" if clip_ratio >= 1.0 else "crop_too_small",
                            image_w=image_w,
                            image_h=image_h,
                            now=now,
                        )
                    )
                if mode in ("stage1", "stage01"):
                    out1.append(_stage1_stub_row(c, "crop_invalid", "C" if mode == "stage01" else None, now))
                errors += 1
                continue
        else:
            # HCSU isolated glyph: full image is the crop and has no bbox
            crop, clip_ratio = gray, 0.0
            if crop.ndim != 2 or crop.size == 0:
                if mode in ("stage0", "stage01"):
                    out0.append(
                        _failed_stage0_row(
                            c,
                            provenance_class=provenance_default,
                            defect="crop_too_small",
                            image_w=image_w,
                            image_h=image_h,
                            now=now,
                        )
                    )
                if mode in ("stage1", "stage01"):
                    out1.append(_stage1_stub_row(c, "crop_invalid", "C" if mode == "stage01" else None, now))
                errors += 1
                continue

        chassis_entry = chassis_map.get(c["char"])
        snap_map = st.get("char_prior_snapshot") or {}
        snap_entry = snap_map.get(f"{c['char']}|{str(c['script'] or '').strip().lower()}") or snap_map.get(c["char"])
        char_prior = build_char_prior(c["char"], c["script"], chassis_entry, snap_entry)
        _agent_kwargs = {
            "repair_agent_provider": st.get("repair_agent_provider"),
            "repair_agent_out_dir": st.get("repair_agent_out_dir"),
            "repair_agent_glyph_id": c["record_id"],
            "repair_agent_char": c["char"],
            "repair_agent_script": c["script"],
        }
        fields0, _mgray, mask_raw = compute_stage0_from_crop(
            crop, clip_ratio, source_meta, c["dataset_id"], image_w, image_h, char_prior=char_prior, **_agent_kwargs
        )
        grade0 = fields0["quality_grade"]
        # Edge-clipping repair: recrop directly from the original page with padding
        # around the clipped boundary so genuine strokes outside the tight bbox are
        # not permanently cut off.  Only accepted if the expanded crop strictly
        # improves the deterministic gate key.
        _def0: list[str] = []
        try:
            _def0 = list(json.loads(fields0.get("defect_tags_json") or "[]"))
        except Exception:
            pass
        if (
            bbox is not None
            and grade0 != "A"
            and bool(set(_def0) & {"edge_clipping", "bbox_partial_clip"})
        ):
            x0, y0, x1, y1 = [float(v) for v in bbox[:4]]
            bw, bh = max(1e-4, x1 - x0), max(1e-4, y1 - y0)
            pad = 0.08
            # edge_clipping means ink touches the crop boundary. Expand only the
            # boundaries that actually carry ink so tight neighbor glyphs are not
            # pulled into the crop; clamped to page bounds.
            _mk = mask_raw > 0
            touch_l = bool(_mk.size and _mk[:, :2].any())
            touch_r = bool(_mk.size and _mk[:, -2:].any())
            touch_t = bool(_mk.size and _mk[:2, :].any())
            touch_b = bool(_mk.size and _mk[-2:, :].any())
            if not (touch_l or touch_r or touch_t or touch_b):
                touch_l = touch_r = touch_t = touch_b = True
            ex0 = max(0.0, x0 - bw * pad) if touch_l else x0
            ey0 = max(0.0, y0 - bh * pad) if touch_t else y0
            ex1 = min(1.0, x1 + bw * pad) if touch_r else x1
            ey1 = min(1.0, y1 + bh * pad) if touch_b else y1
            if (ex1 - ex0) > bw * 1.01 or (ey1 - ey0) > bh * 1.01:
                exp_bbox = [ex0, ey0, ex1, ey1]
                exp_crop, exp_clip, _ = crop_with_bbox(gray, exp_bbox)
                if exp_crop.ndim == 2 and exp_crop.size > 0:
                    exp_fields, _exp_gray, exp_mask = compute_stage0_from_crop(
                        exp_crop,
                        exp_clip,
                        source_meta,
                        c["dataset_id"],
                        image_w,
                        image_h,
                        char_prior=char_prior,
                        repair_context={
                            "source_recrop": {
                                "original_bbox_norm": [round(float(v), 6) for v in bbox[:4]],
                                "expanded_bbox_norm": [round(float(v), 6) for v in exp_bbox],
                                "pad_frac": pad,
                            }
                        },
                        **_agent_kwargs,
                    )
                    _rank = {"A": 0, "B": 1, "C": 2}
                    def _k0(f: dict[str, Any]) -> tuple[int, int]:
                        try:
                            dd = len(json.loads(f.get("defect_tags_json") or "[]"))
                        except Exception:
                            dd = 0
                        return (_rank.get(str(f.get("quality_grade") or "C"), 2), dd)
                    try:
                        _bm0 = json.loads(fields0.get("metrics_json") or "{}")
                        _em0 = json.loads(exp_fields.get("metrics_json") or "{}")
                    except Exception:
                        _bm0, _em0 = {}, {}
                    _largest_base = float(_bm0.get("largest_component_ratio") or 0.0)
                    _largest_exp = float(_em0.get("largest_component_ratio") or 0.0)
                    _sig_base = int(_bm0.get("ink_components_significant") or 0)
                    _sig_exp = int(_em0.get("ink_components_significant") or 0)
                    _edge_base = float(_bm0.get("edge_ink_ratio") or 0.0)
                    _edge_exp = float(_em0.get("edge_ink_ratio") or 0.0)
                    _neighbor_safe = (
                        _largest_exp >= _largest_base * 0.98
                        and _sig_exp <= _sig_base
                        and _edge_exp <= max(0.02, _edge_base * 0.5)
                        and _edge_exp <= 0.15
                    )
                    if _neighbor_safe and _k0(exp_fields) < _k0(fields0):
                        crop, clip_ratio, bbox = exp_crop, exp_clip, exp_bbox
                        fields0, _mgray, mask_raw = exp_fields, _exp_gray, exp_mask
                        grade0 = fields0["quality_grade"]
        # Re-apply the audited per-glyph visual grade after deterministic Stage-0
        # gates/repair.  Without this, rerunning Stage 0 silently discards every
        # manual/visual decision in visual_source_grades.jsonl (partial_stroke and
        # partial_detail rows become production-eligible A again and poison Stage 2/3).
        _vg_map = st.get("visual_grade_map") or {}
        _vg_record = None
        if _vg_map:
            try:
                from mogu.corpus.source_grading import compact_stage0_lookup, apply_visual_grade_to_stage0_row
                _vg_record = compact_stage0_lookup(
                    {
                        "record_id": c["record_id"],
                        "source_id": c["source_id"],
                        "char": c["char"],
                        "script": c["script"],
                    },
                    _vg_map,
                )
                if _vg_record is not None:
                    fields0 = apply_visual_grade_to_stage0_row(fields0, _vg_record)
                    grade0 = fields0["quality_grade"]
            except Exception as exc:  # noqa: BLE001
                # Never lose the row if a legacy registry entry is malformed.
                print(f"[stage01] WARN visual grade apply failed for {c['record_id']}: {exc}", file=sys.stderr, flush=True)
        if mode in ("stage0", "stage01"):
            row0 = dict(fields0)
            row0.update(
                {
                    "record_id": c["record_id"],
                    "source_id": c["source_id"],
                    "dataset_id": c["dataset_id"],
                    "char": c["char"],
                }
            )
            row0.setdefault("created_at", now)
            row0["created_at"] = now
            out0.append(row0)

        if mode in ("stage1", "stage01"):
            _dtags = fields0.get("defect_tags_json") or ""
            if _vg_record is not None and _vg_record.get("visual_grade") == "unusable":
                # Explicitly discarded at visual grading: keep the registered Stage-0
                # decision but spend no Stage-1 work and emit no geometry for it.
                out1.append(_stage1_stub_row(c, "visual_unusable", "C", now))
                continue
            if "empty_ink" in _dtags or "solid_or_blank_ink" in _dtags or "flat_or_empty_image" in _dtags:
                out1.append(_stage1_stub_row(c, "no_ink", grade0, now))
                continue
            try:
                try:
                    m0 = json.loads(fields0.get("metrics_json") or "{}")
                except Exception:
                    m0 = {}
                prior_decision = {k: v for k, v in m0.items() if k.startswith("prior_") or k == "char_prior_applied"}
                features = extract_stage1_from_mask(
                    mask_raw,
                    c["char"],
                    c["script"],
                    chassis_entry,
                    prior_decision=prior_decision,
                    resolution_meta={
                        "native_max_side": max(crop.shape[:2]),
                        "native_min_side": min(crop.shape[:2]),
                    },
                    gray_crop=_mgray,
                )
            except Exception as exc:  # noqa: BLE001
                errors += 1
                out1.append(_stage1_stub_row(c, "extract_error", grade0, now, f"{type(exc).__name__}: {exc}"[:180]))
                continue
            if features is None:
                out1.append(_stage1_stub_row(c, "no_ink", grade0, now))
            else:
                row1 = _stage1_ok_row(c, grade0, features, now)
                out1.append(row1)
    # when stage1-only, quality_grade is included from in-memory stage0 computation above
    return {"source_id": source_id, "stage0": out0, "stage1": out1, "processed": len(chars), "errors": errors}


# ---------------------------------------------------------------------------
# DB upserts and orchestration
# ---------------------------------------------------------------------------
_STAGE0_COLS = [
    "record_id", "source_id", "dataset_id", "char", "provenance_class", "quality_grade",
    "clarity_score", "damage_score", "visual_gate_status", "production_eligible",
    "reference_only", "defect_tags_json", "crop_px_w", "crop_px_h", "image_width",
    "image_height", "ink_ratio", "edge_ink_ratio", "blur_score", "contrast",
    "ink_components", "bbox_clip_ratio", "metrics_json", "created_at",
]
_STAGE1_COLS = [
    "record_id", "source_id", "dataset_id", "char", "script", "calligrapher", "status",
    "quality_grade", "ink_bbox_json", "stroke_count", "structural_json", "style_json",
    "stroke_keypoints_z", "created_at",
]


def _upsert_rows(conn: sqlite3.Connection, table: str, cols: list[str], rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    placeholders = ",".join("?" for _ in cols)
    updates = ",".join(f"{c}=excluded.{c}" for c in cols if c != "record_id")
    sql = f"INSERT INTO {table} ({','.join(cols)}) VALUES ({placeholders}) ON CONFLICT(record_id) DO UPDATE SET {updates}"
    conn.executemany(sql, [tuple(r.get(c) for c in cols) for r in rows])


def _select_sources(
    conn: sqlite3.Connection,
    *,
    datasets: list[str] | None,
    limit_sources: int | None,
    only_existing_images: bool,
) -> list[str]:
    sql = "SELECT DISTINCT c.source_id AS source_id FROM corpus_characters c JOIN corpus_sources s ON s.source_id=c.source_id"
    where = []
    params: list[Any] = []
    if datasets:
        where.append("c.dataset_id IN (" + ",".join("?" for _ in datasets) + ")")
        params.extend(datasets)
    if only_existing_images:
        where.append("EXISTS (SELECT 1 FROM corpus_images i WHERE i.source_id=c.source_id AND i.status='ok')")
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY c.source_id"
    if limit_sources is not None:
        sql += " LIMIT ?"
        params.append(int(limit_sources))
    return [str(r[0]) for r in conn.execute(sql, params)]


def _build_summary(
    conn: sqlite3.Connection | None,
    *,
    db_path: Path,
    cache_dir: Path,
    mode: str,
    elapsed: float,
    processed_chars: int,
    error_chars: int,
    sources_processed: int,
    lake_dir: Path | None = None,
) -> dict[str, Any]:
    now = _utc_now()
    from mogu.store import lakehouse as _lh
    if lake_dir is not None:
        total_chars = int(_lh.query_lake_one(db_path, lake_dir, "SELECT COUNT(*) AS n FROM corpus_characters")["n"])
        s0_total = int(_lh.query_lake_one(db_path, lake_dir, "SELECT COUNT(*) AS n FROM corpus_stage0")["n"])
        s1_total = int(_lh.query_lake_one(db_path, lake_dir, "SELECT COUNT(*) AS n FROM corpus_stage1")["n"])
        s0_rows = _lh.iter_lake_rows(
            db_path, lake_dir,
            "SELECT dataset_id, provenance_class, quality_grade, visual_gate_status, production_eligible, reference_only, defect_tags_json FROM corpus_stage0",
        )
        s1_rows = _lh.iter_lake_rows(
            db_path, lake_dir,
            "SELECT dataset_id, script, status, quality_grade, stroke_count, "
            "zhonggong_ratio, ink_density, thick_thin_ratio, ligature_rate, "
            "has_horizontal_stroke, kangjian_deg, arch_ratio, stroke_count_delta "
            "FROM corpus_stage1_features",
        )
    else:
        assert conn is not None
        total_chars = int(conn.execute("SELECT COUNT(*) FROM corpus_characters").fetchone()[0])
        s0_total = int(conn.execute("SELECT COUNT(*) FROM corpus_stage0").fetchone()[0])
        s1_total = int(conn.execute("SELECT COUNT(*) FROM corpus_stage1").fetchone()[0])
        s0_rows = None
        s1_rows = None
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "generated_at": now,
        "db_path": str(db_path),
        "cache_dir": str(cache_dir),
        "mode": mode,
        "elapsed_sec": round(elapsed, 2),
        "run": {
            "sources_processed": sources_processed,
            "characters_processed": processed_chars,
            "characters_with_error": error_chars,
        },
        "scope": {"characters_total": total_chars},
        "coverage": {
            "characters_total": total_chars,
            "stage0_rows": s0_total,
            "stage1_rows": s1_total,
            "stage0_coverage": round(s0_total / max(1, total_chars), 6),
            "stage1_coverage": round(s1_total / max(1, total_chars), 6),
        },
        "thresholds": THRESHOLDS,
    }

    s0: dict[str, Any] = {
        "records": s0_total,
        "by_grade": {},
        "by_gate": {},
        "by_provenance": {},
        "by_dataset": {},
        "production_eligible": 0,
        "reference_only": 0,
        "defect_counts": {},
    }
    stage0_iter = s0_rows if s0_rows is not None else conn.execute(
        "SELECT dataset_id, provenance_class, quality_grade, visual_gate_status, production_eligible, reference_only, defect_tags_json FROM corpus_stage0"
    )
    for row in stage0_iter:
        ds = row["dataset_id"] or "unknown"
        grade = row["quality_grade"] or "unknown"
        gate = row["visual_gate_status"] or "unknown"
        prov = row["provenance_class"] or "unknown"
        s0["by_grade"][grade] = s0["by_grade"].get(grade, 0) + 1
        s0["by_gate"][gate] = s0["by_gate"].get(gate, 0) + 1
        s0["by_provenance"][prov] = s0["by_provenance"].get(prov, 0) + 1
        s0["production_eligible"] += int(row["production_eligible"] or 0)
        s0["reference_only"] += int(row["reference_only"] or 0)
        dss = s0["by_dataset"].setdefault(ds, {"total": 0, "by_grade": {}, "production_eligible": 0, "reference_only": 0})
        dss["total"] += 1
        dss["by_grade"][grade] = dss["by_grade"].get(grade, 0) + 1
        dss["production_eligible"] += int(row["production_eligible"] or 0)
        dss["reference_only"] += int(row["reference_only"] or 0)
        try:
            defects = json.loads(row["defect_tags_json"] or "[]")
        except Exception:
            defects = []
        for tag in defects:
            s0["defect_counts"][tag] = s0["defect_counts"].get(tag, 0) + 1
    _vg_counts: dict[str, int] = {}
    if s0.get("defect_counts"):
        for _tag, _cnt in s0["defect_counts"].items():
            if _tag == "visual_partial_stroke":
                _vg_counts["partial_stroke"] = int(_cnt)
            elif _tag == "visual_partial_detail":
                _vg_counts["partial_detail"] = int(_cnt)
            elif _tag.startswith("visual_unusable"):
                _vg_counts["unusable"] = _vg_counts.get("unusable", 0) + int(_cnt)
        # Any remaining rows without a partial/unusable visual defect tag are full_*.
        # We cannot split full_clean vs full_minor from defect tags alone; report the
        # combined full grade count so the summary matches Stage-0 eligibility totals.
        _n_vg_partial = _vg_counts.get("partial_stroke", 0) + _vg_counts.get("partial_detail", 0) + _vg_counts.get("unusable", 0)
        _vg_counts["full_clean_or_minor"] = max(0, int(s0_total) - _n_vg_partial)
        s0["by_visual_grade"] = _vg_counts
    summary["stage0"] = s0

    s1: dict[str, Any] = {
        "records": s1_total,
        "by_status": {},
        "by_dataset": {},
        "by_script": {},
        "by_quality_grade": {},
    }
    n_ok = 0
    sum_stroke = 0.0
    sum_ink = 0.0
    sum_core = 0.0
    sum_thick = 0.0
    sum_lig = 0.0
    kangs: list[float] = []
    sum_kang = 0.0
    n_arch = 0
    sum_arch = 0.0
    deltas: list[int] = []
    stage1_iter = s1_rows if s1_rows is not None else conn.execute(
        "SELECT dataset_id, script, status, quality_grade, stroke_count, structural_json, style_json FROM corpus_stage1"
    )
    for row in stage1_iter:
        ds = row["dataset_id"] or "unknown"
        script = row["script"] or "unknown"
        status = row["status"] or "unknown"
        grade = row["quality_grade"] or "unknown"
        s1["by_status"][status] = s1["by_status"].get(status, 0) + 1
        s1["by_dataset"][ds] = s1["by_dataset"].get(ds, 0) + 1
        s1["by_script"][script] = s1["by_script"].get(script, 0) + 1
        s1["by_quality_grade"][grade] = s1["by_quality_grade"].get(grade, 0) + 1
        if status != "ok":
            continue
        n_ok += 1
        sum_stroke += float(row["stroke_count"] or 0)
        if lake_dir is not None:
            # Typed numeric projection columns (no JSON parsing per row).
            sum_ink += float(row["ink_density"] or 0.0)
            sum_core += float(row["zhonggong_ratio"] or 0.0)
            sum_thick += float(row["thick_thin_ratio"] or 0.0)
            sum_lig += float(row["ligature_rate"] or 0.0)
            if row["has_horizontal_stroke"] and row["kangjian_deg"] is not None:
                kval = float(row["kangjian_deg"] or 0.0)
                kangs.append(kval)
                sum_kang += kval
            if row["arch_ratio"] is not None:
                sum_arch += float(row["arch_ratio"] or 0.0)
                n_arch += 1
            if row["stroke_count_delta"] is not None:
                deltas.append(int(row["stroke_count_delta"]))
        else:
            try:
                sk = json.loads(row["structural_json"] or "{}")
                sz = json.loads(row["style_json"] or "{}")
            except Exception:
                continue
            sum_ink += float(sz.get("ink_density") or 0.0)
            sum_core += float(sk.get("zhonggong_ratio") or 0.0)
            sum_thick += float(sz.get("thick_thin_ratio") or 0.0)
            sum_lig += float(sz.get("ligature_rate") or 0.0)
            if sz.get("has_horizontal_stroke") and sz.get("kangjian_deg") is not None:
                kval = float(sz.get("kangjian_deg") or 0.0)
                kangs.append(kval)
                sum_kang += kval
            if sz.get("arch_ratio") is not None:
                sum_arch += float(sz.get("arch_ratio") or 0.0)
                n_arch += 1
            d = sk.get("stroke_count_delta")
            if d is not None:
                deltas.append(int(d))
    if n_ok:
        s1["mean_stroke_count"] = round(sum_stroke / n_ok, 3)
        s1["mean_ink_density"] = round(sum_ink / n_ok, 4)
        s1["mean_zhonggong_ratio"] = round(sum_core / n_ok, 4)
        s1["mean_thick_thin_ratio"] = round(sum_thick / n_ok, 4)
        s1["mean_ligature_rate"] = round(sum_lig / n_ok, 4)
    if kangs:
        ks = sorted(kangs)
        s1["kangjian"] = {
            "n": len(ks),
            "mean_deg": round(sum_kang / len(ks), 3),
            "median_deg": round(float(np.median(ks)), 3),
            "p10": round(float(np.percentile(ks, 10)), 3),
            "p90": round(float(np.percentile(ks, 90)), 3),
        }
    if n_arch:
        s1["mean_arch_ratio"] = round(sum_arch / n_arch, 4)
    if deltas:
        s1["stroke_count_delta"] = {
            "n": len(deltas),
            "mean": round(float(np.mean(deltas)), 3),
            "median": round(float(np.median(deltas)), 3),
            "abs_le_2_rate": round(sum(1 for d in deltas if abs(d) <= 2) / len(deltas), 4),
        }
    summary["stage1"] = s1
    return summary


def run_stage01(
    db_path: str | Path,
    cache_dir: str | Path,
    *,
    mode: str = "stage01",
    datasets: list[str] | None = None,
    workers: int | None = None,
    limit_sources: int | None = None,
    skip_existing: bool = False,
    chassis_path: str | Path | None = None,
    progress: bool = True,
    flush_batch: int = 2000,
    chunksize: int | None = None,
    lake_dir: str | Path | None = None,
    stage_store: str = "auto",
    char_prior_snapshot_path: str | Path | None = None,
    repair_agent: bool = False,
    vision_config: Any | None = None,
    repair_agent_out_dir: str | Path | None = None,
    visual_grades_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run Stage 0 / Stage 1 processing over all harvested characters.

    ``mode`` is one of ``stage0``, ``stage1`` or ``stage01`` (both).
    Processing is source-centric (one page image decode feeds all its character crops).
    """
    if mode not in ("stage0", "stage1", "stage01"):
        raise ValueError(f"unknown stage mode: {mode}")
    db = Path(db_path)
    cache = Path(cache_dir)
    if not db.exists():
        raise FileNotFoundError(f"database not found: {db}")
    from mogu.store import lakehouse as _lh
    _resolved_lake = _lh.resolve_stage_lake_dir(db, lake_dir, stage_store=stage_store)
    init_db(db, include_stage_tables=(_resolved_lake is None)).close()
    if chassis_path is None:
        default_chassis = db.parent / "layer0_structural" / "chassis_10k.jsonl"
        if not default_chassis.exists():
            default_chassis = Path("os/v2/layer0_structural/chassis_10k.jsonl")
        chassis_path = default_chassis if default_chassis.exists() else None
    if char_prior_snapshot_path is None:
        default_snap = db.parent / "layer0_structural" / "char_prior_snapshot.jsonl"
        if not default_snap.exists():
            default_snap = Path("os/v2/layer0_structural/char_prior_snapshot.jsonl")
        char_prior_snapshot_path = default_snap if default_snap.exists() else None
    if workers is None:
        workers = resolve_workers()

    # Auto-discover the audited visual-grade sidecar next to the corpus DB / cwd.
    if visual_grades_path is None and mode in ("stage0", "stage01"):
        _vg_candidates = [
            db.parent / "visual_source_grades.jsonl",
            db.parent / "os_v2" / "visual_source_grades.jsonl",
            Path.cwd() / "os" / "v2" / "visual_source_grades.jsonl",
            Path.cwd() / "visual_source_grades.jsonl",
        ]
        for _cand in _vg_candidates:
            if _cand.exists():
                visual_grades_path = _cand
                break
    _vg_map_loaded: dict[str, dict[str, Any]] = {}
    if visual_grades_path and Path(visual_grades_path).exists() and mode in ("stage0", "stage01"):
        from mogu.corpus.source_grading import build_stage0_visual_grade_map
        _vg_map_loaded = build_stage0_visual_grade_map(visual_grades_path)
    global _STAGE0_VISUAL_GRADE_MAP
    _STAGE0_VISUAL_GRADE_MAP = _vg_map_loaded

    t0 = time.perf_counter()
    conn = connect(db)
    conn.execute("PRAGMA busy_timeout=60000")
    try:
        source_ids = _select_sources(
            conn,
            datasets=datasets,
            limit_sources=limit_sources,
            only_existing_images=False,
        )
        # One grouped scan instead of one COUNT(*) per source page (was 17k+ queries
        # for the full corpus and added 1-2 minutes of pure startup overhead).
        source_char_counts = {
            str(r[0]): int(r[1])
            for r in conn.execute("SELECT source_id, COUNT(*) FROM corpus_characters GROUP BY source_id")
        }
        total_chars_planned = sum(source_char_counts.get(sid, 0) for sid in source_ids)
    finally:
        conn.close()

    from mogu.store import lakehouse as _lh
    lake = _lh.resolve_stage_lake_dir(db, lake_dir, stage_store=stage_store)
    tasks: list[tuple[Any, ...]] = [(sid,) for sid in source_ids]
    if lake is not None and skip_existing and source_ids:
        existing0: dict[str, set[str]] = {}
        existing1: dict[str, set[str]] = {}
        if mode in ("stage0", "stage01"):
            for r in _lh.iter_lake_rows(db, lake, "SELECT source_id, record_id FROM corpus_stage0"):
                existing0.setdefault(str(r[0]), set()).add(str(r[1]))
        if mode in ("stage1", "stage01"):
            for r in _lh.iter_lake_rows(db, lake, "SELECT source_id, record_id FROM corpus_stage1"):
                existing1.setdefault(str(r[0]), set()).add(str(r[1]))
        filtered_tasks: list[tuple[Any, ...]] = []
        for sid in source_ids:
            n_chars = int(source_char_counts.get(sid, 0) or 0)
            need0 = mode in ("stage0", "stage01") and len(existing0.get(sid, ())) < n_chars
            need1 = mode in ("stage1", "stage01") and len(existing1.get(sid, ())) < n_chars
            if not (need0 or need1):
                continue
            skip0 = sorted(existing0.get(sid, ())) if existing0.get(sid) else None
            skip1 = sorted(existing1.get(sid, ())) if existing1.get(sid) else None
            filtered_tasks.append((sid, skip0, skip1))
        tasks = filtered_tasks
        source_ids = [str(t[0]) for t in tasks]
        total_chars_planned = sum(source_char_counts.get(sid, 0) for sid in source_ids)

    processed_chars = 0
    error_chars = 0
    sources_processed = 0
    pending0: list[dict[str, Any]] = []
    pending1: list[dict[str, Any]] = []
    writer = connect(db)
    writer.execute("PRAGMA busy_timeout=60000")
    writer.execute("PRAGMA synchronous=NORMAL")
    try:
        writer.execute("PRAGMA journal_mode=WAL")
    except sqlite3.DatabaseError:
        pass
    last_log = time.perf_counter()
    pool: concurrent.futures.ProcessPoolExecutor | None = None
    lake_mode = lake is not None
    pwriter0 = pwriter1 = None
    if lake_mode:
        assert lake is not None
        if mode in ("stage0", "stage01"):
            pwriter0 = _lh.ParquetStageWriter(lake, db, "corpus_stage0", _STAGE0_COLS, mode="upsert")
        if mode in ("stage1", "stage01"):
            pwriter1 = _lh.ParquetStageWriter(lake, db, "corpus_stage1", _STAGE1_COLS, mode="upsert")

    def flush() -> None:
        nonlocal pending0, pending1
        if lake_mode:
            if mode in ("stage0", "stage01") and pending0 and pwriter0 is not None:
                pwriter0.append(pending0)
                pending0 = []
            if mode in ("stage1", "stage01") and pending1 and pwriter1 is not None:
                pwriter1.append(pending1)
                pending1 = []
            return
        if mode in ("stage0", "stage01") and pending0:
            _upsert_rows(writer, "corpus_stage0", _STAGE0_COLS, pending0)
            pending0 = []
        if mode in ("stage1", "stage01") and pending1:
            _upsert_rows(writer, "corpus_stage1", _STAGE1_COLS, pending1)
            pending1 = []
        writer.commit()

    try:
        if workers <= 1:
            _worker_init(
                str(db), str(cache), mode, str(chassis_path) if chassis_path else None,
                skip_existing, lake_mode=lake_mode,
                char_prior_snapshot_path=str(char_prior_snapshot_path) if char_prior_snapshot_path else None,
                repair_agent=bool(repair_agent),
                vision_config=vision_config,
                repair_agent_out_dir=str(repair_agent_out_dir) if repair_agent_out_dir else None,
                visual_grades_path=str(visual_grades_path) if visual_grades_path else None,
            )
            iterator = map(_process_source_task, tasks)
            pool = None
        else:
            pool = concurrent.futures.ProcessPoolExecutor(
                max_workers=workers,
                initializer=_worker_init,
                initargs=(
                    str(db), str(cache), mode, str(chassis_path) if chassis_path else None,
                    skip_existing, lake_mode,
                    str(char_prior_snapshot_path) if char_prior_snapshot_path else None,
                    bool(repair_agent),
                    vision_config,
                    str(repair_agent_out_dir) if repair_agent_out_dir else None,
                    str(visual_grades_path) if visual_grades_path else None,
                ),
            )
            map_chunksize = int(chunksize) if chunksize and int(chunksize) > 0 else max(
                1, min(8, len(tasks) // max(1, workers * 16) or 1)
            )
            iterator = pool.map(_process_source_task, tasks, chunksize=map_chunksize)
        for res in iterator:
            sources_processed += 1
            processed_chars += int(res.get("processed", 0))
            error_chars += int(res.get("errors", 0))
            if mode in ("stage0", "stage01"):
                pending0.extend(res.get("stage0") or [])
            if mode in ("stage1", "stage01"):
                pending1.extend(res.get("stage1") or [])
            if len(pending0) + len(pending1) >= max(100, int(flush_batch)):
                flush()
            if progress and (sources_processed % 100 == 0 or time.perf_counter() - last_log > 30):
                last_log = time.perf_counter()
                print(
                    f"[stage01] sources {sources_processed}/{len(source_ids)} chars {processed_chars}/{total_chars_planned} errors {error_chars}",
                    file=sys.stderr,
                    flush=True,
                )
        flush()
        if pool is not None:
            pool.shutdown(wait=True)
    finally:
        if pool is not None:
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        if workers <= 1 and _WORKER.get("conn") is not None:
            _WORKER["conn"].close()
        if lake_mode:
            try:
                flush()
            except Exception:
                pass
            for tw in (pwriter0, pwriter1):
                if tw is not None:
                    try:
                        tw.compact()
                    except Exception as exc:  # noqa: BLE001
                        print(f"[stage01] WARN compact failed: {exc}", file=sys.stderr, flush=True)
            assert lake is not None
            try:
                _lh.refresh_typed_projections(lake, db_path=db, tables=("corpus_stage1_features",))
                _lh.refresh_lake_duckdb(lake, db_path=None)
                native_tables = sorted(
                    set(_lh.read_lake_manifest(lake).get("native_stage_tables") or [])
                    | set(lh_native_names(lake))
                )
                _lh.update_lake_manifest(lake, db_path=db, native_tables=native_tables)
            except Exception as exc:  # noqa: BLE001
                print(f"[stage01] WARN lake refresh failed: {exc}", file=sys.stderr, flush=True)
        else:
            writer.commit()
        elapsed = time.perf_counter() - t0
        try:
            summary = _build_summary(
                writer,
                db_path=db,
                cache_dir=cache,
                mode=mode,
                elapsed=elapsed,
                processed_chars=processed_chars,
                error_chars=error_chars,
                sources_processed=sources_processed,
                lake_dir=lake,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[stage01] WARN summary failed: {exc}", file=sys.stderr, flush=True)
            summary = {}
        finally:
            writer.close()
    if isinstance(summary, dict):
        summary["repair_agent"] = {
            "enabled": bool(repair_agent),
            "out_dir": str(repair_agent_out_dir) if repair_agent_out_dir else str(db.parent / "repair_agent_evidence"),
        }
        summary["visual_grades"] = {
            "path": str(visual_grades_path) if visual_grades_path else None,
            "entries_loaded": len(_vg_map_loaded),
            "applied": mode in ("stage0", "stage01") and bool(_vg_map_loaded),
        }
    return summary


def lh_native_names(lake_dir: Path):
    from mogu.store import lakehouse as _lh
    return _lh.native_table_names(lake_dir)


def summarize_stage01(
    db_path: str | Path,
    cache_dir: str | Path | None = None,
    *,
    lake_dir: str | Path | None = None,
    stage_store: str = "auto",
) -> dict[str, Any]:
    db = Path(db_path)
    from mogu.store import lakehouse as _lh
    lake = _lh.resolve_stage_lake_dir(db, lake_dir, stage_store=stage_store)
    conn = connect(db)
    try:
        return _build_summary(
            conn,
            db_path=db,
            cache_dir=Path(cache_dir or ""),
            mode="summary",
            elapsed=0.0,
            processed_chars=0,
            error_chars=0,
            sources_processed=0,
            lake_dir=lake,
        )
    finally:
        conn.close()
