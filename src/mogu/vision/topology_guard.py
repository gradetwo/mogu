"""Deterministic hard topological guard before/alongside visual adjudication.

Two complementary invariants (no learned model, no VLM dependency):
1. Binary ink topology: Betti-0 (connected ink components) and Betti-1 (enclosed counters /
   holes) with small-speckle filtering, computed from rendered and target ink masks.
2. Stroke adjacency/crossing graph from callig-ir/2.0 centerlines, compared against an optional
   reference IR (topology template) to flag gross illegal crossings or missing connectivity.

The guard never auto-passes a glyph. Severe mechanical violations route to human review before
or alongside Fit Critic; numeric metrics remain auxiliary.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import label

from mogu.vision.panels import _ink_mask

SEVERE_CODES = {
    "holes_collapsed",
    "spurious_holes",
    "excess_illegal_crossings",
}


def _otsu_mask_from_gray(gray: np.ndarray) -> np.ndarray:
    """Otsu dark-ink mask directly from a grayscale uint8 array."""
    if gray.size == 0 or float(np.std(gray)) < 2.0:
        return np.zeros(gray.shape, dtype=bool)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = float(hist.sum())
    if total <= 0:
        return np.zeros(gray.shape, dtype=bool)
    bins = np.arange(256, dtype=np.float64)
    w_b = np.cumsum(hist)
    w_f = total - w_b
    sum_b = np.cumsum(hist * bins)
    sum_all = float(sum_b[-1])
    valid = (w_b > 0) & (w_f > 0)
    if not np.any(valid):
        return gray < 128.0
    m_b = np.divide(sum_b, w_b, out=np.zeros_like(sum_b), where=valid)
    m_f = np.divide(sum_all - sum_b, w_f, out=np.zeros_like(sum_b), where=valid)
    var = np.where(valid, w_b * w_f * (m_b - m_f) ** 2, -1.0)
    best_t = float(int(np.argmax(var)))
    return gray <= min(220.0, max(20.0, best_t))


def _mask_from_path(path: Path, *, allow_inverted_rubbing: bool = False) -> np.ndarray:
    """Ink mask for topology analysis.

    Render outputs are always ink-on-light-paper; only target plate crops may be inverted
    rubbings. Near-uniform images carry no reliable topology and return an empty mask.
    """
    if allow_inverted_rubbing:
        img = Image.open(path).convert("RGB")
        gray = np.asarray(img.convert("L"), dtype=np.uint8)
        if gray.size == 0 or float(np.std(gray)) < 2.0:
            return np.zeros(gray.shape, dtype=bool)
        return np.asarray(_ink_mask(img), dtype=bool)
    gray = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    return _otsu_mask_from_gray(gray)


def _target_mask_from_path(path: Path) -> np.ndarray:
    """Robust adaptive ink mask for real plate crops (dark-ground rubbing or ink-on-paper).

    Uses global Otsu with median-luminance polarity and removes stone/paper speckles smaller
    than 3.5% of the largest component; fixed thresholds fragment aged paper and create fake
    counters that trigger false severe topology blocks.
    """
    with Image.open(path) as img:
        gray = np.asarray(img.convert("L"), dtype=np.uint8)
    if gray.size == 0 or float(np.std(gray)) < 2.0:
        return np.zeros(gray.shape, dtype=bool)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = float(hist.sum())
    if total <= 0:
        return np.zeros(gray.shape, dtype=bool)
    bins = np.arange(256, dtype=np.float64)
    w_b = np.cumsum(hist)
    w_f = total - w_b
    sum_b = np.cumsum(hist * bins)
    sum_all = float(sum_b[-1])
    valid = (w_b > 0.0) & (w_f > 0.0)
    if np.any(valid):
        m_b = np.zeros(256, dtype=np.float64)
        m_f = np.zeros(256, dtype=np.float64)
        m_b[valid] = sum_b[valid] / w_b[valid]
        m_f[valid] = (sum_all - sum_b[valid]) / w_f[valid]
        between = np.where(valid, w_b * w_f * (m_b - m_f) ** 2, -1.0)
        otsu = float(int(np.argmax(between)))
    else:
        otsu = 128.0
    med = float(np.median(gray))
    if med < 110.0:
        mask = gray > max(otsu, med + 45.0)
    else:
        mask = gray < min(220.0, max(20.0, otsu))
    if not mask.any():
        return mask
    labels, n = label(mask.astype(np.uint8), structure=np.ones((3, 3), dtype=np.uint8))
    if n <= 2:
        return mask.astype(bool)
    areas = np.bincount(labels.ravel())[1:]
    keep_min = max(8, int(round(float(areas.max()) * 0.035)))
    lut = np.zeros(int(n) + 1, dtype=bool)
    lut[1:] = areas >= keep_min
    return lut[labels]


def _normalize_mask_for_topology(mask: np.ndarray, *, canvas: int = 160, fit: int = 120) -> np.ndarray:
    """Crop ink bbox and map both target/render to one common scale before comparing topology.

    Comparing a 28x58 rubbing crop directly with a 128x128 render makes tiny threshold cracks
    look like counters and makes real counter gaps disappear.  Normalizing both masks to the
    same 160 canvas (120 px fitted ink bbox) gives resolution-independent Betti numbers.
    """
    m = np.asarray(mask, dtype=bool)
    ys, xs = np.where(m)
    if len(xs) == 0:
        return np.zeros((canvas, canvas), dtype=bool)
    crop = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255
    h, w = crop.shape
    scale = min(fit / max(w, 1), fit / max(h, 1))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    rs = np.asarray(
        Image.fromarray(crop).resize((nw, nh), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    binary = rs >= 128
    out = np.zeros((canvas, canvas), dtype=bool)
    ox, oy = (canvas - nw) // 2, (canvas - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = binary
    return out


def analyze_binary_topology(
    mask: np.ndarray,
    *,
    min_component_px: int = 12,
    min_hole_px: int = 10,
    min_hole_rel_ink: float = 0.0,
    connectivity: int = 8,
) -> dict[str, Any]:
    """Compute Betti-0/Betti-1 after denoising tiny components and holes."""
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape if m.ndim == 2 else (0, 0)
    if h == 0 or w == 0 or not np.any(m):
        return {
            "beta0": 0, "beta1": 0, "euler": 0,
            "ink_pixels": 0, "component_areas": [], "hole_areas": [],
            "bbox": None, "foreground_ratio": 0.0,
        }
    fg_struct = np.ones((3, 3), dtype=bool) if connectivity == 8 else np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    fg_labels, fg_n = label(m, structure=fg_struct)
    if int(fg_n) > 0:
        fg_areas = np.bincount(fg_labels.ravel())[1:]
        keep_flags = fg_areas >= min_component_px
        comp_areas = [int(a) for a in fg_areas[keep_flags]]
        fg_lut = np.zeros(int(fg_n) + 1, dtype=bool)
        fg_lut[1:] = keep_flags
        clean_mask = fg_lut[fg_labels]
    else:
        comp_areas = []
        clean_mask = np.zeros_like(m, dtype=bool)
    if not np.any(clean_mask):
        return {
            "beta0": 0, "beta1": 0, "euler": 0,
            "ink_pixels": 0, "component_areas": [], "hole_areas": [],
            "bbox": None, "foreground_ratio": 0.0,
        }
    ys, xs = np.where(clean_mask)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]

    # Enclosed background holes: background components not touching border, 4-connectivity.
    bg = ~clean_mask
    bg_struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    bg_labels, bg_n = label(bg, structure=bg_struct)
    border_labels = set(int(v) for v in np.concatenate([bg_labels[0, :], bg_labels[-1, :], bg_labels[:, 0], bg_labels[:, -1]]) if v != 0)
    hole_areas: list[int] = []
    ink_total = int(clean_mask.sum())
    rel_floor = int(round(max(0.0, float(min_hole_rel_ink)) * max(1, ink_total)))
    hole_floor = max(int(min_hole_px), rel_floor)
    if int(bg_n) > 0:
        bg_areas = np.bincount(bg_labels.ravel())
        for bid in range(1, int(bg_n) + 1):
            if bid in border_labels:
                continue
            area = int(bg_areas[bid])
            if area >= hole_floor:
                hole_areas.append(area)
    beta0 = len(comp_areas)
    beta1 = len(hole_areas)
    return {
        "beta0": beta0,
        "beta1": beta1,
        "euler": beta0 - beta1,
        "ink_pixels": int(clean_mask.sum()),
        "component_areas": comp_areas,
        "hole_areas": hole_areas,
        "bbox": bbox,
        "foreground_ratio": round(float(clean_mask.mean()), 6),
    }


def _segments_from_stroke(stroke: dict[str, Any]) -> list[tuple[np.ndarray, np.ndarray]]:
    raw = stroke.get("centerline_em") or stroke.get("centerline") or []
    pts = [np.asarray([float(p[0]), float(p[1])], dtype=np.float64) for p in raw if isinstance(p, (list, tuple)) and len(p) >= 2]
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]


def _orientation(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    if denom <= 1e-12:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(((p - a) @ ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def _segments_touch(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, tol: float) -> bool:
    # Segment intersection with proper orientation test.
    o1, o2 = _orientation(a, b, c), _orientation(a, b, d)
    o3, o4 = _orientation(c, d, a), _orientation(c, d, b)
    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    # Collinear / endpoint touch / close approach within tolerance.
    return min(
        _point_segment_distance(a, c, d),
        _point_segment_distance(b, c, d),
        _point_segment_distance(c, a, b),
        _point_segment_distance(d, a, b),
    ) <= tol


def analyze_ir_stroke_topology(ir_doc: dict[str, Any], *, touch_tol_em: float = 14.0) -> dict[str, Any]:
    """Compute stroke intersection/touch adjacency matrix and degrees directly from IR centerlines."""
    strokes = list(ir_doc.get("strokes") or [])
    n = len(strokes)
    segs = [_segments_from_stroke(st) for st in strokes]
    adj = np.zeros((n, n), dtype=bool)
    crossing_pairs: list[list[int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            touch = False
            if segs[i] and segs[j]:
                for a, b in segs[i]:
                    for c, d in segs[j]:
                        if _segments_touch(a, b, c, d, touch_tol_em):
                            touch = True
                            break
                    if touch:
                        break
            if touch:
                adj[i, j] = adj[j, i] = True
                crossing_pairs.append([i, j])
    degrees = adj.sum(axis=1).astype(int).tolist() if n else []
    return {
        "stroke_count": n,
        "adjacency": adj.astype(int).tolist(),
        "crossing_pairs": crossing_pairs,
        "crossing_count": int(len(crossing_pairs)),
        "degrees": degrees,
        "isolated_strokes": int(sum(1 for d in degrees if d == 0)),
    }


def _compare_adjacency(cand: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
    n = min(int(cand.get("stroke_count", 0)), int(ref.get("stroke_count", 0)))
    if n == 0:
        return {"comparable": False, "edge_overlap": None, "count_ratio": None}
    ca = np.asarray(cand.get("adjacency") or [], dtype=int)
    ra = np.asarray(ref.get("adjacency") or [], dtype=int)
    if ca.shape[0] < n or ra.shape[0] < n:
        return {"comparable": False, "edge_overlap": None, "count_ratio": None}
    c_edges = {(i, j) for i in range(n) for j in range(i + 1, n) if ca[i, j]}
    r_edges = {(i, j) for i in range(n) for j in range(i + 1, n) if ra[i, j]}
    union = c_edges | r_edges
    overlap = len(c_edges & r_edges) / len(union) if union else 1.0
    ref_count = max(1, len(r_edges))
    return {
        "comparable": True,
        "edge_overlap": round(float(overlap), 4),
        "candidate_edges": len(c_edges),
        "reference_edges": len(r_edges),
        "count_ratio": round(len(c_edges) / float(ref_count), 4),
    }


def evaluate_topology_guard(
    ir_doc: dict[str, Any],
    *,
    render_path: Path | None = None,
    target_path: Path | None = None,
    reference_ir: dict[str, Any] | None = None,
    min_component_px: int | None = None,
    min_hole_px: int | None = None,
) -> dict[str, Any]:
    """Run deterministic topology guard; returns structured report with severe flag/findings.

    Severity policy is deliberately conservative to avoid false blocks on natural cursive
    ligatures: only empty/degenerate renders, catastrophic hole collapse/spurious hole bursts,
    and gross excess of stroke crossings are severe. Other discrepancies are warnings.
    """
    findings: list[dict[str, Any]] = []
    render_topo: dict[str, Any] | None = None
    target_topo: dict[str, Any] | None = None

    if render_path is not None and Path(render_path).exists():
        with Image.open(render_path) as r_raw:
            r_gray = np.asarray(r_raw.convert("L"), dtype=np.uint8)
        r_uniform = r_gray.size == 0 or float(np.std(r_gray)) < 2.0
        rm = _otsu_mask_from_gray(r_gray)
        rm_norm = _normalize_mask_for_topology(rm)
        r_min_comp = min_component_px if min_component_px is not None else 10
        r_min_hole = min_hole_px if min_hole_px is not None else 12
        render_topo = analyze_binary_topology(
            rm_norm,
            min_component_px=r_min_comp,
            min_hole_px=r_min_hole,
            min_hole_rel_ink=0.02,
        )
        render_topo["source_shape"] = [int(rm.shape[0]), int(rm.shape[1])]
        render_topo["compared_on_normalized_canvas"] = True
        if r_uniform:
            # Uniform placeholder (e.g. solid test fixture) carries no topological evidence.
            findings.append({"code": "uninformative_render_image", "severity": "info", "detail": "uniform render image"})
        elif render_topo["ink_pixels"] == 0:
            # Escalated to severe below if target clearly contains ink; otherwise kept as warning.
            findings.append({"code": "empty_render", "severity": "warning", "detail": "rendered ink mask is empty after denoising"})
        elif render_topo["beta0"] > 6:
            findings.append({"code": "fragmented_render", "severity": "warning", "detail": f"beta0={render_topo['beta0']}"})
    if target_path is not None and Path(target_path).exists():
        tm = _target_mask_from_path(Path(target_path))
        tm_norm = _normalize_mask_for_topology(tm)
        target_topo = analyze_binary_topology(
            tm_norm,
            min_component_px=min_component_px if min_component_px is not None else 10,
            min_hole_px=min_hole_px if min_hole_px is not None else 12,
            min_hole_rel_ink=0.02,
        )
        target_topo["source_shape"] = [int(tm.shape[0]), int(tm.shape[1])]
        target_topo["compared_on_normalized_canvas"] = True
        if target_topo.get("ink_pixels", 0) > 0:
            for _f in findings:
                if _f.get("code") == "empty_render":
                    _f["severity"] = "severe"
                    _f["detail"] = "rendered ink mask is empty while target contains ink"
    ir_topo = analyze_ir_stroke_topology(ir_doc)
    reference_topo = analyze_ir_stroke_topology(reference_ir) if reference_ir is not None else None

    if (
        render_topo is not None
        and target_topo is not None
        and render_topo["ink_pixels"] > 0
        and target_topo["ink_pixels"] > 0
    ):
        tb1 = int(target_topo["beta1"])
        rb1 = int(render_topo["beta1"])
        if tb1 >= 2 and rb1 <= max(0, int(tb1 * 0.35)):
            findings.append({
                "code": "holes_collapsed", "severity": "severe",
                "detail": f"target beta1={tb1} vs render beta1={rb1} (normalized 160px, holes>=2% ink)",
            })
        elif rb1 >= tb1 + 3 and rb1 >= max(6, int(tb1 * 2.0 + 4)):
            # Calligraphic real plates legitimately create a few white counters between crossing
            # strokes (e.g. running-script 事/蘭); only a gross hole burst is a mechanical block.
            findings.append({
                "code": "spurious_holes", "severity": "severe",
                "detail": f"target beta1={tb1} vs render beta1={rb1} (normalized 160px, holes>=2% ink)",
            })
        elif rb1 >= tb1 + 2:
            findings.append({
                "code": "extra_holes", "severity": "warning",
                "detail": f"target beta1={tb1} vs render beta1={rb1}",
            })
        elif tb1 >= 1 and rb1 < tb1:
            findings.append({
                "code": "hole_count_drop", "severity": "warning",
                "detail": f"target beta1={tb1} vs render beta1={rb1}",
            })

    adj_cmp = _compare_adjacency(ir_topo, reference_topo) if reference_topo is not None else None
    if reference_topo is not None and reference_topo["stroke_count"] > 0:
        ratio = float(ir_topo["crossing_count"]) / max(1, reference_topo["crossing_count"])
        if ir_topo["crossing_count"] > max(reference_topo["crossing_count"] * 2.0 + 3, reference_topo["crossing_count"] + 6):
            findings.append({
                "code": "excess_illegal_crossings", "severity": "severe",
                "detail": f"candidate crossings={ir_topo['crossing_count']} vs reference={reference_topo['crossing_count']} (ratio={ratio:.2f})",
            })
        if abs(ir_topo["stroke_count"] - reference_topo["stroke_count"]) >= 2:
            findings.append({
                "code": "stroke_count_mismatch", "severity": "warning",
                "detail": f"candidate={ir_topo['stroke_count']} vs reference={reference_topo['stroke_count']}",
            })

    severe_codes = [f["code"] for f in findings if f["severity"] == "severe"]
    warning_codes = [f["code"] for f in findings if f["severity"] == "warning"]
    return {
        "schema_version": "topology-guard/1.0",
        "severe": bool(severe_codes),
        "decision_hint": "human_queue" if severe_codes else "continue",
        "severe_codes": severe_codes,
        "warning_codes": warning_codes,
        "findings": findings,
        "render": render_topo,
        "target": target_topo,
        "ir_strokes": {
            "stroke_count": ir_topo["stroke_count"],
            "crossing_count": ir_topo["crossing_count"],
            "isolated_strokes": ir_topo["isolated_strokes"],
            "adjacency": ir_topo["adjacency"],
        },
        "reference": {
            "stroke_count": reference_topo["stroke_count"],
            "crossing_count": reference_topo["crossing_count"],
        } if reference_topo is not None else None,
        "adjacency_comparison": adj_cmp,
    }