"""Skeleton-graph stroke merging, centreline normalisation and Bézier fitting.

This module turns a raw one-pixel skeleton into merged, simplified calligraphy strokes.
It is deliberately independent of OpenCV/thresholding so Stage 1 and Stage 2 can share
the same deterministic geometry path:

* trace skeleton branches between endpoints / junction clusters;
* pair branches at junctions by tangent continuity (straight-through continuation);
* normalise the stroke count against the Layer-0 chassis when available;
* simplify the centreline with Ramer-Douglas-Peucker and fit piecewise cubic Béziers.

All coordinates in the low-level graph functions are pixels.  ``simplify_and_fit_em``
operates on already normalised em-square points.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
from mogu._native import (
    fit_cubic_beziers_native,
    rdp_simplify_native,
    resample_polyline_native,
    simplify_and_fit_em_native,
    smooth_polyline_native,
)


Point = tuple[float, float]


@dataclass
class _Node:
    node_id: int
    pixels: list[tuple[int, int]]
    cx: float
    cy: float
    is_junction: bool


@dataclass
class _Branch:
    branch_id: int
    a_node: int | None
    b_node: int | None
    points: list[Point]
    length: float


def _resolution_scale(shape_or_arr: object) -> float:
    """Pixel-scale factor relative to the legacy 128px Stage-1 canvas."""
    shape = getattr(shape_or_arr, "shape", shape_or_arr)
    try:
        h = int(shape[0])
        w = int(shape[1])
    except Exception:
        return 1.0
    return max(0.25, min(16.0, max(h, w) / 128.0))


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _path_length(pts: Sequence[Point]) -> float:
    if len(pts) < 2:
        return 0.0
    return float(sum(_dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)))


def _dedupe_points(pts: Iterable[Point], eps: float = 1e-4) -> list[Point]:
    out: list[Point] = []
    for x, y in pts:
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        if not out or math.hypot(x - out[-1][0], y - out[-1][1]) > eps:
            out.append((float(x), float(y)))
    return out


def _resample_polyline(pts: Sequence[Point], n: int) -> list[Point]:
    """Arc-length resample a polyline into exactly ``n`` points (endpoints retained)."""
    if n <= 0:
        return []
    if not pts:
        return []
    if len(pts) == 1 or n == 1:
        return [tuple(map(float, pts[0]))] * max(1, n)
    if len(pts) >= 24 or n >= 24:
        res = resample_polyline_native(np.asarray(pts, dtype=np.float64), n)
        if res is not None:
            return list(zip(res[:, 0].tolist(), res[:, 1].tolist()))
    seg = [0.0]
    for i in range(1, len(pts)):
        seg.append(seg[-1] + _dist(pts[i - 1], pts[i]))
    total = seg[-1]
    if total < 1e-9:
        return [tuple(map(float, pts[0]))] * n
    out: list[Point] = []
    j = 0
    for k in range(n):
        target = total * k / (n - 1)
        while j < len(seg) - 2 and seg[j + 1] < target:
            j += 1
        span = seg[j + 1] - seg[j]
        f = 0.0 if span < 1e-12 else (target - seg[j]) / span
        f = max(0.0, min(1.0, f))
        out.append(
            (
                pts[j][0] + (pts[j + 1][0] - pts[j][0]) * f,
                pts[j][1] + (pts[j + 1][1] - pts[j][1]) * f,
            )
        )
    return out


def _perp_distance(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    denom = math.hypot(dx, dy)
    if denom < 1e-12:
        return _dist(p, a)
    return abs((p[0] - a[0]) * dy - (p[1] - a[1]) * dx) / denom


def _smooth_polyline(points: Sequence[Point], passes: int = 1) -> list[Point]:
    """Light endpoint-preserving [0.25, 0.5, 0.25] smoothing for pixel staircases."""
    if len(points) >= 12 and passes > 0:
        res = smooth_polyline_native(points, passes=passes)
        if res is not None:
            return res
    pts = _dedupe_points(points, eps=1e-6)
    if len(pts) < 3 or passes <= 0:
        return pts
    arr = np.asarray(pts, dtype=np.float64)
    for _ in range(passes):
        nxt = arr.copy()
        nxt[1:-1] = 0.25 * arr[:-2] + 0.5 * arr[1:-1] + 0.25 * arr[2:]
        arr = nxt
    return list(zip(arr[:, 0].tolist(), arr[:, 1].tolist()))


def rdp_simplify(points: Sequence[Point], epsilon: float) -> list[Point]:
    """Ramer-Douglas-Peucker simplification preserving endpoints."""
    if len(points) >= 12 and epsilon > 0.0:
        res = rdp_simplify_native(points, epsilon=epsilon)
        if res is not None:
            return res
    pts = _dedupe_points(points, eps=1e-7)
    if len(pts) <= 2 or epsilon <= 0.0:
        return pts
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack: list[tuple[int, int]] = [(0, len(pts) - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi <= lo + 1:
            continue
        a, b = pts[lo], pts[hi]
        best_i, best_d = -1, -1.0
        for i in range(lo + 1, hi):
            d = _perp_distance(pts[i], a, b)
            if d > best_d:
                best_d, best_i = d, i
        if best_d > epsilon and best_i > 0:
            keep[best_i] = True
            stack.append((lo, best_i))
            stack.append((best_i, hi))
    return [p for p, k in zip(pts, keep) if k]


def _bezier_eval(ctrl: tuple[Point, Point, Point, Point], t: float) -> Point:
    p0, c1, c2, p3 = ctrl
    mt = 1.0 - t
    b0, b1, b2, b3 = mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t
    return (
        b0 * p0[0] + b1 * c1[0] + b2 * c2[0] + b3 * p3[0],
        b0 * p0[1] + b1 * c1[1] + b2 * c2[1] + b3 * p3[1],
    )


def _bezier_deriv(ctrl: tuple[Point, Point, Point, Point], t: float) -> Point:
    p0, c1, c2, p3 = ctrl
    mt = 1.0 - t
    return (
        3.0 * mt * mt * (c1[0] - p0[0]) + 6.0 * mt * t * (c2[0] - c1[0]) + 3.0 * t * t * (p3[0] - c2[0]),
        3.0 * mt * mt * (c1[1] - p0[1]) + 6.0 * mt * t * (c2[1] - c1[1]) + 3.0 * t * t * (p3[1] - c2[1]),
    )


def _chord_parameters(points: Sequence[Point]) -> list[float]:
    d = [0.0]
    for i in range(1, len(points)):
        d.append(d[-1] + _dist(points[i - 1], points[i]))
    total = d[-1]
    if total < 1e-12:
        return [i / max(1, len(points) - 1) for i in range(len(points))]
    return [v / total for v in d]


def _unit(v: Point, fallback: Point = (1.0, 0.0)) -> Point:
    n = math.hypot(v[0], v[1])
    return fallback if n < 1e-12 else (v[0] / n, v[1] / n)


def _generate_bezier(points: Sequence[Point], u: Sequence[float], t1: Point, t2: Point) -> tuple[Point, Point, Point, Point]:
    p0, p3 = points[0], points[-1]
    c_matrix = [[0.0, 0.0], [0.0, 0.0]]
    x_vec = [0.0, 0.0]
    for p, ui in zip(points, u):
        mt = 1.0 - ui
        b0, b1, b2, b3 = mt ** 3, 3.0 * mt * mt * ui, 3.0 * mt * ui * ui, ui ** 3
        a1 = (b1 * t1[0], b1 * t1[1])
        a2 = (b2 * t2[0], b2 * t2[1])
        c_matrix[0][0] += a1[0] * a1[0] + a1[1] * a1[1]
        c_matrix[0][1] += a1[0] * a2[0] + a1[1] * a2[1]
        c_matrix[1][1] += a2[0] * a2[0] + a2[1] * a2[1]
        # The fixed endpoint contribution of p0/p3 and tangent thirds.
        base_x = b0 * p0[0] + b3 * p3[0]
        base_y = b0 * p0[1] + b3 * p3[1]
        tmp_x = p[0] - base_x
        tmp_y = p[1] - base_y
        x_vec[0] += a1[0] * tmp_x + a1[1] * tmp_y
        x_vec[1] += a2[0] * tmp_x + a2[1] * tmp_y
    c_matrix[1][0] = c_matrix[0][1]
    det = c_matrix[0][0] * c_matrix[1][1] - c_matrix[0][1] * c_matrix[1][0]
    if abs(det) < 1e-12:
        alpha1 = alpha2 = 0.0
    else:
        alpha1 = (x_vec[0] * c_matrix[1][1] - x_vec[1] * c_matrix[0][1]) / det
        alpha2 = (c_matrix[0][0] * x_vec[1] - c_matrix[1][0] * x_vec[0]) / det
    # Keep control arms bounded and pointing forward; standard Schneider fallback.
    seg_len = _dist(p0, p3)
    limit = max(1.0, seg_len * 1.5)
    for _ in range(2):
        if alpha1 < 1e-6 or alpha2 < 1e-6 or alpha1 > limit or alpha2 > limit:
            alpha1 = alpha2 = seg_len / 3.0
            break
    c1 = (p0[0] + t1[0] * alpha1, p0[1] + t1[1] * alpha1)
    c2 = (p3[0] + t2[0] * alpha2, p3[1] + t2[1] * alpha2)
    return p0, c1, c2, p3


def _max_bezier_error(points: Sequence[Point], ctrl: tuple[Point, Point, Point, Point], u: Sequence[float]) -> tuple[float, int]:
    best = -1.0
    best_i = 1
    for i, (p, t) in enumerate(zip(points, u)):
        q = _bezier_eval(ctrl, t)
        d = _dist(p, q)
        if d > best:
            best, best_i = d, i
    return best, best_i


def _reparameterize(points: Sequence[Point], ctrl: tuple[Point, Point, Point, Point], u: Sequence[float]) -> list[float]:
    out: list[float] = []
    for p, t in zip(points, u):
        q = _bezier_eval(ctrl, t)
        d1 = _bezier_deriv(ctrl, t)
        # second derivative
        p0, c1, c2, p3 = ctrl
        d2x = 6.0 * (1.0 - t) * (c2[0] - 2.0 * c1[0] + p0[0]) + 6.0 * t * (p3[0] - 2.0 * c2[0] + c1[0])
        d2y = 6.0 * (1.0 - t) * (c2[1] - 2.0 * c1[1] + p0[1]) + 6.0 * t * (p3[1] - 2.0 * c2[1] + c1[1])
        num = (q[0] - p[0]) * d1[0] + (q[1] - p[1]) * d1[1]
        den = d1[0] * d1[0] + d1[1] * d1[1] + (q[0] - p[0]) * d2x + (q[1] - p[1]) * d2y
        nt = t - num / den if abs(den) > 1e-12 else t
        out.append(max(0.0, min(1.0, nt)))
    return out


def _fit_cubic_recursive(
    points: Sequence[Point],
    t1: Point,
    t2: Point,
    max_error: float,
    depth: int = 0,
) -> list[tuple[Point, Point, Point, Point]]:
    if len(points) <= 2:
        p0, p3 = points[0], points[-1]
        third = _dist(p0, p3) / 3.0
        return [(p0, (p0[0] + t1[0] * third, p0[1] + t1[1] * third),
                 (p3[0] + t2[0] * third, p3[1] + t2[1] * third), p3)]
    u = _chord_parameters(points)
    ctrl = _generate_bezier(points, u, t1, t2)
    err, split_i = _max_bezier_error(points, ctrl, u)
    if err <= max_error:
        return [ctrl]
    if err <= max_error * 4.0 and depth < 5:
        for _ in range(3):
            u2 = _reparameterize(points, ctrl, u)
            ctrl2 = _generate_bezier(points, u2, t1, t2)
            err2, split_i2 = _max_bezier_error(points, ctrl2, u2)
            if err2 <= max_error:
                return [ctrl2]
            if err2 < err:
                u, ctrl, err, split_i = u2, ctrl2, err2, split_i2
            else:
                break
    if depth >= 12 or len(points) < 3:
        return [ctrl]
    split_i = max(1, min(len(points) - 2, split_i))
    # Tangent at split; use central difference over a 1-2 point window.
    p_prev = points[max(0, split_i - 1)]
    p_next = points[min(len(points) - 1, split_i + 1)]
    t_split = _unit((p_next[0] - p_prev[0], p_next[1] - p_prev[1]), t1)
    left = _fit_cubic_recursive(points[: split_i + 1], t1, (-t_split[0], -t_split[1]), max_error, depth + 1)
    right = _fit_cubic_recursive(points[split_i:], t_split, t2, max_error, depth + 1)
    return left + right


def fit_cubic_beziers(points: Sequence[Point], *, max_error: float = 12.0, corner_angle_deg: float = 55.0,
                       min_corner_leg: float = 18.0) -> tuple[list[dict[str, Any]], list[int]]:
    """Fit piecewise cubic Béziers, splitting at sharp corners first.

    Returns ``(segments, corner_indices)``.  Each segment is a dict with ``p0``,
    ``c1``, ``c2``, ``p1``.  Corner indices index into ``points``.
    """
    if len(points) >= 4:
        res = fit_cubic_beziers_native(
            points,
            max_error=max_error,
            corner_angle_deg=corner_angle_deg,
            min_corner_leg=min_corner_leg,
        )
        if res is not None:
            return res
    pts = _dedupe_points(points, eps=1e-6)
    if len(pts) < 2:
        return [], []
    corners: list[int] = []
    for i in range(1, len(pts) - 1):
        a, b, c = pts[max(0, i - 1)], pts[i], pts[min(len(pts) - 1, i + 1)]
        v1 = (b[0] - a[0], b[1] - a[1])
        v2 = (c[0] - b[0], c[1] - b[1])
        l1, l2 = math.hypot(*v1), math.hypot(*v2)
        if l1 < min_corner_leg or l2 < min_corner_leg:
            continue
        cosang = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
        # 180 deg = straight continuation; small angle means a sharp turn.
        turn = math.degrees(math.acos(cosang))
        if turn >= corner_angle_deg:
            corners.append(i)
    runs: list[list[int]] = []
    start = 0
    for ci in corners:
        runs.append(list(range(start, ci + 1)))
        start = ci
    runs.append(list(range(start, len(pts))))
    segments: list[dict[str, Any]] = []
    for idxs in runs:
        run = [pts[i] for i in idxs]
        if len(run) < 2:
            continue
        if len(run) == 2:
            p0, p3 = run
            third = _dist(p0, p3) / 3.0
            t1 = _unit((p3[0] - p0[0], p3[1] - p0[1]))
            ctrl = (p0, (p0[0] + t1[0] * third, p0[1] + t1[1] * third),
                    (p3[0] - t1[0] * third, p3[1] - t1[1] * third), p3)
            fitted = [ctrl]
        else:
            t1 = _unit((run[1][0] - run[0][0], run[1][1] - run[0][1]))
            t2 = _unit((run[-1][0] - run[-2][0], run[-1][1] - run[-2][1]))
            # Schneider's t2 points backwards from the end point.
            fitted = _fit_cubic_recursive(run, t1, (-t2[0], -t2[1]), max_error)
        for ctrl in fitted:
            segments.append(
                {
                    "p0": [round(ctrl[0][0], 2), round(ctrl[0][1], 2)],
                    "c1": [round(ctrl[1][0], 2), round(ctrl[1][1], 2)],
                    "c2": [round(ctrl[2][0], 2), round(ctrl[2][1], 2)],
                    "p1": [round(ctrl[3][0], 2), round(ctrl[3][1], 2)],
                }
            )
    return segments, corners


def simplify_and_fit_em(
    points_em: Sequence[Point],
    *,
    rdp_epsilon_em: float = 8.0,
    bezier_error_em: float = 14.0,
    min_points: int = 4,
    corner_angle_deg: float = 55.0,
    min_corner_leg_em: float = 18.0,
) -> dict[str, Any]:
    """Simplify an em-space centreline and fit piecewise cubic Béziers.

    Returns a dict consumed by Stage 1/2 and GlyphIR bridging.
    """
    if len(points_em) >= 4:
        res = simplify_and_fit_em_native(
            points_em,
            rdp_epsilon_em=rdp_epsilon_em,
            bezier_error_em=bezier_error_em,
            min_points=min_points,
            corner_angle_deg=corner_angle_deg,
            min_corner_leg_em=min_corner_leg_em,
        )
        if res is not None:
            return res
    pts = _dedupe_points(points_em, eps=1e-5)
    if len(pts) < 2:
        return {
            "points": [list(p) for p in pts],
            "bezier": [],
            "turn_pts": [],
            "fit": {"n_input": len(pts), "n_simplified": len(pts), "n_cubic": 0,
                    "rdp_epsilon_em": rdp_epsilon_em, "bezier_error_em": bezier_error_em,
                    "max_error_em": 0.0},
        }
    # Remove one-pixel staircase jitter before RDP; sharp corners survive because
    # smoothing is light and the subsequent RDP/corner detector works on the result.
    smooth = _smooth_polyline(pts, passes=2)
    simplified = rdp_simplify(smooth, rdp_epsilon_em)
    length = _path_length(pts)
    # A straight stroke collapses to its two endpoints; insert arc-length samples so
    # downstream width/pressure profiles are not reduced to two end values.
    target_min = min_points if length >= max(30.0, min_corner_leg_em) else min(2, min_points)
    if len(simplified) == 2 and target_min > 2 and len(pts) > target_min:
        simplified = _resample_polyline(smooth, target_min)
    simplified = _dedupe_points(simplified, eps=1e-5)
    if len(simplified) < 2:
        simplified = [pts[0], pts[-1]]

    # In em space, fit with a slightly larger tolerance than RDP so corners stay sparse.
    bezier, corner_indices = fit_cubic_beziers(
        simplified,
        max_error=bezier_error_em,
        corner_angle_deg=corner_angle_deg,
        min_corner_leg=min_corner_leg_em,
    )
    # Measure fit residual against the simplified polyline (vectorized evaluation).
    max_err = 0.0
    if bezier:
        t_grid = np.linspace(0.0, 1.0, 13, dtype=np.float64)
        mt = 1.0 - t_grid
        b0 = (mt * mt * mt)[:, None]
        b1 = (3.0 * mt * mt * t_grid)[:, None]
        b2 = (3.0 * mt * t_grid * t_grid)[:, None]
        b3 = (t_grid * t_grid * t_grid)[:, None]
        chunks = []
        for seg in bezier:
            p0 = np.asarray(seg["p0"], dtype=np.float64)
            c1 = np.asarray(seg["c1"], dtype=np.float64)
            c2 = np.asarray(seg["c2"], dtype=np.float64)
            p1 = np.asarray(seg["p1"], dtype=np.float64)
            chunks.append(b0 * p0 + b1 * c1 + b2 * c2 + b3 * p1)
        if chunks:
            curve_arr = np.vstack(chunks)
            simp_arr = np.asarray(simplified, dtype=np.float64)
            diff = simp_arr[:, None, :] - curve_arr[None, :, :]
            d2 = diff[:, :, 0] * diff[:, :, 0] + diff[:, :, 1] * diff[:, :, 1]
            max_err = float(np.sqrt(np.min(d2, axis=1)).max())
    turn_pts = [list(simplified[i]) for i in corner_indices if 0 < i < len(simplified) - 1]
    return {
        "points": [[round(x, 2), round(y, 2)] for x, y in simplified],
        "bezier": bezier,
        "turn_pts": [[round(p[0], 2), round(p[1], 2)] for p in turn_pts],
        "fit": {
            "n_input": len(pts),
            "n_simplified": len(simplified),
            "n_cubic": len(bezier),
            "rdp_epsilon_em": float(rdp_epsilon_em),
            "bezier_error_em": float(bezier_error_em),
            "max_error_em": round(max_err, 3),
        },
    }


# ---------------------------------------------------------------------------
# Skeleton graph tracing and junction-aware stroke merging
# ---------------------------------------------------------------------------
def _build_pixel_graph(skeleton: np.ndarray) -> tuple[set[tuple[int, int]], dict[tuple[int, int], list[tuple[int, int]]]]:
    ys, xs = np.nonzero(skeleton)
    pts = {(int(x), int(y)) for x, y in zip(xs, ys)}
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {p: [] for p in pts}
    dirs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    for x, y in pts:
        for dx, dy in dirs:
            q = (x + dx, y + dy)
            if q not in pts:
                continue
            if dx and dy:
                # Avoid diagonal shortcuts around staircase corners: a diagonal edge is
                # kept only when neither orthogonal intermediate pixel exists.
                if (x + dx, y) in pts or (x, y + dy) in pts:
                    continue
            adj[(x, y)].append(q)
    return pts, adj


def _cluster_nodes(pts: set[tuple[int, int]], adj: dict[tuple[int, int], list[tuple[int, int]]]) -> tuple[list[_Node], dict[tuple[int, int], int]]:
    node_pixels = {p for p in pts if len(adj[p]) != 2}
    pix_to_node: dict[tuple[int, int], int] = {}
    nodes: list[_Node] = []
    seen: set[tuple[int, int]] = set()
    for p in sorted(node_pixels):
        if p in seen:
            continue
        # Cluster node pixels with direct 8-neighbour proximity, including nodes that
        # are linked by a zero-length branch because of skeleton blockiness.
        stack = [p]
        seen.add(p)
        cluster: list[tuple[int, int]] = []
        while stack:
            q = stack.pop()
            cluster.append(q)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    n = (q[0] + dx, q[1] + dy)
                    if n in node_pixels and n not in seen:
                        seen.add(n)
                        stack.append(n)
        nid = len(nodes)
        cx = sum(q[0] for q in cluster) / len(cluster)
        cy = sum(q[1] for q in cluster) / len(cluster)
        is_junc = any(len(adj[q]) >= 3 for q in cluster)
        nodes.append(_Node(nid, cluster, cx, cy, is_junc))
        for q in cluster:
            pix_to_node[q] = nid
    return nodes, pix_to_node


def _trace_branches(
    nodes: list[_Node],
    adj: dict[tuple[int, int], list[tuple[int, int]]],
    pix_to_node: dict[tuple[int, int], int],
) -> list[_Branch]:
    branches: list[_Branch] = []
    visited: set[tuple[int, int]] = set()
    non_node = {p for p in adj if p not in pix_to_node}

    def anchor(node_id: int, pixel: tuple[int, int] | None = None) -> Point:
        node = nodes[node_id]
        # Always prefer the actual skeleton boundary pixel.  Using a junction centroid
        # for every branch creates a detour at asymmetric crossing clusters (e.g. the
        # horizontal stroke of 不 bends toward a skew junction centroid).
        if pixel is not None:
            return (float(pixel[0]), float(pixel[1]))
        return (node.cx, node.cy)

    def walk(start_node_pixel: tuple[int, int], first: tuple[int, int]) -> tuple[int | None, tuple[int, int] | None, list[Point]]:
        # Return (end_node, end_pixel, interior pixel coordinates) for one chain.
        prev = start_node_pixel
        cur = first
        chain: list[tuple[int, int]] = []
        while cur in non_node and cur not in visited:
            visited.add(cur)
            chain.append(cur)
            nbrs = adj[cur]
            if len(nbrs) != 2:
                break
            nxt = nbrs[0] if nbrs[1] == prev else nbrs[1]
            prev, cur = cur, nxt
            if cur in pix_to_node:
                break
        if cur in pix_to_node:
            return pix_to_node[cur], cur, chain
        return None, None, chain

    # Start from each node pixel's non-node neighbours.
    for nid, node in enumerate(nodes):
        for p in node.pixels:
            for q in adj[p]:
                if q in pix_to_node:
                    other = pix_to_node[q]
                    if other != nid:
                        pts = [anchor(nid, p), anchor(other, q)]
                        branches.append(_Branch(len(branches), nid, other, pts, _path_length(pts)))
                    continue
                if q in visited:
                    continue
                end_node, end_pixel, chain = walk(p, q)
                if len(chain) == 0 and end_node is None:
                    continue
                coords: list[Point] = [anchor(nid, p)] + [(float(x), float(y)) for x, y in chain]
                if end_node is not None:
                    coords.append(anchor(end_node, end_pixel))
                coords = _dedupe_points(coords, eps=1e-4)
                if len(coords) == 1:
                    coords.append((coords[0][0] + 0.25, coords[0][1] + 0.25))
                branches.append(_Branch(len(branches), nid, end_node, coords, _path_length(coords)))

    # Remaining unvisited non-node pixels form closed loops without junction nodes.
    remaining = sorted(non_node - visited)
    for start in remaining:
        if start in visited:
            continue
        stack = [start]
        comp: list[tuple[int, int]] = []
        visited.add(start)
        while stack:
            q = stack.pop()
            comp.append(q)
            for n in adj[q]:
                if n in non_node and n not in visited:
                    visited.add(n)
                    stack.append(n)
        comp_sorted = sorted(comp)
        coords = [(float(x), float(y)) for x, y in comp_sorted]
        if len(coords) >= 2:
            branches.append(_Branch(len(branches), None, None, coords, _path_length(coords)))

    # Isolated single-pixel nodes become tiny dot strokes rather than disappearing.
    attached_nodes: set[int] = set()
    for br in branches:
        if br.a_node is not None:
            attached_nodes.add(br.a_node)
        if br.b_node is not None:
            attached_nodes.add(br.b_node)
    for node in nodes:
        if node.node_id not in attached_nodes and not node.is_junction:
            pts = [(node.cx, node.cy), (node.cx + 0.4, node.cy + 0.4)]
            branches.append(_Branch(len(branches), node.node_id, None, pts, _path_length(pts)))
    return branches


def _prune_spurs(
    branches: list[_Branch],
    min_spur_len: float = 2.5,
    *,
    stroke_radius_px: float | None = None,
) -> tuple[list[_Branch], int]:
    incident: dict[int, int] = {}
    for br in branches:
        if br.a_node is not None:
            incident[br.a_node] = incident.get(br.a_node, 0) + 1
        if br.b_node is not None and br.b_node != br.a_node:
            incident[br.b_node] = incident.get(br.b_node, 0) + 1

    def _is_leaf_spur(br: _Branch) -> tuple[bool, int | None, Point | None]:
        if br.a_node is not None and br.b_node is not None and br.a_node == br.b_node:
            return True, None, None
        da = 0 if br.a_node is None else incident.get(br.a_node, 0)
        db = 0 if br.b_node is None else incident.get(br.b_node, 0)
        if da <= 1 and db >= 2:
            return True, br.b_node, br.points[0]
        if db <= 1 and da >= 2:
            return True, br.a_node, br.points[-1]
        return False, None, None

    # A thick stroke tip skeletonises into a Y-shaped cap fork: two very short leaf
    # branches at the same junction whose free ends sit inside the stroke cap.  A real
    # short stroke / dot / ligature also ends in a leaf branch, so a radius-sized single
    # spur must NOT be deleted blindly (running/cursive lose real dots and ligatures).
    radius = float(stroke_radius_px or 0.0)
    leaf_by_node: dict[int, list[tuple[_Branch, Point]]] = {}
    for br in branches:
        if br.length >= min_spur_len:
            continue
        is_leaf, node, endpt = _is_leaf_spur(br)
        if is_leaf and node is not None and endpt is not None:
            leaf_by_node.setdefault(node, []).append((br, endpt))

    prune_ids: set[int] = set()
    cap_len = max(min_spur_len, 2.0 * radius) if radius > 0 else min_spur_len
    cap_end_dist = max(2.8 * radius, min_spur_len * 1.2) if radius > 0 else 0.0
    for br in branches:
        if br.length >= min_spur_len:
            continue
        if br.a_node is not None and br.b_node is not None and br.a_node == br.b_node:
            prune_ids.add(br.branch_id)
            continue
        is_leaf, node, endpt = _is_leaf_spur(br)
        if not is_leaf:
            continue
        if node is not None and endpt is not None:
            siblings = leaf_by_node.get(node, [])
            if br.length < cap_len and any(
                other.branch_id != br.branch_id
                and other.length < cap_len
                and _dist(endpt, oend) <= cap_end_dist
                for other, oend in siblings
            ):
                prune_ids.add(br.branch_id)
                continue
        # Single fringe hair at a junction: only remove truly tiny hairs (<= ~one
        # stroke radius), never a radius-scale real short stroke.
        tiny = 0.95 * radius if radius > 0 else min_spur_len
        if br.length < min(min_spur_len, max(tiny, 1e-6)):
            prune_ids.add(br.branch_id)

    out = [br for br in branches if br.branch_id not in prune_ids]
    return out, len(prune_ids)

def _direction_from_end(br: _Branch, side: int, span: float | None = None, *, scale: float = 1.0) -> Point:
    pts = br.points if side == 0 else list(reversed(br.points))
    p0 = pts[0]
    # Sample beyond the pixel staircase / corner hook right at a junction; a short span
    # follows the diagonal hook and mis-estimates the true stroke tangent.
    if span is None:
        span = max(5.0, min(14.0, br.length * 0.35)) * scale
    target = pts[-1]
    acc = 0.0
    for i in range(1, len(pts)):
        acc += _dist(pts[i - 1], pts[i])
        if acc >= span:
            target = pts[i]
            break
    return _unit((target[0] - p0[0], target[1] - p0[1]))


def _pair_cost(br_a: _Branch, side_a: int, br_b: _Branch, side_b: int, *, scale: float = 1.0) -> float:
    da = _direction_from_end(br_a, side_a, scale=scale)
    db = _direction_from_end(br_b, side_b, scale=scale)
    # Straight continuation: outward dirs should be opposite.
    dot = max(-1.0, min(1.0, -(da[0] * db[0] + da[1] * db[1])))
    angle = math.degrees(math.acos(dot))
    # Prefer pairing similarly sized branches; small penalty avoids joining a tiny spur to a long spine.
    size_pen = abs(br_a.length - br_b.length) / max(1.0, br_a.length + br_b.length) * 6.0
    return angle + size_pen


def _pair_branches(
    branches: list[_Branch],
    nodes: list[_Node],
    script: str | None,
    *,
    scale: float = 1.0,
) -> tuple[dict[tuple[int, int], tuple[int, int]], list[tuple[int, int]]]:
    max_angle = {
        "kai": 72.0,
        "clerical": 76.0,
        "seal": 85.0,
        "running": 92.0,
        "cursive": 105.0,
    }.get((script or "").lower(), 80.0)
    incident: dict[int, list[tuple[int, int, _Branch]]] = {}
    for br in branches:
        if br.a_node is not None:
            incident.setdefault(br.a_node, []).append((br.branch_id, 0, br))
        if br.b_node is not None:
            incident.setdefault(br.b_node, []).append((br.branch_id, 1, br))
    connections: dict[tuple[int, int], tuple[int, int]] = {}
    for nid, ends in incident.items():
        if len(ends) < 2:
            continue
        # Enumerate all pair choices; selected pairs must be under max_angle.
        n = len(ends)
        candidate_pairs: list[tuple[float, int, int]] = []
        for i in range(n):
            for j in range(i + 1, n):
                if ends[i][0] == ends[j][0]:
                    continue
                cost = _pair_cost(ends[i][2], ends[i][1], ends[j][2], ends[j][1], scale=scale)
                if cost <= max_angle:
                    candidate_pairs.append((cost, i, j))
        candidate_pairs.sort()
        used: set[int] = set()
        for cost, i, j in candidate_pairs:
            if i in used or j in used:
                continue
            used.add(i)
            used.add(j)
            bi, si, _ = ends[i]
            bj, sj, _ = ends[j]
            connections[(bi, si)] = (bj, sj)
            connections[(bj, sj)] = (bi, si)
    return connections, []


def _trim_path_end(points: list[Point], at_start: bool, trim_px: float) -> list[Point]:
    """Trim a short distorted segment near a junction, keeping at least two points."""
    if len(points) <= 2 or trim_px <= 0.0:
        return points
    p = list(points) if at_start else list(reversed(points))
    anchor = p[0]
    cut = 0
    while cut < len(p) - 2 and _dist(p[cut], anchor) < trim_px:
        cut += 1
    if cut <= 0:
        return points
    out = p[cut:]
    return out if at_start else list(reversed(out))


def _traverse_chains(
    branches: list[_Branch],
    connections: dict[tuple[int, int], tuple[int, int]],
    *,
    trim_px: float = 2.5,
    scale: float = 1.0,
) -> list[dict[str, Any]]:
    visited: set[int] = set()
    by_id = {b.branch_id: b for b in branches}
    chains: list[dict[str, Any]] = []

    def trace(start_bid: int, entry_side: int) -> dict[str, Any]:
        cur_bid, side = start_bid, entry_side
        pieces: list[Point] = []
        merged_from: list[int] = []
        trim_entry = False
        while True:
            br = by_id[cur_bid]
            if cur_bid in visited:
                break
            visited.add(cur_bid)
            merged_from.append(cur_bid)
            pts = br.points if side == 0 else list(reversed(br.points))
            if trim_entry:
                pts = _trim_path_end(pts, True, trim_px)
            out_side = 1 - side
            nxt = connections.get((cur_bid, out_side))
            if nxt is not None:
                # A paired through-junction connection should be a smooth continuation;
                # remove the junction-confused skeleton pixels on both sides before bridging.
                pts = _trim_path_end(pts, False, trim_px)
            if pieces:
                if _dist(pieces[-1], pts[0]) < 1e-4:
                    pts = pts[1:]
            pieces.extend(pts)
            if nxt is None:
                break
            cur_bid, side = nxt
            trim_entry = True
            if cur_bid in visited:
                break
        pts2 = _dedupe_points(pieces, eps=1e-4)
        return {
            "points": pts2,
            "length": _path_length(pts2),
            "merged_from": merged_from,
            "closed": len(pts2) > 2 and _dist(pts2[0], pts2[-1]) < 1.5 * scale,
        }

    # Start from unpaired ends first.
    for br in branches:
        for side in (0, 1):
            if br.branch_id in visited:
                continue
            if (br.branch_id, side) not in connections:
                ch = trace(br.branch_id, side)
                if ch["points"]:
                    chains.append(ch)
    # Remaining branches are closed loops (all ends paired) or tiny isolated components.
    for br in branches:
        if br.branch_id not in visited:
            ch = trace(br.branch_id, 0)
            if ch["points"]:
                chains.append(ch)
    return chains


def _end_direction(pts: Sequence[Point], side: int, span: float = 9.0, *, scale: float = 1.0) -> Point:
    p = pts if side == 0 else list(reversed(pts))
    span = span * scale
    p0 = p[0]
    target = p[-1]
    acc = 0.0
    for i in range(1, len(p)):
        acc += _dist(p[i - 1], p[i])
        if acc >= span:
            target = p[i]
            break
    return _unit((target[0] - p0[0], target[1] - p0[1]))


def _merge_chain_pair(
    a: dict[str, Any],
    b: dict[str, Any],
    da: int,
    db: int,
    *,
    max_gap: float = 5.0,
    max_angle: float = 55.0,
    junction_angle: float = 95.0,
    scale: float = 1.0,
) -> tuple[dict[str, Any] | None, float]:
    """Merge chains ``a`` and ``b`` if end ``da`` of a meets end ``db`` of b."""
    a_pts = a["points"]
    b_pts = b["points"]
    end_a = a_pts[-1] if da == 1 else a_pts[0]
    end_b = b_pts[0] if db == 0 else b_pts[-1]
    gap = math.hypot(end_a[0] - end_b[0], end_a[1] - end_b[1])
    if gap > max_gap:
        return None, float("inf")
    dir_a = _end_direction(a_pts, da, scale=scale)
    dir_b = _end_direction(b_pts, db, scale=scale)
    cosang = max(-1.0, min(1.0, -(dir_a[0] * dir_b[0] + dir_a[1] * dir_b[1])))
    angle = math.degrees(math.acos(cosang))
    threshold = junction_angle if gap <= 1.5 * scale else max_angle
    if angle > threshold:
        return None, float("inf")
    pa = list(a_pts) if da == 1 else list(reversed(a_pts))
    pb = list(b_pts) if db == 0 else list(reversed(b_pts))
    merged_pts = pa + (pb[1:] if gap < 1e-4 else pb)
    merged_pts = _dedupe_points(merged_pts, eps=max(1e-4, 0.25 * scale))
    return {
        "points": merged_pts,
        "length": _path_length(merged_pts),
        "merged_from": list(a.get("merged_from") or []) + list(b.get("merged_from") or []),
        "closed": False,
    }, gap * 6.0 + angle


def _point_to_polyline_distance(pt: Point, pts: Sequence[Point]) -> float:
    px, py = pt
    best = float("inf")
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        vx, vy = bx - ax, by - ay
        den = vx * vx + vy * vy
        if den <= 1e-12:
            dist = math.hypot(px - ax, py - ay)
        else:
            t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / den))
            dist = math.hypot(px - (ax + t * vx), py - (ay + t * vy))
        if dist < best:
            best = dist
    if best == float("inf") and pts:
        best = math.hypot(px - pts[0][0], py - pts[0][1])
    return best


def _merge_overlapping_chains(chains: list[dict[str, Any]], *, scale: float = 1.0) -> tuple[list[dict[str, Any]], int]:
    """Drop near-duplicate chains tracing the same physical stroke.

    Thick strokes can skeletonise into two parallel chains connected at both ends
    (e.g. 三 produced duplicate horizontal chains).  The graph pruning only drops
    short spurs, so these duplicates reached classification as extra strokes.  Two
    chains are considered duplicates only when they are nearly collinear, overlap
    along their length, and their mean centreline distance is within ~2.2 legacy px
    (≈2% em at 512px).  Distinct parallel strokes remain far apart and are kept.
    """
    if len(chains) < 2:
        return chains, 0
    work = sorted(chains, key=lambda c: float(c.get("length") or 0.0), reverse=True)
    kept: list[dict[str, Any]] = []
    merged = 0
    dist_tol = 2.2 * scale
    for c in work:
        cpts = c.get("points") or []
        if len(cpts) < 2:
            kept.append(c)
            continue
        c_len = float(c.get("length") or _path_length(cpts))
        cvx, cvy = cpts[-1][0] - cpts[0][0], cpts[-1][1] - cpts[0][1]
        cn = math.hypot(cvx, cvy)
        duplicate = False
        for k in kept:
            kpts = k.get("points") or []
            if len(kpts) < 2:
                continue
            kvx, kvy = kpts[-1][0] - kpts[0][0], kpts[-1][1] - kpts[0][1]
            kn = math.hypot(kvx, kvy)
            if cn < 1e-6 or kn < 1e-6:
                # Closed loop: compare centroid closeness conservatively.
                if cn < 1e-6 and kn < 1e-6:
                    continue
                continue
            cos_sim = abs(cvx * kvx + cvy * kvy) / (cn * kn)
            if cos_sim < 0.84:  # >~33 deg direction difference
                continue
            samples = _resample_polyline(cpts, 12) if len(cpts) > 12 else list(cpts)
            dists = [_point_to_polyline_distance(pt, kpts) for pt in samples]
            dists.sort()
            med_d = dists[len(dists) // 2]
            if med_d > dist_tol:
                continue
            ux, uy = kvx / kn, kvy / kn
            projc = [(pt[0] - kpts[0][0]) * ux + (pt[1] - kpts[0][1]) * uy for pt in samples]
            klo, khi = 0.0, kn
            clo, chi = min(projc), max(projc)
            overlap = max(0.0, min(khi, chi) - max(klo, clo))
            k_len = float(k.get("length") or _path_length(kpts))
            if overlap < 0.35 * max(1.0, min(c_len, k_len)):
                continue
            duplicate = True
            break
        if duplicate:
            merged += 1
        else:
            kept.append(c)
    return kept, merged


def _enforce_stroke_count(
    chains: list[dict[str, Any]],
    expected: int | None,
    script: str | None,
    *,
    max_merge_rounds: int = 64,
    scale: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    meta: dict[str, Any] = {
        "expected_stroke_count": expected,
        "chains_before_normalize": len(chains),
        "merges": 0,
        "splits": 0,
        "drops": 0,
    }
    work = [c for c in chains if c["length"] >= max(1.0, 1.0 * scale)]
    meta["drops"] += len(chains) - len(work)

    if expected is None or expected <= 0:
        work.sort(key=lambda c: c["length"], reverse=True)
        meta["chains_after_normalize"] = len(work)
        return work, meta

    eff = (script or "").lower()
    strict = eff in ("kai", "clerical", "seal", "") or not eff
    max_target = expected
    gap_limit = {
        "kai": 5.0,
        "clerical": 6.0,
        "seal": 7.0,
        "running": 10.0,
        "cursive": 14.0,
    }.get(eff, 7.0) * scale

    # Drop brush flecks / disconnected binarisation fragments before merging.  A real
    # dot stroke is normally much longer than 3 px on the 128px normalised canvas.
    if len(work) > max_target:
        work.sort(key=lambda c: c["length"], reverse=True)
        while len(work) > max_target:
            smallest = min(range(len(work)), key=lambda k: work[k]["length"])
            # Absolute floor (2 px on the 128 px canvas == ~18 UPM) so short dot/ti
            # strokes of a narrow left radical (钅/亻/扌) are never deleted merely because
            # the right half of the character is long.
            tiny_limit = 2.0 * scale
            if work[smallest]["length"] > tiny_limit:
                break
            work.pop(smallest)
            meta["drops"] += 1

    # Bound the pairwise merge search for extremely noisy masks.
    cap = max(24, expected * 4)
    if len(work) > cap:
        work.sort(key=lambda c: c["length"], reverse=True)
        meta["drops"] += len(work) - cap
        work = work[:cap]

    # Merge fragments at shared/near junction ends until the expected count is reached.
    # Pass 1 is strict junction continuation, pass 2 relaxes the gap for dry-brush breaks.
    # Prior-guided merging: when a strict chassis stroke count is known, allow wider
    # gaps at junction crossings so one physical stroke is not split by the tracer,
    # while enforcing near-continuation tangents to avoid gluing distinct strokes.
    merge_passes = ((4.5 * scale, 55.0, 95.0), (gap_limit, 38.0, 95.0))
    if strict and expected and expected > 0:
        merge_passes = merge_passes + (
            (gap_limit * 1.8, 60.0, 100.0),
            (gap_limit * 2.8, 70.0, 110.0),
        )
    for pass_idx, (mg, ma, ja) in enumerate(merge_passes):
        rounds = 0
        while len(work) > max_target and rounds < max_merge_rounds:
            rounds += 1
            best = (float("inf"), -1, -1, 0, 0, None)
            n = len(work)
            for i in range(n):
                if len(work[i]["points"]) < 1:
                    continue
                for j in range(i + 1, n):
                    for di in (0, 1):
                        for dj in (0, 1):
                            merged, cost = _merge_chain_pair(
                                work[i], work[j], di, dj,
                                max_gap=mg, max_angle=ma, junction_angle=ja, scale=scale,
                            )
                            if merged is not None and cost < best[0]:
                                best = (cost, i, j, di, dj, merged)
            if best[5] is None:
                break
            _, i, j, _, _, merged = best
            work = [c for k, c in enumerate(work) if k not in (i, j)] + [merged]
            meta["merges"] += 1
            work.sort(key=lambda c: c["length"], reverse=True)
        if len(work) <= max_target:
            break
        if pass_idx < len(merge_passes) - 1:
            # Drop tiny residual fragments before trying the relaxed gap pass.
            while len(work) > max_target:
                if work[-1]["length"] > 3.0 * scale:
                    break
                work.pop()
                meta["drops"] += 1

    # Drop short residual fragments when nearby fragments still could not be joined.
    if len(work) > max_target:
        work.sort(key=lambda c: c["length"], reverse=True)
        while len(work) > max_target and len(work) > 1:
            # Never discard a chain long enough to be a real short stroke (dot, ti,
            # short heng ~ 20-40 UPM); only 3 px (~28 UPM) noise flecks may go.
            stop_len = 3.0 * scale
            if work[-1]["length"] > stop_len:
                break
            work.pop()
            meta["drops"] += 1

    # If we have too few chains, split the sharpest interior corner of a long chain.
    # Only orthodox scripts get this treatment; running/cursive ligatures are legitimate.
    target = expected if strict else len(work)
    if len(work) < target:
        _hypot = math.hypot
        _acos = math.acos
        _deg = math.degrees
        for _ in range(target - len(work)):
            best_split: tuple[float, int, int, float, float] | None = None
            for ci, ch in enumerate(work):
                pts = ch["points"]
                m = len(pts)
                if m < 3 or ch["length"] < 16.0 * scale:
                    continue
                # Precompute cumulative arc lengths in O(M) instead of O(M^2) per split.
                cum = [0.0] * m
                acc = 0.0
                px0, py0 = pts[0]
                for idx in range(1, m):
                    px1, py1 = pts[idx]
                    acc += _hypot(px1 - px0, py1 - py0)
                    cum[idx] = acc
                    px0, py0 = px1, py1
                total_len = acc
                if total_len < 14.0 * scale:
                    continue
                # Find the sharpest turn among interior points with enough leg length.
                for k in range(1, m - 1):
                    ll = cum[k]
                    if ll < 7.0 * scale:
                        continue
                    rl = total_len - ll
                    if rl < 7.0 * scale:
                        break
                    pk = pts[k]
                    v1x = pk[0] - pts[k - 1][0]
                    v1y = pk[1] - pts[k - 1][1]
                    v2x = pts[k + 1][0] - pk[0]
                    v2y = pts[k + 1][1] - pk[1]
                    n1 = _hypot(v1x, v1y)
                    n2 = _hypot(v2x, v2y)
                    u1x, u1y = (v1x / n1, v1y / n1) if n1 > 1e-9 else (1.0, 0.0)
                    u2x, u2y = (v2x / n2, v2y / n2) if n2 > 1e-9 else (1.0, 0.0)
                    dot = u1x * u2x + u1y * u2y
                    if dot > 0.7071067811865476:  # cos(45 deg) fast-reject
                        continue
                    cosang = -1.0 if dot < -1.0 else (1.0 if dot > 1.0 else dot)
                    turn = _deg(_acos(cosang))
                    if turn < 45.0:
                        continue
                    score = turn + (ll if ll < rl else rl) * 0.1
                    if best_split is None or score > best_split[0]:
                        best_split = (score, ci, k, ll, rl)
            if best_split is None:
                break
            _, ci, split_k, ll, rl = best_split
            pts_ci = work[ci]["points"]
            left = pts_ci[: split_k + 1]
            right = pts_ci[split_k:]
            src_from = list(work[ci].get("merged_from") or [])
            work = [c for idx, c in enumerate(work) if idx != ci]
            work.append({"points": left, "length": ll,
                         "merged_from": src_from, "closed": False})
            work.append({"points": right, "length": rl,
                         "merged_from": src_from, "closed": False})
            meta["splits"] += 1

    work.sort(key=lambda c: (c["points"][0][1], c["points"][0][0]) if c["points"] else (0.0, 0.0))
    meta["chains_after_normalize"] = len(work)
    return work, meta


def _contract_junction_clusters(
    branches: list[_Branch],
    nodes: list[_Node],
    max_contract_len: float = 8.0,
) -> list[_Branch]:
    """Collapse junction clusters that are split by short skeleton links.

    Thick crossing strokes often skeletonise into two/three nearby junction pixels joined
    by a 2-8px chain.  Treating them as separate junctions creates false turns and stroke
    fragments; contracting those links lets the straight-through branch pairing see all
    incident stroke directions at once.
    """
    parent = list(range(len(nodes)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for br in branches:
        if br.a_node is None or br.b_node is None or br.a_node == br.b_node:
            continue
        if br.length <= max_contract_len and nodes[br.a_node].is_junction and nodes[br.b_node].is_junction:
            union(br.a_node, br.b_node)

    out: list[_Branch] = []
    for br in branches:
        a = find(br.a_node) if br.a_node is not None else None
        b = find(br.b_node) if br.b_node is not None else None
        if a is not None and b is not None and a == b and br.length <= max_contract_len:
            # Internal link of a contracted junction cluster: remove it entirely.
            continue
        if a == br.a_node and b == br.b_node:
            out.append(br)
        else:
            out.append(_Branch(br.branch_id, a, b, br.points, br.length))
    return out


def extract_merged_strokes(
    skeleton: np.ndarray,
    *,
    expected_strokes: int | None = None,
    script: str | None = None,
    min_spur_len: float | None = None,
    stroke_radius_px: float | None = None,
    pixel_scale: float | None = None,
) -> tuple[list[list[Point]], dict[str, Any]]:
    """Trace and merge a pixel skeleton into ordered stroke centrelines in pixel coords.

    All pixel thresholds scale with the skeleton canvas relative to the legacy 128px
    canvas so 512px extraction is invariant to resolution rather than changing its
    effective spur/gap tolerances by 4x.
    """
    scale = float(pixel_scale) if pixel_scale and pixel_scale > 0 else _resolution_scale(skeleton.shape)
    if min_spur_len is None:
        min_spur_len = max(2.5 * scale, 1.8 * float(stroke_radius_px or 0.0))
        min_spur_len = min(min_spur_len, 8.0 * scale)
    nat_traced = None
    try:
        from mogu._native import trace_skeleton_branches_native
        nat_traced = trace_skeleton_branches_native(skeleton)
    except Exception:
        nat_traced = None
    if nat_traced is not None:
        raw_nodes, raw_branches = nat_traced
        if not raw_nodes and not raw_branches:
            return [], {"branches": 0, "nodes": 0, "chains_before_normalize": 0, "chains_after_normalize": 0}
        nodes = [
            _Node(nid, [], cx, cy, is_junc)
            for nid, (cx, cy, is_junc) in enumerate(raw_nodes)
        ]
        branches = [
            _Branch(bid, a_node, b_node, pts_b, blen)
            for bid, (a_node, b_node, pts_b, blen) in enumerate(raw_branches)
        ]
    else:
        pts, adj = _build_pixel_graph(skeleton > 0)
        if not pts:
            return [], {"branches": 0, "nodes": 0, "chains_before_normalize": 0, "chains_after_normalize": 0}
        nodes, pix_to_node = _cluster_nodes(pts, adj)
        branches = _trace_branches(nodes, adj, pix_to_node)
    branches = _contract_junction_clusters(branches, nodes, max_contract_len=8.0 * scale)
    branches, pruned = _prune_spurs(
        branches, min_spur_len=min_spur_len, stroke_radius_px=stroke_radius_px
    )
    connections, _ = _pair_branches(branches, nodes, script, scale=scale)
    # Junction zones of thick strokes contaminate the skeleton for roughly one stroke
    # radius on each side; trim enough to bridge straight through the crossing.
    trim_px = max(2.5 * scale, min(5.0 * scale, 0.85 * float(stroke_radius_px or 0.0)))
    chains = _traverse_chains(branches, connections, trim_px=trim_px, scale=scale)
    chains, overlap_pruned = _merge_overlapping_chains(chains, scale=scale)
    # Reconnect truly collinear fragments across small binarisation gaps even when the
    # current chain count already matches the expected count (fixes broken 横 misread
    # as 点).  Conservative: tiny gap + strict tangent alignment + same line.
    reconnected = 0
    changed_reconnect = True
    while changed_reconnect and len(chains) > 1:
        changed_reconnect = False
        best = (float("inf"), -1, -1, 0, 0, None)
        for i in range(len(chains)):
            for j in range(i + 1, len(chains)):
                for di in (0, 1):
                    for dj in (0, 1):
                        merged, cost = _merge_chain_pair(
                            chains[i], chains[j], di, dj,
                            max_gap=3.0 * scale,
                            max_angle=26.0,
                            junction_angle=30.0,
                            scale=scale,
                        )
                        if merged is not None and cost < best[0]:
                            best = (cost, i, j, di, dj, merged)
        if best[5] is not None:
            _, i, j, _, _, merged = best
            chains = [c for k, c in enumerate(chains) if k not in (i, j)] + [merged]
            reconnected += 1
            changed_reconnect = True
    chains2, meta = _enforce_stroke_count(chains, expected_strokes, script, scale=scale)
    meta["overlap_merges"] = overlap_pruned
    meta["collinear_reconnects"] = reconnected
    out = [c["points"] for c in chains2 if len(c["points"]) >= 1]
    meta.update({
        "branches": len(branches),
        "nodes": len(nodes),
        "spurs_pruned": pruned,
        "junctions": sum(1 for n in nodes if n.is_junction),
    })
    return out, meta


def disentangle_junction_graph(
    skel_mask: np.ndarray,
    edt_map: np.ndarray,
    *,
    junction_radius_scale: float = 1.3,
    pass_cost_threshold: float = 1.35,
) -> list[dict[str, Any]]:
    """Disentangle Y/X/T skeleton junction artifacts via junction-zone masking + Hermite bridging.

    1. Masks pixels within ``1.3 * EDT(v)`` around every skeleton node with 8-connected degree >= 3.
    2. Extracts clean exterior stroke segments with endpoint tangent angle and mean radius.
    3. Pairs pass-through segments minimizing
       C_pass(i, j) = w_theta * |pi - |theta_i - theta_j|| + w_col * d_perp / (r_i + r_j) + w_r * |r_i - r_j| / max(r_i, r_j)
       and bridges them with a cubic Hermite spline + linearly interpolated radius (eliminating
       junction ink-blob radius spikes).
    """
    import cv2

    skel = (skel_mask > 0).astype(np.uint8)
    h, w = skel.shape[:2]
    if int(np.sum(skel)) < 4:
        return []

    # Compute 8-connected neighbor count for every skeleton pixel
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = cv2.filter2D(skel, cv2.CV_16S, kernel, borderType=cv2.BORDER_CONSTANT) * skel
    j_ys, j_xs = np.where(deg >= 3)

    # Mask out junction zones of radius 1.3 * EDT(v)
    clean_mask = skel.copy()
    for jy, jx in zip(j_ys.tolist(), j_xs.tolist()):
        rad = max(2, int(round(float(edt_map[jy, jx]) * junction_radius_scale)))
        cv2.circle(clean_mask, (jx, jy), rad, 0, -1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean_mask, connectivity=8)
    segments: list[dict[str, Any]] = []
    for lbl in range(1, num_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) < 3:
            continue
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        ly, lx = np.nonzero(labels[by : by + bh, bx : bx + bw] == lbl)
        if len(lx) < 3:
            continue
        xs = (lx + bx).astype(np.float64)
        ys = (ly + by).astype(np.float64)
        # Order pixels along 2D covariance principal axis (closed-form 2x2 eigendecomposition).
        cx = xs - xs.mean()
        cy = ys - ys.mean()
        cxx = float(np.dot(cx, cx))
        cyy = float(np.dot(cy, cy))
        cxy = float(np.dot(cx, cy))
        theta = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
        proj = cx * math.cos(theta) + cy * math.sin(theta)
        order = np.argsort(proj)
        ox = xs[order]
        oy = ys[order]
        ordered = np.stack([ox, oy], axis=1)
        radii = edt_map[oy.astype(np.intp), ox.astype(np.intp)].astype(np.float64).tolist()
        mean_r = max(1.0, float(np.median(radii)))

        # Compute entry and exit unit tangents pointing OUTWARD from segment ends
        k_tan = min(4, len(ordered) - 1)
        t_start = ordered[0] - ordered[k_tan]
        l_s = float(math.hypot(t_start[0], t_start[1])) or 1.0
        t_start = t_start / l_s
        t_end = ordered[-1] - ordered[-1 - k_tan]
        l_e = float(math.hypot(t_end[0], t_end[1])) or 1.0
        t_end = t_end / l_e

        segments.append({
            "points": ordered.tolist(),
            "radii": radii,
            "mean_r": mean_r,
            "ends": [
                (ordered[0].copy(), t_start, float(np.median(radii[: max(1, k_tan)]))),
                (ordered[-1].copy(), t_end, float(np.median(radii[-max(1, k_tan) :]))),
            ],
        })

    if len(segments) <= 1:
        return [{"points": s["points"], "radii": s["radii"]} for s in segments]

    # Greedy minimum-cost pass-through pairing across junction zones
    candidates: list[tuple[float, int, int, int, int]] = []
    for i in range(len(segments)):
        for ei in (0, 1):
            pi, ti, ri = segments[i]["ends"][ei]
            ang_i = math.atan2(ti[1], ti[0])
            for j in range(i + 1, len(segments)):
                for ej in (0, 1):
                    pj, tj, rj = segments[j]["ends"][ej]
                    dist = float(math.hypot(pj[0] - pi[0], pj[1] - pi[1]))
                    max_bridge = max(6.0, 4.5 * (ri + rj))
                    if dist > max_bridge:
                        continue
                    ang_j = math.atan2(tj[1], tj[0])
                    # Opposing outward tangents mean |ang_i - ang_j| ~ pi
                    ang_diff = abs(((ang_i - ang_j + math.pi) % (2 * math.pi)) - math.pi)
                    c_theta = abs(math.pi - ang_diff) / (math.pi * 0.5)
                    # Perpendicular collinearity distance
                    vec = pj - pi
                    d_perp = abs(float(vec[0] * (-ti[1]) + vec[1] * ti[0]))
                    c_col = d_perp / max(2.0, ri + rj)
                    c_rad = abs(ri - rj) / max(1.0, max(ri, rj))
                    cost = 0.55 * c_theta + 0.30 * c_col + 0.15 * c_rad
                    if cost < pass_cost_threshold:
                        candidates.append((cost, i, ei, j, ej))

    candidates.sort(key=lambda x: x[0])
    used_ends: set[tuple[int, int]] = set()
    # Allow multi-junction bridging per segment by tracking chain membership and
    # active open ends (avoiding cycles while bridging both ends of a segment).
    chains: dict[int, dict[str, Any]] = {
        idx: {
            "points": list(seg["points"]),
            "radii": list(seg["radii"]),
            "ends": [seg["ends"][0], seg["ends"][1]],
            "members": {idx},
            "bridged": False,
        }
        for idx, seg in enumerate(segments)
    }
    # Map original (seg_idx, end_idx) -> (chain_id, chain_end_idx)
    end_owner: dict[tuple[int, int], tuple[int, int]] = {
        (idx, 0): (idx, 0) for idx in range(len(segments))
    }
    for idx in range(len(segments)):
        end_owner[(idx, 1)] = (idx, 1)

    for _cost, i, ei, j, ej in candidates:
        if (i, ei) in used_ends or (j, ej) in used_ends:
            continue
        owner_i = end_owner.get((i, ei))
        owner_j = end_owner.get((j, ej))
        if owner_i is None or owner_j is None:
            continue
        ci, cei = owner_i
        cj, cej = owner_j
        if ci == cj:
            continue  # prevent self-loop
        used_ends.add((i, ei))
        used_ends.add((j, ej))

        ch_i = chains[ci]
        ch_j = chains[cj]
        # Orient ch_i so cei is at the tail (index 1) and ch_j so cej is at the head (index 0)
        if cei == 1:
            pts_i, rad_i = ch_i["points"], ch_i["radii"]
            new_start_end = ch_i["ends"][0]
            end_i_info = ch_i["ends"][1]
        else:
            pts_i, rad_i = list(reversed(ch_i["points"])), list(reversed(ch_i["radii"]))
            new_start_end = ch_i["ends"][1]
            end_i_info = ch_i["ends"][0]

        if cej == 0:
            pts_j, rad_j = ch_j["points"], ch_j["radii"]
            end_j_info = ch_j["ends"][0]
            new_end_end = ch_j["ends"][1]
        else:
            pts_j, rad_j = list(reversed(ch_j["points"])), list(reversed(ch_j["radii"]))
            end_j_info = ch_j["ends"][1]
            new_end_end = ch_j["ends"][0]

        p0 = np.asarray(pts_i[-1], dtype=np.float64)
        p1 = np.asarray(pts_j[0], dtype=np.float64)
        chord = float(math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        m0 = end_i_info[1] * chord
        m1 = -end_j_info[1] * chord
        r0 = end_i_info[2]
        r1 = end_j_info[2]
        bridge_pts: list[list[float]] = []
        bridge_rad: list[float] = []
        steps = max(3, int(round(chord / 2.0)))
        for s_idx in range(1, steps):
            t = s_idx / steps
            h00 = 2 * t**3 - 3 * t**2 + 1
            h10 = t**3 - 2 * t**2 + t
            h01 = -2 * t**3 + 3 * t**2
            h11 = t**3 - t**2
            bp = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1
            bridge_pts.append([round(float(bp[0]), 2), round(float(bp[1]), 2)])
            bridge_rad.append(round(float(r0 * (1.0 - t) + r1 * t), 3))

        # Update open-end ownership before merging cj into ci
        for k, (cid, cend) in list(end_owner.items()):
            if cid == ci:
                if cend == cei:
                    end_owner.pop(k, None)
                else:
                    end_owner[k] = (ci, 0)
            elif cid == cj:
                if cend == cej:
                    end_owner.pop(k, None)
                else:
                    end_owner[k] = (ci, 1)

        ch_i["points"] = pts_i + bridge_pts + pts_j
        ch_i["radii"] = rad_i + bridge_rad + rad_j
        ch_i["ends"] = [new_start_end, new_end_end]
        ch_i["members"] |= ch_j["members"]
        ch_i["bridged"] = True
        del chains[cj]

    return [
        {"points": ch["points"], "radii": ch["radii"], "bridged": bool(ch["bridged"])}
        for ch in chains.values()
    ]
