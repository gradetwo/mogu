"""Script-specific *topology* fallback for L1 skeletons and font fallbacks.

The previous fallback work (``script_grammar.py``) corrected proportions, optical
centre, stroke widths and entry/exit tips, but every non-Kai fallback still used
the MakeMeAHanzi **Kai stroke graph** (same stroke count, same straight
horizontal/vertical topology).  This module adds a second, topology-level layer:

* ``running``  – adds tapered ligature strokes (连笔) between adjacent strokes in
  the same component when the gap is within the measured real-corpus range.
* ``cursive``  – merges close writing-adjacent strokes into continuous strokes
  and smooths the resulting curves (草书省并/连写).
* ``clerical`` – gives long ``heng``/``na`` strokes the measured wave and
  upward tail flick (隶书蚕头燕尾), and rounds hard corners.
* ``seal``     – symmetrises near-mirror stroke pairs, bows straight lines and
  cuts corners twice (篆书圆转/对称); stroke weights are blended toward the glyph
  median for seal's uniform line weight.

Real observed skeletons (``source=observed/mixed`` without a canonical
replacement marker) are never rewritten: only canonical scaffolds and final
fallbacks are passed through these transforms.  Profile thresholds below were
measured from the real ``os_v2/layer1_categories/*`` corpus; a live
``topology_stats.json`` built next to each script can override them.
"""

from __future__ import annotations

import copy
import math
from functools import lru_cache
from typing import Any, Iterable

# Profiles are deliberately data-shaped rather than magic constants: each value
# corresponds to a measurable corpus statistic (endpoint gap quantile, arc/chord
# excess, corner turn distribution).  See ``compute_topology_stats``.
SCRIPT_TOPOLOGY_PROFILES: dict[str, dict[str, Any]] = {
    "kai": {
        "mode": "none",
    },
    "shoujin": {
        "mode": "none",
    },
    "running": {
        "mode": "link",
        "link_gap_min": 0.012,
        "link_gap_max": 0.19,
        "max_links": 4,
        "link_divisor": 4,
        "link_bow": 0.10,
        "straight_bow": 0.022,
        "straight_bow_arc_floor": 1.035,
    },
    "cursive": {
        "mode": "merge",
        "merge_gap_max": 0.23,
        "single_pair_gap_max": 0.12,
        "max_merges": 4,
        "merge_divisor": 4,
        "merge_bow": 0.08,
        "straight_bow": 0.030,
        "straight_bow_arc_floor": 1.05,
        "smooth_iters": 1,
        "width_scale": 0.90,
    },
    "clerical": {
        "mode": "wave",
        "wave_min_chord_ratio": 0.26,
        "heng_amp": 0.032,
        "na_amp": 0.045,
        "tail_extend_ratio": 0.055,
        "tail_flick": 0.055,
        "smooth_iters": 1,
    },
    "seal": {
        "mode": "round",
        "sym_tol": 0.11,
        "straight_bow": 0.055,
        "straight_bow_arc_floor": 1.06,
        "smooth_iters": 2,
        "width_uniform_blend": 0.55,
        "width_scale": 0.94,
    },
}

# Measured defaults used when a topology_stats.json is not present.  These are
# medians / p75s over genuine observed L1 rows in the checked-in corpus.
CORPUS_TOPOLOGY_STATS_DEFAULT: dict[str, dict[str, float]] = {
    "kai": {"endpoint_gap_median": 0.17, "endpoint_gap_p75": 0.265, "arc_p75": 1.114},
    "running": {"endpoint_gap_median": 0.17, "endpoint_gap_p75": 0.263, "arc_p75": 1.144},
    "cursive": {"endpoint_gap_median": 0.17, "endpoint_gap_p75": 0.265, "arc_p75": 1.174},
    "clerical": {"endpoint_gap_median": 0.178, "endpoint_gap_p75": 0.286, "arc_p75": 1.149},
    "seal": {"endpoint_gap_median": 0.155, "endpoint_gap_p75": 0.242, "arc_p75": 1.252},
}

_MIN_POINT = 20.0
_MAX_POINT = 980.0
_RESAMPLE_N = 17


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def script_topology_profile(
    script: str | None,
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a copy of the script topology profile, optionally calibrated by corpus stats."""
    sc = str(script or "kai").strip().lower()
    prof = copy.deepcopy(SCRIPT_TOPOLOGY_PROFILES.get(sc, SCRIPT_TOPOLOGY_PROFILES["kai"]))
    if not isinstance(stats, dict) or prof.get("mode") in (None, "none"):
        return prof
    try:
        gap_p75 = float(stats.get("endpoint_gap_p75"))
        if math.isfinite(gap_p75) and 0.05 <= gap_p75 <= 0.5:
            if prof["mode"] == "link":
                prof["link_gap_max"] = round(_clamp(gap_p75 * 0.72, 0.10, 0.24), 4)
            elif prof["mode"] == "merge":
                prof["merge_gap_max"] = round(_clamp(gap_p75 * 0.87, 0.14, 0.28), 4)
    except (TypeError, ValueError):
        pass
    try:
        arc_p75 = float(stats.get("arc_p75"))
        if math.isfinite(arc_p75) and 1.0 <= arc_p75 <= 1.8:
            excess = max(0.0, arc_p75 - 1.0)
            if prof["mode"] == "link":
                prof["straight_bow"] = round(_clamp(excess * 0.36, 0.012, 0.045), 4)
            elif prof["mode"] == "merge":
                prof["straight_bow"] = round(_clamp(excess * 0.44, 0.015, 0.055), 4)
            elif prof["mode"] == "round":
                prof["straight_bow"] = round(_clamp(excess * 0.74, 0.025, 0.085), 4)
    except (TypeError, ValueError):
        pass
    return prof


def load_topology_profile(layer_dir: Any, script: str | None) -> dict[str, Any]:
    """Load ``topology_stats.json`` next to a script's L1 assets when present."""
    stats: dict[str, Any] | None = None
    try:
        from pathlib import Path
        import json

        p = Path(layer_dir) / "topology_stats.json"
        if p.exists():
            doc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                stats = doc
    except Exception:  # noqa: BLE001 - additive prior only
        stats = None
    return script_topology_profile(script, stats)


def _points(st: dict[str, Any]) -> list[list[float]]:
    key = (
        "centerline_mean_em"
        if "centerline_mean_em" in st
        else ("centerline_em" if "centerline_em" in st else "centerline")
    )
    out: list[list[float]] = []
    for p in st.get(key) or []:
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            out.append([x, y])
    return out


def _set_points(st: dict[str, Any], pts: list[list[float]]) -> None:
    key = (
        "centerline_mean_em"
        if "centerline_mean_em" in st
        else ("centerline_em" if "centerline_em" in st else "centerline")
    )
    st[key] = [
        [
            round(_clamp(x, _MIN_POINT, _MAX_POINT), 2),
            round(_clamp(y, _MIN_POINT, _MAX_POINT), 2),
        ]
        for x, y in pts
    ]


def _poly_len(pts: list[list[float]]) -> float:
    return sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def _resample(pts: list[list[float]], n: int = _RESAMPLE_N) -> list[list[float]]:
    if len(pts) < 2:
        return [[pts[0][0], pts[0][1]]] * n if pts else []
    dists = [0.0]
    for i in range(1, len(pts)):
        dists.append(dists[-1] + math.dist(pts[i - 1], pts[i]))
    total = dists[-1]
    if total < 1e-6:
        return [[pts[0][0], pts[0][1]]] * n
    out: list[list[float]] = []
    j = 0
    for k in range(n):
        target = total * k / (n - 1)
        while j < len(pts) - 2 and dists[j + 1] < target:
            j += 1
        seg = max(1e-9, dists[j + 1] - dists[j])
        t = (target - dists[j]) / seg
        out.append([
            pts[j][0] + (pts[j + 1][0] - pts[j][0]) * t,
            pts[j][1] + (pts[j + 1][1] - pts[j][1]) * t,
        ])
    return out


def _chaikin(pts: list[list[float]], iters: int = 1) -> list[list[float]]:
    for _ in range(max(0, int(iters))):
        if len(pts) < 3:
            break
        new = [list(pts[0])]
        for i in range(len(pts) - 1):
            p, q = pts[i], pts[i + 1]
            new.append([0.75 * p[0] + 0.25 * q[0], 0.75 * p[1] + 0.25 * q[1]])
            new.append([0.25 * p[0] + 0.75 * q[0], 0.25 * p[1] + 0.75 * q[1]])
        new.append(list(pts[-1]))
        pts = new
    return pts


def _bbox(strokes: list[dict[str, Any]]) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for st in strokes:
        for x, y in _points(st):
            xs.append(x)
            ys.append(y)
    if not xs:
        return 0.0, 0.0, 0.0, 0.0
    return min(xs), min(ys), max(xs), max(ys)


def _arc_ratio(pts: list[list[float]]) -> float:
    chord = math.dist(pts[0], pts[-1]) if len(pts) >= 2 else 0.0
    return _poly_len(pts) / max(1e-6, chord) if chord > 1.0 else 1.0


def _bridge(p0: list[float], p1: list[float], *, bow: float, n: int = 9) -> list[list[float]]:
    length = math.dist(p0, p1)
    if length < 1.0:
        return [list(p0), list(p1)]
    dx, dy = (p1[0] - p0[0]) / length, (p1[1] - p0[1]) / length
    nx, ny = -dy, dx
    mid = [
        0.5 * (p0[0] + p1[0]) + nx * length * bow,
        0.5 * (p0[1] + p1[1]) + ny * length * bow,
    ]
    out = []
    for k in range(n):
        t = k / (n - 1)
        a, b, c = (1 - t) ** 2, 2 * (1 - t) * t, t * t
        out.append([
            a * p0[0] + b * mid[0] + c * p1[0],
            a * p0[1] + b * mid[1] + c * p1[1],
        ])
    return out


def _bow(pts: list[list[float]], amp: float, *, sign: float = 1.0) -> list[list[float]]:
    res = _resample(pts)
    if len(res) < 2:
        return res
    p0, p1 = res[0], res[-1]
    length = math.dist(p0, p1)
    if length < 20.0:
        return res
    dx, dy = (p1[0] - p0[0]) / length, (p1[1] - p0[1]) / length
    nx, ny = -dy, dx
    out = []
    for i, p in enumerate(res):
        t = i / (len(res) - 1)
        s = math.sin(math.pi * t) * amp * sign * length
        out.append([p[0] + nx * s, p[1] + ny * s])
    return out


def _mirror(pts: list[list[float]], cx: float) -> list[list[float]]:
    return [[2.0 * cx - x, y] for x, y in pts]


def _curve_dist(a: list[list[float]], b: list[list[float]]) -> float:
    import numpy as np

    aa = np.asarray(_resample(a, _RESAMPLE_N), dtype=np.float64)
    bb = np.asarray(_resample(b, _RESAMPLE_N), dtype=np.float64)
    d = np.sqrt(((aa[:, None, :] - bb[None, :, :]) ** 2).sum(axis=2))
    return float(0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean()))


def _endpoint_gap(a: list[list[float]], b: list[list[float]]) -> tuple[float, int, int]:
    best: tuple[float, int, int] | None = None
    for ai in (0, -1):
        for bi in (0, -1):
            g = math.dist(a[ai], b[bi])
            if best is None or g < best[0]:
                best = (g, ai, bi)
    return best if best is not None else (float("inf"), 0, 0)


def _topo_running(strokes: list[dict[str, Any]], prof: dict[str, Any]) -> dict[str, Any]:
    x0, y0, x1, y1 = _bbox(strokes)
    diag = math.hypot(x1 - x0, y1 - y0) or 1.0
    bow_count = 0
    for st in strokes:
        pts = _resample(_points(st))
        if _arc_ratio(pts) < float(prof.get("straight_bow_arc_floor", 1.035)) and math.dist(pts[0], pts[-1]) > 0.25 * diag:
            _set_points(st, _bow(pts, float(prof.get("straight_bow", 0.022))))
            bow_count += 1
        else:
            _set_points(st, pts)
    cands: list[tuple[float, int, int, int]] = []
    n = len(strokes)
    gap_min = float(prof.get("link_gap_min", 0.012))
    gap_max = float(prof.get("link_gap_max", 0.19))
    for i in range(n - 1):
        a, b = strokes[i], strokes[i + 1]
        if a.get("slot") != b.get("slot"):
            continue
        pa, pb = _points(a), _points(b)
        if not pa or not pb:
            continue
        gap, ai, bi = _endpoint_gap(pa, pb)
        gr = gap / diag
        if gap_min < gr < gap_max:
            cands.append((gr, i, ai, bi))
    cands.sort(key=lambda t: t[0])
    max_links = min(
        int(prof.get("max_links", 4)),
        max(0, (n - 1) // max(1, int(prof.get("link_divisor", 4))) + (1 if n >= 3 else 0)),
    )
    used: set[int] = set()
    added: list[dict[str, Any]] = []
    for _gr, i, ai, bi in cands:
        if len(added) >= max_links:
            break
        if i in used or (i + 1) in used:
            continue
        pa, pb = _points(strokes[i]), _points(strokes[i + 1])
        p0, p1 = pa[ai], pb[bi]
        w = min(float(strokes[i].get("width_mean_em", 60.0)), float(strokes[i + 1].get("width_mean_em", 60.0)))
        seg = _bridge(p0, p1, bow=float(prof.get("link_bow", 0.10)) * (1.0 if i % 2 == 0 else -1.0), n=11)
        added.append({
            "index": 0,
            "kind": "lian",
            "slot": strokes[i].get("slot", 0),
            "n": 0,
            "centerline_mean_em": [[round(x, 2), round(y, 2)] for x, y in seg],
            "width_mean_em": round(_clamp(w * 0.42, 12.0, 60.0), 2),
            "canonical_median": True,
            "fallback": True,
            "pca_modes": [],
            "topology_syn": "running_lian",
        })
        used.add(i)
        used.add(i + 1)
    strokes.extend(added)
    return {
        "strokes_added": len(added),
        "strokes_merged": 0,
        "bow_strokes": bow_count,
        "sym_pairs": 0,
        "waved_strokes": 0,
    }


def _topo_cursive(strokes: list[dict[str, Any]], prof: dict[str, Any]) -> dict[str, Any]:
    x0, y0, x1, y1 = _bbox(strokes)
    diag = math.hypot(x1 - x0, y1 - y0) or 1.0
    n = len(strokes)
    gap_max = float(prof.get("merge_gap_max", 0.23))
    single_max = float(prof.get("single_pair_gap_max", 0.12))
    pairs: list[tuple[float, int, int, int]] = []
    for i in range(n - 1):
        a, b = strokes[i], strokes[i + 1]
        if a.get("slot") != b.get("slot"):
            continue
        pa, pb = _points(a), _points(b)
        if not pa or not pb:
            continue
        gap, ai, bi = _endpoint_gap(pa, pb)
        gr = gap / diag
        if gr < gap_max:
            pairs.append((gr, i, ai, bi))
    pairs.sort(key=lambda t: t[0])
    max_merge = 0
    if n >= 5:
        max_merge = max(1, min(int(prof.get("max_merges", 4)), n // max(1, int(prof.get("merge_divisor", 4)))))
    elif n == 3:
        max_merge = 1
    elif n == 2 and pairs and pairs[0][0] < single_max:
        max_merge = 1
    used: set[int] = set()
    merge_map: dict[int, dict[str, Any]] = {}
    removed: set[int] = set()
    merges = 0
    for _gr, i, ai, bi in pairs:
        if merges >= max_merge:
            break
        if i in used or (i + 1) in used:
            continue
        a, b = strokes[i], strokes[i + 1]
        pa, pb = _points(a), _points(b)
        p_a = pa if ai == -1 else pa[::-1]
        p_b = pb if bi == 0 else pb[::-1]
        conn = _bridge(p_a[-1], p_b[0], bow=float(prof.get("merge_bow", 0.08)), n=9)
        comb = _resample(p_a[:-1] + conn + p_b[1:])
        comb = _resample(_chaikin(comb, int(prof.get("smooth_iters", 1))))
        w = 0.5 * (float(a.get("width_mean_em", 60.0)) + float(b.get("width_mean_em", 60.0)))
        merged = copy.deepcopy(a)
        merged["centerline_mean_em"] = [[round(x, 2), round(y, 2)] for x, y in comb]
        merged["width_mean_em"] = round(w * float(prof.get("width_scale", 0.90)), 2)
        merged["pca_modes"] = []
        merged["topology_syn"] = "cursive_merge"
        merged["merged_from"] = int(a.get("merged_from", 1)) + int(b.get("merged_from", 1))
        merge_map[i] = merged
        removed.add(i + 1)
        used.add(i)
        used.add(i + 1)
        merges += 1
    out: list[dict[str, Any]] = []
    i = 0
    while i < n:
        if i in merge_map:
            out.append(merge_map[i])
            i += 2 if (i + 1 in removed) else 1
        elif i in removed:
            i += 1
        else:
            out.append(strokes[i])
            i += 1
    bow_count = 0
    for st in out:
        pts = _resample(_points(st))
        pts = _resample(_chaikin(pts, int(prof.get("smooth_iters", 1))))
        if _arc_ratio(pts) < float(prof.get("straight_bow_arc_floor", 1.05)) and math.dist(pts[0], pts[-1]) > 0.20 * diag:
            pts = _bow(pts, float(prof.get("straight_bow", 0.030)))
            bow_count += 1
        _set_points(st, pts)
        if st.get("topology_syn") != "cursive_merge" and isinstance(st.get("width_mean_em"), (int, float)):
            st["width_mean_em"] = round(float(st["width_mean_em"]) * 0.94, 2)
    for k, st in enumerate(out):
        st["index"] = k + 1
    strokes[:] = out
    return {
        "strokes_added": 0,
        "strokes_merged": merges,
        "bow_strokes": bow_count,
        "sym_pairs": 0,
        "waved_strokes": 0,
    }


def _topo_seal(strokes: list[dict[str, Any]], prof: dict[str, Any]) -> dict[str, Any]:
    # Important: use the original canonical bbox centre, not the post-transform one.
    x0, y0, x1, y1 = _bbox(strokes)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    diag = math.hypot(x1 - x0, y1 - y0) or 1.0
    n = len(strokes)
    sym_tol = float(prof.get("sym_tol", 0.11))
    used: set[int] = set()
    sym_pairs = 0
    for i in range(n):
        if i in used:
            continue
        pa = _resample(_points(strokes[i]))
        if not pa:
            continue
        best: tuple[float, int] | None = None
        for j in range(i + 1, n):
            if j in used or strokes[i].get("slot") != strokes[j].get("slot"):
                continue
            pb = _resample(_points(strokes[j]))
            if not pb:
                continue
            la, lb = _poly_len(pa), _poly_len(pb)
            if not (0.65 < (la + 1.0) / (lb + 1.0) < 1.55):
                continue
            d = _curve_dist(pa, _mirror(pb, cx))
            if best is None or d < best[0]:
                best = (d, j)
        if best is not None and best[0] < sym_tol * diag:
            j = best[1]
            pb = _resample(_points(strokes[j]))
            mp = _mirror(pb, cx)
            avg = _resample([
                [0.5 * (pa[k][0] + mp[k][0]), 0.5 * (pa[k][1] + mp[k][1])]
                for k in range(min(len(pa), len(mp)))
            ])
            _set_points(strokes[i], avg)
            _set_points(strokes[j], _mirror(avg, cx))
            strokes[i]["topology_syn"] = "seal_sym"
            strokes[j]["topology_syn"] = "seal_sym"
            used.add(i)
            used.add(j)
            sym_pairs += 1
    bow_count = 0
    arc_floor = float(prof.get("straight_bow_arc_floor", 1.06))
    for st in strokes:
        pts = _resample(_points(st))
        length = math.dist(pts[0], pts[-1]) if len(pts) >= 2 else 0.0
        if length > 0.18 * diag and _arc_ratio(pts) < arc_floor:
            mid = [0.5 * (pts[0][0] + pts[-1][0]), 0.5 * (pts[0][1] + pts[-1][1])]
            vx, vy = mid[0] - cx, mid[1] - cy
            dx, dy = (pts[-1][0] - pts[0][0]) / length, (pts[-1][1] - pts[0][1]) / length
            nx, ny = -dy, dx
            sign = 1.0 if (nx * vx + ny * vy) >= 0 else -1.0
            pts = _bow(pts, float(prof.get("straight_bow", 0.055)), sign=sign)
            bow_count += 1
        pts = _resample(_chaikin(pts, int(prof.get("smooth_iters", 2))))
        _set_points(st, pts)
    ws = sorted(float(s.get("width_mean_em", 62.0)) for s in strokes if isinstance(s.get("width_mean_em", 62.0), (int, float)))
    med = ws[len(ws) // 2] if ws else 62.0
    blend = float(prof.get("width_uniform_blend", 0.55))
    wscale = float(prof.get("width_scale", 0.94))
    for st in strokes:
        if isinstance(st.get("width_mean_em"), (int, float)):
            st["width_mean_em"] = round(((1.0 - blend) * float(st["width_mean_em"]) + blend * med) * wscale, 2)
    for k, st in enumerate(strokes):
        st["index"] = k + 1
    return {
        "strokes_added": 0,
        "strokes_merged": 0,
        "bow_strokes": bow_count,
        "sym_pairs": sym_pairs,
        "waved_strokes": 0,
    }


def _topo_clerical(strokes: list[dict[str, Any]], prof: dict[str, Any]) -> dict[str, Any]:
    x0, y0, x1, y1 = _bbox(strokes)
    width = max(1.0, x1 - x0)
    min_ratio = float(prof.get("wave_min_chord_ratio", 0.26))
    waved = 0
    for st in strokes:
        pts = _resample(_points(st))
        kind = str(st.get("kind") or "")
        length = math.dist(pts[0], pts[-1]) if len(pts) >= 2 else 0.0
        if kind in ("heng", "na", "wan") and length > min_ratio * width:
            amp_ratio = float(prof.get("na_amp" if kind == "na" else "heng_amp", 0.032))
            amp = amp_ratio * length
            dx = (pts[-1][0] - pts[0][0]) / max(1e-9, length)
            dy = (pts[-1][1] - pts[0][1]) / max(1e-9, length)
            nx, ny = -dy, dx
            extend = float(prof.get("tail_extend_ratio", 0.055)) * width
            flick = float(prof.get("tail_flick", 0.055)) * length
            new_pts = []
            for k, p in enumerate(pts):
                t = k / (len(pts) - 1)
                s = math.sin(math.pi * t) * amp
                tail = max(0.0, (t - 0.70) / 0.30)
                tail2 = max(0.0, (t - 0.82) / 0.18)
                new_pts.append([
                    p[0] + nx * s + dx * extend * tail2 ** 2,
                    p[1] + ny * s + dy * extend * tail2 ** 2 - flick * tail ** 2,
                ])
            pts = new_pts
            waved += 1
        pts = _resample(_chaikin(pts, int(prof.get("smooth_iters", 1))))
        _set_points(st, pts)
    for k, st in enumerate(strokes):
        st["index"] = k + 1
    return {
        "strokes_added": 0,
        "strokes_merged": 0,
        "bow_strokes": 0,
        "sym_pairs": 0,
        "waved_strokes": waved,
    }


def apply_script_topology_grammar(
    rec: dict[str, Any],
    *,
    profile: dict[str, Any] | None = None,
    force: bool = False,
    reapply: bool = False,
) -> dict[str, Any]:
    """Mutate ``rec['strokes']`` with script-specific topology synthesis.

    Observed/mixed rows without a canonical marker are left untouched unless
    ``force=True``.  Already-applied records are skipped unless ``reapply=True``.
    """
    if not isinstance(rec, dict):
        return rec
    script = str(rec.get("script") or "").strip().lower()
    if script not in SCRIPT_TOPOLOGY_PROFILES or script == "kai":
        return rec
    ev = rec.get("evidence") if isinstance(rec.get("evidence"), dict) else {}
    if not reapply and isinstance(ev.get("script_topology"), dict) and ev["script_topology"].get("applied"):
        return rec
    source = str(rec.get("source") or "").strip().lower()
    has_canonical = isinstance(ev.get("canonical_medians"), dict)
    if not force and source in ("observed", "mixed") and not has_canonical:
        return rec
    strokes = rec.get("strokes")
    if not isinstance(strokes, list) or len(strokes) < 1:
        return rec
    prof = script_topology_profile(script)
    if isinstance(profile, dict):
        for k, v in profile.items():
            if v is not None and k in prof:
                prof[k] = v
    mode = str(prof.get("mode", "none"))
    before_n = len(strokes)
    stats: dict[str, Any]
    if mode == "link":
        stats = _topo_running(strokes, prof)
    elif mode == "merge":
        stats = _topo_cursive(strokes, prof)
    elif mode == "wave":
        stats = _topo_clerical(strokes, prof)
    elif mode == "round":
        stats = _topo_seal(strokes, prof)
    else:
        return rec
    if not isinstance(rec.get("evidence"), dict):
        rec["evidence"] = {}
    rec["evidence"]["script_topology"] = {
        "applied": True,
        "script": script,
        "mode": mode,
        "stroke_count_before": before_n,
        "stroke_count_after": len(strokes),
        **stats,
    }
    return rec


def script_topology_reference_strokes(
    ch: str,
    script: str,
    *,
    stroke_stats: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return the canonical skeleton passed through this script's topology transform."""
    from mogu.stats.canonical_medians import canonical_skeleton_strokes

    base = canonical_skeleton_strokes(ch, stroke_stats, width_scale=0.46 if script == "shoujin" else 0.9)
    if not base:
        return []
    rec: dict[str, Any] = {
        "char": ch,
        "script": script,
        "source": "assembled",
        "strokes": copy.deepcopy(base),
        "layout": {},
        "evidence": {},
    }
    apply_script_topology_grammar(rec, profile=profile, force=True)
    return rec["strokes"]


@lru_cache(maxsize=16384)
def _cached_reference_strokes(ch: str, script: str) -> tuple[dict[str, Any], ...]:
    return tuple(script_topology_reference_strokes(ch, script))


def script_topology_reference_count(ch: str, script: str) -> int:
    """Cached stroke count of the script-topology canonical reference."""
    return len(_cached_reference_strokes(ch, script))


@lru_cache(maxsize=4096)
def _reference_edt(
    ch: str, script: str, size: int, width: float, normalize: bool, preserve_aspect: bool
):
    from scipy.ndimage import distance_transform_edt
    from mogu.stats.canonical_medians import (
        _normalize_polylines_to_grid,
        _rasterize_grid_strokes,
        _rasterize_strokes,
        _stroke_polylines,
    )

    ref = list(_cached_reference_strokes(ch, script))
    lines = _stroke_polylines(ref)
    if not lines:
        return None
    if normalize:
        margin = float(max(2.0, size * 0.065))
        lines = _normalize_polylines_to_grid(
            lines, size=size, margin=margin, preserve_aspect=preserve_aspect
        )
        if not lines:
            return None
        a = _rasterize_grid_strokes(lines, size=size, width=width)
    else:
        a = _rasterize_strokes(lines, size=size, width=width)
    if a is None or not a.any():
        return None
    return a, distance_transform_edt(~a).astype("float32")


def topology_reference_chamfer(
    ch: str,
    script: str,
    strokes: list[dict[str, Any]],
    *,
    stroke_stats: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
    size: int = 64,
    width: float = 3.0,
    normalize: bool = True,
    preserve_aspect: bool = False,
) -> float | None:
    """Chamfer distance from a candidate to the script-topology canonical reference.

    For Kai this is exactly the existing canonical-median distance.  For other
    scripts the reference is first passed through the topology synthesis above,
    so genuine Running/Cursive/Clerical/Seal shapes are no longer penalised for
    differing from Kai straight-stroke topology.
    """
    if str(script or "").strip().lower() == "kai":
        from mogu.stats.canonical_medians import canonical_chamfer_distance

        return canonical_chamfer_distance(
            ch, strokes, size=size, width=width, normalize=normalize, preserve_aspect=preserve_aspect
        )
    from scipy.ndimage import distance_transform_edt
    from mogu.stats.canonical_medians import (
        _normalize_polylines_to_grid,
        _rasterize_grid_strokes,
        _rasterize_strokes,
        _stroke_polylines,
    )

    cand_lines = _stroke_polylines(strokes)
    if not cand_lines:
        return None
    if stroke_stats is None and profile is None:
        cached = _reference_edt(
            ch, script, int(size), float(width), bool(normalize), bool(preserve_aspect)
        )
        if cached is None:
            return None
        a, da = cached
        if normalize:
            margin = float(max(2.0, size * 0.065))
            cand_lines = _normalize_polylines_to_grid(
                cand_lines, size=size, margin=margin, preserve_aspect=preserve_aspect
            )
            if not cand_lines:
                return None
            b = _rasterize_grid_strokes(cand_lines, size=size, width=width)
        else:
            b = _rasterize_strokes(cand_lines, size=size, width=width)
        if b is None or not b.any():
            return None
        db = distance_transform_edt(~b)
        return float(0.5 * (da[b].mean() + db[a].mean()))
    from mogu.stats.canonical_medians import chamfer_distance_to_strokes

    ref = script_topology_reference_strokes(ch, script, stroke_stats=stroke_stats, profile=profile)
    if not ref:
        return None
    return chamfer_distance_to_strokes(
        ref, strokes, size=size, width=width, normalize=normalize, preserve_aspect=preserve_aspect
    )


def compute_topology_stats(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Measure endpoint gaps and arc/chord excess over genuine observed L1 rows."""
    gaps: list[float] = []
    arcs: list[float] = []
    n_rows = 0
    for rec in records:
        if str(rec.get("source") or "") not in ("observed", "mixed"):
            continue
        strokes = rec.get("strokes") or []
        if not strokes or all(st.get("canonical_median") for st in strokes):
            continue
        pts_all = [_points(st) for st in strokes]
        xs = [p[0] for pts in pts_all for p in pts]
        ys = [p[1] for pts in pts_all for p in pts]
        if not xs:
            continue
        diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        if diag <= 1.0:
            continue
        n_rows += 1
        for pts in pts_all:
            if len(pts) >= 3:
                ratio = _arc_ratio(pts)
                if 1.0 <= ratio <= 3.0:
                    arcs.append(ratio)
        for i in range(len(pts_all) - 1):
            a, b = pts_all[i], pts_all[i + 1]
            if not a or not b:
                continue
            g, _ai, _bi = _endpoint_gap(a, b)
            gaps.append(g / diag)

    def _quantile(vals: list[float], q: float) -> float | None:
        if not vals:
            return None
        s = sorted(vals)
        idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
        return round(float(s[idx]), 4)

    return {
        "schema": "mogu-topology-stats/1",
        "n_observed_rows": n_rows,
        "endpoint_gap_median": _quantile(gaps, 0.5),
        "endpoint_gap_p75": _quantile(gaps, 0.75),
        "arc_median": _quantile(arcs, 0.5),
        "arc_p75": _quantile(arcs, 0.75),
    }