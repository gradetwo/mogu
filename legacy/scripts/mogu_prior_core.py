#!/usr/bin/env python3
"""
Mogu Multi-Channel Prior Fusion Core Engine (`scripts/mogu_prior_core.py`)

Unifies 6 orthogonal prior channels for high-precision Chinese calligraphic skeleton
extraction, topological verification, radical-aware stitching, and prior-guided refinement:
  Channel A: Canonical Stroke Geometry, Asymmetric Count & Writing-Direction Prior (MMH 9,574 chars)
  Channel B: Exact T/L/X Topological Contact & Separation Prior (Layer-0 10,200 chars + live contact graph)
  Channel C: Hierarchical IDS Radical-Boundary Prior (BabelStone Unicode 16.0, 97,680 chars)
  Channel D: Script-Calibrated Axial Tautness & Parallel Harmony Prior (Layer-1 bases & DNA)
  Channel E: Calligraphic Pressure-Envelope & Optical Gray-Value Prior (Layer-1 stroke atoms)
  Channel F: 6-Channel Quantitative Accuracy Evaluator (0-100 decomposed accuracy scorecard)
"""
import json, math, copy
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parent.parent
MMH_DEFAULT = Path("/working_dir/c_5909c37f92c7c998/artifacts/file_generation/ttl=63d/intermediate/shoujin_poc/data/graphics.txt")
IDS_PATH = REPO_ROOT / "registry/reference/babelstone_ids.txt"
CHASSIS_PATH = REPO_ROOT / "os/layer0/topology_chassis_10k.jsonl"
VARIANTS_PATH = REPO_ROOT / "os/layer0/calligraphic_variants.json"

# Script-calibrated prior strength & geometric corridors
SCRIPT_PRIORS = {
    "shoujin":  {"strict_count": True,  "tilt_range": (-10.5, 1.5), "hv_alpha": 0.90, "diag_alpha": 0.80, "topo_thresh": 0.140, "density_cap": 0.42, "base_r": (10.0, 26.0)},
    "kai":      {"strict_count": True,  "tilt_range": (-7.5,  2.5), "hv_alpha": 0.90, "diag_alpha": 0.80, "topo_thresh": 0.145, "density_cap": 0.44, "base_r": (12.0, 32.0)},
    "clerical": {"strict_count": True,  "tilt_range": (-4.5,  4.5), "hv_alpha": 0.86, "diag_alpha": 0.76, "topo_thresh": 0.150, "density_cap": 0.46, "base_r": (14.0, 34.0)},
    "seal":     {"strict_count": False, "tilt_range": (-6.0,  6.0), "hv_alpha": 0.76, "diag_alpha": 0.65, "topo_thresh": 0.240, "density_cap": 0.46, "base_r": (12.0, 30.0)},
    "running":  {"strict_count": False, "tilt_range": (-14.0, 4.0), "hv_alpha": 0.58, "diag_alpha": 0.45, "topo_thresh": 0.220, "density_cap": 0.46, "base_r": (12.0, 34.0)},
    "cursive":  {"strict_count": False, "tilt_range": (-18.0, 8.0), "hv_alpha": 0.30, "diag_alpha": 0.22, "topo_thresh": 0.300, "density_cap": 0.46, "base_r": (12.0, 34.0)},
}


def infer_script_from_filename(fname: str) -> str:
    fn = fname.lower()
    if "shoujin" in fn:
        return "shoujin"
    if "kai" in fn or "jiuchenggong" in fn:
        return "kai"
    if "clerical" in fn or "caoquan" in fn or "yiying" in fn or "zzq" in fn or "zhaozhiqian" in fn:
        return "clerical"
    if "seal" in fn or "shiguwen" in fn or "lezhilun" in fn:
        return "seal"
    if "running" in fn or "hanshi" in fn or "chibi" in fn or "kuaixue" in fn:
        return "running"
    if "cursive" in fn or "shupu" in fn:
        return "cursive"
    return "kai"


class MultiPriorBank:
    """Lazy-loaded multi-channel prior bank combining MMH, Layer-0 chassis, and BabelStone IDS."""

    def __init__(self, mmh_path: Path = MMH_DEFAULT, ids_path: Path = IDS_PATH, chassis_path: Path = CHASSIS_PATH):
        self.mmh = {}
        self.ids = {}
        self.chassis = {}
        self._load_mmh(mmh_path)
        self._load_ids(ids_path)
        self._load_chassis(chassis_path)

    def _load_mmh(self, path: Path):
        if not path.exists():
            return
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                ch = obj.get("character")
                meds = obj.get("medians", [])
                if not ch or not meds:
                    continue
                strokes_xy, xs, ys = [], [], []
                for m in meds:
                    pts = [(float(p[0]), 900.0 - float(p[1])) for p in m]
                    if len(pts) < 2:
                        continue
                    strokes_xy.append(pts)
                    for x, y in pts:
                        xs.append(x)
                        ys.append(y)
                if not xs:
                    continue
                minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
                w, h = max(maxx - minx, 1.0), max(maxy - miny, 1.0)
                norm = [[((x - minx) / w, (y - miny) / h) for x, y in st] for st in strokes_xy]
                self.mmh[ch] = {"strokes": norm, "w": w, "h": h, "count": len(norm)}

    def _load_ids(self, path: Path):
        if not path.exists():
            return
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3:
                    ch = parts[1]
                    seq = parts[2].lstrip("^").split("$")[0]
                    self.ids[ch] = seq

    def _load_chassis(self, path: Path):
        if not path.exists():
            return
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                ch = row.get("char")
                if ch:
                    self.chassis[ch] = row

    def get_radical_split_axis(self, ch: str):
        """Return primary IDS structural operator ('⿰' left-right, '⿱' top-bottom, etc.) for cross-radical guard."""
        row = self.chassis.get(ch)
        if row and row.get("structure_op"):
            return row["structure_op"]
        seq = self.ids.get(ch, "")
        if seq and seq[0] in ("⿰", "⿱", "⿲", "⿳", "⿴", "⿵", "⿶", "⿷", "⿸", "⿹", "⿺"):
            return seq[0]
        return "single"

    def compute_canonical_contacts(self, ch: str):
        """Compute exact T/L/X contact pairs directly from canonical MMH geometry (fixes missing contacts like 王)."""
        ce = self.mmh.get(ch)
        if not ce or len(ce["strokes"]) < 2:
            return []
        sts = [resample_xy(st, 16) for st in ce["strokes"]]
        contacts = []
        for i in range(len(sts)):
            for j in range(i + 1, len(sts)):
                dmat = np.linalg.norm(sts[i][:, None, :] - sts[j][None, :, :], axis=-1)
                min_d = float(dmat.min())
                if min_d < 0.065:
                    # Classify endpoint contact vs interior X-crossing
                    ep_i = min(float(dmat[0].min()), float(dmat[-1].min()))
                    ep_j = min(float(dmat[:, 0].min()), float(dmat[:, -1].min()))
                    if ep_i < 0.065 and ep_j < 0.065:
                        rel = "L_corner"
                    elif ep_i < 0.065 or ep_j < 0.065:
                        rel = "T_junction"
                    else:
                        rel = "X_crossing"
                    contacts.append((i, j, rel))
        return contacts


def resample_xy(pts, k=16):
    arr = np.array(pts, dtype=float)
    if len(arr) == 1:
        return np.repeat(arr, k, axis=0)
    diffs = np.diff(arr, axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    tot = cum[-1]
    if tot < 1e-6:
        return np.repeat(arr[:1], k, axis=0)
    ts = np.linspace(0.0, tot, k)
    return np.stack([np.interp(ts, cum, arr[:, 0]), np.interp(ts, cum, arr[:, 1])], axis=1)


def stroke_chamfer_norm(A, B, span):
    d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1) / max(span, 1.0)
    return float(0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean()))


def max_perp_ratio(pts):
    chord = float(np.linalg.norm(pts[-1] - pts[0]))
    if chord < 1e-6:
        return 0.0
    u = (pts[-1] - pts[0]) / chord
    n = np.array([-u[1], u[0]])
    return float(np.abs(np.dot(pts - pts[0], n)).max()) / chord


def split_arm_indices(prof, angle_thresh=42.0):
    n = len(prof)
    if n < 4:
        return [(0, n - 1)]
    corners = [0]
    for i in range(1, n - 1):
        p0 = prof[max(0, i - 2)]
        p1 = prof[i]
        p2 = prof[min(n - 1, i + 2)]
        v1 = (p1["x"] - p0["x"], p1["y"] - p0["y"])
        v2 = (p2["x"] - p1["x"], p2["y"] - p1["y"])
        n1, n2 = math.hypot(*v1), math.hypot(*v2)
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))))
        if ang >= angle_thresh and (i - corners[-1] >= 3):
            corners.append(i)
    corners.append(n - 1)
    return [(corners[k], corners[k + 1]) for k in range(len(corners) - 1) if corners[k + 1] - corners[k] >= 2]


def robust_frame(g, ce=None, script="kai"):
    xs, ys = [], []
    for st in g.get("strokes", []):
        for p in st.get("profile", []):
            xs.append(p["x"])
            ys.append(p["y"])
    if not xs:
        return 140.0, 140.0, 720.0, 720.0
    x0 = max(65.0, float(np.percentile(xs, 2)))
    x1 = min(935.0, float(np.percentile(xs, 98)))
    y0 = max(65.0, float(np.percentile(ys, 2)))
    y1 = min(935.0, float(np.percentile(ys, 98)))
    gw, gh = max(240.0, x1 - x0), max(240.0, y1 - y0)
    if ce is not None:
        can_ar = ce["w"] / max(ce["h"], 1.0)
        target_ar = min(1.55, can_ar * 1.12) if script == "clerical" else can_ar
        our_ar = gw / gh
        if our_ar > target_ar * 1.65 or our_ar < target_ar / 1.65:
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            span = max(gw, gh)
            if target_ar >= 1.0:
                gw, gh = span, span / target_ar
            else:
                gh, gw = span, span * target_ar
            x0, y0 = max(65.0, cx - 0.5 * gw), max(65.0, cy - 0.5 * gh)
    return x0, y0, gw, gh


def map_canonical_strokes(ce, gx0, gy0, gw, gh, script):
    tilt_deg = {"shoujin": -5.5, "kai": -3.0, "clerical": 0.0}.get(script, -3.5)
    tilt_rad = math.radians(tilt_deg)
    mapped = []
    for st in ce["strokes"]:
        pts = [(gx0 + u * gw, gy0 + v * gh) for u, v in st]
        dx, dy = pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]
        chord = math.hypot(dx, dy)
        arc = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
        if chord > 1e-6 and arc / chord < 1.15 and abs(math.degrees(math.atan2(dy, dx))) <= 22.0 and abs(tilt_rad) > 1e-4:
            mx = 0.5 * (pts[0][0] + pts[-1][0])
            pts = [(x, y + (x - mx) * math.tan(tilt_rad)) for x, y in pts]
        mapped.append(pts)
    return mapped


def is_reversed_direction(dx: float, dy: float) -> bool:
    """True only for physically reversed strokes: R->L horizontal (not downward-left 平撇) or B->T vertical."""
    chord = math.hypot(dx, dy)
    if chord < 50.0:
        return False
    ang = math.degrees(math.atan2(dy, dx))
    if ang < -155.0:
        return True
    if ang > 168.0 and dy < 0.16 * chord:
        return True
    if -115.0 < ang < -65.0:
        return True
    return False


def evaluate_glyph_accuracy(g, script: str, bank: MultiPriorBank) -> dict:
    """
    6-Channel Quantitative Accuracy Evaluator (0-100 decomposed scorecard).
    Returns exact sub-scores and actionable defect flags for prior-guided optimization.
    """
    sp = SCRIPT_PRIORS.get(script, SCRIPT_PRIORS["kai"])
    sts = g.get("strokes", [])
    ch = g.get("char", "")
    ce = bank.mmh.get(ch) if (len(ch) == 1 and 0x4E00 <= ord(ch) <= 0x9FFF) else None

    if not sts:
        return {"overall": 0.0, "topo": 0.0, "count_order": 0.0, "direction": 0.0, "tautness": 0.0, "junction": 0.0, "optical": 0.0, "flags": ["empty"]}

    flags = []
    # 1. Optical score (centering, density, bloated r, width harmony)
    xs, ys, rs = [], [], []
    ink_area = 0.0
    st_rmeds = []
    bloated = 0
    for st in sts:
        pr = st.get("profile", [])
        if len(pr) < 2:
            continue
        arc = 0.0
        for i, p in enumerate(pr):
            r = float(p.get("r", 14.0))
            xs.extend([p["x"] - r * 0.6, p["x"] + r * 0.6])
            ys.extend([p["y"] - r * 0.6, p["y"] + r * 0.6])
            rs.append(r)
            if r > 44.0:
                bloated += 1
            if i > 0:
                ds = math.hypot(p["x"] - pr[i - 1]["x"], p["y"] - pr[i - 1]["y"])
                arc += ds
                ink_area += ds * (r + float(pr[i - 1].get("r", 14.0)))
        if arc >= 50.0:
            st_rmeds.append(float(np.median([float(p.get("r", 14.0)) for p in pr])))

    w = max(1.0, max(xs) - min(xs))
    h = max(1.0, max(ys) - min(ys))
    cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
    center_err = math.hypot(cx - 500.0, cy - 500.0)
    density = ink_area / (w * h)
    opt_pen = 0.0
    if center_err > 55.0:
        opt_pen += min(25.0, (center_err - 55.0) * 0.25)
        flags.append("off_center")
    if density > sp["density_cap"] + 0.08:
        opt_pen += min(25.0, (density - sp["density_cap"] - 0.08) * 120.0)
        flags.append("high_density")
    if bloated > 0:
        opt_pen += min(30.0, bloated * 3.0)
        flags.append("bloated_r")
    if len(st_rmeds) >= 2:
        gm = float(np.median(st_rmeds))
        w_out = sum(1 for r in st_rmeds if r > gm * 1.80 or r < gm * 0.45)
        if w_out > 0:
            opt_pen += min(20.0, w_out * 7.0)
            flags.append("width_imbalance")
    optical_score = max(0.0, 100.0 - opt_pen)

    # 2. Tautness & Writing Direction score (intrinsic + canonical)
    hv_rms_list = []
    dir_bad = 0
    for st in sts:
        pr = st.get("profile", [])
        if len(pr) < 3:
            continue
        dx, dy = pr[-1]["x"] - pr[0]["x"], pr[-1]["y"] - pr[0]["y"]
        chord = math.hypot(dx, dy)
        if is_reversed_direction(dx, dy):
            dir_bad += 1
        for i0, i1 in split_arm_indices(pr):
            p0, p1 = pr[i0], pr[i1]
            adx, ady = p1["x"] - p0["x"], p1["y"] - p0["y"]
            ach = math.hypot(adx, ady)
            if ach < 42.0:
                continue
            aang = abs(math.degrees(math.atan2(ady, adx)))
            if aang <= 22.0 or aang >= 158.0 or (68.0 <= aang <= 112.0):
                ux, uy = adx / ach, ady / ach
                nx, ny = -uy, ux
                ts = np.array([((pr[k]["x"] - p0["x"]) * ux + (pr[k]["y"] - p0["y"]) * uy) / ach for k in range(i0, i1 + 1)])
                ds = np.array([((pr[k]["x"] - p0["x"]) * nx + (pr[k]["y"] - p0["y"]) * ny) for k in range(i0, i1 + 1)])
                basis = 4.0 * ts * (1.0 - ts)
                den = float(np.dot(basis, basis))
                a = float(np.dot(basis, ds) / den) if den > 1e-6 else 0.0
                rms = float(np.sqrt(np.mean((ds - a * basis) ** 2)))
                hv_rms_list.append(rms)

    mean_hv_rms = float(np.mean(hv_rms_list)) if hv_rms_list else 0.0
    tautness_score = max(0.0, 100.0 - max(0.0, mean_hv_rms - 1.0) * 14.0)
    if mean_hv_rms > 3.2:
        flags.append("wavy_hv")
    direction_score = max(0.0, 100.0 - dir_bad * 22.0)
    if dir_bad > 0:
        flags.append("dir_reversed")

    # 3. Canonical Topology, Count/Order & T/L/X Junction scores (when canonical prior exists)
    if ce is not None:
        gx0, gy0, gw, gh = robust_frame(g, ce, script)
        span = max(gw, gh, 1.0)
        mcan = map_canonical_strokes(ce, gx0, gy0, gw, gh, script)
        our_res = [resample_xy([(p["x"], p["y"]) for p in st["profile"]], 16) for st in sts if len(st.get("profile", [])) >= 2]
        can_res = [resample_xy(pts, 16) for pts in mcan]

        if our_res and can_res:
            C = np.zeros((len(our_res), len(can_res)))
            for i in range(len(our_res)):
                for j in range(len(can_res)):
                    C[i, j] = stroke_chamfer_norm(our_res[i], can_res[j], span)
            ri, ci = linear_sum_assignment(C)
            mean_e = float(C[ri, ci].mean())
            max_e = float(C[ri, ci].max())
            # Whole glyph coverage
            P_our, P_can = np.vstack(our_res), np.vstack(can_res)
            dmat = np.linalg.norm(P_our[:, None, :] - P_can[None, :, :], axis=-1) / span
            miss_frac = float((dmat.min(axis=0) > 0.14).mean())
            topo_pen = max(0.0, (mean_e - 0.045) * 320.0) + max(0.0, (miss_frac - 0.05) * 140.0)
            topo_score = max(0.0, 100.0 - topo_pen)
            if mean_e > sp["topo_thresh"] or miss_frac > 0.16:
                flags.append("topo_drift")

            # Asymmetric stroke count + order monotonicity
            n_our, n_can = len(our_res), len(can_res)
            co_pen = 0.0
            if n_our > n_can:
                co_pen += (n_our - n_can) * (18.0 if sp["strict_count"] else 7.0)
                flags.append("excess_strokes")
            elif n_our < n_can:
                co_pen += (n_can - n_our) * (8.0 if sp["strict_count"] else 2.5)
                if sp["strict_count"] and (n_can - n_our) >= 2:
                    flags.append("missing_strokes")
            # Check stroke order inversions among matched pairs
            matched_order = [int(c) for _, c in sorted(zip(ri, ci), key=lambda x: x[0])]
            invs = sum(1 for a_i in range(len(matched_order)) for b_i in range(a_i + 1, len(matched_order)) if matched_order[a_i] > matched_order[b_i])
            max_invs = max(1, len(matched_order) * (len(matched_order) - 1) // 2)
            inv_rate = invs / max_invs
            co_pen += inv_rate * (28.0 if sp["strict_count"] else 12.0)
            if inv_rate > 0.25 and sp["strict_count"]:
                flags.append("order_scrambled")
            count_order_score = max(0.0, 100.0 - co_pen)

            # T/L/X Junction satisfaction rate
            can_to_our = {int(c): int(r) for r, c in zip(ri, ci)}
            contacts = bank.compute_canonical_contacts(ch)
            if contacts:
                sat = 0
                checked_c = 0
                for c1, c2, rel in contacts:
                    if c1 in can_to_our and c2 in can_to_our:
                        checked_c += 1
                        A, B = our_res[can_to_our[c1]], our_res[can_to_our[c2]]
                        md = float(np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1).min()) / span
                        if md < 0.085:
                            sat += 1
                junction_score = (100.0 * sat / checked_c) if checked_c > 0 else 100.0
                if checked_c >= 2 and junction_score < 70.0:
                    flags.append("broken_junctions")
            else:
                junction_score = 100.0
        else:
            topo_score = count_order_score = junction_score = 50.0
    else:
        # No canonical MMH prior (e.g. Shupu cursive placeholders or rare seal variants): score intrinsic channels
        topo_score = count_order_score = junction_score = None

    if topo_score is not None:
        overall = (
            0.28 * topo_score
            + 0.18 * count_order_score
            + 0.14 * direction_score
            + 0.14 * tautness_score
            + 0.12 * junction_score
            + 0.14 * optical_score
        )
    else:
        overall = 0.35 * direction_score + 0.30 * tautness_score + 0.35 * optical_score

    return {
        "overall": round(overall, 2),
        "topo": round(topo_score, 2) if topo_score is not None else None,
        "count_order": round(count_order_score, 2) if count_order_score is not None else None,
        "direction": round(direction_score, 2),
        "tautness": round(tautness_score, 2),
        "junction": round(junction_score, 2) if junction_score is not None else None,
        "optical": round(optical_score, 2),
        "flags": flags,
    }


def benchmark_all_corpora(corpus_dir: Path = REPO_ROOT / "corpus"):
    bank = MultiPriorBank()
    summary = {}
    tot_scores = []
    flag_counts = {}
    for p in sorted(corpus_dir.glob("*.jsonl")):
        script = infer_script_from_filename(p.name)
        glyphs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        evs = [evaluate_glyph_accuracy(g, script, bank) for g in glyphs]
        for ev in evs:
            tot_scores.append(ev["overall"])
            for fl in ev["flags"]:
                flag_counts[fl] = flag_counts.get(fl, 0) + 1
        avg = lambda k: round(float(np.mean([e[k] for e in evs if e[k] is not None])), 2) if any(e[k] is not None for e in evs) else None
        summary[p.name] = {
            "script": script,
            "n": len(glyphs),
            "overall": avg("overall"),
            "topo": avg("topo"),
            "count_order": avg("count_order"),
            "direction": avg("direction"),
            "tautness": avg("tautness"),
            "junction": avg("junction"),
            "optical": avg("optical"),
            "below_80": sum(1 for e in evs if e["overall"] < 80.0),
        }
    return {
        "total_glyphs": len(tot_scores),
        "global_mean": round(float(np.mean(tot_scores)), 2),
        "global_below_80": sum(1 for s in tot_scores if s < 80.0),
        "flag_counts": dict(sorted(flag_counts.items(), key=lambda x: -x[1])),
        "by_corpus": summary,
    }


if __name__ == "__main__":
    res = benchmark_all_corpora()
    print(f"=== MOGU 6-CHANNEL MULTI-PRIOR ACCURACY BENCHMARK ({res['total_glyphs']} glyphs) ===")
    print(f"Global Mean Accuracy: {res['global_mean']:.2f}/100 | Below 80: {res['global_below_80']} glyphs")
    print("Top Defect Flags:", res["flag_counts"])
    print("\nPer-Corpus Breakdown:")
    for fn, row in res["by_corpus"].items():
        print(
            f"  {fn:36s} [{row['script']:8s}] n={row['n']:4d} | ALL={row['overall']:5.1f} "
            f"topo={str(row['topo']):>5s} cnt/ord={str(row['count_order']):>5s} dir={row['direction']:5.1f} "
            f"taut={row['tautness']:5.1f} junc={str(row['junction']):>5s} opt={row['optical']:5.1f} (<80: {row['below_80']})"
        )
