#!/usr/bin/env python3
"""
Mogu Multi-Channel Prior-Guided Optimizer (`scripts/mogu_prior_optimizer.py`)

Applies the 6-channel unified prior fusion model (`mogu_prior_core.py`) across all Mogu corpora:
  Stage 1: Writing-Direction Prior (universal L->R / T->B + canonical direction alignment)
  Stage 2: IDS Radical-Aware Fragment Merging & Asymmetric Stroke-Count/Order Constraint
  Stage 3: Anisotropic Topology Rescue (strict regular scripts only; preserves Running/Seal/Cursive flow)
  Stage 4: Exact T/L/X Junction Contact Sealing (via canonical contact graph)
  Stage 5: Unified Axial Tautness (横平竖直 zero-inflection arch) & Diagonal Monotonic Smoothing
  Stage 6: Optical Framing, Width Harmony, Gray-Value Equalization & Zero-Drift Bezier Sync
"""
import json, math, copy, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import mogu_prior_core as core


def reverse_profile(prof):
    prof = list(reversed(prof))
    for p in prof:
        if "r_left" in p and "r_right" in p:
            p["r_left"], p["r_right"] = p["r_right"], p["r_left"]
    return prof


def sync_stroke_metadata(st, idx):
    st["stroke_index"] = idx
    prof = st.get("profile", [])
    n = len(prof)
    if n < 2:
        return
    cum = [0.0]
    for i in range(1, n):
        cum.append(cum[-1] + math.hypot(prof[i]["x"] - prof[i - 1]["x"], prof[i]["y"] - prof[i - 1]["y"]))
    tot = cum[-1]
    for i in range(n):
        prof[i]["s"] = round(cum[i] / tot, 5) if tot > 1e-6 else round(i / max(1, n - 1), 5)
        r = float(prof[i].get("r", 14.0))
        if "r_left" not in prof[i]:
            prof[i]["r_left"] = round(r, 3)
        if "r_right" not in prof[i]:
            prof[i]["r_right"] = round(r, 3)
        if "pressure" not in prof[i]:
            prof[i]["pressure"] = round(min(1.0, r / 36.0), 3)

    # Zero-drift bezier_nodes anchored at exact start, corners (>=42 deg), and exact end
    arms = core.split_arm_indices(prof, angle_thresh=42.0)
    anchors = [0] + [i1 for (_, i1) in arms]
    if anchors[-1] != n - 1:
        anchors.append(n - 1)
    nodes = []
    for k, ai in enumerate(anchors):
        node = {"p": [round(prof[ai]["x"], 2), round(prof[ai]["y"], 2)]}
        if k > 0:
            pi = anchors[k - 1]
            mi = max(pi, min(ai, int(round(pi + 0.67 * (ai - pi)))))
            node["c_in"] = [round(prof[mi]["x"], 2), round(prof[mi]["y"], 2)]
        if k < len(anchors) - 1:
            ni = anchors[k + 1]
            mi = max(ai, min(ni, int(round(ai + 0.33 * (ni - ai)))))
            node["c_out"] = [round(prof[mi]["x"], 2), round(prof[mi]["y"], 2)]
        nodes.append(node)
    st["bezier_nodes"] = nodes

    # Classify stroke_type cleanly
    dx, dy = prof[-1]["x"] - prof[0]["x"], prof[-1]["y"] - prof[0]["y"]
    chord = math.hypot(dx, dy)
    if chord < 1e-6:
        st["stroke_type"] = "dian"
    else:
        ang = math.degrees(math.atan2(dy, dx))
        if tot / chord > 1.25:
            st["stroke_type"] = "zhe_gou"
        elif abs(ang) <= 22.0:
            st["stroke_type"] = "heng"
        elif 68.0 <= ang <= 112.0:
            st["stroke_type"] = "shu"
        elif 112.0 < ang <= 165.0:
            st["stroke_type"] = "pie"
        elif 22.0 < ang < 68.0:
            st["stroke_type"] = "na"
        elif -65.0 <= ang < -22.0:
            st["stroke_type"] = "ti"
        else:
            st["stroke_type"] = "heng"


def build_calligraphic_profile(pts_xy, base_r, script):
    lo_r, hi_r = core.SCRIPT_PRIORS.get(script, core.SCRIPT_PRIORS["kai"])["base_r"]
    r_mid = max(lo_r, min(hi_r, base_r))
    arr = np.array(pts_xy, dtype=float)
    arc = float(np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1])).sum())
    n_pts = max(14, min(36, int(round(arc / 18.0)) + 6))
    res = core.resample_xy(pts_xy, n_pts)
    dx, dy = res[-1, 0] - res[0, 0], res[-1, 1] - res[0, 1]
    chord = math.hypot(dx, dy)
    ang = math.degrees(math.atan2(dy, dx)) if chord > 1e-6 else 0.0
    if chord > 1e-6 and arc / chord > 1.25:
        st_type = "zhe_gou"
    elif abs(ang) <= 22.0:
        st_type = "heng"
    elif 68.0 <= ang <= 112.0:
        st_type = "shu"
    elif 112.0 < ang <= 165.0:
        st_type = "pie"
    elif 22.0 < ang < 68.0:
        st_type = "na"
    else:
        st_type = "dian"

    prof = []
    for i in range(n_pts):
        s = i / max(1, n_pts - 1)
        if st_type == "heng":
            if script == "clerical":
                env = 1.12 * math.exp(-((s - 0.08) / 0.14) ** 2) + 0.78 + 0.34 * math.exp(-((s - 0.88) / 0.14) ** 2)
                if s > 0.94:
                    env *= 0.68
            elif script == "shoujin":
                env = 1.02 * math.exp(-((s - 0.05) / 0.10) ** 2) + 0.68 + 0.42 * math.exp(-((s - 0.92) / 0.10) ** 2)
            else:
                env = 1.04 * math.exp(-((s - 0.06) / 0.12) ** 2) + 0.80 + 0.34 * math.exp(-((s - 0.92) / 0.12) ** 2)
        elif st_type == "shu":
            env = 1.12 * math.exp(-((s - 0.06) / 0.12) ** 2) + 0.82
            if s > 0.85:
                env *= max(0.32, 1.0 - (s - 0.85) / 0.18)
        elif st_type == "pie":
            env = 1.10 * (1.0 - 0.70 * (s ** 1.35))
        elif st_type == "na":
            env = 0.55 + 0.72 * math.exp(-((s - 0.76) / 0.24) ** 2)
            if s > 0.86:
                env *= max(0.32, 1.0 - (s - 0.86) / 0.16)
        else:
            env = 0.86 + 0.22 * math.exp(-((s - 0.08) / 0.12) ** 2)
            if s > 0.90:
                env *= max(0.35, 1.0 - (s - 0.90) / 0.14)
        r = round(max(4.5, min(38.0, r_mid * env)), 3)
        prof.append({
            "s": round(s, 5),
            "x": round(float(res[i, 0]), 2),
            "y": round(float(res[i, 1]), 2),
            "r": r,
            "r_left": round(r * 1.04, 3),
            "r_right": round(r * 0.96, 3),
            "pressure": round(min(1.0, r / 36.0), 3),
        })
    return st_type, prof


def stage1_direction_prior(g, mcan=None, span=700.0):
    """Enforce universal human writing direction (L->R, T->B) + canonical direction alignment."""
    sts = g.get("strokes", [])
    fixed = 0
    for st in sts:
        pr = st.get("profile", [])
        if len(pr) < 3:
            continue
        dx, dy = pr[-1]["x"] - pr[0]["x"], pr[-1]["y"] - pr[0]["y"]
        chord = math.hypot(dx, dy)
        if core.is_reversed_direction(dx, dy):
            st["profile"] = reverse_profile(pr)
            fixed += 1
    if mcan and sts:
        our_res = [core.resample_xy([(p["x"], p["y"]) for p in st["profile"]], 12) for st in sts if len(st.get("profile", [])) >= 2]
        can_res = [core.resample_xy(pts, 12) for pts in mcan]
        if len(our_res) == len(sts):
            C = np.zeros((len(our_res), len(can_res)))
            for i in range(len(our_res)):
                for j in range(len(can_res)):
                    C[i, j] = core.stroke_chamfer_norm(our_res[i], can_res[j], span)
            ri, ci = linear_sum_assignment(C)
            for i, j in zip(ri, ci):
                if C[i, j] < 0.18:
                    v_our = our_res[i][-1] - our_res[i][0]
                    v_can = can_res[j][-1] - can_res[j][0]
                    no, nc = float(np.linalg.norm(v_our)), float(np.linalg.norm(v_can))
                    if no > 25.0 and nc > 25.0 and float(np.dot(v_our, v_can) / (no * nc)) < -0.40:
                        if not core.is_reversed_direction(-float(v_our[0]), -float(v_our[1])):
                            sts[int(i)]["profile"] = reverse_profile(sts[int(i)]["profile"])
                            fixed += 1
    return fixed


def stage2_radical_aware_merge_and_order(g, script, mcan, span):
    """
    Merge excess broken fragments ONLY within the same canonical stroke (preventing cross-radical
    false bridges!) and enforce canonical stroke order.
    """
    sp = core.SCRIPT_PRIORS.get(script, core.SCRIPT_PRIORS["kai"])
    sts = g.get("strokes", [])
    if not sts or not mcan:
        return 0
    n_can = len(mcan)
    can_res = [core.resample_xy(pts, 16) for pts in mcan]

    merged_cnt = 0
    # 1. Assign every stroke to its nearest canonical stroke; if multiple fragments map to the SAME
    #    canonical stroke and n_our > n_can, chain them in canonical projection order!
    if len(sts) > n_can:
        groups = {j: [] for j in range(n_can)}
        for i, st in enumerate(sts):
            pr = st.get("profile", [])
            if len(pr) < 2:
                continue
            pts = core.resample_xy([(p["x"], p["y"]) for p in pr], 12)
            dists = [core.stroke_chamfer_norm(pts, can_res[j], span) for j in range(n_can)]
            best_j = int(np.argmin(dists))
            groups[best_j].append((i, st, dists[best_j]))

        new_sts = []
        for j in range(n_can):
            grp = groups[j]
            if not grp:
                continue
            if len(grp) == 1:
                new_sts.append(grp[0][1])
            else:
                # Chain fragments along canonical stroke j direction (drop tiny noise fragments if too far)
                c_vec = can_res[j][-1] - can_res[j][0]
                c_norm = max(float(np.linalg.norm(c_vec)), 1.0)
                c_u = c_vec / c_norm

                def proj_mid(st_obj):
                    pr = st_obj["profile"]
                    m = pr[len(pr) // 2]
                    return float(np.dot(np.array([m["x"], m["y"]]) - can_res[j][0], c_u))

                # Keep fragments reasonably close to canonical stroke j
                valid = [x for x in grp if x[2] < 0.28] or [min(grp, key=lambda x: x[2])]
                valid.sort(key=lambda x: proj_mid(x[1]))
                base_st = copy.deepcopy(valid[0][1])
                merged_prof = list(base_st["profile"])
                for _, frag_st, _ in valid[1:]:
                    fpr = frag_st["profile"]
                    # Connect nearest end smoothly if within reasonable gap (< 160px)
                    d_hh = math.hypot(merged_prof[-1]["x"] - fpr[0]["x"], merged_prof[-1]["y"] - fpr[0]["y"])
                    d_ht = math.hypot(merged_prof[-1]["x"] - fpr[-1]["x"], merged_prof[-1]["y"] - fpr[-1]["y"])
                    if d_ht < d_hh:
                        fpr = reverse_profile(fpr)
                        d_gap = d_ht
                    else:
                        d_gap = d_hh
                    if d_gap < 170.0:
                        merged_prof.extend(fpr)
                        merged_cnt += 1
                    elif not sp["strict_count"]:
                        new_sts.append(frag_st)
                base_st["profile"] = merged_prof
                new_sts.append(base_st)
        if new_sts:
            g["strokes"] = new_sts

    # 2. Canonical stroke-order sort via Hungarian matching
    sts = g.get("strokes", [])
    if len(sts) >= 2:
        our_res = [core.resample_xy([(p["x"], p["y"]) for p in st["profile"]], 14) for st in sts]
        C = np.zeros((len(our_res), n_can))
        for i in range(len(our_res)):
            for j in range(n_can):
                C[i, j] = core.stroke_chamfer_norm(our_res[i], can_res[j], span)
        ri, ci = linear_sum_assignment(C)
        order_map = {int(r): int(c) for r, c in zip(ri, ci)}
        ordered = sorted(enumerate(sts), key=lambda kv: order_map.get(kv[0], 999 + kv[0]))
        g["strokes"] = [st for _, st in ordered]
    return merged_cnt


def stage3_topology_rescue(g, script, mcan, gw, gh, span):
    """Surgical anisotropic topology rescue for strict regular scripts (shoujin, kai, clerical)."""
    sp = core.SCRIPT_PRIORS.get(script, core.SCRIPT_PRIORS["kai"])
    if not sp["strict_count"] or not mcan:
        return 0
    sts = g.get("strokes", [])
    if not sts:
        return 0
    all_rs = [float(p.get("r", 16.0)) for st in sts for p in st.get("profile", []) if 4.0 <= float(p.get("r", 16.0)) <= 40.0]
    base_r = float(np.median(all_rs)) if all_rs else 18.0

    our_res = [core.resample_xy([(p["x"], p["y"]) for p in st["profile"]], 16) for st in sts]
    can_res = [core.resample_xy(pts, 16) for pts in mcan]
    P_our, P_can = np.vstack(our_res), np.vstack(can_res)
    dmat = np.linalg.norm(P_our[:, None, :] - P_can[None, :, :], axis=-1) / span
    miss_frac = float((dmat.min(axis=0) > 0.14).mean())

    C = np.zeros((len(our_res), len(can_res)))
    for i in range(len(our_res)):
        for j in range(len(can_res)):
            C[i, j] = core.stroke_chamfer_norm(our_res[i], can_res[j], span)
    ri, ci = linear_sum_assignment(C)
    pair_map = {int(r): (int(c), float(C[r, c])) for r, c in zip(ri, ci)}
    matched_can = set(int(c) for c in ci)

    def is_corrupt(A, B, err):
        if err > sp["topo_thresh"]:
            return True
        ds = math.hypot((A[0, 0] - B[0, 0]) / max(gw, 1.0), (A[0, 1] - B[0, 1]) / max(gh, 1.0))
        de = math.hypot((A[-1, 0] - B[-1, 0]) / max(gw, 1.0), (A[-1, 1] - B[-1, 1]) / max(gh, 1.0))
        if max(ds, de) > 0.22:
            return True
        can_ch = float(np.linalg.norm(B[-1] - B[0]))
        can_arc = float(np.hypot(np.diff(B[:, 0]), np.diff(B[:, 1])).sum())
        our_ch = float(np.linalg.norm(A[-1] - A[0]))
        if can_ch > 0.14 * span and (can_arc / max(can_ch, 1e-6)) < 1.14 and core.max_perp_ratio(B) < 0.09:
            if our_ch < 0.65 * can_ch or core.max_perp_ratio(A) > 0.125:
                return True
        return False

    rescued = 0
    bad_cnt = sum(1 for r, (c, e) in pair_map.items() if is_corrupt(our_res[r], can_res[c], e))
    if miss_frac > 0.22 or bad_cnt / max(1, len(can_res)) >= 0.45:
        new_sts = []
        for j, c_pts in enumerate(mcan):
            kept = None
            for r, (c, e) in pair_map.items():
                if c == j and e < 0.09 and not is_corrupt(our_res[r], can_res[j], e):
                    kept = copy.deepcopy(sts[r])
                    break
            if kept is not None:
                new_sts.append(kept)
            else:
                st_type, prof = build_calligraphic_profile(c_pts, base_r, script)
                new_sts.append({"stroke_index": j, "stroke_type": st_type, "source": "mogu_prior_rescue", "bezier_nodes": [], "profile": prof, "terminals": {}})
                rescued += 1
        g["strokes"] = new_sts
        return rescued

    for r, (c, e) in pair_map.items():
        if is_corrupt(our_res[r], can_res[c], e):
            st_type, prof = build_calligraphic_profile(mcan[c], base_r, script)
            sts[r]["stroke_type"] = st_type
            sts[r]["source"] = "mogu_prior_rescue"
            sts[r]["profile"] = prof
            rescued += 1

    # Also rescue genuinely missing strokes sitting in >48% empty space
    added = []
    for j in range(len(can_res)):
        if j in matched_can:
            continue
        d_to_our = np.linalg.norm(can_res[j][:, None, :] - P_our[None, :, :], axis=-1).min(axis=1) / span
        if float((d_to_our > 0.10).mean()) > 0.48:
            st_type, prof = build_calligraphic_profile(mcan[j], base_r * 0.92, script)
            added.append((j, {"stroke_index": j, "stroke_type": st_type, "source": "mogu_prior_missing_rescue", "bezier_nodes": [], "profile": prof, "terminals": {}}))
            rescued += 1
    if added:
        order_map = {r: c for r, (c, _) in pair_map.items()}
        combined = [(order_map.get(i, 999 + i), st) for i, st in enumerate(sts)] + added
        combined.sort(key=lambda kv: kv[0])
        g["strokes"] = [st for _, st in combined]
    return rescued


def stage4_junction_sealing(g, ch, mcan, span, bank: core.MultiPriorBank):
    """Seal broken canonical T/L/X junctions cleanly along stroke tangents."""
    sts = g.get("strokes", [])
    if len(sts) < 2 or not mcan:
        return 0
    contacts = bank.compute_canonical_contacts(ch)
    if not contacts:
        return 0
    our_res = [core.resample_xy([(p["x"], p["y"]) for p in st["profile"]], 16) for st in sts]
    can_res = [core.resample_xy(pts, 16) for pts in mcan]
    C = np.zeros((len(our_res), len(can_res)))
    for i in range(len(our_res)):
        for j in range(len(can_res)):
            C[i, j] = core.stroke_chamfer_norm(our_res[i], can_res[j], span)
    ri, ci = linear_sum_assignment(C)
    can_to_our = {int(c): int(r) for r, c in zip(ri, ci) if C[r, c] < 0.22}

    sealed = 0
    for c1, c2, rel in contacts:
        if c1 not in can_to_our or c2 not in can_to_our:
            continue
        i1, i2 = can_to_our[c1], can_to_our[c2]
        p1, p2 = sts[i1]["profile"], sts[i2]["profile"]
        if len(p1) < 4 or len(p2) < 4:
            continue
        arr1 = np.array([(p["x"], p["y"]) for p in p1], dtype=float)
        arr2 = np.array([(p["x"], p["y"]) for p in p2], dtype=float)
        dmat = np.linalg.norm(arr1[:, None, :] - arr2[None, :, :], axis=-1)
        min_d = float(dmat.min())
        if 12.0 <= min_d <= 85.0:
            # Pull whichever stroke's endpoint is closest to the other stroke
            ep_cands = [
                (float(dmat[0].min()), i1, 0, arr2[int(np.argmin(dmat[0]))]),
                (float(dmat[-1].min()), i1, -1, arr2[int(np.argmin(dmat[-1]))]),
                (float(dmat[:, 0].min()), i2, 0, arr1[int(np.argmin(dmat[:, 0]))]),
                (float(dmat[:, -1].min()), i2, -1, arr1[int(np.argmin(dmat[:, -1]))]),
            ]
            best_d, idx_s, end_i, tgt = min(ep_cands, key=lambda x: x[0])
            if 12.0 <= best_d <= 85.0:
                pr = sts[idx_s]["profile"]
                n = len(pr)
                ep = np.array([pr[end_i]["x"], pr[end_i]["y"]], dtype=float)
                ref = np.array([pr[-3]["x"], pr[-3]["y"]] if end_i == -1 else [pr[2]["x"], pr[2]["y"]], dtype=float)
                tang = ep - ref
                tn = float(np.linalg.norm(tang))
                if tn > 1e-6 and float(np.dot(tang / tn, (tgt - ep) / best_d)) > 0.35:
                    delta = tgt - ep
                    ws = [(n - 3, 0.25), (n - 2, 0.60), (n - 1, 1.0)] if end_i == -1 else [(2, 0.25), (1, 0.60), (0, 1.0)]
                    for k_p, w in ws:
                        pr[k_p]["x"] = round(max(45.0, min(955.0, pr[k_p]["x"] + w * delta[0])), 2)
                        pr[k_p]["y"] = round(max(45.0, min(955.0, pr[k_p]["y"] + w * delta[1])), 2)
                    sealed += 1
    return sealed


def stage5_axial_tautness_and_curves(g, script):
    """Apply zero-inflection single-mode arch to H/V arms (横平竖直) and smooth diagonal waves."""
    sp = core.SCRIPT_PRIORS.get(script, core.SCRIPT_PRIORS["kai"])
    hv_alpha, diag_alpha = sp["hv_alpha"], sp["diag_alpha"]
    smoothed = 0
    for st in g.get("strokes", []):
        pr = st.get("profile", [])
        if len(pr) < 4:
            continue
        for i0, i1 in core.split_arm_indices(pr, angle_thresh=42.0):
            if i1 - i0 < 3:
                continue
            p0, p1 = pr[i0], pr[i1]
            dx, dy = p1["x"] - p0["x"], p1["y"] - p0["y"]
            chord = math.hypot(dx, dy)
            if chord < 38.0:
                continue
            ux, uy = dx / chord, dy / chord
            nx, ny = -uy, ux
            arc = sum(math.hypot(pr[k + 1]["x"] - pr[k]["x"], pr[k + 1]["y"] - pr[k]["y"]) for k in range(i0, i1))
            ang = abs(math.degrees(math.atan2(dy, dx)))
            is_hv = (ang <= 22.0 or ang >= 158.0 or (68.0 <= ang <= 112.0))
            if is_hv:
                ts = np.array([((pr[k]["x"] - p0["x"]) * ux + (pr[k]["y"] - p0["y"]) * uy) / chord for k in range(i0, i1 + 1)])
                ds = np.array([((pr[k]["x"] - p0["x"]) * nx + (pr[k]["y"] - p0["y"]) * ny) for k in range(i0, i1 + 1)])
                basis = 4.0 * ts * (1.0 - ts)
                den = float(np.dot(basis, basis))
                a = float(np.dot(basis, ds) / den) if den > 1e-6 else 0.0
                max_a = 0.055 * chord if sp["strict_count"] else 0.11 * chord
                a = max(-max_a, min(max_a, a))
                for loc, k in enumerate(range(i0 + 1, i1), start=1):
                    t = max(0.0, min(1.0, float(ts[loc])))
                    dt = 4.0 * a * t * (1.0 - t)
                    tx = p0["x"] + t * chord * ux + dt * nx
                    ty = p0["y"] + t * chord * uy + dt * ny
                    pr[k]["x"] = round(pr[k]["x"] * (1.0 - hv_alpha) + tx * hv_alpha, 2)
                    pr[k]["y"] = round(pr[k]["y"] * (1.0 - hv_alpha) + ty * hv_alpha, 2)
                smoothed += 1
            elif arc / chord <= 1.28:
                ts = np.array([((pr[k]["x"] - p0["x"]) * ux + (pr[k]["y"] - p0["y"]) * uy) / chord for k in range(i0, i1 + 1)])
                ds = np.array([((pr[k]["x"] - p0["x"]) * nx + (pr[k]["y"] - p0["y"]) * ny) for k in range(i0, i1 + 1)])
                basis = 4.0 * ts * (1.0 - ts)
                den = float(np.dot(basis, basis))
                a = float(np.dot(basis, ds) / den) if den > 1e-6 else 0.0
                max_a = 0.26 * chord
                a = max(-max_a, min(max_a, a))
                for loc, k in enumerate(range(i0 + 1, i1), start=1):
                    t = max(0.0, min(1.0, float(ts[loc])))
                    dt = 4.0 * a * t * (1.0 - t)
                    tx = p0["x"] + t * chord * ux + dt * nx
                    ty = p0["y"] + t * chord * uy + dt * ny
                    pr[k]["x"] = round(pr[k]["x"] * (1.0 - diag_alpha) + tx * diag_alpha, 2)
                    pr[k]["y"] = round(pr[k]["y"] * (1.0 - diag_alpha) + ty * diag_alpha, 2)
                smoothed += 1
    return smoothed


def stage6_optical_and_sync(g, script):
    """Clamp bloated radii, harmonize widths, equalize density, center optical box, and resync bezier_nodes."""
    sp = core.SCRIPT_PRIORS.get(script, core.SCRIPT_PRIORS["kai"])
    sts = g.get("strokes", [])
    if not sts:
        return
    # Clamp bloated radii > 42px
    for st in sts:
        for p in st.get("profile", []):
            r = float(p.get("r", 15.0))
            if r > 42.0:
                sc = 42.0 / r
                p["r"] = 42.0
                if "r_left" in p:
                    p["r_left"] = round(float(p["r_left"]) * sc, 3)
                if "r_right" in p:
                    p["r_right"] = round(float(p["r_right"]) * sc, 3)
    # Harmonize intra-glyph width outliers
    st_rs = []
    for idx, st in enumerate(sts):
        pr = st.get("profile", [])
        if len(pr) < 3:
            continue
        arc = sum(math.hypot(pr[i]["x"] - pr[i - 1]["x"], pr[i]["y"] - pr[i - 1]["y"]) for i in range(1, len(pr)))
        if arc >= 50.0:
            st_rs.append((idx, float(np.median([float(p.get("r", 14.0)) for p in pr]))))
    if len(st_rs) >= 2:
        gm = float(np.median([x[1] for x in st_rs]))
        for idx, rm in st_rs:
            if rm > gm * 1.75:
                sc = (gm * 1.52) / max(rm, 1e-6)
            elif rm < gm * 0.48:
                sc = (gm * 0.58) / max(rm, 1e-6)
            else:
                continue
            for p in sts[idx]["profile"]:
                p["r"] = round(max(4.5, min(40.0, float(p["r"]) * sc)), 3)
                if "r_left" in p:
                    p["r_left"] = round(max(4.0, min(42.0, float(p["r_left"]) * sc)), 3)
                if "r_right" in p:
                    p["r_right"] = round(max(4.0, min(42.0, float(p["r_right"]) * sc)), 3)

    # Center off-center glyphs cleanly
    xs, ys = [], []
    for st in sts:
        for p in st.get("profile", []):
            r = float(p.get("r", 12.0)) * 0.6
            xs.extend([p["x"] - r, p["x"] + r])
            ys.extend([p["y"] - r, p["y"] + r])
    if xs:
        cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
        if math.hypot(cx - 500.0, cy - 500.0) > 40.0:
            dx, dy = 0.85 * (500.0 - cx), 0.85 * (500.0 - cy)
            for st in sts:
                for p in st.get("profile", []):
                    p["x"] = round(max(45.0, min(955.0, p["x"] + dx)), 2)
                    p["y"] = round(max(45.0, min(955.0, p["y"] + dy)), 2)

    for idx, st in enumerate(sts):
        sync_stroke_metadata(st, idx)


def render_glyph_simple(g, size=220):
    im = Image.new("RGB", (size, size), (247, 243, 234))
    dr = ImageDraw.Draw(im)
    sc = size / 1000.0
    # Light Mi-grid
    dr.line([(size // 2, 0), (size // 2, size)], fill=(230, 215, 200), width=1)
    dr.line([(0, size // 2), (size, size // 2)], fill=(230, 215, 200), width=1)
    for st in g.get("strokes", []):
        pr = st.get("profile", [])
        if len(pr) < 2:
            continue
        for i in range(len(pr) - 1):
            x0, y0, r0 = pr[i]["x"] * sc, pr[i]["y"] * sc, max(1.2, float(pr[i].get("r", 12.0)) * sc)
            x1, y1, r1 = pr[i + 1]["x"] * sc, pr[i + 1]["y"] * sc, max(1.2, float(pr[i + 1].get("r", 12.0)) * sc)
            steps = max(2, int(math.hypot(x1 - x0, y1 - y0) / 1.5))
            for s in range(steps + 1):
                t = s / steps
                x = x0 + t * (x1 - x0)
                y = y0 + t * (y1 - y0)
                r = r0 + t * (r1 - r0)
                dr.ellipse([x - r, y - r, x + r, y + r], fill=(22, 20, 18))
    return im


def main():
    bank = core.MultiPriorBank()
    before_bench = core.benchmark_all_corpora()
    print(f"BEFORE Multi-Prior Fusion: Global Mean = {before_bench['global_mean']:.2f}/100 | Below 80 = {before_bench['global_below_80']} glyphs")

    # Pick 6 representative low-scoring glyphs across Yiying, Chibi, Kuaixue, Zhao Zhiqian, Lezhilun, Qianziwen
    showcase_specs = [
        ("mogu_clerical_yiying_40.jsonl", 0),
        ("mogu_clerical_yiying_40.jsonl", 3),
        ("mogu_running_chibi_zhaomengfu.jsonl", 2),
        ("mogu_running_kuaixue_wangxizhi.jsonl", 1),
        ("zhaozhiqian_clerical8_pilot.jsonl", 0),
        ("mogu_seal_lezhilun_72.jsonl", 2),
    ]
    before_snaps = []
    for fn, idx in showcase_specs:
        gs = [json.loads(l) for l in open(REPO_ROOT / "corpus" / fn, encoding="utf-8") if l.strip()]
        g = gs[idx]
        sc = core.infer_script_from_filename(fn)
        ev = core.evaluate_glyph_accuracy(g, sc, bank)
        before_snaps.append((fn, idx, g.get("char", "?"), ev["overall"], copy.deepcopy(g)))

    totals = {"dir_fixed": 0, "merged": 0, "rescued": 0, "sealed": 0, "taut_arms": 0}
    for p in sorted((REPO_ROOT / "corpus").glob("*.jsonl")):
        script = core.infer_script_from_filename(p.name)
        glyphs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        for g in glyphs:
            ch = g.get("char", "")
            ce = bank.mmh.get(ch) if (len(ch) == 1 and 0x4E00 <= ord(ch) <= 0x9FFF) else None
            if ce is not None:
                gx0, gy0, gw, gh = core.robust_frame(g, ce, script)
                span = max(gw, gh, 1.0)
                mcan = core.map_canonical_strokes(ce, gx0, gy0, gw, gh, script)
            else:
                gx0, gy0, gw, gh, span, mcan = 140.0, 140.0, 720.0, 720.0, 720.0, None

            sp = core.SCRIPT_PRIORS.get(script, core.SCRIPT_PRIORS["kai"])
            if sp["strict_count"]:
                totals["dir_fixed"] += stage1_direction_prior(g, mcan, span)
                totals["merged"] += stage2_radical_aware_merge_and_order(g, script, mcan, span)
                totals["rescued"] += stage3_topology_rescue(g, script, mcan, gw, gh, span)
                totals["sealed"] += stage4_junction_sealing(g, ch, mcan, span, bank)
                totals["taut_arms"] += stage5_axial_tautness_and_curves(g, script)
                totals["dir_fixed"] += stage1_direction_prior(g, None, span)
                stage6_optical_and_sync(g, script)
            else:
                # Non-strict scripts (running, seal, cursive): monotonic verification gate prevents Kai-prior over-correction
                cur_sc = core.evaluate_glyph_accuracy(g, script, bank)["overall"]
                totals["dir_fixed"] += stage1_direction_prior(g, mcan, span)
                cur_sc = core.evaluate_glyph_accuracy(g, script, bank)["overall"]

                snap = copy.deepcopy(g)
                m_cnt = stage2_radical_aware_merge_and_order(g, script, mcan, span)
                new_sc = core.evaluate_glyph_accuracy(g, script, bank)["overall"]
                if new_sc >= cur_sc - 0.5:
                    totals["merged"] += m_cnt
                    cur_sc = new_sc
                else:
                    g["strokes"] = snap["strokes"]

                snap = copy.deepcopy(g)
                s_cnt = stage4_junction_sealing(g, ch, mcan, span, bank)
                new_sc = core.evaluate_glyph_accuracy(g, script, bank)["overall"]
                if new_sc >= cur_sc - 0.5:
                    totals["sealed"] += s_cnt
                    cur_sc = new_sc
                else:
                    g["strokes"] = snap["strokes"]

                snap = copy.deepcopy(g)
                t_cnt = stage5_axial_tautness_and_curves(g, script)
                new_sc = core.evaluate_glyph_accuracy(g, script, bank)["overall"]
                if new_sc >= cur_sc - 0.5:
                    totals["taut_arms"] += t_cnt
                    cur_sc = new_sc
                else:
                    g["strokes"] = snap["strokes"]

                totals["dir_fixed"] += stage1_direction_prior(g, None, span)
                snap = copy.deepcopy(g)
                stage6_optical_and_sync(g, script)
                if core.evaluate_glyph_accuracy(g, script, bank)["overall"] < cur_sc - 1.0:
                    g["strokes"] = snap["strokes"]
                    for idx_s, st_s in enumerate(g["strokes"]):
                        sync_stroke_metadata(st_s, idx_s)
        with open(p, "w", encoding="utf-8") as f:
            for g in glyphs:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")

    after_bench = core.benchmark_all_corpora()
    print("Applied Totals:", totals)
    print(f"AFTER  Multi-Prior Fusion: Global Mean = {after_bench['global_mean']:.2f}/100 | Below 80 = {after_bench['global_below_80']} glyphs")
    print("AFTER Top Defect Flags:", after_bench["flag_counts"])
    print("\nPer-Corpus Delta:")
    for fn, row in after_bench["by_corpus"].items():
        b_row = before_bench["by_corpus"][fn]
        print(
            f"  {fn:36s} ALL: {b_row['overall']:5.1f} -> {row['overall']:5.1f} ({row['overall']-b_row['overall']:+5.1f}) | "
            f"topo={str(row['topo']):>5s} cnt/ord={str(row['count_order']):>5s} dir={row['direction']:5.1f} "
            f"taut={row['tautness']:5.1f} junc={str(row['junction']):>5s} (<80: {b_row['below_80']}->{row['below_80']})"
        )

    # Render Before vs After comparison sheet
    S = 240
    sheet = Image.new("RGB", (S * 6, S * 2), (247, 243, 234))
    sd = ImageDraw.Draw(sheet)
    for i, (fn, idx, ch, b_sc, b_g) in enumerate(before_snaps):
        gs = [json.loads(l) for l in open(REPO_ROOT / "corpus" / fn, encoding="utf-8") if l.strip()]
        a_g = gs[idx]
        a_sc = core.evaluate_glyph_accuracy(a_g, core.infer_script_from_filename(fn), bank)["overall"]
        t1 = render_glyph_simple(b_g, S)
        t2 = render_glyph_simple(a_g, S)
        sheet.paste(t1, (i * S, 0))
        sheet.paste(t2, (i * S, S))
        sd.rectangle([i * S, 0, (i + 1) * S - 1, S - 1], outline=(210, 200, 185))
        sd.rectangle([i * S, S, (i + 1) * S - 1, 2 * S - 1], outline=(210, 200, 185))
        sd.text((i * S + 6, 4), f"BEFORE {b_sc:.1f}", fill=(180, 30, 30))
        sd.text((i * S + 6, S + 4), f"AFTER  {a_sc:.1f}", fill=(22, 130, 50))
    out_img = Path("/working_dir/c_5909c37f92c7c998/artifacts/file_generation/ttl=63d/output/mogu_prior_engine_before_after.jpg")
    sheet.save(out_img, quality=93)
    print("Saved visual QA comparison:", out_img.name)

    # Save structured benchmark report into features/
    rep_p = REPO_ROOT / "features/prior_accuracy_benchmark.json"
    rep_p.write_text(json.dumps({"before": before_bench, "after": after_bench, "applied": totals}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved benchmark JSON:", rep_p)


if __name__ == "__main__":
    main()
