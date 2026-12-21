#!/usr/bin/env python3
"""
Mogu Calligraphy OS — Unified 6-Pillar Multi-Calligrapher Engine
Implements all 6 production requirements end-to-end:
  1. Three-Layer Decoupled Architecture:
       Layer 0 (os/layer0/topology_chassis_10k.jsonl + calligraphic_variants.json)
       Layer 1 (os/layer1/bases/*.json + calligraphers/*.json + stroke_atoms/*.atoms.json)
       Layer 2 (verbatim exemplars + os/layer2/radical_banks/*.radicals.json)
  2. Sub-Character Harvesting & Cross-Slot Homologous Radical Assembly (real exemplar radical skeletons
     assembled directly into unseen characters before falling back to stroke-atom synthesis).
  3. Lineage Base Inheritance + Empirical-Bayes Residual Adaptation (shrinkage by exemplar count so
     40-char scarce masters inherit cleanly from their historical lineage base without printing-Kai fallback).
  4. Calligraphic Variant Topology & Trad->Simp Style-Consistent Dimensionality Reduction.
  5. Bidirectional Typesetting Homogenization:
       - exemplar_taming (0..1): aligns raw exemplars to horizontal baseline / fill ratio / optical density
       - synth_rhythm (0..1): injects deterministic hash-seeded exemplar micro-rhythm into synthesized glyphs
  6. Lossless Semantic Delta Override Replay (os/overrides/*.delta.json):
       supports shift_component, scale_component, adjust_kangjian, tweak_pressure.
"""
import argparse, hashlib, json, math, copy, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import mogu_os_synthesize as syn
import mogu_native as nat
from mogu_layout_tps import EmpiricalBayesTPSLayout

CHASSIS_PATH = ROOT / "os/layer0/topology_chassis_10k.jsonl"
VARIANTS_PATH = ROOT / "os/layer0/calligraphic_variants.json"
BASES_DIR = ROOT / "os/layer1/bases"
CALLIG_DIR = ROOT / "os/layer1/calligraphers"
RADICAL_DIR = ROOT / "os/layer2/radical_banks"
OVERRIDE_DIR = ROOT / "os/overrides"

_TPS_CACHE = {}


def _load_calligrapher_meta(cid):
    p = CALLIG_DIR / f"{cid}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def get_tps_layout(cid, verbatim_map, chassis_map):
    if cid not in _TPS_CACHE:
        reg = EmpiricalBayesTPSLayout().fit(verbatim_map, chassis_map)
        _TPS_CACHE[cid] = reg
    return _TPS_CACHE[cid]


def load_chassis_map():
    m = {}
    with open(CHASSIS_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                m[r["char"]] = r
    return m


def load_quarantine_set(cid):
    qp = ROOT / "os/layer2/needs_reextraction.json"
    if not qp.exists():
        return set()
    data = json.loads(qp.read_text(encoding="utf-8"))
    return {item["char"] for item in data.get("quarantined", {}).get(cid, []) if item.get("char")}


def load_verbatim_map(cid):
    vm = {}
    quarantined = load_quarantine_set(cid)
    meta = _load_calligrapher_meta(cid)
    corpora = meta.get("sample_stats", {}).get("source_corpora", [])
    for fname in corpora:
        p = ROOT / "corpus" / fname
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        g = json.loads(line)
                        ch = g.get("char")
                        if ch and ch not in vm and ch not in quarantined:
                            vm[ch] = g
    return vm


def load_radical_bank(cid):
    p = RADICAL_DIR / f"{cid}.radicals.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"radicals": {}}


def load_overrides(cid):
    meta = _load_calligrapher_meta(cid)
    ov_name = meta.get("override_file")
    p = (OVERRIDE_DIR / ov_name) if ov_name else (OVERRIDE_DIR / f"{cid}.delta.json")
    if not p.exists():
        return {}
    obj = json.loads(p.read_text(encoding="utf-8"))
    return {item["char"]: item for item in obj.get("delta_overrides", [])}


def empirical_bayes_dna(dna, base, n_exemplars):
    """Layer 1 Lineage Base + Residual Adaptation with sample-size shrinkage w = n / (n + 25)."""
    w = float(n_exemplars) / (float(n_exemplars) + 25.0)
    b_m = base.get("macro_metrics", {})
    d_m = dna.get("macro_metrics", dna.get("observed_metrics", {}))
    eff = {}
    for k in set(list(b_m.keys()) + list(d_m.keys())):
        bv = b_m.get(k)
        dv = d_m.get(k)
        if isinstance(bv, (int, float)) and isinstance(dv, (int, float)):
            eff[k] = round(bv * (1.0 - w) + dv * w, 4)
        elif dv is not None:
            eff[k] = dv
        else:
            eff[k] = bv
    out = copy.deepcopy(dna)
    out["effective_macro_metrics"] = eff
    out["residual_weight"] = round(w, 3)
    return out


SUPPORTED_IDS_OPS = ("⿰", "⿱", "⿲", "⿳", "⿺", "⿸", "⿵")


def _is_cjk(ch_s):
    if not ch_s or len(ch_s) != 1:
        return False
    cp = ord(ch_s)
    return (
        (0x3400 <= cp <= 0x4DBF)
        or (0x4E00 <= cp <= 0x9FFF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x20000 <= cp <= 0x2FFFF)
    )


def _is_radical_admissible(g_rad):
    """Curated admission gate: reject empty, broken, or ultra-blotchy harvested radicals."""
    if not g_rad:
        return False
    sts = g_rad.get("strokes", [])
    # Single-stroke radicals (e.g., 一, 丨, 丿) lose their true aspect ratio under [0,1]x[0,1]
    # normalization and distort when mapped into tall boxes; let Layer 1 stroke atoms render them.
    if len(sts) < 2:
        return False
    pts_all = [pt for st in sts for pt in st.get("pts", [])]
    if len(pts_all) < 2:
        return False
    rs = [float(pt[2]) for pt in pts_all if len(pt) >= 3 and float(pt[2]) > 1e-4]
    if rs and (max(rs) > 0.085 or (float(np.median(rs)) < 0.004)):
        return False
    xs = [float(pt[0]) for pt in pts_all]
    ys = [float(pt[1]) for pt in pts_all]
    if (max(xs) - min(xs) < 0.05) and (max(ys) - min(ys) < 0.05):
        return False
    return True


def _enforce_min_gap(boxes, op, min_gap=18.0):
    """Enforce >= 18 UPM breathing gap between adjacent component boxes."""
    min_gap = max(18.0, float(min_gap))
    if len(boxes) < 2:
        return boxes
    out = [tuple(b) for b in boxes]
    if op in ("⿰", "⿲"):
        for k in range(len(out) - 1):
            b0, b1 = out[k], out[k + 1]
            gap = b1[0] - (b0[0] + b0[2])
            if gap < min_gap:
                shift = (min_gap - gap) * 0.5
                out[k] = (max(55.0, b0[0] - shift * 0.6), b0[1], max(72.0, b0[2] - shift * 0.4), b0[3])
                out[k + 1] = (min(885.0, b1[0] + shift * 0.6), b1[1], max(72.0, b1[2] - shift * 0.4), b1[3])
    elif op in ("⿱", "⿳"):
        for k in range(len(out) - 1):
            b0, b1 = out[k], out[k + 1]
            gap = b1[1] - (b0[1] + b0[3])
            if gap < min_gap:
                shift = (min_gap - gap) * 0.5
                out[k] = (b0[0], max(55.0, b0[1] - shift * 0.6), b0[2], max(72.0, b0[3] - shift * 0.4))
                out[k + 1] = (b1[0], min(885.0, b1[1] + shift * 0.6), b1[2], max(72.0, b1[3] - shift * 0.4))
    elif op == "⿺" and len(out) == 2:
        b0, b1 = out[0], out[1]
        # Keep upper-right inner body clear of left/bottom sweep of 辶/廴
        nx1 = max(b1[0], b0[0] + b0[2] * 0.24)
        ny1_max = b0[1] + b0[3] * 0.78 - min_gap
        nh1 = max(84.0, min(b1[3], ny1_max - b1[1]))
        out[1] = (nx1, b1[1], max(76.0, b1[2] - max(0.0, nx1 - b1[0])), nh1)
    elif op == "⿸" and len(out) == 2:
        b0, b1 = out[0], out[1]
        # Keep lower-right inner body clear of upper-left canopy of 广/厂/尸
        nx1 = max(b1[0], b0[0] + b0[2] * 0.22)
        ny1 = max(b1[1], b0[1] + b0[3] * 0.22)
        out[1] = (nx1, ny1, max(76.0, b1[2] - max(0.0, nx1 - b1[0])), max(84.0, b1[3] - max(0.0, ny1 - b1[1])))
    elif op == "⿵" and len(out) == 2:
        b0, b1 = out[0], out[1]
        pad_x = max(min_gap, b0[2] * 0.16)
        pad_y = max(min_gap, b0[3] * 0.20)
        nx1 = max(b1[0], b0[0] + pad_x)
        ny1 = max(b1[1], b0[1] + pad_y)
        nw1 = max(76.0, min(b1[2], (b0[0] + b0[2] - pad_x) - nx1))
        out[1] = (nx1, ny1, nw1, b1[3])
    return out


def _derive_canonical_component_boxes(ch, op, comps, chassis_map, mmh, synth_profile, tps_layout=None):
    """Derive canonical component boxes from Layer 0 mmh strokes using data-driven Layer 1 stance."""
    cb_w = float(synth_profile.get("stance_box_w", 750.0))
    cb_h = float(synth_profile.get("stance_box_h", 760.0))
    cb_ox = (1000.0 - cb_w) * 0.5
    cb_oy = (1000.0 - cb_h) * 0.5
    min_gap = max(18.0, float(synth_profile.get("target_gap_upm", 22.0)))
    n_parts = len(comps)

    def _bbox(part):
        xs = [p[0] for st in part for p in st]
        ys = [p[1] for st in part for p in st]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        return (
            cb_ox + x0 * cb_w,
            cb_oy + y0 * cb_h,
            max(76.0, (x1 - x0) * cb_w),
            max(84.0, (y1 - y0) * cb_h),
        )

    if ch in mmh and mmh[ch].get("strokes") and n_parts in (2, 3):
        m_sts = mmh[ch]["strokes"]
        counts = [chassis_map.get(c["radical"], {}).get("stroke_count") for c in comps]
        if all(c is not None for c in counts) and abs(sum(counts) - len(m_sts)) <= 1 and sum(counts[:-1]) < len(m_sts):
            if op in ("⿰", "⿲", "⿱", "⿳"):
                key_fn = (lambda st: float(np.mean([p[0] for p in st]))) if op in ("⿰", "⿲") else (lambda st: float(np.mean([p[1] for p in st])))
                ordered = sorted(m_sts, key=key_fn)
                parts = []
                cur = 0
                for c_n in counts[:-1]:
                    parts.append(ordered[cur:cur + c_n])
                    cur += c_n
                parts.append(ordered[cur:])
                if all(len(pt) > 0 for pt in parts):
                    boxes_out = [_bbox(pt) for pt in parts]
                    if tps_layout is not None:
                        boxes_out = tps_layout.adjust_component_boxes(boxes_out, op, cb_ox, cb_oy, cb_w, cb_h, strength=0.35)
                    return _enforce_min_gap(boxes_out, op, min_gap=min_gap)

        # Fallback geometric partitioning for 2-part operators
        if n_parts == 2 and op in ("⿰", "⿱"):
            axis = 0 if op == "⿰" else 1
            thr = 0.43 if op == "⿰" else 0.45
            p0 = [st for st in m_sts if float(np.mean([p[axis] for p in st])) < thr]
            p1 = [st for st in m_sts if float(np.mean([p[axis] for p in st])) >= thr]
            if p0 and p1:
                boxes_out = [_bbox(p0), _bbox(p1)]
                if tps_layout is not None:
                    boxes_out = tps_layout.adjust_component_boxes(boxes_out, op, cb_ox, cb_oy, cb_w, cb_h, strength=0.35)
                return _enforce_min_gap(boxes_out, op, min_gap=min_gap)

    # Clean canonical templates for all 7 supported IDS operators
    if op == "⿰":
        boxes = [(cb_ox, cb_oy + 8.0, cb_w * 0.36, cb_h - 16.0), (cb_ox + cb_w * 0.42, cb_oy, cb_w * 0.58, cb_h)]
    elif op == "⿱":
        boxes = [(cb_ox + 12.0, cb_oy, cb_w - 24.0, cb_h * 0.40), (cb_ox, cb_oy + cb_h * 0.45, cb_w, cb_h * 0.55)]
    elif op == "⿲":
        w3 = (cb_w - 2 * min_gap) / 3.0
        boxes = [(cb_ox + i * (w3 + min_gap), cb_oy, w3, cb_h) for i in range(3)]
    elif op == "⿳":
        h3 = (cb_h - 2 * min_gap) / 3.0
        boxes = [(cb_ox, cb_oy + i * (h3 + min_gap), cb_w, h3) for i in range(3)]
    elif op == "⿺":
        # e.g. 辶 / 廴 sweeping lower-left enclosure + upper-right inner body
        boxes = [(cb_ox, cb_oy + cb_h * 0.12, cb_w * 0.96, cb_h * 0.88), (cb_ox + cb_w * 0.30, cb_oy + cb_h * 0.04, cb_w * 0.66, cb_h * 0.68)]
    elif op == "⿸":
        # e.g. 广 / 厂 / 尸 upper-left canopy + lower-right inner body
        boxes = [(cb_ox, cb_oy, cb_w * 0.96, cb_h * 0.94), (cb_ox + cb_w * 0.24, cb_oy + cb_h * 0.26, cb_w * 0.72, cb_h * 0.70)]
    elif op == "⿵":
        # e.g. 门 / 同 / 冈 upper-arch surround + inner body
        boxes = [(cb_ox, cb_oy, cb_w, cb_h), (cb_ox + cb_w * 0.20, cb_oy + cb_h * 0.24, cb_w * 0.60, cb_h * 0.66)]
    else:
        boxes = [(cb_ox, cb_oy, cb_w, cb_h)] * n_parts
    if tps_layout is not None:
        boxes = tps_layout.adjust_component_boxes(boxes, op, cb_ox, cb_oy, cb_w, cb_h, strength=0.35)
    return _enforce_min_gap(boxes, op, min_gap=min_gap)


def _measure_bitmap_edt_halfwidth(strokes, size=192):
    """Measure true rendered 72nd-percentile ridge half-width via C++17 exact O(HW) EDT."""
    if not strokes:
        return 0.0
    if nat.HAS_NATIVE:
        return nat.strokes_edt_halfwidth(strokes, size=size)
    im = Image.new("L", (size, size), 0)
    dr = ImageDraw.Draw(im)
    sc = size / 1000.0
    for st in strokes:
        pr = st.get("profile", [])
        if len(pr) < 2:
            continue
        for i in range(len(pr) - 1):
            p0, p1 = pr[i], pr[i + 1]
            r = max(1.0, float(p0.get("r", 12.0)) * sc)
            dr.line([(p0["x"] * sc, p0["y"] * sc), (p1["x"] * sc, p1["y"] * sc)], fill=255, width=max(1, int(round(r * 2.0))))
    mask = np.array(im) > 127
    if not mask.any():
        return 0.0
    from scipy.ndimage import distance_transform_edt
    edt = distance_transform_edt(mask)
    return float(np.percentile(edt[mask], 72))


def _calibrate_stroke_widths_edt(strokes_a, strokes_b, hairline_px=1.8, size=256):
    """
    Bitmap EDT stroke-width calibration: harmonize grafted component A against paired/synthesized
    component B into [0.92x, 1.05x] while protecting <= 1.8px hairlines.
    """
    if not strokes_a or not strokes_b:
        return None
    wa = _measure_bitmap_edt_halfwidth(strokes_a, size=size)
    wb = _measure_bitmap_edt_halfwidth(strokes_b, size=size)
    if wa < 0.5 or wb < 0.5:
        return None
    ratio = wa / wb
    if 0.92 <= ratio <= 1.05:
        return round(ratio, 3)
    target_ratio = 0.92 if ratio < 0.92 else 1.05
    adj = target_ratio / ratio
    min_r_upm = hairline_px * (1000.0 / size) * 0.5
    for st in strokes_a:
        for pt in st.get("profile", []):
            nr = max(min_r_upm, min(36.0, float(pt["r"]) * adj))
            pt["r"] = round(nr, 3)
            if "left_r" in pt:
                pt["left_r"] = round(max(min_r_upm, min(38.0, float(pt["left_r"]) * adj)), 3)
            if "right_r" in pt:
                pt["right_r"] = round(max(min_r_upm, min(38.0, float(pt["right_r"]) * adj)), 3)
    return round(target_ratio, 3)


def _apply_optical_height_alignment(strokes, target_h, tol=0.09):
    """Flexible optical height alignment strictly clamped to ±9% cap."""
    if not strokes:
        return 1.0
    ys = [p["y"] for st in strokes for p in st.get("profile", [])]
    xs = [p["x"] for st in strokes for p in st.get("profile", [])]
    if not ys:
        return 1.0
    cur_h = max(ys) - min(ys)
    if cur_h < 120.0:
        return 1.0
    raw_sc = target_h / cur_h
    sc = max(1.0 - tol, min(1.0 + tol, raw_sc))
    if abs(sc - 1.0) < 0.008:
        return 1.0
    cy = 0.5 * (min(ys) + max(ys))
    cx = 0.5 * (min(xs) + max(xs))
    for st in strokes:
        for p in st.get("profile", []):
            p["x"] = round(max(45.0, min(955.0, cx + (p["x"] - cx) * sc)), 2)
            p["y"] = round(max(45.0, min(955.0, cy + (p["y"] - cy) * sc)), 2)
    return round(sc, 3)



def _smooth_harvested_stroke_arms(prof, script_family="kai"):
    """Suppress rubbing-induced S-wave wobble on harvested Tier-B H/V arms while keeping single-mode arch."""
    if len(prof) < 5:
        return
    if script_family in ("cursive",):
        return
    alpha_map = {
        "shoujin": 0.84,
        "kai": 0.82,
        "clerical": 0.78,
        "seal": 0.65,
        "running": 0.45,
    }
    alpha = alpha_map.get(script_family, 0.78)

    # Split at sharp calligraphic corners (>= 42 deg)
    n = len(prof)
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
        cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
        if math.degrees(math.acos(cos_a)) >= 42.0 and (i - corners[-1] >= 3):
            corners.append(i)
    corners.append(n - 1)

    for k in range(len(corners) - 1):
        i0, i1 = corners[k], corners[k + 1]
        if i1 - i0 < 3:
            continue
        p0, p1 = prof[i0], prof[i1]
        dx, dy = p1["x"] - p0["x"], p1["y"] - p0["y"]
        chord = math.hypot(dx, dy)
        if chord < 36.0:
            continue
        ang = abs(math.degrees(math.atan2(dy, dx)))
        is_h = (ang <= 20.0 or ang >= 160.0)
        is_v = (70.0 <= ang <= 110.0)
        if not (is_h or is_v):
            continue
        ux, uy = dx / chord, dy / chord
        nx, ny = -uy, ux
        ts, ds = [], []
        for idx in range(i0, i1 + 1):
            vx, vy = prof[idx]["x"] - p0["x"], prof[idx]["y"] - p0["y"]
            ts.append((vx * ux + vy * uy) / chord)
            ds.append(vx * nx + vy * ny)
        denom = sum((4.0 * t * (1.0 - t)) ** 2 for t in ts)
        if denom < 1e-6:
            continue
        a = sum((4.0 * t * (1.0 - t)) * d for t, d in zip(ts, ds)) / denom
        max_arch = (0.032 if is_v else 0.042) * chord
        a = max(-max_arch, min(max_arch, a))
        for local_i, idx in enumerate(range(i0 + 1, i1), start=1):
            t = max(0.0, min(1.0, ts[local_i]))
            d_tgt = 4.0 * a * t * (1.0 - t)
            tx = p0["x"] + t * chord * ux + d_tgt * nx
            ty = p0["y"] + t * chord * uy + d_tgt * ny
            prof[idx]["x"] = round(prof[idx]["x"] * (1.0 - alpha) + tx * alpha, 2)
            prof[idx]["y"] = round(prof[idx]["y"] * (1.0 - alpha) + ty * alpha, 2)

    # Light single-point radius spike damping (preserves entry/exit dunbi)
    rs = [p["r"] for p in prof]
    for i in range(1, n - 1):
        med = 0.5 * (rs[i - 1] + rs[i + 1])
        if med > 1.0 and abs(rs[i] - med) / med > 0.30 and abs(rs[i] - med) > 2.5:
            new_r = round(0.30 * rs[i] + 0.70 * med, 3)
            sc = new_r / max(0.5, rs[i])
            prof[i]["r"] = new_r
            if "left_r" in prof[i]:
                prof[i]["left_r"] = round(prof[i]["left_r"] * sc, 3)
            if "right_r" in prof[i]:
                prof[i]["right_r"] = round(prof[i]["right_r"] * sc, 3)


def _build_harvested_component_strokes(g_rad, box, target_r, start_idx=0, script_family="kai"):
    bx, by, bw, bh = box
    rad_rs = [p[2] for st in g_rad["strokes"] for p in st["pts"] if len(p) >= 3 and p[2] > 1e-4]
    rad_med = float(np.median(rad_rs)) if rad_rs else 0.016
    comp_scale = max(0.84, min(1.05, math.sqrt(max(bw, bh) / 600.0)))
    strokes = []
    idx = start_idx
    for st in g_rad["strokes"]:
        prof = []
        pts = st["pts"]
        n = len(pts)
        for k, p_t in enumerate(pts):
            ux, uy, ur = p_t[0], p_t[1], p_t[2]
            rel = ur / max(rad_med, 1e-4)
            r_px = max(5.5, min(28.0, target_r * comp_scale * rel))
            prof.append({
                "s": round(k / max(1, n - 1), 5),
                "x": round(bx + ux * bw, 2),
                "y": round(by + uy * bh, 2),
                "r": round(r_px, 3),
                "left_r": round(r_px * 1.03, 3),
                "right_r": round(r_px * 0.97, 3),
                "pressure": round(min(1.0, r_px / 34.0), 3),
            })
        _smooth_harvested_stroke_arms(prof, script_family=script_family)
        strokes.append({
            "stroke_index": idx,
            "stroke_type": st.get("type", "heng"),
            "source": f"subchar_harvest:{g_rad.get('source_char','?')}",
            "bezier_nodes": syn.build_bezier_nodes(prof),
            "profile": prof,
            "terminals": {},
        })
        idx += 1
    return strokes, idx


def _build_synth_component_strokes(rad_ch, box, mmh, effective_dna, base, atom_bank, synth_profile, start_idx=0):
    """Synthesize a missing component via Layer 1 DNA + multi-config brush carving into target box."""
    if not mmh or rad_ch not in mmh:
        return [], start_idx
    g_tmp = syn.synthesize_glyph(rad_ch, mmh, effective_dna, base, atom_bank or {}, verbatim_map={})
    if not g_tmp or not g_tmp.get("strokes"):
        return [], start_idx
    sts = g_tmp["strokes"]
    xs = [p["x"] for st in sts for p in st["profile"]]
    ys = [p["y"] for st in sts for p in st["profile"]]
    if not xs:
        return [], start_idx
    sx0, sx1, sy0, sy1 = min(xs), max(xs), min(ys), max(ys)
    sw, sh = max(sx1 - sx0, 1.0), max(sy1 - sy0, 1.0)
    bx, by, bw, bh = box
    out = []
    idx = start_idx
    for st in sts:
        prof = []
        for p in st["profile"]:
            nx = (p["x"] - sx0) / sw
            ny = (p["y"] - sy0) / sh
            np_pt = dict(p)
            np_pt["x"] = round(bx + nx * bw, 2)
            np_pt["y"] = round(by + ny * bh, 2)
            prof.append(np_pt)
        st_new = dict(st)
        st_new["stroke_index"] = idx
        st_new["source"] = f"partial_graft_synth:{rad_ch}"
        st_new["profile"] = prof
        st_new["bezier_nodes"] = syn.build_bezier_nodes(prof)
        out.append(st_new)
        idx += 1
    return out, idx


def _radical_stroke_geom_max_err(g_rad, rad_ch, mmh):
    """Max per-stroke normalized bbox deviation between harvested radical and canonical mmh reference."""
    if not mmh or rad_ch not in mmh:
        return 0.0
    m_sts = mmh[rad_ch].get("strokes", [])
    r_sts = g_rad.get("strokes", [])
    if len(m_sts) != len(r_sts) or not m_sts:
        return 999.0
    m_pts = [pt for st in m_sts for pt in st]
    if not m_pts:
        return 0.0
    mx0, mx1 = min(pt[0] for pt in m_pts), max(pt[0] for pt in m_pts)
    my0, my1 = min(pt[1] for pt in m_pts), max(pt[1] for pt in m_pts)
    mw, mh = max(mx1 - mx0, 1.0), max(my1 - my0, 1.0)
    m_boxes = []
    for st in m_sts:
        xs = [(pt[0] - mx0) / mw for pt in st]
        ys = [(my1 - pt[1]) / mh for pt in st]
        m_boxes.append((min(xs), max(xs), min(ys), max(ys)))
    r_boxes = []
    for st in r_sts:
        pts = st.get("pts", [])
        if not pts:
            return 999.0
        xs = [float(pt[0]) for pt in pts]
        ys = [float(pt[1]) for pt in pts]
        r_boxes.append((min(xs), max(xs), min(ys), max(ys)))
    used = set()
    max_d = 0.0
    for mb in m_boxes:
        best_d, best_j = 999.0, -1
        for j, rb in enumerate(r_boxes):
            if j in used:
                continue
            d = 0.25 * (abs(mb[0] - rb[0]) + abs(mb[1] - rb[1]) + abs(mb[2] - rb[2]) + abs(mb[3] - rb[3]))
            if d < best_d:
                best_d, best_j = d, j
        if best_j >= 0:
            used.add(best_j)
        if best_d > max_d:
            max_d = best_d
    return max_d



def _comp_ink_bbox(strokes):
    """Return actual ink bbox (x0, y0, x1, y1) including per-point stroke radius."""
    xs0, xs1, ys0, ys1 = [], [], [], []
    for st in strokes:
        for p in st.get("profile", []):
            r = max(float(p.get("r", 10.0)), float(p.get("left_r", 0.0)), float(p.get("right_r", 0.0)))
            x, y = float(p["x"]), float(p["y"])
            xs0.append(x - r)
            xs1.append(x + r)
            ys0.append(y - r)
            ys1.append(y + r)
    if not xs0:
        return None
    return (min(xs0), min(ys0), max(xs1), max(ys1))


def _translate_comp(strokes, dx, dy):
    for st in strokes:
        for p in st.get("profile", []):
            p["x"] = float(p["x"]) + dx
            p["y"] = float(p["y"]) + dy


def _enforce_ink_component_gap(comp_stroke_lists, op, min_ink_gap=16.0):
    """Separate adjacent Tier-B/C components when actual ink bboxes collide."""
    n = len(comp_stroke_lists)
    if n < 2 or op not in ("⿰", "⿲", "⿱", "⿳"):
        return
    is_h = op in ("⿰", "⿲")
    lo_bound, hi_bound = 60.0, 940.0
    for k in range(n - 1):
        b0 = _comp_ink_bbox(comp_stroke_lists[k])
        b1 = _comp_ink_bbox(comp_stroke_lists[k + 1])
        if b0 is None or b1 is None:
            continue
        gap = (b1[0] - b0[2]) if is_h else (b1[1] - b0[3])
        if gap >= min_ink_gap:
            continue
        need = min_ink_gap - gap
        # Available margin before hitting glyph canvas bounds
        m0 = max(0.0, (b0[0] - lo_bound) if is_h else (b0[1] - lo_bound))
        m1 = max(0.0, (hi_bound - b1[2]) if is_h else (hi_bound - b1[3]))
        d0 = min(need * 0.5, m0)
        d1 = min(need - d0, m1)
        if d0 + d1 < need and m0 > d0:
            d0 = min(need - d1, m0)
        if is_h:
            _translate_comp(comp_stroke_lists[k], -d0, 0.0)
            _translate_comp(comp_stroke_lists[k + 1], d1, 0.0)
        else:
            _translate_comp(comp_stroke_lists[k], 0.0, -d0)
            _translate_comp(comp_stroke_lists[k + 1], 0.0, d1)


def assemble_from_radical_bank(ch, chassis_rec, rad_bank, effective_dna, chassis_map=None, mmh=None, atom_bank=None, base=None, tps_layout=None):
    """
    Tier B (Full & Partial): Assemble an unseen character from curated real exemplar radicals.
    Supports ⿰ / ⿱ / ⿲ / ⿳ / ⿺ / ⿸ / ⿵, >=18 UPM breathing gap, bitmap EDT stroke-width
    calibration (0.92x-1.05x, hairline-safe), and ±9% optical height alignment.
    """
    op = chassis_rec.get("structure_op", "single")
    comps = chassis_rec.get("components", [])
    rads = rad_bank.get("radicals", {})
    if op not in SUPPORTED_IDS_OPS or len(comps) < 2:
        return None
    if not all(_is_cjk(c.get("radical", "")) for c in comps):
        return None
    # Structural coupling guard: do not split off 1-stroke primitives (e.g. 一/丨/丿 in 丙/百/天/下)
    # where component-gap enforcement detaches coupled strokes; let category stroke spine handle holistically.
    if mmh and any(len(mmh.get(c["radical"], {}).get("strokes", [])) == 1 for c in comps):
        return None

    _H_SLOTS = {"top", "bottom"}
    _V_SLOTS = {"left", "right"}

    matched = []
    for c in comps:
        r_ch, slot = c["radical"], c.get("slot", "single")
        g_exact = rads.get(f"{r_ch}@{slot}")
        used_single_fb = (g_exact is None and slot != "single")
        g_cand = g_exact or rads.get(f"{r_ch}@single")
        if g_cand is not None and _is_radical_admissible(g_cand):
            # Reject cross-axis migrated radicals (e.g. flat bottom 土/女/示 migrated into narrow left slot)
            mig = g_cand.get("migrated_from_slot")
            is_running = effective_dna.get("script_family") in ("running", "cursive")
            geom_err = _radical_stroke_geom_max_err(g_cand, r_ch, mmh)
            exp_rn = len(mmh[r_ch].get("strokes", [])) if (mmh and r_ch in mmh) else 0
            if mig and ((mig in _H_SLOTS and slot in _V_SLOTS) or (mig in _V_SLOTS and slot in _H_SLOTS) or (is_running and (exp_rn <= 4 or geom_err > 0.24))):
                g_cand = None
            # Reject harvested radicals whose stroke count diverges from canonical reference
            # (small radicals <=4 strokes require exact count even in running script so 口/日/冫 never collapse)
            elif mmh and r_ch in mmh and (
                (not is_running and len(g_cand.get("strokes", [])) != exp_rn)
                or (is_running and exp_rn <= 4 and len(g_cand.get("strokes", [])) != exp_rn)
                or (is_running and exp_rn > 4 and not (exp_rn - 1 <= len(g_cand.get("strokes", [])) <= exp_rn))
            ):
                g_cand = None
            # Reject distorted stroke geometry vs canonical reference (style-aware tolerance)
            elif (used_single_fb and geom_err > 0.32) or (is_running and geom_err > 0.26) or (geom_err > 0.35):
                g_cand = None
        else:
            g_cand = None
        matched.append(g_cand)

    if not any(m is not None for m in matched):
        return None

    synth_profile = syn.resolve_synthesis_profile(dna=effective_dna, base=base, atom_bank=atom_bank)
    boxes = _derive_canonical_component_boxes(ch, op, comps, chassis_map or {}, mmh or {}, synth_profile, tps_layout=tps_layout)

    # Aspect-ratio compatibility gate: reject harvested radicals whose native w/h diverges >1.85x from target box
    for k, (c, g_cand, box) in enumerate(zip(comps, matched, boxes)):
        if g_cand is None:
            continue
        bx, by, bw, bh = box
        box_aspect = max(bw, 1.0) / max(bh, 1.0)
        rad_aspect = float(g_cand.get("aspect", 0.0) or 0.0)
        if rad_aspect <= 0.05:
            pts_all = [pt for st in g_cand.get("strokes", []) for pt in st.get("pts", [])]
            xs_r = [float(pt[0]) for pt in pts_all]
            ys_r = [float(pt[1]) for pt in pts_all]
            rad_aspect = max(max(xs_r) - min(xs_r), 0.05) / max(max(ys_r) - min(ys_r), 0.05)
        ratio = max(rad_aspect / max(box_aspect, 0.05), box_aspect / max(rad_aspect, 0.05))
        _fam_ar = effective_dna.get("script_family", "kai")
        _ar_lim = 2.15 if _fam_ar == "clerical" else (2.00 if _fam_ar in ("kai", "running") else 1.85)
        if ratio > _ar_lim:
            matched[k] = None

    n_matched = sum(1 for m in matched if m is not None)
    if n_matched == 0:
        return None
    is_full_tier_b = (n_matched == len(comps))

    # Partial Tier B requires mmh to synthesize remaining missing component(s)
    if not is_full_tier_b:
        if not mmh or any((m is None and c["radical"] not in mmh) for m, c in zip(matched, comps)):
            return None

    r_max = float(synth_profile.get("r_max", 34.0))
    r_floor = float(synth_profile.get("r_floor", 14.0))
    if atom_bank:
        target_r = float(atom_bank.get("glyph_r_median_u", 16.0))
    else:
        target_r = 18.0
    target_r = max(r_floor, min(r_max, target_r))

    tot_strokes = sum(len(m["strokes"]) if m else len((mmh or {}).get(c["radical"], {}).get("strokes", [])) for m, c in zip(matched, comps))
    # Whole-character canonical stroke count gate for structured scripts (catches incomplete radicals outside mmh, e.g. 𡗗@top<-秦 with 4/5 strokes in 春)
    if effective_dna.get("script_family") not in ("running", "cursive") and mmh and ch in mmh:
        expected_tot = len(mmh[ch].get("strokes", []))
        if expected_tot > 0 and tot_strokes != expected_tot:
            return None
    d_base = float(synth_profile.get("density_base", 1.0))
    d_knee = int(synth_profile.get("density_knee", 5))
    d_slope = float(synth_profile.get("density_slope", 0.032))
    d_min = float(synth_profile.get("density_min", 0.68))
    dens = d_base if tot_strokes <= d_knee else max(d_min, d_base - d_slope * (tot_strokes - d_knee))
    target_r *= dens

    comp_stroke_lists = []
    idx = 0
    source_labels = []
    for c, g_rad, box in zip(comps, matched, boxes):
        if g_rad is not None:
            sts_c, idx = _build_harvested_component_strokes(g_rad, box, target_r, start_idx=idx, script_family=effective_dna.get("script_family", "kai"))
            source_labels.append(f"{c['radical']}@{c.get('slot','single')}<-{g_rad.get('source_char','?')}")
        else:
            sts_c, idx = _build_synth_component_strokes(c["radical"], box, mmh, effective_dna, base, atom_bank, synth_profile, start_idx=idx)
            source_labels.append(f"{c['radical']}@synth")
        comp_stroke_lists.append(sts_c)

    if any(len(s) == 0 for s in comp_stroke_lists):
        return None

    # Enforce real ink-bbox breathing gap between adjacent components (radius-aware)
    _enforce_ink_component_gap(comp_stroke_lists, op, min_ink_gap=16.0)

    # Bitmap EDT stroke-width calibration across all grafted components against paired/synthesized anchor
    edt_ratio = None
    if len(comp_stroke_lists) >= 2:
        # Prefer synthesized component as optical anchor when partial-grafting, else last component
        anchor_idx = next((i for i, m in enumerate(matched) if m is None), len(comp_stroke_lists) - 1)
        for i in range(len(comp_stroke_lists)):
            if i != anchor_idx and matched[i] is not None:
                r_i = _calibrate_stroke_widths_edt(comp_stroke_lists[i], comp_stroke_lists[anchor_idx])
                if r_i is not None:
                    edt_ratio = r_i

    all_strokes = [st for lst in comp_stroke_lists for st in lst]
    opt_scale = _apply_optical_height_alignment(
        all_strokes,
        target_h=float(synth_profile.get("stance_box_h", 760.0)),
        tol=float(synth_profile.get("optical_height_tol", 0.09)),
    )

    return {
        "char": ch,
        "unicode": f"U+{ord(ch):04X}",
        "provenance_tier": "tier_b_subchar_harvested" if is_full_tier_b else "tier_b_partial_graft",
        "ids_operator": op,
        "source_radicals": source_labels,
        "edt_width_ratio": edt_ratio,
        "optical_height_scale": opt_scale,
        "strokes": all_strokes,
    }


_INHERENTLY_FLAT_CHARS = {"一", "二", "三", "四", "心", "皿", "夕", "八", "儿", "乙", "工", "匕", "山"}


def apply_homogenization(glyph, is_exemplar, exemplar_taming=0.45, synth_rhythm=0.35, target_r=None, synth_profile=None):
    """Pillar 5: Bidirectional typesetting homogenization (tame raw exemplars + inject rhythm into synth)."""
    sts = glyph.get("strokes", [])
    if not sts:
        return glyph
    xs = [p["x"] for st in sts for p in st.get("profile", [])]
    ys = [p["y"] for st in sts for p in st.get("profile", [])]
    if not xs:
        return glyph
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    if is_exemplar and exemplar_taming > 0.0:
        # Gently pull exemplar center toward (500, 500) and fill span toward 760u
        target_span = 760.0
        cur_span = max(w, h)
        s_raw = target_span / max(cur_span, 1.0)
        sc_x = 1.0 + exemplar_taming * (max(0.84, min(1.22, s_raw)) - 1.0)
        sc_y = sc_x
        # Gently lift vertically squished multi-stroke exemplars (e.g., h < 500 with w/h > 1.48)
        # while preserving genuinely flat characters (一, 二, 三, 四, 心, etc.)
        ch = glyph.get("char", "")
        if len(sts) >= 5 and ch not in _INHERENTLY_FLAT_CHARS and (w / h) > 1.48 and (h * sc_y) < 520.0:
            lift = min(1.26, 545.0 / max(h * sc_y, 1.0))
            sc_y *= 1.0 + min(0.85, exemplar_taming * 1.6) * (lift - 1.0)

        ncx = cx + exemplar_taming * (500.0 - cx)
        ncy = cy + exemplar_taming * (500.0 - cy)

        # Optical gray-value (stroke-weight) & counter-opening taming so bold/dense Tier-A exemplars blend seamlessly with Tier B/C
        r_sc = 1.0
        if target_r is not None and target_r > 4.0:
            rs = [float(p.get("r", 0.0)) for st in sts for p in st.get("profile", []) if float(p.get("r", 0.0)) > 0.5]
            if rs:
                mean_r = float(np.mean(rs))
                med_r = float(np.median(rs))
                eff_cur_r = max(mean_r, med_r) if len(sts) >= 7 else mean_r
                # Match Tier-B/C stroke-count density attenuation + synthesized waist-taper median
                n_st = len(sts)
                if synth_profile:
                    d_base = float(synth_profile.get("density_base", 1.0))
                    d_knee = int(synth_profile.get("density_knee", 5))
                    d_slope = float(synth_profile.get("density_slope", 0.036))
                    d_min = float(synth_profile.get("density_min", 0.65))
                    dens_f = d_base if n_st <= d_knee else max(d_min, d_base - d_slope * (n_st - d_knee))
                else:
                    dens_f = 1.02 if n_st <= 4 else max(0.72, 1.02 - 0.036 * (n_st - 4))
                waist_match = 0.84 if n_st >= 8 else (0.90 if n_st >= 7 else 1.0)
                eff_target_r = target_r * dens_f * waist_match
                ratio = eff_cur_r / max(eff_target_r, 1.0)
                hi_thr = 1.04 if n_st >= 7 else 1.10
                if ratio > hi_thr or (ratio < 0.86 and n_st < 7):
                    raw_adj = eff_target_r / max(eff_cur_r, 1.0)
                    if n_st >= 7:
                        raw_adj = min(1.0, raw_adj)
                    r_sc = 1.0 + min(0.96, exemplar_taming * 2.05) * (max(0.60, min(1.32, raw_adj)) - 1.0)
                # Global bbox + peak local 24x24 window ink-fill guard for dense Tier-A exemplars
                # (opens locally clogged cores like Su Shi 春/寒 even when wide 撇/捺 lower global bbox fill)
                if n_st >= 6:
                    _im = Image.new("L", (96, 96), 0)
                    _dr = ImageDraw.Draw(_im)
                    _sc96 = 96.0 / 1000.0
                    for _st in sts:
                        _pr = _st.get("profile", [])
                        for _i in range(len(_pr) - 1):
                            _p0, _p1 = _pr[_i], _pr[_i + 1]
                            _rr = max(1.0, float(_p0.get("r", 12.0)) * r_sc * _sc96)
                            _dr.line([(_p0["x"] * _sc96, _p0["y"] * _sc96), (_p1["x"] * _sc96, _p1["y"] * _sc96)], fill=255, width=max(1, int(round(_rr * 2.0))))
                    _arr = (np.array(_im) > 127).astype(np.float32)
                    _bw96 = max(12.0, w * sc_x * _sc96)
                    _bh96 = max(12.0, h * sc_y * _sc96)
                    _bbox_fill = float(_arr.sum()) / (_bw96 * _bh96)
                    _win = 24
                    _cs = np.pad(np.cumsum(np.cumsum(_arr, axis=0), axis=1), ((1, 0), (1, 0)), mode="constant")
                    _peak_local = float((_cs[_win:, _win:] - _cs[:-_win, _win:] - _cs[_win:, :-_win] + _cs[:-_win, :-_win]).max()) / (_win * _win)
                    _clogged = False
                    if _bbox_fill > 0.23:
                        _att = max(0.64, min(1.0, math.sqrt(0.215 / _bbox_fill)))
                        r_sc *= _att
                        _clogged = True
                    if _peak_local > 0.50:
                        _loc_att = max(0.66, min(1.0, math.sqrt(0.45 / _peak_local)))
                        r_sc *= _loc_att
                        _clogged = True
                    if _clogged and (w * sc_x) < 685.0 and n_st >= 8:
                        sc_x *= min(1.10, 690.0 / max(w * sc_x, 1.0))

        for st in sts:
            for p in st["profile"]:
                p["x"] = round(max(45.0, min(955.0, ncx + (p["x"] - cx) * sc_x)), 2)
                p["y"] = round(max(45.0, min(955.0, ncy + (p["y"] - cy) * sc_y)), 2)
                if abs(r_sc - 1.0) > 0.01:
                    nr = max(3.2, min(40.0, float(p["r"]) * r_sc))
                    p["r"] = round(nr, 3)
                    for _rk in ("left_r", "right_r", "r_left", "r_right"):
                        if _rk in p:
                            p[_rk] = round(max(2.8, min(42.0, float(p[_rk]) * r_sc)), 3)
        glyph["homogenization"] = {"mode": "exemplar_tamed", "taming": exemplar_taming, "r_scale": round(r_sc, 3), "sc_y": round(sc_y, 3)}
    elif (not is_exemplar) and synth_rhythm > 0.0:
        # Deterministic hash-seeded micro-rhythm so synthesized glyphs feel hand-written alongside exemplars
        h_int = int(hashlib.sha256(glyph["char"].encode("utf-8")).hexdigest()[:8], 16)
        u1 = ((h_int % 1000) / 1000.0) * 2.0 - 1.0
        u2 = (((h_int >> 10) % 1000) / 1000.0) * 2.0 - 1.0
        u3 = (((h_int >> 20) % 1000) / 1000.0) * 2.0 - 1.0
        dx = u1 * 14.0 * synth_rhythm
        dy = u2 * 14.0 * synth_rhythm
        sc = 1.0 + u3 * 0.045 * synth_rhythm
        rot = math.radians(u1 * 1.4 * synth_rhythm)
        ca, sa = math.cos(rot), math.sin(rot)
        for st in sts:
            for p in st["profile"]:
                rx, ry = (p["x"] - cx) * sc, (p["y"] - cy) * sc
                p["x"] = round(max(45.0, min(955.0, cx + dx + rx * ca - ry * sa)), 2)
                p["y"] = round(max(45.0, min(955.0, cy + dy + rx * sa + ry * ca)), 2)
        glyph["homogenization"] = {"mode": "synth_rhythm_injected", "rhythm": synth_rhythm}
    return glyph


def select_target_strokes(glyph, target):
    sts = glyph.get("strokes", [])
    n = len(sts)
    if not sts:
        return []
    if target.startswith("stroke:"):
        idx = int(target.split(":")[1])
        return [idx] if 0 <= idx < n else []
    # Spatial component selectors (left/right/top/bottom/inner)
    xs_all = [p["x"] for st in sts for p in st["profile"]]
    ys_all = [p["y"] for st in sts for p in st["profile"]]
    gx0, gx1 = min(xs_all), max(xs_all)
    gy0, gy1 = min(ys_all), max(ys_all)
    gw, gh = max(gx1 - gx0, 1.0), max(gy1 - gy0, 1.0)
    picked = []
    for i, st in enumerate(sts):
        sxs = [p["x"] for p in st["profile"]]
        sys_p = [p["y"] for p in st["profile"]]
        cx = (float(np.mean(sxs)) - gx0) / gw
        cy = (float(np.mean(sys_p)) - gy0) / gh
        sw = (max(sxs) - min(sxs)) / gw
        sh = (max(sys_p) - min(sys_p)) / gh
        if target == "left" and cx < 0.45:
            picked.append(i)
        elif target == "right" and cx >= 0.45:
            picked.append(i)
        elif target == "top" and cy < 0.45:
            picked.append(i)
        elif target == "bottom" and cy >= 0.45:
            picked.append(i)
        elif target == "inner" and (0.20 <= cx <= 0.85 and 0.22 <= cy <= 0.90) and (sw <= 0.65 and sh <= 0.65):
            picked.append(i)
    return picked


def apply_semantic_delta_override(glyph, override_rec):
    """Pillar 6: Deterministic lossless semantic delta override replay."""
    if not override_rec:
        return glyph, 0
    sts = glyph.get("strokes", [])
    applied = 0
    for op_item in override_rec.get("ops", []):
        op = op_item.get("op")
        target = op_item.get("target", "")
        params = op_item.get("params", {})
        idxs = select_target_strokes(glyph, target)
        if not idxs:
            continue
        pts_all = [(p["x"], p["y"]) for i in idxs for p in sts[i]["profile"]]
        cx = float(np.mean([pt[0] for pt in pts_all]))
        cy = float(np.mean([pt[1] for pt in pts_all]))
        if op == "shift_component":
            dx, dy = float(params.get("dx_u", 0.0)), float(params.get("dy_u", 0.0))
            for i in idxs:
                for p in sts[i]["profile"]:
                    p["x"] = round(max(45.0, min(955.0, p["x"] + dx)), 2)
                    p["y"] = round(max(45.0, min(955.0, p["y"] + dy)), 2)
            applied += 1
        elif op == "scale_component":
            sx, sy = float(params.get("scale_x", 1.0)), float(params.get("scale_y", 1.0))
            for i in idxs:
                for p in sts[i]["profile"]:
                    p["x"] = round(max(45.0, min(955.0, cx + (p["x"] - cx) * sx)), 2)
                    p["y"] = round(max(45.0, min(955.0, cy + (p["y"] - cy) * sy)), 2)
            applied += 1
        elif op == "adjust_kangjian":
            rot = math.radians(float(params.get("delta_deg", 0.0)))
            ca, sa = math.cos(rot), math.sin(rot)
            for i in idxs:
                for p in sts[i]["profile"]:
                    rx, ry = p["x"] - cx, p["y"] - cy
                    p["x"] = round(max(45.0, min(955.0, cx + rx * ca - ry * sa)), 2)
                    p["y"] = round(max(45.0, min(955.0, cy + rx * sa + ry * ca)), 2)
            applied += 1
        elif op == "tweak_pressure":
            flare = float(params.get("exit_flare", 1.0))
            for i in idxs:
                pr = sts[i]["profile"]
                n = len(pr)
                for k, p in enumerate(pr):
                    if k >= int(0.65 * n):
                        w = (k - 0.65 * n) / max(1.0, 0.35 * n)
                        sc = 1.0 + w * (flare - 1.0)
                        p["r"] = round(min(42.0, p["r"] * sc), 3)
                        if "left_r" in p:
                            p["left_r"] = round(min(44.0, p["left_r"] * sc), 3)
                        if "right_r" in p:
                            p["right_r"] = round(min(44.0, p["right_r"] * sc), 3)
            applied += 1
    if applied > 0:
        for st in sts:
            st["bezier_nodes"] = syn.build_bezier_nodes(st["profile"])
        glyph["delta_override_applied"] = applied
    return glyph, applied


_CAT_MASTER_CACHE = {}
_MASTER_STROKE_CACHE = {}
_FP_BANK_CACHE = {}
_COPY_A_CACHE = None
_DEFECT_FB_CACHE = None


def normalize_script_category(script_family):
    if script_family == "shoujin":
        return "kai", "shoujin_under_kai"
    if script_family in ("kai", "running", "cursive", "clerical", "seal"):
        return script_family, None
    return "kai", None


def load_category_master_skeleton(script_family):
    """Load 5-category master skeleton (or Shoujin substyle under Kai) from os/layer0_categories/."""
    if not script_family:
        return None
    if script_family in _CAT_MASTER_CACHE:
        return _CAT_MASTER_CACHE[script_family]
    cat, substyle = normalize_script_category(script_family)
    if substyle:
        cp = ROOT / "os" / "layer0_categories" / "substyles" / f"{substyle}.master_skeleton.json"
        if cp.exists():
            data = json.loads(cp.read_text(encoding="utf-8"))
            _CAT_MASTER_CACHE[script_family] = data
            return data
    cp = ROOT / "os" / "layer0_categories" / f"{cat}.master_skeleton.json"
    if not cp.exists():
        _CAT_MASTER_CACHE[script_family] = None
        return None
    data = json.loads(cp.read_text(encoding="utf-8"))
    _CAT_MASTER_CACHE[script_family] = data
    return data


def load_master_stroke_bank(cid):
    """Load calligrapher's private master stroke bank (os/layer1/master_strokes/<cid>.strokes.json)."""
    if not cid:
        return None
    if cid in _MASTER_STROKE_CACHE:
        return _MASTER_STROKE_CACHE[cid]
    fp = ROOT / "os" / "layer1" / "master_strokes" / f"{cid}.strokes.json"
    data = json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else None
    _MASTER_STROKE_CACHE[cid] = data
    return data


def load_feature_point_bank(cid):
    """Load calligrapher's explicit 3-layer feature-point bank (os/layer1/feature_points/<cid>.keypoints.json)."""
    if not cid:
        return None
    if cid in _FP_BANK_CACHE:
        return _FP_BANK_CACHE[cid]
    fp = ROOT / "os" / "layer1" / "feature_points" / f"{cid}.keypoints.json"
    data = json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else None
    _FP_BANK_CACHE[cid] = data
    return data


def load_copy_a_imitation_bank():
    """Load Stage-0 visual-vetted Copy-A imitation library (os/layer2/imitation_bank/copy_A_imitations.json)."""
    global _COPY_A_CACHE
    if _COPY_A_CACHE is not None:
        return _COPY_A_CACHE
    fp = ROOT / "os" / "layer2" / "imitation_bank" / "copy_A_imitations.json"
    if not fp.exists():
        _COPY_A_CACHE = {}
        return _COPY_A_CACHE
    raw = json.loads(fp.read_text(encoding="utf-8"))
    idx = {}
    for cat, items in raw.get("by_category", {}).items():
        cat_map = {}
        for it in items:
            ch = it.get("char", "")
            if ch and ch not in cat_map:
                cat_map[ch] = it
        idx[cat] = cat_map
    _COPY_A_CACHE = idx
    return _COPY_A_CACHE


def load_defect_feedback():
    """Load Stage 5/6 defect feedback rules routed back into Stage 3/4 (os/layer2/defect_feedback.json)."""
    global _DEFECT_FB_CACHE
    if _DEFECT_FB_CACHE is not None:
        return _DEFECT_FB_CACHE
    fp = ROOT / "os" / "layer2" / "defect_feedback.json"
    _DEFECT_FB_CACHE = json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else {"char_adjustments": {}, "calligrapher_rules": {}}
    return _DEFECT_FB_CACHE


def calibrate_tier_a_consistency(g, fp_bank, strength=0.35):
    """
    Calibrated Tier-A Visual Consistency Gate:
    Rather than blind verbatim pass-through, gently aligns authentic exemplar optical centroid,
    scale span, and stroke-width distribution toward the calligrapher's aggregate keypoint norms
    so authentic and synthesized glyphs share unified visual rhythm.
    """
    if not g or not g.get("strokes") or not fp_bank:
        return g
    agg = fp_bank.get("aggregate_stats", {})
    xs, ys, rs = [], [], []
    for st in g["strokes"]:
        for pt in st.get("profile", []):
            xs.append(float(pt["x"]))
            ys.append(float(pt["y"]))
            rs.append(float(pt.get("r", 15.0)))
    if not xs:
        return g
    cx = (min(xs) + max(xs)) * 0.5
    cy = (min(ys) + max(ys)) * 0.5
    # Gentle centroid centering toward 500,500 (never distorts natural asymmetric composition)
    dx = (500.0 - cx) * (0.28 * strength)
    dy = (500.0 - cy) * (0.28 * strength)
    bw = max(1.0, max(xs) - min(xs))
    bh = max(1.0, max(ys) - min(ys))
    span = max(bw, bh)
    # Clamp extreme outlier optical size (tiny < 520 or oversized > 920)
    scale = 1.0
    if span < 520.0:
        scale = 1.0 + (620.0 / span - 1.0) * (0.45 * strength)
    elif span > 910.0:
        scale = 1.0 - (1.0 - 850.0 / span) * (0.45 * strength)

    for st in g["strokes"]:
        for pt in st.get("profile", []):
            nx = (float(pt["x"]) - cx) * scale + cx + dx
            ny = (float(pt["y"]) - cy) * scale + cy + dy
            pt["x"] = round(max(25.0, min(975.0, nx)), 2)
            pt["y"] = round(max(25.0, min(975.0, ny)), 2)
    g["tier_a_calibrated"] = True
    return g


def _classify_stroke_for_matching(pr):
    if len(pr) < 2:
        return "dian", 0.0, 0.0
    dx = float(pr[-1]["x"]) - float(pr[0]["x"])
    dy = float(pr[-1]["y"]) - float(pr[0]["y"])
    chord = math.hypot(dx, dy)
    ang = math.degrees(math.atan2(dy, dx)) if chord > 1e-3 else 0.0
    arc = sum(math.hypot(float(pr[i]["x"]) - float(pr[i - 1]["x"]), float(pr[i]["y"]) - float(pr[i - 1]["y"])) for i in range(1, len(pr)))
    if chord < 110.0 and 12.0 <= ang <= 80.0:
        return "dian", chord, ang
    if arc / max(1.0, chord) > 1.32:
        return "zhe", chord, ang
    if -24.0 <= ang <= 24.0 and chord >= 70.0:
        return "heng", chord, ang
    if 66.0 <= ang <= 114.0 and chord >= 70.0:
        return "shu", chord, ang
    if 114.0 < ang <= 168.0 and chord >= 65.0:
        return "pie", chord, ang
    if 24.0 < ang < 66.0 and chord >= 100.0:
        return "na", chord, ang
    if -68.0 <= ang < -24.0 and chord >= 45.0:
        return "ti", chord, ang
    return "complex", chord, ang


def apply_master_stroke_semantic_transfer(g, master_strokes, script_category="kai", weak_dna=False, blend=0.58):
    """
    Stroke-Semantic Correspondence Transfer (DTW / Cost-Matrix Matching):
    Matches each target glyph stroke to its closest semantic stroke exemplar in the calligrapher's
    private stroke bank (by class, chord length, angle, and curvature) and transfers the master's
    authentic d_perp residual and asymmetric r_left/r_right brush pressure envelope.
    """
    if not g or not master_strokes:
        return g, 0
    by_cls = master_strokes.get("by_stroke_class", {})
    if not by_cls:
        return g, 0

    eff_blend = blend * (0.88 if weak_dna else 1.0)
    matched_count = 0

    for st in g.get("strokes", []):
        pr = st.get("profile", [])
        if len(pr) < 4:
            continue
        s_cls, chord, ang = _classify_stroke_for_matching(pr)
        if chord < 28.0:
            continue
        pool = by_cls.get(s_cls) or []
        if not pool:
            continue

        # Semantic correspondence cost: angle diff + log chord-length ratio + authentic preference
        best = None
        best_cost = 1e9
        for cand in pool:
            c_ang = float(cand.get("angle_deg", ang))
            c_ch = max(20.0, float(cand.get("chord", chord)))
            ang_err = abs(ang - c_ang) / 45.0
            len_err = abs(math.log(max(0.25, min(4.0, chord / c_ch))))
            src_pen = 0.0 if cand.get("source_type") == "authentic" else 0.12
            cost = ang_err * 1.4 + len_err * 0.9 + src_pen
            if cost < best_cost:
                best_cost = cost
                best = cand
        if best is None or best_cost > 1.85:
            continue

        dp_ref = best.get("d_perp", [])
        rn_ref = best.get("r_norm", [])
        rl_ref = best.get("r_left_norm", rn_ref)
        rr_ref = best.get("r_right_norm", rn_ref)
        m_len = len(dp_ref)
        if m_len < 4:
            continue

        dx = float(pr[-1]["x"]) - float(pr[0]["x"])
        dy = float(pr[-1]["y"]) - float(pr[0]["y"])
        ux, uy = dx / chord, dy / chord
        nx, ny = -uy, ux
        x0, y0 = float(pr[0]["x"]), float(pr[0]["y"])
        r_mean = sum(float(pt.get("r", 15.0)) for pt in pr) / len(pr)
        n = len(pr)

        for i, pt in enumerate(pr):
            t = i / max(1, n - 1)
            idx_f = t * (m_len - 1)
            i0 = int(math.floor(idx_f))
            i1 = min(m_len - 1, i0 + 1)
            w = idx_f - i0
            d_ref = (dp_ref[i0] * (1.0 - w) + dp_ref[i1] * w) * chord
            r_ref = (rn_ref[i0] * (1.0 - w) + rn_ref[i1] * w) * r_mean
            rl_v = (rl_ref[i0] * (1.0 - w) + rl_ref[i1] * w) * r_mean
            rr_v = (rr_ref[i0] * (1.0 - w) + rr_ref[i1] * w) * r_mean

            tx = x0 + t * chord * ux + d_ref * nx
            ty = y0 + t * chord * uy + d_ref * ny
            # Keep endpoints anchored for topology integrity
            ep_w = math.sin(math.pi * t)
            sb = eff_blend * (0.25 + 0.75 * ep_w)
            pt["x"] = round(float(pt["x"]) * (1.0 - sb) + tx * sb, 2)
            pt["y"] = round(float(pt["y"]) * (1.0 - sb) + ty * sb, 2)
            new_r = max(4.0, min(46.0, float(pt.get("r", r_mean)) * (1.0 - 0.62 * eff_blend) + r_ref * (0.62 * eff_blend)))
            pt["r"] = round(new_r, 3)
            pt["r_left"] = round(max(3.5, min(46.0, rl_v * (0.62 * eff_blend) + new_r * (1.0 - 0.62 * eff_blend))), 3)
            pt["r_right"] = round(max(3.5, min(46.0, rr_v * (0.62 * eff_blend) + new_r * (1.0 - 0.62 * eff_blend))), 3)
        matched_count += 1

    return g, matched_count


def apply_running_cursive_modeling(g, script_category):
    """
    Independent Running / Cursive Modeling:
      - Cursive: never applies Kai H/V clamping; performs subtle stroke reduction on redundant short ticks
        and smooths continuous arc flow.
      - Running: inserts lawful hairline ligature bridges (牵丝) between adjacent stroke exit->entry pairs
        whose gap falls in [32, 96] px along natural writing flow.
    """
    if not g or script_category not in ("running", "cursive"):
        return g
    sts = g.get("strokes", [])
    if len(sts) < 2:
        return g

    if script_category == "cursive":
        # Stroke reduction (省笔) on tiny redundant dots when dense, keeping major expressive arcs
        kept = []
        for idx, st in enumerate(sts):
            pr = st.get("profile", [])
            if len(pr) < 2:
                continue
            arc = sum(math.hypot(float(pr[i]["x"]) - float(pr[i - 1]["x"]), float(pr[i]["y"]) - float(pr[i - 1]["y"])) for i in range(1, len(pr)))
            if len(sts) >= 7 and arc < 45.0 and idx % 2 == 1:
                continue
            kept.append(st)
        if kept:
            g["strokes"] = kept
        g["running_cursive_mode"] = "cursive_continuous_reduction"
        return g

    # Running script: add subtle hairline ligature牵丝 bridges (max 2 per glyph for readability)
    bridges = []
    for i in range(len(sts) - 1):
        p1 = sts[i].get("profile", [])
        p2 = sts[i + 1].get("profile", [])
        if len(p1) < 2 or len(p2) < 2:
            continue
        x1, y1 = float(p1[-1]["x"]), float(p1[-1]["y"])
        x2, y2 = float(p2[0]["x"]), float(p2[0]["y"])
        gap = math.hypot(x2 - x1, y2 - y1)
        if 26.0 <= gap <= 132.0 and len(bridges) < 2:
            mx = (x1 + x2) * 0.5 + (y2 - y1) * 0.08
            my = (y1 + y2) * 0.5 - (x2 - x1) * 0.08
            bridges.append({
                "stroke_idx": len(sts) + len(bridges),
                "is_ligature_bridge": True,
                "profile": [
                    {"x": round(x1, 2), "y": round(y1, 2), "r": 5.5, "r_left": 5.5, "r_right": 5.5},
                    {"x": round(mx, 2), "y": round(my, 2), "r": 4.2, "r_left": 4.2, "r_right": 4.2},
                    {"x": round(x2, 2), "y": round(y2, 2), "r": 5.5, "r_left": 5.5, "r_right": 5.5},
                ],
            })
    if bridges:
        g["strokes"] = sts + bridges
    g["running_cursive_mode"] = f"running_ligatures_{len(bridges)}"
    return g


def apply_category_stroke_spine(g, cat_master, dna, blend=0.68):
    """Reshape strokes with the 5-category (or substyle) master stroke atoms & pressure envelope."""
    if not g or not cat_master:
        return g
    atoms = cat_master.get("stroke_atoms") or cat_master.get("master_stroke_atoms") or {}
    fam = cat_master.get("script_category") or cat_master.get("script_family") or "kai"
    if cat_master.get("substyle_id") == "shoujin_under_kai":
        fam_blend = 0.74
    else:
        fam_blend = {"clerical": 0.70, "kai": 0.65, "running": 0.56, "seal": 0.78, "cursive": 0.50}.get(fam, blend)

    for st in g.get("strokes", []):
        if st.get("is_ligature_bridge"):
            continue
        pr = st.get("profile", [])
        if len(pr) < 4:
            continue
        dx = float(pr[-1]["x"]) - float(pr[0]["x"])
        dy = float(pr[-1]["y"]) - float(pr[0]["y"])
        chord = math.hypot(dx, dy)
        if chord < 30.0:
            continue
        arc = sum(math.hypot(float(pr[i]["x"]) - float(pr[i - 1]["x"]), float(pr[i]["y"]) - float(pr[i - 1]["y"])) for i in range(1, len(pr)))
        if arc / max(chord, 1e-6) > 1.30:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        st_key = None
        if chord < 110.0 and 15.0 <= ang <= 75.0:
            st_key = "dian"
        elif -24.0 <= ang <= 24.0 and chord >= 70.0:
            st_key = "heng"
        elif 66.0 <= ang <= 114.0 and chord >= 70.0:
            st_key = "shu"
        elif 114.0 < ang <= 165.0 and chord >= 65.0:
            st_key = "pie"
        elif 24.0 < ang < 66.0 and chord >= 100.0:
            st_key = "na"
        elif -65.0 <= ang < -24.0 and chord >= 45.0:
            st_key = "ti"
        if not st_key or st_key not in atoms:
            continue
        atom = atoms[st_key]
        if atom.get("sample_count", 0) < 3:
            continue
        dp_ref = atom.get("d_perp_mean") or atom.get("d_perp") or atom.get("d_perp_norm")
        re_ref = atom.get("r_norm_mean") or atom.get("r_norm") or atom.get("r_env_norm")
        if not dp_ref or not re_ref:
            continue
        m_len = len(dp_ref)
        ux, uy = dx / chord, dy / chord
        nx, ny = -uy, ux
        x0, y0 = float(pr[0]["x"]), float(pr[0]["y"])
        r_mean = sum(float(pt.get("r", 15.0)) for pt in pr) / len(pr)

        n = len(pr)
        for i, pt in enumerate(pr):
            t = i / max(1, n - 1)
            idx_f = t * (m_len - 1)
            i0 = int(math.floor(idx_f))
            i1 = min(m_len - 1, i0 + 1)
            w = idx_f - i0
            d_ref = (dp_ref[i0] * (1.0 - w) + dp_ref[i1] * w) * chord
            r_ref = (re_ref[i0] * (1.0 - w) + re_ref[i1] * w) * r_mean

            tx = x0 + t * chord * ux + d_ref * nx
            ty = y0 + t * chord * uy + d_ref * ny
            pt["x"] = round(float(pt["x"]) * (1.0 - fam_blend) + tx * fam_blend, 2)
            pt["y"] = round(float(pt["y"]) * (1.0 - fam_blend) + ty * fam_blend, 2)
            new_r = max(4.0, min(46.0, float(pt.get("r", r_mean)) * (1.0 - 0.55 * fam_blend) + r_ref * (0.55 * fam_blend)))
            pt["r"] = round(new_r, 3)
            if "r_left" in pt:
                pt["r_left"] = round(new_r * 1.03, 3)
            if "r_right" in pt:
                pt["r_right"] = round(new_r * 0.97, 3)

    # Thin-stroke enclosure corner closure (only on orthodox regular scripts, never cursive)
    if fam not in ("cursive",):
        sts = g.get("strokes", [])
        all_rs = [float(p.get("r", 18.0)) for s in sts for p in s.get("profile", [])]
        if all_rs and (sum(all_rs) / len(all_rs)) < 18.5:
            vert_tops = []
            for idx, s in enumerate(sts):
                pr = s.get("profile", [])
                if len(pr) >= 2:
                    sdx = float(pr[-1]["x"]) - float(pr[0]["x"])
                    sdy = float(pr[-1]["y"]) - float(pr[0]["y"])
                    if sdy > 140.0 and abs(sdx) < sdy * 0.35:
                        vert_tops.append((idx, float(pr[0]["x"]), float(pr[0]["y"])))
            for idx, s in enumerate(sts):
                pr = s.get("profile", [])
                if len(pr) < 3:
                    continue
                seg_dx = float(pr[min(3, len(pr) - 1)]["x"]) - float(pr[0]["x"])
                seg_dy = float(pr[min(3, len(pr) - 1)]["y"]) - float(pr[0]["y"])
                if seg_dx > 45.0 and abs(seg_dy) < seg_dx * 0.65:
                    for v_idx, vx, vy in vert_tops:
                        if v_idx == idx:
                            continue
                        gap_x = float(pr[0]["x"]) - vx
                        gap_y = float(pr[0]["y"]) - vy
                        if 18.0 < gap_x < 85.0 and -35.0 < gap_y < 55.0:
                            shift_x = -(gap_x - 10.0) * 0.72
                            shift_y = -(gap_y - 8.0) * 0.40
                            n_pull = min(4, len(pr) - 1)
                            for k in range(n_pull):
                                w_pull = 1.0 - (k / float(n_pull))
                                pr[k]["x"] = round(float(pr[k]["x"]) + shift_x * w_pull, 2)
                                pr[k]["y"] = round(float(pr[k]["y"]) + shift_y * w_pull, 2)
                            break
    return g


def score_candidate_against_master(g, fp_bank, script_category):
    """
    Visual-Agent-aligned pairwise scoring heuristic across 4 dimensions:
      - Structure (bbox balance, optical centroid, 中宫)
      - Brushwork (stroke-width contrast, no bloated/broken strokes)
      - Style Fidelity (扛肩 & 中宫 match to master's aggregate keypoints)
      - Readability (non-empty strokes, sane ink coverage)
    """
    if not g or not g.get("strokes"):
        return 0.0, {"structure": 0.0, "brushwork": 0.0, "style": 0.0, "readability": 0.0}
    xs, ys, rs, kjs = [], [], [], []
    core, tot = 0, 0
    for st in g["strokes"]:
        pr = st.get("profile", [])
        if len(pr) < 2:
            continue
        pxs = [float(p["x"]) for p in pr]
        pys = [float(p["y"]) for p in pr]
        prs = [float(p.get("r", 15.0)) for p in pr]
        xs.extend(pxs); ys.extend(pys); rs.extend(prs)
        for px, py in zip(pxs, pys):
            tot += 1
            if 250.0 <= px <= 750.0 and 250.0 <= py <= 750.0:
                core += 1
        dx, dy = pxs[-1] - pxs[0], pys[-1] - pys[0]
        if math.hypot(dx, dy) >= 85.0:
            ang = math.degrees(math.atan2(dy, dx))
            if -24.0 <= ang <= 24.0:
                kjs.append(ang)
    if not xs:
        return 0.0, {"structure": 0.0, "brushwork": 0.0, "style": 0.0, "readability": 0.0}

    bw = max(1.0, max(xs) - min(xs))
    bh = max(1.0, max(ys) - min(ys))
    cx = (min(xs) + max(xs)) * 0.5
    cy = (min(ys) + max(ys)) * 0.5
    zg = core / max(1, tot)
    kj = sum(kjs) / len(kjs) if kjs else 0.0
    r_max = max(rs)
    r_min = min(rs)

    agg = (fp_bank or {}).get("aggregate_stats", {})
    tgt_kj = float(agg.get("kangjian_mean", -4.5 if script_category == "kai" else -2.0))
    tgt_zg = float(agg.get("zhonggong_mean", 0.70))

    struct_sc = max(55.0, 98.0 - 0.10 * math.hypot(cx - 500.0, cy - 500.0) - (12.0 if max(bw, bh) < 420 else 0.0))
    brush_sc = max(55.0, 96.0 - (14.0 if r_max > 45.0 else 0.0) - (10.0 if r_min < 3.5 else 0.0))
    style_sc = max(55.0, 97.0 - 2.4 * abs(kj - tgt_kj) - 45.0 * abs(zg - tgt_zg))
    read_sc = max(60.0, 96.0 - (15.0 if len(g["strokes"]) < 2 else 0.0))
    # Bonus for authentic master stroke / radical provenance
    tier = g.get("provenance_tier", "")
    prov_bonus = 3.2 if "copy_a" in tier else (2.4 if "radical" in tier else (1.6 if "master_stroke" in tier else 0.8))
    total = min(99.2, 0.28 * struct_sc + 0.26 * brush_sc + 0.28 * style_sc + 0.18 * read_sc + prov_bonus)
    return round(total, 2), {
        "structure": round(struct_sc, 1),
        "brushwork": round(brush_sc, 1),
        "style": round(style_sc, 1),
        "readability": round(read_sc, 1),
    }


def _stabilize_stage4_candidate(g, fp_bank, script_cat, weak_dna=False, cand_variant=0):
    """
    Stage 4 targeted visual stabilizer:
      - Kai / Clerical: clamp excessive heng tilt (扛肩) toward master's authentic kangjian_mean
        (fixes Ouyang Xun 天 -14.6° overshoot -> ~ -7.7°).
      - Weak-DNA Clerical: damp perpendicular wobble on horizontal strokes (fixes 赵之谦 漢 𦰩 wobble/collision).
      - Running: gently differentiate K=3 candidates with subtle lively slant/elasticity.
    """
    if not g or not g.get("strokes"):
        return g
    agg = (fp_bank or {}).get("aggregate_stats", {})
    tgt_kj = float(agg.get("kangjian_mean", -7.5 if script_cat == "kai" else -2.0))
    if script_cat == "kai":
        lo_kj, hi_kj = tgt_kj - 3.2, tgt_kj + 3.2
    elif script_cat == "clerical":
        lo_kj, hi_kj = max(-8.0, tgt_kj - 3.0), min(4.0, tgt_kj + 3.0)
    else:
        lo_kj, hi_kj = -18.0, 12.0

    for st in g.get("strokes", []):
        if st.get("is_ligature_bridge"):
            continue
        pr = st.get("profile", [])
        if len(pr) < 2:
            continue
        x0, y0 = float(pr[0]["x"]), float(pr[0]["y"])
        x1, y1 = float(pr[-1]["x"]), float(pr[-1]["y"])
        dx, dy = x1 - x0, y1 - y0
        chord = math.hypot(dx, dy)
        if chord < 85.0:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        if -24.0 <= ang <= 24.0:
            # Clamp excessive tilt on Kai / Clerical
            if script_cat in ("kai", "clerical"):
                target_ang = max(lo_kj, min(hi_kj, ang))
                delta_deg = target_ang - ang
                if abs(delta_deg) > 0.4:
                    rad = math.radians(delta_deg * (0.88 if script_cat == "kai" else 0.92))
                    ca, sa = math.cos(rad), math.sin(rad)
                    mx, my = (x0 + x1) * 0.5, (y0 + y1) * 0.5
                    for pt in pr:
                        rx, ry = float(pt["x"]) - mx, float(pt["y"]) - my
                        pt["x"] = round(mx + rx * ca - ry * sa, 2)
                        pt["y"] = round(my + rx * sa + ry * ca, 2)
                # Weak-DNA Clerical horizontal anti-wobble smoothing
                if script_cat == "clerical" and weak_dna and len(pr) >= 4:
                    nx0, ny0 = float(pr[0]["x"]), float(pr[0]["y"])
                    nx1, ny1 = float(pr[-1]["x"]), float(pr[-1]["y"])
                    ndx, ndy = nx1 - nx0, ny1 - ny0
                    nch = max(1e-6, math.hypot(ndx, ndy))
                    ux, uy = ndx / nch, ndy / nch
                    px, py = -uy, ux
                    for i in range(1, len(pr) - 1):
                        vx, vy = float(pr[i]["x"]) - nx0, float(pr[i]["y"]) - ny0
                        along = vx * ux + vy * uy
                        perp = vx * px + vy * py
                        # Keep gentle arch (capped) while stripping high-frequency wobble
                        perp_d = perp * 0.35
                        pr[i]["x"] = round(nx0 + along * ux + perp_d * px, 2)
                        pr[i]["y"] = round(ny0 + along * uy + perp_d * py, 2)

    # Differentiate Running script K=3 candidates slightly for authentic expressiveness
    if script_cat == "running" and cand_variant in (0, 1, 2):
        # variant 0: subtle upward momentum, variant 1: balanced + slight thicker-thinner contrast, variant 2: relaxed sweep
        tilt_deg = [-2.2, 0.0, 1.8][cand_variant]
        rad_mul = [0.96, 1.06, 1.00][cand_variant]
        if abs(tilt_deg) > 0.1 or abs(rad_mul - 1.0) > 0.01:
            rad = math.radians(tilt_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            for st in g.get("strokes", []):
                pr = st.get("profile", [])
                for pt in pr:
                    rx, ry = float(pt["x"]) - 500.0, float(pt["y"]) - 500.0
                    pt["x"] = round(500.0 + rx * ca - ry * sa, 2)
                    pt["y"] = round(500.0 + rx * sa + ry * ca, 2)
                    if not st.get("is_ligature_bridge"):
                        r0 = float(pt.get("r", 15.0))
                        pt["r"] = round(max(4.5, min(42.0, r0 * rad_mul)), 3)
    return g


def _score_candidates_batch_native(glyph_list, fp_bank, script_category):
    """Batch-score Stage 4 candidates using C++17 OpenMP kernel (falls back cleanly to Python if unavailable)."""
    n = len(glyph_list)
    if n == 0:
        return []
    try:
        import numpy as _np
        import mogu_native_accel as _na
        n_strokes = _np.zeros(n, dtype=_np.int32)
        cx = _np.zeros(n, dtype=_np.float64)
        cy = _np.zeros(n, dtype=_np.float64)
        bw = _np.zeros(n, dtype=_np.float64)
        bh = _np.zeros(n, dtype=_np.float64)
        zg = _np.zeros(n, dtype=_np.float64)
        kj = _np.zeros(n, dtype=_np.float64)
        r_min = _np.zeros(n, dtype=_np.float64)
        r_max = _np.zeros(n, dtype=_np.float64)
        prov_bonus = _np.zeros(n, dtype=_np.float64)
        agg = (fp_bank or {}).get("aggregate_stats", {})
        t_kj = float(agg.get("kangjian_mean", -4.5 if script_category == "kai" else -2.0))
        t_zg = float(agg.get("zhonggong_mean", 0.70))
        tgt_kj = _np.full(n, t_kj, dtype=_np.float64)
        tgt_zg = _np.full(n, t_zg, dtype=_np.float64)

        for i, g in enumerate(glyph_list):
            if not g or not g.get("strokes"):
                continue
            xs, ys, rs, kjs = [], [], [], []
            core, tot = 0, 0
            for st in g["strokes"]:
                pr = st.get("profile", [])
                if len(pr) < 2:
                    continue
                pxs = [float(p["x"]) for p in pr]
                pys = [float(p["y"]) for p in pr]
                prs = [float(p.get("r", 15.0)) for p in pr]
                xs.extend(pxs); ys.extend(pys); rs.extend(prs)
                for px, py in zip(pxs, pys):
                    tot += 1
                    if 250.0 <= px <= 750.0 and 250.0 <= py <= 750.0:
                        core += 1
                dx, dy = pxs[-1] - pxs[0], pys[-1] - pys[0]
                if math.hypot(dx, dy) >= 85.0:
                    ang = math.degrees(math.atan2(dy, dx))
                    if -24.0 <= ang <= 24.0:
                        kjs.append(ang)
            if not xs:
                continue
            n_strokes[i] = len(g["strokes"])
            bw[i] = max(1.0, max(xs) - min(xs))
            bh[i] = max(1.0, max(ys) - min(ys))
            cx[i] = (min(xs) + max(xs)) * 0.5
            cy[i] = (min(ys) + max(ys)) * 0.5
            zg[i] = core / max(1, tot)
            kj[i] = sum(kjs) / len(kjs) if kjs else 0.0
            r_max[i] = max(rs)
            r_min[i] = min(rs)
            tier = g.get("provenance_tier", "")
            prov_bonus[i] = 3.2 if "copy_a" in tier else (2.4 if "radical" in tier else (1.6 if "master_stroke" in tier else 0.8))

        os_, ob_, of_, or_, ot_ = _na.score_stage4_candidates_native(
            n_strokes, cx, cy, bw, bh, zg, kj, r_min, r_max, prov_bonus, tgt_kj, tgt_zg
        )
        return [
            (round(float(ot_[i]), 2), {
                "structure": round(float(os_[i]), 1),
                "brushwork": round(float(ob_[i]), 1),
                "style": round(float(of_[i]), 1),
                "readability": round(float(or_[i]), 1),
            })
            for i in range(n)
        ]
    except Exception:
        return [score_candidate_against_master(g, fp_bank, script_category) for g in glyph_list]




def _stage4_cand_geom(glyph):
    strokes = glyph.get("strokes", [])
    xs, ys, kjs = [], [], []
    for st in strokes:
        pr = st.get("profile", [])
        if len(pr) < 2:
            continue
        pxs = [float(p["x"]) for p in pr]
        pys = [float(p["y"]) for p in pr]
        xs.extend(pxs)
        ys.extend(pys)
        dx, dy = pxs[-1] - pxs[0], pys[-1] - pys[0]
        ch = math.hypot(dx, dy)
        if ch >= 90.0:
            ang = math.degrees(math.atan2(dy, dx))
            if -24.0 <= ang <= 20.0:
                kjs.append(ang)
    if not xs:
        return None
    bw = max(xs) - min(xs)
    bh = max(ys) - min(ys)
    if bw < 20.0 or bh < 20.0:
        return None
    return {
        "kj": float(np.median(kjs)) if kjs else 0.0,
        "cx": float(np.mean(xs)),
        "cy": float(np.mean(ys)),
        "center_err": math.hypot(float(np.mean(xs)) - 500.0, float(np.mean(ys)) - 500.0),
    }


def _stage4_preselect_guard(candidates, fp_bank, script_cat, cid):
    """Pre-emit Stage 4 intercept & auto-repair before handing winner to Stage 5 TTF compile."""
    actions = []
    valid = []
    for c in candidates:
        g = _stage4_cand_geom(c["glyph"])
        if g is None:
            actions.append(f"dropped_degenerate:{c.get('candidate_id', '?')}")
            continue
        c["_geom"] = g
        valid.append(c)
    if not valid:
        return candidates, actions

    valid.sort(key=lambda x: x["score"], reverse=True)
    agg = (fp_bank or {}).get("aggregate_stats", {}) if fp_bank else {}
    target_kj = float(agg.get("kangjian_mean", -3.0))
    # Clamp unreasonable target tilt for orthodox scripts
    if script_cat in ("kai", "clerical", "seal") and "shoujin" not in str(cid).lower():
        target_kj = max(-8.5, min(4.0, target_kj))

    if len(valid) >= 2 and (valid[0]["score"] - valid[1]["score"]) < 0.6:
        top_score = valid[0]["score"]
        tied = [c for c in valid if (top_score - c["score"]) < 0.6]
        prev_win = tied[0].get("candidate_id")
        tied.sort(key=lambda c: (abs(c["_geom"]["kj"] - target_kj) * 1.4 + c["_geom"]["center_err"] * 0.03))
        if tied[0].get("candidate_id") != prev_win:
            actions.append(f"tie_break_promoted:{tied[0].get('candidate_id')}")
        else:
            actions.append("tie_break_confirmed")
        valid = tied + [c for c in valid if (top_score - c["score"]) >= 0.6]

    winner = valid[0]["glyph"]
    wg = valid[0]["_geom"]
    # Orthodox straight-axis tilt clamp before Stage 5 compile (preserves shoujin/running/cursive slant)
    if script_cat in ("kai", "clerical", "seal") and "shoujin" not in str(cid).lower():
        kj = wg["kj"]
        max_abs = 10.8 if script_cat == "kai" else 9.0
        if abs(kj) > max_abs:
            target = max(-max_abs, min(max_abs, kj * 0.72))
            delta_rad = math.radians(target - kj)
            tan_d = math.tan(delta_rad)
            cy0 = wg["cy"]
            for st in winner.get("strokes", []):
                pr = st.get("profile", [])
                if len(pr) < 2:
                    continue
                dx = float(pr[-1]["x"]) - float(pr[0]["x"])
                dy = float(pr[-1]["y"]) - float(pr[0]["y"])
                if abs(dx) >= 85.0 and abs(dy) <= abs(dx) * 0.45:
                    mx = 0.5 * (float(pr[0]["x"]) + float(pr[-1]["x"]))
                    for pt in pr:
                        pt["y"] = round(max(10.0, min(990.0, float(pt["y"]) + (float(pt["x"]) - mx) * tan_d)), 2)
            actions.append(f"tilt_clamped:{kj:+.1f}->{target:+.1f}")

    for c in valid:
        c.pop("_geom", None)
    return valid, actions


def solve_character_multicandidate(ch, cid, chassis_map, mmh, dna, base, atom_bank, verbatim_map, rad_bank, overrides_map,
                                   exemplar_taming=0.45, synth_rhythm=0.35, use_overrides=True, use_category_master=True):
    """
    Generate K=3 candidates for missing characters (or calibrated Tier-A for authentic exemplars),
    rank pairwise against master keypoints & Copy-A reference, and return (winner_glyph, candidates_info).
    """
    raw_fam = dna.get("script_family", "kai")
    script_cat, substyle = normalize_script_category(raw_fam)
    fp_bank = load_feature_point_bank(cid)
    master_strokes = load_master_stroke_bank(cid)
    copy_a_bank = load_copy_a_imitation_bank()
    weak_dna = bool((fp_bank or {}).get("aggregate_stats", {}).get("weak_dna_mode", len(verbatim_map) <= 50))
    cat_master = load_category_master_skeleton(raw_fam) if use_category_master else None
    crec = chassis_map.get(ch)
    tps_layout = get_tps_layout(cid, verbatim_map, chassis_map)

    # Tier A: Authentic exemplar with mandatory visual consistency calibration (never blind pass-through)
    if ch in verbatim_map:
        g = copy.deepcopy(verbatim_map[ch])
        g["provenance_tier"] = "tier_a_calibrated_exemplar"
        sp_a = syn.resolve_synthesis_profile(dna=dna, base=base, atom_bank=atom_bank)
        raw_r = float(atom_bank.get("glyph_r_median_u", 0.0)) if atom_bank else 0.0
        t_r = max(float(sp_a.get("r_floor", 10.0)), min(float(sp_a.get("r_max", 32.0)), raw_r)) if raw_r > 0 else None
        apply_homogenization(g, is_exemplar=True, exemplar_taming=exemplar_taming, synth_rhythm=0.0, target_r=t_r, synth_profile=sp_a)
        calibrate_tier_a_consistency(g, fp_bank, strength=0.38)
        if use_overrides and ch in overrides_map:
            apply_semantic_delta_override(g, overrides_map[ch])
        sc, dims = score_candidate_against_master(g, fp_bank, script_cat)
        return g, [{"candidate_id": "TierA_Calibrated", "score": sc, "dims": dims, "selected": True, "glyph": g}]

    candidates = []

    # Candidate 1: Master Private Radical + Master Private Stroke Semantic Transfer (skip radical grafting on cursive!)
    if script_cat != "cursive" and crec and rad_bank:
        g1 = assemble_from_radical_bank(ch, crec, rad_bank, dna, chassis_map=chassis_map, mmh=mmh, atom_bank=atom_bank, base=base, tps_layout=tps_layout)
        if g1 is not None:
            g1, m_cnt = apply_master_stroke_semantic_transfer(g1, master_strokes, script_cat, weak_dna=weak_dna, blend=0.52)
            if script_cat == "running":
                g1 = apply_running_cursive_modeling(g1, script_cat)
            apply_homogenization(g1, is_exemplar=False, exemplar_taming=0.0, synth_rhythm=synth_rhythm)
            _stabilize_stage4_candidate(g1, fp_bank, script_cat, weak_dna=weak_dna, cand_variant=0)
            g1["provenance_tier"] = f"c1_master_radical_stroke_m{m_cnt}"
            sc1, d1 = score_candidate_against_master(g1, fp_bank, script_cat)
            candidates.append({"candidate_id": "C1_MasterRadical+Stroke", "score": sc1, "dims": d1, "glyph": g1})

    # Candidate 2: 5-Category Skeleton + Stroke-Semantic DTW Master Brushwork + Keypoint Control
    g2 = syn.synthesize_glyph(ch, mmh, dna, base, atom_bank, verbatim_map={}, chassis_rec=crec)
    if g2 is not None:
        if cat_master:
            g2 = apply_category_stroke_spine(g2, cat_master, dna, blend=0.55 if not weak_dna else 0.72)
        g2, m_cnt2 = apply_master_stroke_semantic_transfer(g2, master_strokes, script_cat, weak_dna=weak_dna, blend=0.64)
        if script_cat in ("running", "cursive"):
            g2 = apply_running_cursive_modeling(g2, script_cat)
        apply_homogenization(g2, is_exemplar=False, exemplar_taming=0.0, synth_rhythm=synth_rhythm)
        _stabilize_stage4_candidate(g2, fp_bank, script_cat, weak_dna=weak_dna, cand_variant=1)
        g2["provenance_tier"] = f"c2_semantic_master_stroke_m{m_cnt2}"
        sc2, d2 = score_candidate_against_master(g2, fp_bank, script_cat)
        candidates.append({"candidate_id": "C2_SemanticDTW+Keypoint", "score": sc2, "dims": d2, "glyph": g2})

    # Candidate 3: Copy-A Imitation Patch (if available in category) OR Category-Anchored Balanced Synthesis
    copy_a_hit = (copy_a_bank.get(script_cat) or {}).get(ch)
    if copy_a_hit is not None:
        g3 = {"char": ch, "strokes": copy.deepcopy(copy_a_hit["strokes"])}
        g3, m_cnt3 = apply_master_stroke_semantic_transfer(g3, master_strokes, script_cat, weak_dna=weak_dna, blend=0.45)
        apply_homogenization(g3, is_exemplar=False, exemplar_taming=0.0, synth_rhythm=synth_rhythm * 0.7)
        _stabilize_stage4_candidate(g3, fp_bank, script_cat, weak_dna=weak_dna, cand_variant=2)
        g3["provenance_tier"] = f"c3_copy_a_patch_m{m_cnt3}"
        sc3, d3 = score_candidate_against_master(g3, fp_bank, script_cat)
        candidates.append({"candidate_id": "C3_CopyA_ImitationPatch", "score": sc3, "dims": d3, "glyph": g3})
    else:
        g3 = None
        if cat_master and cat_master.get("radicals") and script_cat != "cursive" and crec:
            cat_rb = {"radicals": cat_master["radicals"]}
            g3 = assemble_from_radical_bank(ch, crec, cat_rb, dna, chassis_map=chassis_map, mmh=mmh, atom_bank=atom_bank, base=base, tps_layout=tps_layout)
        if g3 is None:
            g3 = syn.synthesize_glyph(ch, mmh, dna, base, atom_bank, verbatim_map={}, chassis_rec=crec)
        if g3 is not None:
            if cat_master:
                g3 = apply_category_stroke_spine(g3, cat_master, dna, blend=0.75)
            g3, m_cnt3 = apply_master_stroke_semantic_transfer(g3, master_strokes, script_cat, weak_dna=weak_dna, blend=0.35)
            if script_cat in ("running", "cursive"):
                g3 = apply_running_cursive_modeling(g3, script_cat)
            apply_homogenization(g3, is_exemplar=False, exemplar_taming=0.0, synth_rhythm=synth_rhythm * 0.8)
            _stabilize_stage4_candidate(g3, fp_bank, script_cat, weak_dna=weak_dna, cand_variant=2)
            g3["provenance_tier"] = f"c3_5cat_anchored_m{m_cnt3}"
            sc3, d3 = score_candidate_against_master(g3, fp_bank, script_cat)
            candidates.append({"candidate_id": "C3_5CatAnchored", "score": sc3, "dims": d3, "glyph": g3})

    # Guarantee K=3 candidates when C1 radical bank didn't hit: add high-master-residual variant C1b
    if len(candidates) < 3:
        g1b = syn.synthesize_glyph(ch, mmh, dna, base, atom_bank, verbatim_map={}, chassis_rec=crec)
        if g1b is not None:
            g1b, m_cnt1b = apply_master_stroke_semantic_transfer(g1b, master_strokes, script_cat, weak_dna=weak_dna, blend=0.80)
            if script_cat in ("running", "cursive"):
                g1b = apply_running_cursive_modeling(g1b, script_cat)
            apply_homogenization(g1b, is_exemplar=False, exemplar_taming=0.0, synth_rhythm=synth_rhythm)
            _stabilize_stage4_candidate(g1b, fp_bank, script_cat, weak_dna=weak_dna, cand_variant=0)
            g1b["provenance_tier"] = f"c1_master_stroke_heavy_m{m_cnt1b}"
            sc1b, d1b = score_candidate_against_master(g1b, fp_bank, script_cat)
            candidates.insert(0, {"candidate_id": "C1_MasterStrokeHeavy", "score": sc1b, "dims": d1b, "glyph": g1b})

    if not candidates:
        return None, []

    # Pairwise rank candidates via C++17 OpenMP batch scorer and select winner
    native_scores = _score_candidates_batch_native([c["glyph"] for c in candidates], fp_bank, script_cat)
    for c, (sc_n, d_n) in zip(candidates, native_scores):
        c["score"] = sc_n
        c["dims"] = d_n
    candidates, guard_actions = _stage4_preselect_guard(candidates, fp_bank, script_cat, cid)
    for idx, c in enumerate(candidates):
        c["selected"] = (idx == 0)

    winner = candidates[0]["glyph"]
    winner["weak_dna_mode"] = weak_dna
    winner["candidate_count"] = len(candidates)
    winner["selected_candidate"] = candidates[0]["candidate_id"]
    winner["pairwise_score"] = candidates[0]["score"]
    winner["stage4_guard_actions"] = guard_actions

    # Apply Stage 5->4 defect feedback adjustments if registered
    fb = load_defect_feedback()
    adj = (fb.get("char_adjustments") or {}).get(f"{cid}:{ch}")
    if adj and adj.get("r_scale"):
        rs_f = float(adj["r_scale"])
        for st in winner.get("strokes", []):
            for pt in st.get("profile", []):
                pt["r"] = round(max(4.0, min(44.0, float(pt.get("r", 15.0)) * rs_f)), 3)

    if use_overrides and ch in overrides_map:
        apply_semantic_delta_override(winner, overrides_map[ch])
    return winner, candidates


def solve_character(ch, cid, chassis_map, mmh, dna, base, atom_bank, verbatim_map, rad_bank, overrides_map,
                    exemplar_taming=0.45, synth_rhythm=0.35, use_overrides=True, use_category_master=True):
    winner, _ = solve_character_multicandidate(
        ch, cid, chassis_map, mmh, dna, base, atom_bank, verbatim_map, rad_bank, overrides_map,
        exemplar_taming=exemplar_taming, synth_rhythm=synth_rhythm,
        use_overrides=use_overrides, use_category_master=use_category_master,
    )
    return winner


def _load_ui_font(size, bold=False):
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ]
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_6pillar_proof(chassis_map, mmh):
    """Render a crisp 4-row visual proof demonstrating all 6 pillars across 3 scarce calligraphers + delta overrides."""
    # 18 chars: 4 real Nongfang exemplars + 4 Tier-B sub-char harvested + 2 IDS + 4 rare unseen + 4 Trad->Simp
    sample_chars = list("芳庭中風仲晴和烛柏梅舟鬼鹿革语铁门马")
    cids = [
        ("huizong_nongfang_scarce40", "1. 徽宗秾芳极小样本 (39字真迹 + 褚薛瘦硬基座): 真迹直通 | 亚字收割拼装 | 生僻推演 | 繁→简一致降维"),
        ("ouyangxun_jiuchenggong",    "2. 欧阳询九成宫 (53字真迹 + 欧楷基座): 同套底盘零改代码跨书家推演"),
        ("caoquan_clerical",          "3. 汉隶曹全碑 (43字真迹 + 汉隶基座): 同套底盘零改代码跨书体推演 (蚕头燕尾)"),
    ]

    f_title = _load_ui_font(18, bold=True)
    f_sub   = _load_ui_font(13, bold=False)
    f_row   = _load_ui_font(15, bold=True)

    TILE = 110
    W = TILE * len(sample_chars) + 40
    H = 92 + len(cids) * (TILE + 48) + (TILE + 58)
    im = Image.new("RGB", (W, H), (247, 243, 234))
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 76], fill=(28, 26, 24))
    dr.text((20, 12), "Mogu 墨骨书法操作系统 · 六大架构支柱端到端实测 (Layer 0 万字底盘 + 9 大书风基座 + 亚字级收割 + 排版同质化 + 无损 Delta 重放)", font=f_title, fill=(242, 232, 212))

    # Color legend bar
    lx = 20
    for col, lbl in [
        ((160, 45, 30), "红标 Tier-A: Layer 2 真迹原字直通 (经驯化校准)"),
        ((25, 115, 65), "绿标 Tier-B: 亚字级收割/跨位迁移拼装"),
        ((45, 85, 155), "蓝标 Tier-C: 书风基座 + 残差 DNA 推演 (零退回印刷楷体)"),
    ]:
        dr.rectangle([lx, 48, lx + 16, 60], fill=col)
        dr.text((lx + 22, 45), lbl, font=f_sub, fill=(215, 205, 190))
        lx += 395

    y = 90
    tier_colors = {
        "tier_a_verbatim_exemplar": (160, 45, 30),
        "tier_b_subchar_harvested": (25, 115, 65),
        "tier_b_partial_graft": (185, 110, 20),
        "tier_c_lineage_residual_atom": (45, 85, 155),
    }

    summary = {}
    for cid, label in cids:
        dna = json.loads((CALLIG_DIR / f"{cid}.json").read_text(encoding="utf-8"))
        base_id = dna.get("inherits_base", "base/tang_chu_slender").split("/")[-1]
        base = json.loads((BASES_DIR / f"{base_id}.json").read_text(encoding="utf-8"))
        vmap = load_verbatim_map(cid)
        eff_dna = empirical_bayes_dna(dna, base, len(vmap))
        atom_bank = syn.load_atom_bank(cid)
        rad_bank = load_radical_bank(cid)
        ov_map = load_overrides(cid)

        dr.text((20, y), label, font=f_row, fill=(130, 48, 28))
        y += 26
        tiers_cnt = {}
        for idx, ch in enumerate(sample_chars):
            g = solve_character(ch, cid, chassis_map, mmh, eff_dna, base, atom_bank, vmap, rad_bank, ov_map)
            if g:
                tile = syn.render_glyph_tile(g, size=TILE)
                im.paste(tile, (20 + idx * TILE, y))
                t = g.get("provenance_tier", "tier_c_lineage_residual_atom")
                tiers_cnt[t] = tiers_cnt.get(t, 0) + 1
                col = tier_colors.get(t, (100, 100, 100))
                dr.rectangle([20 + idx * TILE, y, 20 + (idx + 1) * TILE - 1, y + TILE - 1], outline=(215, 206, 190))
                dr.rectangle([20 + idx * TILE, y + TILE - 5, 20 + (idx + 1) * TILE - 1, y + TILE - 1], fill=col)
        summary[cid] = tiers_cnt
        y += TILE + 22

    # Row 4: Lossless Semantic Delta Override Before vs After on 之, 為, 風, 柏
    dr.text((20, y), "4. 无损语义级增量精修重放 (红框: 底层求解基线 | 绿框: 叠加 huizong_shoujin.delta.json — 之 / 為 / 風 / 柏)", font=f_row, fill=(130, 48, 28))
    y += 26
    cid = "huizong_shoujin_full"
    dna = json.loads((CALLIG_DIR / f"{cid}.json").read_text(encoding="utf-8"))
    base = json.loads((BASES_DIR / f"{dna['inherits_base'].split('/')[-1]}.json").read_text(encoding="utf-8"))
    vmap = load_verbatim_map(cid)
    eff_dna = empirical_bayes_dna(dna, base, len(vmap))
    atom_bank = syn.load_atom_bank(cid)
    rad_bank = load_radical_bank(cid)
    ov_map = load_overrides(cid)
    ov_applied = 0
    for k, ch in enumerate(["之", "為", "風", "柏"]):
        g_raw = solve_character(ch, cid, chassis_map, mmh, eff_dna, base, atom_bank, vmap, rad_bank, ov_map, use_overrides=False)
        g_ov  = solve_character(ch, cid, chassis_map, mmh, eff_dna, base, atom_bank, vmap, rad_bank, ov_map, use_overrides=True)
        if g_ov and g_ov.get("delta_override_applied", 0) > 0:
            ov_applied += 1
        bx = 20 + k * (TILE * 2 + 24)
        im.paste(syn.render_glyph_tile(g_raw, size=TILE), (bx, y))
        im.paste(syn.render_glyph_tile(g_ov, size=TILE), (bx + TILE + 4, y))
        dr.rectangle([bx, y, bx + TILE - 1, y + TILE - 1], outline=(180, 70, 60))
        dr.rectangle([bx + TILE + 4, y, bx + 2 * TILE + 3, y + TILE - 1], outline=(30, 130, 65))

    out_p = ROOT / "assets/os_6pillar_proof.jpg"
    im.save(out_p, quality=93)
    print(f"Saved 6-pillar visual proof: {out_p} ({im.size})")
    print("Tier breakdown:", summary, "| delta_overrides_verified:", ov_applied)
    return out_p


def main():
    ap = argparse.ArgumentParser(description="Mogu 6-Pillar Calligraphy OS Engine")
    ap.add_argument("--calligrapher", default="huizong_nongfang_scarce40")
    ap.add_argument("--chars", default="")
    ap.add_argument("--taming", type=float, default=0.45)
    ap.add_argument("--rhythm", type=float, default=0.35)
    ap.add_argument("--proof", action="store_true", help="Render 6-pillar visual proof sheet")
    args = ap.parse_args()

    chassis_map = load_chassis_map()
    mmh = syn.load_mmh_medians()
    if args.proof or not args.chars:
        render_6pillar_proof(chassis_map, mmh)
    else:
        cid = args.calligrapher
        dna = json.loads((CALLIG_DIR / f"{cid}.json").read_text(encoding="utf-8"))
        base = json.loads((BASES_DIR / f"{dna['inherits_base'].split('/')[-1]}.json").read_text(encoding="utf-8"))
        vmap = load_verbatim_map(cid)
        eff_dna = empirical_bayes_dna(dna, base, len(vmap))
        atom_bank = syn.load_atom_bank(cid)
        rad_bank = load_radical_bank(cid)
        ov_map = load_overrides(cid)
        for ch in args.chars:
            g = solve_character(ch, cid, chassis_map, mmh, eff_dna, base, atom_bank, vmap, rad_bank, ov_map,
                                exemplar_taming=args.taming, synth_rhythm=args.rhythm)
            if g:
                print(f"{ch}: tier={g.get('provenance_tier')} strokes={len(g['strokes'])} delta={g.get('delta_override_applied', 0)}")


if __name__ == "__main__":
    main()
