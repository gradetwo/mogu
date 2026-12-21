#!/usr/bin/env python3
"""
Mogu Calligraphy OS — 4-Level Atomic Geometry Synthesizer & Visual Proof Renderer
100% standalone (stdlib + numpy + PIL + mogu_os_bootstrap).

4-Level Atomic Hierarchy:
  Level 0: Micro Brush-Tip Organs (entry_organ / body_organ / exit_organ)
  Level 1: Stroke Atom Bank (os/layer1/stroke_atoms/*.atoms.json)
  Level 2: Radical Bank + Verbatim Taming + Delta Overrides
  Level 3: Glyph Structure DNA (aspect ratio, zhonggong warp, zone-aware kangjian)

Demonstrates:
  1. Single-stroke (`heng`) organ anatomy across calligraphers + cross-calligrapher organ swap
  2. Scarce-sample full-glyph synthesis (39–53 glyphs -> unseen characters)
  3. Cross-calligrapher stroke-atom transfer & continuous interpolation (alpha in [0, 1])
"""
import copy
import json
import math
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import os as _os

ROOT = Path(__file__).resolve().parent.parent
OS_DIR = ROOT / "os"
ATOM_DIR = OS_DIR / "layer1" / "stroke_atoms"

def _resolve_mmh_path():
    env_p = _os.environ.get("MOGU_MMH_PATH")
    candidates = [
        Path(env_p) if env_p else None,
        ROOT / "registry" / "reference" / "graphics.txt",
        ROOT.parent / "artifacts" / "file_generation" / "ttl=63d" / "intermediate" / "shoujin_poc" / "data" / "graphics.txt",
    ]
    for c in candidates:
        if c and c.exists():
            return c
    return candidates[-1]

MMH_PATH = _resolve_mmh_path()
OUT_DIR = ROOT.parent / "artifacts" / "file_generation" / "ttl=63d" / "output"

FONT_REG_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

sys.path.insert(0, str(ROOT / "scripts"))
import mogu_os_bootstrap as boot


def load_font(size, bold=False):
    path = FONT_BOLD_PATH if bold else FONT_REG_PATH
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def load_mmh_medians():
    mmh = {}
    if Path(MMH_PATH).exists():
        with open(MMH_PATH, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                ch = obj.get("character")
                meds = obj.get("medians", [])
                if not ch or not meds:
                    continue
                sts, xs, ys = [], [], []
                for m in meds:
                    pts = [(float(p[0]), 900.0 - float(p[1])) for p in m]
                    if len(pts) >= 2:
                        sts.append(pts)
                        for x, y in pts:
                            xs.append(x)
                            ys.append(y)
                if not xs:
                    continue
                minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
                w, h = max(maxx - minx, 1.0), max(maxy - miny, 1.0)
                norm = [[((x - minx) / w, (y - miny) / h) for x, y in st] for st in sts]
                mmh[ch] = {"strokes": norm, "w": w, "h": h}
        return mmh

    # Self-contained Mogu fallback: build normalized medians directly from authentic corpora & radical banks
    def _ingest_strokes(ch, strokes):
        if len(ch) != 1 or ch in mmh:
            return
        sts, xs, ys = [], [], []
        for st in strokes:
            pr = st.get("profile", [])
            if len(pr) >= 2:
                pts = [(float(pt["x"]), float(pt["y"])) for pt in pr]
                sts.append(pts)
                for x, y in pts:
                    xs.append(x); ys.append(y)
        if not xs:
            return
        minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
        w, h = max(maxx - minx, 1.0), max(maxy - miny, 1.0)
        norm = [[((x - minx) / w, (y - miny) / h) for x, y in st] for st in sts]
        mmh[ch] = {"strokes": norm, "w": w, "h": h}

    def _corpus_priority(fp):
        n = fp.name
        if "kai" in n: return (0, n)
        if "shoujin_qianziwen" in n: return (1, n)
        if "shoujin_nongfang" in n: return (2, n)
        if "clerical" in n: return (3, n)
        if "running" in n: return (4, n)
        if "seal" in n: return (5, n)
        return (6, n)
    for fp in sorted((ROOT / "corpus").glob("*.jsonl"), key=_corpus_priority):
        if "cursive" in fp.name:
            continue
        with fp.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    g = json.loads(line)
                    _ingest_strokes(g.get("char", ""), g.get("strokes", []))
    for fp in sorted((ROOT / "os" / "layer2" / "radical_banks").glob("*.radicals.json")):
        obj = json.loads(fp.read_text(encoding="utf-8"))
        for rch, rdata in obj.get("radicals", {}).items():
            _ingest_strokes(rch, rdata.get("strokes", []))
    return mmh


def load_atom_bank(cid):
    p = ATOM_DIR / f"{cid}.atoms.json"
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def blend_atom_banks(bank_a, bank_b, alpha):
    """Continuously interpolate two calligraphers' Stroke Atom Banks (alpha=0 -> A, alpha=1 -> B)."""
    out = copy.deepcopy(bank_a)
    out["calligrapher_id"] = f"blend_{bank_a['calligrapher_id']}_{bank_b['calligrapher_id']}_{int(round(alpha * 100))}"
    out["display_name"] = f"{bank_a['display_name']} ({int((1-alpha)*100)}%) + {bank_b['display_name']} ({int(alpha*100)}%)"
    out["glyph_r_median_u"] = (1.0 - alpha) * bank_a["glyph_r_median_u"] + alpha * bank_b["glyph_r_median_u"]

    all_classes = set(bank_a["atoms"].keys()) | set(bank_b["atoms"].keys())
    blended_atoms = {}
    for cls in all_classes:
        a = bank_a["atoms"].get(cls) or bank_a["atoms"].get("heng")
        b = bank_b["atoms"].get(cls) or bank_b["atoms"].get("heng")
        r_curve = [(1.0 - alpha) * ra + alpha * rb for ra, rb in zip(a["r_curve_32"], b["r_curve_32"])]
        asym_curve = [(1.0 - alpha) * xa + alpha * xb for xa, xb in zip(a["asym_curve_32"], b["asym_curve_32"])]

        def blend_dict(da, db):
            res = {}
            for k in da:
                if isinstance(da[k], (int, float)) and isinstance(db.get(k), (int, float)):
                    res[k] = round((1.0 - alpha) * da[k] + alpha * db[k], 4)
                else:
                    res[k] = da[k] if alpha < 0.5 else db.get(k, da[k])
            return res

        blended_atoms[cls] = {
            "count": int(round((1.0 - alpha) * a["count"] + alpha * b["count"])),
            "r_median_u": round((1.0 - alpha) * a["r_median_u"] + alpha * b["r_median_u"], 3),
            "entry_organ": blend_dict(a["entry_organ"], b["entry_organ"]),
            "body_organ": blend_dict(a["body_organ"], b["body_organ"]),
            "exit_organ": blend_dict(a["exit_organ"], b["exit_organ"]),
            "r_curve_32": [round(v, 4) for v in r_curve],
            "asym_curve_32": [round(v, 4) for v in asym_curve],
        }
    out["atoms"] = blended_atoms
    return out


def compose_custom_atom(entry_atom, body_atom, exit_atom):
    """Organ-level graft: splice entry_organ from A, body_organ from B, exit_organ from C."""
    e_curve = np.array(entry_atom["r_curve_32"], dtype=float)
    b_curve = np.array(body_atom["r_curve_32"], dtype=float)
    x_curve = np.array(exit_atom["r_curve_32"], dtype=float)

    e_asym = np.array(entry_atom["asym_curve_32"], dtype=float)
    b_asym = np.array(body_atom["asym_curve_32"], dtype=float)
    x_asym = np.array(exit_atom["asym_curve_32"], dtype=float)

    # Smooth cosine-blended organ masks along s in [0, 1]
    s = np.linspace(0.0, 1.0, 32)
    w_entry = np.clip((0.26 - s) / 0.14, 0.0, 1.0)
    w_exit = np.clip((s - 0.72) / 0.14, 0.0, 1.0)
    w_entry = 0.5 - 0.5 * np.cos(np.pi * w_entry)
    w_exit = 0.5 - 0.5 * np.cos(np.pi * w_exit)
    w_body = np.clip(1.0 - w_entry - w_exit, 0.0, 1.0)
    w_sum = w_entry + w_body + w_exit
    w_entry /= w_sum
    w_body /= w_sum
    w_exit /= w_sum

    r_curve = w_entry * e_curve + w_body * b_curve + w_exit * x_curve
    asym_curve = w_entry * e_asym + w_body * b_asym + w_exit * x_asym

    return {
        "count": 1,
        "r_median_u": body_atom["r_median_u"],
        "entry_organ": copy.deepcopy(entry_atom["entry_organ"]),
        "body_organ": copy.deepcopy(body_atom["body_organ"]),
        "exit_organ": copy.deepcopy(exit_atom["exit_organ"]),
        "r_curve_32": [round(float(v), 4) for v in r_curve],
        "asym_curve_32": [round(float(v), 4) for v in asym_curve],
    }


def resample_xy(pts, k):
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


def classify_stroke(pts):
    dx, dy = pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]
    chord = math.hypot(dx, dy)
    arc = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
    if chord < 55.0:
        return "dian"
    if arc / max(chord, 1e-6) > 1.22:
        return "zhe_gou"
    ang = math.degrees(math.atan2(dy, dx))
    if abs(ang) <= 22.0:
        return "heng"
    if 68.0 <= ang <= 112.0:
        return "shu"
    if 112.0 < ang <= 165.0:
        return "pie"
    if 22.0 < ang < 68.0:
        return "na"
    if -65.0 <= ang < -22.0:
        return "ti"
    return "heng"


def blend_dna(dna, base):
    lam = float(dna.get("sample_stats", {}).get("residual_shrinkage_lambda", 1.0))
    if base is None:
        return copy.deepcopy(dna["structure"]), lam
    bs, ds = base["structure"], dna["structure"]
    eff = {
        "aspect_ratio_mean": (1.0 - lam) * bs["aspect_ratio_mean"] + lam * ds["aspect_ratio_mean"],
        "zhonggong_ratio": (1.0 - lam) * bs["zhonggong_ratio"] + lam * ds["zhonggong_ratio"],
        "kangjian_deg_mean": (1.0 - lam) * bs["kangjian_deg_mean"] + lam * ds["kangjian_deg_mean"],
        "kangjian_curve": ds.get("kangjian_curve", {
            "top_deg": ds["kangjian_deg_mean"],
            "mid_deg": ds["kangjian_deg_mean"],
            "bottom_deg": ds["kangjian_deg_mean"],
        }),
    }
    return eff, lam


def get_atom_for_class(atom_bank, cls):
    atoms = atom_bank.get("atoms", {})
    if cls in atoms:
        return atoms[cls]
    fallback_order = {
        "ti": ["heng", "pie"],
        "na": ["pie", "heng"],
        "zhe_gou": ["heng", "shu"],
        "dian": ["heng", "shu"],
    }
    for fb in fallback_order.get(cls, ["heng"]):
        if fb in atoms:
            return atoms[fb]
    return next(iter(atoms.values()))


def build_bezier_nodes(prof):
    """Build zero-drift quadratic/cubic anchor nodes matching mogu_qa invariants."""
    n = len(prof)
    if n < 2:
        return []
    step = max(1, (n - 1) // 3)
    idxs = list(range(0, n - 1, step)) + [n - 1]
    nodes = []
    for k, i in enumerate(idxs):
        p = [round(prof[i]["x"], 2), round(prof[i]["y"], 2)]
        node = {"p": p}
        if k > 0:
            ip = idxs[k - 1]
            im = (ip + i) // 2
            node["h_in"] = [round(prof[im]["x"], 2), round(prof[im]["y"], 2)]
        if k < len(idxs) - 1:
            inxt = idxs[k + 1]
            im = (i + inxt) // 2
            node["h_out"] = [round(prof[im]["x"], 2), round(prof[im]["y"], 2)]
        nodes.append(node)
    return nodes


# ---------------------------------------------------------------------------
# P0/P1 Data-Driven Synthesis Profile, Multi-Config Brush Carving & Variants
# ---------------------------------------------------------------------------

_DEFAULT_SYNTH_PROFILE = {
    "stance_box_w": 750.0,
    "stance_box_h": 760.0,
    "shear_scale": 0.75,
    "shear_clamp": [-7.0, 2.0],
    "zhonggong_target": 0.72,
    "zhonggong_gamma_strength": 0.55,
    "zhonggong_gamma_clamp": [0.90, 1.10],
    "r_min": 6.5,
    "r_max": 34.0,
    "r_scale": 1.0,
    "r_floor": 6.5,
    "density_base": 1.0,
    "density_knee": 5,
    "density_slope": 0.036,
    "density_min": 0.68,
    "bone_modulation": "kai_crisp",
    "yan_bu_shuang_fei": False,
    "entry_override": {},
    "exit_override": {},
    "target_gap_upm": 22.0,
    "optical_height_tol": 0.09,
    "primary_extension_pct": 0.04,
    "stacked_heng_compress": 0.95,
    "stacked_heng_rhythm": 0.03,
    "corner_bevel": 0.28,
    "chisel_angle_deg": 45.0,
    "shoulder_lift_u": 6.0,
    "lr_balance": -0.02,
}

_VARIANTS_CACHE = None


def load_calligraphic_variants():
    global _VARIANTS_CACHE
    if _VARIANTS_CACHE is not None:
        return _VARIANTS_CACHE
    vp = OS_DIR / "layer0" / "calligraphic_variants.json"
    if vp.exists():
        _VARIANTS_CACHE = json.loads(vp.read_text(encoding="utf-8"))
    else:
        _VARIANTS_CACHE = {"calligraphic_variants": {}, "trad_to_simp_radicals": {}}
    return _VARIANTS_CACHE


def resolve_synthesis_profile(dna=None, base=None, atom_bank=None):
    """Resolve synthesis parameters strictly from Layer 1 DNA/base JSON (zero hardcoded script checks)."""
    out = dict(_DEFAULT_SYNTH_PROFILE)
    if base and isinstance(base.get("synthesis_profile"), dict):
        out.update(base["synthesis_profile"])
    if dna and isinstance(dna.get("synthesis_profile"), dict):
        out.update(dna["synthesis_profile"])
    elif atom_bank and isinstance(atom_bank.get("synthesis_profile"), dict):
        out.update(atom_bank["synthesis_profile"])
    return out


# Multi-configuration parameterized brush-tip carving bank (replaces uniform 1D tube sweep):
#   heng: 5 configs, shu: 4 configs, pie: 4 configs, na: 4 configs, zhe_gou: 3 configs
BRUSH_CONFIG_BANK = {
    "heng": {
        "primary_long":   {"entry": "square_chisel", "exit": "heavy_dunbi",  "waist": 0.78, "entry_bulb": 0.28, "exit_bulb": 0.38, "arch_cap": 0.032, "tail_wave": 0.055},
        "primary_wave":   {"entry": "silkworm_head", "exit": "swallow_tail", "waist": 0.90, "entry_bulb": 0.26, "exit_bulb": 0.36, "arch_cap": 0.030, "tail_wave": 0.060},
        "frame_top":      {"entry": "square_chisel", "exit": "round_stop",   "waist": 0.86, "entry_bulb": 0.18, "exit_bulb": 0.20, "arch_cap": 0.025, "tail_wave": 0.0},
        "secondary_short":{"entry": "round_hidden",  "exit": "round_stop",   "waist": 0.92, "entry_bulb": 0.10, "exit_bulb": 0.14, "arch_cap": 0.018, "tail_wave": 0.0},
        "stacked_inner":  {"entry": "sharp_tip",     "exit": "round_stop",   "waist": 0.84, "entry_bulb": 0.06, "exit_bulb": 0.16, "arch_cap": 0.022, "tail_wave": 0.0},
    },
    "shu": {
        "central_needle": {"entry": "square_chisel", "exit": "needle_tip",   "waist": 0.80, "entry_bulb": 0.28, "exit_bulb": 0.0,  "arch_cap": 0.012, "tail_wave": 0.0},
        "central_dew":    {"entry": "square_chisel", "exit": "heavy_dunbi",  "waist": 0.82, "entry_bulb": 0.26, "exit_bulb": 0.32, "arch_cap": 0.015, "tail_wave": 0.0},
        "frame_left":     {"entry": "round_hidden",  "exit": "round_stop",   "waist": 0.90, "entry_bulb": 0.16, "exit_bulb": 0.18, "arch_cap": 0.018, "tail_wave": 0.0},
        "frame_right":    {"entry": "square_chisel", "exit": "heavy_dunbi",  "waist": 0.88, "entry_bulb": 0.22, "exit_bulb": 0.24, "arch_cap": 0.016, "tail_wave": 0.0},
    },
    "pie": {
        "primary_long":   {"entry": "square_chisel", "exit": "needle_tip",   "waist": 0.86, "entry_bulb": 0.24, "exit_bulb": 0.0,  "arch_cap": 0.040, "tail_wave": 0.0},
        "vertical_pie":   {"entry": "round_hidden",  "exit": "needle_tip",   "waist": 0.88, "entry_bulb": 0.18, "exit_bulb": 0.0,  "arch_cap": 0.028, "tail_wave": 0.0},
        "short_flat":     {"entry": "square_chisel", "exit": "sharp_tip",    "waist": 0.90, "entry_bulb": 0.16, "exit_bulb": 0.0,  "arch_cap": 0.020, "tail_wave": 0.0},
        "secondary_light":{"entry": "sharp_tip",     "exit": "needle_tip",   "waist": 0.82, "entry_bulb": 0.08, "exit_bulb": 0.0,  "arch_cap": 0.025, "tail_wave": 0.0},
    },
    "na": {
        "primary_diag":   {"entry": "sharp_tip",     "exit": "swallow_tail", "waist": 0.86, "entry_bulb": 0.0,  "exit_bulb": 0.36, "arch_cap": 0.042, "tail_wave": 0.055},
        "flat_carrier":   {"entry": "round_hidden",  "exit": "swallow_tail", "waist": 0.88, "entry_bulb": 0.12, "exit_bulb": 0.40, "arch_cap": 0.036, "tail_wave": 0.060},
        "reverse_na":     {"entry": "round_hidden",  "exit": "heavy_dunbi",  "waist": 0.92, "entry_bulb": 0.14, "exit_bulb": 0.30, "arch_cap": 0.030, "tail_wave": 0.0},
        "secondary_dot":  {"entry": "sharp_tip",     "exit": "heavy_dunbi",  "waist": 0.95, "entry_bulb": 0.0,  "exit_bulb": 0.28, "arch_cap": 0.015, "tail_wave": 0.0},
    },
    "zhe_gou": {
        "frame_shoulder": {"entry": "square_chisel", "exit": "hook_flick",   "waist": 0.84, "entry_bulb": 0.24, "exit_bulb": 0.22, "arch_cap": 0.020, "tail_wave": 0.0},
        "box_corner":     {"entry": "round_hidden",  "exit": "round_stop",   "waist": 0.90, "entry_bulb": 0.14, "exit_bulb": 0.20, "arch_cap": 0.015, "tail_wave": 0.0},
        "floating_hook":  {"entry": "sharp_tip",     "exit": "hook_flick",   "waist": 0.80, "entry_bulb": 0.08, "exit_bulb": 0.24, "arch_cap": 0.032, "tail_wave": 0.0},
    },
}


def classify_stroke_roles(raw_strokes, classes, major_heng_idx):
    """Decouple strokes into primary, frame, and secondary roles for component-aware bone reconstruction."""
    if not raw_strokes:
        return []
    xs = [p[0] for st in raw_strokes for p in st]
    ys = [p[1] for st in raw_strokes for p in st]
    gx0, gx1 = min(xs), max(xs)
    gy0, gy1 = min(ys), max(ys)
    gw, gh = max(gx1 - gx0, 1.0), max(gy1 - gy0, 1.0)
    lens = [math.hypot(st[-1][0] - st[0][0], st[-1][1] - st[0][1]) for st in raw_strokes]
    max_len = max(lens) if lens else 1.0

    roles = []
    for i, (st, cls, slen) in enumerate(zip(raw_strokes, classes, lens)):
        cx = (float(np.mean([p[0] for p in st])) - gx0) / gw
        cy = (float(np.mean([p[1] for p in st])) - gy0) / gh
        if i == major_heng_idx or (cls == "na" and slen > 0.42 * max_len) or (cls == "pie" and slen > 0.68 * max_len):
            roles.append("primary")
        elif (cls == "shu" and (cx < 0.28 or cx > 0.72)) or (cls == "zhe_gou" and slen > 0.45 * max_len) or (cls == "heng" and cy < 0.24 and slen > 0.48 * max_len):
            roles.append("frame")
        else:
            roles.append("secondary")
    return roles


def _pick_brush_config(cls, role, bone_mod, is_major_heng, stroke_len, max_len, cx_norm, cy_norm):
    if cls == "heng":
        if is_major_heng:
            return BRUSH_CONFIG_BANK["heng"]["primary_wave" if bone_mod == "clerical_wave" else "primary_long"]
        if role == "frame" or cy_norm < 0.25:
            return BRUSH_CONFIG_BANK["heng"]["frame_top"]
        if stroke_len < 0.45 * max_len:
            return BRUSH_CONFIG_BANK["heng"]["secondary_short"]
        return BRUSH_CONFIG_BANK["heng"]["stacked_inner"]
    if cls == "shu":
        if 0.36 <= cx_norm <= 0.64 and stroke_len > 0.58 * max_len:
            return BRUSH_CONFIG_BANK["shu"]["central_needle" if bone_mod == "kai_crisp" else "central_dew"]
        return BRUSH_CONFIG_BANK["shu"]["frame_left" if cx_norm < 0.5 else "frame_right"]
    if cls == "pie":
        if role == "primary":
            return BRUSH_CONFIG_BANK["pie"]["primary_long"]
        if stroke_len < 0.35 * max_len:
            return BRUSH_CONFIG_BANK["pie"]["short_flat"]
        if cx_norm > 0.40:
            return BRUSH_CONFIG_BANK["pie"]["vertical_pie"]
        return BRUSH_CONFIG_BANK["pie"]["secondary_light"]
    if cls == "na":
        if bone_mod == "clerical_wave" or stroke_len > 0.52 * max_len:
            return BRUSH_CONFIG_BANK["na"]["flat_carrier" if stroke_len > 0.62 * max_len else "primary_diag"]
        if stroke_len < 0.32 * max_len:
            return BRUSH_CONFIG_BANK["na"]["secondary_dot"]
        return BRUSH_CONFIG_BANK["na"]["reverse_na"]
    if cls == "zhe_gou":
        if role == "frame":
            return BRUSH_CONFIG_BANK["zhe_gou"]["frame_shoulder"]
        if stroke_len < 0.38 * max_len:
            return BRUSH_CONFIG_BANK["zhe_gou"]["box_corner"]
        return BRUSH_CONFIG_BANK["zhe_gou"]["floating_hook"]
    return {"entry": "round_hidden", "exit": "round_stop", "waist": 0.90, "entry_bulb": 0.14, "exit_bulb": 0.16, "arch_cap": 0.025, "tail_wave": 0.0}


def apply_bone_reconstruction(raw_strokes, classes, roles, synth_profile, ch=None, variants_data=None, chassis_rec=None):
    """
    Component-aware structural bone reconstruction + Layer 0 calligraphic variant &
    trad->simp geometric dimensionality reduction (zero printing-Kai lock-in).
    """
    if not raw_strokes:
        return raw_strokes, []

    applied_variants = []
    ext_pct = float(synth_profile.get("primary_extension_pct", 0.04))
    heng_comp = float(synth_profile.get("stacked_heng_compress", 0.95))
    heng_rhythm = float(synth_profile.get("stacked_heng_rhythm", 0.03))
    shoulder_lift = float(synth_profile.get("shoulder_lift_u", 6.0))
    lr_bal = float(synth_profile.get("lr_balance", -0.02))

    # Collect active calligraphic variants & trad->simp radicals on whole char + IDS components
    active_var_keys = set()
    active_simp_keys = set()
    if variants_data:
        cv = variants_data.get("calligraphic_variants", {})
        raw_t2s = variants_data.get("trad_to_simp_radicals", [])
        if isinstance(raw_t2s, list):
            t2s = {item["trad"]: item["simp"] for item in raw_t2s if isinstance(item, dict) and "trad" in item and "simp" in item}
            s2t = {item["simp"]: item["trad"] for item in raw_t2s if isinstance(item, dict) and "trad" in item and "simp" in item}
        elif isinstance(raw_t2s, dict):
            t2s = raw_t2s
            s2t = {v: k for k, v in raw_t2s.items() if isinstance(v, str)}
        else:
            t2s, s2t = {}, {}
        check_chars = [ch] if ch else []
        if chassis_rec:
            for c in chassis_rec.get("components", []):
                rc = c.get("radical")
                if rc:
                    check_chars.append(rc)
        for tc in check_chars:
            if tc in cv and tc not in active_var_keys:
                active_var_keys.add(tc)
                applied_variants.append(cv[tc].get("variant_id", tc))
            if tc in t2s and tc not in active_simp_keys:
                active_simp_keys.add(tc)
                applied_variants.append(f"t2s:{tc}->{t2s[tc]}")
            elif tc in s2t and tc not in active_simp_keys:
                active_simp_keys.add(tc)
                applied_variants.append(f"s2t:{tc}<-{s2t[tc]}")

    # Compute global glyph bounding box for normalized structural coordinates
    xs_all = [p[0] for st in raw_strokes for p in st]
    ys_all = [p[1] for st in raw_strokes for p in st]
    gx0, gx1 = min(xs_all), max(xs_all)
    gy0, gy1 = min(ys_all), max(ys_all)
    gw, gh = max(gx1 - gx0, 1.0), max(gy1 - gy0, 1.0)
    heng_indices = [idx for idx, c in enumerate(classes) if c == "heng"]
    n_heng = len(heng_indices)

    out = []
    heng_rank = 0
    for idx, (st, cls, role) in enumerate(zip(raw_strokes, classes, roles)):
        pts = [list(pt) for pt in st]
        if len(pts) >= 2:
            cx_n = (float(np.mean([p[0] for p in pts])) - gx0) / gw
            cy_n = (float(np.mean([p[1] for p in pts])) - gy0) / gh

            # 1) Left-tight / right-open calligraphic balance (e.g. Ouyang Xun 左收右放)
            #    Apply ONLY to horizontal structures (⿰ / ⿲); never shift symmetric vertical stacks (春) or enclosures (丙) off-axis!
            _struct_op = (chassis_rec or {}).get("structure_op", "")
            if abs(lr_bal) > 1e-4 and gw > 300.0 and _struct_op in ("⿰", "⿲"):
                for p in pts:
                    u = (p[0] - gx0) / gw
                    # Smooth quadratic warp pinning 0 and 1, shifting interior by lr_bal
                    u_new = u + lr_bal * 4.0 * u * (1.0 - u)
                    p[0] = max(48.0, min(952.0, gx0 + u_new * gw))

            # 2) Primary stroke directional radiation (长枪大戟 / 汉隶波磔)
            if role == "primary" and cls in ("heng", "na", "pie", "shu") and ext_pct > 0.0:
                dx = pts[-1][0] - pts[0][0]
                dy = pts[-1][1] - pts[0][1]
                ln = max(math.hypot(dx, dy), 1.0)
                ux, uy = dx / ln, dy / ln
                pad = min(32.0, ln * ext_pct * 0.65)
                pts[0][0] = max(46.0, min(954.0, pts[0][0] - ux * pad * 0.40))
                pts[0][1] = max(46.0, min(954.0, pts[0][1] - uy * pad * 0.40))
                pts[-1][0] = max(46.0, min(954.0, pts[-1][0] + ux * pad * 0.60))
                pts[-1][1] = max(46.0, min(954.0, pts[-1][1] + uy * pad * 0.60))

            # 3) Stacked-horizontal rhythm (alternating inner micro-compression & subtle tilt)
            elif role == "secondary" and cls == "heng":
                mx = 0.5 * (pts[0][0] + pts[-1][0])
                comp = heng_comp
                if n_heng >= 3:
                    comp *= (1.0 - heng_rhythm * (0.5 if (heng_rank % 2 == 0) else -0.35))
                pts = [[mx + (x - mx) * comp, y] for x, y in pts]

            # 4) Outer turning corner shoulder lift on zhe_gou (楷/瘦金 险劲方肩)
            if cls == "zhe_gou" and shoulder_lift > 0.5 and len(pts) >= 3:
                best_k, best_dot = -1, 1.0
                for k in range(1, len(pts) - 1):
                    v0x, v0y = pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]
                    v1x, v1y = pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]
                    n0, n1 = math.hypot(v0x, v0y), math.hypot(v1x, v1y)
                    if n0 > 12.0 and n1 > 12.0:
                        dt = (v0x * v1x + v0y * v1y) / (n0 * n1)
                        if dt < best_dot:
                            best_dot, best_k = dt, k
                if best_k > 0 and best_dot < 0.45:
                    pts[best_k][0] = min(950.0, pts[best_k][0] + shoulder_lift * 0.45)
                    pts[best_k][1] = max(48.0, pts[best_k][1] - shoulder_lift * 0.75)

            # 5) Real Geometric Calligraphic Variants (12 variants)
            if "辶" in active_var_keys and cls in ("na", "heng") and cy_n > 0.62:
                # Sweeping lower wave carrier (平捺一波三折伸展承托)
                pts[-1][0] = min(952.0, pts[-1][0] + gw * 0.06)
                pts[-1][1] = min(948.0, pts[-1][1] + gh * 0.02)
            if "艹" in active_var_keys and cls == "heng" and cy_n < 0.30:
                pts[-1][1] = max(48.0, pts[-1][1] - 8.0)
            if "心" in active_var_keys and cy_n > 0.55 and cls in ("zhe_gou", "na"):
                # Flatten and widen lower cradle hook
                mx = 0.5 * (pts[0][0] + pts[-1][0])
                pts = [[max(48.0, min(952.0, mx + (x - mx) * 1.06)), y] for x, y in pts]
            if ("門" in active_var_keys or "门" in active_simp_keys) and cls == "shu":
                if cx_n < 0.32:
                    pts[-1][1] = max(pts[0][1] + 80.0, pts[-1][1] - 14.0)
                elif cx_n > 0.68:
                    pts[-1][1] = min(950.0, pts[-1][1] + 12.0)
            if "雨" in active_var_keys and cls == "heng" and cy_n < 0.25:
                mx = 0.5 * (pts[0][0] + pts[-1][0])
                pts = [[max(48.0, min(952.0, mx + (x - mx) * 1.05)), y] for x, y in pts]
            if "月" in active_var_keys and gw > 240.0 and ch == "月":
                mx = 0.5 * (gx0 + gx1)
                pts = [[mx + (x - mx) * 0.93, y] for x, y in pts]
            if ({"馬", "鳥", "貝"} & active_var_keys) or ({"马", "鸟", "贝"} & active_simp_keys):
                if cy_n < 0.58 and cls in ("heng", "shu", "zhe_gou"):
                    mx = 0.5 * (gx0 + gx1)
                    pts = [[mx + (x - mx) * 0.96, y] for x, y in pts]

            # 6) Trad->Simp calligraphic posture transfer (inherit kangjian tension on simplified left radicals)
            if active_simp_keys and cx_n < 0.42 and cls in ("heng", "ti", "zhe_gou"):
                pts[-1][1] = max(48.0, pts[-1][1] - 5.0)

        if cls == "heng":
            heng_rank += 1
        out.append([(p[0], p[1]) for p in pts])

    # 7) Geometric symmetry & enclosure centering guards (prevents 春's bottom 日 left-drift and 丙's inner 人 wall-crowding)
    _op_post = (chassis_rec or {}).get("structure_op", "")
    _comps_post = (chassis_rec or {}).get("components", [])
    if _op_post == "⿱" and len(_comps_post) == 2 and _comps_post[1].get("radical") == "日" and len(out) >= 7:
        # Bottom 日 is the last 4 strokes in canonical stroke order; align its horizontal center under the upper core
        day_sts = out[-4:]
        top_sts = out[:-4]
        dxs = [p[0] for st in day_sts for p in st]
        txs = [p[0] for st in top_sts for p in st]
        if dxs and txs:
            day_cx = 0.5 * (min(dxs) + max(dxs))
            top_cx = 0.5 * (min(txs) + max(txs))
            # Gently center 日 toward top_cx (capped at ±48u) so 春/昌/昏/昔 stay balanced on vertical axis
            shift_x = max(-48.0, min(48.0, (top_cx - day_cx) * 0.65))
            if abs(shift_x) > 4.0:
                for k in range(len(out) - 4, len(out)):
                    out[k] = [(max(48.0, min(952.0, x + shift_x)), y) for x, y in out[k]]
    elif ch in ("丙", "内", "肉") and len(out) >= 5:
        # Center inner 人 strokes horizontally between the left wall (st[1]) and right wall (st[2]) of 冂
        w_left_x = float(np.mean([p[0] for p in out[1]]))
        # Right wall x is the lower-right leg of st[2] (after its top horizontal bar)
        st2_pts = out[2]
        w_right_x = max(p[0] for p in st2_pts)
        inner_idxs = list(range(3, len(out)))
        ixs = [p[0] for k in inner_idxs for p in out[k]]
        if ixs and (w_right_x - w_left_x) > 260.0:
            enc_cx = 0.5 * (w_left_x + w_right_x)
            inn_cx = 0.5 * (min(ixs) + max(ixs))
            # Also check right-wall clearance so right leg of 人 never crowds 冂's inward-leaning right wall
            right_gap = w_right_x - max(ixs)
            left_gap = min(ixs) - w_left_x
            shift_x = max(-42.0, min(42.0, (enc_cx - inn_cx) * 0.55))
            if right_gap < left_gap - 30.0:
                shift_x = min(shift_x, -min(36.0, 0.40 * (left_gap - right_gap)))
            if abs(shift_x) > 4.0:
                for k in inner_idxs:
                    out[k] = [(max(48.0, min(952.0, x + shift_x)), y) for x, y in out[k]]

    return out, applied_variants


def apply_stroke_atom(pts_1000, cls, atom_bank, global_scale=1.0, is_major_heng=False,
                      synth_profile=None, role="secondary", stroke_len=None, max_len=None,
                      cx_norm=0.5, cy_norm=0.5):
    """
    Transform a canonical 1000x1000 stroke centerline using the extracted Stroke Atom's
    entry_organ, body_organ, exit_organ, r_curve_32, asym_curve_32, and parameterized
    multi-configuration brush-tip carving driven strictly by Layer 1 synthesis_profile.
    """
    prof_cfg = synth_profile or resolve_synthesis_profile(atom_bank=atom_bank)
    bone_mod = prof_cfg.get("bone_modulation", "kai_crisp")
    yan_limit = bool(prof_cfg.get("yan_bu_shuang_fei", False))

    atom = get_atom_for_class(atom_bank, cls)
    k = 32
    pts = resample_xy(pts_1000, k)

    chord_vec = pts[-1] - pts[0]
    chord_len = max(float(np.hypot(chord_vec[0], chord_vec[1])), 1.0)
    s_len = chord_len if stroke_len is None else stroke_len
    m_len = max(s_len, 1.0) if max_len is None else max(max_len, 1.0)

    bcfg = _pick_brush_config(cls, role, bone_mod, is_major_heng, s_len, m_len, cx_norm, cy_norm)

    # Apply subtle arch_ratio from body_organ on straight-ish strokes
    arch = float(atom["body_organ"].get("arch_ratio", 0.0))
    if cls in ("heng", "shu", "na") and abs(arch) > 1e-4:
        ux, uy = chord_vec[0] / chord_len, chord_vec[1] / chord_len
        nx, ny = -uy, ux
        cap = float(bcfg.get("arch_cap", 0.040))
        arch_clamped = max(-cap, min(cap, arch))
        s = np.linspace(0.0, 1.0, k)
        bump = np.sin(np.pi * s) * (arch_clamped * chord_len)
        pts[:, 0] += nx * bump
        pts[:, 1] += ny * bump

    entry_style = prof_cfg.get("entry_override", {}).get(cls, atom["entry_organ"].get("style", bcfg["entry"]))
    exit_style = prof_cfg.get("exit_override", {}).get(cls, atom["exit_organ"].get("style", bcfg["exit"]))
    if bcfg["entry"] in ("silkworm_head", "square_chisel") and not prof_cfg.get("entry_override", {}).get(cls):
        entry_style = bcfg["entry"]
    if bcfg["exit"] in ("swallow_tail", "hook_flick", "needle_tip") and not prof_cfg.get("exit_override", {}).get(cls):
        if not (yan_limit and not (is_major_heng or cls == "na") and bcfg["exit"] == "swallow_tail"):
            exit_style = bcfg["exit"]

    # Iconic clerical swallow-tail wave kick (雁不双飞: only primary heng or na!)
    if exit_style == "swallow_tail" and (is_major_heng or cls == "na"):
        s = np.linspace(0.0, 1.0, k)
        tail_mask = np.clip((s - 0.70) / 0.30, 0.0, 1.0) ** 1.6
        wave_amp = float(bcfg.get("tail_wave", 0.055))
        pts[:, 1] -= tail_mask * min(24.0, chord_len * wave_amp)

    # Data-driven base radius clamping
    raw_base_r = float(atom.get("r_median_u", atom_bank.get("glyph_r_median_u", 20.0)))
    r_floor = float(prof_cfg.get("r_floor", 6.5))
    r_scale = float(prof_cfg.get("r_scale", 1.0))
    r_min = float(prof_cfg.get("r_min", 6.5))
    r_max = float(prof_cfg.get("r_max", 34.0))
    raw_base_r = max(r_floor, min(r_max, raw_base_r)) * r_scale
    base_r = max(r_min, min(34.0, raw_base_r * global_scale))

    r_curve = np.array(atom["r_curve_32"], dtype=float)
    asym_curve = np.array(atom["asym_curve_32"], dtype=float)

    # Parameterized brush-carving modulation from Layer 1 bone_modulation + role config
    s_arr = np.linspace(0.0, 1.0, k)
    if bone_mod == "bamboo_joint" and cls in ("heng", "shu", "zhe_gou", "na"):
        waist = 0.72 + 0.28 * np.abs(2.0 * s_arr - 1.0) ** 1.35
        entry_bulb = 0.34 * np.exp(-((s_arr - 0.08) / 0.075) ** 2)
        exit_bulb = 0.46 * np.exp(-((s_arr - 0.90) / 0.085) ** 2)
        r_curve = r_curve * waist + entry_bulb + exit_bulb
    elif bone_mod == "clerical_wave" and (is_major_heng or cls == "na"):
        silkworm = float(bcfg["entry_bulb"]) * np.exp(-((s_arr - 0.06) / 0.07) ** 2)
        wave_swell = float(bcfg["exit_bulb"]) * np.exp(-((s_arr - 0.80) / 0.09) ** 2)
        r_curve = np.clip(r_curve * 0.90 + silkworm + wave_swell, 0.25, 1.55)
    elif bone_mod == "clerical_wave":
        r_curve = np.clip(0.55 * r_curve + 0.45 * 0.88, 0.35, 1.15)
    elif bone_mod == "seal_uniform":
        r_curve = np.clip(0.35 * r_curve + 0.65 * 0.92, 0.62, 1.12)
    else:
        w_min = float(bcfg.get("waist", 0.86))
        waist = w_min + (1.0 - w_min) * np.abs(2.0 * s_arr - 1.0) ** 1.25
        eb = float(bcfg.get("entry_bulb", 0.14)) * np.exp(-((s_arr - 0.08) / 0.08) ** 2)
        xb = float(bcfg.get("exit_bulb", 0.18)) * np.exp(-((s_arr - 0.90) / 0.09) ** 2)
        r_curve = np.clip(r_curve * waist + eb + xb, 0.22, 1.55)

    # Enforce 雁不双飞 strictly when enabled by Layer 1 profile
    if yan_limit and not (is_major_heng or cls == "na") and exit_style == "swallow_tail":
        exit_style = "round_stop"

    if entry_style == "sharp_tip":
        r_curve[0] = min(r_curve[0], 0.42)
        r_curve[1] = min(r_curve[1], 0.65)
    if exit_style in ("needle_tip", "hook_flick"):
        r_curve[-1] = min(r_curve[-1], 0.25)
        r_curve[-2] = min(r_curve[-2], 0.45)
        r_curve[-3] = min(r_curve[-3], 0.65)
    elif exit_style == "swallow_tail":
        r_curve[-1] = min(r_curve[-1], 0.28)
        r_curve[-2] = min(r_curve[-2], 0.54)

    prof = []
    for i in range(k):
        if i == 0:
            tx, ty = pts[1] - pts[0]
        elif i == k - 1:
            tx, ty = pts[-1] - pts[-2]
        else:
            tx, ty = pts[i + 1] - pts[i - 1]
        tn = max(math.hypot(tx, ty), 1e-6)
        tx /= tn
        ty /= tn
        r = max(2.2, min(44.0, base_r * float(r_curve[i])))
        asym = max(-0.35, min(0.35, float(asym_curve[i])))
        prof.append({
            "s": round(i / (k - 1), 4),
            "x": round(float(pts[i, 0]), 2),
            "y": round(float(pts[i, 1]), 2),
            "r": round(r, 2),
            "left_r": round(max(1.5, r * (1.0 + asym)), 2),
            "right_r": round(max(1.5, r * (1.0 - asym)), 2),
            "tx": round(float(tx), 4),
            "ty": round(float(ty), 4),
        })

    return {
        "stroke_class": cls,
        "stroke_role": role,
        "brush_config": f"{cls}:{bcfg['entry']}->{bcfg['exit']}",
        "entry_style": entry_style,
        "exit_style": exit_style,
        "corner_bevel": round(float(prof_cfg.get("corner_bevel", 0.28)), 3),
        "chisel_angle_deg": round(float(prof_cfg.get("chisel_angle_deg", 45.0)), 1),
        "profile": prof,
        "bezier_nodes": build_bezier_nodes(prof),
    }


def synthesize_glyph(ch, mmh, dna, base, atom_bank, verbatim_map=None, chassis_rec=None):
    """Synthesize a full Mogu glyph skeleton driven by Layer 0/1/2 + multi-config brush carving."""
    if verbatim_map and ch in verbatim_map:
        g = copy.deepcopy(verbatim_map[ch])
        g["os_source"] = "VERBATIM"
        return g

    if ch not in mmh:
        return None

    eff_struct, lam = blend_dna(dna, base)
    zg = float(eff_struct["zhonggong_ratio"])
    synth_profile = resolve_synthesis_profile(dna=dna, base=base, atom_bank=atom_bank)

    box_w = float(synth_profile["stance_box_w"])
    box_h = float(synth_profile["stance_box_h"])
    # Preserve natural aspect ratio for genuinely flat or narrow characters (e.g. 一, 二, 丨, 川)
    # so anisotropic [0,1]x[0,1] MMH normalization never stretches a 62px bar into a giant checkmark.
    c_w = float(mmh[ch].get("w", 1.0))
    c_h = float(mmh[ch].get("h", 1.0))
    c_ar = c_w / max(c_h, 1.0)
    b_ar = box_w / max(box_h, 1.0)
    if c_ar > b_ar * 1.45:
        box_h = max(48.0, box_w / (c_ar / 1.15))
    elif c_ar < b_ar / 1.45:
        box_w = max(80.0, box_h * (c_ar * 1.15))
    ox = (1000.0 - box_w) * 0.5
    oy = (1000.0 - box_h) * 0.5

    # Data-driven global kangjian horizontal shear (residual relative to base strokes' intrinsic slope
    # so already-tilted strokes like 春/丙 never double-shear to -12..-14 deg)
    shear_scale = float(synth_profile.get("shear_scale", 0.75))
    sh_lo, sh_hi = synth_profile.get("shear_clamp", [-6.0, 2.0])
    base_heng_angs = []
    for _st in mmh[ch]["strokes"]:
        if len(_st) >= 2:
            _dx = (_st[-1][0] - _st[0][0]) * box_w
            _dy = (_st[-1][1] - _st[0][1]) * box_h
            _ch = math.hypot(_dx, _dy)
            if _ch >= 75.0:
                _ang = math.degrees(math.atan2(_dy, _dx))
                if -18.0 <= _ang <= 18.0:
                    base_heng_angs.append(_ang)
    base_heng_deg = max(-6.0, min(2.0, float(np.median(base_heng_angs)))) if base_heng_angs else -3.0
    if shear_scale == 0.0:
        # Clerical/Seal: actively flatten any intrinsic Kaiti upward tilt back toward horizontal
        shear_deg = max(-2.0, min(4.5, -base_heng_deg * 0.78))
    else:
        raw_kj = float(eff_struct.get("kangjian_deg_mean", -4.5))
        target_kj = max(max(float(sh_lo), -6.2), min(float(sh_hi), raw_kj * shear_scale))
        shear_deg = max(-4.0, min(4.0, target_kj - base_heng_deg))
    shear_tan = math.tan(math.radians(shear_deg))

    # Data-driven zhonggong radial warp
    zg_t = float(synth_profile.get("zhonggong_target", 0.72))
    zg_str = float(synth_profile.get("zhonggong_gamma_strength", 0.55))
    zg_lo, zg_hi = synth_profile.get("zhonggong_gamma_clamp", [0.90, 1.10])
    zg_gamma = max(float(zg_lo), min(float(zg_hi), 1.0 + (zg_t - zg) * zg_str))

    raw_strokes = []
    for st in mmh[ch]["strokes"]:
        pts = []
        for nx, ny in st:
            cx, cy = nx - 0.5, ny - 0.5
            rad = math.hypot(cx, cy)
            if rad > 1e-4:
                scale_r = (rad ** zg_gamma) / rad
                cx *= scale_r
                cy *= scale_r
            x = ox + (cx + 0.5) * box_w
            y = oy + (cy + 0.5) * box_h
            y = y + (x - 500.0) * shear_tan
            pts.append((max(55.0, min(945.0, x)), max(55.0, min(945.0, y))))
        raw_strokes.append(pts)

    n_st = len(raw_strokes)
    d_base = float(synth_profile.get("density_base", 1.0))
    d_knee = int(synth_profile.get("density_knee", 5))
    d_slope = float(synth_profile.get("density_slope", 0.036))
    d_min = float(synth_profile.get("density_min", 0.68))
    density_scale = d_base if n_st <= d_knee else max(d_min, d_base - d_slope * (n_st - d_knee))

    classes = [classify_stroke(pts) for pts in raw_strokes]
    heng_lens = [
        (math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]), i)
        for i, (pts, cls) in enumerate(zip(raw_strokes, classes))
        if cls == "heng"
    ]
    major_heng_idx = max(heng_lens)[1] if heng_lens else -1

    roles = classify_stroke_roles(raw_strokes, classes, major_heng_idx)
    variants_data = load_calligraphic_variants()
    raw_strokes, applied_variants = apply_bone_reconstruction(
        raw_strokes, classes, roles, synth_profile, ch=ch, variants_data=variants_data, chassis_rec=chassis_rec
    )

    xs_all = [p[0] for st in raw_strokes for p in st]
    ys_all = [p[1] for st in raw_strokes for p in st]
    gx0, gx1 = (min(xs_all), max(xs_all)) if xs_all else (0.0, 1000.0)
    gy0, gy1 = (min(ys_all), max(ys_all)) if ys_all else (0.0, 1000.0)
    gw, gh = max(gx1 - gx0, 1.0), max(gy1 - gy0, 1.0)
    all_lens = [math.hypot(st[-1][0] - st[0][0], st[-1][1] - st[0][1]) for st in raw_strokes]
    max_len = max(all_lens) if all_lens else 1.0

    out_strokes = []
    for i, (pts, cls, role, slen) in enumerate(zip(raw_strokes, classes, roles, all_lens)):
        pts_arr = np.array(pts, dtype=float)
        cx_n = (float(np.mean(pts_arr[:, 0])) - gx0) / gw
        cy_n = (float(np.mean(pts_arr[:, 1])) - gy0) / gh
        st_obj = apply_stroke_atom(
            pts_arr,
            cls,
            atom_bank,
            global_scale=density_scale,
            is_major_heng=(i == major_heng_idx),
            synth_profile=synth_profile,
            role=role,
            stroke_len=slen,
            max_len=max_len,
            cx_norm=cx_n,
            cy_norm=cy_n,
        )
        st_obj["stroke_index"] = i
        out_strokes.append(st_obj)

    rec = {
        "char": ch,
        "calligrapher_id": atom_bank["calligrapher_id"],
        "os_source": "SYNTH",
        "strokes": out_strokes,
    }
    if applied_variants:
        rec["applied_variants"] = applied_variants
    return rec


def render_stroke_polygon(draw, prof, scale, ox, oy, entry_style="round_hidden", exit_style="round_stop", fill=(22, 20, 18)):
    """Render a variable-width asymmetric calligraphic ribbon with brush-tip organ caps."""
    n = len(prof)
    if n < 2:
        return

    left_pts = []
    right_pts = []
    for i, pt in enumerate(prof):
        x = ox + pt["x"] * scale
        y = oy + pt["y"] * scale
        tx = pt.get("tx")
        ty = pt.get("ty")
        if tx is None or ty is None:
            if i == 0:
                dx = prof[1]["x"] - prof[0]["x"]
                dy = prof[1]["y"] - prof[0]["y"]
            elif i == n - 1:
                dx = prof[-1]["x"] - prof[-2]["x"]
                dy = prof[-1]["y"] - prof[-2]["y"]
            else:
                dx = prof[i + 1]["x"] - prof[i - 1]["x"]
                dy = prof[i + 1]["y"] - prof[i - 1]["y"]
            dn = max(math.hypot(dx, dy), 1e-6)
            tx, ty = dx / dn, dy / dn
        nx, ny = -ty, tx
        lr = float(pt.get("left_r", pt.get("r", 12.0))) * scale
        rr = float(pt.get("right_r", pt.get("r", 12.0))) * scale
        left_pts.append((x + nx * lr, y + ny * lr))
        right_pts.append((x - nx * rr, y - ny * rr))

    # Build entry organ cap
    p0 = prof[0]
    x0, y0 = ox + p0["x"] * scale, oy + p0["y"] * scale
    tx0, ty0 = p0.get("tx", 1.0), p0.get("ty", 0.0)
    r0 = float(p0.get("r", 12.0)) * scale
    entry_cap = []
    if entry_style == "square_chisel":
        # Iconic 45-degree square chisel bevel (Shoujin / Ouyang Xun)
        nx0, ny0 = -ty0, tx0
        entry_cap = [
            (x0 - tx0 * r0 * 0.55 - nx0 * r0 * 0.45, y0 - ty0 * r0 * 0.55 - ny0 * r0 * 0.45),
            (x0 - tx0 * r0 * 0.20 + nx0 * r0 * 0.85, y0 - ty0 * r0 * 0.20 + ny0 * r0 * 0.85),
        ]
    elif entry_style == "silkworm_head":
        # Rounded bulbous reverse-entry silkworm head
        cx = x0 - tx0 * r0 * 0.15
        cy = y0 - ty0 * r0 * 0.15
        draw.ellipse([cx - r0 * 1.12, cy - r0 * 1.12, cx + r0 * 1.12, cy + r0 * 1.12], fill=fill)
    elif entry_style == "sharp_tip":
        entry_cap = [(x0 - tx0 * r0 * 1.1, y0 - ty0 * r0 * 1.1)]
    else:
        draw.ellipse([x0 - r0 * 0.95, y0 - r0 * 0.95, x0 + r0 * 0.95, y0 + r0 * 0.95], fill=fill)

    # Build exit organ cap
    p1 = prof[-1]
    x1, y1 = ox + p1["x"] * scale, oy + p1["y"] * scale
    tx1, ty1 = p1.get("tx", 1.0), p1.get("ty", 0.0)
    r1 = float(p1.get("r", 12.0)) * scale
    exit_cap = []
    st_len = math.hypot(prof[-1]["x"] - prof[0]["x"], prof[-1]["y"] - prof[0]["y"]) * scale
    cap_amp = min(1.0, st_len / max(r1 * 4.5, 1e-3))
    if exit_style == "heavy_dunbi":
        # Iconic press-down teardrop/diamond dunbi (Shoujin / Ouyang), scaled cleanly on short strokes
        nx1, ny1 = -ty1, tx1
        exit_cap = [
            (x1 + (tx1 * 0.38 + nx1 * 0.50) * r1 * cap_amp, y1 + (ty1 * 0.38 + ny1 * 0.50) * r1 * cap_amp),
            (x1 + (tx1 * 0.72 - nx1 * 0.42) * r1 * cap_amp, y1 + (ty1 * 0.72 - ny1 * 0.42) * r1 * cap_amp),
            (x1 + (tx1 * 0.08 - nx1 * 0.82) * r1 * cap_amp, y1 + (ty1 * 0.08 - ny1 * 0.82) * r1 * cap_amp),
        ]
    elif exit_style == "swallow_tail":
        # Graceful clerical upward-swept swallow tail
        nx1, ny1 = -ty1, tx1
        exit_cap = [
            (x1 + (tx1 * 1.65 + nx1 * 0.25) * r1 * cap_amp, y1 + (ty1 * 1.65 + ny1 * 0.25) * r1 * cap_amp - r1 * 0.75 * cap_amp),
        ]
    elif exit_style in ("needle_tip", "hook_flick"):
        exit_cap = [(x1 + tx1 * r1 * 1.3, y1 + ty1 * r1 * 1.3)]
    else:
        draw.ellipse([x1 - r1 * 0.95, y1 - r1 * 0.95, x1 + r1 * 0.95, y1 + r1 * 0.95], fill=fill)

    # Draw per-segment simple quads + round joint disks to guarantee nonzero union fill
    # (prevents PIL even-odd self-intersection white holes on tight Seal loops & hairpin curves)
    for i in range(n - 1):
        l0, l1 = left_pts[i], left_pts[i + 1]
        r0_p, r1_p = right_pts[i], right_pts[i + 1]
        # Guard against twisted bowtie quads when local tangent flips sharply
        cx0 = (l1[0] - l0[0]) * (r0_p[1] - l0[1]) - (l1[1] - l0[1]) * (r0_p[0] - l0[0])
        cx1 = (r1_p[0] - l1[0]) * (r0_p[1] - l1[1]) - (r1_p[1] - l1[1]) * (r0_p[0] - l1[0])
        if cx0 * cx1 >= 0.0:
            draw.polygon([l0, l1, r1_p, r0_p], fill=fill)
        else:
            # Degenerate twist: draw two clean triangles sharing midpoint
            mx = 0.25 * (l0[0] + l1[0] + r0_p[0] + r1_p[0])
            my = 0.25 * (l0[1] + l1[1] + r0_p[1] + r1_p[1])
            draw.polygon([l0, r0_p, (mx, my)], fill=fill)
            draw.polygon([l1, r1_p, (mx, my)], fill=fill)
    # Fill interior joints with round disks so sharp corners never show wedge gaps
    for i in range(1, n - 1):
        pt = prof[i]
        xi = ox + pt["x"] * scale
        yi = oy + pt["y"] * scale
        ri = max(0.8, float(pt.get("r", 12.0)) * scale * 0.96)
        draw.ellipse([xi - ri, yi - ri, xi + ri, yi + ri], fill=fill)
    # Draw calligraphic entry & exit organ cap polygons cleanly
    if entry_cap:
        draw.polygon([left_pts[0]] + entry_cap + [right_pts[0]], fill=fill)
    if exit_cap:
        draw.polygon([left_pts[-1]] + exit_cap + [right_pts[-1]], fill=fill)


def render_glyph_tile(glyph, size=144, bg=(250, 246, 238), ink=(24, 22, 20)):
    """2x supersampled crisp calligraphic tile renderer."""
    ss = size * 2
    im = Image.new("RGB", (ss, ss), bg)
    draw = ImageDraw.Draw(im)

    # Subtle rice-paper Mi-grid (米字格)
    grid_c = (232, 224, 210)
    draw.rectangle([4, 4, ss - 5, ss - 5], outline=(214, 204, 188), width=2)
    draw.line([(ss // 2, 4), (ss // 2, ss - 5)], fill=grid_c, width=1)
    draw.line([(4, ss // 2), (ss - 5, ss // 2)], fill=grid_c, width=1)

    scale = (ss * 0.86) / 1000.0
    ox = ss * 0.07
    oy = ss * 0.07

    for st in glyph.get("strokes", []):
        prof = st.get("profile", [])
        if len(prof) < 2:
            continue
        render_stroke_polygon(
            draw,
            prof,
            scale,
            ox,
            oy,
            entry_style=st.get("entry_style", "round_hidden"),
            exit_style=st.get("exit_style", "round_stop"),
            fill=ink,
        )

    return im.resize((size, size), Image.LANCZOS)


def render_heng_anatomy_card(title, subtitle, atom, width=410, height=190):
    """Render a magnified horizontal stroke (`heng`) with entry/body/exit organ annotations + width curve."""
    ss = 2
    W, H = width * ss, height * ss
    im = Image.new("RGB", (W, H), (252, 249, 243))
    draw = ImageDraw.Draw(im)
    draw.rectangle([2, 2, W - 3, H - 3], outline=(214, 204, 188), width=2)

    # Organ zone shading (Entry 0-22%, Body 22-78%, Exit 78-100%)
    sx0, sx1 = 56 * ss, (width - 56) * ss
    span = sx1 - sx0
    z1 = int(sx0 + span * 0.22)
    z2 = int(sx0 + span * 0.78)
    y_top, y_bot = 46 * ss, 132 * ss
    draw.rectangle([sx0 - 16, y_top, z1, y_bot], fill=(246, 236, 228))
    draw.rectangle([z1, y_top, z2, y_bot], fill=(244, 246, 241))
    draw.rectangle([z2, y_top, sx1 + 16, y_bot], fill=(238, 240, 248))

    # Build magnified horizontal stroke centerline using the atom's real slant & arch
    slant = float(atom["body_organ"].get("slant_deg_median", -6.0))
    # Clamp visual slant to fit cleanly inside card
    vis_slant = max(-11.0, min(5.0, slant * 0.75))
    arch = float(atom["body_organ"].get("arch_ratio", 0.0))
    exit_style = atom["exit_organ"].get("style", "round_stop")
    entry_style = atom["entry_organ"].get("style", "round_hidden")

    k = 32
    s = np.linspace(0.0, 1.0, k)
    cx_mid = (sx0 + sx1) * 0.5
    cy_mid = (y_top + y_bot) * 0.5 + 4
    half_len = span * 0.46
    rad = math.radians(vis_slant)
    xs = cx_mid + (s - 0.5) * 2.0 * half_len * math.cos(rad)
    ys = cy_mid + (s - 0.5) * 2.0 * half_len * math.sin(rad)

    # Subtle arch
    arch_clamped = max(-0.04, min(0.04, arch))
    ys += np.sin(np.pi * s) * (arch_clamped * span * 0.8)

    if exit_style == "swallow_tail":
        tail_mask = np.clip((s - 0.72) / 0.28, 0.0, 1.0) ** 1.6
        ys -= tail_mask * 26.0

    # Normalize radius for visual clarity while preserving calligrapher's relative weight
    base_r = max(10.0, min(26.0, float(atom["r_median_u"]) * 0.78)) * ss
    r_curve = np.array(atom["r_curve_32"], dtype=float)
    asym_curve = np.array(atom["asym_curve_32"], dtype=float)
    if exit_style == "swallow_tail":
        r_curve[-1] = min(r_curve[-1], 0.30)
        r_curve[-2] = min(r_curve[-2], 0.55)

    prof = []
    for i in range(k):
        if i == 0:
            tx, ty = xs[1] - xs[0], ys[1] - ys[0]
        elif i == k - 1:
            tx, ty = xs[-1] - xs[-2], ys[-1] - ys[-2]
        else:
            tx, ty = xs[i + 1] - xs[i - 1], ys[i + 1] - ys[i - 1]
        tn = max(math.hypot(tx, ty), 1e-6)
        r = max(3.0, base_r * float(r_curve[i]))
        asym = max(-0.35, min(0.35, float(asym_curve[i])))
        prof.append({
            "x": float(xs[i]),
            "y": float(ys[i]),
            "r": r,
            "left_r": max(2.0, r * (1.0 + asym)),
            "right_r": max(2.0, r * (1.0 - asym)),
            "tx": float(tx / tn),
            "ty": float(ty / tn),
        })

    render_stroke_polygon(draw, prof, 1.0, 0.0, 0.0, entry_style=entry_style, exit_style=exit_style, fill=(24, 22, 20))

    # Draw empirical r_curve_32 sparkline in dedicated bottom strip (y=138..164)
    curve_y0 = 164 * ss
    curve_h = 22 * ss
    draw.line([(sx0, curve_y0), (sx1, curve_y0)], fill=(215, 205, 192), width=2)
    c_pts = []
    rmax = max(2.1, float(np.max(r_curve)))
    for i in range(k):
        px = sx0 + (i / (k - 1)) * span
        py = curve_y0 - (float(r_curve[i]) / rmax) * curve_h
        c_pts.append((px, py))
    draw.line(c_pts, fill=(176, 58, 46), width=3)

    im = im.resize((width, height), Image.LANCZOS)
    d2 = ImageDraw.Draw(im)
    f_t = load_font(15, bold=True)
    f_s = load_font(12, bold=False)
    f_z = load_font(11, bold=False)

    d2.text((14, 8), title, fill=(28, 24, 20), font=f_t)
    d2.text((14, 28), subtitle, fill=(102, 92, 80), font=f_s)

    # Zone labels cleanly below sparkline (zero overlap)
    d2.text((14, 168), f"起笔 {entry_style} ({atom['entry_organ']['width_ratio']:.2f}x) · 收笔 {exit_style} ({atom['exit_organ']['width_ratio']:.2f}x)", fill=(132, 54, 38), font=f_z)
    d2.text((14, 184), f"行笔腰度 {atom['body_organ']['waist_ratio']:.2f}x · 扛肩 {slant:+.1f}° · 红线=r_curve_32 实测粗细包络", fill=(112, 100, 88), font=f_z)
    return im


def main():
    mmh = load_mmh_medians()
    print(f"Loaded canonical medians: {len(mmh)} characters")

    # Load Layer 1 bases & DNAs & Stroke Atom Banks
    bases = {p.stem: json.loads(p.read_text(encoding="utf-8"))
             for p in (OS_DIR / "layer1" / "bases").glob("*.json")}
    dnas = {p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in (OS_DIR / "layer1" / "calligraphers").glob("*.json")}
    atom_banks = {p.stem.replace(".atoms", ""): json.loads(p.read_text(encoding="utf-8"))
                  for p in ATOM_DIR.glob("*.atoms.json")}

    # Load verbatim corpora for the 3 scarce showcases
    def load_verbatim(filename):
        mp = {}
        p = ROOT / "corpus" / filename
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    g = json.loads(line)
                    mp[g["char"]] = g
        return mp

    verb_map = {
        "huizong_nongfang_scarce40": load_verbatim("mogu_shoujin_nongfang_40.jsonl"),
        "ouyangxun_jiuchenggong": load_verbatim("mogu_kai_jiuchenggong_54.jsonl"),
        "caoquan_clerical": load_verbatim("mogu_clerical_caoquan_48.jsonl"),
    }

    # --- Build Visual Proof Sheet ---
    # Canvas: 1760 x 1540
    W, H = 1760, 1300
    canvas = Image.new("RGB", (W, H), (246, 241, 232))
    draw = ImageDraw.Draw(canvas)

    f_h1 = load_font(28, bold=True)
    f_h2 = load_font(18, bold=True)
    f_sub = load_font(14, bold=False)
    f_tag = load_font(12, bold=True)

    # Header
    draw.text((40, 26), "Mogu Calligraphy OS · 四级原子化架构验证（微笔锋器官 → 笔画原子库 → 偏旁部件 → 整字）", fill=(24, 20, 18), font=f_h1)
    draw.text((40, 62), "从真实碑帖骨架直接提取起笔/行笔/收笔 32 点包络与中侧锋不对称度，实现零外依赖跨书家迁移、器官级嫁接与连续插值泛化", fill=(96, 86, 74), font=f_sub)

    # === SECTION 1: Magnified Horizontal Stroke (`横`) Anatomy & Organ Swap ===
    y_sec1 = 102
    draw.text((40, y_sec1), "1. 笔画原子解剖：以单笔「横 (heng)」为例 — 起笔 / 行笔 / 收笔微笔锋器官提取与跨书家器官重组", fill=(140, 44, 34), font=f_h2)

    sj_heng = atom_banks["huizong_shoujin_full"]["atoms"]["heng"]
    ou_heng = atom_banks["ouyangxun_jiuchenggong"]["atoms"]["heng"]
    cq_heng = atom_banks["caoquan_clerical"]["atoms"]["heng"]
    graft_heng = compose_custom_atom(cq_heng, sj_heng, cq_heng)

    cards = [
        ("宋徽宗 · 瘦金「横」原子 (3,308笔)", "方笔切入 + 陡峭扛肩 + 重顿收笔", sj_heng),
        ("欧阳询 · 九成宫「横」原子 (150笔)", "方峻入锋 + 险劲微拱 + 方顿收笔", ou_heng),
        ("东汉 · 曹全碑「横」原子 (125笔)", "蚕头逆入 + 平正细腰 + 燕尾波磔", cq_heng),
        ("跨书家器官嫁接「横」原子 (重组示例)", "曹全蚕头起笔 + 瘦金细腰行笔 + 曹全燕尾收笔", graft_heng),
    ]
    for idx, (t, sub, at) in enumerate(cards):
        card_im = render_heng_anatomy_card(t, sub, at, width=410, height=206)
        canvas.paste(card_im, (40 + idx * 424, y_sec1 + 32))

    # === SECTION 2: Scarce-Sample Full-Glyph Synthesis ===
    y_sec2 = 358
    draw.text((40, y_sec2), "2. 稀缺真迹扩字验证（笔画原子库驱动）：仅凭 39–53 字真迹样本生成未见汉字（红标 VERBATIM=真迹，青标 SYNTH=原子库合成）", fill=(140, 44, 34), font=f_h2)

    test_chars = list("春芳风月江海明朝柏之")
    rows_cfg = [
        ("huizong_nongfang_scarce40", "宋徽宗·穠芳诗卷 (39字样本)", "tang_chu_slender"),
        ("ouyangxun_jiuchenggong", "欧阳询·九成宫 (53字样本)", "tang_ou_kai"),
        ("caoquan_clerical", "东汉·曹全碑 (43字样本)", "han_caoquan_clerical"),
    ]

    synthesized_records = []
    tile_sz = 136
    row_h = 204
    for r_idx, (cid, label, base_id) in enumerate(rows_cfg):
        ry = y_sec2 + 34 + r_idx * row_h
        draw.text((40, ry), label, fill=(32, 28, 24), font=f_h2)
        dna = dnas[cid]
        base = bases.get(base_id)
        ab = atom_banks[cid]
        for c_idx, ch in enumerate(test_chars):
            g = synthesize_glyph(ch, mmh, dna, base, ab, verbatim_map=verb_map[cid])
            if g is None:
                continue
            if g["os_source"] == "SYNTH":
                synthesized_records.append(g)
            tile = render_glyph_tile(g, size=tile_sz)
            tx = 40 + c_idx * 168
            ty = ry + 30
            canvas.paste(tile, (tx, ty))
            is_v = g["os_source"] == "VERBATIM"
            badge_col = (168, 48, 38) if is_v else (36, 108, 128)
            badge_txt = f"{ch} · VERBATIM" if is_v else f"{ch} · SYNTH"
            draw.text((tx + 4, ty + tile_sz + 4), badge_txt, fill=badge_col, font=f_tag)

    # === SECTION 3: Cross-Calligrapher Stroke-Atom Transfer & Continuous Interpolation ===
    y_sec3 = 1010
    draw.text((40, y_sec3), "3. 笔画原子跨书家迁移与连续插值泛化：同一标准拓扑「明 / 永」在 5 个连续笔锋原子态之间的平滑演化", fill=(140, 44, 34), font=f_h2)

    sj_bank = atom_banks["huizong_shoujin_full"]
    ou_bank = atom_banks["ouyangxun_jiuchenggong"]
    cq_bank = atom_banks["caoquan_clerical"]
    su_bank = atom_banks["sushi_hanshi"]
    mid_bank = blend_atom_banks(sj_bank, ou_bank, 0.5)

    transfer_states = [
        ("① 瘦金原子 100%", "方切起笔 · 细劲重顿", sj_bank, dnas["huizong_shoujin_full"], bases["tang_chu_slender"]),
        ("② 瘦金50% + 欧楷50%", "连续插值中间态 (α=0.5)", mid_bank, dnas["ouyangxun_jiuchenggong"], bases["tang_ou_kai"]),
        ("③ 欧楷九成宫原子 100%", "方峻入锋 · 险劲收笔", ou_bank, dnas["ouyangxun_jiuchenggong"], bases["tang_ou_kai"]),
        ("④ 曹全汉隶原子 100%", "蚕头逆入 · 燕尾波磔", cq_bank, dnas["caoquan_clerical"], bases["han_caoquan_clerical"]),
        ("⑤ 苏轼寒食帖原子 100%", "圆藏起笔 · 丰腴顿挫", su_bank, dnas["sushi_hanshi"], bases["song_shangyi_running"]),
    ]

    for s_idx, (st_title, st_sub, ab, dna, base) in enumerate(transfer_states):
        sx = 40 + s_idx * 340
        sy = y_sec3 + 38
        draw.rectangle([sx - 8, sy - 6, sx + 320, sy + 206], fill=(252, 249, 243), outline=(214, 204, 188), width=1)
        draw.text((sx + 4, sy), st_title, fill=(28, 24, 20), font=f_h2)
        draw.text((sx + 4, sy + 24), st_sub, fill=(100, 90, 78), font=f_tag)

        for k_idx, ch in enumerate(["明", "永"]):
            g = synthesize_glyph(ch, mmh, dna, base, ab, verbatim_map=None)
            tile = render_glyph_tile(g, size=144)
            canvas.paste(tile, (sx + 6 + k_idx * 154, sy + 48))

    # Footer
    draw.text((40, H - 36), "Mogu Calligraphy OS v0.0.25 · 100% Standalone Atom-Driven Synthesizer · Zero External v6_native Dependencies · MIT License", fill=(120, 110, 98), font=f_sub)

    # Save visual proof to both repo assets and output dir
    asset_out = ROOT / "assets" / "os_stroke_atom_proof.jpg"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    deliverable_out = OUT_DIR / "mogu_os_stroke_atom_proof.jpg"
    canvas.save(asset_out, quality=94)
    canvas.save(deliverable_out, quality=94)

    # Save synthesized JSONL for QA validation
    jsonl_out = OS_DIR / "synthesized_pilot_atoms.jsonl"
    with open(jsonl_out, "w", encoding="utf-8") as f:
        for g in synthesized_records:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")

    print(f"Saved visual proof: {asset_out}")
    print(f"Saved deliverable:  {deliverable_out}")
    print(f"Saved JSONL:        {jsonl_out} ({len(synthesized_records)} synthesized glyphs)")

    # Quick inline QA verification on synthesized_pilot_atoms.jsonl
    stale = 0
    bloated = 0
    total_st = 0
    for g in synthesized_records:
        for st in g["strokes"]:
            pr = st["profile"]
            total_st += 1
            bn = st.get("bezier_nodes", [])
            if bn and len(bn) >= 2:
                d0 = math.hypot(bn[0]["p"][0] - pr[0]["x"], bn[0]["p"][1] - pr[0]["y"])
                d1 = math.hypot(bn[-1]["p"][0] - pr[-1]["x"], bn[-1]["p"][1] - pr[-1]["y"])
                if d0 > 5.0 or d1 > 5.0:
                    stale += 1
            for pt in pr:
                if float(pt["r"]) > 48.0:
                    bloated += 1
    print(f"Synthesized QA check: glyphs={len(synthesized_records)}, strokes={total_st}, stale_bezier={stale}, bloated_r={bloated}")


if __name__ == "__main__":
    main()
