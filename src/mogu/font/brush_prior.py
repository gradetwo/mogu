"""Real-trace brush priors for synthetic L1 skeleton glyphs.

L1 category skeletons cover the full charset but their bridged GlyphIR strokes only
carry a uniform width and a centerline.  Even when a master style pack exists, the
static ``physics_prior`` path only fills terminal tips, so unseen/fallback glyphs
still ship flat monoline strokes.  This module derives a compact, data-backed brush
prior from the real corpus assets that already exist on disk:

* L2 ``style_tokens.by_stroke_kind`` for per-stroke-kind entry/exit style
  distributions and width/width-ratio measurements;
* L1 ``advanced_stats.by_stroke_kind`` for measured per-kind width profiles
  (``log_width_legendre``) and left/right asymmetry profiles
  (``asymmetry_legendre``);
* ``stroke_stats.json`` width fallbacks when no L2 style pack is available.

The prior is only applied to synthetic skeleton strokes (missing entry/exit style
with a flat width profile), never to authentic observed GlyphIRs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

# L1 skeleton kinds outside the canonical stroke-token vocabulary.
_KIND_ALIASES: dict[str, str] = {
    "heng": "heng",
    "shu": "shu",
    "pie": "pie",
    "na": "na",
    "dian": "dian",
    "ti": "ti",
    "zhe": "zhe",
    "wan": "zhe",
    "gou": "zhe",
    "heng_zhe": "zhe",
    "shu_gou": "zhe",
    "heng_gou": "zhe",
    "lian": "heng",
    "unknown": "shu",
}

_ENTRY_DOMAIN = {"lufeng", "cangfeng", "cantou", "zhufeng", "xuanzhen", "chuilu"}
_EXIT_DOMAIN = {"chufeng", "huifeng", "chuilu", "xuanzhen", "yanwei", "zhuan_round", "dunbi"}

_SCRIPT_DEFAULT_ENTRY = {"kai": "cangfeng", "running": "lufeng", "cursive": "lufeng", "clerical": "cangfeng", "seal": "cangfeng"}
_SCRIPT_DEFAULT_EXIT = {"kai": "huifeng", "running": "chufeng", "cursive": "chufeng", "clerical": "huifeng", "seal": "huifeng"}

# Damping for higher-order Legendre terms: keeps the measured primary gesture while
# avoiding noisy interpolation ringing on 5-coefficient median profiles.
_LEGENDRE_DAMP = (1.0, 0.90, 0.70, 0.45, 0.30)


def _median(v: Any) -> float | None:
    if isinstance(v, dict):
        v = v.get("median")
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load_style_pack_for_font(cfg: Any, master_id: str, script: str) -> dict[str, Any] | None:
    """Resolve a master style pack, aggregating same-script packs for category fonts.

    ``mogu font build --master unattributed_running`` has no per-master L2 directory;
    previously that silently left style_pack empty and fallback glyphs used hard-coded
    script constants.  Aggregate all real same-script style packs weighted by sample
    size so category fallback fonts consume measured corpus stylistics instead.
    """
    layer2 = Path(cfg.paths.layer2_dir)
    sc = str(script or "kai").strip().lower()
    direct = _load_json(layer2 / str(master_id) / "style_pack.json")
    if direct and (direct.get("style_tokens") or direct.get("physics_prior")):
        return direct
    packs: list[tuple[dict[str, Any], float]] = []
    if layer2.exists():
        for p in sorted(layer2.glob("*/style_pack.json")):
            d = _load_json(p)
            if not d:
                continue
            scripts = d.get("scripts")
            if isinstance(scripts, list) and scripts:
                if sc not in {str(s).strip().lower() for s in scripts}:
                    continue
            elif not str(d.get("master_id") or p.parent.name).lower().endswith(sc):
                continue
            n = float(d.get("effective_sample_size") or d.get("sample_size") or 1.0)
            n = max(1.0, n) if math.isfinite(n) else 1.0
            packs.append((d, n))
    if not packs:
        return direct
    total = sum(n for _, n in packs)
    by_kind_out: dict[str, dict[str, Any]] = {}
    kind_acc: dict[str, dict[str, list[Any]]] = {}
    for d, n in packs:
        tokens = d.get("style_tokens") if isinstance(d.get("style_tokens"), dict) else {}
        by_kind = tokens.get("by_stroke_kind") if isinstance(tokens.get("by_stroke_kind"), dict) else {}
        for kind, tok in by_kind.items():
            if not isinstance(tok, dict):
                continue
            acc = kind_acc.setdefault(str(kind), {"w_entry": [], "w_exit": [], "width": [], "thick": []})
            w = n / total
            ent = tok.get("entry_style") if isinstance(tok.get("entry_style"), dict) else {}
            ext = tok.get("exit_style") if isinstance(tok.get("exit_style"), dict) else {}
            if ent:
                acc["w_entry"].append((ent, w))
            if ext:
                acc["w_exit"].append((ext, w))
            wm = _median(tok.get("width_mean_em"))
            if wm is not None:
                acc["width"].append((wm, w))
            tt = _median(tok.get("thick_thin_ratio"))
            if tt is not None:
                acc["thick"].append((tt, w))
    for kind, acc in kind_acc.items():
        tok_out: dict[str, Any] = {"n": next((int(d.get("sample_size") or 0) for d, _ in packs), 0)}
        for field, key in (("entry_style", "w_entry"), ("exit_style", "w_exit")):
            merged: dict[str, float] = {}
            for dist, w in acc[key]:
                for k, v in dist.items():
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fv):
                        merged[str(k)] = merged.get(str(k), 0.0) + fv * w
            if merged:
                s = sum(merged.values())
                tok_out[field] = {k: round(v / s, 4) for k, v in sorted(merged.items())} if s > 0 else merged
        for field, key in (("width_mean_em", "width"), ("thick_thin_ratio", "thick")):
            vals = acc[key]
            if vals:
                sw = sum(w for _, w in vals)
                med = sum(v * w for v, w in vals) / max(1e-9, sw)
                tok_out[field] = {"median": round(med, 4), "n": len(vals), "n_eff": round(sw * len(vals), 2)}
        by_kind_out[kind] = tok_out
    return {
        "schema_version": "aggregate-style-pack-for-font/1.0",
        "master_id": str(master_id),
        "scripts": [sc],
        "aggregated_master_count": len(packs),
        "style_tokens": {"by_stroke_kind": by_kind_out},
    }


def _dirichlet_choice(dist: dict[str, Any] | None, valid: set[str], default: str) -> str:
    if not isinstance(dist, dict):
        return default
    best_lbl: str | None = None
    best_p = -1.0
    for k, v in dist.items():
        lbl = str(k).strip().lower()
        if lbl not in valid:
            continue
        try:
            p = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(p) and p > best_p:
            best_p = p
            best_lbl = lbl
    return best_lbl or default


def _kind_prior(
    kind: str,
    style_pack: dict[str, Any] | None,
    advanced_by_kind: dict[str, Any],
    stroke_stats: dict[str, Any],
    script: str,
) -> dict[str, Any]:
    kind = str(kind or "unknown").strip().lower()
    token_kind = _KIND_ALIASES.get(kind, kind)
    tokens = (style_pack or {}).get("style_tokens") if isinstance(style_pack, dict) else {}
    by_kind = tokens.get("by_stroke_kind") if isinstance(tokens, dict) else {}
    tok = by_kind.get(token_kind) if isinstance(by_kind, dict) else None
    tok = tok if isinstance(tok, dict) else {}
    adv = advanced_by_kind.get(token_kind) if isinstance(advanced_by_kind, dict) else None
    adv = adv if isinstance(adv, dict) else {}
    st = stroke_stats.get(token_kind) if isinstance(stroke_stats, dict) else None
    st = st if isinstance(st, dict) else {}
    entry_dist = tok.get("entry_style") if isinstance(tok.get("entry_style"), dict) else {}
    exit_dist = tok.get("exit_style") if isinstance(tok.get("exit_style"), dict) else {}
    entry_style = _dirichlet_choice(entry_dist, _ENTRY_DOMAIN, _SCRIPT_DEFAULT_ENTRY.get(script, "cangfeng"))
    exit_style = _dirichlet_choice(exit_dist, _EXIT_DOMAIN, _SCRIPT_DEFAULT_EXIT.get(script, "huifeng"))
    logw: list[float] = []
    asym: list[float] = []
    for key, dest in (("log_width_legendre", logw), ("asymmetry_legendre", asym)):
        raw = adv.get(key)
        if isinstance(raw, list):
            for item in raw[:5]:
                m = _median(item)
                dest.append(float(m) if m is not None else 0.0)
    width_med = _median(tok.get("width_mean_em"))
    if width_med is None:
        width_med = _median(st.get("width_mean_em"))
    return {
        "token_kind": token_kind,
        "entry_style": entry_style,
        "exit_style": exit_style,
        "entry_width_ratio": _median(tok.get("entry_width_ratio")),
        "exit_width_ratio": _median(tok.get("exit_width_ratio")),
        "width_mean_em": width_med,
        "logw": logw if len(logw) == 5 else [],
        "asym": asym if len(asym) == 5 else [],
    }


def derive_brush_prior(
    style_pack: dict[str, Any] | None,
    layer1_dir: str | Path,
    script: str,
) -> dict[str, Any]:
    """Build the final per-stroke-kind brush prior from L2 + L1 real statistics."""
    sc = str(script or "kai").strip().lower()
    l1 = Path(layer1_dir) / sc
    adv = _load_json(l1 / "advanced_stats.json") or {}
    sstats = _load_json(l1 / "stroke_stats.json") or {}
    adv_kinds = adv.get("by_stroke_kind") if isinstance(adv.get("by_stroke_kind"), dict) else {}
    kinds = sorted({*adv_kinds.keys(), *sstats.keys(), "dian", "heng", "pie", "na", "shu", "ti", "zhe"})
    by_kind: dict[str, Any] = {}
    for kind in kinds:
        by_kind[str(kind)] = _kind_prior(str(kind), style_pack, adv_kinds, sstats, sc)
    # Alias lookup so skeleton kinds (wan/gou/lian) reuse the mapped prior.
    resolved: dict[str, Any] = {}
    for alias, target in _KIND_ALIASES.items():
        if target in by_kind:
            resolved[alias] = by_kind[target]
    for alias in ("dian", "heng", "pie", "na", "shu", "ti", "zhe"):
        resolved.setdefault(alias, by_kind[alias])
    return {
        "schema_version": "mogu-brush-prior/1.0",
        "script": sc,
        "source": {
            "has_style_pack": bool(style_pack),
            "style_pack_master": (style_pack or {}).get("master_id") if isinstance(style_pack, dict) else None,
            "has_l1_advanced_stats": bool(adv_kinds),
            "has_l1_stroke_stats": bool(sstats),
        },
        "by_kind": resolved,
    }


def _legendre_basis(t: np.ndarray, degree: int = 4) -> list[np.ndarray]:
    x = 2.0 * t - 1.0
    basis = [np.ones_like(x), x]
    for k in range(2, degree + 1):
        basis.append(((2 * k - 1) * x * basis[-1] - (k - 1) * basis[-2]) / k)
    return basis[: degree + 1]


def _reconstruct_profile(coeffs: list[float], n: int, *, exp: bool) -> np.ndarray:
    if len(coeffs) < 5 or n < 2:
        return np.ones(n, dtype=np.float64)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    basis = _legendre_basis(t, 4)
    c = np.asarray(coeffs[:5], dtype=np.float64) * np.asarray(_LEGENDRE_DAMP, dtype=np.float64)
    val = np.zeros(n, dtype=np.float64)
    for k in range(5):
        val += (c[k] / float(2 * k + 1)) * basis[k]
    if exp:
        return np.exp(np.clip(val, -0.75, 0.55))
    return np.clip(val, -0.45, 0.45)


def _is_synthetic_unstyled_stroke(st: dict[str, Any]) -> bool:
    if st.get("entry_style") and st.get("exit_style"):
        return False
    wl = st.get("width_left_em")
    wr = st.get("width_right_em")
    ws = st.get("widths_em")
    list_src = ws if isinstance(ws, list) and ws else None
    if list_src is None and isinstance(wl, list) and isinstance(wr, list) and wl and wr:
        m = min(len(wl), len(wr))
        list_src = [float(wl[i]) + float(wr[i]) for i in range(m)]
    if isinstance(list_src, list) and len(list_src) >= 2:
        try:
            arr = np.asarray(list_src, dtype=np.float64)
            if np.nanmax(arr) - np.nanmin(arr) <= 1e-3:
                return True
        except (TypeError, ValueError):
            pass
    # Explicitly synthetic provenance still deserves measured brushwork even if a
    # prior pass wrote a placeholder width list.
    if st.get("entry_style") or st.get("exit_style"):
        return False
    return isinstance(ws, list) and len(ws) >= 2


def apply_brush_prior_to_glyph_irs(
    glyph_irs: list[dict[str, Any]],
    prior: dict[str, Any] | None,
    allowed_chars: frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Inject measured width/taper/asymmetry/terminal style into synthetic strokes.

    Only strokes that still look like bridged L1 skeletons (no entry/exit style and a
    flat width profile) are touched.  Real observed GlyphIRs already carry measured
    per-stroke brushwork and are copied through unchanged.
    """
    if not isinstance(prior, dict) or not prior.get("by_kind"):
        return glyph_irs
    by_kind = prior["by_kind"]
    out: list[dict[str, Any]] = []
    for ir in glyph_irs:
        if not isinstance(ir, dict):
            out.append(ir)
            continue
        if allowed_chars is not None and len(str(ir.get("char", ""))) == 1 and str(ir.get("char")) not in allowed_chars:
            out.append(ir)
            continue
        prov = ir.get("provenance") if isinstance(ir.get("provenance"), dict) else {}
        gen = str(prov.get("generated_from") or "")
        synthetic_ir = gen in ("mogu_l1_category_skeleton", "mogu_canonical_medians_fallback") or bool(prov.get("canonical_fallback"))
        strokes = ir.get("strokes")
        if not isinstance(strokes, list):
            out.append(ir)
            continue
        changed = False
        new_strokes: list[dict[str, Any]] = []
        for st in strokes:
            if not isinstance(st, dict) or not _is_synthetic_unstyled_stroke(st):
                new_strokes.append(st)
                continue
            kind = str(st.get("kind") or "unknown").strip().lower()
            kp = by_kind.get(kind) or by_kind.get(_KIND_ALIASES.get(kind, "")) or by_kind.get("shu")
            if not isinstance(kp, dict):
                new_strokes.append(st)
                continue
            wsrc = st.get("widths_em")
            if not isinstance(wsrc, list) or len(wsrc) < 2:
                wl0, wr0 = st.get("width_left_em"), st.get("width_right_em")
                if isinstance(wl0, list) and isinstance(wr0, list) and wl0 and wr0:
                    m = min(len(wl0), len(wr0))
                    wsrc = [float(wl0[i]) + float(wr0[i]) for i in range(m)]
            if not isinstance(wsrc, list) or len(wsrc) < 2:
                new_strokes.append(st)
                continue
            try:
                base = np.asarray(wsrc, dtype=np.float64)
            except (TypeError, ValueError):
                new_strokes.append(st)
                continue
            if base.size < 2 or not np.all(np.isfinite(base)):
                new_strokes.append(st)
                continue
            pts = st.get("centerline_em") or st.get("centerline") or []
            n = len(pts) if isinstance(pts, list) and len(pts) >= 2 else int(base.size)
            n = max(2, min(n, 64))
            if base.size != n:
                base = np.interp(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, base.size), base)
            shape = _reconstruct_profile(kp.get("logw") or [], n, exp=True)
            shape = np.maximum(0.15, shape)
            shape = shape / max(1e-9, float(np.mean(shape)))
            total = base * shape
            # Preserve stroke mean width so glyph ink weight stays within QA gates.
            total *= float(np.mean(base)) / max(1e-9, float(np.mean(total)))
            total = np.maximum(1.5, total)
            asym = _reconstruct_profile(kp.get("asym") or [], n, exp=False)
            wl = total * (1.0 + asym) * 0.5
            wr = total * (1.0 - asym) * 0.5
            wl = np.maximum(1.0, wl)
            wr = np.maximum(1.0, wr)
            new_st = dict(st)
            new_st["widths_em"] = [round(float(v), 2) for v in total]
            new_st["width_left_em"] = [round(float(v), 2) for v in wl]
            new_st["width_right_em"] = [round(float(v), 2) for v in wr]
            # Normalised pressure envelope consumed by outlines/chisel pressure terms.
            press = total / max(1e-9, float(np.mean(base)))
            # Keep schema-valid [0, 1] pressure envelope (bridge/outlines interpret
            # relative width strength; >1 previously caused GlyphIR schema failures).
            new_st["pressure_profile"] = [round(float(v), 3) for v in np.clip(0.5 * press, 0.15, 1.0)]
            new_st.setdefault("entry_style", kp.get("entry_style") or "cangfeng")
            new_st.setdefault("exit_style", kp.get("exit_style") or "huifeng")
            if kp.get("entry_width_ratio") is not None:
                new_st.setdefault("entry_width_ratio", round(float(kp["entry_width_ratio"]), 3))
            if kp.get("exit_width_ratio") is not None:
                new_st.setdefault("exit_width_ratio", round(float(kp["exit_width_ratio"]), 3))
            face_state = "cefeng" if float(np.mean(np.abs(asym))) > 0.10 else "zhongfeng"
            new_st["face_state"] = face_state
            new_st["face_asymmetry"] = round(float(np.mean(asym)), 4)
            new_st["face_abs_asymmetry"] = round(float(np.mean(np.abs(asym))), 4)
            new_st["brush_prior_applied"] = True
            new_strokes.append(new_st)
            changed = True
        if changed:
            ir2 = dict(ir)
            ir2["strokes"] = new_strokes
            prov2 = dict(prov)
            prov2["brush_prior_injected"] = True
            prov2["brush_prior_version"] = str(prior.get("schema_version") or "mogu-brush-prior/1.0")
            ir2["provenance"] = prov2
            out.append(ir2)
        else:
            out.append(ir)
    return out
