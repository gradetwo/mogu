"""Bridge Stage 2B/3 morphology priors into style-fit requests, retrieval and font layout.

The corpus stage stores 50 expert-guided morphology metrics per character and aggregates
them to five script categories and calligrapher master assets.  This module is the single
read adapter used by the composition plane so those statistics actually drive generation
(material constraints, yanshi morphology energy + taper transfer), retrieval ranking and
vertical specimen / font layout hints -- instead of staying inert JSON fields.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from mogu.config import MoguConfig
from mogu.ir.canonical import canonical_script

SCHEMA_VERSION = "morphology-prior/1.0"

# Tolerance used to turn a metric residual into a dimensionless [0, 1] similarity/energy.
# Kept in sync with crates/yanshi-ink-physics/src/callig_fit_style.rs morphology scales.
MORPHOLOGY_TOLERANCES: dict[str, float] = {
    "stroke_class_entropy": 0.12,
    "class_heng_ratio": 0.18,
    "class_shu_ratio": 0.18,
    "class_pie_ratio": 0.18,
    "class_na_ratio": 0.18,
    "class_dian_ratio": 0.18,
    "class_ti_ratio": 0.18,
    "length_ratio_cv": 0.15,
    "max_stroke_ratio": 0.06,
    "entry_tip_ratio_mean": 0.20,
    "exit_tip_ratio_mean": 0.20,
    "pointed_tip_ratio": 0.20,
    "pressure_peak_index_mean": 0.15,
    "pressure_peak_count_mean": 0.60,
    "pressure_rise_ratio_mean": 0.20,
    "pressure_asymmetry_mean": 0.25,
    "square_turn_ratio": 0.18,
    "round_turn_ratio": 0.18,
    "mean_degree": 0.25,
    "isolated_stroke_ratio": 0.18,
    "component_area_entropy": 0.12,
    "max_component_area_ratio": 0.15,
    "centroid_offset_x": 0.08,
    "centroid_offset_y": 0.08,
}

# Relative importance of each vector-computable proxy inside the morphology energy.
MORPHOLOGY_METRIC_WEIGHTS: dict[str, float] = {
    "stroke_class_entropy": 0.7,
    "class_heng_ratio": 0.5,
    "class_shu_ratio": 0.5,
    "class_pie_ratio": 0.5,
    "class_na_ratio": 0.5,
    "class_dian_ratio": 0.5,
    "class_ti_ratio": 0.5,
    "length_ratio_cv": 0.8,
    "max_stroke_ratio": 0.6,
    "entry_tip_ratio_mean": 0.9,
    "exit_tip_ratio_mean": 0.9,
    "pointed_tip_ratio": 0.7,
    "pressure_peak_index_mean": 0.7,
    "pressure_peak_count_mean": 0.5,
    "pressure_rise_ratio_mean": 0.5,
    "pressure_asymmetry_mean": 0.5,
    "square_turn_ratio": 0.9,
    "round_turn_ratio": 0.6,
    "mean_degree": 0.4,
    "isolated_stroke_ratio": 0.5,
    "component_area_entropy": 0.6,
    "max_component_area_ratio": 0.5,
    "centroid_offset_x": 0.5,
    "centroid_offset_y": 0.5,
}

_LAYOUT_KEYS = (
    "glyph_area_norm",
    "glyph_width_norm",
    "glyph_height_norm",
    "char_gap_ratio",
    "char_pitch_ratio",
    "line_pitch_ratio",
    "line_axis_slope_abs_deg",
    "line_axis_sway_norm",
    "page_glyph_size_cv",
)

_CHARSET_CACHE: dict[tuple[str, int, int], dict[str, dict[str, Any]]] = {}


def _finite(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _normalize_stats(raw: Any, *, source: str, default_n: float = 0.0, force_source: bool = False) -> dict[str, dict[str, float | str]]:
    out: dict[str, dict[str, float | str]] = {}
    if not isinstance(raw, dict):
        return out
    for k, v in raw.items():
        if not isinstance(v, dict):
            continue
        mean = _finite(v.get("mean", v.get("median")))
        if mean is None:
            continue
        var = _finite(v.get("var", v.get("variance")))
        if var is None:
            mad = _finite(v.get("mad"))
            var = (mad * 1.4826) ** 2 if mad is not None else None
        n = _finite(v.get("n", v.get("sample_count", default_n)))
        if n is None:
            n = _finite(v.get("n_eff", default_n))
        if n is None:
            n = default_n
        out[str(k)] = {
            "mean": round(mean, 6),
            "var": round(max(0.0, var), 8) if var is not None else 0.0,
            "n": round(max(0.0, n), 2),
            "source": source if force_source else str(v.get("source") or source),
        }
    return out


def _category_stats_path(cfg: MoguConfig, script: str) -> Path:
    return cfg.paths.layer1_dir / "corpus_stage3" / canonical_script(script) / "master_skeleton.json"


def _master_asset_dir(cfg: MoguConfig, script: str) -> Path:
    return cfg.paths.layer2_dir / "corpus_stage3" / canonical_script(script)


def _charset_path(cfg: MoguConfig, script: str) -> Path:
    return cfg.paths.layer1_dir / "corpus_stage3" / canonical_script(script) / "full_charset.jsonl"


def load_category_morphology(cfg: MoguConfig, script: str) -> dict[str, dict[str, float | str]]:
    doc = _read_json(_category_stats_path(cfg, script))
    if not doc:
        return {}
    return _normalize_stats(doc.get("morphology_macro"), source="category_prior", default_n=0.0, force_source=True)


def _find_master_asset(cfg: MoguConfig, script: str, master_id: str | None) -> tuple[Path | None, dict[str, Any] | None]:
    if not master_id:
        return None, None
    d = _master_asset_dir(cfg, script)
    if not d.is_dir():
        return None, None
    direct = d / f"{master_id}.json"
    if direct.is_file():
        return direct, _read_json(direct)
    for p in sorted(d.glob("*.json")):
        doc = _read_json(p)
        if not doc:
            continue
        if str(doc.get("master_key") or "") == master_id or str(doc.get("calligrapher") or "") == master_id:
            return p, doc
    return None, None


def load_master_morphology(cfg: MoguConfig, script: str, master_id: str | None) -> dict[str, dict[str, float | str]]:
    _path, doc = _find_master_asset(cfg, script, master_id)
    if not doc:
        return {}
    return _normalize_stats(
        doc.get("morphology_macro"), source="master_prior",
        default_n=float(doc.get("glyph_count") or 0), force_source=True,
    )


def _load_charset_index(cfg: MoguConfig, script: str) -> dict[str, dict[str, Any]]:
    path = _charset_path(cfg, script)
    if not path.exists():
        return {}
    try:
        st = path.stat()
    except OSError:
        return {}
    key = (str(path), int(st.st_mtime_ns), int(st.st_size))
    cached = _CHARSET_CACHE.get(key)
    if cached is not None:
        return cached
    index: dict[str, dict[str, Any]] = {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ch = row.get("char")
                if ch:
                    index[str(ch)] = row
    except OSError:
        return {}
    if len(_CHARSET_CACHE) >= 6:
        _CHARSET_CACHE.pop(next(iter(_CHARSET_CACHE)))
    _CHARSET_CACHE[key] = index
    return index


def load_char_row(cfg: MoguConfig, script: str, char: str) -> dict[str, Any] | None:
    if not char:
        return None
    return _load_charset_index(cfg, script).get(char)


def _derive_material_hints(metrics: dict[str, dict[str, Any]]) -> dict[str, float]:
    def mean(k: str) -> float | None:
        v = metrics.get(k)
        return _finite(v.get("mean")) if isinstance(v, dict) else None

    ink_mean = mean("ink_tone_mean")
    contrast = mean("ink_tone_contrast")
    flying = mean("flying_white_ratio")
    dry = mean("dry_brush_ratio")
    hints: dict[str, float] = {}
    if dry is not None or flying is not None:
        dry_v = dry if dry is not None else 0.10
        fly_v = flying if flying is not None else 0.02
        hints["dry_edge_crispness"] = round(_clamp(0.25 + 2.2 * fly_v + 1.4 * dry_v, 0.05, 0.95), 4)
        hints["water_load"] = round(_clamp(0.55 - 1.2 * dry_v - 1.6 * fly_v, 0.15, 0.85), 4)
    if contrast is not None:
        hints["tip_ink"] = round(_clamp(0.68 + 0.35 * contrast, 0.55, 0.95), 4)
    if ink_mean is not None:
        hints["belly_ink"] = round(_clamp(0.55 + 0.35 * ink_mean, 0.55, 0.95), 4)
    return hints


def build_morphology_prior(
    cfg: MoguConfig,
    *,
    script: str,
    char: str = "",
    master_id: str | None = None,
) -> dict[str, Any] | None:
    """Merge char > master > category morphology stats into a style-fit prior payload."""
    cat = canonical_script(script)
    category = load_category_morphology(cfg, cat)
    master = load_master_morphology(cfg, cat, master_id)
    char_row = load_char_row(cfg, cat, char) if char else None
    char_raw = _normalize_stats(char_row.get("morphology_stats") if char_row else None, source="char")
    char_observed = bool(
        char_raw
        and any(
            str(v.get("source")) != "category_prior"
            and (float(v.get("n") or 0.0) > 0.0 or str(v.get("source")) in ("raw", "observed", "mixed", "shrunk_to_category"))
            for v in char_raw.values()
        )
    )
    if not category and not master and not char_observed:
        return None

    metrics: dict[str, dict[str, Any]] = {}
    keys = set(category) | set(master) | set(char_raw)
    for k in sorted(keys):
        chosen: dict[str, Any] | None = None
        if char_observed and k in char_raw:
            chosen = dict(char_raw[k])
            chosen.setdefault("source", "char")
        elif k in master:
            chosen = dict(master[k])
        elif k in category:
            chosen = dict(category[k])
        elif k in char_raw:
            chosen = dict(char_raw[k])
        if chosen is None:
            continue
        if k in MORPHOLOGY_TOLERANCES:
            chosen["tolerance"] = MORPHOLOGY_TOLERANCES[k]
            chosen["weight"] = MORPHOLOGY_METRIC_WEIGHTS.get(k, 1.0)
        metrics[k] = chosen

    layout_hints: dict[str, float] = {}
    for k in _LAYOUT_KEYS:
        v = metrics.get(k)
        if isinstance(v, dict) and _finite(v.get("mean")) is not None:
            layout_hints[k] = round(float(v["mean"]), 6)
    material_hints = _derive_material_hints(metrics)

    summary = {
        "category": bool(category),
        "master": bool(master),
        "char": bool(char_row),
        "char_observed": char_observed,
        "metric_count": len(metrics),
        "vector_metric_count": sum(1 for k in metrics if k in MORPHOLOGY_TOLERANCES),
        "layout_metric_count": len(layout_hints),
        "material_hint_count": len(material_hints),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "script": cat,
        "char": char,
        "master_id": master_id,
        "sources": summary,
        "metrics": metrics,
        "layout_hints": layout_hints,
        "material_hints": material_hints,
    }


# ---------------------------------------------------------------------------
# Prototype morphology feature extraction + similarity for retrieval ranking
# ---------------------------------------------------------------------------
def _kind_class(kind: Any) -> str | None:
    k = str(kind or "").strip().lower()
    aliases = {
        "heng": "heng", "horizontal": "heng", "zhe": "heng", "turn": "heng",
        "shu": "shu", "vertical": "shu", "gou": "shu", "hook": "shu",
        "pie": "pie", "left_falling": "pie", "wan": "pie", "curve": "pie",
        "na": "na", "right_falling": "na",
        "dian": "dian", "dot": "dian",
        "ti": "ti", "rising": "ti",
    }
    return aliases.get(k, k if k in ("heng", "shu", "pie", "na", "dian", "ti") else None)


def _resample_widths(widths: list[float], k: int = 12) -> list[float]:
    if not widths:
        return []
    if len(widths) == 1:
        return [widths[0]] * k
    out: list[float] = []
    n = len(widths)
    for i in range(k):
        pos = i * (n - 1) / max(1, k - 1)
        lo = int(math.floor(pos))
        hi = min(n - 1, lo + 1)
        frac = pos - lo
        out.append(widths[lo] * (1.0 - frac) + widths[hi] * frac)
    return out


def _angle_deg(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(dy, dx)) % 180.0


def _abs_ang_diff_180(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def extract_prototype_morphology(proto: dict[str, Any]) -> dict[str, float]:
    """Compute the vector-computable subset of morphology metrics from prototype geometry."""
    strokes = [s for s in (proto.get("strokes") or []) if isinstance(s, dict)]
    if not strokes:
        return {}
    class_counts: dict[str, int] = {}
    chords: list[float] = []
    entry_ratios: list[float] = []
    exit_ratios: list[float] = []
    pointed = 0
    tip_total = 0
    peak_positions: list[float] = []
    peak_counts: list[float] = []
    rises: list[float] = []
    asyms: list[float] = []
    angles: list[float] = []
    endpoints: list[tuple[tuple[float, float], tuple[float, float]]] = []

    for st in strokes:
        cls = _kind_class(st.get("kind"))
        if cls:
            class_counts[cls] = class_counts.get(cls, 0) + 1
        cl = st.get("centerline_em") or []
        pts = [(float(p[0]), float(p[1])) for p in cl if isinstance(p, (list, tuple)) and len(p) >= 2]
        if len(pts) < 2:
            continue
        c = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
        if c <= 1e-9:
            continue
        chords.append(c)
        ang = _angle_deg(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
        angles.append(ang)
        endpoints.append((pts[0], pts[-1]))
        ws = [float(w) for w in (st.get("widths_em") or []) if isinstance(w, (int, float))]
        if len(ws) >= 2:
            med = sorted(ws)[len(ws) // 2] or 1.0
            er = ws[0] / med
            xr = ws[-1] / med
            entry_ratios.append(er)
            exit_ratios.append(xr)
            for r in (er, xr):
                tip_total += 1
                if r <= 0.70:
                    pointed += 1
            env = _resample_widths(ws, 12)
            mean_env = sum(env) / len(env) or 1.0
            peak_positions.append(max(range(len(env)), key=lambda i: env[i]) / (len(env) - 1))
            peak_counts.append(float(sum(
                1 for i in range(1, len(env) - 1)
                if env[i] >= env[i - 1] and env[i] > env[i + 1] and env[i] > mean_env * 1.05
            )))
            half = max(1, len(env) // 2)
            first = sum(env[:half]) / half
            second = sum(env[half:]) / max(1, len(env) - half)
            rises.append(second / first if first > 1e-9 else 1.0)
            asyms.append((sum(env[-4:]) / min(4, len(env)) - sum(env[:4]) / min(4, len(env))) / mean_env)

    out: dict[str, float] = {}
    total = len(chords)
    if total:
        n_cls = sum(class_counts.values()) or 1
        for cls in ("heng", "shu", "pie", "na", "dian", "ti"):
            out[f"class_{cls}_ratio"] = class_counts.get(cls, 0) / n_cls
        probs = [v / n_cls for v in class_counts.values() if v > 0]
        if len(probs) > 1:
            ent = -sum(p * math.log(p) for p in probs) / math.log(6)
        else:
            ent = 0.0
        out["stroke_class_entropy"] = ent
        mean_c = sum(chords) / total
        var_c = sum((x - mean_c) ** 2 for x in chords) / total
        out["length_ratio_cv"] = math.sqrt(var_c) / mean_c if mean_c > 1e-9 else 0.0
        out["max_stroke_ratio"] = max(chords) / sum(chords) if sum(chords) > 1e-9 else 0.0
    if entry_ratios:
        out["entry_tip_ratio_mean"] = sum(entry_ratios) / len(entry_ratios)
    if exit_ratios:
        out["exit_tip_ratio_mean"] = sum(exit_ratios) / len(exit_ratios)
    if tip_total:
        out["pointed_tip_ratio"] = pointed / tip_total
    if peak_positions:
        out["pressure_peak_index_mean"] = sum(peak_positions) / len(peak_positions)
        out["pressure_peak_count_mean"] = sum(peak_counts) / len(peak_counts)
        out["pressure_rise_ratio_mean"] = sum(rises) / len(rises)
        out["pressure_asymmetry_mean"] = sum(asyms) / len(asyms)

    # Connected stroke-pair graph and junction-derived square/round ratio.
    thresh = 40.0
    n = len(endpoints)
    degrees = [0] * n
    turns: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            d = min(
                math.hypot(a[0] - b[0], a[1] - b[1])
                for a in endpoints[i] for b in endpoints[j]
            )
            if d <= thresh:
                degrees[i] += 1
                degrees[j] += 1
                t = _abs_ang_diff_180(angles[i], angles[j])
                if t >= 20.0:
                    turns.append(t)
    if n:
        out["mean_degree"] = sum(degrees) / n
        out["isolated_stroke_ratio"] = sum(1 for d in degrees if d == 0) / n
    if turns:
        out["square_turn_ratio"] = sum(1 for t in turns if t >= 45.0) / len(turns)
        out["round_turn_ratio"] = sum(1 for t in turns if t < 45.0) / len(turns)
    return out


def morphology_similarity(
    prior: dict[str, Any] | None,
    proto: dict[str, Any],
) -> tuple[float, dict[str, float]]:
    """Return (similarity 0..1, per-metric residual map) between a prior and a prototype."""
    if not isinstance(prior, dict):
        return 0.0, {}
    metrics = prior.get("metrics") or {}
    feats = extract_prototype_morphology(proto)
    num = 0.0
    den = 0.0
    residuals: dict[str, float] = {}
    for k, tol in MORPHOLOGY_TOLERANCES.items():
        if k not in feats:
            continue
        v = metrics.get(k)
        if not isinstance(v, dict):
            continue
        target = _finite(v.get("mean"))
        if target is None:
            continue
        w = _finite(MORPHOLOGY_METRIC_WEIGHTS.get(k)) or 1.0
        err = _clamp(abs(feats[k] - target) / max(1e-6, tol), 0.0, 1.0)
        residuals[k] = round(err, 4)
        num += w * err
        den += w
    if den <= 1e-9:
        return 0.0, residuals
    return round(max(0.0, min(1.0, 1.0 - num / den)), 6), residuals


__all__ = [
    "SCHEMA_VERSION",
    "MORPHOLOGY_TOLERANCES",
    "MORPHOLOGY_METRIC_WEIGHTS",
    "build_morphology_prior",
    "load_category_morphology",
    "load_master_morphology",
    "load_char_row",
    "extract_prototype_morphology",
    "morphology_similarity",
]
