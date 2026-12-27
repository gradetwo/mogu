"""Rigid-body single-blade stone carving (单刀刻石) physics for GlyphIR outlines.

Models the 2D stone-plane groove mouth produced by a flat-edge steel engraving
chisel cutting brittle-ductile stone:

1. **Asymmetric rigid wedge projection**: roll tilt splits each stroke into a
   clean, near-vertical steep wall (陡壁侧) and a wider oblique lifted bevel
   wall (斜坡掀石侧), preserving total optical stroke weight.
2. **Band-passed directional brittle chipping**: conchoidal stone micro-chipping
   concentrates on the tensile bevel wall (modulated by stone brittleness,
   local curvature, and cross-grain opposition) while the steep wall stays
   razor-clean ("一面齐、一面微毛"). Wavelength is band-limited (12–40 em) so
   TrueType quadratic contour node budgets remain lean and small sizes stay crisp.
3. **Rigid-body entry/exit bevels & hard corner pivots**: synthesizes oblique
   chisel entry facets (`TipMicroContourIr`) and crisp folded outer ridges
   (`CornerPivotMicroAction`) directly consumable by `mogu.font.outlines`.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ChiselMaterialProfile:
    """Physical parameters of the engraving blade and stone substrate."""

    name: str = "custom"
    blade_angle_deg: float = 42.0
    roll_bias: float = 0.56
    entry_cut_angle_deg: float = 36.0
    bevel_flatness: float = 0.72
    corner_ridge_gain: float = 0.45
    min_turn_deg: float = 42.0
    brittleness: float = 0.34
    chip_wavelength_em: float = 24.0
    max_chip_depth_em: float = 9.0
    grain_angle_deg: float = 15.0
    steep_edge_smoothness: float = 0.90
    seed: int = 2026

    @classmethod
    def preset(cls, name: str) -> ChiselMaterialProfile:
        """Return a calibrated blade-and-stone material preset."""
        key = name.strip().lower().replace("-", "_")
        if key in {"jiuchenggong_stele", "jiuchenggong", "oukai_stele", "stele"}:
            return cls(
                name="jiuchenggong_stele",
                blade_angle_deg=40.0,
                roll_bias=0.52,
                entry_cut_angle_deg=35.0,
                bevel_flatness=0.76,
                corner_ridge_gain=0.46,
                min_turn_deg=42.0,
                brittleness=0.28,
                chip_wavelength_em=26.0,
                max_chip_depth_em=7.5,
                grain_angle_deg=12.0,
                steep_edge_smoothness=0.92,
                seed=2026,
            )
        if key in {"qingtian_biankuan", "qingtian", "biankuan", "seal_stone"}:
            return cls(
                name="qingtian_biankuan",
                blade_angle_deg=45.0,
                roll_bias=0.68,
                entry_cut_angle_deg=42.0,
                bevel_flatness=0.84,
                corner_ridge_gain=0.58,
                min_turn_deg=38.0,
                brittleness=0.46,
                chip_wavelength_em=20.0,
                max_chip_depth_em=10.5,
                grain_angle_deg=22.0,
                steep_edge_smoothness=0.94,
                seed=2026,
            )
        if key in {"shoushan_soft", "shoushan", "soft_stone"}:
            return cls(
                name="shoushan_soft",
                blade_angle_deg=36.0,
                roll_bias=0.38,
                entry_cut_angle_deg=28.0,
                bevel_flatness=0.58,
                corner_ridge_gain=0.34,
                min_turn_deg=48.0,
                brittleness=0.18,
                chip_wavelength_em=30.0,
                max_chip_depth_em=5.5,
                grain_angle_deg=8.0,
                steep_edge_smoothness=0.88,
                seed=2026,
            )
        raise ValueError(
            f"Unknown chisel material preset {name!r}; "
            "expected 'jiuchenggong_stele', 'qingtian_biankuan', or 'shoushan_soft'."
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce_override_value(raw: str) -> Any:
    val = raw.strip()
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        if "." not in val and "e" not in low:
            return int(val)
        return float(val)
    except ValueError:
        return val


def _parse_profile_spec(spec: str, valid_fields: set[str]) -> tuple[str | None, dict[str, Any]]:
    """Parse 'preset', 'preset:k=v,k2=v2', or JSON dict string into (preset_name, overrides)."""
    s = spec.strip()
    if not s:
        raise ValueError("Profile specification cannot be empty.")
    if s.startswith("{"):
        parsed = json.loads(s)
        if not isinstance(parsed, dict):
            raise ValueError("JSON profile specification must decode to an object.")
        preset_name = str(parsed["preset"]) if "preset" in parsed else None
        overrides = {k: v for k, v in parsed.items() if k != "preset"}
    elif ":" in s:
        preset_part, kv_part = s.split(":", 1)
        preset_name = preset_part.strip() or None
        overrides = {}
        for item in kv_part.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"Invalid profile override token {item!r}; expected key=value.")
            k, v = item.split("=", 1)
            overrides[k.strip()] = _coerce_override_value(v)
    else:
        return s, {}

    unknown = sorted(set(overrides) - valid_fields)
    if unknown:
        raise ValueError(f"Unknown profile override field(s): {', '.join(unknown)}")
    return preset_name, overrides


def resolve_chisel_profile(
    chisel: ChiselMaterialProfile | str | dict[str, Any] | None,
) -> ChiselMaterialProfile | None:
    """Resolve a profile instance, preset/override string, or dict into a ChiselMaterialProfile."""
    if chisel is None:
        return None
    if isinstance(chisel, ChiselMaterialProfile):
        return chisel
    fields = set(ChiselMaterialProfile.__dataclass_fields__)
    if isinstance(chisel, str):
        preset_name, overrides = _parse_profile_spec(chisel, fields)
        base = ChiselMaterialProfile.preset(preset_name) if preset_name else ChiselMaterialProfile()
        if not overrides:
            return base
        merged = base.to_dict()
        merged.update(overrides)
        return ChiselMaterialProfile(**merged)
    if isinstance(chisel, dict):
        if "preset" in chisel:
            base = ChiselMaterialProfile.preset(str(chisel["preset"]))
            merged = base.to_dict()
            merged.update({k: v for k, v in chisel.items() if k != "preset" and k in merged})
            return ChiselMaterialProfile(**merged)
        valid = {k: v for k, v in chisel.items() if k in fields}
        return ChiselMaterialProfile(**valid)
    raise TypeError(f"Unsupported chisel profile type: {type(chisel).__name__}")


def _extract_centerline_pts(stroke: dict[str, Any]) -> np.ndarray:
    """Extract (N, 2) centerline from polyline or cubic Bézier segments."""
    raw = stroke.get("centerline_em") or stroke.get("centerline")
    if raw:
        pts = np.asarray(raw, dtype=np.float64)
        if pts.ndim == 2 and pts.shape[0] >= 2 and pts.shape[1] >= 2:
            return pts[:, :2]

    bez = stroke.get("centerline_bezier")
    if not isinstance(bez, list) or not bez:
        return np.empty((0, 2), dtype=np.float64)

    chunks: list[np.ndarray] = []
    for seg in bez:
        if not isinstance(seg, dict):
            return np.empty((0, 2), dtype=np.float64)
        try:
            p0 = np.asarray(seg["p0"][:2], dtype=np.float64)
            c1 = np.asarray(seg["c1"][:2], dtype=np.float64)
            c2 = np.asarray(seg["c2"][:2], dtype=np.float64)
            p1 = np.asarray(seg["p1"][:2], dtype=np.float64)
        except Exception:
            return np.empty((0, 2), dtype=np.float64)
        approx_len = (
            math.hypot(float(c1[0] - p0[0]), float(c1[1] - p0[1]))
            + math.hypot(float(c2[0] - c1[0]), float(c2[1] - c1[1]))
            + math.hypot(float(p1[0] - c2[0]), float(p1[1] - c2[1]))
        )
        step = 12.0 if approx_len > 2.5 else 0.015
        steps = max(4, min(64, int(math.ceil(approx_len / step))))
        t = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)[:, None]
        mt = 1.0 - t
        q = (mt**3) * p0 + 3.0 * (mt**2) * t * c1 + 3.0 * mt * (t**2) * c2 + (t**3) * p1
        if chunks and math.hypot(float(q[0, 0] - chunks[-1][-1, 0]), float(q[0, 1] - chunks[-1][-1, 1])) < 1e-4:
            q = q[1:]
        if len(q) > 0:
            chunks.append(q)

    if not chunks:
        return np.empty((0, 2), dtype=np.float64)
    return np.concatenate(chunks, axis=0)


def _interp_1d(values: Any, n_pts: int, default_val: float) -> np.ndarray:
    if values is None:
        return np.full(n_pts, default_val, dtype=np.float64)
    arr = np.asarray(values, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.full(n_pts, default_val, dtype=np.float64)
    if arr.size == n_pts:
        return arr.copy()
    if arr.size == 1:
        return np.full(n_pts, float(arr[0]), dtype=np.float64)
    return np.interp(np.linspace(0.0, 1.0, n_pts), np.linspace(0.0, 1.0, arr.size), arr)


def _resample_preserving_corners(
    pts: np.ndarray,
    w_left: np.ndarray,
    w_right: np.ndarray,
    *,
    step_len: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subdivide segments to <= step_len while keeping every original vertex exact."""
    out_p = [pts[0]]
    out_wl = [float(w_left[0])]
    out_wr = [float(w_right[0])]
    denom = max(1e-3, float(step_len))
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        d = math.hypot(float(p1[0] - p0[0]), float(p1[1] - p0[1]))
        if d < 1e-5:
            continue
        steps = max(1, int(math.ceil(d / denom)))
        for s in range(1, steps + 1):
            t = s / float(steps)
            out_p.append(p0 * (1.0 - t) + p1 * t)
            out_wl.append(float(w_left[i]) * (1.0 - t) + float(w_left[i + 1]) * t)
            out_wr.append(float(w_right[i]) * (1.0 - t) + float(w_right[i + 1]) * t)
    return (
        np.asarray(out_p, dtype=np.float64),
        np.asarray(out_wl, dtype=np.float64),
        np.asarray(out_wr, dtype=np.float64),
    )


def _smooth_value_noise_1d(u: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic C1-smooth 1D value noise in [-1, 1] at coordinate array u."""
    i0 = np.floor(u).astype(np.int64)
    frac = u - i0
    # Quintic smoothstep for band-limited continuity without high-frequency corners
    f = frac * frac * frac * (frac * (frac * 6.0 - 15.0) + 10.0)

    def _hash(k: np.ndarray) -> np.ndarray:
        x = (k.astype(np.uint64) ^ np.uint64(seed & 0xFFFFFFFF)) * np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = x ^ (x >> np.uint64(27))
        return ((x & np.uint64(0xFFFFFF)).astype(np.float64) / float(0xFFFFFF)) * 2.0 - 1.0

    v0 = _hash(i0)
    v1 = _hash(i0 + 1)
    return v0 * (1.0 - f) + v1 * f


def apply_chisel_physics_to_stroke_ir(
    stroke: dict[str, Any],
    profile: ChiselMaterialProfile,
    *,
    stroke_index: int = 0,
) -> dict[str, Any]:
    """Transform a single StrokeIR dict using single-blade stone carving physics.

    Returns a new StrokeIR dictionary without mutating the input.
    """
    pts_raw = _extract_centerline_pts(stroke)
    if len(pts_raw) < 2:
        return copy.deepcopy(stroke)

    # Detect normalized [0, 1] vs em-square [0, 1000] scale
    coord_unit = 0.001 if float(np.max(np.abs(pts_raw))) <= 2.5 else 1.0
    n_raw = len(pts_raw)

    raw_w = stroke.get("widths_em")
    half_default = 28.0 * coord_unit
    if raw_w is not None and len(raw_w) > 0:
        half_w_src = np.asarray(raw_w, dtype=np.float64) * 0.5
    else:
        half_w_src = None
    def _first_nonempty(*vals: Any) -> Any:
        for v in vals:
            if v is None:
                continue
            try:
                if len(v) > 0:
                    return v
            except TypeError:
                return v
        return None

    left_src = _first_nonempty(stroke.get("width_left_em"), stroke.get("width_left"), half_w_src)
    right_src = _first_nonempty(stroke.get("width_right_em"), stroke.get("width_right"), half_w_src)
    wl_raw = np.maximum(2.0 * coord_unit, _interp_1d(left_src, n_raw, half_default))
    wr_raw = np.maximum(2.0 * coord_unit, _interp_1d(right_src, n_raw, half_default))

    # Band-pass wavelength & resampling step
    wavelength = max(12.0, min(48.0, float(profile.chip_wavelength_em))) * coord_unit
    step_len = max(6.0 * coord_unit, min(14.0 * coord_unit, wavelength * 0.45))
    pts, wl_in, wr_in = _resample_preserving_corners(pts_raw, wl_raw, wr_raw, step_len=step_len)
    n = len(pts)
    if n < 2:
        return copy.deepcopy(stroke)

    seg_vecs = np.diff(pts, axis=0)
    seg_lens = np.hypot(seg_vecs[:, 0], seg_vecs[:, 1])
    arc = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_arc = max(float(arc[-1]), 1e-4)
    s_norm = arc / total_arc

    # Unit tangents per vertex
    tangents = np.zeros_like(pts)
    tangents[0] = seg_vecs[0] / max(float(seg_lens[0]), 1e-6)
    tangents[-1] = seg_vecs[-1] / max(float(seg_lens[-1]), 1e-6)
    if n > 2:
        v_mid = pts[2:] - pts[:-2]
        v_len = np.maximum(np.hypot(v_mid[:, 0], v_mid[:, 1]), 1e-6)
        tangents[1:-1] = v_mid / v_len[:, None]

    # Local turning angle & curvature boost + hard corner pivot detection
    turn_rad = np.zeros(n, dtype=np.float64)
    turn_sign = np.zeros(n, dtype=np.float64)
    min_turn_rad = math.radians(max(15.0, min(120.0, float(profile.min_turn_deg))))
    corner_indices: list[int] = []

    for i in range(1, n - 1):
        l0 = float(seg_lens[i - 1])
        l1 = float(seg_lens[i])
        if l0 < 1e-4 or l1 < 1e-4:
            continue
        t0 = seg_vecs[i - 1] / l0
        t1 = seg_vecs[i] / l1
        dot = float(np.clip(t0[0] * t1[0] + t0[1] * t1[1], -1.0, 1.0))
        ang = math.acos(dot)
        cross = float(t0[0] * t1[1] - t0[1] * t1[0])
        turn_rad[i] = ang
        turn_sign[i] = 1.0 if cross >= 0.0 else -1.0
        if ang >= min_turn_rad and 0.06 <= float(s_norm[i]) <= 0.94:
            if not corner_indices or (arc[i] - arc[corner_indices[-1]]) > wavelength * 0.8:
                corner_indices.append(i)

    # Spread curvature influence softly over ~0.6 * wavelength around bends
    curv_boost = np.zeros(n, dtype=np.float64)
    sigma_c = max(wavelength * 0.55, 1e-4)
    for i in range(1, n - 1):
        if turn_rad[i] > 0.18:
            amp = min(1.0, turn_rad[i] / (math.pi * 0.5))
            g = amp * np.exp(-0.5 * ((arc - arc[i]) / sigma_c) ** 2)
            curv_boost = np.maximum(curv_boost, g)

    # Stone grain opposition: sin^2(angle(T, grain)) peaks when cutting across grain
    grain_rad = math.radians(float(profile.grain_angle_deg))
    gx, gy = math.cos(grain_rad), math.sin(grain_rad)
    grain_opp = np.abs(tangents[:, 0] * gy - tangents[:, 1] * gx)

    # 1. Rigid wedge asymmetric projection (preserving total width w_tot)
    w_tot = wl_in + wr_in
    roll = float(np.clip(profile.roll_bias, -0.95, 0.95))
    blade_rad = math.radians(float(np.clip(profile.blade_angle_deg, 20.0, 75.0)))
    # Steeper blade angle concentrates asymmetry slightly more crisply
    wedge_factor = 0.24 + 0.12 * math.sin(blade_rad)
    asym_shift = roll * wedge_factor
    base_wl = w_tot * (0.5 + asym_shift)
    base_wr = w_tot * (0.5 - asym_shift)

    # Slight linear plunge ramp at chisel entry (first 10% of arc)
    plunge_ramp = np.clip(0.84 + 0.16 * (s_norm / 0.10), 0.84, 1.0)
    base_wl = base_wl * plunge_ramp
    base_wr = base_wr * plunge_ramp

    # 2. Band-passed directional brittle chipping (strictly concentrated on bevel side)
    brittle = float(np.clip(profile.brittleness, 0.0, 1.0))
    steep_smooth = float(np.clip(profile.steep_edge_smoothness, 0.0, 1.0))
    max_chip = max(0.0, float(profile.max_chip_depth_em)) * coord_unit

    stroke_seed = (int(profile.seed) * 1000003 + stroke_index * 9176 + 17) & 0xFFFFFFFF
    u_primary = arc / wavelength
    u_secondary = arc / (wavelength * 0.58)
    n1 = _smooth_value_noise_1d(u_primary, stroke_seed)
    n2 = _smooth_value_noise_1d(u_secondary, stroke_seed ^ 0x5F3759DF)
    # Conchoidal stone chips bias slightly outward (chipped-away wider notch)
    raw_chip = 0.65 * n1 + 0.35 * n2
    # Entry impact & corner stress amplify chipping locally
    entry_impact = np.exp(-0.5 * (s_norm / 0.12) ** 2) * 0.45
    stress = brittle * (0.42 + 0.58 * grain_opp + 0.80 * curv_boost + entry_impact)
    # Fade chipping at very last 4% so tip exit stays crisp
    end_taper = np.clip((1.0 - s_norm) / 0.05, 0.15, 1.0)

    half_ref = 0.5 * w_tot
    chip_amp = np.minimum(max_chip, half_ref * 0.30) * stress * end_taper
    # Slight outward bias (+0.20) models stone flaking away from the groove lip
    chip_delta = chip_amp * (raw_chip + 0.20 * np.abs(raw_chip))

    if roll >= 0.0:
        # Left edge = lifted bevel wall (chipped), right edge = steep wall (clean)
        bevel_gain_l = 1.0
        steep_gain_r = 1.0 - steep_smooth
    else:
        # Negative roll_bias flips bevel/steep sides
        bevel_gain_l = 1.0 - steep_smooth
        steep_gain_r = 1.0

    # Independent low-amplitude noise on steep wall (heavily suppressed)
    n_steep = _smooth_value_noise_1d(u_primary * 0.8 + 7.3, stroke_seed ^ 0xA5A5A5A5)
    delta_l = chip_delta * bevel_gain_l if roll >= 0.0 else (chip_amp * n_steep * bevel_gain_l)
    delta_r = (chip_amp * n_steep * steep_gain_r) if roll >= 0.0 else chip_delta * steep_gain_r

    min_half = 2.2 * coord_unit
    wl_out = np.maximum(min_half, base_wl + delta_l)
    wr_out = np.maximum(min_half, base_wr + delta_r)

    # 3. Synthesize rigid-body chisel TipMicroContourIr for entry and exit
    entry_hw = 0.5 * float(wl_out[0] + wr_out[0])
    exit_hw = 0.5 * float(wl_out[-1] + wr_out[-1])
    side_sign = 1.0 if roll >= 0.0 else -1.0
    cut_deg = float(np.clip(profile.entry_cut_angle_deg, 10.0, 62.0)) * side_sign
    bevel_flat = float(np.clip(profile.bevel_flatness, 0.18, 1.0))

    entry_micro = {
        "protrusion_em": round(entry_hw * 0.68, 3),
        "apex_lateral_offset": round(0.28 * roll, 3),
        "apex_sharpness": 0.65,
        "cut_angle_deg": round(cut_deg, 2),
        "bevel_flatness": round(bevel_flat, 3),
        "shoulder_bulge_left": round(0.32 if roll >= 0.0 else -0.08, 3),
        "shoulder_bulge_right": round(-0.08 if roll >= 0.0 else 0.32, 3),
    }

    raw_exit_style = str(stroke.get("exit_style", "round")).strip().lower().replace("-", "_")
    pointed_exits = {
        "tapered", "pressed_tail", "pointed",
        "lu_feng", "lufeng", "exposed",
        "chu_feng", "chufeng", "flick",
        "xuan_zhen", "xuanzhen", "needle",
        "yan_wei", "yanwei", "swallowtail",
    }
    if raw_exit_style in pointed_exits:
        exit_micro = {
            "protrusion_em": round(exit_hw * 1.18, 3),
            "apex_lateral_offset": round(0.18 * roll, 3),
            "apex_sharpness": 0.86,
            "cut_angle_deg": round(-cut_deg * 0.35, 2),
            "bevel_flatness": 0.0,
            "shoulder_bulge_left": round(0.10 if roll >= 0.0 else -0.05, 3),
            "shoulder_bulge_right": round(-0.05 if roll >= 0.0 else 0.10, 3),
        }
    else:
        exit_micro = {
            "protrusion_em": round(exit_hw * 0.56, 3),
            "apex_lateral_offset": round(-0.18 * roll, 3),
            "apex_sharpness": 0.58,
            "cut_angle_deg": round(-cut_deg * 0.65, 2),
            "bevel_flatness": round(max(0.22, bevel_flat * 0.85), 3),
            "shoulder_bulge_left": round(0.20 if roll >= 0.0 else 0.04, 3),
            "shoulder_bulge_right": round(0.04 if roll >= 0.0 else 0.20, 3),
        }

    # 4. Synthesize rigid-body hard corner pivots
    corner_pivots: list[dict[str, Any]] = []
    ridge_gain = float(np.clip(profile.corner_ridge_gain, 0.0, 1.2))
    for ci in corner_indices:
        t0 = seg_vecs[ci - 1] / max(float(seg_lens[ci - 1]), 1e-6)
        t1 = seg_vecs[ci] / max(float(seg_lens[ci]), 1e-6)
        # Outer bisector points away from the concave interior of the turn
        outer_dir = t0 - t1
        olen = math.hypot(float(outer_dir[0]), float(outer_dir[1]))
        if olen < 1e-5:
            continue
        outer_unit = outer_dir / olen
        local_hw = 0.5 * float(wl_out[ci] + wr_out[ci])
        turn_scale = min(1.25, turn_rad[ci] / (math.pi * 0.5))
        mag = local_hw * ridge_gain * turn_scale
        corner_pivots.append(
            {
                "s_norm": round(float(s_norm[ci]), 4),
                "outer_ridge_offset_em": [
                    round(float(outer_unit[0] * mag), 3),
                    round(float(outer_unit[1] * mag), 3),
                ],
                "inner_fillet_radius_em": round(1.4 * coord_unit, 3),
            }
        )

    out_stroke = dict(stroke)
    out_stroke["centerline_em"] = np.round(pts, 3).tolist()
    # Remove centerline_bezier so outlines.py uses our physics-resampled centerline & asymmetric edges directly
    out_stroke.pop("centerline_bezier", None)
    out_stroke["width_left_em"] = np.round(wl_out, 3).tolist()
    out_stroke["width_right_em"] = np.round(wr_out, 3).tolist()
    out_stroke["widths_em"] = np.round(wl_out + wr_out, 3).tolist()
    out_stroke["corner_style"] = "square_chisel"
    if corner_pivots:
        out_stroke["corner_pivots"] = corner_pivots

    tips_existing = out_stroke.get("tips")
    tips_dict = copy.deepcopy(tips_existing) if isinstance(tips_existing, dict) else {}
    tips_dict["entry_micro"] = entry_micro
    tips_dict["exit_micro"] = exit_micro
    out_stroke["tips"] = tips_dict
    return out_stroke


def apply_chisel_physics_to_glyph_ir(
    ir_doc: dict[str, Any],
    profile: ChiselMaterialProfile | str | dict[str, Any],
) -> dict[str, Any]:
    """Apply single-blade stone carving physics across every stroke in a GlyphIR document."""
    resolved = resolve_chisel_profile(profile)
    assert resolved is not None
    out = dict(ir_doc)
    strokes = ir_doc.get("strokes") or []
    out["strokes"] = [
        apply_chisel_physics_to_stroke_ir(st, resolved, stroke_index=idx)
        for idx, st in enumerate(strokes)
    ]
    out["chisel_profile"] = resolved.to_dict()
    return out


def measure_chisel_edge_metrics(stroke_ir: dict[str, Any]) -> dict[str, float]:
    """Measure quantitative steep-vs-bevel roughness and asymmetry on a carved StrokeIR."""
    wl = np.asarray(stroke_ir.get("width_left_em") or [], dtype=np.float64)
    wr = np.asarray(stroke_ir.get("width_right_em") or [], dtype=np.float64)
    if wl.size < 3 or wr.size < 3:
        return {
            "left_roughness_em": 0.0,
            "right_roughness_em": 0.0,
            "roughness_ratio": 1.0,
            "width_asymmetry_ratio": 1.0,
            "corner_pivot_count": float(len(stroke_ir.get("corner_pivots") or [])),
        }
    # Second-difference RMS measures local edge micro-chipping independent of linear taper
    r_left = float(np.sqrt(np.mean(np.diff(wl, n=2) ** 2)))
    r_right = float(np.sqrt(np.mean(np.diff(wr, n=2) ** 2)))
    lo = min(r_left, r_right)
    hi = max(r_left, r_right)
    ratio = hi / max(lo, 1e-6) if hi > 1e-6 else 1.0
    mean_l = float(np.mean(wl))
    mean_r = float(np.mean(wr))
    w_ratio = max(mean_l, mean_r) / max(min(mean_l, mean_r), 1e-6)
    return {
        "left_roughness_em": round(r_left, 4),
        "right_roughness_em": round(r_right, 4),
        "roughness_ratio": round(ratio, 3),
        "width_asymmetry_ratio": round(w_ratio, 3),
        "corner_pivot_count": float(len(stroke_ir.get("corner_pivots") or [])),
    }


@dataclass(frozen=True)
class DecarveBrushProfile:
    """Analytical inverse parameters for recovering brush characteristics from carved/rubbing GlyphIR."""

    name: str = "decarve_standard"
    dechip_sigma_em: float = 24.0
    bevel_smooth_strength: float = 0.88
    steep_smooth_strength: float = 0.28
    recenter_strength: float = 0.80
    ink_meat_gain: float = 0.03
    bevel_relax: float = 0.90
    corner_relax: float = 0.72
    restore_corner_style: str = "round"
    despike: bool = True
    soften_discrete_entry: bool = True
    density_guard: bool = True
    preserve_corner_dwell: bool = True
    corner_protect_deg: float = 35.0
    skip_l1_skeletons: bool = True
    adaptive_roughness_gate: bool = True

    @classmethod
    def preset(cls, name: str) -> DecarveBrushProfile:
        key = name.strip().lower().replace("-", "_")
        if key in {"decarve_stele", "stele_to_brush", "standard"}:
            return cls(
                name="decarve_stele",
                dechip_sigma_em=24.0,
                bevel_smooth_strength=0.90,
                steep_smooth_strength=0.25,
                recenter_strength=0.82,
                ink_meat_gain=0.02,
                bevel_relax=0.92,
                corner_relax=0.75,
                restore_corner_style="round",
                despike=True,
                soften_discrete_entry=True,
                density_guard=True,
            )
        if key in {"decarve_weathered_rubbing", "weathered_rubbing", "rubbing"}:
            return cls(
                name="decarve_weathered_rubbing",
                dechip_sigma_em=28.0,
                bevel_smooth_strength=0.94,
                steep_smooth_strength=0.45,
                recenter_strength=0.78,
                ink_meat_gain=0.07,
                bevel_relax=0.94,
                corner_relax=0.78,
                restore_corner_style="round",
                despike=True,
                soften_discrete_entry=True,
                density_guard=True,
            )
        if key in {"decarve_rubbing_font", "rubbing_font", "stele_font"}:
            return cls(
                name="decarve_rubbing_font",
                dechip_sigma_em=26.0,
                bevel_smooth_strength=0.92,
                steep_smooth_strength=0.42,
                recenter_strength=0.65,
                ink_meat_gain=0.055,
                bevel_relax=0.90,
                corner_relax=0.70,
                restore_corner_style="round",
                despike=True,
                soften_discrete_entry=True,
                density_guard=True,
            )
        raise ValueError(
            f"Unknown decarve profile preset {name!r}; "
            "expected 'decarve_stele', 'decarve_weathered_rubbing', or 'decarve_rubbing_font'."
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_decarve_profile(
    decarve: DecarveBrushProfile | str | dict[str, Any] | None,
) -> DecarveBrushProfile | None:
    """Resolve a profile instance, preset/override string, or dict into a DecarveBrushProfile."""
    if decarve is None:
        return None
    if isinstance(decarve, DecarveBrushProfile):
        return decarve
    fields = set(DecarveBrushProfile.__dataclass_fields__)
    if isinstance(decarve, str):
        preset_name, overrides = _parse_profile_spec(decarve, fields)
        base = DecarveBrushProfile.preset(preset_name) if preset_name else DecarveBrushProfile()
        if not overrides:
            return base
        merged = base.to_dict()
        merged.update(overrides)
        return DecarveBrushProfile(**merged)
    if isinstance(decarve, dict):
        if "preset" in decarve:
            base = DecarveBrushProfile.preset(str(decarve["preset"]))
            merged = base.to_dict()
            merged.update({k: v for k, v in decarve.items() if k != "preset" and k in merged})
            return DecarveBrushProfile(**merged)
        valid = {k: v for k, v in decarve.items() if k in fields}
        return DecarveBrushProfile(**valid)
    raise TypeError(f"Unsupported decarve profile type: {type(decarve).__name__}")


def is_l1_skeleton_glyph_ir(ir_doc: dict[str, Any]) -> bool:
    """Return True if a GlyphIR is a clean L1 category skeleton rather than an extracted rubbing."""
    src = ir_doc.get("source")
    if isinstance(src, dict) and str(src.get("dataset_id") or "") == "l1_category_skeleton":
        return True
    prov = ir_doc.get("provenance")
    if isinstance(prov, dict) and str(prov.get("generated_from") or "") == "mogu_l1_category_skeleton":
        return True
    return False


def _detect_corner_mask(pts: np.ndarray, min_turn_deg: float = 35.0) -> np.ndarray:
    """Detect interior fold/hook vertices (turn angle >= min_turn_deg) to preserve brush corner dwell."""
    n = len(pts)
    mask = np.zeros(n, dtype=bool)
    if n < 3 or min_turn_deg <= 0.0:
        return mask
    vecs = np.diff(pts, axis=0)
    lens = np.hypot(vecs[:, 0], vecs[:, 1])
    l0, l1 = lens[:-1], lens[1:]
    valid = (l0 >= 1e-4) & (l1 >= 1e-4)
    if not np.any(valid):
        return mask
    dots = vecs[:-1, 0] * vecs[1:, 0] + vecs[:-1, 1] * vecs[1:, 1]
    cos_vals = dots / np.where(valid, l0 * l1, 1.0)
    mask[1:-1] = valid & (cos_vals <= math.cos(math.radians(min_turn_deg)))
    return mask


def _median_despike_1d(values: np.ndarray, protect_mask: np.ndarray | None = None) -> np.ndarray:
    """3-point median pre-filter removing isolated 1-vertex stone-spall spikes while preserving endpoints/corners."""
    if len(values) < 3:
        return values.copy()
    out = values.copy()
    triples = np.stack([values[:-2], values[1:-1], values[2:]], axis=1)
    med = np.median(triples, axis=1)
    if protect_mask is not None and len(protect_mask) == len(values):
        inner_keep = protect_mask[1:-1]
        out[1:-1] = np.where(inner_keep, values[1:-1], med)
    else:
        out[1:-1] = med
    return out


def _arc_gaussian_smooth_1d(arc: np.ndarray, values: np.ndarray, sigma: float) -> np.ndarray:
    """Arc-length-aware Gaussian low-pass filter preserving endpoints and low-frequency taper."""
    n = len(values)
    if n < 3 or sigma <= 1e-5:
        return values.copy()
    s_norm = (arc - arc[0]) / max(float(arc[-1] - arc[0]), 1e-5)
    trend = values[0] * (1.0 - s_norm) + values[-1] * s_norm
    resid = values - trend

    radius = 4.0 * sigma
    if n > 64:
        lo_idx = np.searchsorted(arc, arc - radius, side="left")
        hi_idx = np.searchsorted(arc, arc + radius, side="right")
        max_span = int(np.max(hi_idx - lo_idx)) if n else 0
    else:
        max_span = n

    if n > 64 and 0 < max_span < n // 2:
        # Vectorized banded gather: O(n * max_span) time & memory instead of O(n^2)
        offsets = np.arange(max_span, dtype=np.intp)[None, :]
        idx = lo_idx[:, None] + offsets
        valid = idx < hi_idx[:, None]
        safe_idx = np.minimum(idx, n - 1)
        d = arc[safe_idx] - arc[:, None]
        w = np.where(valid, np.exp(-0.5 * (d / sigma) ** 2), 0.0)
        w_sum = np.maximum(np.sum(w, axis=1), 1e-9)
        smoothed_resid = np.sum(w * resid[safe_idx], axis=1) / w_sum
    else:
        diff = arc[:, None] - arc[None, :]
        w = np.exp(-0.5 * (diff / sigma) ** 2)
        w_sum = np.maximum(np.sum(w, axis=1), 1e-9)
        smoothed_resid = (w @ resid) / w_sum
    out = trend + smoothed_resid
    out[0] = values[0]
    out[-1] = values[-1]
    return out


def _estimate_ir_ink_density(ir_doc: dict[str, Any]) -> float:
    """Cheap ordering-independent stroke-area proxy (0..1+) used by density_guard."""
    total = 0.0
    max_abs = 0.0
    for stroke in ir_doc.get("strokes") or []:
        pts = _extract_centerline_pts(stroke)
        if len(pts) < 2:
            continue
        max_abs = max(max_abs, float(np.max(np.abs(pts))))
        widths = stroke.get("widths_em") or stroke.get("widths")
        if widths:
            mean_w = float(np.mean(np.asarray(widths, dtype=np.float64)))
        else:
            wl = stroke.get("width_left_em") or stroke.get("width_left")
            wr = stroke.get("width_right_em") or stroke.get("width_right")
            if not wl or not wr:
                continue
            mean_w = float(np.mean(np.asarray(wl, dtype=np.float64)) + np.mean(np.asarray(wr, dtype=np.float64)))
        seg = np.diff(pts, axis=0)
        length = float(np.hypot(seg[:, 0], seg[:, 1]).sum())
        total += length * mean_w
    scale = 1000.0 if max_abs > 2.5 else 1.0
    return float(total / max(scale * scale, 1e-9))


def _estimate_glyph_roughness_em(ir_doc: dict[str, Any]) -> float:
    """Estimate mean high-frequency edge roughness (in em units) across strokes for adaptive gating."""
    vals: list[float] = []
    for st in ir_doc.get("strokes") or []:
        pts = _extract_centerline_pts(st)
        if len(pts) < 3:
            continue
        scale = 1000.0 if float(np.max(np.abs(pts))) <= 2.5 else 1.0
        wl = st.get("width_left_em") or st.get("width_left")
        wr = st.get("width_right_em") or st.get("width_right")
        if not wl or not wr:
            raw_w = st.get("widths_em") or st.get("widths")
            if not raw_w or len(raw_w) < 3:
                continue
            arr = np.asarray(raw_w, dtype=np.float64) * 0.5 * scale
            vals.append(float(np.sqrt(np.mean(np.diff(arr, n=2) ** 2))))
            continue
        al = np.asarray(wl, dtype=np.float64) * scale
        ar = np.asarray(wr, dtype=np.float64) * scale
        if al.size >= 3 and ar.size >= 3:
            rl = float(np.sqrt(np.mean(np.diff(al, n=2) ** 2)))
            rr = float(np.sqrt(np.mean(np.diff(ar, n=2) ** 2)))
            vals.append(max(rl, rr))
    return float(np.mean(vals)) if vals else 0.0


def decarve_stroke_ir(
    stroke: dict[str, Any],
    profile: DecarveBrushProfile | str | dict[str, Any] = "decarve_stele",
    *,
    ink_meat_scale: float = 1.0,
    smooth_scale: float = 1.0,
) -> dict[str, Any]:
    """Analytical inverse operator ("透过刀锋看笔锋"): strip carving/weathering artifacts from a StrokeIR.

    1. Optional 3-point median despiking removes isolated stone-spall outlier spikes.
    2. Auto-detects the rougher bevel/chipped side vs cleaner steep side and applies
       asymmetric arc-length Gaussian de-chipping while preserving low-frequency taper.
    3. Re-centers rigid-body wedge asymmetry back toward elastic brush hair symmetry.
    4. Applies density-guarded rubbing-thinning ink-meat compensation.
    5. Relaxes flat chisel entry/exit bevels (both continuous TipMicroContourIr and
       discrete qie_feng/square/chisel styles) and hard corner ridges back to brush curves.
    """
    prof = resolve_decarve_profile(profile)
    assert prof is not None
    pts = _extract_centerline_pts(stroke)
    if len(pts) < 2:
        return copy.deepcopy(stroke)

    coord_unit = 0.001 if float(np.max(np.abs(pts))) <= 2.5 else 1.0
    n = len(pts)

    raw_w = stroke.get("widths_em")
    half_default = 28.0 * coord_unit
    half_w_src = np.asarray(raw_w, dtype=np.float64) * 0.5 if (raw_w is not None and len(raw_w) > 0) else None
    def _first_nonempty_dc(*vals: Any) -> Any:
        for v in vals:
            if v is None:
                continue
            try:
                if len(v) > 0:
                    return v
            except TypeError:
                return v
        return None

    left_src = _first_nonempty_dc(stroke.get("width_left_em"), stroke.get("width_left"), half_w_src)
    right_src = _first_nonempty_dc(stroke.get("width_right_em"), stroke.get("width_right"), half_w_src)
    wl = np.maximum(2.0 * coord_unit, _interp_1d(left_src, n, half_default))
    wr = np.maximum(2.0 * coord_unit, _interp_1d(right_src, n, half_default))

    corner_mask = (
        _detect_corner_mask(pts, float(prof.corner_protect_deg))
        if prof.preserve_corner_dwell
        else np.zeros(n, dtype=bool)
    )
    if prof.despike and n >= 5:
        wl = _median_despike_1d(wl, protect_mask=corner_mask)
        wr = _median_despike_1d(wr, protect_mask=corner_mask)

    seg_vecs = np.diff(pts, axis=0)
    seg_lens = np.hypot(seg_vecs[:, 0], seg_vecs[:, 1])
    arc = np.concatenate([[0.0], np.cumsum(seg_lens)])

    # 1. Detect rougher bevel side vs cleaner steep side
    r_left = float(np.sqrt(np.mean(np.diff(wl, n=2) ** 2))) if n >= 3 else 0.0
    r_right = float(np.sqrt(np.mean(np.diff(wr, n=2) ** 2))) if n >= 3 else 0.0
    sigma = max(4.0, float(prof.dechip_sigma_em)) * coord_unit

    wl_smooth = _arc_gaussian_smooth_1d(arc, wl, sigma)
    wr_smooth = _arc_gaussian_smooth_1d(arc, wr, sigma)

    # Preserve genuine brush corner-dwell pressure thickening at fold/hook vertices
    corner_atten = np.ones(n, dtype=np.float64)
    if np.any(corner_mask):
        corner_idxs = np.flatnonzero(corner_mask)
        for ci in corner_idxs:
            corner_atten[ci] = 0.25
            if ci - 1 > 0:
                corner_atten[ci - 1] = min(corner_atten[ci - 1], 0.60)
            if ci + 1 < n - 1:
                corner_atten[ci + 1] = min(corner_atten[ci + 1], 0.60)

    s_gate = float(np.clip(smooth_scale, 0.0, 1.0))
    b_str = float(np.clip(prof.bevel_smooth_strength, 0.0, 1.0)) * s_gate * corner_atten
    s_str = float(np.clip(prof.steep_smooth_strength, 0.0, 1.0)) * s_gate * corner_atten
    if r_left >= r_right:
        wl_clean = wl * (1.0 - b_str) + wl_smooth * b_str
        wr_clean = wr * (1.0 - s_str) + wr_smooth * s_str
    else:
        wl_clean = wl * (1.0 - s_str) + wl_smooth * s_str
        wr_clean = wr * (1.0 - b_str) + wr_smooth * b_str

    # 2. Re-center rigid single-blade wedge asymmetry back toward elastic brush distribution
    w_tot = wl_clean + wr_clean
    half_sym = 0.5 * w_tot
    rec = float(np.clip(prof.recenter_strength, 0.0, 1.0))
    wl_bal = wl_clean * (1.0 - rec) + half_sym * rec
    wr_bal = wr_clean * (1.0 - rec) + half_sym * rec

    # 3. Density-guarded rubbing thinning / V-trough ink-meat compensation
    eff_gain = float(prof.ink_meat_gain) * max(0.0, float(ink_meat_scale))
    meat_mul = max(0.85, 1.0 + eff_gain)
    min_half = 2.0 * coord_unit
    wl_out = np.maximum(min_half, wl_bal * meat_mul)
    wr_out = np.maximum(min_half, wr_bal * meat_mul)

    out_stroke = dict(stroke)
    out_stroke["centerline_em"] = np.round(pts, 3).tolist()
    out_stroke.pop("centerline_bezier", None)
    out_stroke["width_left_em"] = np.round(wl_out, 3).tolist()
    out_stroke["width_right_em"] = np.round(wr_out, 3).tolist()
    out_stroke["widths_em"] = np.round(wl_out + wr_out, 3).tolist()
    out_stroke["corner_style"] = prof.restore_corner_style

    # 4. Relax rigid chisel tips (both continuous TipMicroContourIr and discrete stele entry enums)
    bevel_relax = float(np.clip(prof.bevel_relax, 0.0, 1.0))
    raw_tips = stroke.get("tips")
    has_entry_micro = isinstance(raw_tips, dict) and isinstance(raw_tips.get("entry_micro"), dict)
    if isinstance(raw_tips, dict):
        tips = dict(raw_tips)
        tips_changed = False
        for tip_key in ("entry_micro", "exit_micro"):
            raw_tm = raw_tips.get(tip_key)
            if not isinstance(raw_tm, dict):
                continue
            orig_bevel = float(raw_tm.get("bevel_flatness", 0.0))
            if orig_bevel > 0.12:
                tm = dict(raw_tm)
                tips[tip_key] = tm
                tips_changed = True
                new_bevel = orig_bevel * (1.0 - bevel_relax)
                tm["bevel_flatness"] = 0.0 if new_bevel < 0.12 else round(new_bevel, 3)
                tm["apex_sharpness"] = round(min(float(tm.get("apex_sharpness", 0.5)), 0.35), 3)
                tm["cut_angle_deg"] = round(float(tm.get("cut_angle_deg", 0.0)) * (1.0 - bevel_relax), 2)
                tm["apex_lateral_offset"] = round(float(tm.get("apex_lateral_offset", 0.0)) * (1.0 - rec), 3)
                tm["shoulder_bulge_left"] = round(float(tm.get("shoulder_bulge_left", 0.0)) * 0.35, 3)
                tm["shoulder_bulge_right"] = round(float(tm.get("shoulder_bulge_right", 0.0)) * 0.35, 3)
        if tips_changed:
            out_stroke["tips"] = tips

    if prof.soften_discrete_entry and not has_entry_micro:
        raw_entry = str(out_stroke.get("entry_style", "")).strip().lower().replace("-", "_")
        if raw_entry in {"qie_feng", "qiefeng", "square", "chisel", "exposed_tip"}:
            out_stroke["entry_style"] = "cang_feng"

    # 5. Relax hard chisel corner_pivots into elastic brush shoulder folds
    corner_relax = float(np.clip(prof.corner_relax, 0.0, 1.0))
    pivots = out_stroke.get("corner_pivots")
    if isinstance(pivots, list) and pivots:
        relaxed_pivots = []
        keep_scale = max(0.0, 1.0 - corner_relax)
        for pv in pivots:
            if not isinstance(pv, dict):
                continue
            npv = copy.deepcopy(pv)
            ridge = npv.get("outer_ridge_offset_em")
            if isinstance(ridge, (list, tuple)) and len(ridge) >= 2:
                npv["outer_ridge_offset_em"] = [
                    round(float(ridge[0]) * keep_scale, 3),
                    round(float(ridge[1]) * keep_scale, 3),
                ]
            npv["inner_fillet_radius_em"] = round(max(float(npv.get("inner_fillet_radius_em", 1.5)), 4.5 * coord_unit), 3)
            relaxed_pivots.append(npv)
        out_stroke["corner_pivots"] = relaxed_pivots

    return out_stroke


def decarve_glyph_ir(
    ir_doc: dict[str, Any],
    profile: DecarveBrushProfile | str | dict[str, Any] = "decarve_stele",
) -> dict[str, Any]:
    """Apply analytical inverse de-carving across every stroke in a GlyphIR document.

    - Skips clean L1 category skeletons when ``profile.skip_l1_skeletons`` is enabled.
    - When ``profile.density_guard`` is enabled, dense multi-stroke glyphs throttle
      ``ink_meat_gain`` down to a 40% floor so enclosed counters stay open in TTF builds.
    - When ``profile.adaptive_roughness_gate`` is enabled, ultra-clean ink glyphs
      (roughness < 1.2 em) smoothly attenuate de-chipping strength.
    """
    prof = resolve_decarve_profile(profile)
    assert prof is not None
    if prof.skip_l1_skeletons and is_l1_skeleton_glyph_ir(ir_doc):
        out = dict(ir_doc)
        meta = prof.to_dict()
        meta["skipped_reason"] = "l1_category_skeleton"
        meta["effective_ink_meat_gain"] = 0.0
        meta["effective_smooth_scale"] = 0.0
        out["decarve_profile"] = meta
        return out

    meat_scale = 1.0
    if prof.density_guard and prof.ink_meat_gain > 0.0:
        est_cov = _estimate_ir_ink_density(ir_doc)
        n_strokes = len(ir_doc.get("strokes") or [])
        # Calibrated to real CJK stele rubbings: full restoration <= 0.12 coverage, floor 0.40 on dense glyphs
        cov_scale = float(np.clip((0.26 - est_cov) / 0.14, 0.45, 1.0))
        stroke_scale = float(np.clip((18 - n_strokes) / 10.0, 0.55, 1.0))
        meat_scale = max(0.40, cov_scale * stroke_scale)

    smooth_scale = 1.0
    if prof.adaptive_roughness_gate:
        rough_em = _estimate_glyph_roughness_em(ir_doc)
        if rough_em < 1.2:
            smooth_scale = float(np.clip(rough_em / 1.2, 0.20, 1.0))

    out = dict(ir_doc)
    out["strokes"] = [
        decarve_stroke_ir(st, prof, ink_meat_scale=meat_scale, smooth_scale=smooth_scale)
        for st in (ir_doc.get("strokes") or [])
    ]
    meta = prof.to_dict()
    meta["effective_ink_meat_gain"] = round(float(prof.ink_meat_gain) * meat_scale, 4)
    meta["effective_smooth_scale"] = round(smooth_scale, 3)
    out["decarve_profile"] = meta
    return out
