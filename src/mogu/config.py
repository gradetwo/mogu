"""Configuration loader and validator for Mogu v2 (zero hardcoded absolute paths)."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PathsConfig:
    root: Path
    os_v2: Path
    runs: Path
    plates: Path
    legacy: Path

    @property
    def layer0_dir(self) -> Path:
        return self.os_v2 / "layer0_structural"

    @property
    def layer1_dir(self) -> Path:
        return self.os_v2 / "layer1_categories"

    @property
    def layer2_dir(self) -> Path:
        return self.os_v2 / "layer2_masters"

    @property
    def glyphs_dir(self) -> Path:
        return self.os_v2 / "glyphs"

    @property
    def rejected_dir(self) -> Path:
        return self.os_v2 / "glyphs" / "rejected"

    @property
    def materials_dir(self) -> Path:
        return self.os_v2 / "materials"

    @property
    def fonts_dir(self) -> Path:
        return self.os_v2 / "fonts"

    @property
    def blobs_dir(self) -> Path:
        return self.os_v2 / "blobs"

    @property
    def db_path(self) -> Path:
        return self.os_v2 / "index.sqlite"

    @property
    def review_queue_path(self) -> Path:
        return self.os_v2 / "review_queue.jsonl"


@dataclass(frozen=True)
class YanshiConfig:
    fit_bin: str = "yanshi-fit"
    version: str = "0.3.x"
    timeout_sec: int = 300
    jobs: int = 4
    cli_protocol: str = "auto"  # "auto" | "yanshi_cli" | "v2_request"
    work_size: int = 256


@dataclass(frozen=True)
class VisionConfig:
    provider: str = "openai_compatible"
    endpoint: str = ""
    api_key_env: str = ""
    model_curator: str = ""
    model_fit_critic: str = ""
    model_style_auditor: str = ""
    model_blind_rank: str = ""
    model_font_qa: str = ""
    model_noise_curator: str = ""
    model_repair_critic: str = ""
    model_stroke_repair: str = ""
    model_font_repair: str = ""
    temperature: float = 0.0
    timeout_seconds: int = 120
    max_retries: int = 2
    max_vlm_concurrency: int = 4
    max_refine_rounds: int = 4
    max_style_refine_rounds: int = 2
    cache_dir: Path = Path("os/v2/vlm_cache")


@dataclass(frozen=True)
class GatesConfig:
    ingest_min_confidence: float = 0.50
    skeleton_min_confidence: float = 0.65
    font_min_geometry_score: float = 0.62
    fit_pass_overall: float = 88.0
    fit_pass_structure: float = 85.0
    fit_pass_min_dimension: float = 82.0
    fit_min_confidence: float = 0.70
    style_pass_likeness: float = 80.0
    calibration_min_agreement: float = 0.85
    outlier_robust_z: float = 3.5
    shrinkage_prior_strength: float = 25.0


@dataclass(frozen=True)
class FontsConfig:
    units_per_em: int = 1000
    ascender: int = 880
    descender: int = -120
    line_gap: int = 0
    charset: str = "gb2312"
    license: str = "MITNC-1.0"


@dataclass(frozen=True)
class MoguConfig:
    paths: PathsConfig
    yanshi: YanshiConfig = field(default_factory=YanshiConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    gates: GatesConfig = field(default_factory=GatesConfig)
    provenance_weights: dict[str, float] = field(
        default_factory=lambda: {
            "authentic": 1.0,
            "tracing_copy": 0.6,
            "later_copy": 0.3,
            "imitation_A": 0.25,
            "synthetic": 0.0,
        }
    )
    fonts: FontsConfig = field(default_factory=FontsConfig)
    config_path: Path | None = None

    def ensure_dirs(self) -> None:
        for d in (
            self.paths.os_v2,
            self.paths.layer0_dir,
            self.paths.layer1_dir,
            self.paths.layer2_dir,
            self.paths.glyphs_dir,
            self.paths.rejected_dir,
            self.paths.materials_dir,
            self.paths.fonts_dir,
            self.paths.blobs_dir,
            self.paths.runs,
            self.paths.plates,
            self.vision.cache_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


def _resolve_path(base: Path, raw: str) -> Path:
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def _find_default_config(start: Path | None = None) -> Path | None:
    env_cfg = os.environ.get("MOGU_CONFIG")
    if env_cfg:
        p = Path(env_cfg).expanduser().resolve()
        if p.exists():
            return p
    cur = (start or Path.cwd()).resolve()
    for candidate in [cur, *cur.parents]:
        cfg = candidate / "mogu.toml"
        if cfg.exists():
            return cfg
    return None


def load_config(config_path: str | Path | None = None, root_override: str | Path | None = None) -> MoguConfig:
    """Load mogu.toml and resolve all relative paths against config directory (or cwd)."""
    explicit_cfg = config_path is not None and str(config_path).strip() != ""
    cfg_file = Path(config_path).expanduser().resolve() if explicit_cfg else _find_default_config()
    if explicit_cfg and (cfg_file is None or not cfg_file.exists()):
        raise FileNotFoundError(f"Mogu config file not found: {config_path}")
    raw: dict[str, Any] = {}
    if cfg_file and cfg_file.exists():
        raw = tomllib.loads(cfg_file.read_text(encoding="utf-8"))
        base_dir = cfg_file.parent
    else:
        base_dir = Path.cwd().resolve()

    p_sec = raw.get("paths", {})
    if root_override is not None:
        root = Path(root_override).expanduser().resolve()
    elif os.environ.get("MOGU_ROOT"):
        root = Path(os.environ["MOGU_ROOT"]).expanduser().resolve()
    else:
        root = _resolve_path(base_dir, str(p_sec.get("root", ".")))
    paths = PathsConfig(
        root=root,
        os_v2=_resolve_path(root, str(p_sec.get("os_v2", "os/v2"))),
        runs=_resolve_path(root, str(p_sec.get("runs", "os/v2/runs"))),
        plates=_resolve_path(root, str(p_sec.get("plates", "os/v2/plates"))),
        legacy=_resolve_path(root, str(p_sec.get("legacy", "legacy"))),
    )

    y_sec = raw.get("yanshi", {})
    yanshi = YanshiConfig(
        fit_bin=str(y_sec.get("fit_bin", "yanshi-fit")),
        version=str(y_sec.get("version", "0.3.x")),
        timeout_sec=int(y_sec.get("timeout_sec", 300)),
        jobs=int(y_sec.get("jobs", 4)),
        cli_protocol=str(y_sec.get("cli_protocol", "auto")),
        work_size=int(y_sec.get("work_size", 256)),
    )

    v_sec = raw.get("vision", {})
    vision = VisionConfig(
        provider=str(v_sec.get("provider", "openai_compatible")),
        endpoint=str(v_sec.get("endpoint", "")),
        api_key_env=str(v_sec.get("api_key_env", "")),
        model_curator=str(v_sec.get("model_curator", "")),
        model_fit_critic=str(v_sec.get("model_fit_critic", "")),
        model_style_auditor=str(v_sec.get("model_style_auditor", "")),
        model_blind_rank=str(v_sec.get("model_blind_rank", "")),
        model_font_qa=str(v_sec.get("model_font_qa", "")),
        model_noise_curator=str(v_sec.get("model_noise_curator", "")),
        model_repair_critic=str(v_sec.get("model_repair_critic", "")),
        model_stroke_repair=str(v_sec.get("model_stroke_repair", "")),
        model_font_repair=str(v_sec.get("model_font_repair", "")),
        temperature=float(v_sec.get("temperature", 0.0)),
        timeout_seconds=int(v_sec.get("timeout_seconds", 120)),
        max_retries=int(v_sec.get("max_retries", 2)),
        max_vlm_concurrency=int(v_sec.get("max_vlm_concurrency", 4)),
        max_refine_rounds=int(v_sec.get("max_refine_rounds", 4)),
        max_style_refine_rounds=int(v_sec.get("max_style_refine_rounds", 2)),
        cache_dir=_resolve_path(root, str(v_sec.get("cache_dir", "os/v2/vlm_cache"))),
    )

    g_sec = raw.get("gates", {})
    gates = GatesConfig(
        ingest_min_confidence=float(g_sec.get("ingest_min_confidence", 0.50)),
        skeleton_min_confidence=float(g_sec.get("skeleton_min_confidence", 0.65)),
        font_min_geometry_score=float(g_sec.get("font_min_geometry_score", 0.62)),
        fit_pass_overall=float(g_sec.get("fit_pass_overall", 88.0)),
        fit_pass_structure=float(g_sec.get("fit_pass_structure", 85.0)),
        fit_pass_min_dimension=float(g_sec.get("fit_pass_min_dimension", 82.0)),
        fit_min_confidence=float(g_sec.get("fit_min_confidence", 0.70)),
        style_pass_likeness=float(g_sec.get("style_pass_likeness", 80.0)),
        calibration_min_agreement=float(g_sec.get("calibration_min_agreement", 0.85)),
        outlier_robust_z=float(g_sec.get("outlier_robust_z", 3.5)),
        shrinkage_prior_strength=float(g_sec.get("shrinkage_prior_strength", 25.0)),
    )

    pw_sec = raw.get("provenance", {}).get("weights", {})
    weights = {
        "authentic": float(pw_sec.get("authentic", 1.0)),
        "tracing_copy": float(pw_sec.get("tracing_copy", 0.6)),
        "later_copy": float(pw_sec.get("later_copy", 0.3)),
        "imitation_A": float(pw_sec.get("imitation_A", 0.25)),
        "synthetic": float(pw_sec.get("synthetic", 0.0)),
    }
    if isinstance(pw_sec, dict):
        for k, v in pw_sec.items():
            if k not in weights and not isinstance(v, bool):
                try:
                    fv = float(v)
                    if fv == fv:
                        weights[str(k)] = fv
                except (TypeError, ValueError):
                    pass

    f_sec = raw.get("fonts", {})
    fonts = FontsConfig(
        units_per_em=int(f_sec.get("units_per_em", 1000)),
        ascender=int(f_sec.get("ascender", 880)),
        descender=int(f_sec.get("descender", -120)),
        line_gap=int(f_sec.get("line_gap", 0)),
        charset=str(f_sec.get("charset", "gb2312")),
        license=str(f_sec.get("license", "MITNC-1.0")),
    )

    return MoguConfig(
        paths=paths,
        yanshi=yanshi,
        vision=vision,
        gates=gates,
        provenance_weights=weights,
        fonts=fonts,
        config_path=cfg_file,
    )
