"""Vision plane: pluggable VLM providers, deterministic panels, rubrics, roles, and calibration."""

from .calibration import compute_calibration_metrics
from .panels import (
    generate_blind_rank_sheet,
    generate_curator_overlay,
    generate_fit_critic_panel,
    generate_style_audit_sheet,
)
from .provider import (
    AnthropicVLMProvider,
    CachedVLMProvider,
    FixtureVLMProvider,
    OpenAICompatibleVLMProvider,
    VLMProvider,
    VLMResponse,
    create_vlm_provider,
)
from .queue import HumanReviewQueue
from .verdicts import (
    HARD_VETO_CODES,
    GateDecision,
    VerdictConsistencyError,
    evaluate_fit_verdict,
    validate_verdict_consistency,
)

__all__ = [
    "AnthropicVLMProvider",
    "CachedVLMProvider",
    "FixtureVLMProvider",
    "GateDecision",
    "HARD_VETO_CODES",
    "HumanReviewQueue",
    "OpenAICompatibleVLMProvider",
    "VLMProvider",
    "VLMResponse",
    "VerdictConsistencyError",
    "compute_calibration_metrics",
    "create_vlm_provider",
    "evaluate_fit_verdict",
    "generate_blind_rank_sheet",
    "generate_curator_overlay",
    "generate_fit_critic_panel",
    "generate_style_audit_sheet",
    "validate_verdict_consistency",
]
