"""Composition plane: style_fit request building, candidate dedup, and constraint generation."""

from .candidates import CandidateRecord, collect_and_deduplicate_candidates, compute_dhash
from .constraints import ALLOWED_PARAM_ACTIONS, ALLOWED_TOPOLOGY_ACTIONS, build_agent_constraints
from .request_builder import build_style_fit_request

__all__ = [
    "ALLOWED_PARAM_ACTIONS",
    "ALLOWED_TOPOLOGY_ACTIONS",
    "CandidateRecord",
    "build_agent_constraints",
    "build_style_fit_request",
    "collect_and_deduplicate_candidates",
    "compute_dhash",
]
