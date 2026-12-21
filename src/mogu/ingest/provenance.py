"""Provenance grading, statistical weights, and anti-pollution enforcement."""

from __future__ import annotations

from enum import StrEnum


class ProvenanceGrade(StrEnum):
    AUTHENTIC = "authentic"
    TRACING_COPY = "tracing_copy"
    LATER_COPY = "later_copy"
    IMITATION_A = "imitation_A"
    SYNTHETIC = "synthetic"


PROVENANCE_WEIGHTS: dict[str, float] = {
    ProvenanceGrade.AUTHENTIC.value: 1.0,
    ProvenanceGrade.TRACING_COPY.value: 0.6,
    ProvenanceGrade.LATER_COPY.value: 0.3,
    ProvenanceGrade.IMITATION_A.value: 0.25,
    ProvenanceGrade.SYNTHETIC.value: 0.0,
}

STYLE_PACK_ALLOWED_GRADES = frozenset({
    ProvenanceGrade.AUTHENTIC.value,
    ProvenanceGrade.TRACING_COPY.value,
})

CATEGORY_ALLOWED_GRADES = frozenset({
    ProvenanceGrade.AUTHENTIC.value,
    ProvenanceGrade.TRACING_COPY.value,
    ProvenanceGrade.LATER_COPY.value,
})


def provenance_weight(grade: str, overrides: dict[str, float] | None = None) -> float:
    table = overrides or PROVENANCE_WEIGHTS
    if grade not in table:
        raise ValueError(f"Unknown provenance_grade: {grade}")
    return float(table[grade])


def is_allowed_in_style_pack(grade: str, *, include_tracing_copy: bool = True) -> bool:
    """Hard rule: imitations and synthetic glyphs may NEVER pollute a master's style_pack."""
    if grade == ProvenanceGrade.AUTHENTIC.value:
        return True
    if include_tracing_copy and grade == ProvenanceGrade.TRACING_COPY.value:
        return True
    return False


def is_allowed_in_category_skeleton(grade: str) -> bool:
    return grade in CATEGORY_ALLOWED_GRADES


def detect_self_reference(imitation_sha: str, authentic_shas: set[str]) -> bool:
    return bool(imitation_sha and imitation_sha in authentic_shas)
