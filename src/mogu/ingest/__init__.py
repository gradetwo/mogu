"""Ingest layer: provenance grading, Curator manifest consumption, and yanshi-fit IR ingestion."""

from mogu.ingest.curator import consume_crop_manifest
from mogu.ingest.fit_ingest import compute_ingest_confidence, ingest_fit_run
from mogu.ingest.provenance import (
    PROVENANCE_WEIGHTS,
    ProvenanceGrade,
    is_allowed_in_style_pack,
    provenance_weight,
)

__all__ = [
    "PROVENANCE_WEIGHTS",
    "ProvenanceGrade",
    "compute_ingest_confidence",
    "consume_crop_manifest",
    "ingest_fit_run",
    "is_allowed_in_style_pack",
    "provenance_weight",
]
