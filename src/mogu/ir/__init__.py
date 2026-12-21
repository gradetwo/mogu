"""IR schema loading, validation, canonicalization, and L0 migration utilities."""

from mogu.ir.canonical import (
    CANONICAL_SCRIPTS,
    canonical_script,
    make_glyph_id,
    sha256_bytes,
    sha256_file,
    sha256_json,
    validate_affine_invertible,
)
from mogu.ir.validate import (
    ValidationError,
    validate_constraints,
    validate_crop_manifest,
    validate_ir,
    validate_style_pack,
    validate_verdict,
)

__all__ = [
    "CANONICAL_SCRIPTS",
    "ValidationError",
    "canonical_script",
    "make_glyph_id",
    "sha256_bytes",
    "sha256_file",
    "sha256_json",
    "validate_affine_invertible",
    "validate_constraints",
    "validate_crop_manifest",
    "validate_ir",
    "validate_style_pack",
    "validate_verdict",
]
