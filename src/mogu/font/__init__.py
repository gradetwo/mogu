"""Font compilation plane: stroke outlines, pathops union, TTF builder, coverage, and rendering."""

from .builder import FontBuildResult, build_ttf_font
from .chisel import (
    ChiselMaterialProfile,
    DecarveBrushProfile,
    apply_chisel_physics_to_glyph_ir,
    decarve_glyph_ir,
    decarve_stroke_ir,
    apply_chisel_physics_to_stroke_ir,
    measure_chisel_edge_metrics,
    resolve_chisel_profile,
    is_l1_skeleton_glyph_ir,
    resolve_decarve_profile,
)
from .coverage import analyze_ttf_coverage, gb2312_hanzi_set
from .outlines import glyph_ir_to_stroke_polygons, stroke_ir_to_polygon
from .recording import (
    RECORDING_VERSION,
    STROKE_STRIDE,
    decode_recording,
    encode_recording,
    extract_bare_transparent_ink,
    glyph_ir_to_ink_recording,
    save_ink_recording,
    scale_recording,
)
from .render import export_bare_transparent_png, render_font_qa_sheets
from .union import OutlineValidationError, union_and_validate_polygons

__all__ = [
    "ChiselMaterialProfile",
    "DecarveBrushProfile",
    "decarve_glyph_ir",
    "decarve_stroke_ir",
    "FontBuildResult",
    "apply_chisel_physics_to_glyph_ir",
    "apply_chisel_physics_to_stroke_ir",
    "measure_chisel_edge_metrics",
    "resolve_chisel_profile",
    "is_l1_skeleton_glyph_ir",
    "resolve_decarve_profile",
    "OutlineValidationError",
    "analyze_ttf_coverage",
    "build_ttf_font",
    "gb2312_hanzi_set",
    "glyph_ir_to_stroke_polygons",
    "RECORDING_VERSION",
    "STROKE_STRIDE",
    "decode_recording",
    "encode_recording",
    "export_bare_transparent_png",
    "extract_bare_transparent_ink",
    "glyph_ir_to_ink_recording",
    "render_font_qa_sheets",
    "save_ink_recording",
    "scale_recording",
    "stroke_ir_to_polygon",
    "union_and_validate_polygons",
]
