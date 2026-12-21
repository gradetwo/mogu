"""Font compilation plane: stroke outlines, pathops union, TTF builder, coverage, and rendering."""

from .builder import FontBuildResult, build_ttf_font
from .coverage import analyze_ttf_coverage, gb2312_hanzi_set
from .outlines import glyph_ir_to_stroke_polygons, stroke_ir_to_polygon
from .render import render_font_qa_sheets
from .union import OutlineValidationError, union_and_validate_polygons

__all__ = [
    "FontBuildResult",
    "OutlineValidationError",
    "analyze_ttf_coverage",
    "build_ttf_font",
    "gb2312_hanzi_set",
    "glyph_ir_to_stroke_polygons",
    "render_font_qa_sheets",
    "stroke_ir_to_polygon",
    "union_and_validate_polygons",
]
