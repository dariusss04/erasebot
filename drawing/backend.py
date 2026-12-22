"""What the UI calls. SVG geometry, colors, fill (hatching). Robot actions go through motion.franka."""
from __future__ import annotations

from .colors import match_color
from .hatching import FillSettings
from .svg_pipeline import SvgDrawing, SvgError, group_by_marker, load_svg, order_strokes, svg_to_strokes

__all__ = ["FillSettings", "SvgDrawing", "SvgError", "group_by_marker", "load_svg", "match_color", "order_strokes",
           "svg_to_strokes"]
