"""Step 6a: Measure original bar-number style and add missing line-start bar numbers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pymupdf

from pageturner.models import LineSlice, System


@dataclass(frozen=True)
class BarNumberStyle:
    """Measured typography/offset of printed bar numbers in staff-space units."""

    dx_s: float = -0.05
    dy_above_y0_s: float = 2.45
    font_height_s: float = 1.05
    fontname: str = "tiit"


def measure_bar_number_style(systems: list[System]) -> BarNumberStyle:
    """Measure median bar-number offset and height relative to staff_x0 / y0."""
    dxs: list[float] = []
    dys: list[float] = []
    hs: list[float] = []
    for sys in systems:
        bb = sys.printed_bar_number_bbox
        if bb is None:
            continue
        s = sys.staff_space
        dxs.append((bb.x0 - sys.staff_x0) / s)
        dys.append((sys.line_ys[0] - bb.y1) / s)
        hs.append(bb.height / s)

    if not dxs:
        return BarNumberStyle()

    return BarNumberStyle(
        dx_s=float(np.median(dxs)),
        dy_above_y0_s=float(max(1.2, np.median(dys))),
        font_height_s=float(max(0.75, min(1.5, np.median(hs) * 1.35))),
        fontname="tiit",
    )


def draw_missing_bar_numbers(
    out_page: pymupdf.Page,
    line_positions: list[tuple[LineSlice, float, float]],
    scale: float,
    px_per_pt_x: float,
    px_per_pt_y: float,
    style: BarNumberStyle,
) -> None:
    """Draw missing line-start bar numbers matching the original score's style."""
    for ln, rendered_sx0_px, rendered_y0_px in line_positions:
        if not ln.needs_bar_number:
            continue
        s_scaled = ln.staff_space * scale
        x_px = rendered_sx0_px + style.dx_s * s_scaled
        # Baseline sits at dy_above_y0_s above top staff line y0
        y_px = rendered_y0_px - style.dy_above_y0_s * s_scaled
        fontsize_pt = max(6.0, (style.font_height_s * s_scaled) / px_per_pt_y)
        out_page.insert_text(
            pymupdf.Point(x_px / px_per_pt_x, y_px / px_per_pt_y),
            str(ln.bar_start),
            fontname=style.fontname,
            fontsize=fontsize_pt,
            color=(0.08, 0.08, 0.08),
        )
