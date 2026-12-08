"""Step 6a: Measure original bar-number style and add missing line-start bar numbers."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pymupdf

from pageturner.models import LineSlice, PageImage, System


@dataclass(frozen=True)
class BarNumberStyle:
    """Measured typography/offset/ink of printed bar numbers in staff-space units."""

    dx_s: float = -0.05
    dy_above_y0_s: float = 2.45
    font_height_s: float = 1.05
    fontname: str = "tiro"
    gray: float = 0.08


def measure_bar_number_style(
    systems: list[System],
    pages: list[PageImage] | None = None,
) -> BarNumberStyle:
    """Measure median bar-number offset, height, slant style, and darkness relative to staff_x0 / y0."""
    dxs: list[float] = []
    dys: list[float] = []
    hs: list[float] = []
    slants: list[float] = []
    grays: list[float] = []
    page_map = {p.page_number: p for p in pages} if pages else {}

    for sys in systems:
        bb = sys.printed_bar_number_bbox
        if bb is None:
            continue
        s = sys.staff_space
        dxs.append((bb.x0 - sys.staff_x0) / s)
        dys.append((sys.line_ys[0] - bb.y1) / s)
        hs.append(bb.height / s)

        src_page = page_map.get(sys.orig_page)
        if src_page is not None and len(grays) < 25:
            px0 = max(0, int(np.floor(bb.x0)))
            py0 = max(0, int(np.floor(bb.y0)))
            px1 = min(src_page.width, int(np.ceil(bb.x1)))
            py1 = min(src_page.height, int(np.ceil(bb.y1)))
            if px1 > px0 + 1 and py1 > py0 + 2:
                patch = src_page.gray[py0:py1, px0:px1]
                dark = patch < 190
                ys_d, xs_d = np.where(dark)
                if len(ys_d) >= 8:
                    grays.append(float(np.percentile(patch[ys_d, xs_d], 20)) / 255.0)
                    bw = dark.astype(np.uint8)
                    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
                    for lbl in range(1, n_lbl):
                        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                        if ch >= max(5, int(round(0.42 * s))) and cw >= 2:
                            cy_pts, cx_pts = np.where(labels == lbl)
                            yc = cy_pts.astype(np.float64) - cy_pts.mean()
                            xc = cx_pts.astype(np.float64) - cx_pts.mean()
                            var_y = float(np.sum(yc * yc))
                            if var_y > 1.0:
                                shear = float(np.sum(xc * (-yc)) / var_y)
                                slants.append(shear)

    if not dxs:
        return BarNumberStyle()

    med_slant = float(np.median(slants)) if slants else 0.0
    fontname = "tiit" if med_slant > 0.14 else "tiro"
    gray_val = float(max(0.02, min(0.18, np.median(grays)))) if grays else 0.08

    return BarNumberStyle(
        dx_s=float(np.median(dxs)),
        dy_above_y0_s=float(max(1.2, np.median(dys))),
        font_height_s=float(max(0.75, min(1.5, np.median(hs) * 1.35))),
        fontname=fontname,
        gray=gray_val,
    )


def draw_missing_bar_numbers(
    out_page: pymupdf.Page,
    line_positions: list[tuple[LineSlice, float, float]],
    scale: float,
    px_per_pt_x: float,
    px_per_pt_y: float,
    style: BarNumberStyle,
) -> dict[int, tuple[float, float]]:
    """Draw missing line-start bar numbers matching the original score's style.

    Returns mapping from 0-based line index on `out_page` to placed PDF `(x_pt, y_pt)`.
    """
    placed: dict[int, tuple[float, float]] = {}
    g = float(max(0.0, min(0.25, style.gray)))
    for idx_l, (ln, rendered_sx0_px, rendered_y0_px) in enumerate(line_positions):
        if not ln.needs_bar_number:
            continue
        s_scaled = ln.staff_space * scale
        x_px = rendered_sx0_px + style.dx_s * s_scaled
        # Baseline sits at dy_above_y0_s above top staff line y0, safely inside top page edge
        fontsize_pt = max(6.0, (style.font_height_s * s_scaled) / px_per_pt_y)
        min_y_px = max(10.0, fontsize_pt * px_per_pt_y + 2.0)
        y_px = max(min_y_px, rendered_y0_px - style.dy_above_y0_s * s_scaled)
        pt = pymupdf.Point(x_px / px_per_pt_x, y_px / px_per_pt_y)
        out_page.insert_text(
            pt,
            str(ln.bar_start),
            fontname=style.fontname,
            fontsize=fontsize_pt,
            color=(g, g, g),
        )
        placed[idx_l] = (float(pt.x), float(pt.y))
    return placed
