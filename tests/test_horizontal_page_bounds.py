"""Synthetic unit tests for horizontal printable-bounds clamping and proportional scaling."""

from pathlib import Path
import numpy as np
import pymupdf

from pageturner.config import Config
from pageturner.layout import compose_output_pdf
from pageturner.models import BBox, LineSlice, PageImage, PagePlan, System
from pageturner.ownership import compute_page_staff_ownership


def _make_wide_system_page(
    page_w: int = 1275,
    page_h: int = 1650,
    staff_x0: float = 80.0,
    staff_x1: float = 1245.0,
) -> tuple[PageImage, System]:
    gray = np.full((page_h, page_w), 255, dtype=np.uint8)
    s = 12.0
    line_ys = tuple(200.0 + k * s for k in range(5))
    y0, y4 = int(round(line_ys[0])), int(round(line_ys[4]))
    for ly in line_ys:
        gray[int(round(ly)) - 1 : int(round(ly)) + 1, int(staff_x0) : int(staff_x1)] = 0
    gray[y0 : y4 + 1, int(staff_x0) : int(staff_x0) + 2] = 0
    gray[y0 - 4 : y4 + 5, int(staff_x0) + 12 : int(staff_x0) + 24] = 0  # clef
    gray[y0 : y4 + 1, int(staff_x1) - 2 : int(staff_x1)] = 0

    dpi = 150.0
    page = PageImage(
        page_number=1,
        gray=gray,
        width=page_w,
        height=page_h,
        dpi_x=dpi,
        dpi_y=dpi,
        page_width_pt=page_w * 72.0 / dpi,
        page_height_pt=page_h * 72.0 / dpi,
    )
    sys = System(
        orig_page=1,
        orig_system=1,
        global_index=0,
        line_ys=line_ys,
        staff_space=s,
        staff_x0=staff_x0,
        staff_x1=staff_x1,
        crop_y0=160.0,
        crop_y1=290.0,
        content_x0=staff_x0 + 30.0,
        header_bbox=BBox(staff_x0, float(y0 - 12), staff_x0 + 28.0, float(y4 + 12)),
    )
    return page, sys


def test_slightly_overhanging_line_shifts_into_left_margin(tmp_path: Path) -> None:
    """A line overhanging the right margin shifts left into available left margin instead of overflowing."""
    # Page width 1275 px (612 pt at 150 dpi); staff_x0=120, staff_x1=1240 -> at scale=1.0,
    # target_staff_x0_px=120 places x1 past 1275, but shifting left fits cleanly!
    page, sys = _make_wide_system_page(page_w=1275, staff_x0=120.0, staff_x1=1240.0)
    own = compute_page_staff_ownership(page, [sys])
    ln = LineSlice(
        orig_page=1,
        orig_system=1,
        global_system_index=0,
        movement_index=1,
        x_start=sys.staff_x0,
        x_end=sys.staff_x1,
        staff_x0=sys.staff_x0,
        staff_x1=sys.staff_x1,
        crop_y0=sys.crop_y0,
        crop_y1=sys.crop_y1,
        line_ys=sys.line_ys,
        staff_space=sys.staff_space,
        bar_start=1,
        bar_end=4,
        needs_bar_number=True,
    )
    plan = PagePlan(output_page=1, include_title=False, scale=1.0, system_gap_px=20.0, lines=[ln])
    out_pdf = tmp_path / "shift_ok.pdf"
    compose_output_pdf([page], [sys], [plan], {}, out_pdf, Config(), ownership_by_page={1: own})
    with pymupdf.open(out_pdf) as doc:
        p = doc[0]
        for info in p.get_image_info(xrefs=True):
            r = pymupdf.Rect(info["bbox"])
            assert r.x0 > 0.0
            assert r.x1 <= p.rect.width


def test_very_wide_line_scales_down_proportionally_within_bounds(tmp_path: Path) -> None:
    """A line wider than the printable page width scales down proportionally to fit inside margins."""
    # Reference page 1275 px (612 pt), but source system is on a wider 1600 px landscape page
    ref_page, ref_sys = _make_wide_system_page(page_w=1275, staff_x0=80.0, staff_x1=1000.0)
    wide_page, wide_sys = _make_wide_system_page(page_w=1600, staff_x0=60.0, staff_x1=1540.0)
    wide_page.page_number = 2
    wide_sys.orig_page = 2
    wide_sys.orig_system = 1
    wide_sys.global_index = 1

    own1 = compute_page_staff_ownership(ref_page, [ref_sys])
    own2 = compute_page_staff_ownership(wide_page, [wide_sys])
    ln = LineSlice(
        orig_page=2,
        orig_system=1,
        global_system_index=1,
        movement_index=1,
        x_start=wide_sys.staff_x0,
        x_end=wide_sys.staff_x1,
        staff_x0=wide_sys.staff_x0,
        staff_x1=wide_sys.staff_x1,
        crop_y0=wide_sys.crop_y0,
        crop_y1=wide_sys.crop_y1,
        line_ys=wide_sys.line_ys,
        staff_space=wide_sys.staff_space,
        bar_start=5,
        bar_end=8,
        needs_bar_number=True,
    )
    plan = PagePlan(output_page=1, include_title=False, scale=1.0, system_gap_px=20.0, lines=[ln])
    out_pdf = tmp_path / "wide_scaled_ok.pdf"
    metrics, _, _ = compose_output_pdf(
        [ref_page, wide_page],
        [ref_sys, wide_sys],
        [plan],
        {},
        out_pdf,
        Config(),
        ownership_by_page={1: own1, 2: own2},
    )
    assert len(metrics) == 1
    with pymupdf.open(out_pdf) as doc:
        p = doc[0]
        for info in p.get_image_info(xrefs=True):
            r = pymupdf.Rect(info["bbox"])
            assert r.x0 > 0.0
            assert r.x1 <= p.rect.width - 4.0
