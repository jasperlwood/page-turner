"""Synthetic unit tests for non-single barline preservation at mid-line cuts."""

import numpy as np
import pytest

from pageturner.barlines import detect_system_barlines
from pageturner.config import Config
from pageturner.integrity import ImageIntegrityError, PastedLineRecord, _verify_non_single_barlines_intact
from pageturner.layout import _compose_line_crop
from pageturner.models import Barline, BBox, LineSlice, PageImage, System
from pageturner.ownership import compute_page_staff_ownership


def _make_synthetic_barline_page(kind: str) -> tuple[PageImage, System, Barline]:
    """Create a synthetic grayscale page with 5 staff lines and a specific barline at x=400."""
    h, w = 240, 800
    gray = np.full((h, w), 255, dtype=np.uint8)
    s = 12.0
    line_ys = tuple(80.0 + k * s for k in range(5))
    y0, y4 = int(round(line_ys[0])), int(round(line_ys[4]))

    # Staff lines
    for ly in line_ys:
        gray[int(round(ly)) - 1 : int(round(ly)) + 1, 60:740] = 0

    # Opening & closing barlines + synthetic clef header at x=68..90
    gray[y0 : y4 + 1, 60:62] = 0
    gray[y0 - 4 : y4 + 5, 72:84] = 0
    gray[y0 : y4 + 1, 738:740] = 0

    # Barline at x ~ 400
    sp2_y = int(round(0.5 * (line_ys[1] + line_ys[2])))
    sp3_y = int(round(0.5 * (line_ys[2] + line_ys[3])))

    if kind == "single":
        gray[y0 : y4 + 1, 400:402] = 0
    elif kind == "double":
        gray[y0 : y4 + 1, 396:398] = 0
        gray[y0 : y4 + 1, 402:404] = 0
    elif kind == "final":
        gray[y0 : y4 + 1, 395:397] = 0
        gray[y0 : y4 + 1, 401:407] = 0
    elif kind == "repeat_start":
        # Thick line, thin line, then repeat dots to the right
        gray[y0 : y4 + 1, 394:400] = 0
        gray[y0 : y4 + 1, 404:406] = 0
        for dy in (sp2_y, sp3_y):
            gray[dy - 2 : dy + 2, 412:416] = 0
    elif kind == "repeat_end":
        # Repeat dots to the left, thin line, then thick line
        for dy in (sp2_y, sp3_y):
            gray[dy - 2 : dy + 2, 386:390] = 0
        gray[y0 : y4 + 1, 394:396] = 0
        gray[y0 : y4 + 1, 400:406] = 0
    elif kind == "repeat_both":
        # Left dots, thin-thick-thin, right dots
        for dy in (sp2_y, sp3_y):
            gray[dy - 2 : dy + 2, 384:388] = 0
        gray[y0 : y4 + 1, 392:394] = 0
        gray[y0 : y4 + 1, 398:404] = 0
        gray[y0 : y4 + 1, 408:410] = 0
        for dy in (sp2_y, sp3_y):
            gray[dy - 2 : dy + 2, 414:418] = 0
    else:
        raise ValueError(kind)

    page = PageImage(
        page_number=1,
        gray=gray,
        width=w,
        height=h,
        dpi_x=150.0,
        dpi_y=150.0,
        page_width_pt=w * 72.0 / 150.0,
        page_height_pt=h * 72.0 / 150.0,
    )
    sys = System(
        orig_page=1,
        orig_system=1,
        global_index=0,
        line_ys=line_ys,
        staff_space=s,
        staff_x0=60.0,
        staff_x1=740.0,
        crop_y0=40.0,
        crop_y1=170.0,
        content_x0=100.0,
        header_bbox=BBox(60.0, float(y0 - 12), 95.0, float(y4 + 12)),
    )
    barlines = detect_system_barlines(page, sys, Config())
    mid = min(barlines, key=lambda b: abs(b.x - 400.0))
    return page, sys, mid


@pytest.mark.parametrize(
    "kind",
    ["single", "double", "final", "repeat_start", "repeat_end", "repeat_both"],
)
def test_detect_and_preserve_barline_at_cut(kind: str) -> None:
    page, sys, mid = _make_synthetic_barline_page(kind)
    assert mid.kind == kind

    own = compute_page_staff_ownership(page, [sys])
    sys_by_idx = {0: sys}
    local_idx_map = {(1, 0): 0}
    ownership_by_page = {1: own}
    page_map = {1: page}
    cfg = Config()

    split_x = 0.5 * (mid.stroke_x_left + mid.stroke_x_right) if mid.stroke_x_right > 0 else mid.x

    # Earlier line ending at the cut
    ln_left = LineSlice(
        orig_page=1,
        orig_system=1,
        global_system_index=0,
        movement_index=1,
        x_start=sys.staff_x0,
        x_end=mid.x,
        staff_x0=sys.staff_x0,
        staff_x1=sys.staff_x1,
        crop_y0=sys.crop_y0,
        crop_y1=sys.crop_y1,
        line_ys=sys.line_ys,
        staff_space=sys.staff_space,
        bar_start=1,
        bar_end=1,
        start_barline_x_left=sys.staff_x0,
        start_barline_x_right=sys.staff_x0,
        start_barline_kind="single",
        end_barline_x_left=mid.x_left,
        end_barline_x_right=split_x if kind == "repeat_both" else mid.x_right,
        end_barline_kind=kind,
        is_half_left=True,
        is_continuation=False,
    )
    # New line opening at the cut
    ln_right = LineSlice(
        orig_page=1,
        orig_system=1,
        global_system_index=0,
        movement_index=1,
        x_start=mid.x,
        x_end=sys.staff_x1,
        staff_x0=sys.staff_x0,
        staff_x1=sys.staff_x1,
        crop_y0=sys.crop_y0,
        crop_y1=sys.crop_y1,
        line_ys=sys.line_ys,
        staff_space=sys.staff_space,
        bar_start=2,
        bar_end=2,
        start_barline_x_left=split_x if kind == "repeat_both" else mid.x_left,
        start_barline_x_right=mid.x_right,
        start_barline_kind=kind,
        end_barline_x_left=sys.staff_x1,
        end_barline_x_right=sys.staff_x1,
        end_barline_kind="single",
        is_half_left=False,
        is_continuation=True,
    )

    prep_left = _compose_line_crop(ln_left, [sys], sys_by_idx, local_idx_map, ownership_by_page, page_map, cfg)
    prep_right = _compose_line_crop(ln_right, [sys], sys_by_idx, local_idx_map, ownership_by_page, page_map, cfg)

    if kind == "single":
        # Plain single barline trimmed on the new line
        assert prep_right.src_xa > mid.x_right
    elif kind == "repeat_start":
        # Start repeat opens the new line complete (thick + thin + dots) and is not on earlier line
        assert prep_right.src_xa <= int(np.floor(mid.x_left))
        assert prep_left.src_xb <= int(np.floor(mid.x_left))
    elif kind in ("double", "final", "repeat_end"):
        # Closes earlier line complete
        assert prep_left.src_xb >= int(np.ceil(mid.x_right))
        assert prep_right.src_xa > mid.x_right
    elif kind == "repeat_both":
        # Splits into end-repeat half on earlier line and start-repeat half on new line
        assert prep_left.src_xa <= int(np.floor(mid.x_left))
        assert prep_left.src_xb >= int(np.ceil(split_x))
        assert prep_right.src_xa <= int(np.floor(split_x))


def test_barline_integrity_check_catches_bad_crop() -> None:
    """Deliberately bad crop missing part of a repeat_start raises ImageIntegrityError naming page, line, bar."""
    bad_rec = PastedLineRecord(
        output_page=2,
        line_index=3,
        orig_page=1,
        orig_system=1,
        local_system_index=0,
        global_system_index=0,
        bar_start=17,
        bar_end=20,
        scale=1.0,
        is_continuation=True,
        dest_rect_pt=(0.0, 0.0, 100.0, 50.0),
        src_ya=40,
        src_yb=170,
        src_xa=408,  # clipped! misses thick & thin lines at 394..406
        src_xb=740,
        crop_shape=(130, 332),
        music_x_offset=0,
        foreign_mask=np.zeros((130, 332), dtype=bool),
        needs_bar_number=True,
        start_barline_x_left=394.0,
        start_barline_x_right=416.0,
        start_barline_kind="repeat_start",
    )
    with pytest.raises(ImageIntegrityError, match=r"page 2.*line 3.*bar 17"):
        _verify_non_single_barlines_intact(2, [bad_rec])
