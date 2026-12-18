"""Synthetic unit tests for mid-line right-edge crop & next-bar masking."""

from pathlib import Path
import numpy as np
import pytest

from pageturner.barlines import detect_system_barlines
from pageturner.config import Config
from pageturner.integrity import ImageIntegrityError
from pageturner.layout import _compose_line_crop, compose_output_pdf
from pageturner.models import BBox, LineSlice, Movement, PageImage, PagePlan, System, TurnCandidate
from pageturner.ownership import compute_page_staff_ownership


def test_single_bar_midline_cut_with_close_next_bar_accidental_and_slur(tmp_path: Path) -> None:
    """Single-bar segment (bars 2-2) ending at a mid-line barline with a close next-bar sharp & tie."""
    h, w = 300, 900
    gray = np.full((h, w), 255, dtype=np.uint8)
    s = 12.0
    line_ys = tuple(100.0 + k * s for k in range(5))
    y0, y4 = int(round(line_ys[0])), int(round(line_ys[4]))

    # Staff lines
    for ly in line_ys:
        gray[int(round(ly)) - 1 : int(round(ly)) + 1, 60:840] = 0

    # Opening barline, clef, bar 1->2 barline at x=250, bar 2->3 cut barline at x=450, end at x=840
    gray[y0 : y4 + 1, 60:62] = 0
    gray[y0 - 4 : y4 + 5, 72:84] = 0  # clef
    gray[y0 : y4 + 1, 250:252] = 0
    gray[y0 : y4 + 1, 450:452] = 0  # cut barline after bar 2
    gray[y0 : y4 + 1, 838:840] = 0

    # Notehead in kept bar 2 (x=320)
    gray[int(round(y0 + 2 * s)) - 4 : int(round(y0 + 2 * s)) + 4, 315:327] = 0

    # Close accidental (16px tall) in NEXT bar (bar 3) at x=456..464, plus a thin tie crossing x=450..456
    gray[y0 + 6 : y0 + 22, 456:464] = 0
    gray[int(round(y0 + 2 * s)) + 1 : int(round(y0 + 2 * s)) + 3, 446:458] = 0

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
        staff_x1=840.0,
        crop_y0=60.0,
        crop_y1=190.0,
        content_x0=95.0,
        header_bbox=BBox(60.0, float(y0 - 12), 88.0, float(y4 + 12)),
    )
    sys.barlines = detect_system_barlines(page, sys, Config())

    # Build a single-bar LineSlice (bars 2-2) ending at x=450 (mid-line cut)
    ln_single_bar = LineSlice(
        orig_page=1,
        orig_system=1,
        global_system_index=0,
        movement_index=1,
        x_start=251.0,
        x_end=451.0,
        staff_x0=sys.staff_x0,
        staff_x1=sys.staff_x1,
        crop_y0=sys.crop_y0,
        crop_y1=sys.crop_y1,
        line_ys=sys.line_ys,
        staff_space=s,
        bar_start=2,
        bar_end=2,
        start_barline_x_left=250.0,
        start_barline_x_right=252.0,
        start_barline_kind="single",
        end_barline_x_left=450.0,
        end_barline_x_right=452.0,
        end_barline_kind="single",
        is_half_left=True,
        is_continuation=True,
        needs_bar_number=True,
        continuation_clef="treble",
        continuation_key=0,
    )

    own = compute_page_staff_ownership(page, [sys])
    prep = _compose_line_crop(
        ln_single_bar, [sys], {0: sys}, {(1, 0): 0}, {1: own}, {1: page}, Config()
    )
    # Kept bar's ending barline (x=450..452) is preserved, and the 16px next-bar accidental at x=456..464 is not clipped on right edge
    assert prep.src_xb >= 453
    assert prep.crop.shape[1] > 0

    # End-to-end compose_output_pdf (which runs verify_image_integrity) must pass cleanly
    plan = PagePlan(output_page=1, include_title=False, scale=1.0, system_gap_px=20.0, lines=[ln_single_bar])
    out_pdf = tmp_path / "out.pdf"
    compose_output_pdf([page], [sys], [plan], {}, out_pdf, Config(), ownership_by_page={1: own})
    assert out_pdf.exists()


def test_handwritten_margin_ink_anchored_and_warns_without_crashing(tmp_path: Path) -> None:
    """Handwritten margin/edge ink keeps crop anchored to staves/barlines and warns without crashing."""
    h, w = 240, 600
    gray = np.full((h, w), 255, dtype=np.uint8)
    s = 12.0
    line_ys = tuple(80.0 + k * s for k in range(5))
    y0, y4 = int(round(line_ys[0])), int(round(line_ys[4]))
    for ly in line_ys:
        gray[int(round(ly)) - 1 : int(round(ly)) + 1, 60:540] = 0
    gray[y0 : y4 + 1, 60:62] = 0
    gray[y0 : y4 + 1, 538:540] = 0
    # Handwritten-style circle/mark in the margin crossing top crop edge (y=65..90)
    gray[65:90, 200:210] = 0
    # Stray pencil mark far out in right margin (x=565..585, well past staff_x1=540)
    gray[100:115, 565:585] = 0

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
        staff_x1=540.0,
        crop_y0=75.0,
        crop_y1=160.0,
        content_x0=70.0,
    )
    ln = LineSlice(
        orig_page=1,
        orig_system=1,
        global_system_index=0,
        movement_index=1,
        x_start=60.0,
        x_end=540.0,
        staff_x0=60.0,
        staff_x1=540.0,
        crop_y0=75.0,
        crop_y1=160.0,
        line_ys=line_ys,
        staff_space=s,
        bar_start=1,
        bar_end=1,
        needs_bar_number=True,
    )
    own = compute_page_staff_ownership(page, [sys])
    prep = _compose_line_crop(ln, [sys], {0: sys}, {(1, 0): 0}, {1: own}, {1: page}, Config())
    # Horizontal crop stays anchored to staff/barline (does not expand 8*s into x=565..585)
    assert prep.src_xb < 560

    plan = PagePlan(output_page=1, include_title=False, scale=1.0, system_gap_px=20.0, lines=[ln])
    out_pdf = tmp_path / "margin_warn.pdf"
    integrity_summary: dict = {}
    compose_output_pdf(
        [page], [sys], [plan], {}, out_pdf, Config(),
        integrity_out=integrity_summary, ownership_by_page={1: own},
    )
    assert out_pdf.exists()
    assert integrity_summary["clipping_free"] is False
    assert integrity_summary["edge_clipped_lines"] == 1
    assert any("Crop edge clipping detected" in w and "top=" in w for w in integrity_summary["clipping_violations"])


def test_curved_scan_keeps_opening_clef_and_final_bar_whole() -> None:
    """On a gently curved or tilted scan the detected staff start and line end can miss the real
    ones by a few staff spaces. The crop widens while the staff's own ink touches its edge (up to
    3 s left and 8 s right), so the opening clef and the final barline are never sliced off."""
    h, w = 240, 620
    gray = np.full((h, w), 255, dtype=np.uint8)
    s = 12.0
    line_ys = tuple(80.0 + k * s for k in range(5))
    y0, y4 = int(round(line_ys[0])), int(round(line_ys[4]))
    for ly in line_ys:
        gray[int(round(ly)) - 1 : int(round(ly)) + 1, 110:540] = 0  # real staff: x 110..539
    gray[y0 - 10 : y4 + 12, 112:116] = 0  # clef stem from the real staff start
    gray[y0 + 14 : y4 - 6, 110:126] = 0
    gray[y0 : y4 + 1, 536:540] = 0  # final barline at the real staff end

    page = PageImage(
        page_number=1, gray=gray, width=w, height=h, dpi_x=150.0, dpi_y=150.0,
        page_width_pt=w * 72.0 / 150.0, page_height_pt=h * 72.0 / 150.0,
    )
    # Detected 30 px (2.5 s) late at the left and 24 px (2 s) early at the right
    geom = dict(line_ys=line_ys, staff_space=s, staff_x0=140.0, staff_x1=515.0, crop_y0=55.0, crop_y1=170.0)
    sys = System(orig_page=1, orig_system=1, global_index=0, content_x0=150.0, **geom)
    ln = LineSlice(
        orig_page=1, orig_system=1, global_system_index=0, movement_index=1,
        x_start=140.0, x_end=515.0, bar_start=1, bar_end=1, **geom,
    )
    own = compute_page_staff_ownership(page, [sys])
    prep = _compose_line_crop(ln, [sys], {0: sys}, {(1, 0): 0}, {1: own}, {1: page}, Config())
    assert prep.src_xa <= 109  # the whole clef, from the real staff start
    assert prep.src_xb >= 540  # the whole final barline
    # Nothing at either crop edge is cut through
    assert not (prep.crop[:, 0] < 200).any()
    assert not (prep.crop[:, -1] < 200).any()
