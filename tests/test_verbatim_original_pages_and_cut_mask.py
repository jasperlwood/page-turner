"""Synthetic tests for verbatim untouched original pages and next-bar cut masking."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf

from pageturner.barlines import reconcile_movements_and_bar_numbers
from pageturner.config import Config
from pageturner.layout import _compose_line_crop, compose_output_pdf
from pageturner.models import BBox, Barline, LineSlice, Measure, PageImage, PagePlan, System
from pageturner.ownership import compute_page_staff_ownership
from pageturner.turns import compute_page_fit, plan_pages


def _make_blank_page(page_num: int, w: int = 2550, h: int = 3300) -> PageImage:
    gray = np.full((h, w), 255, dtype=np.uint8)
    return PageImage(
        page_number=page_num,
        width=w,
        height=h,
        dpi_x=300.0,
        dpi_y=300.0,
        page_width_pt=w * 72.0 / 300.0,
        page_height_pt=h * 72.0 / 300.0,
        gray=gray,
    )


def _make_system(
    page: PageImage,
    sys_num: int,
    global_index: int,
    y0: int,
    s: float = 16.0,
    x0: int = 200,
    x1: int = 2350,
    n_bars: int = 4,
    end_kind: str = "single",
    crop_pad_top: float = 2.0,
    crop_pad_bot: float = 2.0,
) -> System:
    line_ys = (
        float(y0),
        float(y0 + s),
        float(y0 + 2 * s),
        float(y0 + 3 * s),
        float(y0 + 4 * s),
    )
    for y in line_ys:
        cv2.line(page.gray, (x0, int(round(y))), (x1, int(round(y))), 0, 2)

    top_y = int(round(line_ys[0]))
    bot_y = int(round(line_ys[4]))
    bar_xs = [int(round(x0 + (x1 - x0) * k / n_bars)) for k in range(n_bars + 1)]
    barlines: list[Barline] = []
    for idx, bx in enumerate(bar_xs):
        kind = end_kind if idx == len(bar_xs) - 1 else "single"
        if kind == "final":
            cv2.line(page.gray, (bx - 8, top_y), (bx - 8, bot_y), 0, 2)
            cv2.line(page.gray, (bx, top_y), (bx, bot_y), 0, 6)
        else:
            cv2.line(page.gray, (bx, top_y), (bx, bot_y), 0, 2)
        barlines.append(
            Barline(
                orig_page=page.page_number,
                orig_system=sys_num,
                x=float(bx),
                x_left=float(bx - 8 if kind == "final" else bx - 1),
                x_right=float(bx + 3 if kind == "final" else bx + 1),
                y0=float(top_y),
                y4=float(bot_y),
                kind=kind,
            )
        )

    measures: list[Measure] = []
    for b_idx in range(n_bars):
        bx0 = float(bar_xs[b_idx])
        bx1 = float(bar_xs[b_idx + 1])
        nx = int(round(0.5 * (bx0 + bx1)))
        ny = int(round(line_ys[2]))
        cv2.circle(page.gray, (nx, ny), max(3, int(round(0.38 * s))), 0, -1)
        measures.append(
            Measure(
                orig_page=page.page_number,
                orig_system=sys_num,
                movement_index=1,
                bar_start=1 + b_idx,
                bar_end=1 + b_idx,
                bar_span=1,
                bbox=BBox(bx0, float(top_y), bx1, float(bot_y)),
                left_barline_x=bx0,
                right_barline_x=bx1,
                ends_with_kind=end_kind if b_idx == n_bars - 1 else "single",
            )
        )

    return System(
        orig_page=page.page_number,
        orig_system=sys_num,
        global_index=global_index,
        line_ys=line_ys,
        staff_space=s,
        staff_x0=float(x0),
        staff_x1=float(x1),
        crop_y0=float(line_ys[0] - crop_pad_top * s),
        crop_y1=float(line_ys[4] + crop_pad_bot * s),
        content_x0=float(x0) + 3.0 * s,
        barlines=barlines,
        measures=measures,
        opening_time_sig="4/4",
        opening_beats_per_bar=4.0,
    )


def test_complete_original_page_under_12_lines_with_tall_title_passes_verbatim(tmp_path: Path) -> None:
    """An untouched original page (<12 lines) with a tall title header fits at 1.0 and embeds verbatim."""
    p1 = _make_blank_page(1)
    s = 18.0

    # Tall title + composer/instrument block occupying top ~900px of page 1
    cv2.putText(p1.gray, "CONCERTO", (780, 260), cv2.FONT_HERSHEY_SIMPLEX, 3.2, 0, 8, cv2.LINE_AA)
    cv2.putText(p1.gray, "Violine Solo", (980, 420), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 4, cv2.LINE_AA)
    cv2.putText(p1.gray, "I.", (1240, 560), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 4, cv2.LINE_AA)

    # Only 6 systems (fewer than 12), starting low because of the tall title block.
    # Make system 0's crop_y0 include the entire tall title block (~900px tall).
    systems: list[System] = []
    for i in range(6):
        sy = _make_system(
            p1,
            sys_num=i + 1,
            global_index=i,
            y0=960 + i * 360,
            s=s,
            n_bars=4,
            end_kind="final" if i == 5 else "single",
            crop_pad_top=2.0,
            crop_pad_bot=2.0,
        )
        systems.append(sy)
    systems[0].crop_y0 = 120.0

    lines = [
        LineSlice(
            orig_page=1,
            orig_system=sy.orig_system,
            global_system_index=sy.global_index,
            movement_index=1,
            x_start=sy.staff_x0,
            x_end=sy.staff_x1,
            staff_x0=sy.staff_x0,
            staff_x1=sy.staff_x1,
            crop_y0=sy.crop_y0,
            crop_y1=sy.crop_y1,
            line_ys=sy.line_ys,
            staff_space=sy.staff_space,
            bar_start=1 + (sy.orig_system - 1) * 4,
            bar_end=sy.orig_system * 4,
        )
        for sy in systems
    ]

    cfg = Config(include_bar_numbers=False)
    fits, scale, _gap = compute_page_fit(
        lines,
        page_h=float(p1.height),
        cfg=cfg,
        title_height_px=600.0,
        all_orig_page_counts={1: 6},
    )
    assert fits is True
    assert abs(scale - 1.0) < 1e-6

    mvts = reconcile_movements_and_bar_numbers([p1], systems)
    plans = plan_pages([p1], systems, mvts, cfg=cfg)
    assert len(plans) == 1
    assert len(plans[0].lines) == 6
    assert abs(plans[0].scale - 1.0) < 1e-6

    ownership = compute_page_staff_ownership(p1, systems)
    out_pdf = tmp_path / "verbatim_p1.pdf"
    integrity_out: dict = {}
    metrics, _, _ = compose_output_pdf(
        pages=[p1],
        systems=systems,
        page_plans=plans,
        header_library={},
        out_pdf_path=out_pdf,
        cfg=cfg,
        integrity_out=integrity_out,
        ownership_by_page={1: ownership},
        include_footer=False,
    )
    assert len(metrics) == 6
    assert integrity_out.get("reused_lines") == 6

    # Render output page at exact source dimensions and verify title pixels & vertical staff position match 1:1
    with pymupdf.open(out_pdf) as doc:
        assert len(doc) == 1
        pix = doc[0].get_pixmap(dpi=300, colorspace=pymupdf.csGRAY, alpha=False)
        out_arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        assert out_arr.shape == p1.gray.shape
        # Title pixels preserved verbatim at original coordinates
        assert np.array_equal(out_arr[150:600, 750:1800], p1.gray[150:600, 750:1800])
        # First staff line stays at original y=960
        assert out_arr[960, 500] < 50


def test_half_left_next_bar_mask_updates_foreign_mask_and_passes_integrity(tmp_path: Path) -> None:
    """When _mask_next_bar_components whitens detached next-bar ink on is_half_left, f_mask records those pixels."""
    p1 = _make_blank_page(1)
    s = 16.0
    sy = _make_system(p1, sys_num=1, global_index=0, y0=400, s=s, n_bars=4, end_kind="single")
    bar2 = sy.barlines[2]

    # Draw a detached notehead strictly to the right of barline 2 (inside the right crop padding)
    nx = int(round(bar2.x_right)) + 14
    ny = int(round(sy.line_ys[2])) - 20
    # Ensure it sits outside the staff line band so _mask_next_bar_components removes it
    cv2.rectangle(p1.gray, (nx, ny - 6), (nx + 10, ny + 4), 0, -1)

    ownership = compute_page_staff_ownership(p1, [sy])
    # Explicitly mark the detached next-bar ink as owned by this same staff (local_system_index=0)
    ownership.owner_map[ny - 6 : ny + 5, nx : nx + 11] = 0
    ln_half = LineSlice(
        orig_page=1,
        orig_system=1,
        global_system_index=0,
        movement_index=1,
        x_start=sy.staff_x0,
        x_end=bar2.x_right + 30.0,
        staff_x0=sy.staff_x0,
        staff_x1=sy.staff_x1,
        crop_y0=sy.crop_y0,
        crop_y1=sy.crop_y1,
        line_ys=sy.line_ys,
        staff_space=sy.staff_space,
        bar_start=1,
        bar_end=2,
        start_barline_x_left=sy.barlines[0].x_left,
        start_barline_x_right=sy.barlines[0].x_right,
        start_barline_kind="single",
        end_barline_x_left=bar2.x_left,
        end_barline_x_right=bar2.x_right,
        end_barline_kind="single",
        is_half_left=True,
        is_continuation=False,
        needs_bar_number=False,
    )

    cfg = Config(include_bar_numbers=False)
    prep = _compose_line_crop(
        ln=ln_half,
        systems=[sy],
        sys_by_idx={0: sy},
        local_idx_map={(1, 0): 0},
        ownership_by_page={1: ownership},
        page_map={1: p1},
        cfg=cfg,
    )

    # Verify the detached next-bar ink was whitened and recorded in cut_clear_mask (NOT foreign_mask)
    rel_x = nx - prep.src_xa
    rel_y = ny - prep.src_ya
    patch_crop = prep.crop[rel_y - 4 : rel_y + 2, rel_x + 2 : rel_x + 8]
    patch_fmask = prep.foreign_mask[rel_y - 4 : rel_y + 2, rel_x + 2 : rel_x + 8]
    assert prep.cut_clear_mask is not None
    patch_cmask = prep.cut_clear_mask[rel_y - 4 : rel_y + 2, rel_x + 2 : rel_x + 8]
    assert np.all(patch_crop == 255)
    assert np.all(patch_cmask)
    assert not np.any(patch_fmask)

    # Full compose_output_pdf + verify_image_integrity must succeed cleanly with zero pixel mismatch
    plan = PagePlan(output_page=1, include_title=False, scale=1.0, system_gap_px=30.0, lines=[ln_half])
    out_pdf = tmp_path / "half_left_masked.pdf"
    integrity_out: dict = {}
    compose_output_pdf(
        pages=[p1],
        systems=[sy],
        page_plans=[plan],
        header_library={},
        out_pdf_path=out_pdf,
        cfg=cfg,
        integrity_out=integrity_out,
        ownership_by_page={1: ownership},
        include_footer=False,
    )
    assert integrity_out.get("pixel_exact") is True
