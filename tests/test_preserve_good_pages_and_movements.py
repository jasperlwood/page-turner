"""Synthetic tests for preserving original page density, good turns, movements, headers, and optional bar numbers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf

from pageturner.barlines import reconcile_movements_and_bar_numbers
from pageturner.config import Config
from pageturner.layout import compose_output_pdf
from pageturner.models import BBox, Barline, Measure, PageImage, System
from pageturner.ownership import compute_page_staff_ownership
from pageturner.turns import LineSlice, compute_page_fit, plan_pages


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


def _draw_staff_and_bars(
    gray: np.ndarray,
    page_num: int,
    sys_num: int,
    y0: int,
    s: float,
    x0: int,
    x1: int,
    n_bars: int = 4,
    end_kind: str = "single",
) -> tuple[tuple[float, float, float, float, float], list[Barline], list[Measure]]:
    line_ys = (
        float(y0),
        float(y0 + s),
        float(y0 + 2 * s),
        float(y0 + 3 * s),
        float(y0 + 4 * s),
    )
    for y in line_ys:
        yi = int(round(y))
        cv2.line(gray, (x0, yi), (x1, yi), 0, 2)

    top_y = int(round(line_ys[0]))
    bot_y = int(round(line_ys[4]))
    bar_xs = [int(round(x0 + (x1 - x0) * k / n_bars)) for k in range(n_bars + 1)]
    barlines: list[Barline] = []
    for idx, bx in enumerate(bar_xs):
        is_last = idx == len(bar_xs) - 1
        kind = end_kind if is_last else "single"
        if kind == "final":
            cv2.line(gray, (bx - 8, top_y), (bx - 8, bot_y), 0, 2)
            cv2.line(gray, (bx, top_y), (bx, bot_y), 0, 6)
        else:
            cv2.line(gray, (bx, top_y), (bx, bot_y), 0, 2)
        barlines.append(
            Barline(
                orig_page=page_num,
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
        cv2.circle(gray, (nx, ny), max(3, int(round(0.38 * s))), 0, -1)
        measures.append(
            Measure(
                orig_page=page_num,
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
    return line_ys, barlines, measures


def _make_system(
    page: PageImage,
    sys_num: int,
    global_index: int,
    y0: int,
    s: float = 15.0,
    x0: int = 200,
    x1: int = 2350,
    n_bars: int = 4,
    end_kind: str = "single",
    crop_pad_top: float = 2.0,
    crop_pad_bot: float = 2.0,
) -> System:
    line_ys, barlines, measures = _draw_staff_and_bars(
        page.gray,
        page_num=page.page_number,
        sys_num=sys_num,
        y0=y0,
        s=s,
        x0=x0,
        x1=x1,
        n_bars=n_bars,
        end_kind=end_kind,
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


def test_dense_13_line_original_page_stays_on_one_output_page() -> None:
    """A dense 13-line original page should fit on 1 output page at 1.0 scale without bloating."""
    cfg = Config()
    page = _make_blank_page(1)
    s = 14.0
    systems: list[System] = []
    for i in range(13):
        y0 = 220 + i * 210
        sys_obj = _make_system(
            page,
            sys_num=i + 1,
            global_index=i,
            y0=y0,
            s=s,
            end_kind="final" if i == 12 else "single",
            crop_pad_top=2.2,
            crop_pad_bot=2.2,
        )
        systems.append(sys_obj)

    lines = [
        LineSlice(
            orig_page=1,
            orig_system=sy.orig_system,
            global_system_index=sy.global_index,
            movement_index=1,
            x_start=180.0,
            x_end=2370.0,
            staff_x0=sy.staff_x0,
            staff_x1=sy.staff_x1,
            crop_y0=sy.crop_y0,
            crop_y1=sy.crop_y1,
            line_ys=sy.line_ys,
            staff_space=s,
            bar_start=1 + (sy.orig_system - 1) * 4,
            bar_end=sy.orig_system * 4,
        )
        for sy in systems
    ]

    fits, scale, _gap = compute_page_fit(lines, page_h=float(page.height), cfg=cfg)
    assert fits is True
    assert abs(scale - 1.0) < 1e-6

    mvts = reconcile_movements_and_bar_numbers([page], systems)
    plans = plan_pages([page], systems, mvts, cfg=cfg)
    assert len(plans) == 1
    assert len(plans[0].lines) == 13


def test_original_good_turn_multibar_rest_stays_untouched() -> None:
    """An original page ending on a multi-bar rest should keep its original page boundary."""
    cfg = Config()
    p1 = _make_blank_page(1)
    p2 = _make_blank_page(2)
    s = 18.0

    systems: list[System] = []
    for i in range(10):
        sy = _make_system(
            p1,
            sys_num=i + 1,
            global_index=i,
            y0=220 + i * 290,
            s=s,
            n_bars=4,
            crop_pad_top=3.0,
            crop_pad_bot=3.0,
        )
        if i == 9:
            m_last = sy.measures[-1]
            m_last.has_multibar_rest = True
            m_last.detected_multibar_count = 4
            m_last.bar_span = 4
            m_last.trailing_rest_beats = 16.0
        systems.append(sy)

    for i in range(10):
        sy = _make_system(
            p2,
            sys_num=i + 1,
            global_index=10 + i,
            y0=220 + i * 290,
            s=s,
            n_bars=4,
            end_kind="final" if i == 9 else "single",
            crop_pad_top=3.0,
            crop_pad_bot=3.0,
        )
        systems.append(sy)

    mvts = reconcile_movements_and_bar_numbers([p1, p2], systems)
    plans = plan_pages([p1, p2], systems, mvts, cfg=cfg)
    assert len(plans) == 2
    assert plans[0].lines[-1].orig_page == 1
    assert plans[0].lines[-1].orig_system == 10
    assert plans[1].lines[0].orig_page == 2
    assert plans[1].lines[0].orig_system == 1


def test_movement_ii_heading_resets_bars_and_keeps_1page_movement_unbroken() -> None:
    """A 'II.' heading after a final double barline resets bar numbers to 1 and keeps Movement II on its own page."""
    cfg = Config()
    p1 = _make_blank_page(1)
    p2 = _make_blank_page(2)
    s = 20.0

    systems: list[System] = []
    for i in range(8):
        sy = _make_system(
            p1,
            sys_num=i + 1,
            global_index=i,
            y0=240 + i * 350,
            s=s,
            n_bars=4,
            end_kind="final" if i == 7 else "single",
            crop_pad_top=3.0,
            crop_pad_bot=3.0,
        )
        systems.append(sy)

    cv2.putText(
        p2.gray,
        "II.",
        (1245, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        0,
        3,
        cv2.LINE_AA,
    )
    for i in range(8):
        sy = _make_system(
            p2,
            sys_num=i + 1,
            global_index=8 + i,
            y0=280 + i * 350,
            s=s,
            n_bars=4,
            end_kind="final" if i == 7 else "single",
            crop_pad_top=3.0,
            crop_pad_bot=3.0,
        )
        systems.append(sy)

    mvts = reconcile_movements_and_bar_numbers([p1, p2], systems)
    assert len(mvts) == 2
    assert mvts[1].start_page == 2
    assert systems[8].first_bar == 1
    assert systems[8].measures[0].bar_start == 1

    plans = plan_pages([p1, p2], systems, mvts, cfg=cfg)
    assert len(plans) == 2
    assert all(ln.movement_index == 1 for ln in plans[0].lines)
    assert all(ln.movement_index == 2 for ln in plans[1].lines)


def test_page1_title_preserved_and_include_bar_numbers_false_omits_stamps(tmp_path: Path) -> None:
    """Page-1 title/composer block is preserved by ownership, and include_bar_numbers=False omits stamped numbers."""
    p1 = _make_blank_page(1)
    s = 15.0
    cv2.putText(p1.gray, "SONATE", (1050, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 0, 4, cv2.LINE_AA)
    cv2.putText(p1.gray, "Violine.", (220, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 3, cv2.LINE_AA)

    systems = [
        _make_system(
            p1,
            sys_num=i + 1,
            global_index=i,
            y0=420 + i * 420,
            s=s,
            n_bars=4,
            end_kind="final" if i == 3 else "single",
        )
        for i in range(4)
    ]

    ownership = compute_page_staff_ownership(p1, systems)
    title_patch = ownership.owner_map[100:160, 1040:1300]
    assert np.any(title_patch == 0)

    cfg = Config(include_bar_numbers=False)
    mvts = reconcile_movements_and_bar_numbers([p1], systems)
    plans = plan_pages([p1], systems, mvts, cfg=cfg)

    out_pdf = tmp_path / "no_bar_nums.pdf"
    compose_output_pdf(
        pages=[p1],
        systems=systems,
        page_plans=plans,
        header_library={},
        out_pdf_path=out_pdf,
        cfg=cfg,
        ownership_by_page={1: ownership},
        include_footer=False,
    )

    with pymupdf.open(out_pdf) as doc:
        assert len(doc) == 1
        words = [w[4] for w in doc[0].get_text("words")]
        assert "5" not in words
        assert "9" not in words
        assert "13" not in words
