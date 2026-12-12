"""Digit reading behind multi-bar rest counts and meters (2026-12-11, Sonata 2 bar 56).

On Sonata 2 a line opened with clef, a 3/8 set two staff spaces after it, and a 7-bar rest.
The meter was not read (spaced too far from the clef; its '3' read as '8' because a staff
line closed its open side), so its digits sat in the rest's bar; the bold '7' was too wide
for the bar-number digit width; and a courtesy 9/16 at a line end was counted as a bar. Each
rule here is general; the synthetic inputs are drawn, never copied from a score.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

import pageturner.barlines as barlines
from pageturner.barlines import _count_enclosed_holes, match_digit_component_with_margin, read_number_from_crop
from pageturner.render import render_pdf
from pageturner.staffs import detect_systems_on_page
from pageturner.symbols import _first_ink_x_after, _left_side_open, binarize_gray, read_time_signature_in_window
from tests.test_robustness import _digit_ink, _paste_touching_meter, _staff_only_pdf


def _digit_between_lines(d: str, font: str, s: float = 20.5) -> tuple[np.ndarray, np.ndarray]:
    """A digit two staff spaces tall with three staff lines through it (top, middle, bottom)."""
    doc = pymupdf.open()
    pg = doc.new_page(width=200, height=200)
    sp = s * 72 / 300
    y0 = 60.0
    for k in range(3):
        pg.draw_line((40, y0 + k * sp), (120, y0 + k * sp), width=0.25)
    pg.insert_text((70, y0 + 2 * sp), d, fontname=font, fontsize=2.0 * sp / 0.68)
    pix = pg.get_pixmap(dpi=300, colorspace=pymupdf.csGRAY)
    ink = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width) < 128
    k = 300 / 72
    ya, yb = int((y0 - 0.35 * sp) * k), int((y0 + 2.35 * sp) * k) + 1
    reg = ink[ya:yb, int(60 * k) : int(110 * k)]
    mask = np.zeros(reg.shape[0], bool)
    half = max(1, int(round(0.09 * s)))
    for kk in range(3):
        r = int(round((y0 + kk * sp) * k)) - ya
        mask[max(0, r - half) : r + half + 1] = True
    free = reg.copy()
    free[mask] = False
    cols = np.flatnonzero(free.any(axis=0))
    return reg[:, cols[0] : cols[-1] + 1], mask


@pytest.mark.parametrize("font", ["tibo", "tiro"])
def test_open_left_beside_inner_staff_line_separates_3_from_0_6_8_9(font: str) -> None:
    """A '3' is open on the left where the middle staff line crosses it; 0, 6, 8, 9 are not."""
    assert _left_side_open(*_digit_between_lines("3", font))
    for d in "0689":
        assert not _left_side_open(*_digit_between_lines(d, font)), d


def test_loopless_shape_is_not_an_eight(monkeypatch: pytest.MonkeyPatch) -> None:
    """When '8' only narrowly beats '3', a shape with no enclosed hole is a '3'."""
    assert _count_enclosed_holes((_digit_ink("3", 60) > 128).astype(np.uint8) * 255) == 0
    eight = (_digit_ink("8", 60) > 128).astype(np.uint8) * 255
    assert _count_enclosed_holes(eight) == 2

    monkeypatch.setattr(barlines, "match_digit_scores", lambda *a, **k: {"8": 0.70, "3": 0.64, "1": 0.3})
    three = (_digit_ink("3", 60) > 128).astype(np.uint8) * 255
    assert match_digit_component_with_margin(three)[0] == "3"
    assert match_digit_component_with_margin(eight)[0] == "8"  # real loops: stays an 8
    # A clear '8' win is never overturned, holes or not.
    monkeypatch.setattr(barlines, "match_digit_scores", lambda *a, **k: {"8": 0.86, "3": 0.63})
    assert match_digit_component_with_margin(three)[0] == "8"


def _count_crop(digit: str, s: float, aspect: float) -> np.ndarray:
    """A bold digit 2 s tall at the given width/height ratio, above a staff line."""
    h = int(round(2.0 * s))
    ink = _digit_ink(digit, h)
    ink = cv2.resize(ink, (int(round(aspect * h)), h), interpolation=cv2.INTER_AREA)
    crop = np.full((int(round(3.95 * s)), int(round(8 * s))), 255, np.uint8)
    x0, y0 = int(round(3 * s)), int(round(0.6 * s))
    crop[y0 : y0 + h, x0 : x0 + ink.shape[1]] = 255 - ink
    crop[int(round(3.6 * s)) : int(round(3.6 * s)) + 2, :] = 0  # top staff line
    return crop


def test_wide_printed_count_is_read_but_broad_pencil_digit_is_not() -> None:
    """A multi-rest count 2 s tall is ~1.6 s wide (over the 1.55 s bar-number limit): read it
    when it has printed proportions (<= 0.82 of its height), not a broad pencilled digit."""
    s = 20.5
    kw = dict(
        staff_space=s,
        min_digit_h_s=1.50,
        max_digit_h_s=2.50,
        font_styles=("tibo", "hebo", "tiro"),
        min_score=0.43,
        filter_staff_connected_y=int(round(3.6 * s)),
    )
    printed = _count_crop("7", s, aspect=0.80)
    assert printed.shape[1] > 0 and 0.80 * 2.0 * s > 1.55 * s
    assert read_number_from_crop(printed, **kw)[0] == 7
    assert read_number_from_crop(_count_crop("2", s, aspect=0.95), **kw)[0] is None


def _meter_page(tmp_path: Path, num: str, den: str):
    pdf = tmp_path / "staff.pdf"
    _staff_only_pdf(pdf)
    page = render_pdf(pdf, dpi=200)[0]
    sys0 = detect_systems_on_page(page)[0]
    x0 = int(round(sys0.staff_x0 + 3.0 * sys0.staff_space))
    _paste_touching_meter(page, sys0, num, den, x0, overlap_px=2)
    return page, sys0, x0


@pytest.mark.parametrize("num,den", [("9", "16"), ("3", "16"), ("12", "16")])
def test_touching_meter_with_two_digit_denominator(tmp_path: Path, num: str, den: str) -> None:
    """A two-digit number beside a joined digit stack is read with it, and a denominator is
    read as a power of two (9/16 was dropped as '9/10')."""
    page, sys0, x0 = _meter_page(tmp_path, num, den)
    s = sys0.staff_space
    res = read_time_signature_in_window(
        page.gray, binarize_gray(page.gray), sys0, x0 - int(0.5 * s), x0 + int(3.5 * s), strict_mid_measure=False
    )
    assert res is not None and res[0] == f"{num}/{den}"


@pytest.mark.parametrize("num,den", [("5", "8"), ("5", "4"), ("3", "8")])
def test_touching_meter_with_stroke_cut_by_staff_line(tmp_path: Path, num: str, den: str) -> None:
    """Erasing a staff line can cut a stroke of the top digit (a '5' top bar) into its own
    piece; that piece still belongs to the digit stack."""
    page, sys0, x0 = _meter_page(tmp_path, num, den)
    s = sys0.staff_space
    g = page.gray.copy()
    yl = int(round(sys0.line_ys[1]))
    half = max(1, int(round(0.09 * s)))
    g[yl + half + 1 : yl + half + 1 + max(2, int(0.15 * s)), x0 - 2 : x0 + int(2.5 * s)] = 255
    page.gray = g
    res = read_time_signature_in_window(
        page.gray, binarize_gray(page.gray), sys0, x0 - int(0.5 * s), x0 + int(3.5 * s), strict_mid_measure=False
    )
    assert res is not None and res[0] == f"{num}/{den}"


def test_line_start_meter_found_after_header_tail_and_gap(tmp_path: Path) -> None:
    """The first symbol after the clef/key is found even when the clef's tail runs past the
    header box and the meter is set two staff spaces further on."""
    page, sys0, x_meter = _meter_page(tmp_path, "3", "8")
    s = sys0.staff_space
    g = page.gray.copy()
    x_from = x_meter - int(round(2.2 * s))
    tail_y = int(round(sys0.line_ys[2]))
    g[tail_y - int(s) : tail_y + int(s), x_from - int(0.6 * s) : x_from + int(0.4 * s)] = 0  # clef tail
    page.gray = g
    bw = binarize_gray(page.gray)
    x = _first_ink_x_after(bw, sys0, float(x_from), max_gap_s=3.0)
    assert abs(x - x_meter) <= 0.3 * s
    # Nothing after the header: the start point is kept
    assert _first_ink_x_after(bw, sys0, float(sys0.staff_x1 - 2 * s), max_gap_s=1.5) == pytest.approx(
        sys0.staff_x1 - 2 * s, abs=1.0
    )
