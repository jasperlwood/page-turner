"""Robustness round (2026-12-10): reading never stops on one unreadable symbol.

Synthetic inputs only (no copyrighted material): touching time-signature digits, the
`time` fixes line, scan clean-up gates, and the per-page ownership work cap / time limit.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

from pageturner.config import Config
from pageturner.fixes import FixesError, parse_fixes_file, time_overrides_from_fixes
from pageturner.models import PageImage
from pageturner.ownership import compute_page_staff_ownership
from pageturner.preprocess import preprocess_pages, remove_small_specks, speck_density_per_mp
from pageturner.render import render_pdf
from pageturner.staffs import detect_systems_on_page, erase_staff_lines
from pageturner.symbols import binarize_gray, read_time_signature_in_window

S_PT = 6.2
SX0_PT = 68.0
SX1_PT = 556.0
Y0_PT = 120.0


def _staff_page(page: pymupdf.Page, y0: float) -> None:
    for li in range(5):
        ly = y0 + li * S_PT
        page.draw_line((SX0_PT, ly), (SX1_PT, ly), color=(0, 0, 0), width=0.65)
    page.draw_line((SX0_PT, y0), (SX0_PT, y0 + 4 * S_PT), color=(0, 0, 0), width=0.9)
    page.draw_line((SX1_PT, y0), (SX1_PT, y0 + 4 * S_PT), color=(0, 0, 0), width=0.9)


def _staff_only_pdf(path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for k in range(3):  # a few staves so staff detection has a page to work with
        _staff_page(page, Y0_PT + k * 90.0)
    doc.save(str(path))


def _digit_ink(d: str, height_px: int) -> np.ndarray:
    """A Times Bold digit, cropped to its ink and scaled to `height_px` (0 = white, 255 = ink)."""
    doc = pymupdf.open()
    pg = doc.new_page(width=120, height=120)
    pg.insert_text((20, 100), d, fontname="tibo", fontsize=96, color=(0, 0, 0))
    pix = pg.get_pixmap(dpi=144, colorspace=pymupdf.csGRAY)
    g = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    ys, xs = np.nonzero(g < 128)
    ink = 255 - g[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    w = max(1, int(round(ink.shape[1] * height_px / ink.shape[0])))
    return cv2.resize(ink, (w, height_px), interpolation=cv2.INTER_AREA)


def _paste_touching_meter(page: PageImage, sys0, num: str, den: str, x0: int, overlap_px: int) -> None:
    """Paste `num` over `den`, each two staff spaces tall, overlapping at the middle line."""
    s = sys0.staff_space
    y2 = int(round(sys0.line_ys[2]))
    hd = int(round(2.0 * s)) + overlap_px
    top, bot = _digit_ink(num, hd), _digit_ink(den, hd)
    g = page.gray.copy()
    ty0 = y2 + overlap_px - hd
    g[ty0 : ty0 + hd, x0 : x0 + top.shape[1]] = np.minimum(
        g[ty0 : ty0 + hd, x0 : x0 + top.shape[1]], 255 - top
    )
    by0 = y2 - overlap_px
    g[by0 : by0 + hd, x0 : x0 + bot.shape[1]] = np.minimum(
        g[by0 : by0 + hd, x0 : x0 + bot.shape[1]], 255 - bot
    )
    page.gray = g


@pytest.mark.parametrize("num,den", [("3", "4"), ("2", "4"), ("3", "8"), ("6", "8")])
def test_touching_time_signature_digits_are_split_at_middle_line(tmp_path: Path, num: str, den: str) -> None:
    pdf = tmp_path / "staff.pdf"
    _staff_only_pdf(pdf)
    page = render_pdf(pdf, dpi=200)[0]
    systems = detect_systems_on_page(page)
    assert systems, "staff not detected"
    sys0 = systems[0]
    s = sys0.staff_space
    x0 = int(round(sys0.staff_x0 + 3.0 * s))
    _paste_touching_meter(page, sys0, num, den, x0, overlap_px=2)
    bw = binarize_gray(page.gray)

    # Precondition: the two digits really are one tall connected glyph.
    xa, xb = x0 - int(0.5 * s), x0 + int(2.5 * s)
    ya, yb = int(sys0.line_ys[0] - s), int(sys0.line_ys[4] + s)
    clean = erase_staff_lines(bw[ya:yb, xa:xb], tuple(ly - ya for ly in sys0.line_ys), s)
    n, _, st, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    tall = [i for i in range(1, n) if st[i, cv2.CC_STAT_HEIGHT] >= 3.3 * s and st[i, cv2.CC_STAT_WIDTH] < 2.5 * s]
    assert tall, "digits do not form one tall glyph"

    res = read_time_signature_in_window(page.gray, bw, sys0, xa, xb, strict_mid_measure=False)
    assert res is not None
    assert res[0] == f"{num}/{den}"


def test_time_fix_line_parses_and_conflicts(tmp_path: Path) -> None:
    ok = tmp_path / "a.fixes.txt"
    ok.write_text("time I 4/4\ntime 2 C|\n")
    over = time_overrides_from_fixes(parse_fixes_file(ok))
    assert over == {1: "4/4", 2: "C|"}

    bad_den = tmp_path / "b.fixes.txt"
    bad_den.write_text("time I 4/5\n")
    with pytest.raises(FixesError):
        parse_fixes_file(bad_den)

    conflict = tmp_path / "c.fixes.txt"
    conflict.write_text("time I 4/4\ntime 1 3/4\n")
    with pytest.raises(FixesError):
        time_overrides_from_fixes(parse_fixes_file(conflict))


def test_time_override_invalidates_analysis_cache(tmp_path: Path) -> None:
    from pageturner.cache import load_analysis_cache, save_analysis_cache

    sig = inspect_params(save_analysis_cache)
    assert "time_overrides" in sig
    assert "time_overrides" in inspect_params(load_analysis_cache)


def inspect_params(fn) -> set[str]:
    import inspect

    return set(inspect.signature(fn).parameters)


def _page(gray: np.ndarray, is_scan: bool) -> PageImage:
    h, w = gray.shape
    return PageImage(
        page_number=1,
        gray=gray,
        width=w,
        height=h,
        page_width_pt=w * 72.0 / 300.0,
        page_height_pt=h * 72.0 / 300.0,
        dpi_x=300.0,
        dpi_y=300.0,
        is_scan=is_scan,
    )


def test_scan_cleanup_only_runs_on_dirty_scans() -> None:
    rng = np.random.default_rng(0)
    clean = np.full((1200, 900), 255, np.uint8)
    for y in range(300, 900, 120):  # some staff-like lines
        clean[y : y + 3, 80:820] = 0
    dirty = clean.copy()
    # Halftone show-through: thousands of 1-2 px grey specks.
    ys = rng.integers(0, 1200, 20000)
    xs = rng.integers(0, 900, 20000)
    dirty[ys, xs] = 120
    cfg = Config()
    assert speck_density_per_mp(clean) < cfg.scan_speck_gate_per_mp
    assert speck_density_per_mp(dirty) > cfg.scan_speck_gate_per_mp

    p_clean_vector = _page(clean.copy(), is_scan=False)
    p_dirty_vector = _page(dirty.copy(), is_scan=False)
    p_dirty_scan = _page(dirty.copy(), is_scan=True)
    preprocess_pages([p_clean_vector, p_dirty_vector, p_dirty_scan], cfg)
    assert np.array_equal(p_clean_vector.gray, clean)  # vector pages: never touched
    assert np.array_equal(p_dirty_vector.gray, dirty)
    assert speck_density_per_mp(p_dirty_scan.gray) < cfg.scan_speck_gate_per_mp
    assert any("dirty scan" in n for n in p_dirty_scan.notes)
    # The staff-like lines survive the clean-up.
    assert (p_dirty_scan.gray[300:303, 100:800] < 128).mean() > 0.95


def test_remove_small_specks_keeps_notehead_dots() -> None:
    img = np.full((60, 60), 255, np.uint8)
    img[10, 10] = 0  # 1 px speck
    img[30:34, 30:34] = 0  # 16 px dot (an augmentation dot at this scale)
    out, n = remove_small_specks(img, max_area=4)
    assert n == 1
    assert out[10, 10] == 255
    assert (out[30:34, 30:34] == 0).all()


def _many_pieces_page(tmp_path: Path) -> tuple[PageImage, list]:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for k in range(3):
        _staff_page(page, Y0_PT + k * 90.0)
    pdf = tmp_path / "pieces.pdf"
    doc.save(str(pdf))
    pg = render_pdf(pdf, dpi=150)[0]
    systems = detect_systems_on_page(pg)
    rng = np.random.default_rng(1)
    g = pg.gray.copy()
    # Scatter isolated 2x2 marks between the staves (thousands of separate pieces).
    for _ in range(4000):
        y = int(rng.integers(int(systems[0].line_ys[4]) + 8, int(systems[1].line_ys[0]) - 8))
        x = int(rng.integers(150, 1100))
        g[y : y + 2, x : x + 2] = 0
    pg.gray = g
    return pg, systems


def test_ownership_component_cap_groups_pieces(tmp_path: Path) -> None:
    pg, systems = _many_pieces_page(tmp_path)
    cfg = Config(ownership_max_components=500)
    own = compute_page_staff_ownership(pg, systems, cfg=cfg)
    assert any("over the 500 cap" in n for n in own.notes)
    assert own.owner_map.shape == pg.gray.shape


def test_ownership_time_limit_warns_instead_of_stalling(tmp_path: Path) -> None:
    pg, systems = _many_pieces_page(tmp_path)
    cfg = Config(ownership_page_time_limit_s=1e-9)  # 0 means "no limit"
    own = compute_page_staff_ownership(pg, systems, cfg=cfg)
    assert any("time limit" in n for n in own.notes)
    # Every inked piece between the staves still has an owner.
    between = own.owner_map[int(systems[0].line_ys[4]) + 8 : int(systems[1].line_ys[0]) - 8, :]
    ink = pg.gray[int(systems[0].line_ys[4]) + 8 : int(systems[1].line_ys[0]) - 8, :] < 128
    assert (between[ink] >= 0).all()
