"""Regression tests for staff-line fitting, time-signature reading, barlines, H-bar rests, and bridges."""

from __future__ import annotations

import cv2
import numpy as np
import pymupdf
import pytest

from pageturner.barlines import (
    confirm_movement_starts,
    detect_system_barlines,
    movement_start_candidates,
    reconcile_movements_and_bar_numbers,
)
from pageturner.config import Config
from pageturner.integrity import ImageIntegrityError, PastedLineRecord, verify_image_integrity
from pageturner.layout import _draw_continuous_staff_bridge, _locate_local_staff_ys
from pageturner.models import BBox, Barline, Measure, PageImage, System, TurnCandidate
from pageturner.ownership import compute_page_staff_ownership
from pageturner.staffs import (
    _fit_five_lines_in_band,
    _recover_gap_staves,
    detect_systems_on_page,
)
from pageturner.symbols import (
    _analyze_measure_contents,
    _has_ledger_stack,
    _refine_time_sig_line_ys,
    _rest_body_width,
    binarize_gray,
    read_time_signature_in_window,
)
from pageturner.tempo import METRONOME_MAX_UP_S, TempoDetection, detect_tempo_in_region
from pageturner.turns import _contiguous_rest_stats, _filter_uncuttable_midline_candidates
from tests.test_robustness import _digit_ink


def _make_page(gray: np.ndarray, page_num: int = 1) -> PageImage:
    h, w = gray.shape
    return PageImage(
        page_number=page_num,
        gray=gray,
        width=w,
        height=h,
        dpi_x=300.0,
        dpi_y=300.0,
        page_width_pt=float(w),
        page_height_pt=float(h),
    )


def _make_system(
    line_ys: tuple[float, float, float, float, float],
    *,
    x0: float = 80.0,
    x1: float = 1120.0,
    s: float = 20.0,
    page_num: int = 1,
    sys_idx: int = 1,
    global_idx: int = 0,
) -> System:
    return System(
        orig_page=page_num,
        orig_system=sys_idx,
        global_index=global_idx,
        line_ys=line_ys,
        staff_space=s,
        staff_x0=x0,
        staff_x1=x1,
        crop_y0=max(0.0, line_ys[0] - 4.0 * s),
        crop_y1=line_ys[4] + 4.0 * s,
        content_x0=x0,
    )


def _draw_thick_staff(
    gray: np.ndarray,
    line_ys: tuple[float, float, float, float, float],
    x0: int,
    x1: int,
    thickness: int = 4,
    *,
    shift_fn=None,
) -> None:
    half_lo = thickness // 2
    half_hi = thickness - half_lo
    for col in range(x0, x1):
        dy = float(shift_fn(col)) if shift_fn is not None else 0.0
        for ly in line_ys:
            rc = int(round(ly + dy))
            gray[max(0, rc - half_lo) : min(gray.shape[0], rc + half_hi), col] = 0


def _stamp_stacked_meter(
    gray: np.ndarray,
    top_text: str,
    bot_text: str,
    x_center: int,
    line_ys: tuple[float, float, float, float, float],
    s: float,
    *,
    dy_shift: float = 0.0,
) -> tuple[int, int]:
    """Render stacked meter digits onto `gray` aligned to `line_ys + dy_shift`."""
    target_h = int(round(1.92 * s))
    min_x0 = gray.shape[1]
    max_x1 = 0
    for txt, yc in (
        (top_text, 0.5 * (line_ys[0] + line_ys[2]) + dy_shift),
        (bot_text, 0.5 * (line_ys[2] + line_ys[4]) + dy_shift),
    ):
        d = _digit_ink(txt, target_h)
        dh, dw = d.shape
        ya = int(round(yc - 0.5 * dh))
        xa = int(round(x_center - 0.5 * dw))
        roi = gray[ya : ya + dh, xa : xa + dw]
        roi[:] = np.minimum(roi, 255 - d)
        min_x0 = min(min_x0, xa)
        max_x1 = max(max_x1, xa + dw)
    return min_x0, max_x1


def test_time_sig_thick_lines_shifted_curve_tie_and_touching_barline() -> None:
    """4-px thick curved staff lines, tie filament, and barline-touching stacked meter read cleanly."""
    s = 20.0
    h, w = 260, 500
    line_ys = (80.0, 100.0, 120.0, 140.0, 160.0)
    gray = np.full((h, w), 255, dtype=np.uint8)
    _draw_thick_staff(gray, line_ys, 40, 460, thickness=4, shift_fn=lambda _: 8.0)

    # Barline right before a stacked 5/8 meter + thin tie touching its left edge.
    xa, xb = _stamp_stacked_meter(gray, "5", "8", 198, line_ys, s, dy_shift=8.0)
    bar_x = xa - 4
    gray[88 : 168 + 1, bar_x : bar_x + 2] = 0
    gray[106:108, bar_x - 3 : xa + 2] = 0

    bw = binarize_gray(gray)
    sys_obj = _make_system(line_ys, x0=40.0, x1=460.0, s=s)
    pad = bw[int(line_ys[0] - 1.4 * s) : int(line_ys[4] + 1.4 * s), xa - 55 : xb + 55]
    nom_rel = tuple(ly - int(line_ys[0] - 1.4 * s) for ly in line_ys)
    refined = _refine_time_sig_line_ys(pad, nom_rel, s)
    assert all(5.5 <= (r - n) <= 9.5 for r, n in zip(refined, nom_rel))

    res = read_time_signature_in_window(
        gray, bw, sys_obj, float(bar_x + 2), float(xb + 35), strict_mid_measure=True
    )
    assert res is not None
    assert res[0] == "5/8"
    assert res[1] == pytest.approx(2.5)


def test_courtesy_meter_on_curved_staff_end() -> None:
    """A courtesy meter past the nominal staff end on a shifted/curved staff is still read."""
    s = 20.0
    gray = np.full((260, 560), 255, dtype=np.uint8)
    line_ys = (80.0, 100.0, 120.0, 140.0, 160.0)
    _draw_thick_staff(gray, line_ys, 40, 520, thickness=4, shift_fn=lambda x: 6.0 if x > 380 else 0.0)
    gray[86:167, 418:420] = 0
    _stamp_stacked_meter(gray, "3", "4", 448, line_ys, s, dy_shift=6.0)
    bw = binarize_gray(gray)
    sys_obj = _make_system(line_ys, x0=40.0, x1=480.0, s=s)
    res = read_time_signature_in_window(gray, bw, sys_obj, 421.0, 515.0, strict_mid_measure=False)
    assert res is not None and res[0] == "3/4"


def test_high_metronome_respects_prev_system_y_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """High metronome band reaches up to METRONOME_MAX_UP_S unless clipped by prev_system_y_floor."""
    s = 20.0
    gray = np.full((320, 600), 255, dtype=np.uint8)
    line_ys = (200.0, 220.0, 240.0, 260.0, 280.0)
    _draw_thick_staff(gray, line_ys, 50, 550, thickness=2)
    # Paint dark ink in the 6.8 s high band (`y = 55..80`) cleanly above usual word band (4.6 s).
    gray[58:78, 120:200] = 0
    sys_obj = _make_system(line_ys, x0=50.0, x1=550.0, s=s)

    assert METRONOME_MAX_UP_S == pytest.approx(8.0)
    seen_bounds: list[tuple[int, float, bool]] = []

    def fake_detect_band(
        g, sys_o, x_start, x_end, max_up_s, prev_floor, cur_q, mvt_q, *, words: bool
    ):
        ya = max(int(round(prev_floor)), max(0, int(round(sys_o.line_ys[0] - max_up_s * s))))
        seen_bounds.append((ya, max_up_s, words))
        if not words and ya <= 60:
            return TempoDetection(quarter_bpm=160.0, label="MM q=160", source="metronome")
        return None

    monkeypatch.setattr("pageturner.tempo._detect_tempo_in_band", fake_detect_band)

    found = detect_tempo_in_region(
        gray, sys_obj, 50.0, 300.0, is_movement_start=False, prev_system_y_floor=0.0
    )
    assert found is not None and found.quarter_bpm == 160.0
    assert seen_bounds[-1] == (40, METRONOME_MAX_UP_S, False)

    # When the previous system's bottom reaches y=110, the metronome search cannot enter it.
    blocked = detect_tempo_in_region(
        gray, sys_obj, 50.0, 300.0, is_movement_start=False, prev_system_y_floor=110.0
    )
    assert blocked is None
    assert seen_bounds[-1][0] == 110


def test_rest_body_width_ledger_stack_and_break_runs() -> None:
    """Verify `_rest_body_width`, `_has_ledger_stack`, and cross-line/page `_contiguous_rest_stats`."""
    # Whole rest block 20 px wide in body, 22 px on its single top row touching staff line
    img = np.zeros((30, 40), dtype=np.uint8)
    img[10, 9:31] = 255  # 22 px wide top row
    img[11:18, 10:30] = 255  # 20 px body
    assert _rest_body_width(img, 9, 10, 22, 8) == 20

    # Two short horizontal ledger lines spaced ~1s above staff -> detected; empty -> False
    s = 20.0
    clean = np.zeros((220, 120), dtype=np.uint8)
    rel_ys = (80.0, 100.0, 120.0, 140.0, 160.0)
    assert not _has_ledger_stack(clean, rel_ys, s)
    clean[38:40, 40:72] = 255
    clean[58:60, 40:72] = 255
    assert _has_ledger_stack(clean, rel_ys, s)

    # Rest run spanning across end of page 1 S1 into start of page 2 S1
    s1 = _make_system((100.0, 120.0, 140.0, 160.0, 180.0), page_num=1, sys_idx=1, global_idx=0)
    s2 = _make_system((100.0, 120.0, 140.0, 160.0, 180.0), page_num=2, sys_idx=1, global_idx=1)
    m1 = Measure(
        orig_page=1,
        orig_system=1,
        movement_index=1,
        bar_start=1,
        bar_end=1,
        bar_span=1,
        bbox=BBox(80, 80, 200, 200),
        left_barline_x=80,
        right_barline_x=200,
        has_trailing_rest=True,
        trailing_rest_beats=2.0,
        beats_per_bar=4.0,
        tempo_bpm=120.0,
    )
    m2 = Measure(
        orig_page=2,
        orig_system=1,
        movement_index=1,
        bar_start=2,
        bar_end=2,
        bar_span=1,
        bbox=BBox(80, 80, 200, 200),
        left_barline_x=80,
        right_barline_x=200,
        is_full_rest_bar=True,
        has_whole_rest=True,
        trailing_rest_beats=4.0,
        leading_rest_beats=4.0,
        beats_per_bar=4.0,
        tempo_bpm=120.0,
    )
    comb, trail, lead, secs = _contiguous_rest_stats([(0, 0, s1, m1), (1, 0, s2, m2)], 0)
    assert trail == pytest.approx(2.0)
    assert lead == pytest.approx(4.0)
    assert comb == pytest.approx(6.0)
    assert secs == pytest.approx(3.0)


def test_double_barline_pair_vs_stacked_meter_digits() -> None:
    """Real tight `||` pair (even across thin tie) passes while stacked `3/8` digits stay rejected."""
    s = 20.0
    gray = np.full((240, 620), 255, dtype=np.uint8)
    line_ys = (80.0, 100.0, 120.0, 140.0, 160.0)
    _draw_thick_staff(gray, line_ys, 40, 580, thickness=2)

    # Opening barline at x=40
    gray[80:161, 40:43] = 0
    # Stacked 3/8 meter at x=210 (two vertical curves of '8' <= 1.2s apart, interior full of digit ink)
    _stamp_stacked_meter(gray, "3", "8", 215, line_ys, s)
    # Real double barline pair `||` at x=360 & x=369 (clean whitespace gap, plus thin 2-px tie)
    gray[80:161, 360:363] = 0
    gray[80:161, 368:371] = 0
    gray[110:112, 356:376] = 0
    # Notehead attached to a stem at x=470 on thick staff line -> must NOT be mistaken for barline
    gray[80:161, 470:472] = 0
    cv2.ellipse(gray, (461, 145), (10, 7), -15, 0, 360, 0, -1)
    # End barline
    gray[80:161, 576:580] = 0

    sys_obj = _make_system(line_ys, x0=40.0, x1=580.0, s=s)
    bls = detect_system_barlines(_make_page(gray), sys_obj, Config())
    mid_bls = [b for b in bls if not b.is_system_start and not b.is_system_end]
    assert len(mid_bls) == 1
    assert abs(mid_bls[0].x - 365.0) <= 3.0
    assert mid_bls[0].kind == "double"


def test_multistaff_split_beam_shift_prevention_and_gap_recovery() -> None:
    """Test recursive band split, `band_ys[0] - 2*s_est` beam-shift rescue, and gap recovery."""
    s = 20.0
    h, w = 1000, 900
    gray = np.full((h, w), 255, dtype=np.uint8)
    # Two staves separated by 1.8 s (`y0=120..200` and `y0=236..316`) -> single connected peak band
    top_ys = (120.0, 140.0, 160.0, 180.0, 200.0)
    close_ys = (236.0, 256.0, 276.0, 296.0, 316.0)
    bot_ys = (760.0, 780.0, 800.0, 820.0, 840.0)
    _draw_thick_staff(gray, top_ys, 60, 840, thickness=2)
    _draw_thick_staff(gray, close_ys, 60, 840, thickness=2)
    _draw_thick_staff(gray, bot_ys, 60, 840, thickness=2)

    # Gap staff in the middle (`y0=500..580`) slightly fainter/dashed (~22% horizontal coverage > 0.16w)
    mid_ys = (500.0, 520.0, 540.0, 560.0, 580.0)
    for ly in mid_ys:
        for seg_x in range(80, 760, 12):
            gray[int(ly) : int(ly) + 2, seg_x : seg_x + 4] = 0

    pg = _make_page(gray)
    systems = detect_systems_on_page(pg, cfg=Config())
    y0s = [round(sys.line_ys[0], 1) for sys in systems]
    assert any(abs(y - 120.0) <= 3.0 for y in y0s)
    assert any(abs(y - 236.0) <= 3.0 for y in y0s)
    assert any(abs(y - 760.0) <= 3.0 for y in y0s)

    # Direct test of `_fit_five_lines_in_band` with missing top 2 lines `[y2, y3, y4, y_beam]`:
    gray2 = np.full((320, 800), 255, dtype=np.uint8)
    true_ys = (80.0, 100.0, 120.0, 140.0, 160.0)
    _draw_thick_staff(gray2, true_ys, 50, 750, thickness=2)
    gray2[188:191, 100:650] = 0  # lower 16th-note beam at y4 + 1.4s
    bw2 = binarize_gray(gray2)
    row_dark = (bw2 > 0).sum(axis=1).astype(np.float32)
    fitted = _fit_five_lines_in_band([120.0, 140.0, 160.0, 189.0], row_dark, s, 800, Config())
    assert fitted is not None
    assert abs(fitted[0] - 80.0) <= 2.5

    # Direct test of `_recover_gap_staves` recovering a faint middle staff between two main staves:
    bw = binarize_gray(gray)
    rd = (bw > 0).sum(axis=1).astype(np.float32)
    known = [(top_ys, s, 60.0, 840.0, 0.0), (bot_ys, s, 60.0, 840.0, 0.0)]
    rec = _recover_gap_staves(bw, rd, s, known, Config())
    assert any(abs(st[0][0] - 500.0) <= 3.0 for st in rec)


def test_style_b_hbar_with_leading_meter_and_rejects_hollow_half_note() -> None:
    """Style B reads wide H-bar after `5/8` with inside-staff `3`, while rejecting hollow half notes."""
    s = 22.0
    h, w = 260, 420
    line_ys = (80.0, 102.0, 124.0, 146.0, 168.0)

    # Case 1: Leading 5/8 + wide H-bar centered on y2 + bold '3' straddling y0..y1
    g1 = np.full((h, w), 255, dtype=np.uint8)
    _draw_thick_staff(g1, line_ys, 10, w - 10, thickness=2)
    _stamp_stacked_meter(g1, "5", "8", 35, line_ys, s)
    # Thick H-bar in [85..345] on y2 (`0.40s` thick) + tall end-serifs
    g1[120:129, 85:345] = 0
    g1[102:147, 85:88] = 0
    g1[102:147, 342:345] = 0
    d3 = _digit_ink("3", int(round(1.90 * s)))
    dh, dw = d3.shape
    cy0 = int(round(line_ys[0] - 0.45 * s))
    cx0 = 200
    g1[cy0 : cy0 + dh, cx0 : cx0 + dw] = np.minimum(g1[cy0 : cy0 + dh, cx0 : cx0 + dw], 255 - d3)
    bw1 = binarize_gray(g1)
    sys1 = _make_system(line_ys, x0=10.0, x1=float(w - 10), s=s)
    res1 = _analyze_measure_contents(g1, bw1, sys1, 10.0, float(w - 10), Config(), time_sig=(5, 8), beats_per_bar=2.5)
    assert res1["has_multibar_rest"] is True
    assert res1["multibar_count"] == 3

    # Case 2: Short hollow Bb4 half-note + pencil digit above -> must NOT become a 7-bar rest
    g2 = np.full((h, w), 255, dtype=np.uint8)
    _draw_thick_staff(g2, line_ys, 10, w - 10, thickness=2)
    cv2.ellipse(g2, (120, 124), (12, 9), -18, 0, 360, 0, 3)
    g2[124:172, 108:111] = 0  # stem down
    d7 = _digit_ink("7", int(round(1.30 * s)))
    g2[25 : 25 + d7.shape[0], 110 : 110 + d7.shape[1]] = np.minimum(
        g2[25 : 25 + d7.shape[0], 110 : 110 + d7.shape[1]], 255 - d7
    )
    bw2 = binarize_gray(g2)
    res2 = _analyze_measure_contents(g2, bw2, sys1, 10.0, float(w - 10), Config())
    assert res2["has_multibar_rest"] is False


def test_locate_local_staff_ys_snap_and_sloped_bridge_integrity(tmp_path) -> None:
    """Outlier staff line at seam snaps to median shift; sloped continuation bridge passes integrity."""
    s = 20.0
    nom_ys = (80.0, 100.0, 120.0, 140.0, 160.0)
    strip = np.full((220, 32), 255, dtype=np.uint8)
    _draw_thick_staff(strip, tuple(y + 1.0 for y in nom_ys), 0, 32, thickness=2)
    # Contaminate line 2 with a dark mark 6 px below it across clean columns -> would pull line 2 down
    strip[125:128, :] = 0
    strip[120:123, :] = 255
    snapped = _locate_local_staff_ys(strip, nom_ys, s)
    assert abs(snapped[2] - 121.0) <= 0.5

    # Verify sloped bridge integrity check across a 6-px height ramp
    canvas = np.full((240, 176), 255, dtype=np.uint8)
    hdr_ys = (60.0, 80.0, 100.0, 120.0, 140.0)
    music_ys = (60.0, 81.5, 103.0, 124.5, 146.0)
    ref = np.full((240, 120), 255, dtype=np.uint8)
    _draw_thick_staff(ref, music_ys, 0, 120, thickness=2)
    _draw_thick_staff(canvas, hdr_ys, 4, 40, thickness=2)
    canvas[:, 56:176] = ref
    bridge_mid = _draw_continuous_staff_bridge(canvas, 40, 56, hdr_ys, music_ys, s, ref, 0)

    # Put source music patch on a PageImage for verify_image_integrity
    src_gray = np.full((240, 176), 255, dtype=np.uint8)
    src_gray[:, 56:176] = ref
    _draw_thick_staff(src_gray, hdr_ys, 4, 40, thickness=2)
    src_page = _make_page(src_gray)
    sys_obj = _make_system(music_ys, x0=56.0, x1=175.0, s=s)
    own = compute_page_staff_ownership(src_page, [sys_obj])

    doc = pymupdf.open()
    pg = doc.new_page(width=176.0, height=240.0)
    pix = pymupdf.Pixmap(pymupdf.csGRAY, canvas.shape[1], canvas.shape[0], canvas.tobytes(), False)
    pg.insert_image(pymupdf.Rect(0, 0, 176, 240), pixmap=pix)
    pg.insert_text((20.0, 42.0), "1", fontname="tiro", fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()

    rec = PastedLineRecord(
        output_page=1,
        line_index=1,
        orig_page=1,
        orig_system=1,
        local_system_index=0,
        global_system_index=0,
        bar_start=1,
        bar_end=1,
        scale=1.0,
        is_continuation=True,
        dest_rect_pt=(0.0, 0.0, 176.0, 240.0),
        src_ya=0,
        src_yb=240,
        src_xa=56,
        src_xb=176,
        crop_shape=canvas.shape,
        music_x_offset=56,
        foreign_mask=np.zeros((240, 120), dtype=bool),
        needs_bar_number=True,
        bn_point_pt=(20.0, 42.0),
        hdr_orig_page=1,
        hdr_orig_system=1,
        hdr_local_system_index=0,
        hdr_src_ya=0,
        hdr_src_yb=240,
        hdr_src_xa=0,
        hdr_src_xb=40,
        hdr_dst_y0=0,
        hdr_dst_y1=240,
        hdr_w=40,
        bridge_w=16,
        hdr_foreign_mask=np.zeros((240, 40), dtype=bool),
        hdr_clear_mask=np.zeros((240, 40), dtype=bool),
        bridge_line_ys_rel=bridge_mid,
        bridge_line_ys_start_rel=hdr_ys,
        bridge_line_ys_end_rel=music_ys,
    )
    summary = verify_image_integrity(pdf_bytes, [src_page], [sys_obj], {1: own}, [rec], {}, 1.0, 1.0)
    assert summary["pixel_exact"] is True

    # Breaking one column of the sloped bridge must raise ImageIntegrityError
    broken_canvas = canvas.copy()
    broken_canvas[:, 48] = 255
    doc2 = pymupdf.open()
    pg2 = doc2.new_page(width=176.0, height=240.0)
    pix2 = pymupdf.Pixmap(pymupdf.csGRAY, broken_canvas.shape[1], broken_canvas.shape[0], broken_canvas.tobytes(), False)
    pg2.insert_image(pymupdf.Rect(0, 0, 176, 240), pixmap=pix2)
    pg2.insert_text((20.0, 42.0), "1", fontname="tiro", fontsize=12)
    pdf_bytes2 = doc2.tobytes()
    doc2.close()
    with pytest.raises(ImageIntegrityError, match="Discontinuous staff-line bridge"):
        verify_image_integrity(pdf_bytes2, [src_page], [sys_obj], {1: own}, [rec], {}, 1.0, 1.0)


def test_filter_uncuttable_midline_candidates_skips_ink_crossed_cut() -> None:
    """Non-required mid-line cut crossed by >1.6s of owned dark ink is skipped; clean/required stay."""
    s = 20.0
    gray = np.full((260, 600), 255, dtype=np.uint8)
    line_ys = (80.0, 100.0, 120.0, 140.0, 160.0)
    _draw_thick_staff(gray, line_ys, 40, 560, thickness=2)
    # Blocked barline at x=220: horizontal solid slur/text spans >2.0s outward past x=220 above y0
    gray[80:161, 220:222] = 0
    gray[62:66, 205:270] = 0
    # Clean barline at x=400: nothing touches it outside the 5 staff lines
    gray[80:161, 400:402] = 0

    pg = _make_page(gray)
    sys_obj = _make_system(line_ys, x0=40.0, x1=560.0, s=s)
    sys_obj.crop_y0 = 40.0
    sys_obj.crop_y1 = 210.0

    blocked = TurnCandidate(
        index=1, orig_page=1, orig_system=1, global_system_index=0, x=221.0,
        movement_index=1, cut_after_bar=1, mid_line=True, x_left=220.0, x_right=222.0,
    )
    clean_c = TurnCandidate(
        index=2, orig_page=1, orig_system=1, global_system_index=0, x=401.0,
        movement_index=1, cut_after_bar=2, mid_line=True, x_left=400.0, x_right=402.0,
    )
    out = _filter_uncuttable_midline_candidates([blocked, clean_c], [sys_obj], [pg], required_cuts=None)
    assert [c.cut_after_bar for c in out] == [2]

    # Required cuts remain even if ink-crossed (manual turns keep explicit target)
    out_req = _filter_uncuttable_midline_candidates(
        [blocked, clean_c], [sys_obj], [pg], required_cuts={(1, 1)}
    )
    assert [c.cut_after_bar for c in out_req] == [1, 2]


def _stamp_digits(gray: np.ndarray, text: str, cx: int, y_top: int, target_h: int) -> None:
    """Stamp one or more digits centered horizontally at `cx` with top row `y_top`."""
    parts = [_digit_ink(ch, target_h) for ch in text]
    gap = 2
    tot_w = sum(p.shape[1] for p in parts) + gap * max(0, len(parts) - 1)
    x_cur = int(round(cx - 0.5 * tot_w))
    for p in parts:
        ph, pw = p.shape
        roi = gray[y_top : y_top + ph, x_cur : x_cur + pw]
        roi[:] = np.minimum(roi, 255 - p)
        x_cur += pw + gap


def test_general_numbered_rest_above_and_below_all_styles() -> None:
    """General rule reads counts above or below any rest symbol (whole, H-bar, block, combo)."""
    s = 20.0
    h, w = 260, 360
    line_ys = (80.0, 100.0, 120.0, 140.0, 160.0)
    sys_obj = _make_system(line_ys, x0=10.0, x1=float(w - 10), s=s)
    sys_obj.crop_y0 = 0.0
    sys_obj.crop_y1 = float(h)
    cfg = Config()

    # 1. H-bar with '20' printed below y4 (e.g., Vivace 20)
    g1 = np.full((h, w), 255, dtype=np.uint8)
    _draw_thick_staff(g1, line_ys, 10, w - 10, thickness=2)
    g1[116:125, 110:250] = 0
    g1[100:141, 110:113] = 0
    g1[100:141, 247:250] = 0
    _stamp_digits(g1, "20", 180, 174, int(round(1.65 * s)))
    res1 = _analyze_measure_contents(g1, binarize_gray(g1), sys_obj, 10.0, float(w - 10), cfg)
    assert res1["has_multibar_rest"] is True
    assert res1["multibar_count"] == 20

    # 2. Whole rest hanging below y1 with '1' touching y0 -> stays 1-bar rest, never multi-bar
    g2 = np.full((h, w), 255, dtype=np.uint8)
    _draw_thick_staff(g2, line_ys, 10, w - 10, thickness=2)
    g2[100:110, 168:192] = 0
    _stamp_digits(g2, "1", 180, int(round(line_ys[0] - 1.65 * s)) + 1, int(round(1.65 * s)))
    res2 = _analyze_measure_contents(g2, binarize_gray(g2), sys_obj, 10.0, float(w - 10), cfg)
    assert res2["has_multibar_rest"] is False
    assert res2["multibar_count"] == 1
    assert res2["is_full_rest_bar"] is True
    assert res2["has_whole_rest"] is True

    # 3. Vertical block rest (y1..y3) with '4' kissing y0 -> 4-bar rest
    g3 = np.full((h, w), 255, dtype=np.uint8)
    _draw_thick_staff(g3, line_ys, 10, w - 10, thickness=2)
    g3[100:141, 174:186] = 0
    _stamp_digits(g3, "4", 180, int(round(line_ys[0] - 1.65 * s)) + 1, int(round(1.65 * s)))
    res3 = _analyze_measure_contents(g3, binarize_gray(g3), sys_obj, 10.0, float(w - 10), cfg)
    assert res3["has_multibar_rest"] is True
    assert res3["multibar_count"] == 4

    # 4. Block (y1..y2) + whole rest (y1) combination with '3' above y0 -> 3-bar rest
    g4 = np.full((h, w), 255, dtype=np.uint8)
    _draw_thick_staff(g4, line_ys, 10, w - 10, thickness=2)
    g4[100:121, 152:161] = 0  # 1-space block y1..y2
    g4[100:110, 185:209] = 0  # whole rest hanging from y1
    _stamp_digits(g4, "3", 180, 42, int(round(1.65 * s)))
    res4 = _analyze_measure_contents(g4, binarize_gray(g4), sys_obj, 10.0, float(w - 10), cfg)
    assert res4["has_multibar_rest"] is True
    assert res4["multibar_count"] == 3

    # 5. Whole rest hanging below y1 with '6' printed below y4 -> 6-bar rest
    g5 = np.full((h, w), 255, dtype=np.uint8)
    _draw_thick_staff(g5, line_ys, 10, w - 10, thickness=2)
    g5[100:110, 168:192] = 0
    _stamp_digits(g5, "6", 180, 174, int(round(1.65 * s)))
    res5 = _analyze_measure_contents(g5, binarize_gray(g5), sys_obj, 10.0, float(w - 10), cfg)
    assert res5["has_multibar_rest"] is True
    assert res5["multibar_count"] == 6


def test_movement_title_starts_new_movement_and_restarts_bar_numbers() -> None:
    """Centered movement title starts a new movement & resets bar numbers unless bar numbers continue."""
    s = 14.0
    h, w = 800, 1000
    gray = np.full((h, w), 255, dtype=np.uint8)

    y_tops = [100.0, 275.0, 450.0, 625.0]  # 119 px gaps (= 8.5*s, below 10.2*s gap heuristic)
    systems: list[System] = []

    def _make_dummy_sys(idx: int, y0: float, n_meas: int, printed_num: int | None) -> System:
        lys = (y0, y0 + s, y0 + 2 * s, y0 + 3 * s, y0 + 4 * s)
        _draw_thick_staff(gray, lys, 80, 920, thickness=2)
        sys_o = _make_system(lys, x0=80.0, x1=920.0, s=s, sys_idx=idx + 1, global_idx=idx)
        sys_o.opening_time_sig = "4/4" if idx == 0 else None
        sys_o.opening_beats_per_bar = 4.0 if idx == 0 else None
        sys_o.printed_bar_number = printed_num
        dx = 840.0 / float(n_meas)
        sys_o.barlines = [
            Barline(
                x=80.0 + k * dx,
                x_left=79.0 + k * dx,
                x_right=81.0 + k * dx,
                y0=lys[0],
                y4=lys[4],
                kind="single",
                orig_page=1,
                orig_system=idx + 1,
                is_system_start=(k == 0),
                is_system_end=(k == n_meas),
            )
            for k in range(n_meas + 1)
        ]
        sys_o.measures = [
            Measure(
                orig_page=1,
                orig_system=idx + 1,
                movement_index=1,
                bar_start=k + 1,
                bar_end=k + 1,
                bar_span=1,
                bbox=BBox(80.0 + k * dx, y0, 80.0 + (k + 1) * dx, y0 + 4 * s),
                left_barline_x=80.0 + k * dx,
                right_barline_x=80.0 + (k + 1) * dx,
                time_sig="4/4",
                beats_per_bar=4.0,
            )
            for k in range(n_meas)
        ]
        return sys_o

    # Stamp centered movement title above S2 (y in ~203..225) and centered "TRIO" above S4 (y in ~553..575)
    cv2.putText(gray, "ADAGIO", (440, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.80, 0, 3)
    cv2.putText(gray, "TRIO", (465, 575), cv2.FONT_HERSHEY_SIMPLEX, 0.80, 0, 3)

    s0 = _make_dummy_sys(0, y_tops[0], 3, None)
    s1 = _make_dummy_sys(1, y_tops[1], 14, None)
    s2 = _make_dummy_sys(2, y_tops[2], 4, 15)
    s3 = _make_dummy_sys(3, y_tops[3], 3, 19)
    systems = [s0, s1, s2, s3]

    pg = _make_page(gray)
    cands = movement_start_candidates([pg], systems)
    confirmed = confirm_movement_starts(cands, systems)
    for i, sy in enumerate(systems):
        sy.starts_new_movement = i in confirmed
    s1.opening_time_sig = "4/4"
    s1.opening_beats_per_bar = 4.0

    mvts = reconcile_movements_and_bar_numbers([pg], systems)
    assert len(mvts) == 2
    assert [(m.label, m.bar_count) for m in mvts] == [("I", 3), ("II", 21)]
    assert s1.starts_new_movement is True
    assert s1.first_bar == 1
    assert s3.starts_new_movement is False
    assert s3.first_bar == 19
    assert s3.last_bar == 21
