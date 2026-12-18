"""Synthetic unit tests for non-single barline preservation at mid-line cuts."""

import numpy as np
import pytest

from pageturner.barlines import detect_system_barlines
from pageturner.cache import _barline_from_dict, _barline_to_dict
from pageturner.cli import run_pipeline
from pageturner.config import Config
from pageturner.integrity import ImageIntegrityError, PastedLineRecord, _verify_non_single_barlines_intact
from pageturner.layout import _compose_line_crop
from pageturner.models import Barline, BBox, LineSlice, PageImage, System
from pageturner.ownership import compute_page_staff_ownership
from tests.synthetic.engraver import engrave_mscx_to_pdf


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
    elif kind == "repeat_end_tight_dots":
        # Scan-like spacing (as measured on a real part): dots only 2 px (~0.17 s) from the stroke
        for dy in (sp2_y, sp3_y):
            gray[dy - 2 : dy + 2, 388:392] = 0
        gray[y0 : y4 + 1, 394:396] = 0
        gray[y0 : y4 + 1, 400:406] = 0
    elif kind == "single_beside_noteheads":
        # Plain barline with filled noteheads in spaces 2 and 3 hard against both sides
        gray[y0 : y4 + 1, 400:402] = 0
        for dy in (sp2_y, sp3_y):
            gray[dy - 5 : dy + 5, 386:398] = 0
            gray[dy - 5 : dy + 5, 404:416] = 0
    elif kind == "single_after_dotted_chord":
        # Chord in spaces 2 and 3 whose augmentation dots sit just left of a plain barline
        gray[y0 : y4 + 1, 400:402] = 0
        for dy in (sp2_y, sp3_y):
            gray[dy - 5 : dy + 5, 372:384] = 0
            gray[dy - 2 : dy + 2, 390:394] = 0
    elif kind == "double_beside_noteheads":
        gray[y0 : y4 + 1, 396:398] = 0
        gray[y0 : y4 + 1, 402:404] = 0
        for dy in (sp2_y, sp3_y):
            gray[dy - 5 : dy + 5, 382:394] = 0
            gray[dy - 5 : dy + 5, 406:418] = 0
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

    end_xr = mid.end_part_x_right if kind == "repeat_both" else mid.x_right
    start_xl = mid.start_part_x_left if kind == "repeat_both" else mid.x_left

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
        end_barline_x_right=end_xr,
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
        start_barline_x_left=start_xl,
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

    # No crop edge may end on ink (the integrity check's edge rule), whatever the kind
    for prep, col in ((prep_left, prep_left.src_xb - 1), (prep_right, prep_right.src_xa)):
        assert not _edge_ink(page, sys, col), f"{kind}: ink on crop edge column {col}"

    group_cols = _dark_group_cols(page, sys, int(mid.x_left) - 2, int(mid.x_right) + 3)
    left_cols = set(range(prep_left.src_xa, prep_left.src_xb))
    right_cols = set(range(prep_right.src_xa, prep_right.src_xb))
    if kind == "single":
        # Plain single barline still trimmed off the new line
        assert prep_right.src_xa > mid.x_right
        assert group_cols <= left_cols
    elif kind == "repeat_start":
        # Opens the new line complete (thick + thin + dots); none of it on the earlier line
        assert group_cols <= right_cols
        assert not (group_cols & left_cols)
    elif kind in ("double", "final", "repeat_end"):
        # Closes the earlier line complete; none of it repeated on the new line
        assert group_cols <= left_cols
        assert prep_right.src_xa > mid.x_right
        assert not (group_cols & right_cols)
    elif kind == "repeat_both":
        # Earlier line: dots + thin + whole thick; new line: whole thick + thin + dots
        end_cols = {c for c in group_cols if c <= mid.end_part_x_right}
        start_cols = {c for c in group_cols if c >= mid.start_part_x_left}
        assert end_cols <= left_cols and not (start_cols - end_cols) & left_cols
        assert start_cols <= right_cols and not (end_cols - start_cols) & right_cols
        assert len(end_cols) >= 12 and len(start_cols) >= 12  # thin + thick + 2 px of dot each side


def _edge_ink(page: PageImage, sys: System, x: int) -> bool:
    """Dark ink in column x outside the five staff-line rows (what the edge check counts)."""
    col = page.gray[:, x] < 200
    for ly in sys.line_ys:
        col[int(np.floor(ly)) - 2 : int(np.ceil(ly)) + 3] = False
    return bool(col.any())


def _dark_group_cols(page: PageImage, sys: System, xa: int, xb: int) -> set[int]:
    """Columns in [xa, xb) holding barline-group ink between the staff lines (strokes and dots)."""
    y0, y4 = int(round(sys.line_ys[0])), int(round(sys.line_ys[4]))
    rows = np.ones(y4 - y0 + 1, dtype=bool)
    for ly in sys.line_ys:
        rows[max(0, int(np.floor(ly)) - y0 - 2) : int(np.ceil(ly)) - y0 + 3] = False
    band = page.gray[y0 : y4 + 1, xa:xb][rows] < 200
    return {xa + int(c) for c in np.where(band.any(axis=0))[0]}


@pytest.mark.parametrize(
    "kind, expected",
    [
        ("single_beside_noteheads", "single"),
        ("single_after_dotted_chord", "single"),
        ("double_beside_noteheads", "double"),
    ],
)
def test_notes_beside_a_barline_are_not_repeat_dots(kind: str, expected: str) -> None:
    """Noteheads in spaces 2 and 3 or a chord's augmentation dots never make a repeat sign."""
    _, _, mid = _make_synthetic_barline_page(kind)
    assert mid.kind == expected
    assert mid.x_left >= 394 and mid.x_right <= 406  # extent not stretched onto the notes


def test_repeat_dots_close_to_the_stroke_are_found() -> None:
    _, _, mid = _make_synthetic_barline_page("repeat_end_tight_dots")
    assert mid.kind == "repeat_end"
    assert mid.x_left <= 388  # the dots belong to the barline group


def test_back_to_back_repeat_shares_its_thick_stroke() -> None:
    _, _, mid = _make_synthetic_barline_page("repeat_both")
    assert (mid.start_part_x_left, mid.end_part_x_right) == (398.0, 403.0)
    assert mid.x_left <= 384 and mid.x_right >= 417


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


# ---------------------------------------------------------------------------------------------
# End to end: a real pipeline run with a manual turn at each barline kind, mid-line.
# The pipeline's own image-integrity check (pixel match, crop-edge clipping, non-single barline
# coverage) must pass, and the barline group must land on the right line, complete.
# ---------------------------------------------------------------------------------------------

_Q = "<Chord><durationType>quarter</durationType></Chord>"
_HDR = (
    "<Clef><concertClefType>G</concertClefType></Clef><KeySig><accidental>0</accidental></KeySig>"
    "<TimeSig><sigN>4</sigN><sigD>4</sigD></TimeSig>"
)


def _write_cut_score(path, kind: str) -> None:
    """Twelve 4/4 bars, four per line; the barline after bar 6 (mid-line 2) is `kind`."""
    measures = []
    for n in range(1, 13):
        pre = ""
        voice_extra = ""
        if n == 6 and kind in ("repeat_end", "repeat_both"):
            pre += "<endRepeat>2</endRepeat>"
        if n == 7 and kind in ("repeat_start", "repeat_both"):
            pre += "<startRepeat/>"
        if n == 6 and kind == "double":
            voice_extra = "<BarLine><subtype>double</subtype></BarLine>"
        if n == 6 and kind == "final":
            voice_extra = "<BarLine><subtype>end</subtype></BarLine>"
        if n % 4 == 0:
            pre += "<LayoutBreak><subtype>line</subtype></LayoutBreak>"
        body = (_HDR if n == 1 else "") + _Q * 4 + voice_extra
        measures.append(f"<Measure>{pre}<voice>{body}</voice></Measure>")
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<museScore version="4.00"><Score>'
        '<metaTag name="workTitle">Barline cut study (CC0)</metaTag><Staff id="1">'
        + "".join(measures)
        + "</Staff></Score></museScore>\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize("kind", ["single", "double", "final", "repeat_start", "repeat_end", "repeat_both"])
def test_pipeline_cut_at_each_barline_kind_passes_integrity(tmp_path, kind: str) -> None:

    mscx = tmp_path / f"cut_{kind}.mscx"
    _write_cut_score(mscx, kind)
    pdf_path = tmp_path / f"cut_{kind}.pdf"
    engrave_mscx_to_pdf(mscx, pdf_path, target_dpi=300)

    details: dict = {}
    # Raises ImageIntegrityError on any clipped edge or incomplete non-single barline
    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out", dpi="auto", turns="7", details_out=details)
    assert [(t["cut_after_bar"], t["mid_line"]) for t in rep["turns"]] == [(6, True)]
    integ = rep["image_integrity"]
    assert integ["pixel_exact"] is True and integ["edge_clipped_lines"] == 0

    sys2 = [s for s in details["systems"] if s.first_bar <= 6 <= s.last_bar][0]
    bl = min(sys2.barlines, key=lambda b: abs(b.x - sys2.measures[1].right_barline_x))
    assert bl.kind == kind

    lines = [ln for plan in details["page_plans"] for ln in plan.lines]
    ln_end = [ln for ln in lines if ln.is_half_left and ln.bar_end == 6][0]
    ln_new = [ln for ln in lines if ln.is_continuation and ln.bar_start == 7][0]
    assert ln_end.end_barline_kind == kind and ln_new.start_barline_kind == kind

    page = [p for p in details["pages"] if p.page_number == sys2.orig_page][0]
    psys = [s for s in details["systems"] if s.orig_page == sys2.orig_page]
    k = psys.index(sys2)
    args = (
        details["systems"],
        {s.global_index: s for s in details["systems"]},
        {(s.orig_page, s.global_index): i for i, s in enumerate(psys)},
        details["ownership_by_page"],
        {page.page_number: page},
        Config(),
    )
    prep_end = _compose_line_crop(ln_end, *args)
    prep_new = _compose_line_crop(ln_new, *args)
    assert prep_end.local_system_index == k
    group = _dark_group_cols(page, sys2, int(bl.x_left) - 3, int(bl.x_right) + 4)
    end_cols = set(range(prep_end.src_xa, prep_end.src_xb))
    new_cols = set(range(prep_new.src_xa, prep_new.src_xb))
    if kind == "repeat_start":
        assert group <= new_cols and not (group & end_cols)
    elif kind == "repeat_both":
        assert {c for c in group if c <= bl.end_part_x_right} <= end_cols
        assert {c for c in group if c >= bl.start_part_x_left} <= new_cols
        # The start part's thin+dots never reach the earlier line, nor the end part's the new
        # one (1 px of the shared stroke's anti-aliased edge aside)
        assert not {c for c in group if c > bl.end_part_x_right + 1} & end_cols
        assert not {c for c in group if c < bl.start_part_x_left - 1} & new_cols
    else:
        assert group <= end_cols and not (group & new_cols)


def test_back_to_back_repeat_ends_and_reopens_the_repeat(tmp_path) -> None:
    """Turn scoring sees a back-to-back repeat as a repeat end, and the bars after it as repeated."""

    mscx = tmp_path / "both.mscx"
    _write_cut_score(mscx, "repeat_both")
    pdf_path = tmp_path / "both.pdf"
    engrave_mscx_to_pdf(mscx, pdf_path, target_dpi=300)
    details: dict = {}
    run_pipeline(pdf_path, out_dir=tmp_path / "out", dpi="auto", details_out=details)
    meas = {m.bar_start: m for s in details["systems"] for m in s.measures}
    assert meas[6].ends_with_kind == "repeat_both" and meas[6].is_section_end
    assert meas[7].inside_repeat and meas[8].inside_repeat


def test_cache_keeps_repeat_part_edges() -> None:
    b = Barline(1, 1, 400.0, 384.0, 418.0, 80.0, 128.0, kind="repeat_both",
                end_part_x_right=403.0, start_part_x_left=398.0)
    back = _barline_from_dict(_barline_to_dict(b))
    assert (back.kind, back.end_part_x_right, back.start_part_x_left) == ("repeat_both", 403.0, 398.0)
