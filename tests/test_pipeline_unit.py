"""Unit tests for pipeline stages, loud bar-count failure (AT 11), and determinism (AT 14)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pageturner.check import BarCountMismatchError, verify_bar_counts
from pageturner.cli import run_pipeline
from pageturner.config import Config
from pageturner.layout import MissingClefKeyHeaderError, find_recent_clef_key_header
from pageturner.models import BBox, LineSlice, Measure, Movement, PageImage, PagePlan, System
from pageturner.render import resolve_input_pdf
from pageturner.turns import ManualTurnError, compute_page_fit, parse_manual_turns
from tests.synthetic.engraver import engrave_mscx_to_pdf


SYNTH_DIR = Path(__file__).parent / "synthetic"


def _make_dummy_system(mvt: int, bars: int, s: float = 14.0) -> System:
    measures = [
        Measure(
            orig_page=2,
            orig_system=1,
            movement_index=mvt,
            bar_start=i + 1,
            bar_end=i + 1,
            bar_span=1,
            bbox=BBox(100 + i * 50, 100, 150 + i * 50, 200),
            left_barline_x=100 + i * 50,
            right_barline_x=150 + i * 50,
        )
        for i in range(bars)
    ]
    return System(
        orig_page=2,
        orig_system=1,
        global_index=0,
        line_ys=(120.0, 134.0, 148.0, 162.0, 176.0),
        staff_space=s,
        staff_x0=100.0,
        staff_x1=100.0 + bars * 50.0,
        crop_y0=80.0,
        crop_y1=210.0,
        content_x0=130.0,
        movement_index=mvt,
        first_bar=1,
        last_bar=bars,
        measures=measures,
    )


def test_compute_page_fit_tightens_gaps_before_shrinking() -> None:
    cfg = Config()
    s = 14.0
    # 10 lines * ~130 px tight = 1300 px; usable = 2441 * 0.89 = 2172 px -> scale=1.0
    lines = [
        LineSlice(
            orig_page=2,
            orig_system=i + 1,
            global_system_index=i,
            movement_index=1,
            x_start=150.0,
            x_end=1650.0,
            staff_x0=150.0,
            staff_x1=1650.0,
            crop_y0=100.0,
            crop_y1=240.0,
            line_ys=(140.0, 154.0, 168.0, 182.0, 196.0),
            staff_space=s,
            bar_start=i * 4 + 1,
            bar_end=i * 4 + 4,
        )
        for i in range(12)
    ]
    fits, scale, _ = compute_page_fit(lines, page_h=2441.0, cfg=cfg)
    assert fits is True
    assert scale == 1.0

    # 18 lines should fail 90% min_scale floor
    many_lines = lines + lines[:6]
    fits_many, scale_many, _ = compute_page_fit(many_lines, page_h=2441.0, cfg=cfg)
    assert fits_many is False
    assert scale_many < cfg.min_scale


def test_loud_bar_count_mismatch_fails(tmp_path: Path) -> None:
    """Acceptance test 11: deliberate bar-count mismatch fails loudly with movement & counts."""
    sys1 = _make_dummy_system(mvt=1, bars=10)
    mvt1 = Movement(
        index=1, label="I", name="Movement I",
        start_page=2, start_system=1, end_page=2, end_system=1, bar_count=10
    )
    # Output omits 1 bar (bars 1..9 instead of 1..10)
    plan = [
        PagePlan(
            output_page=1,
            include_title=False,
            scale=1.0,
            system_gap_px=28.0,
            lines=[
                LineSlice(
                    orig_page=2,
                    orig_system=1,
                    global_system_index=0,
                    movement_index=1,
                    x_start=100.0,
                    x_end=550.0,
                    staff_x0=100.0,
                    staff_x1=600.0,
                    crop_y0=80.0,
                    crop_y1=210.0,
                    line_ys=sys1.line_ys,
                    staff_space=14.0,
                    bar_start=1,
                    bar_end=9,
                )
            ],
        )
    ]
    with pytest.raises(BarCountMismatchError) as exc_info:
        verify_bar_counts([sys1], plan, [mvt1])
    msg = str(exc_info.value)
    assert "Movement I" in msg
    assert "10" in msg
    assert "9" in msg


def test_deterministic_reports(tmp_path: Path) -> None:
    """Acceptance test 14: running twice on same input yields identical reports."""
    pdf_path = tmp_path / "study1.pdf"
    engrave_mscx_to_pdf(SYNTH_DIR / "part1_rests_and_turns.mscx", pdf_path, target_dpi=150)

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    r1 = run_pipeline(pdf_path, out_dir=out1, dpi="auto")
    r2 = run_pipeline(pdf_path, out_dir=out2, dpi="auto")

    assert Path(r1["report_json"]).read_text(encoding="utf-8") == Path(
        r2["report_json"]
    ).read_text(encoding="utf-8")
    assert Path(r1["report_md"]).read_text(encoding="utf-8") == Path(
        r2["report_md"]
    ).read_text(encoding="utf-8")


def test_resolve_input_pdf_rejects_ambiguous_directory(tmp_path: Path) -> None:
    """Fix 6: Do not guess filenames like brahms/upload2 when multiple PDFs exist."""
    (tmp_path / "brahms.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "upload2.pdf").write_bytes(b"%PDF-1.4")
    with pytest.raises(ValueError) as exc_info:
        resolve_input_pdf(private_dir=tmp_path)
    msg = str(exc_info.value)
    assert "brahms.pdf" in msg
    assert "upload2.pdf" in msg

    single_dir = tmp_path / "single"
    single_dir.mkdir()
    only_pdf = single_dir / "part.pdf"
    only_pdf.write_bytes(b"%PDF-1.4")
    assert resolve_input_pdf(private_dir=single_dir) == only_pdf


def test_find_recent_clef_key_header_within_one_line_or_fails_loudly() -> None:
    """Fix 4: Scan back <= 1 full line for engraved clef+key header, else fail loudly."""
    gray = np.full((500, 700), 255, dtype=np.uint8)
    # Paint dark ink inside header region [100..170, 100..190]
    gray[105:185, 110:160] = 0
    page_map = {
        2: PageImage(
            page_number=2,
            gray=gray,
            width=700,
            height=500,
            dpi_x=72.0,
            dpi_y=72.0,
            page_width_pt=700.0,
            page_height_pt=500.0,
        )
    }

    s0 = _make_dummy_system(mvt=1, bars=4)
    s0.global_index = 0
    s0.opening_clef = "treble"
    s0.opening_key = -2
    s0.header_bbox = BBox(100.0, 100.0, 170.0, 190.0)

    s1 = _make_dummy_system(mvt=1, bars=4)
    s1.global_index = 1
    s1.opening_clef = "treble"
    s1.opening_key = 0
    s1.header_bbox = None

    s2 = _make_dummy_system(mvt=1, bars=4)
    s2.global_index = 2
    s2.opening_clef = "treble"
    s2.opening_key = 0
    s2.header_bbox = None

    ln_1_back = LineSlice(
        orig_page=2,
        orig_system=2,
        global_system_index=1,
        movement_index=1,
        x_start=300.0,
        x_end=500.0,
        staff_x0=100.0,
        staff_x1=500.0,
        crop_y0=80.0,
        crop_y1=210.0,
        line_ys=s1.line_ys,
        staff_space=14.0,
        bar_start=7,
        bar_end=8,
        is_continuation=True,
        continuation_clef="treble",
        continuation_key=-2,
    )
    assert find_recent_clef_key_header(ln_1_back, [s0, s1, s2], page_map) is s0

    # 2 full lines back (on s2, header only on s0) must fail loudly
    ln_2_back = LineSlice(
        orig_page=2,
        orig_system=3,
        global_system_index=2,
        movement_index=1,
        x_start=300.0,
        x_end=500.0,
        staff_x0=100.0,
        staff_x1=500.0,
        crop_y0=80.0,
        crop_y1=210.0,
        line_ys=s2.line_ys,
        staff_space=14.0,
        bar_start=11,
        bar_end=12,
        is_continuation=True,
        continuation_clef="treble",
        continuation_key=-2,
    )
    with pytest.raises(MissingClefKeyHeaderError):
        find_recent_clef_key_header(ln_2_back, [s0, s1, s2], page_map)

    # Different movement (even 1 line back) must fail loudly
    s0.movement_index = 2
    with pytest.raises(MissingClefKeyHeaderError):
        find_recent_clef_key_header(ln_1_back, [s0, s1, s2], page_map)


def test_deleted_line_fails_run_and_writes_no_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2 Fix 2: Deleting a line fails continuity check with missing bars and writes no PDF."""
    import pageturner.cli as cli_mod

    pdf_path = tmp_path / "study1.pdf"
    engrave_mscx_to_pdf(SYNTH_DIR / "part1_rests_and_turns.mscx", pdf_path, target_dpi=150)

    real_plan_pages = cli_mod.plan_pages
    deleted_range: list[tuple[int, int]] = []

    def _tampered_plan_pages(pages, systems, movements, cfg=Config()):
        plans = real_plan_pages(pages, systems, movements, cfg=cfg)
        removed = plans[0].lines.pop(1)
        deleted_range.append((removed.bar_start, removed.bar_end))
        return plans

    monkeypatch.setattr(cli_mod, "plan_pages", _tampered_plan_pages)
    out_dir = tmp_path / "out_deleted"
    with pytest.raises(BarCountMismatchError) as exc_info:
        run_pipeline(pdf_path, out_dir=out_dir, dpi="auto")

    assert len(deleted_range) == 1
    bs, be = deleted_range[0]
    msg = str(exc_info.value)
    assert str(bs) in msg
    assert str(be) in msg
    assert list(out_dir.glob("*.pdf")) == []


def test_duplicate_line_and_mutated_multibar_rest_fail_continuity() -> None:
    """Round 2 Fix 2: Duplicate lines and mutated multi-bar rest spans fail verify_bar_counts."""
    sys1 = _make_dummy_system(mvt=1, bars=8)
    sys1.measures[1].has_multibar_rest = True
    sys1.measures[1].multibar_count = 3
    sys1.measures[1].detected_multibar_count = 3
    sys1.measures[1].bar_span = 3
    # Adjust bar numbering for 3-bar rest at m[1]
    b_cur = 1
    for m in sys1.measures:
        m.bar_start = b_cur
        m.bar_end = b_cur + m.bar_span - 1
        b_cur = m.bar_end + 1
    sys1.last_bar = b_cur - 1
    mvt1 = Movement(
        index=1, label="I", name="Movement I",
        start_page=2, start_system=1, end_page=2, end_system=1, bar_count=sys1.last_bar,
    )

    # 1. Duplicate slice covering bars 1..5 twice -> raises BarCountMismatchError naming duplicate
    dup_line = LineSlice(
        orig_page=2, orig_system=1, global_system_index=0, movement_index=1,
        x_start=100.0, x_end=300.0, staff_x0=100.0, staff_x1=500.0,
        crop_y0=80.0, crop_y1=210.0, line_ys=sys1.line_ys, staff_space=14.0,
        bar_start=1, bar_end=5, is_half_left=True,
    )
    rest_line = LineSlice(
        orig_page=2, orig_system=1, global_system_index=0, movement_index=1,
        x_start=300.0, x_end=500.0, staff_x0=100.0, staff_x1=500.0,
        crop_y0=80.0, crop_y1=210.0, line_ys=sys1.line_ys, staff_space=14.0,
        bar_start=6, bar_end=sys1.last_bar, is_continuation=True,
    )
    dup_plan = [PagePlan(output_page=1, include_title=False, scale=1.0, system_gap_px=28.0, lines=[dup_line, dup_line, rest_line])]
    with pytest.raises(BarCountMismatchError) as exc_dup:
        verify_bar_counts([sys1], dup_plan, [mvt1])
    assert "duplicate" in str(exc_dup.value).lower()
    assert "1-5" in str(exc_dup.value)

    # 2. Mutate 3-bar rest into 8-bar rest while leaving detected_multibar_count=3 -> fails loudly
    sys1.measures[1].bar_end = sys1.measures[1].bar_start + 7
    full_plan = [
        PagePlan(
            output_page=1, include_title=False, scale=1.0, system_gap_px=28.0,
            lines=[
                LineSlice(
                    orig_page=2, orig_system=1, global_system_index=0, movement_index=1,
                    x_start=100.0, x_end=500.0, staff_x0=100.0, staff_x1=500.0,
                    crop_y0=80.0, crop_y1=210.0, line_ys=sys1.line_ys, staff_space=14.0,
                    bar_start=1, bar_end=sys1.last_bar,
                )
            ],
        )
    ]
    with pytest.raises(BarCountMismatchError) as exc_mbr:
        verify_bar_counts([sys1], full_plan, [mvt1])
    assert "3-bar rest" in str(exc_mbr.value)


def test_parse_manual_turns_movement_prefixes_and_validation() -> None:
    """Round 3: parse_manual_turns supports prefixes, inheritance, and rejects bad specs."""
    mvts = [
        Movement(index=1, label="I", name="Mvt I", start_page=2, start_system=1, end_page=3, end_system=5, bar_count=100),
        Movement(index=2, label="II", name="Mvt II", start_page=4, start_system=1, end_page=5, end_system=5, bar_count=60),
    ]
    assert parse_manual_turns("51,78,II:15,40", mvts) == [(1, 51), (1, 78), (2, 15), (2, 40)]
    assert parse_manual_turns("2:1,30", mvts) == [(2, 1), (2, 30)]

    for bad_spec in ("", "1", "50,50", "80,70", "105", "II:1,1", "III:10", "II:bad"):
        with pytest.raises(ManualTurnError):
            parse_manual_turns(bad_spec, mvts)


def test_independent_barline_counter_catches_dropped_or_extra_measure(tmp_path: Path) -> None:
    """verify_bar_counts with pages rejects any disagreement vs independent pixel barline count."""
    from pathlib import Path as _P
    from pageturner.barlines import (
        detect_printed_bar_number_presence,
        detect_printed_system_bar_number,
        detect_system_barlines,
        reconcile_movements_and_bar_numbers,
    )
    from pageturner.render import render_pdf
    from pageturner.staffs import detect_all_systems
    from pageturner.symbols import analyze_systems_symbols
    from pageturner.turns import plan_pages
    from tests.synthetic.engraver import engrave_mscx_to_pdf

    synth_mscx = _P(__file__).parent / "synthetic" / "part1_rests_and_turns.mscx"
    pdf_path = tmp_path / "ind_check.pdf"
    engrave_mscx_to_pdf(synth_mscx, pdf_path, target_dpi=150)

    cfg = Config()
    pages = render_pdf(pdf_path, dpi="auto", cfg=cfg)
    page_map = {p.page_number: p for p in pages}
    systems = detect_all_systems(pages, cfg=cfg)
    for sys in systems:
        p = page_map[sys.orig_page]
        sys.barlines = detect_system_barlines(p, sys, cfg=cfg)
        bn, _, bbox = detect_printed_system_bar_number(p, sys, cfg=cfg)
        sys.printed_bar_number = bn
        sys.printed_bar_number_bbox = bbox
        vis, _ = detect_printed_bar_number_presence(p, sys)
        sys.has_printed_bar_number = vis
    analyze_systems_symbols(pages, systems, cfg=cfg)
    movements = reconcile_movements_and_bar_numbers(pages, systems)
    plans = plan_pages(pages, systems, movements, cfg=cfg)

    # Matching real pages passes clean
    verify_bar_counts(systems, plans, movements, pages=pages)

    # Falsify system 0 by dropping one measure while forging bar_end to preserve bar count
    systems[0].measures[-2].bar_end = systems[0].measures[-1].bar_end
    systems[0].measures[-2].bar_span += systems[0].measures[-1].bar_span
    systems[0].measures.pop()
    with pytest.raises(BarCountMismatchError) as exc_ind:
        verify_bar_counts(systems, plans, movements, pages=pages)
    assert "independent barline count mismatch" in str(exc_ind.value).lower()
