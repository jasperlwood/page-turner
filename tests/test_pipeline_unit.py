"""Unit tests for pipeline stages, loud bar-count failure (AT 11), and determinism (AT 14)."""

from __future__ import annotations

from pathlib import Path

import pytest

from pageturner.check import BarCountMismatchError, verify_bar_counts
from pageturner.cli import run_pipeline
from pageturner.config import Config
from pageturner.models import LineSlice, Measure, Movement, PagePlan, System, BBox
from pageturner.turns import compute_page_fit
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
