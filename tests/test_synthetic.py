"""Acceptance test 12: Synthetic .mscx tests across 72 dpi, 300 dpi, and fake pencil strokes."""

from __future__ import annotations

import json
from pathlib import Path

from pageturner.cli import run_pipeline
from tests.synthetic.engraver import engrave_mscx_to_pdf

SYNTH_DIR = Path(__file__).parent / "synthetic"


def test_synthetic_part1_72_vs_300_dpi_agreement(tmp_path: Path) -> None:
    """Render part 1 at 72 dpi and 300 dpi and verify detection, bars, and turns agree."""
    expected = json.loads((SYNTH_DIR / "part1_rests_and_turns.json").read_text(encoding="utf-8"))
    mscx = SYNTH_DIR / "part1_rests_and_turns.mscx"

    pdf_72 = tmp_path / "part1_72.pdf"
    pdf_300 = tmp_path / "part1_300.pdf"
    engrave_mscx_to_pdf(mscx, pdf_72, target_dpi=72)
    engrave_mscx_to_pdf(mscx, pdf_300, target_dpi=300)

    rep_72 = run_pipeline(pdf_72, out_dir=tmp_path / "out72", dpi="auto")
    rep_300 = run_pipeline(pdf_300, out_dir=tmp_path / "out300", dpi="auto")

    assert abs(rep_72["dpi_used"] - 72.0) <= 2.0
    assert abs(rep_300["dpi_used"] - 300.0) <= 2.0

    # Movement & bar counts must match ground truth at both resolutions
    assert len(rep_72["movements"]) == len(expected["movements"])
    assert len(rep_300["movements"]) == len(expected["movements"])
    assert rep_72["bar_count_checks"][0]["original_bars"] == expected["total_bars"]
    assert rep_300["bar_count_checks"][0]["original_bars"] == expected["total_bars"]
    assert rep_72["bar_count_checks"][0]["matched"] is True
    assert rep_300["bar_count_checks"][0]["matched"] is True

    # Systems, output pages, and turn bar positions must agree between 72 dpi and 300 dpi
    assert rep_72["detected_systems"] == rep_300["detected_systems"] == expected["systems"]
    assert rep_72["output_pages"] == rep_300["output_pages"]
    assert [t["cut_after_bar"] for t in rep_72["turns"]] == [
        t["cut_after_bar"] for t in rep_300["turns"]
    ]
    assert rep_72["min_observed_scale"] >= 0.90
    assert rep_300["min_observed_scale"] >= 0.90
    assert rep_72["max_staff_x0_deviation_px"] <= rep_72["alignment_tolerance_px"]
    assert rep_300["max_staff_x0_deviation_px"] <= rep_300["alignment_tolerance_px"]


def test_synthetic_part2_midline_and_clefs(tmp_path: Path) -> None:
    """Verify synthetic part 2 detects systems, bar count, alignment, and scale >= 90%."""
    expected = json.loads((SYNTH_DIR / "part2_midline_and_clefs.json").read_text(encoding="utf-8"))
    pdf = tmp_path / "part2.pdf"
    engrave_mscx_to_pdf(SYNTH_DIR / "part2_midline_and_clefs.mscx", pdf, target_dpi=150)

    rep = run_pipeline(pdf, out_dir=tmp_path / "out2", dpi="auto")
    assert rep["detected_systems"] == expected["systems"]
    assert rep["bar_count_checks"][0]["original_bars"] == expected["total_bars"]
    assert rep["bar_count_checks"][0]["matched"] is True
    assert rep["min_observed_scale"] >= 0.90
    assert rep["max_staff_x0_deviation_px"] <= rep["alignment_tolerance_px"]


def test_synthetic_part3_two_movements_and_pencil_overlay(tmp_path: Path) -> None:
    """Verify 2-movement boundary detection and robustness to fake pencil markings."""
    expected = json.loads((SYNTH_DIR / "part3_two_movements.json").read_text(encoding="utf-8"))
    mscx = SYNTH_DIR / "part3_two_movements.mscx"

    pdf_clean = tmp_path / "part3_clean.pdf"
    pdf_pencil = tmp_path / "part3_pencil.pdf"
    engrave_mscx_to_pdf(mscx, pdf_clean, target_dpi=150, add_fake_pencil=False)
    engrave_mscx_to_pdf(mscx, pdf_pencil, target_dpi=150, add_fake_pencil=True)

    rep_clean = run_pipeline(pdf_clean, out_dir=tmp_path / "out3c", dpi="auto")
    rep_pencil = run_pipeline(pdf_pencil, out_dir=tmp_path / "out3p", dpi="auto")

    for rep in (rep_clean, rep_pencil):
        assert len(rep["movements"]) == len(expected["movements"])
        for idx, m_exp in enumerate(expected["movements"]):
            assert rep["bar_count_checks"][idx]["original_bars"] == m_exp["bars"]
            assert rep["bar_count_checks"][idx]["matched"] is True
        assert rep["min_observed_scale"] >= 0.90
