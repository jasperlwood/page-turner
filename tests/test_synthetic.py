"""Acceptance test 12: Synthetic .mscx tests across 72 dpi, 300 dpi, and fake pencil strokes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pymupdf

from pageturner.barlines import detect_system_barlines, reconcile_movements_and_bar_numbers
from pageturner.cli import run_pipeline
from pageturner.config import Config
from pageturner.layout import compose_output_pdf
from pageturner.render import render_pdf
from pageturner.staffs import detect_all_systems
from pageturner.symbols import analyze_systems_symbols
from pageturner.turns import plan_pages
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


def test_cover_page_and_chrome_dropped(tmp_path: Path) -> None:
    """Fix 1: Cover page, running headers/footers, page numbers, and 'Violine' label are omitted."""
    expected = json.loads((SYNTH_DIR / "part1_rests_and_turns.json").read_text(encoding="utf-8"))
    pdf_path = tmp_path / "part1_chrome.pdf"
    engrave_mscx_to_pdf(
        SYNTH_DIR / "part1_rests_and_turns.mscx",
        pdf_path,
        target_dpi=150,
        add_cover_page=True,
        add_page_chrome=True,
    )

    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_chrome", dpi="auto")
    assert rep["title_pages"] == [1]
    assert rep["pages"][0]["include_title"] is False
    assert rep["bar_count_checks"][0]["original_bars"] == expected["total_bars"]
    assert rep["bar_count_checks"][0]["matched"] is True

    # Inspect rendered output page 1: no original header, footer, or left-margin 'Violine',
    # while light-grey scale footer "p. 1 · XX%" appears cleanly below music.
    with pymupdf.open(rep["output_pdf"]) as out_doc:
        page0 = out_doc[0]
        p1_text = page0.get_text("text")
        pix = page0.get_pixmap(dpi=150, colorspace=pymupdf.csGRAY)
        gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    h, w = gray.shape
    assert "Edition 123" not in p1_text
    assert "Violine" not in p1_text
    assert "p. 1 \u00b7 " in p1_text
    assert int((gray[: int(0.045 * h), :] < 200).sum()) == 0
    # Original dark ink (< 90) must not appear in bottom footer band (only light-grey scale footer is present)
    assert int((gray[int(0.96 * h) :, :] < 90).sum()) == 0
    # Left margin before staff start on a normal 150-dpi page (~46 pt -> ~95 px)
    assert int((gray[int(0.08 * h) :, : int(0.05 * w)] < 200).sum()) == 0


def test_skewed_scan_unclipped_bars_and_exact_barlines(tmp_path: Path) -> None:
    """Fix 2: Slight scan tilt keeps full unclipped staff_x0/staff_x1 and exact bar counts."""
    expected = json.loads((SYNTH_DIR / "part1_rests_and_turns.json").read_text(encoding="utf-8"))
    pdf_path = tmp_path / "part1_skewed.pdf"
    engrave_mscx_to_pdf(
        SYNTH_DIR / "part1_rests_and_turns.mscx",
        pdf_path,
        target_dpi=150,
        skew_deg=0.25,
    )

    pages = render_pdf(pdf_path, dpi="auto")
    systems = detect_all_systems(pages)
    widths = [s.staff_x1 - s.staff_x0 for s in systems]
    med_w = float(np.median(widths))
    assert all(w >= 0.95 * med_w for w in widths)

    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_skewed", dpi="auto")
    assert rep["detected_systems"] == expected["systems"]
    assert rep["bar_count_checks"][0]["original_bars"] == expected["total_bars"]
    assert rep["bar_count_checks"][0]["matched"] is True
    assert rep["max_staff_x0_deviation_px"] <= rep["alignment_tolerance_px"]


def test_midline_fragments_standalone_aligned_with_engraved_clef_key(tmp_path: Path) -> None:
    """Fixes 3 & 4: Mid-line cuts render standalone left-aligned short lines with engraved clef+key."""
    pdf_path = tmp_path / "part2_midline.pdf"
    engrave_mscx_to_pdf(SYNTH_DIR / "part2_midline_and_clefs.mscx", pdf_path, target_dpi=150)

    # Encourage a mid-line split on a shorter page capacity so half-left and continuation occur
    cfg = Config(
        min_lines_normal_page=4,
        target_lines_per_page=6,
        penalty_mid_line_cut=15.0,
    )
    pages = render_pdf(pdf_path, dpi="auto", cfg=cfg)
    systems = detect_all_systems(pages, cfg=cfg)
    page_map = {p.page_number: p for p in pages}
    for sys in systems:
        sys.barlines = detect_system_barlines(page_map[sys.orig_page], sys, cfg=cfg)
    header_library = analyze_systems_symbols(pages, systems, cfg=cfg)
    movements = reconcile_movements_and_bar_numbers(pages, systems)

    # Halve usable page height via tighter top/bottom margins to split across 2+ pages
    split_cfg = Config(
        top_margin_frac=0.25,
        bottom_margin_frac=0.25,
        min_lines_normal_page=4,
        target_lines_per_page=5,
        penalty_mid_line_cut=25.0,
    )
    plans = plan_pages(pages, systems, movements, cfg=split_cfg)
    out_pdf = tmp_path / "part2_midline_out.pdf"
    metrics, _, max_dev = compose_output_pdf(
        pages=pages,
        systems=systems,
        page_plans=plans,
        header_library=header_library,
        out_pdf_path=out_pdf,
        cfg=split_cfg,
    )

    assert max_dev <= 0.01 * pages[0].dpi_x + 1e-6
    half_lefts = [m for m in metrics if m.is_half_left]
    conts = [m for m in metrics if m.is_continuation]
    fulls = [m for m in metrics if not m.is_half_left and not m.is_continuation]
    assert half_lefts and conts and fulls

    full_med_w = float(np.median([m.rendered_width for m in fulls]))
    target_x0 = float(np.median([m.rendered_staff_x0 for m in fulls]))
    for frag in half_lefts + conts:
        assert abs(frag.rendered_staff_x0 - target_x0) <= 0.5
        assert frag.rendered_width < 0.92 * full_med_w

    # Verify continuation line page has clef/key ink at target_x0 on its first system
    with pymupdf.open(str(out_pdf)) as doc:
        cont_page_idx = conts[0].output_page - 1
        pix = doc[cont_page_idx].get_pixmap(dpi=150, colorspace=pymupdf.csGRAY)
        gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    scale_x = gray.shape[1] / pages[0].width
    sx0_px = int(round(target_x0 * scale_x))
    assert int((gray[: int(0.45 * gray.shape[0]), sx0_px : sx0_px + 35] < 200).sum()) >= 20


def test_violin_part_reports_treble_only(tmp_path: Path) -> None:
    """Fix 7: Treble-only violin part never falsely reports alto or bass clefs."""
    pdf_path = tmp_path / "part1_treble.pdf"
    engrave_mscx_to_pdf(SYNTH_DIR / "part1_rests_and_turns.mscx", pdf_path, target_dpi=150)
    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_treble", dpi="auto")
    assert all(t["clef_in_force"] == "treble" for t in rep["turns"])


def test_output_pages_have_non_overlapping_scale_footer(tmp_path: Path) -> None:
    """Round 2 Fix 3: Every output page has a light-grey footer 'p. N · XX%' below all music."""
    pdf_path = tmp_path / "part1_footer.pdf"
    engrave_mscx_to_pdf(SYNTH_DIR / "part1_rests_and_turns.mscx", pdf_path, target_dpi=150)
    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_footer", dpi="auto")

    md_text = Path(rep["report_md"]).read_text(encoding="utf-8")
    assert "Per-page scales:" in md_text

    with pymupdf.open(rep["output_pdf"]) as out_doc:
        assert len(out_doc) == len(rep["pages"])
        for p_info, page in zip(rep["pages"], out_doc):
            expected_footer = f"p. {p_info['output_page']} \u00b7 {int(round(p_info['scale_pct']))}%"
            assert f"p.{p_info['output_page']} {int(round(p_info['scale_pct']))}%" in md_text
            rects = page.search_for(expected_footer)
            assert rects, f"Missing footer {expected_footer!r} on page {p_info['output_page']}"
            img_rects = [
                r
                for info in page.get_images(full=True)
                for r in page.get_image_rects(info[0])
            ]
            assert img_rects
            max_music_y1 = max(r.y1 for r in img_rects)
            assert rects[0].y0 > max_music_y1
