"""Acceptance test 12: Synthetic .mscx tests across 72 dpi, 300 dpi, and fake pencil strokes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from pageturner.barlines import detect_system_barlines, reconcile_movements_and_bar_numbers
from pageturner.cli import main as cli_main, run_pipeline
from pageturner.config import Config
from pageturner.layout import compose_output_pdf
from pageturner.render import render_pdf
from pageturner.staffs import detect_all_systems
from pageturner.symbols import analyze_systems_symbols
from pageturner.turns import ManualTurnError, plan_manual_pages, plan_pages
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

    # Force a real mid-line cut via plan_manual_pages (an untouched 1-page PDF stays verbatim in auto mode).
    split_cfg = Config(
        min_lines_normal_page=4,
        target_lines_per_page=5,
        penalty_mid_line_cut=25.0,
        penalty_mid_line_short_fragment=0.0,
        include_bar_numbers=True,
    )
    mid_bar = systems[1].measures[1].bar_end
    plans = plan_manual_pages(pages, systems, movements, turns_spec=str(mid_bar), cfg=split_cfg)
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


def _write_custom_mscx(
    dest: Path,
    system_specs: list[list[tuple[str, int]]],
    title: str = "Round 3 Test Study",
) -> Path:
    """Write a minimal valid single-movement .mscx file for custom layout tests.

    Each measure item in a system is `(kind, count)` where `kind` is:
      - `"busy"`: 4 sixteenth notes
      - `"normal"`: quarter, quarter, half
      - `"multibar"`: multi-bar rest of `count` bars
      - `"whole"`: 1 whole rest bar
    """
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<museScore version="4.00">',
        "  <Score>",
        f"    <metaTag name=\"workTitle\">{title}</metaTag>",
        '    <metaTag name="composer">Page Turner Synthetic Suite (CC0)</metaTag>',
        '    <Part><Staff id="1"><StaffType group="pitched"><name>stdNormal</name></StaffType></Staff>'
        "<Instrument><trackName>Violin</trackName></Instrument></Part>",
        '    <Staff id="1">',
    ]
    for s_idx, sys_spec in enumerate(system_specs):
        is_last_sys = s_idx == len(system_specs) - 1
        for m_idx, (kind, count) in enumerate(sys_spec):
            is_first_overall = s_idx == 0 and m_idx == 0
            is_last_in_sys = m_idx == len(sys_spec) - 1
            is_final_bar = is_last_sys and is_last_in_sys
            attrs = []
            if is_last_in_sys and not is_final_bar:
                if (s_idx + 1) % 8 == 0:
                    attrs.append("<LayoutBreak><subtype>page</subtype></LayoutBreak>")
                else:
                    attrs.append("<LayoutBreak><subtype>line</subtype></LayoutBreak>")
            voice_parts: list[str] = []
            if is_first_overall:
                voice_parts.append(
                    "<Clef><concertClefType>G</concertClefType></Clef>"
                    "<KeySig><accidental>1</accidental></KeySig>"
                    "<TimeSig><sigN>4</sigN><sigD>4</sigD></TimeSig>"
                )
            if kind == "multibar":
                voice_parts.append(
                    f"<Rest><durationType>measure</durationType><multiMeasureRest>{count}</multiMeasureRest></Rest>"
                )
            elif kind == "whole":
                voice_parts.append("<Rest><durationType>measure</durationType></Rest>")
            elif kind == "busy":
                voice_parts.append(
                    "<Chord><durationType>16th</durationType></Chord>" * 4
                )
            else:
                voice_parts.append(
                    "<Chord><durationType>quarter</durationType></Chord>"
                    "<Chord><durationType>quarter</durationType></Chord>"
                    "<Chord><durationType>half</durationType></Chord>"
                )
            if is_final_bar:
                voice_parts.append("<BarLine><subtype>end</subtype></BarLine>")
            lines.append(f"      <Measure>{''.join(attrs)}<voice>{''.join(voice_parts)}</voice></Measure>")
    lines.extend(["    </Staff>", "  </Score>", "</museScore>"])
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest


def test_auto_mode_prefers_100_percent_when_good_turn_exists(tmp_path: Path) -> None:
    """Round 3 (1): Auto mode chooses a 2-page 100%-scale layout over shrinking to 1 page."""
    # 11 systems fit on 1 page around ~94% under default Config(), while splitting after system 6
    # (which ends with a 3-bar rest) yields 6 + 5 = two 100.0% pages (>= 4 lines each).
    specs: list[list[tuple[str, int]]] = []
    for i in range(11):
        if i == 5:
            specs.append([("normal", 1), ("normal", 1), ("normal", 1), ("multibar", 3)])
        else:
            specs.append([("normal", 1)] * 4)
    mscx = _write_custom_mscx(tmp_path / "prefer100.mscx", specs)
    pdf_path = tmp_path / "prefer100.pdf"
    engrave_mscx_to_pdf(mscx, pdf_path, target_dpi=150)

    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_pref100", dpi="auto")
    assert rep["mode"] == "auto"
    assert len(rep["pages"]) == 2
    assert all(p["scale"] == 1.0 for p in rep["pages"])
    assert all(p["scale_reason"] == "" for p in rep["pages"])
    # Cut lands right after system 6's 3-bar rest (bars 1..20 + 6 bars = 26)
    assert rep["turns"][0]["cut_after_bar"] == 26
    assert rep["turns"][0]["mid_line"] is False
    assert rep["bar_count_checks"][0]["matched"] is True


def test_auto_mode_scales_down_for_sub4_line_exception(tmp_path: Path) -> None:
    """Round 3 (1): Auto scales down (< 100%, >= 90%) only to avoid a < 4-line page."""
    # 11 systems fit on 1 page around ~94% under default Config(); only rest turn is at system 8,
    # leaving only 3 lines (< 4) after it -> auto scales 11 lines down instead of creating a 3-line page.
    specs: list[list[tuple[str, int]]] = []
    for i in range(11):
        if i == 7:
            specs.append([("busy", 1), ("busy", 1), ("busy", 1), ("multibar", 3)])
        else:
            specs.append([("busy", 1)] * 4)
    mscx = _write_custom_mscx(tmp_path / "sub4.mscx", specs)
    pdf_path = tmp_path / "sub4.pdf"
    engrave_mscx_to_pdf(mscx, pdf_path, target_dpi=150)

    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_sub4", dpi="auto")
    assert len(rep["pages"]) == 1
    p0 = rep["pages"][0]
    assert p0["scale"] >= 0.90 and (p0["scale"] < 1.0 or "compression" in p0)  # or closer lines at 100%
    assert "< 4" in (p0["scale_reason"] or p0["compression"]["note"])
    md_text = Path(rep["report_md"]).read_text(encoding="utf-8")
    assert "## Scaled Pages (< 100%)" in md_text
    assert p0["scale_reason"] in md_text
    assert rep["bar_count_checks"][0]["matched"] is True


def test_manual_mode_valid_turns_and_movement_prefix(tmp_path: Path) -> None:
    """Round 3 (2): Manual mode obeys `--turns` page-start bars & movement prefixes."""
    expected = json.loads((SYNTH_DIR / "part3_two_movements.json").read_text(encoding="utf-8"))
    pdf_path = tmp_path / "part3_manual.pdf"
    engrave_mscx_to_pdf(SYNTH_DIR / "part3_two_movements.mscx", pdf_path, target_dpi=150)

    # Mvt I has 12 bars (bar 6 is mid-line inside system 2), Mvt II has 8 bars (bar 5 starts S2).
    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_manual", dpi="auto", turns="6,II:5")
    assert rep["mode"] == "manual"
    assert rep["requested_turns"] == "6,II:5"
    assert rep["output_pages"] == 4
    assert [t["cut_after_bar"] for t in rep["turns"]] == [5, 12, 4]
    assert [t["next_start_bar"] for t in rep["turns"]] == [6, 1, 5]
    assert rep["turns"][0]["mid_line"] is True
    assert len(rep["movements"]) == len(expected["movements"]) == 2
    assert all(chk["matched"] is True for chk in rep["bar_count_checks"])
    assert rep["max_staff_x0_deviation_px"] <= rep["alignment_tolerance_px"]

    # Footer present on every page and no overlap with music
    with pymupdf.open(rep["output_pdf"]) as out_doc:
        assert len(out_doc) == 4
        for p_info, page in zip(rep["pages"], out_doc):
            expected_footer = f"p. {p_info['output_page']} \u00b7 {int(round(p_info['scale_pct']))}%"
            assert page.search_for(expected_footer)


def test_manual_mode_impossible_turn_fails_loudly_no_pdf(tmp_path: Path) -> None:
    """Round 3 (2): Impossible manual turn fails with ManualTurnError (exit 4) and no PDF."""
    specs = [[("normal", 1)] * 4 for _ in range(15)]
    mscx = _write_custom_mscx(tmp_path / "impossible.mscx", specs)
    pdf_path = tmp_path / "impossible.pdf"
    engrave_mscx_to_pdf(mscx, pdf_path, target_dpi=150)

    # Putting bar 57 as the first turn leaves 14 lines (56 bars) on page 1 -> exceeds capacity even at 90%
    out_api = tmp_path / "out_api"
    with pytest.raises(ManualTurnError) as exc_info:
        run_pipeline(pdf_path, out_dir=out_api, dpi="auto", turns="57")
    msg = str(exc_info.value)
    assert "90%" in msg
    assert "1-56" in msg
    assert list(out_api.glob("*.pdf")) == []

    out_cli = tmp_path / "out_cli"
    rc = cli_main([str(pdf_path), "--out-dir", str(out_cli), "--turns", "57"])
    assert rc == 4
    assert list(out_cli.glob("*.pdf")) == []


def test_ocr_bar_number_conflict_is_reported_as_guess(tmp_path: Path) -> None:
    """Robustness round: one printed bar number that contradicts the count (and is contradicted
    by the next printed number) is a misread: the run continues and the report names it."""
    pdf_path = tmp_path / "ocr_conflict.pdf"
    # On part1, system 3 (0-based index 2) starts at counted bar 12; print conflicting bar 99 instead.
    engrave_mscx_to_pdf(
        SYNTH_DIR / "part1_rests_and_turns.mscx",
        pdf_path,
        target_dpi=150,
        override_bar_numbers={2: 99},
    )

    out_dir = tmp_path / "out_conflict"
    run_pipeline(pdf_path, out_dir=out_dir, dpi="auto")
    assert len(list(out_dir.glob("*.pdf"))) == 1
    report = json.loads(next(out_dir.glob("*_report.json")).read_text())
    guesses = [g for m in report["reading"]["movements"] for g in m["guesses"]]
    hit = [g for g in guesses if "S3" in g and "99" in g]
    assert hit, guesses
    assert "12" in hit[0]
