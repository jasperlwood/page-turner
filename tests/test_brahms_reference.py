"""Acceptance tests 1-10, 13, 14 against the private Brahms Op. 25 reference part."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pymupdf
import pytest

from pageturner.cli import run_pipeline
from pageturner.render import resolve_input_pdf
from tests.private_pdfs import find_private_pdf

REF_JSON = Path(__file__).parent / "reference" / "brahms_op25_expected_turns.json"


def _find_brahms_pdf() -> Path | None:
    # A private folder may hold several test parts: pick Brahms by name first.
    by_name = find_private_pdf("brahms")
    if by_name is not None:
        return by_name
    try:
        return resolve_input_pdf(
            private_dir=os.environ.get("PAGE_TURNER_PRIVATE_DIR")
        )
    except (FileNotFoundError, ValueError):
        return None


@pytest.mark.skipif(
    _find_brahms_pdf() is None,
    reason="Private Brahms PDF not available in PAGE_TURNER_PRIVATE_DIR",
)
def test_brahms_reference_acceptance(tmp_path: Path) -> None:
    """Verify Brahms Op. 25 end-to-end run against acceptance tests 1-10, 13, 14."""
    expected = json.loads(REF_JSON.read_text(encoding="utf-8"))
    pdf_path = _find_brahms_pdf()
    assert pdf_path is not None

    out1 = tmp_path / "brahms_1"
    out2 = tmp_path / "brahms_2"
    rep1 = run_pipeline(pdf_path, out_dir=out1, dpi="auto", min_scale=0.90, include_bar_numbers=True)
    rep2 = run_pipeline(pdf_path, out_dir=out2, dpi="auto", min_scale=0.90, include_bar_numbers=True)

    # AT 1 & 14: outputs exist and runs are deterministic
    out_pdf = Path(rep1["output_pdf"])
    assert out_pdf.is_file()
    assert Path(rep1["report_json"]).read_text(encoding="utf-8") == Path(
        rep2["report_json"]
    ).read_text(encoding="utf-8")
    assert Path(rep1["report_md"]).read_text(encoding="utf-8") == Path(
        rep2["report_md"]
    ).read_text(encoding="utf-8")

    # AT 2: cover page omitted -> balanced whole-part DP layout preserving full tall staves
    assert rep1["mode"] == "auto"
    assert rep1["pages"][0]["include_title"] is False
    assert 22 <= rep1["output_pages"] <= 24
    assert rep1["turn_count"] == rep1["output_pages"] - 1
    with pymupdf.open(str(out_pdf)) as doc:
        assert len(doc) == rep1["output_pages"]
        # Independent PDF image-count check: no <5-line degenerate short pages
        assert min(len(page.get_images(full=True)) for page in doc) >= 5

    # AT 3: exact movement count (4) and exact bar-count match per movement (373, 321, 235, 422)
    assert len(rep1["movements"]) == len(expected["movements"])
    expected_mvt_bars = [373, 321, 235, 422]
    for chk, exp_b in zip(rep1["bar_count_checks"], expected_mvt_bars):
        assert chk["matched"] is True
        assert chk["original_bars"] == exp_b
        assert chk["output_bars"] == exp_b
    assert rep1["bar_count_checks"][3]["original_bars"] == expected["end"]["final_bar"] == 422

    # Fix 7: all turns in violin part remain treble clef (never false alto/bass)
    assert all(t["clef_in_force"] == "treble" for t in rep1["turns"])

    # AT 4 & 5 & Fix 8: compare against the approved turns on (page, system), cut_after_bar, and mid_line
    mvt_map = {"I": 1, "II": 2, "III": 3, "IV": 4}
    got_by_mvt_ps = {
        (t["movement_index"], t["orig_page"], t["orig_system"]): t
        for t in rep1["turns"]
    }
    matched_page_sys = 0
    matched_cut_bar = 0
    matched_mid_line = 0
    for exp_t in expected["turns"]:
        key = (mvt_map[exp_t["movement"]], exp_t["orig_page"], exp_t["orig_system"])
        got_t = got_by_mvt_ps.get(key)
        if got_t is None:
            continue
        matched_page_sys += 1
        if got_t["cut_after_bar"] == exp_t["cut_after_bar"]:
            matched_cut_bar += 1
        if got_t["mid_line"] == exp_t["mid_line"]:
            matched_mid_line += 1
    assert matched_page_sys >= 10
    assert matched_cut_bar >= 9
    assert matched_mid_line >= 9

    # Independent verification of real movement opening time signatures from analysis cache
    cache_data = json.loads(Path(rep1["cache_path"]).read_text(encoding="utf-8"))
    mvt_openings = [
        (s["opening_time_sig"], s["opening_beats_per_bar"])
        for s in cache_data["systems"]
        if s.get("starts_new_movement")
    ]
    assert mvt_openings == [("C", 4.0), ("9/8", 3.0), ("3/4", 3.0), ("2/4", 2.0)]

    # Quality check grounded against expected_turns + detector: vast majority of turns have genuine rests (>= 2.0b)
    # and continuous dense movements (e.g. Mvt III/IV) remain honestly flagged with silence_seconds & turn_grade
    assert sum(1 for t in rep1["turns"] if t["combined_rest_beats"] >= 2.0) >= max(
        14, rep1["turn_count"] - 7
    )
    assert all("silence_seconds" in t and t.get("turn_grade") in ("bad", "poor", "ok", "good", "excellent") for t in rep1["turns"])

    # AT 8: staff_x0 alignment within 0.01 inch (~0.72 px at 72 dpi)
    assert rep1["max_staff_x0_deviation_px"] <= rep1["alignment_tolerance_px"]

    # AT 9 & Round 2/3 & Turn-Choice Update: >= 90% floor, scale_reason iff scaled < 100%, non-overlapping footer
    assert rep1["min_observed_scale"] >= 0.90
    for p in rep1["pages"]:
        if p["scale"] < 1.0 - 1e-6:
            assert p["scale_reason"]
        else:
            assert p["scale_reason"] == ""
    with pymupdf.open(str(out_pdf)) as doc:
        for page_info, page in zip(rep1["pages"], doc):
            assert page_info["scale"] >= 0.90
            footer_str = f"p. {page_info['output_page']} \u00b7 {int(round(page_info['scale_pct']))}%"
            f_rects = page.search_for(footer_str)
            assert f_rects, f"Missing scale footer {footer_str!r}"
            img_rects = [
                r
                for info in page.get_images(full=True)
                for r in page.get_image_rects(info[0])
            ]
            assert f_rects[0].y0 > max(r.y1 for r in img_rects)

    # AT 7 & 13: added line-start bar numbers, integrity check, and required report fields present
    assert rep1["added_bar_numbers_count"] > 0
    assert rep1["image_integrity"]["pixel_exact"] is True
    assert rep1["image_integrity"]["zero_overlaps"] is True
    assert rep1["image_integrity"]["zero_foreign_ink"] is True
    assert rep1["image_integrity"]["clipping_free"] is True
    assert rep1["image_integrity"]["edge_clipped_lines"] == 0
    assert rep1["image_integrity"]["overlapping_pairs"] == 0
    assert rep1["image_integrity"]["all_lines_numbered"] is True
    assert all("score" in t and "combined_rest_beats" in t and "runner_up" in t for t in rep1["turns"])
    assert len(rep1["turns"]) == rep1["output_pages"] - 1


@pytest.mark.skipif(
    _find_brahms_pdf() is None,
    reason="Private Brahms PDF not available in PAGE_TURNER_PRIVATE_DIR",
)
def test_brahms_manual_turns_acceptance(tmp_path: Path) -> None:
    """Round 3 (2): Verify manual turns '51,78,132,185,236,289,335' on Brahms Op. 25."""
    pdf_path = _find_brahms_pdf()
    assert pdf_path is not None

    turns_spec = "51,78,132,185,236,289,335"
    rep = run_pipeline(
        pdf_path,
        out_dir=tmp_path / "brahms_manual",
        dpi="auto",
        min_scale=0.90,
        turns=turns_spec,
    )
    assert rep["mode"] == "manual"
    assert rep["requested_turns"] == turns_spec
    assert Path(rep["output_pdf"]).is_file()

    # Exact continuity across all 4 movements
    assert [chk["original_bars"] for chk in rep["bar_count_checks"]] == [373, 321, 235, 422]
    assert all(chk["matched"] is True for chk in rep["bar_count_checks"])

    # Movement I manual turns must start pages 2..8 at bars 51,78,132,185,236,289,335
    m1_turns = [t for t in rep["turns"] if t["movement_index"] == 1 and t["cut_after_bar"] != 373]
    assert [t["cut_after_bar"] for t in m1_turns] == [50, 77, 131, 184, 235, 288, 334]
    assert [t["next_start_bar"] for t in m1_turns] == [51, 78, 132, 185, 236, 289, 335]

    assert rep["min_observed_scale"] >= 0.90
    assert rep["max_staff_x0_deviation_px"] <= rep["alignment_tolerance_px"]
    assert all(t["clef_in_force"] == "treble" for t in rep["turns"])
