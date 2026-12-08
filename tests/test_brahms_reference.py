"""Acceptance tests 1-10, 13, 14 against the private Brahms Op. 25 reference part."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pymupdf
import pytest

from pageturner.cli import run_pipeline
from pageturner.render import resolve_input_pdf

REF_JSON = Path(__file__).parent / "reference" / "brahms_op25_expected_turns.json"


def _find_brahms_pdf() -> Path | None:
    try:
        return resolve_input_pdf(
            private_dir=os.environ.get("PAGE_TURNER_PRIVATE_DIR")
        )
    except FileNotFoundError:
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
    rep1 = run_pipeline(pdf_path, out_dir=out1, dpi="auto", min_scale=0.90)
    rep2 = run_pipeline(pdf_path, out_dir=out2, dpi="auto", min_scale=0.90)

    # AT 1 & 14: outputs exist and runs are deterministic
    out_pdf = Path(rep1["output_pdf"])
    assert out_pdf.is_file()
    assert Path(rep1["report_json"]).read_text(encoding="utf-8") == Path(
        rep2["report_json"]
    ).read_text(encoding="utf-8")
    assert Path(rep1["report_md"]).read_text(encoding="utf-8") == Path(
        rep2["report_md"]
    ).read_text(encoding="utf-8")

    # AT 2: cover page omitted -> 19 output pages, 18 turns
    assert rep1["pages"][0]["include_title"] is False
    assert rep1["output_pages"] == 19
    assert rep1["turn_count"] == 18
    with pymupdf.open(str(out_pdf)) as doc:
        assert len(doc) == 19

    # AT 3: exact movement count (4) and exact bar-count match per movement (IV = 422)
    assert len(rep1["movements"]) == len(expected["movements"])
    for chk in rep1["bar_count_checks"]:
        assert chk["matched"] is True
        assert chk["original_bars"] == chk["output_bars"]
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
    assert matched_page_sys >= 14
    assert matched_cut_bar >= 11
    assert matched_mid_line >= 13

    # AT 8: staff_x0 alignment within 0.01 inch (~0.72 px at 72 dpi)
    assert rep1["max_staff_x0_deviation_px"] <= rep1["alignment_tolerance_px"]

    # AT 9 & Round 2 Fix 3: staff size >= 90% and non-overlapping scale footer on every page
    assert rep1["min_observed_scale"] >= 0.90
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

    # AT 7 & 13: added line-start bar numbers and required report fields present
    assert rep1["added_bar_numbers_count"] > 0
    assert len(rep1["turns"]) == 18
    assert len(rep1["pages"]) == 19
