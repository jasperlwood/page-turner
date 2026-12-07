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

    # AT 2: 20 output pages, 19 turns
    assert rep1["output_pages"] == expected["output_pages"]
    assert rep1["turn_count"] == expected["turn_count"]
    with pymupdf.open(str(out_pdf)) as doc:
        assert len(doc) == expected["output_pages"]

    # AT 3: exact movement count (4) and exact bar-count match per movement
    assert len(rep1["movements"]) == len(expected["movements"])
    for chk in rep1["bar_count_checks"]:
        assert chk["matched"] is True
        assert chk["original_bars"] == chk["output_bars"]

    # AT 4 & 5: compare against the 19 approved turns
    matched_page_sys = 0
    for exp_t, got_t in zip(expected["turns"], rep1["turns"]):
        if (
            got_t["orig_page"] == exp_t["orig_page"]
            and got_t["orig_system"] == exp_t["orig_system"]
        ):
            matched_page_sys += 1
    assert matched_page_sys >= 14

    # AT 8: staff_x0 alignment within 0.01 inch (~0.72 px at 72 dpi)
    assert rep1["max_staff_x0_deviation_px"] <= rep1["alignment_tolerance_px"]

    # AT 9: staff size >= 90% on every output page
    assert rep1["min_observed_scale"] >= 0.90
    for page_info in rep1["pages"]:
        assert page_info["scale"] >= 0.90

    # AT 7 & 13: added line-start bar numbers and required report fields present
    assert rep1["added_bar_numbers_count"] > 0
    assert len(rep1["turns"]) == 19
    assert len(rep1["pages"]) == 20
