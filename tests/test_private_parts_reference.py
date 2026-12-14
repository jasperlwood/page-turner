"""End-to-end reference runs on the private test parts other than Brahms.

Sonata 2 and Chaconne are run in auto mode and
compared exactly with `tests/reference/<piece>_expected.json`: bars per movement, every
multi-bar rest (place, first bar, length, where its count came from) and every turn. These lock
in verified behaviour so that a later change that moves any of them fails the suite.
If a change is meant to improve one of them, check the new result against the printed part and
regenerate that reference file on purpose.

The PDFs are copyrighted and never in the repo: they are found by name in
`PAGE_TURNER_PRIVATE_DIR`, and a missing part is skipped.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pageturner.cli import run_pipeline
from tests.private_pdfs import find_private_pdf

REF_DIR = Path(__file__).parent / "reference"

PARTS = {
    "sonata2": "Sonata 2",
    "chaconne": "Chaconne",
}

FIXED_MOVEMENT_BAR_TOTALS: dict[tuple[str, str], int] = {
    ("sonata2", "II"): 163,
}


def _param(slug: str):
    return pytest.param(
        slug,
        id=slug,
        marks=pytest.mark.skipif(
            find_private_pdf(PARTS[slug]) is None,
            reason=f"Private '{PARTS[slug]}' PDF not available in PAGE_TURNER_PRIVATE_DIR",
        ),
    )


@pytest.mark.parametrize("slug", [_param(s) for s in PARTS])
def test_private_part_matches_reference(tmp_path: Path, slug: str) -> None:
    expected = json.loads((REF_DIR / f"{slug}_expected.json").read_text(encoding="utf-8"))
    pdf_path = find_private_pdf(PARTS[slug])
    assert pdf_path is not None

    rep = run_pipeline(pdf_path, out_dir=tmp_path / slug, dpi="auto", min_scale=0.90)
    cache = json.loads(Path(rep["cache_path"]).read_text(encoding="utf-8"))
    labels = {m["index"]: m["label"] for m in cache["movements"]}

    # Bars per movement, and the output keeps every bar exactly once
    assert [{"label": c["movement_label"], "bars": c["original_bars"]} for c in rep["bar_count_checks"]] == (
        expected["movements"]
    )
    for chk in rep["bar_count_checks"]:
        assert chk["matched"] is True
        assert chk["output_bars"] == chk["original_bars"]
        key = (slug, chk["movement_label"])
        if key in FIXED_MOVEMENT_BAR_TOTALS:
            assert chk["original_bars"] == FIXED_MOVEMENT_BAR_TOTALS[key]

    # Every multi-bar rest: where it is, its first bar, its length and where the count came from
    got_rests = [
        {
            "movement": labels[s["movement_index"]],
            "orig_page": s["orig_page"],
            "orig_system": s["orig_system"],
            "bar_start": m["bar_start"],
            "bars": m["detected_multibar_count"],
            "count_source": m["multibar_count_source"],
        }
        for s in cache["systems"]
        for m in s["measures"]
        if m["has_multibar_rest"]
    ]
    assert got_rests == expected["multibar_rests"]

    # Every turn, in order
    got_turns = [
        {
            "movement": labels[t["movement_index"]],
            "orig_page": t["orig_page"],
            "orig_system": t["orig_system"],
            "cut_after_bar": t["cut_after_bar"],
            "next_start_bar": t["next_start_bar"],
            "mid_line": t["mid_line"],
        }
        for t in rep["turns"]
    ]
    assert got_turns == expected["turns"]
    assert rep["output_pages"] == expected["output_pages"]
    assert rep["turn_count"] == rep["output_pages"] - 1

    # Output integrity (same checks as the Brahms reference run)
    assert Path(rep["output_pdf"]).is_file()
    assert rep["min_observed_scale"] >= 0.90
    assert rep["max_staff_x0_deviation_px"] <= rep["alignment_tolerance_px"]
    integ = rep["image_integrity"]
    assert integ["pixel_exact"] is True
    assert integ["zero_overlaps"] is True
    assert integ["zero_foreign_ink"] is True
    assert integ["clipping_free"] is True
    assert integ["edge_clipped_lines"] == 0
    assert integ["overlapping_pairs"] == 0
