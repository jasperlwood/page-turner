"""Page compression to reach a better turn (2026-12-13).

When the best turn is at a real rest but the page next to it does not fit at normal layout,
that page may be compressed: lines are stacked by their ink outlines with the clearance between
the nearest markings reduced first (down to 40% of the normal gap), then the page is scaled
uniformly (down to 90%). Synthetic parts: 4 lines, a 2-bar rest ending at bar 16, then busy
lines with no rest at all.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from pageturner.cli import run_pipeline
from pageturner.compress import ink_outline, least_compression
from pageturner.config import Config
from tests.test_turn_scoring import _render_vector_score_pdf


def _part(tmp_path: Path, lines_after_rest: int, extra_rest_line: int | None = None) -> dict:
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(4 + lines_after_rest)]
    specs[3][2] = {"kind": "whole_rest"}  # bars 15-16: ~4.8 s rest ending line 4 ("good")
    specs[3][3] = {"kind": "whole_rest"}
    if extra_rest_line is not None:
        specs[extra_rest_line][2] = {"kind": "whole_rest"}
        specs[extra_rest_line][3] = {"kind": "whole_rest"}
    pdf = tmp_path / "part.pdf"
    _render_vector_score_pdf(pdf, specs, systems_per_page=8, time_sig="4/4")
    return run_pipeline(pdf, out_dir=tmp_path / "out", dpi="auto")


def _assert_exported_pdf_has_no_bad_soft_mask(pdf_path: Path) -> None:
    """No image soft mask, and poppler does not report bad image parameters."""
    with pymupdf.open(pdf_path) as doc:
        pymupdf.TOOLS.reset_mupdf_warnings()
        for page in doc:
            page.get_pixmap(alpha=False)
            for img in page.get_images(full=True):
                smask = img[1]
                assert smask == 0, f"image xref {img[0]} has an /SMask"
        warnings = pymupdf.TOOLS.mupdf_warnings()
    assert "error" not in warnings.lower()
    pdftoppm = shutil.which("pdftoppm")
    assert pdftoppm, "pdftoppm is required to check the exported PDF"
    rendered = pdf_path.with_name(pdf_path.stem + "-poppler")
    proc = subprocess.run(
        [pdftoppm, "-png", str(pdf_path), str(rendered)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "Bad image parameters" not in proc.stderr
    assert "Syntax Error" not in proc.stderr


def _check_output(rep: dict) -> None:
    assert all(c["matched"] for c in rep["bar_count_checks"])
    integ = rep["image_integrity"]
    assert integ["pixel_exact"] and integ["zero_foreign_ink"] and integ["all_lines_numbered"]
    assert rep["min_observed_scale"] >= 0.90
    _assert_exported_pdf_has_no_bad_soft_mask(Path(rep["output_pdf"]))


@pytest.mark.parametrize("lines_after_rest", [13, 14])
def test_rest_turn_kept_by_compressing_last_page(tmp_path: Path, lines_after_rest: int) -> None:
    """The only rest turn leaves 13-14 lines for the last page (9 fit at normal layout): the last
    page is compressed instead of adding a turn in running notes."""
    rep = _part(tmp_path, lines_after_rest)
    assert [(t["cut_after_bar"], t["turn_grade"]) for t in rep["turns"]] == [(16, "good")]
    assert [p["line_count"] for p in rep["pages"]] == [4, lines_after_rest]
    [comp] = rep["compressed_pages"]
    assert comp["output_page"] == 2
    assert comp["gap_pct_of_normal"] >= 40.0 - 1e-6 and comp["scale_pct"] >= 90.0
    assert "after bar 16" in comp["note"]
    assert rep["pages"][1]["compression"] == {k: v for k, v in comp.items() if k in rep["pages"][1]["compression"]}
    # Least compression: the gap is reduced before anything is scaled
    if comp["scale_pct"] < 100.0:
        assert comp["at_min_gap"]
    _check_output(rep)
    integ = rep["image_integrity"]
    # Where boxes of compressed lines share area, their ink stays apart (checked on the render)
    if integ["ink_stacked_pairs"]:
        assert integ["min_ink_clearance_s"] >= 0.4 * 2.4 * 0.90 - 0.05
    md = Path(rep["report_md"]).read_text(encoding="utf-8")
    assert "Compressed pages (closer lines, then scale):** p.2" in md
    if comp["at_min_gap"]:
        assert "AT MINIMUM GAP" in md
    assert rep["compression_fallbacks"] == []


def test_compression_beyond_limits_is_not_used_and_is_flagged(tmp_path: Path) -> None:
    """15 lines after the rest would need ~89% with gaps at 40%: the limits hold, the plan
    adds a turn in running notes instead, and the report says what the limits cost."""
    rep = _part(tmp_path, 15)
    assert rep["compressed_pages"] == []
    assert all(p["scale"] >= 0.90 for p in rep["pages"])
    assert rep["turns"][0]["cut_after_bar"] == 16
    assert len(rep["turns"]) == 2 and rep["turns"][1]["turn_grade"] == "bad"
    [fb] = rep["compression_fallbacks"]
    assert fb["page_after_turn"] == "I:16" and fb["page_ends_at"] is None
    assert 0.80 <= fb["needed_scale"] < 0.90 and fb["needed_gap_frac"] == pytest.approx(0.40)
    assert fb["turns_used_instead"] == [{"turn": f"I:{rep['turns'][1]['cut_after_bar']}", "grade": "bad"}]
    md = Path(rep["report_md"]).read_text(encoding="utf-8")
    assert "Rest turns lost to the compression limits:** the 15-line last page after I:16" in md
    _check_output(rep)


def test_no_compression_just_to_save_a_page_when_turns_are_good(tmp_path: Path) -> None:
    """A second good rest 9 lines later: 4 | 9 | 4 at normal layout has only good turns, so the
    last 13 lines are not squeezed onto one page to save a page."""
    rep = _part(tmp_path, 13, extra_rest_line=12)
    assert [t["turn_grade"] for t in rep["turns"]] == ["good", "good"]
    assert rep["compressed_pages"] == []
    assert all(p["scale"] == 1.0 for p in rep["pages"])


def test_least_compression_reduces_gap_first_then_scales() -> None:
    cfg = Config()
    dists, last_h, normal = [100.0, 100.0, 100.0], 100.0, 50.0  # 4 lines, base height 400
    roomy = least_compression(dists, last_h, 400.0 + 3 * 50.0, normal, cfg)
    assert roomy.fits and roomy.scale == 1.0 and roomy.gap_frac == pytest.approx(1.0)
    tighter = least_compression(dists, last_h, 400.0 + 3 * 30.0, normal, cfg)
    assert tighter.fits and tighter.scale == 1.0 and tighter.gap_frac == pytest.approx(0.6)
    scaled = least_compression(dists, last_h, 0.95 * (400.0 + 3 * 20.0), normal, cfg)
    assert scaled.fits and scaled.gap_frac == pytest.approx(0.4) and scaled.scale == pytest.approx(0.95)
    over = least_compression(dists, last_h, 0.85 * (400.0 + 3 * 20.0), normal, cfg)
    assert not over.fits and over.scale == pytest.approx(0.85)


def test_ink_outline_keeps_a_sideways_margin() -> None:
    ink = np.zeros((10, 9), bool)
    ink[2:5, 4] = True
    top, bot = ink_outline(ink, pad_px=1)
    assert list(top[3:6]) == [2, 2, 2] and list(bot[3:6]) == [4, 4, 4]
    assert top[0] > 1e6 and bot[8] < -1e6  # no ink: never constrains stacking
