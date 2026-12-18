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

import cv2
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


def test_overlapping_strip_ink_stays_visible_without_a_soft_mask(tmp_path: Path) -> None:
    """Two strips share a box and both have ink there. The page keeps every one of those pixels, with no soft mask."""
    from pageturner.integrity import PastedLineRecord, _verify_ink_stacked_pair
    from pageturner.layout import _composite_strips_darken, _gray_to_png_bytes

    upper = np.full((80, 160), 255, np.uint8)
    lower = np.full((80, 160), 255, np.uint8)
    upper[55:75, 10:50] = 20  # low ink, left side, in the overlap
    lower[5:25, 100:140] = 30  # high ink, right side, in the overlap
    px = 2.0
    scale = 1.0
    upper_rect = pymupdf.Rect(40, 40, 40 + 160 / px, 40 + 80 / px)
    lower_rect = pymupdf.Rect(40, 60, 40 + 160 / px, 60 + 80 / px)
    assert not (upper_rect & lower_rect).is_empty
    placements = [(upper_rect, upper), (lower_rect, lower)]
    canvas, comp_rect = _composite_strips_darken(placements, px, px, scale)

    out_pdf = tmp_path / "overlap.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=200)
    for rect, crop in placements:
        page.insert_image(rect, stream=_gray_to_png_bytes(crop), alpha=0, keep_proportion=True)
    page.insert_image(comp_rect, stream=_gray_to_png_bytes(canvas), alpha=0, keep_proportion=False)
    doc.save(out_pdf)
    doc.close()
    _assert_exported_pdf_has_no_bad_soft_mask(out_pdf)

    with pymupdf.open(out_pdf) as saved:
        infos = saved[0].get_image_info(xrefs=True)
        assert len(infos) == 3

        def _area(info: dict) -> float:
            bbox = info["bbox"]
            return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])

        cover = max(range(len(infos)), key=lambda i: _area(infos[i]))
        strips = sorted((info for i, info in enumerate(infos) if i != cover), key=lambda info: info["bbox"][1])
        ra, rb = pymupdf.Rect(strips[0]["bbox"]), pymupdf.Rect(strips[1]["bbox"])
        inter = ra & rb
        assert inter.height > 1.0

        def _record(rect: pymupdf.Rect) -> PastedLineRecord:
            return PastedLineRecord(
                output_page=1,
                line_index=1,
                orig_page=1,
                orig_system=1,
                local_system_index=0,
                global_system_index=0,
                bar_start=1,
                bar_end=1,
                scale=1.0,
                is_continuation=False,
                dest_rect_pt=(rect.x0, rect.y0, rect.x1, rect.y1),
                src_ya=0,
                src_yb=1,
                src_xa=0,
                src_xb=1,
                crop_shape=(80, 160),
                music_x_offset=0,
                foreign_mask=np.zeros((1, 1), dtype=bool),
                needs_bar_number=False,
                ink_stacked=True,
            )

        # The real check: it still rejects a page that hides more than 1% of the core ink.
        clearance = _verify_ink_stacked_pair(
            saved,
            saved[0],
            1,
            _record(ra),
            _record(rb),
            int(strips[0]["xref"]),
            int(strips[1]["xref"]),
            ra,
            rb,
            staff_space_px=8.0,
            px_per_pt_x=px,
            px_per_pt_y=px,
        )
        assert clearance >= 0.3
        pix_a = pymupdf.Pixmap(saved, int(strips[0]["xref"]))
        pix_b = pymupdf.Pixmap(saved, int(strips[1]["xref"]))
        ga = np.frombuffer(pix_a.samples, dtype=np.uint8).reshape(pix_a.height, pix_a.width)
        gb = np.frombuffer(pix_b.samples, dtype=np.uint8).reshape(pix_b.height, pix_b.width)
        rendered = saved[0].get_pixmap(clip=inter, colorspace=pymupdf.csGRAY, alpha=False)
        rend = np.frombuffer(rendered.samples, dtype=np.uint8).reshape(rendered.height, rendered.width)

        def _sample(gray: np.ndarray, rect: pymupdf.Rect) -> np.ndarray:
            xs = (np.arange(rend.shape[1]) + 0.5) / rend.shape[1] * inter.width + inter.x0
            ys = (np.arange(rend.shape[0]) + 0.5) / rend.shape[0] * inter.height + inter.y0
            fx = np.floor((xs - rect.x0) / max(rect.width, 1e-6) * gray.shape[1]).astype(int)
            fy = np.floor((ys - rect.y0) / max(rect.height, 1e-6) * gray.shape[0]).astype(int)
            return gray[np.ix_(np.clip(fy, 0, gray.shape[0] - 1), np.clip(fx, 0, gray.shape[1] - 1))]

        sa, sb = _sample(ga, ra), _sample(gb, rb)
        hh, ww = min(rend.shape[0], sa.shape[0], sb.shape[0]), min(rend.shape[1], sa.shape[1], sb.shape[1])
        ink_a = sa[:hh, :ww] < 96
        ink_b = sb[:hh, :ww] < 96
        assert int(ink_a.sum()) >= 20 and int(ink_b.sum()) >= 20
        core = ink_a | ink_b
        near = cv2.erode(np.ascontiguousarray(rend[:hh, :ww]), np.ones((3, 3), np.uint8))
        assert float((near[core] < 200).mean()) == 1.0

    check_src = (
        Path(__file__).resolve().parent.parent / "src" / "pageturner" / "integrity.py"
    ).read_text(encoding="utf-8")
    assert "if visible < 0.99:" in check_src


def test_ink_outline_keeps_a_sideways_margin() -> None:
    ink = np.zeros((10, 9), bool)
    ink[2:5, 4] = True
    top, bot = ink_outline(ink, pad_px=1)
    assert list(top[3:6]) == [2, 2, 2] and list(bot[3:6]) == [4, 4, 4]
    assert top[0] > 1e6 and bot[8] < -1e6  # no ink: never constrains stacking
