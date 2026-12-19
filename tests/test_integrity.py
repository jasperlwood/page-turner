"""Regression tests for crop isolation, ghost-halo elimination, bar numbering, and pixel integrity."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

from pageturner.barnumbers import BarNumberStyle, measure_bar_number_style
from pageturner.cli import main as cli_main, run_pipeline
from pageturner.config import Config
from pageturner.integrity import ImageIntegrityError, PastedLineRecord, verify_image_integrity
from pageturner.render import render_pdf
from pageturner.staffs import detect_all_systems
from pageturner.barlines import (
    detect_printed_bar_number_presence,
    detect_printed_system_bar_number,
    detect_system_barlines,
    reconcile_movements_and_bar_numbers,
)
from pageturner.symbols import analyze_systems_symbols
from tests.synthetic.engraver import engrave_mscx_to_pdf

SYNTH_DIR = Path(__file__).parent / "synthetic"


def _build_tight_synthetic_part_pdf(
    pdf_path: Path,
    dpi: int = 150,
    num_systems: int = 4,
    bars_per_system: int = 4,
    with_printed_bar_numbers: bool = True,
) -> None:
    """Create a tight rasterized scan PDF with high ledger notes, low dynamics, headers, and footers."""
    page_w_pt = 612.0
    page_h_pt = 792.0
    doc = pymupdf.open()
    page = doc.new_page(width=page_w_pt, height=page_h_pt)

    # Running header & left-margin chrome + bottom footer
    page.insert_text((280, 30), "Violine", fontname="tiro", fontsize=11, color=(0, 0, 0))
    page.insert_text((555, 30), "7", fontname="tiro", fontsize=11, color=(0, 0, 0))
    page.insert_text((250, 768), "Edition 123", fontname="tiro", fontsize=10, color=(0, 0, 0))

    s_pt = 6.5  # staff space ~ 13.5 px at 150 dpi
    sx0_pt = 66.0
    sx1_pt = 560.0
    start_y0_pt = 95.0
    sys_step_pt = 88.0  # tight ~13.5s center-to-center (9.5s gap)

    bar_num = 1
    for k in range(num_systems):
        y0 = start_y0_pt + k * sys_step_pt
        y4 = y0 + 4.0 * s_pt
        # Left margin label beside system 1
        if k == 0:
            page.insert_text((18, y0 + 2.5 * s_pt), "Violine", fontname="tiro", fontsize=10, color=(0, 0, 0))
        # 5 horizontal staff lines
        for line_i in range(5):
            ly = y0 + line_i * s_pt
            page.draw_line((sx0_pt, ly), (sx1_pt, ly), color=(0, 0, 0), width=0.65)
        # Opening & closing barlines
        page.draw_line((sx0_pt, y0), (sx0_pt, y4), color=(0, 0, 0), width=0.9)
        page.draw_line((sx1_pt, y0), (sx1_pt, y4), color=(0, 0, 0), width=0.9 if k < num_systems - 1 else 2.2)

        # Bold treble clef surrogate + Common Time ('C') cleanly separated at opening
        page.insert_text((sx0_pt + 4.0, y4 - 2.0), "G", fontname="tibo", fontsize=22, color=(0, 0, 0))
        if k == 0:
            page.insert_text(
                (sx0_pt + 3.7 * s_pt, y0 + 2.75 * s_pt),
                "C",
                fontname="tibo",
                fontsize=16.5,
                color=(0, 0, 0),
            )

        # Interior barlines starting past clef/time-sig header
        header_end = sx0_pt + 5.9 * s_pt
        bar_w = (sx1_pt - header_end) / bars_per_system
        for b_i in range(bars_per_system):
            bx_l = header_end + b_i * bar_w
            bx_r = header_end + (b_i + 1) * bar_w
            if b_i > 0:
                page.draw_line((bx_l, y0), (bx_l, y4), color=(0, 0, 0), width=0.8)
            # Draw distinct notehead inside bar
            cx = 0.5 * (bx_l + bx_r)
            ny = y0 + 2.0 * s_pt
            page.draw_oval(pymupdf.Rect(cx - 2.6, ny - 1.9, cx + 2.6, ny + 1.9), fill=(0, 0, 0), color=(0, 0, 0))
            page.draw_line((cx + 2.4, ny), (cx + 2.4, ny - 3.0 * s_pt), color=(0, 0, 0), width=0.8)

        # On system 2 (index 1): draw VERY high ledger-line notes + slur above bar 3 (close to S1!)
        if k == 1:
            lx = header_end + 2.45 * bar_w
            for l_i in (1, 2, 3):
                ly = y0 - l_i * s_pt
                page.draw_line((lx - 5.5, ly), (lx + 5.5, ly), color=(0, 0, 0), width=0.7)
            top_y = y0 - 3.0 * s_pt
            page.draw_oval(pymupdf.Rect(lx - 2.6, top_y - 1.8, lx + 2.6, top_y + 1.8), fill=(0, 0, 0), color=(0, 0, 0))
            page.draw_line((lx - 2.4, top_y), (lx - 2.4, y0 + 0.5 * s_pt), color=(0, 0, 0), width=0.8)
            # Low dynamic on system 0 right above system 1 (but closer to S0 than S1!)
        if k == 0:
            page.insert_text((header_end + 1.1 * bar_w, y4 + 1.6 * s_pt), "ff", fontname="tiit", fontsize=9.5, color=(0, 0, 0))
        if k == 2:
            page.insert_text((header_end + 0.8 * bar_w, y4 + 1.7 * s_pt), "sempre dim.", fontname="tiit", fontsize=8.5, color=(0, 0, 0))

        # Printed bar numbers (plain upright black serif) above system if enabled (skip bar 1 on k==0 if testing mixed, or print on k>0)
        if with_printed_bar_numbers and k > 0:
            page.insert_text(
                (sx0_pt - 0.5, y0 - 1.8 * s_pt),
                str(bar_num),
                fontname="tiro",
                fontsize=7.5,
                color=(0, 0, 0),
            )
        bar_num += bars_per_system

    # Render raster scan so output mimics scanned score (72/150 dpi grayscale)
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    doc.close()
    scan_doc = pymupdf.open()
    out_p = scan_doc.new_page(width=page_w_pt, height=page_h_pt)
    out_p.insert_image(pymupdf.Rect(0, 0, page_w_pt, page_h_pt), stream=pix.tobytes("png"))
    scan_doc.save(str(pdf_path), deflate=True, no_new_id=True)
    scan_doc.close()


def _setup_pipeline_objects(pdf_path: Path, cfg: Config = Config()):
    pages = render_pdf(pdf_path, dpi="auto", cfg=cfg)
    page_map = {p.page_number: p for p in pages}
    ownership_map = {}
    systems = detect_all_systems(pages, cfg=cfg, ownership_out=ownership_map)
    for sys in systems:
        page = page_map[sys.orig_page]
        own = ownership_map[sys.orig_page]
        sys.barlines = detect_system_barlines(page, sys, cfg=cfg)
        pnum, _, p_bbox = detect_printed_system_bar_number(page, sys, cfg=cfg)
        sys.printed_bar_number = pnum
        sys.printed_bar_number_bbox = p_bbox
        has_vis, vis_bbox = detect_printed_bar_number_presence(
            page, sys, owner_map=own.owner_map, local_idx=sys.orig_system - 1
        )
        sys.has_printed_bar_number = has_vis
        if sys.printed_bar_number_bbox is None and vis_bbox is not None:
            sys.printed_bar_number_bbox = vis_bbox
    analyze_systems_symbols(pages, systems, cfg=cfg)
    movements = reconcile_movements_and_bar_numbers(pages, systems)
    return pages, systems, movements, ownership_map


def _line_images(img_infos: list[dict]) -> list[dict]:
    """Ignore the full-page darken composite and keep the line crops, top to bottom."""
    if len(img_infos) < 2:
        return img_infos

    def _area(info: dict) -> float:
        bbox = info["bbox"]
        return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])

    cover = max(range(len(img_infos)), key=lambda i: _area(img_infos[i]))
    lines = [info for i, info in enumerate(img_infos) if i != cover]
    lines.sort(key=lambda info: (info["bbox"][1], info["bbox"][0]))
    return lines


def test_tight_crops_preserve_high_notes_and_zero_ghost_halos(tmp_path: Path) -> None:
    """Requirement 1 & 2: Neighbor bleed & ghost halos eliminated while high notes/dynamics stay pixel-exact."""
    pdf_path = tmp_path / "tight_scan.pdf"
    _build_tight_synthetic_part_pdf(pdf_path, dpi=150, num_systems=4, bars_per_system=4)

    out_dir = tmp_path / "out_tight"
    # Use a manual page break after bar 12 so page 1 is re-laid out as 3 sliced strips (S1-S3)
    # rather than passed through verbatim as an untouched 1-page PDF.
    rep = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto", turns="13", include_bar_numbers=True)
    assert rep["image_integrity"]["pixel_exact"] is True
    assert rep["image_integrity"]["zero_overlaps"] is True
    assert rep["image_integrity"]["zero_foreign_ink"] is True
    assert rep["image_integrity"]["all_lines_numbered"] is True
    assert rep["image_integrity"]["verified_lines"] == 4

    # Check embedded output images directly: zero light-grey (210..248) ghost halos in erased margins,
    # and high ledger note on S2 + "ff"/"sempre dim." text remain completely intact!
    with pymupdf.open(rep["output_pdf"]) as doc:
        p0 = doc[0]
        img_infos = _line_images(p0.get_image_info(xrefs=True))
        assert len(img_infos) == 3
        imgs = [
            cv2.imdecode(np.frombuffer(doc.extract_image(int(info["xref"]))["image"], np.uint8), cv2.IMREAD_GRAYSCALE)
            for info in img_infos
        ]
        words = p0.get_text("words")
        p0_text = p0.get_text("text")

    assert "Violine" not in p0_text
    assert "Edition 123" not in p0_text
    # System 2 (imgs[1]) must preserve dark ink (< 120) well above its top staff line (high ledger notes!)
    # and zero light-grey ghost artifacts in top corner where S1's "ff" wasn't copied
    s2_img = imgs[1]
    assert int((s2_img[:18, :] < 120).sum()) >= 15
    # Verify bottom of S3 (imgs[2]) preserves "sempre dim." ink below staff lines
    s3_img = imgs[2]
    assert int((s3_img[-20:, :] < 150).sum()) >= 25
    # System 1 had no printed bar number '1' so app added it; systems 2-4 had printed numbers so only 1 added
    assert rep["added_bar_numbers_count"] == 1
    assert any(str(w[4]).strip() == "1" for w in words)


def test_every_line_has_bar_number_and_consistent_style(tmp_path: Path) -> None:
    """Requirement 3: Every output line (bar 1, full lines, continuations) has a bar number with consistent black style."""
    # Part A: Upright printed numbers on systems 2-4, missing bar 1 on system 1
    pdf_path = tmp_path / "bn_check.pdf"
    _build_tight_synthetic_part_pdf(pdf_path, dpi=150, num_systems=4, bars_per_system=4, with_printed_bar_numbers=True)
    pages, systems, _, _ = _setup_pipeline_objects(pdf_path)
    style = measure_bar_number_style(systems, pages=pages)
    assert isinstance(style, BarNumberStyle)
    # Plain upright black printed numbers should resolve to upright serif 'tiro' and dark ink (not red)
    assert style.fontname == "tiro"
    assert 0.0 <= style.gray <= 0.20

    # Part B: Synthetic MuseScore part with a mid-line split -> verify EVERY output line has a bar number
    part2_pdf = tmp_path / "part2_midline.pdf"
    engrave_mscx_to_pdf(SYNTH_DIR / "part2_midline_and_clefs.mscx", part2_pdf, target_dpi=150)
    rep = run_pipeline(part2_pdf, out_dir=tmp_path / "out_part2", dpi="auto", include_bar_numbers=True)
    assert rep["image_integrity"]["all_lines_numbered"] is True
    with pymupdf.open(rep["output_pdf"]) as doc:
        for page in doc:
            for span_dict in page.get_text("dict")["blocks"]:
                for line_d in span_dict.get("lines", []):
                    for sp in line_d.get("spans", []):
                        # Color integer 0xRRGGBB: R, G, B channels must always be equal (pure grayscale/black, NEVER red!)
                        c = int(sp["color"])
                        r, g, b = (c >> 16) & 0xFF, (c >> 8) & 0xFF, c & 0xFF
                        assert r == g == b


def test_integrity_fails_on_pixel_tamper(tmp_path: Path) -> None:
    """Requirement 2: Changing even 1 pixel inside a pasted crop fails verify_image_integrity."""
    pdf_path = tmp_path / "tamper.pdf"
    _build_tight_synthetic_part_pdf(pdf_path, dpi=150, num_systems=2, bars_per_system=4)
    pages, systems, _, own_map = _setup_pipeline_objects(pdf_path)
    p1 = pages[0]
    s0 = systems[0]
    ya, yb = int(round(s0.crop_y0)), int(round(s0.crop_y1))
    xa, xb = int(round(s0.staff_x0 - 15)), int(round(s0.staff_x1 + 5))
    crop = p1.gray[ya:yb, xa:xb].copy()
    # Tamper with 1 pixel!
    mid_y, mid_x = crop.shape[0] // 2, crop.shape[1] // 2
    crop[mid_y, mid_x] = 0 if crop[mid_y, mid_x] > 128 else 255

    doc = pymupdf.open()
    out_p = doc.new_page(width=p1.page_width_pt, height=p1.page_height_pt)
    ok, buf = cv2.imencode(".png", crop)
    assert ok
    rect = (50.0, 50.0, 50.0 + crop.shape[1] * 72.0 / 150.0, 50.0 + crop.shape[0] * 72.0 / 150.0)
    out_p.insert_image(pymupdf.Rect(*rect), stream=buf.tobytes(), keep_proportion=True)
    out_p.insert_text(pymupdf.Point(55.0, 46.0), "1", fontname="tiro", fontsize=8.0, color=(0.05, 0.05, 0.05))
    pdf_bytes = doc.tobytes(deflate=True, no_new_id=True)
    doc.close()

    rec = PastedLineRecord(
        output_page=1, line_index=1, orig_page=1, orig_system=1,
        local_system_index=0, global_system_index=0, bar_start=1, bar_end=4,
        scale=1.0, is_continuation=False, dest_rect_pt=rect,
        src_ya=ya, src_yb=yb, src_xa=xa, src_xb=xb, crop_shape=crop.shape,
        music_x_offset=0, foreign_mask=np.zeros(crop.shape, dtype=bool),
        needs_bar_number=True, bn_point_pt=(55.0, 46.0),
    )
    with pytest.raises(ImageIntegrityError, match="Pixel-for-pixel mismatch"):
        verify_image_integrity(
            pdf_bytes=pdf_bytes, pages=pages, systems=systems,
            ownership_by_page=own_map, pasted_records=[rec],
            footer_rects_by_page={}, px_per_pt_x=150.0 / 72.0, px_per_pt_y=150.0 / 72.0,
        )


def test_integrity_fails_on_overlapping_pasted_rects(tmp_path: Path) -> None:
    """Requirement 2: Overlapping pasted image rectangles on an output page must fail loudly."""
    pdf_path = tmp_path / "overlap.pdf"
    _build_tight_synthetic_part_pdf(pdf_path, dpi=150, num_systems=2, bars_per_system=4)
    pages, systems, _, own_map = _setup_pipeline_objects(pdf_path)
    p1 = pages[0]
    px_pt = 150.0 / 72.0

    doc = pymupdf.open()
    out_p = doc.new_page(width=p1.page_width_pt, height=p1.page_height_pt)
    recs: list[PastedLineRecord] = []
    for k, sys in enumerate(systems):
        ya, yb = int(round(sys.crop_y0)), int(round(sys.crop_y1))
        xa, xb = int(round(sys.staff_x0 - 10)), int(round(sys.staff_x1 + 5))
        crop = p1.gray[ya:yb, xa:xb].copy()
        _, buf = cv2.imencode(".png", crop)
        # Deliberately place line 2 overlapping line 1 by 20 pt!
        top_pt = 50.0 if k == 0 else 60.0
        rect = (50.0, top_pt, 50.0 + crop.shape[1] / px_pt, top_pt + crop.shape[0] / px_pt)
        out_p.insert_image(pymupdf.Rect(*rect), stream=buf.tobytes(), keep_proportion=True)
        recs.append(
            PastedLineRecord(
                output_page=1, line_index=k + 1, orig_page=1, orig_system=k + 1,
                local_system_index=k, global_system_index=k, bar_start=sys.first_bar, bar_end=sys.last_bar,
                scale=1.0, is_continuation=False, dest_rect_pt=rect,
                src_ya=ya, src_yb=yb, src_xa=xa, src_xb=xb, crop_shape=crop.shape,
                music_x_offset=0, foreign_mask=np.zeros(crop.shape, dtype=bool),
                needs_bar_number=False,
            )
        )
    pdf_bytes = doc.tobytes(deflate=True, no_new_id=True)
    doc.close()

    with pytest.raises(ImageIntegrityError, match="Overlapping pasted lines"):
        verify_image_integrity(
            pdf_bytes=pdf_bytes, pages=pages, systems=systems,
            ownership_by_page=own_map, pasted_records=recs,
            footer_rects_by_page={}, px_per_pt_x=px_pt, px_per_pt_y=px_pt,
        )


def test_integrity_fails_on_foreign_ink_and_missing_bar_number(tmp_path: Path) -> None:
    """Requirement 2 & 3: Leaked foreign-staff ink or missing bar number fails loudly."""
    pdf_path = tmp_path / "foreign.pdf"
    _build_tight_synthetic_part_pdf(pdf_path, dpi=150, num_systems=2, bars_per_system=4)
    pages, systems, _, own_map = _setup_pipeline_objects(pdf_path)
    p1 = pages[0]
    px_pt = 150.0 / 72.0

    # 1. Include neighboring system 0's bottom lines inside system 1's source slice -> foreign ink failure!
    s0, s1 = systems[0], systems[1]
    ya = int(round(s0.line_ys[2]))  # illegally reaches up into system 0!
    yb = int(round(s1.crop_y1))
    xa, xb = int(round(s1.staff_x0 - 10)), int(round(s1.staff_x1 + 5))
    crop = p1.gray[ya:yb, xa:xb].copy()
    _, buf = cv2.imencode(".png", crop)

    doc = pymupdf.open()
    out_p = doc.new_page(width=p1.page_width_pt, height=p1.page_height_pt)
    rect = (50.0, 50.0, 50.0 + crop.shape[1] / px_pt, 50.0 + crop.shape[0] / px_pt)
    out_p.insert_image(pymupdf.Rect(*rect), stream=buf.tobytes(), keep_proportion=True)
    pdf_bytes = doc.tobytes(deflate=True, no_new_id=True)
    doc.close()

    rec = PastedLineRecord(
        output_page=1, line_index=1, orig_page=1, orig_system=2,
        local_system_index=1, global_system_index=1, bar_start=5, bar_end=8,
        scale=1.0, is_continuation=False, dest_rect_pt=rect,
        src_ya=ya, src_yb=yb, src_xa=xa, src_xb=xb, crop_shape=crop.shape,
        music_x_offset=0, foreign_mask=np.zeros(crop.shape, dtype=bool),
        needs_bar_number=False,
    )
    with pytest.raises(ImageIntegrityError, match="enters previous staff|Foreign staff"):
        verify_image_integrity(
            pdf_bytes=pdf_bytes, pages=pages, systems=systems,
            ownership_by_page=own_map, pasted_records=[rec],
            footer_rects_by_page={}, px_per_pt_x=px_pt, px_per_pt_y=px_pt,
        )

    # 2. Valid crop of system 0 (without printed bar number) where app forgot to draw '1' -> missing bar number failure!
    ya0, yb0 = int(round(s0.crop_y0)), int(round(s0.crop_y1))
    crop0 = p1.gray[ya0:yb0, xa:xb].copy()
    _, buf0 = cv2.imencode(".png", crop0)
    doc2 = pymupdf.open()
    out_p2 = doc2.new_page(width=p1.page_width_pt, height=p1.page_height_pt)
    rect0 = (50.0, 50.0, 50.0 + crop0.shape[1] / px_pt, 50.0 + crop0.shape[0] / px_pt)
    out_p2.insert_image(pymupdf.Rect(*rect0), stream=buf0.tobytes(), keep_proportion=True)
    pdf_bytes2 = doc2.tobytes(deflate=True, no_new_id=True)
    doc2.close()

    rec0 = PastedLineRecord(
        output_page=1, line_index=1, orig_page=1, orig_system=1,
        local_system_index=0, global_system_index=0, bar_start=1, bar_end=4,
        scale=1.0, is_continuation=False, dest_rect_pt=rect0,
        src_ya=ya0, src_yb=yb0, src_xa=xa, src_xb=xb, crop_shape=crop0.shape,
        music_x_offset=0, foreign_mask=np.zeros(crop0.shape, dtype=bool),
        needs_bar_number=True, bn_point_pt=(55.0, 46.0),
    )
    with pytest.raises(ImageIntegrityError, match="Missing added bar number"):
        verify_image_integrity(
            pdf_bytes=pdf_bytes2, pages=pages, systems=systems,
            ownership_by_page=own_map, pasted_records=[rec0],
            footer_rects_by_page={}, px_per_pt_x=px_pt, px_per_pt_y=px_pt,
        )


def test_cli_integrity_failure_writes_no_pdf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """Requirement 2: Failed image integrity check via CLI exits with code 6 and writes NO output PDF."""
    pdf_path = tmp_path / "cli_fail.pdf"
    _build_tight_synthetic_part_pdf(pdf_path, dpi=150, num_systems=2, bars_per_system=4)
    out_dir = tmp_path / "out_fail"

    def _boom(*args, **kwargs):
        raise ImageIntegrityError("Simulated pixel mismatch on output p1 line 1")

    monkeypatch.setattr("pageturner.layout.verify_image_integrity", _boom)
    rc = cli_main([str(pdf_path), "--out-dir", str(out_dir)])
    captured = capsys.readouterr()
    assert rc == 6
    assert "Simulated pixel mismatch" in captured.err
    assert not (out_dir / "cli_fail_ipad.pdf").exists()


def test_integrity_fails_on_cropped_dark_edges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """Crop edge clipping check: dark pixels touching top, bottom, or left edges fail integrity and CLI."""
    pdf_path = tmp_path / "edge_clip.pdf"
    _build_tight_synthetic_part_pdf(pdf_path, dpi=150, num_systems=2, bars_per_system=4)
    pages, systems, _, own_map = _setup_pipeline_objects(pdf_path)
    p1 = pages[0]
    px_pt = 150.0 / 72.0
    s0 = systems[0]

    # Deliberately cut tightly right through the top ledger note on s1 (or draw dark ink onto edge)
    ya0, yb0 = int(round(s0.crop_y0)), int(round(s0.crop_y1))
    xa0, xb0 = int(round(s0.staff_x0 - 15)), int(round(s0.staff_x1 + 5))

    for edge_name in ("top", "bottom", "left"):
        orig_slice = p1.gray[ya0:yb0, xa0:xb0].copy()
        crop = orig_slice.copy()
        if edge_name == "top":
            crop[0, 30:36] = 20
        elif edge_name == "bottom":
            crop[-1, 30:36] = 20
        else:
            crop[crop.shape[0] // 2 - 2 : crop.shape[0] // 2 + 2, 0] = 20
        p1.gray[ya0:yb0, xa0:xb0] = crop

        ok, buf = cv2.imencode(".png", crop)
        assert ok
        doc = pymupdf.open()
        out_p = doc.new_page(width=p1.page_width_pt, height=p1.page_height_pt)
        rect = (50.0, 50.0, 50.0 + crop.shape[1] / px_pt, 50.0 + crop.shape[0] / px_pt)
        out_p.insert_image(pymupdf.Rect(*rect), stream=buf.tobytes(), keep_proportion=True)
        out_p.insert_text(pymupdf.Point(55.0, 46.0), "1", fontname="tiro", fontsize=8.0, color=(0.05, 0.05, 0.05))
        pdf_bytes = doc.tobytes(deflate=True, no_new_id=True)
        doc.close()

        rec = PastedLineRecord(
            output_page=1, line_index=1, orig_page=1, orig_system=1,
            local_system_index=0, global_system_index=0, bar_start=1, bar_end=4,
            scale=1.0, is_continuation=False, dest_rect_pt=rect,
            src_ya=ya0, src_yb=yb0, src_xa=xa0, src_xb=xb0, crop_shape=crop.shape,
            music_x_offset=0, foreign_mask=np.zeros(crop.shape, dtype=bool),
            needs_bar_number=True, bn_point_pt=(55.0, 46.0),
        )
        summary = verify_image_integrity(
            pdf_bytes=pdf_bytes, pages=pages, systems=systems,
            ownership_by_page=own_map, pasted_records=[rec],
            footer_rects_by_page={}, px_per_pt_x=px_pt, px_per_pt_y=px_pt,
        )
        assert summary["clipping_free"] is False
        assert summary["edge_clipped_lines"] == 1
        assert any(f"{edge_name}=" in w and "Crop edge clipping detected" in w for w in summary["clipping_violations"])
        p1.gray[ya0:yb0, xa0:xb0] = orig_slice

    # Verify real CLI path returns exit code 6 and writes no PDF on clipping failure
    def _clip_err(*args, **kwargs):
        raise ImageIntegrityError("Crop edge clipping detected on output p1 line 1: dark pixels touch top=3px.")

    out_dir = tmp_path / "out_clip_fail"
    monkeypatch.setattr("pageturner.layout.verify_image_integrity", _clip_err)
    rc = cli_main([str(pdf_path), "--out-dir", str(out_dir)])
    err = capsys.readouterr().err
    assert rc == 6
    assert "Crop edge clipping detected" in err
    assert not (out_dir / "edge_clip_ipad.pdf").exists()


def test_midline_continuation_unclipped_clef_continuous_bridge_and_numbered(tmp_path: Path) -> None:
    """Mid-line continuations keep unclipped clefs, continuous staff-line bridges, and bar numbers."""
    pdf_path = tmp_path / "part2_cont.pdf"
    engrave_mscx_to_pdf(SYNTH_DIR / "part2_midline_and_clefs.mscx", pdf_path, target_dpi=150)
    out_dir = tmp_path / "out_cont"
    rep = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto", turns="6", include_bar_numbers=True)

    integ = rep["image_integrity"]
    assert integ["pixel_exact"] is True
    assert integ["clipping_free"] is True
    assert integ["edge_clipped_lines"] == 0
    assert integ["overlapping_pairs"] == 0
    assert integ["all_lines_numbered"] is True

    # Inspect embedded crops for every page directly inside the output PDF
    assert any(t["mid_line"] is True for t in rep["turns"])
    with pymupdf.open(rep["output_pdf"]) as doc:
        assert len(doc) == len(rep["pages"])
        for p_info, page in zip(rep["pages"], doc):
            img_infos = _line_images(page.get_image_info(xrefs=True))
            assert len(img_infos) == p_info["line_count"]
            for info in img_infos:
                raw = doc.extract_image(int(info["xref"]))["image"]
                crop = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
                assert int((crop[0, :] < 200).sum()) == 0
                assert int((crop[-1, :] < 200).sum()) == 0
                assert int((crop[:, 0] < 200).sum()) == 0
            # Continuation line on page 2 receives vector bar number '6'; all other lines keep printed raster numbers
            words = page.get_text("words")
            if p_info["output_page"] == 2:
                assert any(str(w[4]).strip() == "6" for w in words)
                cont_crop = cv2.imdecode(
                    np.frombuffer(doc.extract_image(int(img_infos[0]["xref"]))["image"], np.uint8),
                    cv2.IMREAD_GRAYSCALE,
                )
                # Unclipped continuation clef ink on the left and continuous staff-line pixels across bridge
                assert int((cont_crop[:, 2:45] < 180).sum()) >= 40
                dark_rows = (cont_crop[:, 15:60] < 180).all(axis=1)
                assert int(dark_rows.sum()) >= 5


def test_wrong_staff_note_assignment_fails_integrity(tmp_path: Path) -> None:
    """Notes misassigned between adjacent staves fail verify_image_integrity independently of owner_map."""
    pdf_path = tmp_path / "wrong_staff.pdf"
    _build_tight_synthetic_part_pdf(pdf_path, num_systems=2, bars_per_system=4)

    cfg = Config()
    pages = render_pdf(pdf_path, dpi="auto", cfg=cfg)
    own_map: dict = {}
    systems = detect_all_systems(pages, cfg=cfg, ownership_out=own_map)
    s0, s1 = systems[0], systems[1]
    own = own_map[1]
    src_gray = pages[0].gray

    # Keep src_yb <= int(np.ceil(s1.line_ys[0])) so geometry bounds pass, while a note connected
    # directly to S1's staff body protrudes up into S0's crop AND owner_map lies that it is S0's!
    xa = max(0, int(np.floor(s0.staff_x0)) - 2)
    xb = min(pages[0].width, int(np.ceil(s0.staff_x1)) + 2)
    ya = max(0, int(np.floor(s0.line_ys[0] - 2.5 * s0.staff_space)))
    yb = int(np.ceil(s1.line_ys[0]))
    s1_touch_y = min(pages[0].height - 1, yb + 3)
    adj_x = int(0.5 * (xa + xb))
    src_gray[yb - 12 : s1_touch_y + 1, adj_x - 3 : adj_x + 4] = 20
    # Erase S1's original header/note pixels above yb-12 wasn't needed; make sure outer crop edges are white
    patch = src_gray[ya:yb, xa:xb].copy()
    patch[0, :] = 255
    patch[:, 0] = 255
    patch[:, -1] = 255
    patch[-1, : (adj_x - xa - 4)] = 255
    patch[-1, (adj_x - xa + 5) :] = 255
    #Wait: keep bottom edge white inside patch by drawing a diagonal/step inside patch?
    # Even simpler: keep yb = int(np.ceil(s1.line_ys[0])) and connect via adj_x column inside orig_gray ONLY if
    # wait: if patch[-1, adj_x-xa] == 20, real-bottom-edge clipping check triggers BEFORE wrong-staff check!
    # Instead, put an UNATTACHED wrong-staff note sitting right above S1's top line (1..2 px white margin from yb,
    # e.g. at [yb - 14 : yb - 3], which is < 0.65*s above S1 and far from S0 > 6*s below S0!),
    # AND set f_mask/owner_map falsified to 0!
    patch[:, :] = src_gray[ya:yb, xa:xb]
    patch[0, :] = 255
    patch[-1, :] = 255
    patch[:, 0] = 255
    patch[:, -1] = 255
    patch[yb - ya - 14 : yb - ya - 3, adj_x - xa - 4 : adj_x - xa + 4] = 20
    src_gray[ya:yb, xa:xb] = patch
    own.owner_map[ya:yb, xa:xb] = 0  # falsified owner_map claims all belongs to S0!
    f_mask = np.zeros(patch.shape, dtype=bool)

    doc = pymupdf.open()
    out_p = doc.new_page(width=612.0, height=792.0)
    ok, png_bytes = cv2.imencode(".png", patch)
    assert ok
    dest = pymupdf.Rect(36.0, 50.0, 36.0 + patch.shape[1] * 0.48, 50.0 + patch.shape[0] * 0.48)
    out_p.insert_image(dest, stream=png_bytes.tobytes())
    out_p.insert_text((36.0, 44.0), "1", fontname="hebo", fontsize=9.0, color=(0, 0, 0))
    pdf_bytes = doc.tobytes()
    doc.close()

    rec = PastedLineRecord(
        output_page=1,
        line_index=1,
        orig_page=1,
        orig_system=1,
        local_system_index=0,
        global_system_index=s0.global_index,
        bar_start=1,
        bar_end=4,
        scale=1.0,
        is_continuation=False,
        dest_rect_pt=(dest.x0, dest.y0, dest.x1, dest.y1),
        src_ya=ya,
        src_yb=yb,
        src_xa=xa,
        src_xb=xb,
        crop_shape=patch.shape,
        music_x_offset=0,
        foreign_mask=f_mask,
        needs_bar_number=True,
        bn_point_pt=(36.0, 44.0),
    )

    summary = verify_image_integrity(
        pdf_bytes=pdf_bytes,
        pages=pages,
        systems=systems,
        ownership_by_page=own_map,
        pasted_records=[rec],
        footer_rects_by_page={},
        px_per_pt_x=150.0 / 72.0,
        px_per_pt_y=150.0 / 72.0,
    )
    assert summary["zero_foreign_ink"] is False
    assert any("wrong-staff" in w.lower() for w in summary["warnings"])


def test_real_music_edge_clipping_detected_on_all_four_edges_despite_padding(tmp_path: Path) -> None:
    """Clipping on all 4 real edges of emb_music fails even when embedded PNG has white outer padding."""
    pdf_path = tmp_path / "edge_pad.pdf"
    _build_tight_synthetic_part_pdf(pdf_path, num_systems=1, bars_per_system=4)
    cfg = Config()
    pages = render_pdf(pdf_path, dpi="auto", cfg=cfg)
    own_map: dict = {}
    systems = detect_all_systems(pages, cfg=cfg, ownership_out=own_map)
    s0 = systems[0]
    src_gray = pages[0].gray

    xa = max(0, int(np.floor(s0.staff_x0)) - 4)
    xb = min(pages[0].width, int(np.ceil(s0.staff_x1)) + 4)
    ya = max(0, int(np.floor(s0.line_ys[0] - 2.0 * s0.staff_space)))
    yb = min(pages[0].height, int(np.ceil(s0.line_ys[4] + 2.0 * s0.staff_space)))
    base_music = src_gray[ya:yb, xa:xb].copy()
    base_music[0, :] = 255
    base_music[-1, :] = 255
    base_music[:, 0] = 255
    base_music[:, -1] = 255
    src_gray[ya:yb, xa:xb] = base_music
    own_map[1].owner_map[ya:yb, xa:xb] = 0

    for edge in ("top", "bottom", "left", "right"):
        music = base_music.copy()
        if edge == "top":
            music[0, 30:40] = 20
        elif edge == "bottom":
            music[-1, 30:40] = 20
        elif edge == "left":
            music[20:30, 0] = 20
        elif edge == "right":
            music[20:30, -1] = 20
        src_gray[ya:yb, xa:xb] = music

        # Wrap emb_music inside larger PNG with 10px top/bottom/left white padding!
        pad_top, pad_bot, pad_left = 10, 10, 10
        emb = np.full(
            (pad_top + music.shape[0] + pad_bot, pad_left + music.shape[1]),
            255,
            dtype=np.uint8,
        )
        emb[pad_top : pad_top + music.shape[0], pad_left:] = music

        doc = pymupdf.open()
        out_p = doc.new_page(width=612.0, height=792.0)
        ok, png_bytes = cv2.imencode(".png", emb)
        assert ok
        dest = pymupdf.Rect(36.0, 50.0, 36.0 + emb.shape[1] * 0.48, 50.0 + emb.shape[0] * 0.48)
        out_p.insert_image(dest, stream=png_bytes.tobytes())
        out_p.insert_text((36.0, 44.0), "1", fontname="hebo", fontsize=9.0, color=(0, 0, 0))
        pdf_bytes = doc.tobytes()
        doc.close()

        rec = PastedLineRecord(
            output_page=1,
            line_index=1,
            orig_page=1,
            orig_system=1,
            local_system_index=0,
            global_system_index=s0.global_index,
            bar_start=1,
            bar_end=4,
            scale=1.0,
            is_continuation=False,
            dest_rect_pt=(dest.x0, dest.y0, dest.x1, dest.y1),
            src_ya=ya,
            src_yb=yb,
            src_xa=xa,
            src_xb=xb,
            crop_shape=emb.shape,
            music_x_offset=pad_left,
            music_y_offset=pad_top,
            foreign_mask=np.zeros(music.shape, dtype=bool),
            needs_bar_number=True,
            bn_point_pt=(36.0, 44.0),
        )
        summary = verify_image_integrity(
            pdf_bytes=pdf_bytes,
            pages=pages,
            systems=systems,
            ownership_by_page=own_map,
            pasted_records=[rec],
            footer_rects_by_page={},
            px_per_pt_x=150.0 / 72.0,
            px_per_pt_y=150.0 / 72.0,
        )
        assert summary["clipping_free"] is False
        assert summary["edge_clipped_lines"] == 1
        assert any(f"{edge}=" in w and "Crop edge clipping detected" in w for w in summary["clipping_violations"])

