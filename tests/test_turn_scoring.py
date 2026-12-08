"""Tests for Combined Fix List turn scoring rules (rests across barlines, pickups, slurs, hard-turn handling)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pymupdf
import pytest

from pageturner.barlines import (
    detect_printed_bar_number_presence,
    detect_printed_system_bar_number,
    detect_system_barlines,
    reconcile_movements_and_bar_numbers,
)
from pageturner.cli import run_pipeline
from pageturner.config import Config
from pageturner.render import render_pdf
from pageturner.staffs import detect_all_systems
from pageturner.symbols import analyze_systems_symbols
from pageturner.turns import build_turn_candidates


def _render_vector_score_pdf(
    pdf_path: Path,
    system_specs: list[list[dict]],
    *,
    dpi: int = 150,
    systems_per_page: int = 8,
    bars_per_system_bn: bool = True,
) -> None:
    """Render a crisp rasterized violin scan PDF from structured bar specifications."""
    page_w_pt = 612.0
    page_h_pt = 792.0
    s_pt = 6.2
    sx0_pt = 68.0
    sx1_pt = 556.0
    start_y0_pt = 90.0
    sys_step_pt = 82.0

    src_doc = pymupdf.open()
    bar_counter = 1
    for p_start in range(0, len(system_specs), systems_per_page):
        chunk = system_specs[p_start : p_start + systems_per_page]
        page = src_doc.new_page(width=page_w_pt, height=page_h_pt)
        page_idx = p_start // systems_per_page + 1
        page.insert_text((552, 28), str(page_idx + 1), fontname="tiro", fontsize=10, color=(0, 0, 0))

        for k, bars in enumerate(chunk):
            y0 = start_y0_pt + k * sys_step_pt
            y4 = y0 + 4.0 * s_pt
            for li in range(5):
                ly = y0 + li * s_pt
                page.draw_line((sx0_pt, ly), (sx1_pt, ly), color=(0, 0, 0), width=0.65)
            page.draw_line((sx0_pt, y0), (sx0_pt, y4), color=(0, 0, 0), width=0.9)
            is_final = (p_start + k) == len(system_specs) - 1
            page.draw_line((sx1_pt, y0), (sx1_pt, y4), color=(0, 0, 0), width=2.2 if is_final else 0.9)
            page.insert_text((sx0_pt + 3.0, y4 - 3.0), "G", fontname="tibo", fontsize=15, color=(0, 0, 0))

            if bars_per_system_bn and (p_start + k > 0):
                page.insert_text(
                    (sx0_pt - 1.0, y0 - 1.8 * s_pt),
                    str(bar_counter),
                    fontname="tiit",
                    fontsize=7.5,
                    color=(0, 0, 0),
                )

            hdr_end = sx0_pt + 4.0 * s_pt
            bar_w = (sx1_pt - hdr_end) / float(len(bars))
            for bi, spec in enumerate(bars):
                bx0 = hdr_end + bi * bar_w
                bx1 = bx0 + bar_w
                if bi > 0:
                    page.draw_line((bx0, y0), (bx0, y4), color=(0, 0, 0), width=0.8)

                kind = spec.get("kind", "busy")
                if kind == "busy":
                    # Four 16th-note stems connected across all 4 beats into the last beat
                    xs = [bx0 + bar_w * frac for frac in (0.16, 0.38, 0.62, 0.86)]
                    for idx_x, nx in enumerate(xs):
                        ny = y0 + (1.5 + 0.5 * (idx_x % 2)) * s_pt
                        page.draw_oval(
                            pymupdf.Rect(nx - 2.3, ny - 1.7, nx + 2.3, ny + 1.7),
                            fill=(0, 0, 0),
                            color=(0, 0, 0),
                        )
                        page.draw_line((nx + 2.1, ny), (nx + 2.1, ny - 2.6 * s_pt), color=(0, 0, 0), width=0.8)
                    beam_y = y0 + 1.5 * s_pt - 2.6 * s_pt
                    page.draw_line((xs[0] + 2.1, beam_y), (xs[-1] + 2.1, beam_y + 0.3 * s_pt), color=(0, 0, 0), width=2.2)
                elif kind == "trailing_rest":
                    # Note on beat 1 followed by a half/quarter rest at beats 3-4
                    nx = bx0 + 0.18 * bar_w
                    ny = y0 + 2.0 * s_pt
                    page.draw_oval(
                        pymupdf.Rect(nx - 2.4, ny - 1.7, nx + 2.4, ny + 1.7),
                        fill=(0, 0, 0),
                        color=(0, 0, 0),
                    )
                    page.draw_line((nx + 2.2, ny), (nx + 2.2, ny - 2.5 * s_pt), color=(0, 0, 0), width=0.8)
                    # Half-rest block on line 3 in trailing half
                    rx = bx0 + 0.64 * bar_w
                    page.draw_rect(
                        pymupdf.Rect(rx - 0.45 * s_pt, y0 + 1.52 * s_pt, rx + 0.45 * s_pt, y0 + 2.0 * s_pt),
                        fill=(0, 0, 0),
                        color=(0, 0, 0),
                    )
                elif kind == "leading_rest":
                    # Half-rest at start of measure + single note near beat 3-4
                    rx = bx0 + 0.24 * bar_w
                    page.draw_rect(
                        pymupdf.Rect(rx - 0.45 * s_pt, y0 + 1.52 * s_pt, rx + 0.45 * s_pt, y0 + 2.0 * s_pt),
                        fill=(0, 0, 0),
                        color=(0, 0, 0),
                    )
                    nx = bx0 + 0.80 * bar_w
                    ny = y0 + 2.0 * s_pt
                    page.draw_oval(
                        pymupdf.Rect(nx - 2.4, ny - 1.7, nx + 2.4, ny + 1.7),
                        fill=(0, 0, 0),
                        color=(0, 0, 0),
                    )
                    page.draw_line((nx + 2.2, ny), (nx + 2.2, ny - 2.5 * s_pt), color=(0, 0, 0), width=0.8)
                elif kind == "low_pickup":
                    # Beats 1-2 note inside staff + low ledger-line pickup at beat 4 below y4!
                    nx1 = bx0 + 0.20 * bar_w
                    ny1 = y0 + 2.5 * s_pt
                    page.draw_oval(
                        pymupdf.Rect(nx1 - 2.3, ny1 - 1.7, nx1 + 2.3, ny1 + 1.7),
                        fill=(0, 0, 0),
                        color=(0, 0, 0),
                    )
                    page.draw_line((nx1 + 2.1, ny1), (nx1 + 2.1, ny1 - 2.4 * s_pt), color=(0, 0, 0), width=0.8)
                    nx2 = bx0 + 0.87 * bar_w
                    ny2 = y4 + 1.15 * s_pt
                    page.draw_line((nx2 - 4.8, y4 + s_pt), (nx2 + 4.8, y4 + s_pt), color=(0, 0, 0), width=0.7)
                    page.draw_oval(
                        pymupdf.Rect(nx2 - 2.3, ny2 - 1.6, nx2 + 2.3, ny2 + 1.6),
                        fill=(0, 0, 0),
                        color=(0, 0, 0),
                    )
                    page.draw_line((nx2 + 2.1, ny2), (nx2 + 2.1, y0 + 1.8 * s_pt), color=(0, 0, 0), width=0.8)
                elif kind == "beat1_only":
                    nx = bx0 + 0.22 * bar_w
                    ny = y0 + 2.0 * s_pt
                    page.draw_oval(
                        pymupdf.Rect(nx - 2.4, ny - 1.7, nx + 2.4, ny + 1.7),
                        fill=(0, 0, 0),
                        color=(0, 0, 0),
                    )
                    page.draw_line((nx + 2.2, ny), (nx + 2.2, ny - 2.5 * s_pt), color=(0, 0, 0), width=0.8)

                if spec.get("slur_out"):
                    # Smooth bezier slur crossing right barline (bx1) just above y0
                    shape = page.new_shape()
                    p0 = pymupdf.Point(bx1 - 1.8 * s_pt, y0 - 0.55 * s_pt)
                    p1 = pymupdf.Point(bx1 - 0.6 * s_pt, y0 - 1.35 * s_pt)
                    p2 = pymupdf.Point(bx1 + 0.6 * s_pt, y0 - 1.35 * s_pt)
                    p3 = pymupdf.Point(bx1 + 1.8 * s_pt, y0 - 0.55 * s_pt)
                    shape.draw_bezier(p0, p1, p2, p3)
                    shape.finish(color=(0, 0, 0), width=1.15)
                    shape.commit()

                bar_counter += 1

    # Convert pages into raster scan PDF (same contract as scanned sheet music)
    scan_doc = pymupdf.open()
    for p in src_doc:
        pix = p.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        out_p = scan_doc.new_page(width=page_w_pt, height=page_h_pt)
        out_p.insert_image(pymupdf.Rect(0, 0, page_w_pt, page_h_pt), stream=pix.tobytes("png"))
    src_doc.close()
    scan_doc.save(str(pdf_path), deflate=True, no_new_id=True)
    scan_doc.close()


def _analyze_score(pdf_path: Path):
    cfg = Config()
    pages = render_pdf(pdf_path, dpi="auto", cfg=cfg)
    page_map = {p.page_number: p for p in pages}
    systems = detect_all_systems(pages, cfg=cfg)
    for sys in systems:
        p = page_map[sys.orig_page]
        sys.barlines = detect_system_barlines(p, sys, cfg=cfg)
        bn, _, bbox = detect_printed_system_bar_number(p, sys, cfg=cfg)
        sys.printed_bar_number = bn
        sys.printed_bar_number_bbox = bbox
        vis, vis_bb = detect_printed_bar_number_presence(p, sys)
        sys.has_printed_bar_number = vis
        if sys.printed_bar_number_bbox is None and vis_bb is not None:
            sys.printed_bar_number_bbox = vis_bb
    analyze_systems_symbols(pages, systems, cfg=cfg)
    movements = reconcile_movements_and_bar_numbers(pages, systems)
    return pages, systems, movements


def test_combined_rest_beats_later_pickup_and_slur_line_end(tmp_path: Path) -> None:
    """Combined rest across barline beats a later line-end with last-beat pickup and crossing slur."""
    # 12 systems, 4 bars/sys (48 bars):
    # - System 5 (bars 21..24): bar 24 has trailing rest (end of bar 24), System 6 bar 25 has leading rest (start of bar 25).
    # - System 6 (bars 25..28): bar 28 (end of line) has busy 16ths ending in beat 4 pickup; bars on System 6+ are busy.
    specs: list[list[dict]] = []
    for s_idx in range(12):
        row = [{"kind": "busy"} for _ in range(4)]
        if s_idx == 4:
            row[3] = {"kind": "trailing_rest"}  # bar 20 (mid-S5? No: s_idx 4 is bars 17..20)
        elif s_idx == 5:
            row[0] = {"kind": "leading_rest"}   # bar 21 starts with rest!
        specs.append(row)

    # Also test exact bar 20 vs bar 24/28 choices: put slur+pickup at bar 24 (end of S6) too
    specs[5][3] = {"kind": "busy", "slur_out": False}
    # Add interior slur-out on system 6 bar 22 so pickup+slur cannot tie
    specs[5][1] = {"kind": "busy", "slur_out": True}

    pdf_path = tmp_path / "combined_rest.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8)

    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_comb", dpi="auto")
    assert len(rep["turns"]) == 1
    turn = rep["turns"][0]
    # Must turn at bar 20 (combined trailing+leading rest across barline 20->21), NOT bar 24!
    assert turn["cut_after_bar"] == 20
    assert turn["combined_rest_beats"] >= 3.0
    assert turn["trailing_rest_beats"] >= 1.0
    assert turn["leading_rest_beats"] >= 1.0
    assert turn["runner_up"] is not None
    assert rep["image_integrity"]["clipping_free"] is True

    md_text = Path(rep["report_md"]).read_text(encoding="utf-8")
    assert "Combined Rest" in md_text
    assert "Runner-Up" in md_text


def test_pickup_penalty_including_low_ledger_notes(tmp_path: Path) -> None:
    """Notes in the last beat (including low notes below y4) trigger pickup penalty and zero trailing rest."""
    specs = [
        [
            {"kind": "trailing_rest"},   # bar 1: ends cleanly with half rest
            {"kind": "low_pickup"},      # bar 2: note below y4 in beat 4!
            {"kind": "busy"},            # bar 3: beamed notes into beat 4
            {"kind": "beat1_only"},      # bar 4: beat 1 note only
        ]
    ]
    pdf_path = tmp_path / "pickups.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8)

    _, systems, movements = _analyze_score(pdf_path)
    bars = systems[0].measures
    assert len(bars) == 4
    assert bars[0].has_pickup_in_last_beat is False
    assert bars[0].trailing_rest_beats >= 2.0
    assert bars[1].has_pickup_in_last_beat is True
    assert bars[1].trailing_rest_beats == 0.0
    assert bars[2].has_pickup_in_last_beat is True

    cands = build_turn_candidates(systems, movements, Config())
    cand_by_bar = {c.cut_after_bar: c for c in cands if c.cut_after_bar > 0}
    assert "pickup_last_beat" in cand_by_bar[2].flags
    assert "pickup_last_beat" in cand_by_bar[3].flags
    assert cand_by_bar[1].score > cand_by_bar[2].score + 150.0


def test_slur_crossing_barline_detection_and_penalty(tmp_path: Path) -> None:
    """Slurs or ties crossing an interior barline incur heavy penalty and flag slur_crossing."""
    specs = [
        [
            {"kind": "beat1_only", "slur_out": False},
            {"kind": "beat1_only", "slur_out": True},  # explicit slur across barline 2->3
            {"kind": "busy", "slur_out": False},
            {"kind": "busy", "slur_out": False},
        ]
    ]
    pdf_path = tmp_path / "slur_cross.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8)

    _, systems, movements = _analyze_score(pdf_path)
    bars = systems[0].measures
    assert len(bars) == 4
    assert bars[0].has_slur_crossing_barline is False
    assert bars[1].has_slur_crossing_barline is True

    cands = build_turn_candidates(systems, movements, Config())
    cand_by_bar = {c.cut_after_bar: c for c in cands if c.cut_after_bar > 0}
    assert "slur_crossing" in cand_by_bar[2].flags
    assert cand_by_bar[2].has_slur_crossing is True
    assert cand_by_bar[2].score < -150.0


def test_page_starting_with_rests_rewarded(tmp_path: Path) -> None:
    """A bar whose successor begins with rests is rewarded over one whose successor starts on beat 1."""
    specs = [
        [
            {"kind": "beat1_only"},      # bar 1 -> followed by leading_rest (bar 2)
            {"kind": "leading_rest"},    # bar 2 starts with half rest!
            {"kind": "beat1_only"},      # bar 3 -> followed by busy (bar 4)
            {"kind": "busy"},            # bar 4 starts right on beat 1
        ]
    ]
    pdf_path = tmp_path / "start_rests.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8)

    _, systems, movements = _analyze_score(pdf_path)
    bars = systems[0].measures
    assert len(bars) == 4
    assert bars[1].leading_rest_beats >= 2.0
    assert bars[3].leading_rest_beats == 0.0

    cands = build_turn_candidates(systems, movements, Config())
    cand_by_bar = {c.cut_after_bar: c for c in cands if c.cut_after_bar > 0}
    assert cand_by_bar[1].leading_rest_beats >= 2.0
    assert cand_by_bar[1].combined_rest_beats > cand_by_bar[3].combined_rest_beats
    assert cand_by_bar[1].score > cand_by_bar[3].score


def test_continuous_no_rest_never_shrinks_and_lists_needs_your_decision(tmp_path: Path) -> None:
    """Continuous no-rest pages keep 100% scale, output a PDF, and emit Needs Your Decision + 2 alternatives."""
    # 12 systems of continuous 16th-note bars (no rests anywhere): fits on 1 page ONLY if shrunk,
    # so auto mode must keep 100% scale (>= 2 pages) and report the hard turn under Needs Your Decision.
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(12)]
    pdf_path = tmp_path / "continuous_busy.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=6)

    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_cont", dpi="auto")
    assert Path(rep["output_pdf"]).is_file()
    assert len(rep["pages"]) >= 2
    assert all(p["scale"] == 1.0 for p in rep["pages"])
    assert any(t["is_hard_turn"] is True for t in rep["turns"])
    assert len(rep["needs_decision"]) >= 1
    first_dec = rep["needs_decision"][0]
    assert first_dec["why_chosen"]
    assert len(first_dec["alternatives"]) == 2
    assert all(a["fix_directive"].startswith("turn after ") for a in first_dec["alternatives"])

    md_text = Path(rep["report_md"]).read_text(encoding="utf-8")
    assert "## Needs Your Decision" in md_text
    assert "chosen because:" in md_text
    assert "turn after " in md_text
