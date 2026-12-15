"""Tests for Combined Fix List turn scoring rules (rests across barlines, pickups, slurs, hard-turn handling)."""

from __future__ import annotations

import json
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
from pageturner.cli import main as cli_main, run_pipeline
from pageturner.config import Config
from pageturner.fixes import FixesError
from pageturner.models import LineSlice, PagePlan
from pageturner.render import render_pdf
from pageturner.staffs import detect_all_systems
from pageturner.symbols import TimeSignatureError, analyze_systems_symbols
from pageturner.tempo import quarter_bpm_to_beat_bpm, resolve_tempo_from_words
from pageturner.turns import (
    MinimumLinesPerPageError,
    TurnPlacementError,
    build_turn_candidates,
    grade_turn,
    plan_pages,
    verify_turns_inside_silence,
)


def _draw_cue_clef(page: pymupdf.Page, cx: float, y0: float, s_pt: float, clef: str) -> float:
    """Draw a vector bass or alto clef inside a cue bar and return width consumed."""
    y4 = y0 + 4.0 * s_pt
    if clef == "bass":
        # Stylized F-clef spanning y0..y0+3.1*s_pt + two dots in spaces 1 & 2
        shape = page.new_shape()
        shape.draw_oval(pymupdf.Rect(cx + 0.5, y0 + 0.35 * s_pt, cx + 0.72 * s_pt, y0 + 1.10 * s_pt))
        shape.finish(fill=(0, 0, 0), color=(0, 0, 0))
        shape.commit()
        arc = page.new_shape()
        arc.draw_bezier(
            pymupdf.Point(cx + 0.15 * s_pt, y0 + 0.75 * s_pt),
            pymupdf.Point(cx + 0.85 * s_pt, y0 - 0.15 * s_pt),
            pymupdf.Point(cx + 1.55 * s_pt, y0 + 0.65 * s_pt),
            pymupdf.Point(cx + 0.25 * s_pt, y0 + 3.05 * s_pt),
        )
        arc.finish(color=(0, 0, 0), width=1.6)
        arc.commit()
        for dy in (0.52 * s_pt, 1.50 * s_pt):
            page.draw_oval(
                pymupdf.Rect(cx + 1.65 * s_pt, y0 + dy - 0.18 * s_pt, cx + 2.02 * s_pt, y0 + dy + 0.18 * s_pt),
                fill=(0, 0, 0),
                color=(0, 0, 0),
            )
        return 2.4 * s_pt
    if clef == "alto":
        # Symmetric C-clef spanning y0..y4 with thick double left bar
        page.draw_line((cx + 0.25 * s_pt, y0), (cx + 0.25 * s_pt, y4), color=(0, 0, 0), width=1.8)
        page.draw_line((cx + 0.70 * s_pt, y0), (cx + 0.70 * s_pt, y4), color=(0, 0, 0), width=1.0)
        for sign in (-1.0, 1.0):
            y_mid = y0 + 2.0 * s_pt
            c = page.new_shape()
            c.draw_bezier(
                pymupdf.Point(cx + 0.82 * s_pt, y_mid),
                pymupdf.Point(cx + 1.65 * s_pt, y_mid + sign * 0.45 * s_pt),
                pymupdf.Point(cx + 1.65 * s_pt, y_mid + sign * 1.55 * s_pt),
                pymupdf.Point(cx + 0.90 * s_pt, y_mid + sign * 1.92 * s_pt),
            )
            c.finish(color=(0, 0, 0), width=1.45)
            c.commit()
        return 2.1 * s_pt
    return 0.0


def _draw_metronome_mark(page: pymupdf.Page, x: float, y_base: float, s_pt: float, bpm: int) -> None:
    """Draw a vector metronome mark `[quarter note] = <bpm>` cleanly above staff."""
    # Quarter notehead + stem (>= 0.85*s tall)
    ny = y_base - 0.28 * s_pt
    page.draw_oval(
        pymupdf.Rect(x, ny - 0.30 * s_pt, x + 0.72 * s_pt, ny + 0.24 * s_pt),
        fill=(0, 0, 0),
        color=(0, 0, 0),
    )
    page.draw_line(
        (x + 0.66 * s_pt, ny),
        (x + 0.66 * s_pt, ny - 1.65 * s_pt),
        color=(0, 0, 0),
        width=0.9,
    )
    # Isolated '=' sign (two thin sharp horizontal bars separated by >= 0.34*s)
    eq_x0 = x + 1.15 * s_pt
    eq_w = 0.85 * s_pt
    page.draw_rect(
        pymupdf.Rect(eq_x0, y_base - 0.72 * s_pt, eq_x0 + eq_w, y_base - 0.57 * s_pt),
        fill=(0, 0, 0),
        color=(0, 0, 0),
        width=0,
    )
    page.draw_rect(
        pymupdf.Rect(eq_x0, y_base - 0.25 * s_pt, eq_x0 + eq_w, y_base - 0.10 * s_pt),
        fill=(0, 0, 0),
        color=(0, 0, 0),
        width=0,
    )
    # Baseline-aligned BPM number right of '='
    page.insert_text(
        (eq_x0 + eq_w + 0.55 * s_pt, y_base + 0.08 * s_pt),
        str(bpm),
        fontname="tiro",
        fontsize=10.5,
        color=(0, 0, 0),
    )


def _render_vector_score_pdf(
    pdf_path: Path,
    system_specs: list[list[dict]],
    *,
    dpi: int = 150,
    systems_per_page: int = 8,
    bars_per_system_bn: bool = True,
    time_sig: str | None = "4/4",
    system_tempos: dict[int, str] | None = None,
    system_metronomes: dict[int, int] | None = None,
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
            # Vector G-clef spanning above y0 (>= 0.8*s_pt) and below y4 (>= 0.8*s_pt)
            cx_g = sx0_pt + 1.0 * s_pt
            page.draw_line(
                (cx_g + 0.15 * s_pt, y0 - 0.95 * s_pt),
                (cx_g + 0.15 * s_pt, y4 + 0.95 * s_pt),
                color=(0, 0, 0),
                width=1.3,
            )
            page.draw_oval(
                pymupdf.Rect(cx_g - 0.55 * s_pt, y0 + 1.55 * s_pt, cx_g + 0.85 * s_pt, y0 + 3.05 * s_pt),
                color=(0, 0, 0),
                width=1.25,
            )

            if (p_start + k == 0) and time_sig is not None:
                ts_x = sx0_pt + 2.8 * s_pt
                if time_sig in ("4/4", "C"):
                    page.insert_text((ts_x, y0 + 2.65 * s_pt), "C", fontname="tibo", fontsize=14.0, color=(0, 0, 0))
                    hdr_end = sx0_pt + 5.2 * s_pt
                elif "/" in time_sig:
                    num_s, den_s = time_sig.split("/", 1)
                    page.insert_text((ts_x, y0 + 1.80 * s_pt), num_s, fontname="tibo", fontsize=12.5, color=(0, 0, 0))
                    page.insert_text((ts_x, y0 + 3.75 * s_pt), den_s, fontname="tibo", fontsize=12.5, color=(0, 0, 0))
                    hdr_end = sx0_pt + 5.4 * s_pt
                else:
                    hdr_end = sx0_pt + 4.2 * s_pt
            else:
                hdr_end = sx0_pt + 4.2 * s_pt

            if bars_per_system_bn and (p_start + k > 0):
                page.insert_text(
                    (sx0_pt - 1.0, y0 - 1.8 * s_pt),
                    str(bar_counter),
                    fontname="tiit",
                    fontsize=7.5,
                    color=(0, 0, 0),
                )

            sys_idx_abs = p_start + k
            if system_tempos and sys_idx_abs in system_tempos:
                page.insert_text(
                    (sx0_pt + 2.0, y0 - 2.35 * s_pt),
                    str(system_tempos[sys_idx_abs]),
                    fontname="tibo",
                    fontsize=10.0,
                    color=(0, 0, 0),
                )
            if system_metronomes and sys_idx_abs in system_metronomes:
                _draw_metronome_mark(
                    page,
                    sx0_pt + 2.0,
                    y0 - 2.05 * s_pt,
                    s_pt,
                    int(system_metronomes[sys_idx_abs]),
                )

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
                            pymupdf.Rect(nx - 2.9, ny - 2.6, nx + 2.9, ny + 2.6),
                            fill=(0, 0, 0),
                            color=(0, 0, 0),
                        )
                        page.draw_line((nx + 2.7, ny), (nx + 2.7, ny - 2.6 * s_pt), color=(0, 0, 0), width=0.8)
                    beam_y = y0 + 1.5 * s_pt - 2.6 * s_pt
                    page.draw_line((xs[0] + 2.1, beam_y), (xs[-1] + 2.1, beam_y + 0.3 * s_pt), color=(0, 0, 0), width=2.2)
                elif kind == "whole_rest":
                    # Standard hanging whole rest below line 2 (y0 + s_pt)
                    rx = bx0 + 0.5 * bar_w
                    page.draw_rect(
                        pymupdf.Rect(rx - 0.50 * s_pt, y0 + 1.0 * s_pt, rx + 0.50 * s_pt, y0 + 1.48 * s_pt),
                        fill=(0, 0, 0),
                        color=(0, 0, 0),
                    )
                elif kind == "short_rest":
                    # Active notes through beat 3 + engraved quarter rest on beat 4
                    for frac in (0.18, 0.44, 0.66):
                        nx = bx0 + frac * bar_w
                        ny = y0 + 2.0 * s_pt
                        page.draw_oval(
                            pymupdf.Rect(nx - 2.3, ny - 1.7, nx + 2.3, ny + 1.7),
                            fill=(0, 0, 0),
                            color=(0, 0, 0),
                        )
                        page.draw_line((nx + 2.1, ny), (nx + 2.1, ny - 2.4 * s_pt), color=(0, 0, 0), width=0.8)
                    rx = bx0 + 0.85 * bar_w
                    page.draw_rect(
                        pymupdf.Rect(rx - 0.18 * s_pt, y0 + 1.22 * s_pt, rx + 0.18 * s_pt, y0 + 2.75 * s_pt),
                        fill=(0, 0, 0),
                        color=(0, 0, 0),
                    )
                elif kind == "sub_beat_rest":
                    # Played notes up to beat 3.5 + single diagonal eighth rest at beat 4 (~0.5b < 1 beat)
                    for frac in (0.16, 0.40, 0.64):
                        nx = bx0 + frac * bar_w
                        ny = y0 + 2.0 * s_pt
                        page.draw_oval(
                            pymupdf.Rect(nx - 2.3, ny - 1.7, nx + 2.3, ny + 1.7),
                            fill=(0, 0, 0),
                            color=(0, 0, 0),
                        )
                        page.draw_line((nx + 2.1, ny), (nx + 2.1, ny - 2.4 * s_pt), color=(0, 0, 0), width=0.8)
                    er_x = bx0 + 0.85 * bar_w
                    page.draw_oval(
                        pymupdf.Rect(er_x - 0.36 * s_pt, y0 + 1.24 * s_pt, er_x - 0.02 * s_pt, y0 + 1.60 * s_pt),
                        fill=(0, 0, 0),
                        color=(0, 0, 0),
                    )
                    er_s = page.new_shape()
                    er_s.draw_polyline([
                        pymupdf.Point(er_x - 0.04 * s_pt, y0 + 1.48 * s_pt),
                        pymupdf.Point(er_x + 0.58 * s_pt, y0 + 1.24 * s_pt),
                        pymupdf.Point(er_x + 0.08 * s_pt, y0 + 2.86 * s_pt),
                    ])
                    er_s.finish(color=(0, 0, 0), width=0.85)
                    er_s.commit()
                elif kind in ("cue_notes", "cue_notes_only"):
                    # Distinctly small cue noteheads (~52% normal size) + cue label (no tall stems)
                    cue_clef = spec.get("cue_clef")
                    clef_off = 0.0
                    if cue_clef in ("bass", "alto"):
                        clef_off = _draw_cue_clef(page, bx0 + 0.35 * s_pt, y0, s_pt, str(cue_clef))
                    note_bx0 = bx0 + clef_off
                    end_pad = 2.1 * s_pt if spec.get("return_treble_end") else 0.0
                    note_bar_w = max(8.0, bx1 - note_bx0 - end_pad)
                    xs = [note_bx0 + note_bar_w * frac for frac in (0.20, 0.42, 0.64, 0.84)]
                    for idx_x, nx in enumerate(xs):
                        ny = y0 + (2.5 + 0.5 * (idx_x % 2)) * s_pt
                        page.draw_oval(
                            pymupdf.Rect(nx - 1.55, ny - 1.45, nx + 1.55, ny + 1.45),
                            fill=(0, 0, 0),
                            color=(0, 0, 0),
                            width=0,
                        )
                        page.draw_line((nx + 1.40, ny), (nx + 1.40, ny - 1.35 * s_pt), color=(0, 0, 0), width=0.55)
                    if spec.get("return_treble_end"):
                        rx_t = bx1 - 1.55 * s_pt
                        page.draw_line(
                            (rx_t + 0.25 * s_pt, y0 - 0.90 * s_pt),
                            (rx_t + 0.25 * s_pt, y4 + 0.85 * s_pt),
                            color=(0, 0, 0),
                            width=1.25,
                        )
                        page.draw_oval(
                            pymupdf.Rect(rx_t - 0.45 * s_pt, y0 + 1.50 * s_pt, rx_t + 0.85 * s_pt, y0 + 2.95 * s_pt),
                            color=(0, 0, 0),
                            width=1.2,
                        )
                    if kind == "cue_notes":
                        # Standard hanging cue whole-rest block below line 2
                        rx = note_bx0 + 0.5 * note_bar_w
                        page.draw_rect(
                            pymupdf.Rect(rx - 0.48 * s_pt, y0 + 1.0 * s_pt, rx + 0.48 * s_pt, y0 + 1.45 * s_pt),
                            fill=(0, 0, 0),
                            color=(0, 0, 0),
                        )
                    if spec.get("cue_label"):
                        page.insert_text(
                            (bx0 + 2.0, y0 - 1.05 * s_pt),
                            str(spec["cue_label"]),
                            fontname="tiit",
                            fontsize=8.0,
                            color=(0, 0, 0),
                        )
                elif kind == "half_notes":
                    # Two hollow white half notes spanning beats 1-4
                    for frac in (0.25, 0.68):
                        nx = bx0 + frac * bar_w
                        ny = y0 + 2.0 * s_pt
                        page.draw_oval(
                            pymupdf.Rect(nx - 2.6, ny - 1.85, nx + 2.6, ny + 1.85),
                            fill=(1, 1, 1),
                            color=(0, 0, 0),
                            width=1.05,
                        )
                        page.draw_line((nx + 2.4, ny), (nx + 2.4, ny - 2.8 * s_pt), color=(0, 0, 0), width=0.8)
                elif kind == "trill":
                    # Held half/quarter note + 'tr' + trill squiggle above staff
                    nx = bx0 + 0.25 * bar_w
                    ny = y0 + 1.5 * s_pt
                    page.draw_oval(
                        pymupdf.Rect(nx - 2.6, ny - 1.85, nx + 2.6, ny + 1.85),
                        fill=(1, 1, 1),
                        color=(0, 0, 0),
                        width=1.05,
                    )
                    page.draw_line((nx + 2.4, ny), (nx + 2.4, ny - 2.8 * s_pt), color=(0, 0, 0), width=0.8)
                    page.insert_text((nx - 2.0, y0 - 0.75 * s_pt), "tr", fontname="tibo", fontsize=9.0, color=(0, 0, 0))
                    for z in range(4):
                        zx = nx + 10.0 + z * 5.0
                        page.draw_line((zx, y0 - 0.9 * s_pt), (zx + 2.5, y0 - 1.3 * s_pt), color=(0, 0, 0), width=0.8)
                        page.draw_line((zx + 2.5, y0 - 1.3 * s_pt), (zx + 5.0, y0 - 0.9 * s_pt), color=(0, 0, 0), width=0.8)
                elif kind == "chord":
                    # 3-note chord stack on one tall stem
                    for nx_frac in (0.28, 0.70):
                        nx = bx0 + nx_frac * bar_w
                        for row_off in (0.5, 1.5, 2.5):
                            ny = y0 + row_off * s_pt
                            page.draw_oval(
                                pymupdf.Rect(nx - 2.4, ny - 1.7, nx + 2.4, ny + 1.7),
                                fill=(0, 0, 0),
                                color=(0, 0, 0),
                            )
                        page.draw_line((nx + 2.2, y0 + 2.5 * s_pt), (nx + 2.2, y0 - 0.8 * s_pt), color=(0, 0, 0), width=0.9)
                elif kind == "dotted_acc":
                    # Notes with accidentals (# / b) and augmentation dots
                    for frac in (0.22, 0.56, 0.82):
                        nx = bx0 + frac * bar_w
                        ny = y0 + 2.0 * s_pt
                        page.insert_text((nx - 8.0, ny + 2.5), "#", fontname="tibo", fontsize=8.5, color=(0, 0, 0))
                        page.draw_oval(
                            pymupdf.Rect(nx - 2.3, ny - 1.7, nx + 2.3, ny + 1.7),
                            fill=(0, 0, 0),
                            color=(0, 0, 0),
                        )
                        page.draw_oval(
                            pymupdf.Rect(nx + 4.2, ny - 0.8, nx + 5.8, ny + 0.8),
                            fill=(0, 0, 0),
                            color=(0, 0, 0),
                        )
                        page.draw_line((nx + 2.1, ny), (nx + 2.1, ny - 2.5 * s_pt), color=(0, 0, 0), width=0.8)
                elif kind == "note_then_rest_mid":
                    # Starts with beat-1 note followed by a half rest later in the SAME bar
                    nx = bx0 + 0.18 * bar_w
                    ny = y0 + 2.0 * s_pt
                    page.draw_oval(
                        pymupdf.Rect(nx - 2.4, ny - 1.7, nx + 2.4, ny + 1.7),
                        fill=(0, 0, 0),
                        color=(0, 0, 0),
                    )
                    page.draw_line((nx + 2.2, ny), (nx + 2.2, ny - 2.5 * s_pt), color=(0, 0, 0), width=0.8)
                    rx = bx0 + 0.66 * bar_w
                    page.draw_rect(
                        pymupdf.Rect(rx - 0.45 * s_pt, y0 + 1.52 * s_pt, rx + 0.45 * s_pt, y0 + 2.0 * s_pt),
                        fill=(0, 0, 0),
                        color=(0, 0, 0),
                    )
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
                elif kind == "note_then_rest_3":
                    # Single played beat-1 quarter note followed by quarter + half rests (3 beats silence)
                    nx = bx0 + 0.14 * bar_w
                    ny = y0 + 2.0 * s_pt
                    page.draw_oval(
                        pymupdf.Rect(nx - 2.4, ny - 1.7, nx + 2.4, ny + 1.7),
                        fill=(0, 0, 0),
                        color=(0, 0, 0),
                    )
                    page.draw_line((nx + 2.2, ny), (nx + 2.2, ny - 2.5 * s_pt), color=(0, 0, 0), width=0.8)
                    rx_q = bx0 + 0.36 * bar_w
                    page.draw_rect(
                        pymupdf.Rect(rx_q - 0.18 * s_pt, y0 + 1.22 * s_pt, rx_q + 0.18 * s_pt, y0 + 2.75 * s_pt),
                        fill=(0, 0, 0),
                        color=(0, 0, 0),
                    )
                    rx_h = bx0 + 0.68 * bar_w
                    page.draw_rect(
                        pymupdf.Rect(rx_h - 0.45 * s_pt, y0 + 1.52 * s_pt, rx_h + 0.45 * s_pt, y0 + 2.0 * s_pt),
                        fill=(0, 0, 0),
                        color=(0, 0, 0),
                    )
                elif kind == "high_ledger_note_then_curved_rests":
                    # High ledger note on beat 1 + curved eighth rest + two curved quarter rests (2.5b rests)
                    nx = bx0 + 0.12 * bar_w
                    ny = y0 - 2.5 * s_pt
                    for ld_off in (-1.0, -2.0):
                        page.draw_line(
                            (nx - 4.8, y0 + ld_off * s_pt),
                            (nx + 4.8, y0 + ld_off * s_pt),
                            color=(0, 0, 0),
                            width=0.75,
                        )
                    page.draw_oval(
                        pymupdf.Rect(nx - 2.4, ny - 1.7, nx + 2.4, ny + 1.7),
                        fill=(0, 0, 0),
                        color=(0, 0, 0),
                    )
                    page.draw_line((nx - 2.2, ny), (nx - 2.2, y0 + 1.8 * s_pt), color=(0, 0, 0), width=0.85)
                    # Curved eighth rest (dot + wide diagonal slash spanning ~[1.2s..3.0s])
                    er_x = bx0 + 0.34 * bar_w
                    page.draw_oval(
                        pymupdf.Rect(er_x - 0.38 * s_pt, y0 + 1.24 * s_pt, er_x - 0.02 * s_pt, y0 + 1.62 * s_pt),
                        fill=(0, 0, 0),
                        color=(0, 0, 0),
                    )
                    er_s = page.new_shape()
                    er_s.draw_polyline([
                        pymupdf.Point(er_x - 0.04 * s_pt, y0 + 1.48 * s_pt),
                        pymupdf.Point(er_x + 0.62 * s_pt, y0 + 1.24 * s_pt),
                        pymupdf.Point(er_x + 0.08 * s_pt, y0 + 2.86 * s_pt),
                    ])
                    er_s.finish(color=(0, 0, 0), width=0.85)
                    er_s.commit()
                    # Two realistic engraved curved/zigzag quarter rests spanning [0.55s..3.40s]
                    for qr_frac in (0.56, 0.80):
                        qr_x = bx0 + qr_frac * bar_w
                        qr_s = page.new_shape()
                        qr_s.draw_polyline([
                            pymupdf.Point(qr_x - 0.35 * s_pt, y0 + 0.56 * s_pt),
                            pymupdf.Point(qr_x + 0.46 * s_pt, y0 + 1.22 * s_pt),
                            pymupdf.Point(qr_x - 0.44 * s_pt, y0 + 1.95 * s_pt),
                            pymupdf.Point(qr_x + 0.44 * s_pt, y0 + 2.65 * s_pt),
                            pymupdf.Point(qr_x - 0.25 * s_pt, y0 + 3.05 * s_pt),
                            pymupdf.Point(qr_x + 0.16 * s_pt, y0 + 3.38 * s_pt),
                        ])
                        qr_s.finish(color=(0, 0, 0), width=1.0)
                        qr_s.commit()

                if spec.get("double_bar"):
                    # Engraving double barline at right bar edge
                    page.draw_line((bx1 - 1.8, y0), (bx1 - 1.8, y4), color=(0, 0, 0), width=0.75)
                    page.draw_line((bx1, y0), (bx1, y4), color=(0, 0, 0), width=0.75)
                if spec.get("tempo_header"):
                    page.insert_text(
                        (bx0 + 1.0, y0 - 1.55 * s_pt),
                        str(spec["tempo_header"]),
                        fontname="tibo",
                        fontsize=9.0,
                        color=(0, 0, 0),
                    )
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


def test_longer_rest_away_beats_shorter_rest_at_ideal_page_length(tmp_path: Path) -> None:
    """Longer whole-bar rest 3-4 lines away beats a short ~1-beat rest at ideal page length."""
    # With dpi=150 and sys_step_pt=82, ~10 systems fill a page @ 100%:
    # - Bar 24 (system 6, line 6) has a full whole_rest (+360 minus small short-page penalty).
    # - Bar 40 (system 10, ideal line 10) has only a weak short_rest (~1b = +20).
    # Wait: remaining 9 systems (10..18 -> 12 systems? use 15 total systems so p2 has 9 <= 10 lines @ 100%).
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(15)]
    specs[5][3] = {"kind": "whole_rest"}   # bar 24: full whole-bar rest (line 6)
    specs[9][3] = {"kind": "short_rest"}   # bar 40: weak 1-beat rest at full 10-line page

    pdf_path = tmp_path / "longer_rest_away.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8)

    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_longer", dpi="auto")
    assert len(rep["turns"]) == 1
    turn = rep["turns"][0]
    assert turn["cut_after_bar"] == 24
    assert turn["combined_rest_beats"] >= 4.0
    assert turn["score"] >= 300.0
    assert turn["runner_up"] is not None

    md_text = Path(rep["report_md"]).read_text(encoding="utf-8")
    assert "| Combined Rest | Score | Runner-Up |" in md_text


def test_cue_notes_counted_as_rest(tmp_path: Path) -> None:
    """Small cue noteheads + instrument label count as rest time and drive the turn choice."""
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(15)]
    specs[6][2] = {"kind": "cue_notes", "cue_label": "Vla."}  # bar 27: cue bar 1
    specs[6][3] = {"kind": "cue_notes"}                       # bar 28: cue bar 2 -> 8.0b contiguous cue rest!
    specs[9][3] = {"kind": "short_rest"}                      # bar 40: weak short rest at ideal page length

    pdf_path = tmp_path / "cue_rests.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8)

    _, systems, _ = _analyze_score(pdf_path)
    assert systems[6].measures[2].is_cue_rest is True
    assert systems[6].measures[3].is_cue_rest is True
    assert systems[6].measures[3].trailing_rest_beats >= 4.0

    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_cue", dpi="auto")
    assert len(rep["turns"]) == 1
    turn = rep["turns"][0]
    assert turn["cut_after_bar"] == 28
    assert turn["combined_rest_beats"] >= 8.0
    assert turn["score"] >= 450.0


def test_section_end_preference_with_rest(tmp_path: Path) -> None:
    """A section end (double bar) with a rest beats an equal rest at a normal barline."""
    specs = [
        [
            {"kind": "trailing_rest"},                        # bar 1: ~3b rest, normal barline
            {"kind": "busy", "double_bar": True},             # bar 2: double bar WITHOUT rest
            {"kind": "trailing_rest", "double_bar": True},    # bar 3: equal rest + double-bar section end
            {"kind": "busy"},                                 # bar 4: piece end
        ]
    ]
    pdf_path = tmp_path / "section_end.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8)

    _, systems, movements = _analyze_score(pdf_path)
    assert systems[0].measures[0].is_section_end is False
    assert systems[0].measures[1].is_section_end is True
    assert systems[0].measures[2].is_section_end is True

    cands = build_turn_candidates(systems, movements, Config())
    cand_by_bar = {c.cut_after_bar: c for c in cands if c.cut_after_bar > 0}
    assert cand_by_bar[3].is_section_end is True
    assert cand_by_bar[3].score > cand_by_bar[1].score + 50.0
    assert cand_by_bar[3].score > cand_by_bar[2].score + 200.0
    assert cand_by_bar[1].score > cand_by_bar[2].score + 200.0


def test_no_stub_line_before_section_end(tmp_path: Path) -> None:
    """Whole-part DP avoids leaving a 1-line stub at the top of a page right before a section end."""
    # 15 systems:
    # - System 6 (line 7, bar 28): whole_rest (+360), right before System 7!
    # - System 7 (line 8, bar 32): whole_rest + double_bar section end (+360 + 95 = +455).
    # Turning after bar 28 would strand System 7 as a 1-line stub at the top of page 2 right before bar 32.
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(15)]
    specs[6][3] = {"kind": "whole_rest"}
    specs[7][3] = {"kind": "whole_rest", "double_bar": True}
    specs[8][0] = {"kind": "busy", "tempo_header": "Allegro"}

    pdf_path = tmp_path / "no_stub.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8)

    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_nostub", dpi="auto")
    assert len(rep["turns"]) == 1
    assert rep["turns"][0]["cut_after_bar"] == 32


def test_scaling_to_reach_excellent_turn_beats_weak_turn_at_100(tmp_path: Path) -> None:
    """When 100% scale only offers a weak ~1.5b rest, scaling < 100% reaches an excellent whole-bar rest."""
    # Under default render, 9 systems fit at 100% and 10 systems fit at ~94% (>= 90% floor!).
    # Put a weak short_rest at system 9 (bar 36, fits 100%, < 2.0b) and an excellent whole_rest at
    # system 10 (bar 40, needs scaling ~94% to fit p1), followed by 6 busy systems on p2.
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(16)]
    specs[8][3] = {"kind": "short_rest"}   # bar 36 (line 9, fits 100%, weak rest)
    specs[9][3] = {"kind": "whole_rest"}   # bar 40 (line 10, needs scaling ~94% to fit p1, excellent 4.0b rest!)

    pdf_path = tmp_path / "scale_to_excellent.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8)

    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_scale_exc", dpi="auto")
    assert len(rep["turns"]) == 1
    p1 = rep["pages"][0]
    assert rep["turns"][0]["cut_after_bar"] == 40
    assert p1["scale"] >= 0.90 and (p1["scale"] < 1.0 or "compression" in p1)  # or closer lines at 100%
    why = p1["scale_reason"] or p1["compression"]["note"]
    assert "4.0-beat" in why or "whole rest" in why


def test_played_bars_not_detected_as_rests(tmp_path: Path) -> None:
    """Half notes, trills, chords, and dotted/accidental bars are NEVER marked as rests or cues."""
    specs = [
        [
            {"kind": "half_notes"},   # bar 1: hollow half notes
            {"kind": "trill"},        # bar 2: held note + tr
            {"kind": "chord"},        # bar 3: triple-stop chords
            {"kind": "dotted_acc"},   # bar 4: dotted notes + sharps
        ]
    ]
    pdf_path = tmp_path / "played_bars.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig="4/4")

    _, systems, _ = _analyze_score(pdf_path)
    bars = systems[0].measures
    assert len(bars) == 4
    for m in bars:
        assert m.is_cue_rest is False
        assert m.is_full_rest_bar is False
        assert m.has_whole_rest is False
        assert m.trailing_rest_beats == 0.0
        assert m.leading_rest_beats == 0.0
        assert m.note_count >= 1


@pytest.mark.parametrize(
    ("ts_str", "expected_bpb"),
    [
        ("3/4", 3.0),
        ("2/4", 2.0),
        ("6/8", 2.0),
    ],
)
def test_real_time_signatures_and_beats_per_bar(
    tmp_path: Path, ts_str: str, expected_bpb: float
) -> None:
    """3/4, 2/4, and 6/8 time signatures are detected and drive real beats-per-bar rest durations."""
    specs = [
        [
            {"kind": "busy"},
            {"kind": "whole_rest"},
            {"kind": "whole_rest"},
            {"kind": "busy"},
        ]
    ]
    pdf_path = tmp_path / f"ts_{ts_str.replace('/', '_')}.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig=ts_str)

    _, systems, movements = _analyze_score(pdf_path)
    assert systems[0].opening_time_sig == ts_str
    assert systems[0].opening_beats_per_bar == pytest.approx(expected_bpb, abs=0.01)
    assert all(m.time_sig == ts_str for m in systems[0].measures)
    assert systems[0].measures[1].is_full_rest_bar is True
    assert systems[0].measures[1].trailing_rest_beats == pytest.approx(expected_bpb, abs=0.01)

    cands = build_turn_candidates(systems, movements, Config())
    cand_by_bar = {c.cut_after_bar: c for c in cands if c.cut_after_bar > 0}
    # Two adjacent whole-rest bars across barline 2->3 give 2 * beats_per_bar
    assert cand_by_bar[2].combined_rest_beats == pytest.approx(2.0 * expected_bpb, abs=0.1)


def test_unbroken_note_to_note_silence_across_barline(tmp_path: Path) -> None:
    """Rests after a played note in the next bar are NEVER counted toward leading turn silence."""
    specs = [
        [
            {"kind": "trailing_rest"},       # bar 1: note at start, 2.0b rest at end
            {"kind": "note_then_rest_mid"},  # bar 2: note at beat 1, half rest AFTER note -> 0.0 leading silence!
            {"kind": "leading_rest"},        # bar 3: 2.0b leading rest before beat 3 note
            {"kind": "busy"},
        ]
    ]
    pdf_path = tmp_path / "unbroken_silence.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig="4/4")

    _, systems, movements = _analyze_score(pdf_path)
    m1, m2, m3, _ = systems[0].measures
    assert m1.trailing_rest_beats == pytest.approx(2.0, abs=0.05)
    # Bar 2 starts with a played note: its trailing half rest must NOT count as leading rest!
    assert m2.leading_rest_beats == 0.0
    assert m2.is_full_rest_bar is False
    # Turn after bar 1 only sees bar 1's 2.0b trailing rest, not bar 2's post-note rest
    cands = build_turn_candidates(systems, movements, Config())
    cand_by_bar = {c.cut_after_bar: c for c in cands if c.cut_after_bar > 0}
    assert cand_by_bar[1].leading_rest_beats == 0.0
    assert cand_by_bar[1].combined_rest_beats == pytest.approx(2.0, abs=0.05)
    # Turn after bar 2 gets bar 2's trailing 2.0b + bar 3's leading 2.0b = 4.0b
    assert cand_by_bar[2].leading_rest_beats == pytest.approx(2.0, abs=0.05)
    assert cand_by_bar[2].combined_rest_beats == pytest.approx(4.0, abs=0.1)


def test_missing_time_signature_is_a_reported_guess(tmp_path: Path) -> None:
    """Robustness round: an unreadable opening meter no longer stops the run. The meter is
    guessed (default 4/4 when nothing is known), and the report says so and how to fix it."""
    specs = [[{"kind": "busy"} for _ in range(4)]]
    pdf_path = tmp_path / "missing_ts.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig=None)

    out_dir = tmp_path / "out_missing_ts"
    rc = cli_main([str(pdf_path), "--out-dir", str(out_dir)])
    assert rc == 0
    assert len(list(out_dir.glob("*.pdf"))) == 1
    report = json.loads(next(out_dir.glob("*_report.json")).read_text())
    mvt = report["reading"]["movements"][0]
    assert mvt["time_sig"] == "4/4"
    assert mvt["time_sig_source"] == "default"
    assert any("time I 4/4" in g or "'time I" in g for g in mvt["guesses"]), mvt["guesses"]


def test_time_fix_line_overrides_unreadable_meter(tmp_path: Path) -> None:
    """A fixes-file line `time I 3/4` sets the meter and is reported as a fix, not a guess."""
    specs = [[{"kind": "busy"} for _ in range(4)]]
    pdf_path = tmp_path / "missing_ts2.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig=None)
    fixes = tmp_path / "missing_ts2.fixes.txt"
    fixes.write_text("time I 3/4\n")

    out_dir = tmp_path / "out_fix"
    rc = cli_main([str(pdf_path), "--out-dir", str(out_dir), "--fixes", str(fixes)])
    assert rc == 0
    report = json.loads(next(out_dir.glob("*_report.json")).read_text())
    mvt = report["reading"]["movements"][0]
    assert mvt["time_sig"] == "3/4"
    assert mvt["time_sig_source"] == "fix"


def test_small_cue_notes_with_label_count_as_rest_per_page(tmp_path: Path) -> None:
    """Small cue noteheads + label count as cue rest without a whole-rest block; normal notes do not."""
    specs = [
        [
            {"kind": "busy"},
            {"kind": "cue_notes_only", "cue_label": "Vc."},
            {"kind": "cue_notes_only", "cue_label": "Vc."},
            {"kind": "busy"},
        ],
        [{"kind": "busy"} for _ in range(4)],
    ]
    pdf_path = tmp_path / "cue_only.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig="4/4")

    _, systems, movements = _analyze_score(pdf_path)
    bars = systems[0].measures
    assert bars[0].is_cue_rest is False
    assert bars[1].is_cue_rest is True
    assert bars[2].is_cue_rest is True
    assert bars[3].is_cue_rest is False
    assert bars[1].trailing_rest_beats == pytest.approx(4.0, abs=0.05)

    cands = build_turn_candidates(systems, movements, Config())
    cand_by_bar = {c.cut_after_bar: c for c in cands if c.cut_after_bar > 0}
    assert cand_by_bar[1].combined_rest_beats == pytest.approx(8.0, abs=0.1)
    assert cand_by_bar[2].combined_rest_beats == pytest.approx(8.0, abs=0.1)


def test_cue_clef_does_not_change_part_clef(tmp_path: Path) -> None:
    """Bass/alto clefs embedded inside cue passages belong to the cue and must not alter part clef."""
    specs = [
        [
            {"kind": "busy"},
            {"kind": "cue_notes_only", "cue_label": "Vc.", "cue_clef": "bass"},
            {"kind": "cue_notes_only", "cue_label": "Vla.", "cue_clef": "alto"},
            {"kind": "busy"},
        ],
        [{"kind": "busy"} for _ in range(4)],
    ]
    pdf_path = tmp_path / "cue_clefs.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig="4/4")

    _, systems, _ = _analyze_score(pdf_path)
    assert systems[0].opening_clef == "treble"
    for m in systems[0].measures:
        assert m.clef_after == "treble"
    assert systems[1].opening_clef == "treble"
    assert all(m.clef_after == "treble" for m in systems[1].measures)


def test_planner_compares_full_page_window_picks_longer_silence(tmp_path: Path) -> None:
    """Planner evaluates the entire page window and picks a much longer silence over an earlier short one."""
    # Page 1 fits up to 9 systems at 100%.
    # Line 7 (bar 28) has a weak/poor 2.0b rest; line 9 (bar 36) + line 10 start have a full 8.0b rest.
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(14)]
    specs[6][3] = {"kind": "trailing_rest"}  # bar 28: 2.0b rest
    specs[8][3] = {"kind": "whole_rest"}     # bar 36: 4.0b + bar 37 4.0b = 8.0b silence!
    specs[9][0] = {"kind": "whole_rest"}

    pdf_path = tmp_path / "full_window.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig="4/4")

    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_full_win", dpi="auto")
    assert len(rep["turns"]) == 1
    assert rep["turns"][0]["cut_after_bar"] == 36
    assert rep["pages"][0]["scale"] == 1.0


def test_hard_four_line_minimum_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pages under 4 lines are rejected in auto planning and fail loudly with no PDF written."""
    # (a) Auto mode must refuse a 3-line page even with a huge rest on line 3, choosing line 6 instead
    specs_skip3 = [[{"kind": "busy"} for _ in range(4)] for _ in range(11)]
    specs_skip3[2] = [{"kind": "whole_rest"} for _ in range(4)]  # bars 9..12 (line 3)
    specs_skip3[5][3] = {"kind": "whole_rest"}                    # bar 24 (line 6)
    pdf_skip3 = tmp_path / "no_three_line.pdf"
    _render_vector_score_pdf(pdf_skip3, specs_skip3, systems_per_page=8, time_sig="4/4")
    rep_ok = run_pipeline(pdf_skip3, out_dir=tmp_path / "out_no3", dpi="auto")
    assert all(p["line_count"] >= 4 for p in rep_ok["pages"])
    assert rep_ok["turns"][0]["cut_after_bar"] != 12

    # (b) 7 systems with `no shrink` or a forced 3-line page layout raises MinimumLinesPerPageError (CLI exit 8)
    import pageturner.cli as cli_mod

    def _bad_plan_pages(pages_in, systems_in, movements_in, cfg=None, fixes=None):
        cands = build_turn_candidates(systems_in, movements_in, cfg or Config())
        end_c = next(c for c in cands if c.global_system_index == 2 and not c.mid_line)
        slices_p1 = [
            LineSlice(
                orig_page=s.orig_page,
                orig_system=s.orig_system,
                global_system_index=s.global_index,
                movement_index=s.movement_index,
                x_start=s.staff_x0,
                x_end=s.staff_x1,
                staff_x0=s.staff_x0,
                staff_x1=s.staff_x1,
                crop_y0=s.crop_y0,
                crop_y1=s.crop_y1,
                line_ys=s.line_ys,
                staff_space=s.staff_space,
                bar_start=s.first_bar,
                bar_end=s.last_bar,
            )
            for s in systems_in[:3]
        ]
        slices_p2 = [
            LineSlice(
                orig_page=s.orig_page,
                orig_system=s.orig_system,
                global_system_index=s.global_index,
                movement_index=s.movement_index,
                x_start=s.staff_x0,
                x_end=s.staff_x1,
                staff_x0=s.staff_x0,
                staff_x1=s.staff_x1,
                crop_y0=s.crop_y0,
                crop_y1=s.crop_y1,
                line_ys=s.line_ys,
                staff_space=s.staff_space,
                bar_start=s.first_bar,
                bar_end=s.last_bar,
            )
            for s in systems_in[3:]
        ]
        return [
            PagePlan(output_page=1, include_title=True, scale=1.0, system_gap_px=20.0, lines=slices_p1, turn_after=end_c),
            PagePlan(output_page=2, include_title=False, scale=1.0, system_gap_px=20.0, lines=slices_p2, turn_after=cands[-1]),
        ]

    out_err = tmp_path / "out_err_3lines"
    monkeypatch.setattr(cli_mod, "plan_pages", _bad_plan_pages)
    with pytest.raises(MinimumLinesPerPageError):
        run_pipeline(pdf_skip3, out_dir=out_err, dpi="auto")
    assert list(out_err.glob("*.pdf")) == []

    out_cli = tmp_path / "out_cli_3lines"
    rc = cli_main([str(pdf_skip3), "--out-dir", str(out_cli)])
    assert rc == 8
    assert list(out_cli.glob("*.pdf")) == []


def test_tempo_words_modifiers_and_seconds_grading(tmp_path: Path) -> None:
    """Tempo table, modifiers, beat conversion, printed metronome marks, and seconds grading work."""
    # Unit checks for words + modifiers + meter beat conversion
    assert resolve_tempo_from_words("Adagio", []) == (60.0, "Adagio")
    assert resolve_tempo_from_words("Andante", ["con moto"])[0] > 84.0
    assert resolve_tempo_from_words("Allegro", ["ma non troppo"])[0] < 132.0
    assert resolve_tempo_from_words("Adagio", ["un poco"])[0] > 60.0
    assert resolve_tempo_from_words("Presto", ["molto"])[0] > 176.0
    assert resolve_tempo_from_words("Presto", ["meno"])[0] < 176.0
    assert resolve_tempo_from_words("Tempo", ["I"], current_quarter_bpm=140.0, mvt_opening_quarter_bpm=64.0) == (
        64.0,
        "Tempo I",
    )
    assert quarter_bpm_to_beat_bpm(120.0, "4/4") == pytest.approx(120.0)
    assert quarter_bpm_to_beat_bpm(120.0, "3/4") == pytest.approx(120.0)
    assert quarter_bpm_to_beat_bpm(120.0, "2/4") == pytest.approx(120.0)
    assert quarter_bpm_to_beat_bpm(120.0, "6/8") == pytest.approx(80.0)
    assert quarter_bpm_to_beat_bpm(120.0, "9/8") == pytest.approx(80.0)
    assert quarter_bpm_to_beat_bpm(120.0, "C|") == pytest.approx(60.0)

    # Printed word: same 2-bar whole rest (8 beats in 4/4) is "excellent" in Adagio (8.0s) vs "poor" in Presto (~2.7s)
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(12)]
    specs[6][3] = {"kind": "whole_rest"}  # bar 28
    specs[7][0] = {"kind": "whole_rest"}  # bar 29

    pdf_slow = tmp_path / "adagio.pdf"
    _render_vector_score_pdf(pdf_slow, specs, systems_per_page=8, time_sig="4/4", system_tempos={0: "Adagio"})
    rep_slow = run_pipeline(pdf_slow, out_dir=tmp_path / "out_adagio", dpi="auto")

    pdf_fast = tmp_path / "presto.pdf"
    _render_vector_score_pdf(pdf_fast, specs, systems_per_page=8, time_sig="4/4", system_tempos={0: "Presto"})
    rep_fast = run_pipeline(pdf_fast, out_dir=tmp_path / "out_presto", dpi="auto")

    assert rep_slow["tempo_sections"][0]["tempo_bpm"] == pytest.approx(60.0, abs=1.0)
    assert rep_slow["turns"][0]["turn_grade"] == "excellent"
    assert rep_slow["turns"][0]["silence_seconds"] >= 8.0

    assert rep_fast["tempo_sections"][0]["tempo_bpm"] == pytest.approx(176.0, abs=1.0)
    assert rep_fast["turns"][0]["turn_grade"] == "ok"
    assert 2.0 <= rep_fast["turns"][0]["silence_seconds"] < 3.0

    # Printed metronome mark (`q = 60`) takes precedence
    pdf_mm = tmp_path / "metronome_60.pdf"
    _render_vector_score_pdf(pdf_mm, specs, systems_per_page=8, time_sig="4/4", system_metronomes={0: 60})
    rep_mm = run_pipeline(pdf_mm, out_dir=tmp_path / "out_mm60", dpi="auto")
    assert rep_mm["tempo_sections"][0]["tempo_source"] == "metronome"
    assert rep_mm["tempo_sections"][0]["tempo_bpm"] == pytest.approx(60.0, abs=1.0)


def test_fullness_keeps_page_full_when_good_turn_exists_else_allows_half_empty(
    tmp_path: Path,
) -> None:
    """Half-empty pages are blocked if a fuller 'good' turn exists, and allowed if no fuller 'good' turn exists."""
    # Capacity at 100% is 9 lines; half-empty zone (<= 0.62 * 9 = 5) is line 5; fuller lines are 6..9.
    # Case A: line 5 has an 'excellent' 16-beat rest (4 bars ending bar 20) while fuller line 9 has a 'good' 8-beat rest (2 bars).
    # Must keep page full and turn at line 9 (bar 36), NOT half-empty line 5 (bar 20).
    specs_a = [[{"kind": "busy"} for _ in range(4)] for _ in range(14)]
    specs_a[4] = [{"kind": "whole_rest"} for _ in range(4)]  # bars 17..20 on line 5 (9.6s silence at bar 20)
    specs_a[8][3] = {"kind": "whole_rest"}                    # bar 36 (line 9) + bar 37 (line 10 start) = 4.8s ('good')
    specs_a[9][0] = {"kind": "whole_rest"}
    pdf_a = tmp_path / "full_over_half.pdf"
    _render_vector_score_pdf(pdf_a, specs_a, systems_per_page=8, time_sig="4/4")
    rep_a = run_pipeline(pdf_a, out_dir=tmp_path / "out_full_over_half", dpi="auto")
    assert rep_a["turns"][0]["cut_after_bar"] == 36
    assert rep_a["pages"][0]["line_count"] == 9

    # Case B: fuller lines 6..9 have continuous busy notes ('bad', grade 0), while half-empty line 5 has a
    # 'good' 8-beat rest (gains >= 1 whole grade). Allows 5-line page at 100% instead of shrinking or bad turn.
    specs_b = [[{"kind": "busy"} for _ in range(4)] for _ in range(12)]
    specs_b[4][2] = {"kind": "whole_rest"}  # bar 19 (line 5)
    specs_b[4][3] = {"kind": "whole_rest"}  # bar 20 (line 5 end -> 8.0b / 4.8s 'good')
    pdf_b = tmp_path / "half_empty_when_needed.pdf"
    _render_vector_score_pdf(pdf_b, specs_b, systems_per_page=8, time_sig="4/4")
    rep_b = run_pipeline(pdf_b, out_dir=tmp_path / "out_half_allowed", dpi="auto")
    assert rep_b["turns"][0]["cut_after_bar"] == 20
    assert rep_b["pages"][0]["line_count"] == 5
    assert rep_b["pages"][0]["scale"] == 1.0


def test_cut_must_sit_inside_silence_never_before_played_note_then_rests(
    tmp_path: Path,
) -> None:
    """A played note followed by rests belongs BEFORE the turn, never after it."""
    # Bar 29 (line 8 bar 1) starts with 1 played note on beat 1 followed by 3 beats of rest,
    # then bars 30-31 are whole rests (total 11 beats silence AFTER bar 29, vs 0 leading before bar 29!).
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(14)]
    specs[7][0] = {"kind": "note_then_rest_3"}  # bar 29 (beat-1 note + 3b rest)
    specs[7][1] = {"kind": "whole_rest"}        # bar 30 (4b whole rest)
    specs[7][2] = {"kind": "whole_rest"}        # bar 31 (4b whole rest)

    pdf_path = tmp_path / "note_before_turn.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig="4/4")

    _, systems, movements = _analyze_score(pdf_path)
    m29 = systems[7].measures[0]
    assert m29.leading_rest_beats == 0.0
    assert m29.trailing_rest_beats >= 2.0
    assert m29.is_full_rest_bar is False

    cands = build_turn_candidates(systems, movements, Config())
    cand_by_bar = {c.cut_after_bar: c for c in cands if c.cut_after_bar > 0}
    # Cutting BEFORE bar 29 (after bar 28) has ZERO leading silence because beat-1 note sits between barline and rests
    assert cand_by_bar[28].leading_rest_beats == 0.0
    assert cand_by_bar[28].combined_rest_beats == 0.0
    # Cutting AFTER bar 29 lands inside the 3 beats of trailing rest + 8 beats whole rests
    assert cand_by_bar[29].combined_rest_beats >= 10.0

    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_note_before_turn", dpi="auto")
    assert rep["turns"][0]["cut_after_bar"] in (29, 30, 31)
    assert rep["turns"][0]["cut_after_bar"] != 28


def test_cue_passage_with_embedded_clef_change_and_return_to_part_clef(
    tmp_path: Path,
) -> None:
    """Cue passage with bass clef change + trailing return treble clef ends where normal notes resume."""
    specs = [
        [
            {"kind": "busy"},
            {"kind": "cue_notes_only", "cue_label": "Vc.", "cue_clef": "bass"},
            {"kind": "cue_notes_only", "return_treble_end": True},
            {"kind": "busy"},
        ],
        [{"kind": "busy"} for _ in range(4)],
    ]
    pdf_path = tmp_path / "cue_clef_roundtrip.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig="4/4")

    _, systems, movements = _analyze_score(pdf_path)
    b1, b2, b3, b4 = systems[0].measures
    assert b1.is_cue_rest is False
    assert b2.is_cue_rest is True
    assert b3.is_cue_rest is True
    # Normal played notes resume in bar 4 -> cue ends at bar 3
    assert b4.is_cue_rest is False
    assert all(m.clef_after == "treble" for m in systems[0].measures)
    assert all(m.clef_after == "treble" for m in systems[1].measures)

    cands = build_turn_candidates(systems, movements, Config())
    cand_by_bar = {c.cut_after_bar: c for c in cands if c.cut_after_bar > 0}
    assert cand_by_bar[2].combined_rest_beats == pytest.approx(8.0, abs=0.1)


def test_shrink_one_extra_line_for_good_turn_beats_bad_turn(tmp_path: Path) -> None:
    """When 100% (9 lines) only offers 'bad' turns and 10 lines reaches a 'good' turn, shrink slightly."""
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(16)]
    specs[9][2] = {"kind": "whole_rest"}   # bar 39 (10th line, needs slight shrink ~93% on p1)
    specs[9][3] = {"kind": "whole_rest"}   # bar 40 (end of line 10 -> 4.8s 'good' turn!)

    pdf_path = tmp_path / "shrink_one_line_good.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig="4/4")

    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_shrink_good", dpi="auto")
    assert len(rep["turns"]) == 1
    assert rep["turns"][0]["cut_after_bar"] == 40
    assert rep["turns"][0]["turn_grade"] == "good"
    assert rep["turns"][0]["silence_seconds"] >= 4.5
    p_1 = rep["pages"][0]  # shrunk, or kept at 100% by stacking lines by ink outline
    assert p_1["scale"] >= 0.90 and (p_1["scale"] < 1.0 or "compression" in p_1)
    assert [p["output_page"] for p in rep["scaled_pages"] + rep["compressed_pages"]] == [1]
    md_text = Path(rep["report_md"]).read_text(encoding="utf-8")
    assert "Shrunk pages (< 100%):" in md_text
    assert "| Silence | Grade |" in md_text


def test_four_line_page_beats_bad_turn_when_improving_grade(tmp_path: Path) -> None:
    """A clean 4-line 100% page is chosen over a fuller page with only a 'bad' turn."""
    # Capacity is 9 lines. Line 4 (bar 16) has a 'good' 2-bar rest (4.8s); lines 5..9 are busy ('bad').
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(12)]
    specs[3][2] = {"kind": "whole_rest"}  # bar 15
    specs[3][3] = {"kind": "whole_rest"}  # bar 16 (end of line 4 -> 8.0b / 4.8s 'good')

    pdf_path = tmp_path / "four_line_good.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig="4/4")

    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_four_line_good", dpi="auto")
    assert len(rep["turns"]) == 1
    assert rep["turns"][0]["cut_after_bar"] == 16
    assert rep["turns"][0]["turn_grade"] == "good"
    assert rep["pages"][0]["line_count"] == 4
    assert rep["pages"][0]["scale"] == 1.0


def test_cut_inside_silence_check_fails_loudly_no_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any auto page starting with a played note then rests fails TurnPlacementError (exit 9, no PDF)."""
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(12)]
    specs[5][0] = {"kind": "note_then_rest_3"}  # bar 21: beat-1 played note followed by 3b rests

    pdf_path = tmp_path / "fail_before_note_then_rest.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig="4/4")

    _, systems, movements = _analyze_score(pdf_path)
    cands = build_turn_candidates(systems, movements, Config())
    # Bar 20 is right before bar 21 (played note then rests)
    c_before_21 = next(c for c in cands if c.cut_after_bar == 20)
    assert c_before_21.next_starts_note_then_rest is True

    def _to_slices(syss):
        return [
            LineSlice(
                orig_page=s.orig_page,
                orig_system=s.orig_system,
                global_system_index=s.global_index,
                movement_index=s.movement_index,
                x_start=s.staff_x0,
                x_end=s.staff_x1,
                staff_x0=s.staff_x0,
                staff_x1=s.staff_x1,
                crop_y0=s.crop_y0,
                crop_y1=s.crop_y1,
                line_ys=s.line_ys,
                staff_space=s.staff_space,
                bar_start=s.first_bar,
                bar_end=s.last_bar,
            )
            for s in syss
        ]

    bad_plans = [
        PagePlan(
            output_page=1,
            include_title=False,
            scale=1.0,
            system_gap_px=20.0,
            lines=_to_slices(systems[:5]),
            turn_after=c_before_21,
        ),
        PagePlan(
            output_page=2,
            include_title=False,
            scale=1.0,
            system_gap_px=20.0,
            lines=_to_slices(systems[5:]),
            turn_after=None,
        ),
    ]
    with pytest.raises(TurnPlacementError, match="bar 21"):
        verify_turns_inside_silence(bad_plans, systems, movements)

    import pageturner.cli as cli_mod

    monkeypatch.setattr(
        cli_mod,
        "plan_pages",
        lambda pages_in, systems_in, movements_in, cfg=None, fixes=None, dp_diagnostics_out=None: bad_plans,
    )
    out_err = tmp_path / "out_turn_err"
    with pytest.raises(TurnPlacementError):
        run_pipeline(pdf_path, out_dir=out_err, dpi="auto")
    assert list(out_err.glob("*.pdf")) == []

    out_cli = tmp_path / "out_turn_cli"
    rc = cli_main([str(pdf_path), "--out-dir", str(out_cli)])
    assert rc == 9
    assert list(out_cli.glob("*.pdf")) == []


def test_high_ledger_note_and_curved_rests_places_cut_after_note(tmp_path: Path) -> None:
    """High ledger-line note + curved eighth/quarter rests is detected and cut AFTER the note, never before."""
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(14)]
    # Bar 29 (line 8 bar 1): high ledger note on beat 1 + curved eighth/quarter rests
    specs[7][0] = {"kind": "high_ledger_note_then_curved_rests"}
    specs[7][1] = {"kind": "whole_rest"}
    specs[7][2] = {"kind": "whole_rest"}

    pdf_path = tmp_path / "high_ledger_curved_rests.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig="4/4")

    _, systems, movements = _analyze_score(pdf_path)
    m29 = systems[7].measures[0]
    assert m29.note_count >= 1
    assert m29.leading_rest_beats == 0.0
    assert m29.trailing_rest_beats >= 1.5
    assert m29.has_pickup_in_last_beat is False

    cands = build_turn_candidates(systems, movements, Config())
    cand_by_bar = {c.cut_after_bar: c for c in cands if c.cut_after_bar > 0}
    assert cand_by_bar[28].next_starts_note_then_rest is True
    assert cand_by_bar[29].combined_rest_beats >= 9.0

    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_high_curved", dpi="auto")
    assert rep["turns"][0]["cut_after_bar"] in (29, 30, 31)
    assert rep["turns"][0]["cut_after_bar"] != 28
    assert Path(rep["output_pdf"]).is_file()


def test_dp_diagnostics_and_poor_or_bad_alternatives_reported(tmp_path: Path) -> None:
    """DP reports full/short/4-line/shrunk candidates scored and +/-1-page why_lost for poor/bad turns."""
    # Continuous playing across 16 systems with one whole-bar rest (2.4s, 'poor') on line 5
    # and one weak short_rest on line 9 -> exercises full, short, 4-line, and +/-1-page reporting.
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(16)]
    specs[4][3] = {"kind": "whole_rest"}
    specs[8][3] = {"kind": "short_rest"}

    pdf_path = tmp_path / "dp_diag_poor_bad.pdf"
    _render_vector_score_pdf(
        pdf_path, specs, systems_per_page=8, time_sig="4/4", system_tempos={0: "Presto"}
    )

    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_dp_diag", dpi="auto")
    diag = rep["dp_diagnostics"]
    assert diag["transitions_scored"] > 0
    assert diag["full_100_scored"] > 0
    assert diag["four_line_scored"] > 0
    assert diag["short_100_scored"] > 0

    # Because no 'good' (>=4.5s) turn exists anywhere in this part, Turn 1 is bad/poor and has +/-1-page info
    pb_alts = rep["poor_or_bad_alternatives"]
    assert len(pb_alts) >= 1
    first_pb = pb_alts[0]
    assert first_pb["turn_grade"] in ("poor", "bad")
    assert first_pb["best_alternative"] is not None
    assert first_pb["best_alternative"]["why_lost"]

    md_text = Path(rep["report_md"]).read_text(encoding="utf-8")
    assert "DP candidates scored:" in md_text
    assert "## Poor & Bad Turn Alternatives (±1 Page)" in md_text
    assert first_pb["best_alternative"]["fix_directive"] in md_text

    # Also confirm shrunk candidates are scored whenever shrinking to reach a better grade is evaluated
    specs_sh = [[{"kind": "busy"} for _ in range(4)] for _ in range(16)]
    specs_sh[9][2] = {"kind": "whole_rest"}
    specs_sh[9][3] = {"kind": "whole_rest"}
    pdf_sh = tmp_path / "dp_diag_shrink.pdf"
    _render_vector_score_pdf(pdf_sh, specs_sh, systems_per_page=8, time_sig="4/4")
    rep_sh = run_pipeline(pdf_sh, out_dir=tmp_path / "out_dp_shrink", dpi="auto")
    assert rep_sh["dp_diagnostics"]["shrunk_scored"] > 0


def test_full_bar_rest_beats_sub_beat_turn_even_with_shrink_and_fullness(
    tmp_path: Path,
) -> None:
    """A full-bar rest at fast tempo beats a <1-beat turn even when needing slight shrink or fuller/shorter fit."""
    cfg = Config()

    # Case A: Presto 2/4 (176 BPM -> 1 bar = 0.68s, <1 beat = 0.17s).
    # Line 9 (100% full) has a sub-beat (~0.5b) rest; Line 10 (needs slight shrink ~93%) has a full 2/4 bar rest.
    specs_a = [[{"kind": "busy"} for _ in range(4)] for _ in range(16)]
    specs_a[8][3] = {"kind": "sub_beat_rest"}  # bar 36: ~0.5b (bad)
    specs_a[9][3] = {"kind": "whole_rest"}     # bar 40: 2.0b = full bar rest (poor)

    pdf_a = tmp_path / "presto_shrink_full_bar.pdf"
    _render_vector_score_pdf(
        pdf_a, specs_a, systems_per_page=8, time_sig="2/4", system_tempos={0: "Presto"}
    )
    _, syss_a, mvts_a = _analyze_score(pdf_a)
    cands_a = build_turn_candidates(syss_a, mvts_a, cfg)
    c_sub = next(c for c in cands_a if c.cut_after_bar == 36)
    c_full = next(c for c in cands_a if c.cut_after_bar == 40)
    assert c_sub.turn_grade == "bad"
    assert c_full.turn_grade == "poor"
    max_shrink_cost = abs(cfg.penalty_scaled_page_base + cfg.penalty_scale_below_one * 0.10)
    max_fullness_cost = abs(cfg.empty_line_penalties[-1])
    assert (c_full.score - c_sub.score) > (max_shrink_cost + max_fullness_cost)

    rep_a = run_pipeline(pdf_a, out_dir=tmp_path / "out_presto_shrink", dpi="auto")
    assert rep_a["turns"][0]["cut_after_bar"] == 40
    assert rep_a["pages"][0]["scale"] >= 0.90 and (
        rep_a["pages"][0]["scale"] < 1.0 or "compression" in rep_a["pages"][0]
    )  # or closer lines at 100%

    # Case B: Line 7 has a full-bar rest in Presto 2/4; fuller Line 9 has only a sub-beat (~0.5b) rest.
    specs_b = [[{"kind": "busy"} for _ in range(4)] for _ in range(14)]
    specs_b[6][3] = {"kind": "whole_rest"}     # bar 28 (line 7): full bar rest (poor)
    specs_b[8][3] = {"kind": "sub_beat_rest"}  # bar 36 (line 9): <1-beat rest (bad)

    pdf_b = tmp_path / "presto_fullness_full_bar.pdf"
    _render_vector_score_pdf(
        pdf_b, specs_b, systems_per_page=8, time_sig="2/4", system_tempos={0: "Presto"}
    )
    rep_b = run_pipeline(pdf_b, out_dir=tmp_path / "out_presto_full", dpi="auto")
    assert rep_b["turns"][0]["cut_after_bar"] == 28


def test_avoids_single_bar_orphan_line_when_better_turn_exists_earlier(tmp_path: Path) -> None:
    """Auto mode avoids cutting after bar 1 of a system (single-bar half-line orphan) when an earlier turn fits cleanly."""
    # Capacity at 100% is 9 lines.
    # Line 9 bar 1 (bar 33, m_idx=0) has a whole_rest -> cutting there ends p.1 with a single bar alone on line 9.
    # Line 7 bar 4 (bar 28, full line) has an equal whole_rest 2 lines earlier without creating a 1-bar orphan.
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(14)]
    specs[6][3] = {"kind": "whole_rest"}  # bar 28: end of line 7 (clean full line)
    specs[8][0] = {"kind": "whole_rest"}  # bar 33: 1st bar of line 9 (would be 1-bar orphan half-line)

    pdf_path = tmp_path / "avoid_orphan_line.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig="4/4")

    _, systems, movements = _analyze_score(pdf_path)
    cands = build_turn_candidates(systems, movements, Config())
    c28 = next(c for c in cands if c.cut_after_bar == 28)
    c33 = next(c for c in cands if c.cut_after_bar == 33)
    assert "single_bar_orphan_line" in c33.flags
    assert c33.is_single_bar_orphan is True
    assert "single_bar_orphan_line" not in c28.flags
    assert c28.is_single_bar_orphan is False

    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_no_orphan", dpi="auto")
    assert rep["turns"][0]["cut_after_bar"] == 28
    assert rep["turns"][0]["mid_line"] is False


def test_grade_turn_five_tier_boundaries_and_hazard_override(tmp_path: Path) -> None:
    """5-tier grade boundaries at 1, 2, 3, and 5 s, plus hazard overrides on multi-second rests."""
    cfg = Config()
    cases = [
        (0.0, "bad", 0),
        (0.99, "bad", 0),
        (1.0, "poor", 1),
        (1.99, "poor", 1),
        (2.0, "ok", 2),
        (2.99, "ok", 2),
        (3.0, "good", 3),
        (4.99, "good", 3),
        (5.0, "excellent", 4),
        (9.5, "excellent", 4),
    ]
    for secs, exp_lbl, exp_rank in cases:
        lbl, rank = grade_turn(
            secs,
            is_mvt_end=False,
            is_piece_end=False,
            slur_cross=False,
            pickup_end=False,
            has_fermata=False,
            cfg=cfg,
            combined_beats=2.0,
            beats_per_bar=4.0,
        )
        assert (lbl, rank) == (exp_lbl, exp_rank), secs

    # A 4.0s rest with a slur crossing or pickup is lowered for the hazard, not rest length
    assert grade_turn(
        4.0,
        is_mvt_end=False,
        is_piece_end=False,
        slur_cross=True,
        pickup_end=False,
        has_fermata=False,
        cfg=cfg,
        combined_beats=6.0,
        beats_per_bar=4.0,
    ) == ("bad", 0)

    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(12)]
    specs[5][2] = {"kind": "low_pickup"}
    specs[5][3] = {"kind": "whole_rest"}
    specs[6][0] = {"kind": "whole_rest"}
    pdf_path = tmp_path / "hazard_multibar.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig="4/4")
    _, systems, movements = _analyze_score(pdf_path)
    cands = build_turn_candidates(systems, movements, cfg)
    c_pick = next(c for c in cands if c.cut_after_bar == 23)
    assert c_pick.silence_seconds >= 4.5
    assert c_pick.turn_grade == "bad"
    assert "pickup" in c_pick.reason.lower()


def test_avoids_mid_line_short_rest_two_bar_fragment(tmp_path: Path) -> None:
    """Mid-line cut on a very short rest leaving a 2-bar fragment is avoided when a full-line turn exists."""
    # Capacity is 9 lines. Line 9 bar 2 (bar 34, 2 bars on line) has a tiny 1-beat short_rest.
    # Line 8 bar 4 (bar 32, full line) has an equal short_rest without leaving a 2-bar mid-line fragment.
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(15)]
    specs[7][3] = {"kind": "short_rest"}   # bar 32: full line (line 8)
    specs[8][1] = {"kind": "short_rest"}   # bar 34: 2-bar mid-line fragment on line 9

    pdf_path = tmp_path / "avoid_2bar_fragment.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig="4/4")

    _, systems, movements = _analyze_score(pdf_path)
    cands = build_turn_candidates(systems, movements, Config())
    c34 = next(c for c in cands if c.cut_after_bar == 34)
    assert c34.is_fragment_mid_line is True

    rep = run_pipeline(pdf_path, out_dir=tmp_path / "out_no_2bar_frag", dpi="auto")
    assert rep["turns"][0]["cut_after_bar"] != 34


def test_weak_turn_merges_with_next_page_at_90_pct_and_prefers_fuller_pages(tmp_path: Path) -> None:
    """Weak-turn pages merge forward at >=90% when turns improve, and equal quality prefers fuller pages."""
    # 14 systems total: line 5 has a weak short_rest ('bad'), line 10 (fits at ~93% >= 90%) has a 2-bar
    # rest ('good'), lines 11..14 finish the piece. Rather than accepting the weak turn at bar 20 (3 pages),
    # planner merges page 1+2 at >= 90% so the turn moves further on to bar 40 (2 fuller pages).
    specs_merge = [[{"kind": "busy"} for _ in range(4)] for _ in range(14)]
    specs_merge[4][3] = {"kind": "short_rest"}   # bar 20: very weak 1b rest (bad)
    specs_merge[9][2] = {"kind": "whole_rest"}   # bars 39-40: 4.8s good rest (line 10, >= 90% merge)
    specs_merge[9][3] = {"kind": "whole_rest"}

    pdf_merge = tmp_path / "merge_weak_page.pdf"
    _render_vector_score_pdf(pdf_merge, specs_merge, systems_per_page=8, time_sig="4/4")
    rep_merge = run_pipeline(pdf_merge, out_dir=tmp_path / "out_merge_weak", dpi="auto")
    assert rep_merge["output_pages"] == 2
    assert rep_merge["turns"][0]["cut_after_bar"] == 40
    assert rep_merge["turns"][0]["turn_grade"] == "good"
    assert rep_merge["min_observed_scale"] >= 0.90

    # Equal-quality turns at line 5 (short page) vs line 9 (full page): prefers fuller page (9 lines).
    specs_full = [[{"kind": "busy"} for _ in range(4)] for _ in range(15)]
    specs_full[4][2] = {"kind": "whole_rest"}
    specs_full[4][3] = {"kind": "whole_rest"}  # bar 20: 4.8s good on line 5
    specs_full[8][2] = {"kind": "whole_rest"}
    specs_full[8][3] = {"kind": "whole_rest"}  # bar 36: 4.8s good on full line 9

    pdf_full = tmp_path / "prefer_fuller_equal.pdf"
    _render_vector_score_pdf(pdf_full, specs_full, systems_per_page=8, time_sig="4/4")
    rep_full = run_pipeline(pdf_full, out_dir=tmp_path / "out_prefer_full", dpi="auto")
    assert rep_full["output_pages"] == 2
    assert rep_full["pages"][0]["line_count"] == 9
    assert rep_full["turns"][0]["cut_after_bar"] == 36
