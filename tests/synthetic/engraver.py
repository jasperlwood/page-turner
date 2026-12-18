"""Deterministic .mscx parser and pure-Python PyMuPDF synthetic sheet-music engraver.

Uses MuseScore CLI if already installed on the machine; otherwise falls back to
pure-Python PyMuPDF vector engraving so synthetic tests run anywhere without
requiring MuseScore 4 installation.
"""

from __future__ import annotations

import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pymupdf


@dataclass
class SynthMeasure:
    durations: list[str] = field(default_factory=list)
    has_rest: bool = False
    is_whole_rest: bool = False
    multibar_count: int = 1
    clef: str | None = None
    key_sig: int | None = None
    time_sig: tuple[int, int] | None = None
    start_repeat: bool = False
    end_repeat: bool = False
    barline_kind: str = "single"  # "single", "double", "end"
    has_fermata: bool = False
    line_break: bool = False
    page_break: bool = False
    section_break: bool = False


def find_musescore_cli() -> str | None:
    """Return path to installed MuseScore CLI if already present, else None."""
    for name in ("MuseScore4", "MuseScore3", "mscore", "mscore4"):
        found = shutil.which(name)
        if found:
            return found
    for candidate in (
        Path(r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe"),
        Path(r"C:\Program Files\MuseScore 3\bin\MuseScore3.exe"),
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def parse_mscx(mscx_path: Path) -> tuple[str, list[SynthMeasure]]:
    """Parse an uncompressed MuseScore .mscx XML file into title and measures."""
    tree = ET.parse(str(mscx_path))
    root = tree.getroot()
    title = "Synthetic Study"
    for mt in root.findall(".//metaTag"):
        if mt.attrib.get("name") == "workTitle" and mt.text:
            title = mt.text.strip()
            break

    measures: list[SynthMeasure] = []
    for m_el in root.findall(".//Staff/Measure"):
        sm = SynthMeasure()
        if "section" in m_el.attrib:
            sm.section_break = True
        if m_el.find("startRepeat") is not None:
            sm.start_repeat = True
        if m_el.find("endRepeat") is not None:
            sm.end_repeat = True
        lb = m_el.find("LayoutBreak")
        if lb is not None:
            sub = lb.findtext("subtype", "")
            if sub == "line":
                sm.line_break = True
            elif sub == "page":
                sm.page_break = True

        voice = m_el.find("voice")
        if voice is not None:
            clef_el = voice.find("Clef")
            if clef_el is not None:
                c_txt = clef_el.findtext("concertClefType", "G")
                sm.clef = {"G": "treble", "C3": "alto", "F": "bass"}.get(c_txt, "treble")
            ks_el = voice.find("KeySig")
            if ks_el is not None:
                sm.key_sig = int(ks_el.findtext("accidental", "0"))
            ts_el = voice.find("TimeSig")
            if ts_el is not None:
                sm.time_sig = (
                    int(ts_el.findtext("sigN", "4")),
                    int(ts_el.findtext("sigD", "4")),
                )
            if voice.find("Fermata") is not None:
                sm.has_fermata = True
            bl_el = voice.find("BarLine")
            if bl_el is not None:
                sm.barline_kind = bl_el.findtext("subtype", "single")

            for child in voice:
                if child.tag == "Chord":
                    dt = child.findtext("durationType", "quarter")
                    sm.durations.append(dt)
                elif child.tag == "Rest":
                    sm.has_rest = True
                    mm = child.findtext("multiMeasureRest")
                    dt = child.findtext("durationType", "measure")
                    if mm is not None:
                        sm.multibar_count = max(2, int(mm))
                    elif dt == "measure":
                        sm.is_whole_rest = True
                    else:
                        sm.durations.append(f"rest_{dt}")

        measures.append(sm)
    return (title, measures)


def _draw_clef(page: pymupdf.Page, clef: str, x: float, y0: float, s: float) -> float:
    """Draw a vector treble, alto, or bass clef; returns width consumed."""
    shape = page.new_shape()
    if clef == "treble":
        cx = x + 0.85 * s
        # Tall vertical spine + upper loop above y0 + lower belly & tail below y4
        shape.draw_line(pymupdf.Point(cx, y0 - 1.3 * s), pymupdf.Point(cx, y0 + 5.1 * s))
        shape.draw_oval(pymupdf.Rect(cx - 0.1 * s, y0 - 1.3 * s, cx + 0.55 * s, y0 - 0.1 * s))
        shape.draw_oval(pymupdf.Rect(cx - 0.55 * s, y0 + 1.8 * s, cx + 0.65 * s, y0 + 3.9 * s))
        shape.draw_circle(pymupdf.Point(cx - 0.25 * s, y0 + 5.1 * s), 0.18 * s)
        shape.finish(color=(0, 0, 0), width=max(0.8, 0.12 * s))
        shape.commit()
        return 1.9 * s
    if clef == "alto":
        shape.draw_line(pymupdf.Point(x + 0.2 * s, y0), pymupdf.Point(x + 0.2 * s, y0 + 4.0 * s))
        shape.draw_line(pymupdf.Point(x + 0.5 * s, y0), pymupdf.Point(x + 0.5 * s, y0 + 4.0 * s))
        shape.draw_oval(pymupdf.Rect(x + 0.65 * s, y0 + 0.1 * s, x + 1.55 * s, y0 + 1.95 * s))
        shape.draw_oval(pymupdf.Rect(x + 0.65 * s, y0 + 2.05 * s, x + 1.55 * s, y0 + 3.9 * s))
        shape.finish(color=(0, 0, 0), width=max(1.0, 0.18 * s))
        shape.commit()
        return 1.8 * s
    # bass clef
    shape.draw_circle(pymupdf.Point(x + 0.5 * s, y0 + 1.0 * s), 0.35 * s)
    shape.draw_bezier(
        pymupdf.Point(x + 0.5 * s, y0 + 0.65 * s),
        pymupdf.Point(x + 1.45 * s, y0 + 0.3 * s),
        pymupdf.Point(x + 1.35 * s, y0 + 2.5 * s),
        pymupdf.Point(x + 0.2 * s, y0 + 3.3 * s),
    )
    shape.draw_circle(pymupdf.Point(x + 1.55 * s, y0 + 0.5 * s), 0.14 * s)
    shape.draw_circle(pymupdf.Point(x + 1.55 * s, y0 + 1.5 * s), 0.14 * s)
    shape.finish(color=(0, 0, 0), fill=(0, 0, 0), width=max(0.9, 0.14 * s))
    shape.commit()
    return 1.9 * s


def _draw_keysig(page: pymupdf.Page, key_acc: int, x: float, y0: float, s: float) -> float:
    """Draw sharp (+) or flat (-) key signature accidentals; returns width."""
    if key_acc == 0:
        return 0.0
    count = abs(key_acc)
    is_sharp = key_acc > 0
    sharp_offsets = (0.0, 1.5, -0.5, 1.0, 2.5, 0.5, 2.0)
    flat_offsets = (2.0, 0.5, 2.5, 1.0, 3.0, 1.5, 3.5)
    dx = 0.0
    for k in range(min(7, count)):
        gx = x + dx
        shape = page.new_shape()
        if is_sharp:
            gy = y0 + sharp_offsets[k] * s
            shape.draw_line(pymupdf.Point(gx + 0.15 * s, gy - 0.9 * s), pymupdf.Point(gx + 0.15 * s, gy + 0.9 * s))
            shape.draw_line(pymupdf.Point(gx + 0.50 * s, gy - 0.9 * s), pymupdf.Point(gx + 0.50 * s, gy + 0.9 * s))
            shape.draw_line(pymupdf.Point(gx, gy - 0.25 * s), pymupdf.Point(gx + 0.65 * s, gy - 0.40 * s))
            shape.draw_line(pymupdf.Point(gx, gy + 0.30 * s), pymupdf.Point(gx + 0.65 * s, gy + 0.15 * s))
            shape.finish(color=(0, 0, 0), width=max(0.7, 0.10 * s))
            shape.commit()
            dx += 0.80 * s
        else:
            gy = y0 + flat_offsets[k] * s
            shape.draw_line(pymupdf.Point(gx + 0.15 * s, gy - 1.2 * s), pymupdf.Point(gx + 0.15 * s, gy + 0.45 * s))
            shape.draw_oval(pymupdf.Rect(gx + 0.15 * s, gy - 0.25 * s, gx + 0.65 * s, gy + 0.45 * s))
            shape.finish(color=(0, 0, 0), width=max(0.7, 0.10 * s))
            shape.commit()
            dx += 0.78 * s
    return dx + 0.2 * s


def _draw_measure_contents(
    page: pymupdf.Page,
    m: SynthMeasure,
    x0: float,
    x1: float,
    y0: float,
    s: float,
    multibar_numeral: str | None = None,
) -> None:
    """Draw rests, multi-bar rests, notes, beams, and fermatas inside [x0, x1].

    `multibar_numeral` replaces the count printed over a multi-bar rest ("" prints none)."""
    mw = x1 - x0
    shape = page.new_shape()

    if m.multibar_count >= 2:
        # Multi-bar H-bar centered on line 3 (y0 + 2s) + bold numeral above staff
        bar_w = min(0.55 * mw, 2.8 * s)
        bx0 = 0.5 * (x0 + x1) - 0.5 * bar_w
        bx1 = bx0 + bar_w
        y2 = y0 + 2.0 * s
        shape.draw_rect(pymupdf.Rect(bx0, y2 - 0.30 * s, bx1, y2 + 0.30 * s))
        shape.draw_line(pymupdf.Point(bx0, y0 + 1.0 * s), pymupdf.Point(bx0, y0 + 3.0 * s))
        shape.draw_line(pymupdf.Point(bx1, y0 + 1.0 * s), pymupdf.Point(bx1, y0 + 3.0 * s))
        shape.finish(color=(0, 0, 0), fill=(0, 0, 0), width=max(0.8, 0.12 * s))
        shape.commit()
        numeral = str(m.multibar_count) if multibar_numeral is None else multibar_numeral
        if numeral:
            # Centre the whole numeral (1 or 2 digits) over the H-bar
            tw = pymupdf.get_text_length(numeral, fontname="tibo", fontsize=2.45 * s)
            page.insert_text(
                pymupdf.Point(0.5 * (x0 + x1) - 0.5 * tw, y0 - 0.75 * s),
                numeral,
                fontname="tibo",
                fontsize=2.45 * s,
                color=(0, 0, 0),
            )
        return

    if m.is_whole_rest:
        rw = 1.0 * s
        rx0 = 0.5 * (x0 + x1) - 0.5 * rw
        y1 = y0 + 1.0 * s
        shape.draw_rect(pymupdf.Rect(rx0, y1, rx0 + rw, y1 + 0.48 * s))
        shape.finish(color=(0, 0, 0), fill=(0, 0, 0))
        shape.commit()
        return

    # Draw notes / trailing rests
    items = m.durations or ["quarter", "quarter", "half"]
    n_it = len(items)
    step = mw / float(n_it + 1)
    note_positions: list[tuple[float, float, str]] = []
    for idx, dur in enumerate(items):
        nx = x0 + (idx + 1) * step
        if dur.startswith("rest_"):
            # Simple quarter/half rest block
            if dur == "rest_half":
                shape.draw_rect(pymupdf.Rect(nx - 0.45 * s, y0 + 1.52 * s, nx + 0.45 * s, y0 + 2.0 * s))
            else:
                shape.draw_rect(pymupdf.Rect(nx - 0.20 * s, y0 + 1.1 * s, nx + 0.20 * s, y0 + 2.7 * s))
            continue

        ny = y0 + (1.5 + 0.5 * ((idx % 3) - 1)) * s
        if dur in ("whole", "half"):
            shape.draw_oval(pymupdf.Rect(nx - 0.52 * s, ny - 0.36 * s, nx + 0.52 * s, ny + 0.36 * s))
            if dur == "half":
                shape.draw_line(pymupdf.Point(nx + 0.50 * s, ny), pymupdf.Point(nx + 0.50 * s, ny - 2.6 * s))
        else:
            shape.draw_oval(pymupdf.Rect(nx - 0.45 * s, ny - 0.33 * s, nx + 0.45 * s, ny + 0.33 * s))
            note_positions.append((nx, ny, dur))
        if dur in ("quarter", "eighth", "16th"):
            shape.draw_line(pymupdf.Point(nx + 0.42 * s, ny), pymupdf.Point(nx + 0.42 * s, ny - 2.5 * s))

    shape.finish(color=(0, 0, 0), fill=None, width=max(0.8, 0.12 * s))
    shape.commit()

    # Fill solid noteheads for quarter/8th/16th
    fill_shape = page.new_shape()
    for nx, ny, dur in note_positions:
        fill_shape.draw_oval(pymupdf.Rect(nx - 0.44 * s, ny - 0.32 * s, nx + 0.44 * s, ny + 0.32 * s))
    fill_shape.finish(color=(0, 0, 0), fill=(0, 0, 0))
    fill_shape.commit()

    # Beam consecutive 8th / 16th notes
    beam_notes = [(nx, ny, dur) for nx, ny, dur in note_positions if dur in ("eighth", "16th")]
    if len(beam_notes) >= 2:
        b_shape = page.new_shape()
        bx0 = beam_notes[0][0] + 0.42 * s
        bx1 = beam_notes[-1][0] + 0.42 * s
        by = min(ny for _, ny, _ in beam_notes) - 2.5 * s
        b_shape.draw_rect(pymupdf.Rect(bx0, by, bx1, by + 0.36 * s))
        if any(d == "16th" for _, _, d in beam_notes):
            b_shape.draw_rect(pymupdf.Rect(bx0, by + 0.55 * s, bx1, by + 0.91 * s))
        b_shape.finish(color=(0, 0, 0), fill=(0, 0, 0))
        b_shape.commit()

    if m.has_fermata:
        fx = 0.5 * (x0 + x1)
        fy = y0 - 1.1 * s
        f_shape = page.new_shape()
        f_shape.draw_bezier(
            pymupdf.Point(fx - 0.85 * s, fy + 0.45 * s),
            pymupdf.Point(fx - 0.45 * s, fy - 0.45 * s),
            pymupdf.Point(fx + 0.45 * s, fy - 0.45 * s),
            pymupdf.Point(fx + 0.85 * s, fy + 0.45 * s),
        )
        f_shape.draw_circle(pymupdf.Point(fx, fy + 0.32 * s), 0.14 * s)
        f_shape.finish(color=(0, 0, 0), width=max(0.8, 0.12 * s))
        f_shape.commit()


def _draw_barline(
    page: pymupdf.Page,
    x: float,
    y0: float,
    s: float,
    kind: str,
    start_repeat: bool = False,
    end_repeat: bool = False,
) -> None:
    shape = page.new_shape()
    y4 = y0 + 4.0 * s
    if start_repeat and end_repeat:
        # Back-to-back repeat as engraved: dots, thin, thick, thin, dots
        shape.draw_line(pymupdf.Point(x - 0.55 * s, y0), pymupdf.Point(x - 0.55 * s, y4))
        shape.draw_line(pymupdf.Point(x + 0.55 * s, y0), pymupdf.Point(x + 0.55 * s, y4))
        shape.finish(color=(0, 0, 0), width=max(0.8, 0.12 * s))
        shape.commit()
        r_shape = page.new_shape()
        r_shape.draw_rect(pymupdf.Rect(x - 0.2 * s, y0, x + 0.2 * s, y4))
        for dx in (-0.95 * s, 0.95 * s):
            r_shape.draw_circle(pymupdf.Point(x + dx, y0 + 1.5 * s), 0.14 * s)
            r_shape.draw_circle(pymupdf.Point(x + dx, y0 + 2.5 * s), 0.14 * s)
        r_shape.finish(color=(0, 0, 0), fill=(0, 0, 0))
        r_shape.commit()
        return
    if kind == "end":
        shape.draw_line(pymupdf.Point(x - 0.38 * s, y0), pymupdf.Point(x - 0.38 * s, y4))
        shape.finish(color=(0, 0, 0), width=max(0.8, 0.12 * s))
        shape.commit()
        thick = page.new_shape()
        thick.draw_rect(pymupdf.Rect(x - 0.18 * s, y0, x + 0.25 * s, y4))
        thick.finish(color=(0, 0, 0), fill=(0, 0, 0))
        thick.commit()
    elif kind == "double":
        shape.draw_line(pymupdf.Point(x - 0.25 * s, y0), pymupdf.Point(x - 0.25 * s, y4))
        shape.draw_line(pymupdf.Point(x + 0.10 * s, y0), pymupdf.Point(x + 0.10 * s, y4))
        shape.finish(color=(0, 0, 0), width=max(0.8, 0.12 * s))
        shape.commit()
    else:
        shape.draw_line(pymupdf.Point(x, y0), pymupdf.Point(x, y4))
        shape.finish(color=(0, 0, 0), width=max(0.8, 0.12 * s))
        shape.commit()

    if end_repeat:
        r_shape = page.new_shape()
        r_shape.draw_rect(pymupdf.Rect(x - 0.25 * s, y0, x + 0.15 * s, y4))
        r_shape.draw_circle(pymupdf.Point(x - 0.65 * s, y0 + 1.5 * s), 0.14 * s)
        r_shape.draw_circle(pymupdf.Point(x - 0.65 * s, y0 + 2.5 * s), 0.14 * s)
        r_shape.finish(color=(0, 0, 0), fill=(0, 0, 0))
        r_shape.commit()
    if start_repeat:
        r_shape = page.new_shape()
        r_shape.draw_rect(pymupdf.Rect(x - 0.15 * s, y0, x + 0.25 * s, y4))
        r_shape.draw_circle(pymupdf.Point(x + 0.65 * s, y0 + 1.5 * s), 0.14 * s)
        r_shape.draw_circle(pymupdf.Point(x + 0.65 * s, y0 + 2.5 * s), 0.14 * s)
        r_shape.finish(color=(0, 0, 0), fill=(0, 0, 0))
        r_shape.commit()


def engrave_mscx_to_pdf(
    mscx_path: Path,
    out_pdf_path: Path,
    target_dpi: int | None = None,
    add_fake_pencil: bool = False,
    add_cover_page: bool = False,
    add_page_chrome: bool = False,
    skew_deg: float = 0.0,
    override_bar_numbers: dict[int, int] | None = None,
    multibar_numerals: dict[int, str] | None = None,
) -> Path:
    """Engrave an `.mscx` file into a PDF at `out_pdf_path`.

    Uses MuseScore CLI if installed; otherwise uses deterministic PyMuPDF vector
    engraving. If `target_dpi` is provided, rasterizes and embeds at that native
    DPI so `--dpi auto` exercises exact resolution independence.
    `multibar_numerals` maps a multi-bar rest's real count to the numeral drawn over it
    ("" draws none), to simulate a misread or missing count.
    """
    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    mscore = find_musescore_cli()
    if (
        mscore is not None
        and not add_fake_pencil
        and not add_cover_page
        and not add_page_chrome
        and skew_deg == 0.0
        and target_dpi is None
        and override_bar_numbers is None
        and multibar_numerals is None
    ):
        res = subprocess.run(
            [mscore, "-o", str(out_pdf_path), str(mscx_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and out_pdf_path.is_file():
            return out_pdf_path

    title, measures = parse_mscx(mscx_path)
    page_w, page_h = 612.0, 792.0  # US Letter portrait in pt
    s = 4.5  # staff space in pt (~18.75 px at 300 dpi, ~4.5 px at 72 dpi -> wait: use larger s!)
    # Use realistic Henle-scale staff space (~5.0 pt = 20.8 px @ 300 dpi, ~5.0 px @ 72 dpi;
    # or 1850x2441 pt scaled -> let's use s = 5.5 pt so at 72 dpi s >= 5.5 px, at 300 dpi s = 22.9 px)
    s = 6.0

    # Group measures into pages and systems
    pages_sys: list[list[list[SynthMeasure]]] = [[]]
    cur_sys: list[SynthMeasure] = []
    for idx, m in enumerate(measures):
        if m.section_break and cur_sys:
            pages_sys[-1].append(cur_sys)
            cur_sys = []
            pages_sys.append([])
        cur_sys.append(m)
        if m.page_break:
            pages_sys[-1].append(cur_sys)
            cur_sys = []
            pages_sys.append([])
        elif m.line_break or len(cur_sys) >= 4:
            pages_sys[-1].append(cur_sys)
            cur_sys = []
    if cur_sys:
        pages_sys[-1].append(cur_sys)
    pages_sys = [p for p in pages_sys if p]

    vec_doc = pymupdf.open()
    cur_clef = "treble"
    cur_key = 0
    mvt_bar = 1
    global_sys_idx = 0
    staff_x0 = 46.0
    staff_x1 = page_w - 46.0

    if add_cover_page:
        cover = vec_doc.new_page(width=page_w, height=page_h)
        cover.insert_text(
            pymupdf.Point(0.5 * page_w - 75, 0.35 * page_h),
            "Violine",
            fontname="tibo",
            fontsize=22.0,
            color=(0, 0, 0),
        )
        cover.insert_text(
            pymupdf.Point(0.5 * page_w - 130, 0.43 * page_h),
            title,
            fontname="tiro",
            fontsize=18.0,
            color=(0, 0, 0),
        )
        cover.insert_text(
            pymupdf.Point(0.5 * page_w - 80, 0.50 * page_h),
            "Synthetic Composer",
            fontname="tiit",
            fontsize=14.0,
            color=(0, 0, 0),
        )

    for p_idx, sys_list in enumerate(pages_sys):
        page = vec_doc.new_page(width=page_w, height=page_h)
        y_cursor = 72.0
        if add_page_chrome:
            page_num_label = p_idx + (2 if add_cover_page else 1)
            page.insert_text(
                pymupdf.Point(0.5 * page_w - 30, 22.0),
                f"Violine   {page_num_label}",
                fontname="tiro",
                fontsize=10.0,
                color=(0, 0, 0),
            )
            page.insert_text(
                pymupdf.Point(0.5 * page_w - 35, page_h - 18.0),
                "Edition 123",
                fontname="tiro",
                fontsize=9.5,
                color=(0, 0, 0),
            )
        if p_idx == 0:
            page.insert_text(
                pymupdf.Point(0.5 * page_w - 110, 44.0),
                title,
                fontname="tiro",
                fontsize=14.0,
                color=(0, 0, 0),
            )
            y_cursor = 88.0

        for sys_i, sys_measures in enumerate(sys_list):
            # Apply section movement reset
            if sys_measures[0].section_break:
                mvt_bar = 1
                page.insert_text(
                    pymupdf.Point(staff_x0, y_cursor - 20.0),
                    "Movement II",
                    fontname="tibo",
                    fontsize=12.0,
                    color=(0, 0, 0),
                )
            for sm in sys_measures:
                if sm.clef is not None:
                    cur_clef = sm.clef
                if sm.key_sig is not None:
                    cur_key = sm.key_sig

            y0 = y_cursor
            # Draw 5 staff lines
            st_shape = page.new_shape()
            for k in range(5):
                ly = y0 + k * s
                st_shape.draw_line(pymupdf.Point(staff_x0, ly), pymupdf.Point(staff_x1, ly))
            st_shape.finish(color=(0, 0, 0), width=0.55)
            st_shape.commit()

            # Opening barline at staff_x0
            _draw_barline(page, staff_x0, y0, s, "single")

            if add_page_chrome and p_idx == 0 and sys_i == 0:
                page.insert_text(
                    pymupdf.Point(8.0, y0 + 2.5 * s),
                    "Violine",
                    fontname="tiro",
                    fontsize=9.5,
                    color=(0, 0, 0),
                )

            # Printed bar number at system start (if mvt_bar > 1 or overridden)
            printed_bn: int | None = mvt_bar if mvt_bar > 1 else None
            if override_bar_numbers is not None and global_sys_idx in override_bar_numbers:
                printed_bn = override_bar_numbers[global_sys_idx]
            if printed_bn is not None:
                page.insert_text(
                    pymupdf.Point(staff_x0, y0 - 1.85 * s),
                    str(printed_bn),
                    fontname="tiit",
                    fontsize=1.35 * s,
                    color=(0, 0, 0),
                )
            global_sys_idx += 1

            # Opening clef + key sig + optional time sig
            cx = staff_x0 + 0.4 * s
            cx += _draw_clef(page, cur_clef, cx, y0, s)
            cx += _draw_keysig(page, cur_key, cx, y0, s)
            if sys_measures[0].time_sig is not None:
                n_t, d_t = sys_measures[0].time_sig
                page.insert_text(pymupdf.Point(cx, y0 + 1.8 * s), str(n_t), fontname="tibo", fontsize=2.0 * s)
                page.insert_text(pymupdf.Point(cx, y0 + 3.8 * s), str(d_t), fontname="tibo", fontsize=2.0 * s)
                cx += 2.0 * s

            avail_w = staff_x1 - cx
            mw = avail_w / float(len(sys_measures))
            mx = cx
            for m_i, sm in enumerate(sys_measures):
                mx_next = staff_x1 if m_i == len(sys_measures) - 1 else (mx + mw)
                _draw_measure_contents(
                    page,
                    sm,
                    mx,
                    mx_next,
                    y0,
                    s,
                    multibar_numeral=(multibar_numerals or {}).get(sm.multibar_count),
                )
                # A start repeat right after an end repeat is drawn once, as a back-to-back repeat
                prev_end = m_i > 0 and sys_measures[m_i - 1].end_repeat
                if sm.start_repeat and not prev_end:
                    _draw_barline(page, mx, y0, s, "single", start_repeat=True)
                next_start = m_i + 1 < len(sys_measures) and sys_measures[m_i + 1].start_repeat
                _draw_barline(
                    page,
                    mx_next,
                    y0,
                    s,
                    sm.barline_kind,
                    start_repeat=bool(sm.end_repeat and next_start),
                    end_repeat=sm.end_repeat,
                )
                if add_fake_pencil and m_i == 0:
                    pshape = page.new_shape()
                    pshape.draw_line(
                        pymupdf.Point(mx + 0.5 * s, y0 - 0.8 * s),
                        pymupdf.Point(mx + 2.5 * s, y0 - 0.4 * s),
                    )
                    pshape.finish(color=(0.45, 0.45, 0.45), width=0.6)
                    pshape.commit()
                mvt_bar += sm.multibar_count
                mx = mx_next

            y_cursor += 62.0

    if target_dpi is None:
        vec_doc.save(str(out_pdf_path))
        vec_doc.close()
        return out_pdf_path

    # Rasterize each page at target_dpi and embed into a PDF of same pt size
    # so `--dpi auto` sees exact native resolution (72 vs 300 dpi).
    ras_doc = pymupdf.open()
    for page in vec_doc:
        pix = page.get_pixmap(dpi=target_dpi, colorspace=pymupdf.csGRAY)
        if skew_deg != 0.0:
            gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
            mat = cv2.getRotationMatrix2D((pix.width * 0.5, pix.height * 0.5), skew_deg, 1.0)
            rot = cv2.warpAffine(
                gray,
                mat,
                (pix.width, pix.height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=255,
            )
            ok, buf = cv2.imencode(".png", rot)
            if not ok:
                raise RuntimeError("Failed to encode skewed page PNG")
            stream = buf.tobytes()
        else:
            stream = pix.tobytes("png")
        out_p = ras_doc.new_page(width=page.rect.width, height=page.rect.height)
        out_p.insert_image(out_p.rect, stream=stream)
    vec_doc.close()
    ras_doc.save(str(out_pdf_path))
    ras_doc.close()
    return out_pdf_path
