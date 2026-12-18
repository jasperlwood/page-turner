"""Step 3: Rule-based musical symbol, rest, hold, beam, and clef/key detection."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
import pymupdf

from pageturner.barlines import (
    confirm_movement_starts,
    movement_start_candidates,
    read_number_from_crop,
)
from pageturner.config import Config
from pageturner.models import BBox, ClefKeyState, Measure, PageImage, System
from pageturner.staffs import binarize_gray, erase_staff_lines
from pageturner.tempo import (
    beat_unit_for_time_sig,
    detect_tempo_in_region,
    metronome_bpm_to_beat_bpm,
    mm_unit_in_quarters,
    quarter_bpm_to_beat_bpm,
)


class TimeSignatureError(RuntimeError):
    """Raised when a movement's opening time signature cannot be read."""

CUE_LABELS: tuple[str, ...] = (
    "Vla.",
    "Vla",
    "Vc.",
    "Vc",
    "Vcl.",
    "Vcl",
    "Br.",
    "Pno.",
    "Pno",
    "Klav.",
    "Klav",
    "Klavier",
    "Cemb.",
    "Ob.",
    "Ob",
    "Fl.",
    "Fl",
    "Cl.",
    "Cl",
    "Fg.",
    "Hn.",
    "Vln.",
    "Cello",
    "Viola",
    "Piano",
)
FAST_TEMPO_LABELS: tuple[str, ...] = (
    "Presto",
    "Allegro",
    "Vivace",
    "Animato",
    "Prestissimo",
    "Scherzo",
)
SLOW_TEMPO_LABELS: tuple[str, ...] = (
    "Adagio",
    "Largo",
    "Andante",
    "Lento",
    "Grave",
    "Meno",
    "Tempo",
)


@lru_cache(maxsize=512)
def _build_word_template(word: str, font_name: str = "tiro") -> np.ndarray:
    """Render a normalized tight crop template of a musical label using PyMuPDF."""
    doc = pymupdf.open()
    page = doc.new_page(width=240, height=72)
    page.insert_text((8, 52), word, fontname=font_name, fontsize=30, color=(0, 0, 0))
    pix = page.get_pixmap(dpi=144, colorspace=pymupdf.csGRAY)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    bw = (arr < 185).astype(np.uint8) * 255
    ys, xs = np.where(bw > 0)
    doc.close()
    if len(ys) == 0:
        return np.zeros((16, 16), dtype=np.uint8)
    return bw[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()


@lru_cache(maxsize=512)
def _build_word_template_meta(word: str, font_name: str = "tiro") -> tuple[int, int, float, np.ndarray] | None:
    """Cached float32 template and dimensions for fast label NCC matching."""
    tmpl = _build_word_template(word, font_name=font_name)
    t_h, t_w = tmpl.shape
    if t_h <= 0 or t_w <= 0:
        return None
    pad_t = tmpl.astype(np.float32)
    if float(pad_t.std()) < 1e-3:
        return None
    return (t_h, t_w, t_w / float(t_h), pad_t)


def _match_label_in_crop(
    gray_crop: np.ndarray,
    labels: tuple[str, ...],
    staff_space: float,
    font_styles: tuple[str, ...] = ("tiro", "tiit", "tibo"),
    min_score: float = 0.56,
    max_x_frac: float = 1.0,
) -> str | None:
    """Match isolated horizontal word clusters in `gray_crop` against word templates."""
    if gray_crop.size == 0 or gray_crop.shape[0] < 5 or gray_crop.shape[1] < 6:
        return None
    x_lim = max(6, int(round(gray_crop.shape[1] * max_x_frac)))
    sub_gray = gray_crop[:, :x_lim]
    bw = (sub_gray < 195).astype(np.uint8) * 255
    if int((bw > 0).sum()) < 8:
        return None

    k_w = max(2, int(round(0.40 * staff_space)))
    dil = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1)), iterations=1)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)

    best_label: str | None = None
    best_score = min_score
    for lbl in range(1, n_cc):
        cx, cy, cw, ch, _ = [int(v) for v in stats[lbl]]
        if ch < max(5, int(round(0.55 * staff_space))) or ch > int(round(2.4 * staff_space)):
            continue
        if cw < max(5, int(round(0.95 * staff_space))):
            continue
        if cy + ch >= sub_gray.shape[0] - 1:
            # Skip ink anchored directly onto the top/bottom staff border
            continue
        sub_bw = bw[cy : cy + ch, cx : cx + cw]
        ys, xs = np.where(sub_bw > 0)
        if len(ys) < 6:
            continue
        tight = sub_bw[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        th, tw = tight.shape
        if th < 5 or tw < 5:
            continue
        cand_aspect = tw / float(th)
        tight_f32 = tight.astype(np.float32)
        for word in labels:
            for font in font_styles:
                meta = _build_word_template_meta(word, font_name=font)
                if meta is None:
                    continue
                t_h, t_w, tmpl_aspect, pad_t = meta
                if not (0.55 * tmpl_aspect <= cand_aspect <= 1.75 * tmpl_aspect):
                    continue
                resized = cv2.resize(tight_f32, (t_w, t_h), interpolation=cv2.INTER_AREA)
                if float(resized.std()) < 1e-3:
                    continue
                pad_c = np.zeros((t_h + 2, t_w + 2), dtype=np.float32)
                pad_c[1:-1, 1:-1] = resized
                sc = float(cv2.matchTemplate(pad_c, pad_t, cv2.TM_CCOEFF_NORMED).max())
                if sc > best_score:
                    best_score = sc
                    best_label = word
    return best_label


def _parse_ts_nums(ts_label: str) -> tuple[int, int]:
    """Parse normalized time-signature string ('C', 'C|', '3/4', '6/8', ...) into (num, denom)."""
    if ts_label == "C":
        return (4, 4)
    if ts_label in ("C|", "Alla breve"):
        return (2, 2)
    if "/" in ts_label:
        parts = ts_label.split("/")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            return (int(parts[0]), int(parts[1]))
    return (4, 4)


def beats_per_bar_for_time_sig(num: int, denom: int) -> float:
    """Return real musical beats per bar (compound meters use dotted-quarter beat units)."""
    if denom == 8:
        if num in (6, 9, 12):
            return float(num) / 3.0
        return float(num) / 2.0
    if denom == 2:
        return float(num)
    if denom > 0:
        return float(num) * (4.0 / float(denom))
    return 4.0


def _quarter_to_beat_scale(num: int, denom: int) -> float:
    """Conversion factor from simple quarter-note units to beats in `(num, denom)`."""
    if denom == 8 and num in (6, 9, 12):
        return 2.0 / 3.0
    if denom == 2:
        return 0.5
    return 1.0


def _match_ts_digit(
    sub_bw: np.ndarray,
    allow_zero: bool,
) -> tuple[str, float]:
    """Match a single time-signature digit crop using Gaussian-blurred NCC + loop/gap tie-breaker."""
    from pageturner.barlines import match_digit_scores

    if sub_bw.size == 0 or sub_bw.shape[0] < 4 or sub_bw.shape[1] < 3:
        return ("?", 0.0)
    ch, cw = sub_bw.shape
    digits_pool = "0123456789" if allow_zero else "123456789"
    scores = match_digit_scores(
        sub_bw,
        font_styles=("tibo", "hebo", "tiro"),
        allowed_digits=digits_pool,
    )
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    if not ranked or ranked[0][1] < 0.42:
        return ("?", 0.0)
    best_d, best_sc = ranked[0]

    # Classical serif '3' has an open upper-left gap vs closed left loop on '8'
    if best_d == "8" and scores.get("3", 0.0) >= max(0.40, best_sc - 0.14):
        ul_patch = sub_bw[
            int(0.26 * ch) : max(int(0.26 * ch) + 1, int(0.45 * ch)),
            : max(2, int(0.28 * cw)),
        ]
        upper_left_fill = float((ul_patch > 0).mean()) if ul_patch.size > 0 else 1.0
        if upper_left_fill < 0.45:
            return ("3", float(scores["3"]))

    return (best_d, float(best_sc))


def _read_stacked_ts_number(
    clean_half: np.ndarray,
    s: float,
    x_group: list[tuple[int, int, int, int]],
    *,
    strict: bool = False,
) -> tuple[int, float, int, int] | None:
    """Match a 1- or 2-digit stacked time-signature numeral."""
    if not x_group or len(x_group) > 2:
        return None
    x_group.sort(key=lambda b: b[0])
    allow_zero = len(x_group) == 2
    min_ch = (1.25 * s) if strict else (0.95 * s)
    max_ch = (2.15 * s) if strict else (2.45 * s)
    min_sc = 0.56 if strict else 0.42
    digits: list[str] = []
    scores: list[float] = []
    for i_d, (cx, cy, cw, ch) in enumerate(x_group):
        if ch < min_ch or ch > max_ch or cw < 0.32 * s or cw > 2.2 * s:
            return None
        sub = clean_half[cy : cy + ch, cx : cx + cw]
        d, sc = _match_ts_digit(sub, allow_zero=(allow_zero and i_d > 0))
        if d == "?" or sc < min_sc:
            return None
        digits.append(d)
        scores.append(sc)
    val = int("".join(digits))
    gx0 = min(b[0] for b in x_group)
    gx1 = max(b[0] + b[2] for b in x_group)
    return (val, float(np.mean(scores)), gx0, gx1)


def _header_right_x(bw: np.ndarray, system: System, glyph_x1: float) -> float:
    """Right edge of the header box: 0.15 s past the last header glyph, but never closer than
    2 px to the next ink in the staff (a first-note accidental can sit 0.2 s after the clef)."""
    h, w = bw.shape
    s = system.staff_space
    pad = 0.15 * s
    xa = max(0, int(np.ceil(glyph_x1)))
    xb = min(w, int(np.ceil(glyph_x1 + pad)) + 3)
    ya = max(0, int(round(system.line_ys[0] - 0.30 * s)))
    yb = min(h, int(round(system.line_ys[4] + 0.30 * s)))
    if xb <= xa or yb <= ya + 6:
        return float(glyph_x1 + pad)
    sub = bw[ya:yb, xa:xb]
    dx = 0.5 * (xa + xb) - 0.5 * w
    nom_ys = tuple(ly + system.staff_slope * dx - ya for ly in system.line_ys)
    clean = erase_staff_lines(sub, _refine_local_line_ys(sub, nom_ys, s), s)
    ink_cols = np.flatnonzero((clean > 0).any(axis=0))
    if ink_cols.size:
        pad = min(pad, max(0.0, float(xa + int(ink_cols[0])) - 2.0 - glyph_x1))
    return float(glyph_x1 + pad)


def _first_ink_x_after(bw: np.ndarray, system: System, x_from: float, *, max_gap_s: float) -> float:
    """x of the first symbol inside the staff (staff lines erased) after `x_from`.

    Ink that touches `x_from` is taken as the end of the header and skipped up to the first
    clear gap. Returns `x_from` itself when nothing starts within `max_gap_s` staff spaces."""
    h, w = bw.shape
    s = system.staff_space
    xa = max(0, int(round(x_from)))
    xb = min(w, int(round(x_from + max_gap_s * s)))
    ya = max(0, int(round(system.line_ys[0] - 0.30 * s)))
    yb = min(h, int(round(system.line_ys[4] + 0.30 * s)))
    if xb <= xa + 2 or yb <= ya + 6:
        return float(x_from)
    sub = bw[ya:yb, xa:xb]
    dx = 0.5 * (xa + xb) - 0.5 * w
    nom_ys = tuple(ly + system.staff_slope * dx - ya for ly in system.line_ys)
    clean = erase_staff_lines(sub, _refine_local_line_ys(sub, nom_ys, s), s)
    tall_cols = (clean > 0).sum(axis=0) >= max(2, int(round(0.30 * s)))
    # Ink touching `x_from` continues the header (a clef tail past its box): skip it up to
    # the first clear gap of 0.25 s, then take the next symbol.
    gap = max(2, int(round(0.25 * s)))
    i = 0
    if tall_cols.size and tall_cols[0]:
        blank = 0
        while i < tall_cols.size and blank < gap:
            blank = 0 if tall_cols[i] else blank + 1
            i += 1
    idx = np.flatnonzero(tall_cols[i:])
    return float(xa + i + idx[0]) if idx.size else float(x_from)


def _refine_time_sig_line_ys(
    sub_bw: np.ndarray,
    nominal_rel_ys: tuple[float, ...],
    s: float,
) -> tuple[float, ...]:
    """Locate 5 staff lines in a padded time-signature crop, handling curved staves.

    A scanned staff can drift vertically by ~0.5-1.2 s near line ends. Finding the single rigid
    5-line vertical shift first prevents individual lines from collapsing onto neighbors."""
    h_sub, w_sub = sub_bw.shape
    if h_sub < 5 or w_sub < 2:
        return nominal_rel_ys
    row_sums = (sub_bw > 0).sum(axis=1)
    max_shift = int(round(1.25 * s))
    best_d = 0
    best_sc = -1.0
    for d in range(-max_shift, max_shift + 1):
        sc = 0.0
        for ly in nominal_rel_ys:
            r = int(round(ly + d))
            if 0 <= r < h_sub:
                sc += float(row_sums[r])
                if r > 0:
                    sc += 0.5 * float(row_sums[r - 1])
                if r + 1 < h_sub:
                    sc += 0.5 * float(row_sums[r + 1])
        sc -= 0.01 * abs(d)
        if sc > best_sc:
            best_sc = sc
            best_d = d
    r_ind = max(1, int(round(0.25 * s)))
    min_hits = 0.35 * w_sub
    refined: list[float] = []
    for ly in nominal_rel_ys:
        nom = int(round(ly + best_d))
        r0 = max(0, nom - r_ind)
        r1 = min(h_sub - 1, nom + r_ind)
        if r1 >= r0:
            win = row_sums[r0 : r1 + 1]
            best_off = int(np.argmax(win))
            if win[best_off] >= min_hits:
                refined.append(float(r0 + best_off))
                continue
        refined.append(float(ly + best_d))
    return tuple(refined)


def read_time_signature_in_window(
    gray: np.ndarray,
    bw: np.ndarray,
    system: System,
    x_start: float,
    x_end: float,
    *,
    strict_mid_measure: bool = False,
) -> tuple[str, float, float] | None:
    """Detect a stacked or C/C| time signature in `[x_start, x_end]`; returns `(label, beats_per_bar, x1)`."""
    h, w = bw.shape
    s = system.staff_space
    xa = max(0, int(round(x_start)))
    xb = min(w, int(round(x_end)))
    if xb <= xa + max(4, int(round(0.8 * s))):
        return None

    x_mid = 0.5 * (system.staff_x0 + system.staff_x1)
    dx = 0.5 * (xa + xb) - x_mid
    pad_y0 = max(0, int(round(system.line_ys[0] + system.staff_slope * dx - 1.40 * s)))
    pad_y1 = min(h, int(round(system.line_ys[4] + system.staff_slope * dx + 1.40 * s)))
    if pad_y1 <= pad_y0 + 6:
        return None

    pad_sub = bw[pad_y0:pad_y1, xa:xb]
    pad_nom_ys = tuple(ly + system.staff_slope * dx - pad_y0 for ly in system.line_ys)
    pad_rel_ys = _refine_time_sig_line_ys(pad_sub, pad_nom_ys, s)

    cy0 = max(0, int(round(pad_rel_ys[0] - 0.50 * s)))
    cy1 = min(pad_sub.shape[0], int(round(pad_rel_ys[4] + 0.50 * s)))
    if cy1 <= cy0 + 6:
        return None
    sub = pad_sub[cy0:cy1, :]
    rel_ys = tuple(ly - cy0 for ly in pad_rel_ys)
    clean = erase_staff_lines(sub, rel_ys, s, fit_line_thickness=True)

    frac = _read_stacked_fraction(clean, rel_ys, s, xa, strict_mid_measure)
    if frac is not None:
        return frac
    return _read_common_or_split(clean, rel_ys, s, xa, strict_mid_measure, raw=sub)


def _read_stacked_fraction(
    clean: np.ndarray,
    rel_ys: tuple[float, ...],
    s: float,
    xa: int,
    strict_mid_measure: bool,
) -> tuple[str, float, float] | None:
    """Stacked fractional time signature: top glyph around [y0..y2], bottom around [y2..y4]."""
    rel_y0, rel_y1, rel_y2, rel_y3, rel_y4 = rel_ys
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)

    # 1. Stacked fractional time signatures (top glyph around [y0..y2], bottom around [y2..y4])
    top_comps: list[tuple[int, int, int, int]] = []
    bot_comps: list[tuple[int, int, int, int]] = []
    min_d_h = max(5, int(round(1.05 * s)))
    max_d_h = int(round(2.40 * s))
    for lbl in range(1, n_cc):
        cx, cy, cw, ch, area = [int(v) for v in stats[lbl]]
        if not (min_d_h <= ch <= max_d_h and max(3, int(round(0.32 * s))) <= cw <= int(round(2.2 * s))):
            continue
        if area < max(6, int(round(0.18 * s * s))):
            continue
        mid_y = cy + 0.5 * ch
        if (rel_y0 - 0.35 * s) <= cy and (cy + ch) <= (rel_y2 + 0.38 * s) and mid_y < (rel_y2 - 0.12 * s):
            top_comps.append((cx, cy, cw, ch))
        elif (rel_y2 - 0.38 * s) <= cy and (cy + ch) <= (rel_y4 + 0.35 * s) and mid_y > (rel_y2 + 0.12 * s):
            bot_comps.append((cx, cy, cw, ch))

    def _group_h(comps: list[tuple[int, int, int, int]]) -> list[list[tuple[int, int, int, int]]]:
        comps_s = sorted(comps, key=lambda b: b[0])
        grps: list[list[tuple[int, int, int, int]]] = []
        for c in comps_s:
            if not grps or (c[0] - max(p[0] + p[2] for p in grps[-1])) > 0.55 * s:
                grps.append([c])
            else:
                grps[-1].append(c)
        return grps

    best_frac: tuple[str, float, float, float, float] | None = None
    center_tol = (0.55 * s) if strict_mid_measure else (0.95 * s)
    for tg in _group_h(top_comps):
        num_res = _read_stacked_ts_number(clean, s, tg, strict=strict_mid_measure)
        if num_res is None:
            continue
        num_val, n_sc, tx0, tx1 = num_res
        if not (1 <= num_val <= 16):
            continue
        tcx = 0.5 * (tx0 + tx1)
        for bg in _group_h(bot_comps):
            den_res = _read_stacked_ts_number(clean, s, bg, strict=strict_mid_measure)
            if den_res is None:
                continue
            den_val, d_sc, bx0, bx1 = den_res
            if den_val not in (1, 2, 4, 8, 16):
                continue
            bcx = 0.5 * (bx0 + bx1)
            if abs(tcx - bcx) > center_tol:
                continue
            if strict_mid_measure and min(tx0, bx0) > 1.8 * s:
                continue
            avg_sc = 0.5 * (n_sc + d_sc)
            rx1 = float(xa + max(tx1, bx1))
            rx0 = float(min(tx0, bx0))
            if best_frac is None or rx0 < best_frac[4] - 0.5 * s or (
                abs(rx0 - best_frac[4]) <= 0.5 * s and avg_sc > best_frac[3]
            ):
                bpb = beats_per_bar_for_time_sig(num_val, den_val)
                best_frac = (f"{num_val}/{den_val}", bpb, rx1, avg_sc, rx0)

    if best_frac is not None:
        return (best_frac[0], best_frac[1], best_frac[2])
    return None


def _read_common_or_split(
    clean: np.ndarray,
    rel_ys: tuple[float, ...],
    s: float,
    xa: int,
    strict_mid_measure: bool,
    raw: np.ndarray | None = None,
) -> tuple[str, float, float] | None:
    """C / C| glyphs, then (fallback) stacked digits that touch across the middle staff line."""
    rel_y0, rel_y1, rel_y2, rel_y3, rel_y4 = rel_ys
    common = _read_common_time(clean, rel_ys, s, xa, strict_mid_measure)
    if common is not None:
        return common
    return _read_touching_fraction(clean, rel_ys, s, xa, strict_mid_measure, raw=raw)


def _read_touching_fraction(
    clean: np.ndarray,
    rel_ys: tuple[float, ...],
    s: float,
    xa: int,
    strict_mid_measure: bool,
    raw: np.ndarray | None = None,
) -> tuple[str, float, float] | None:
    """Read top and bottom digits that touch across the middle staff line.

    General rule: one component running from about the top line to about the bottom line
    (3.3-4.7 s tall) is a joined digit stack. Each half is read on the un-erased image with the
    staff-line rows ignored and a font-independent loop-count check (3 vs 8, 2 vs 9...). A
    second read cuts the component at the middle line; it only counts if it agrees.
    """
    rel_y0, rel_y1, rel_y2, rel_y3, rel_y4 = rel_ys
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    boxes = [[int(v) for v in stats[lbl][:4]] for lbl in range(1, n_cc) if int(stats[lbl][4]) >= 0.12 * s * s]

    def _with_cut_pieces(box: list[int]) -> tuple[int, int, int, int]:
        """Add pieces that staff-line erasure cut off directly above/below (e.g. a '5' top bar)."""
        x0, y0, x1, y1 = box[0], box[1], box[0] + box[2], box[1] + box[3]
        for bx, by, bw_, bh in boxes:
            ov = min(x1, bx + bw_) - max(x0, bx)
            if ov < 0.5 * min(bw_, x1 - x0) or bh > 1.6 * s:
                continue
            above = by < y0 and by + bh >= y0 - 0.4 * s
            below = by + bh > y1 and by <= y1 + 0.4 * s
            if above or below:
                x0, y0, x1, y1 = min(x0, bx), min(y0, by), max(x1, bx + bw_), max(y1, by + bh)
        return (x0, y0, x1 - x0, y1 - y0)

    tall: list[tuple[int, int, int, int]] = []
    for box in boxes:
        if box[3] < 2.5 * s:
            continue
        cx, cy, cw, ch = _with_cut_pieces(box)
        # A joined digit stack runs from about the top line to about the bottom line
        # (a clef is taller and sticks out; notes and stems are not this shape).
        if not (3.3 * s <= ch <= 4.7 * s and 0.32 * s <= cw <= 4.6 * s):
            continue
        if abs(cy - rel_y0) > 0.45 * s or abs((cy + ch) - rel_y4) > 0.45 * s:
            continue
        if cx < 0 or (cx == 0 and (strict_mid_measure or cw > 2.5 * s)):
            continue
        if strict_mid_measure and cx > 1.8 * s:
            continue
        if cx > 2.4 * s and not strict_mid_measure:
            # Must sit at the start of the window (right after clef/key)
            if cx > 3.6 * s:
                continue
        tall.append((cx, cy, cw, ch))
    if not tall:
        return None
    gx0 = max(0, min(c[0] for c in tall) - 1)
    gx1 = min(clean.shape[1], max(c[0] + c[2] for c in tall) + 1)
    # A second digit beside the joined stack (the '1' of 16 or 12) may not be joined to it:
    # widen the read to digit-sized shapes inside the staff within 0.6 s of the stack.
    for lbl in range(1, n_cc):
        cx, cy, cw, ch, area = [int(v) for v in stats[lbl]]
        if not (1.0 * s <= ch <= 3.0 * s and cw <= 1.6 * s and area >= 0.18 * s * s):
            continue
        if cy < rel_y0 - 0.5 * s or cy + ch > rel_y4 + 0.5 * s:
            continue
        if cx + cw >= gx0 - 0.6 * s and cx <= gx1 + 0.6 * s and not (cx >= gx0 and cx + cw <= gx1):
            gx0 = max(0, min(gx0, cx - 1))
            gx1 = min(clean.shape[1], max(gx1, cx + cw + 1))
    top = bot = None
    if raw is not None:
        # Primary: read each half on the un-erased image, ignoring the staff-line rows (erasing
        # the lines bites into strokes that lie on a line, e.g. the middle of a bold '3').
        top = _read_ts_number_line_masked(raw, rel_ys, s, gx0, gx1, top=True, strict=strict_mid_measure)
        bot = _read_ts_number_line_masked(raw, rel_ys, s, gx0, gx1, top=False, strict=strict_mid_measure)
        if top is not None and bot is not None:
            num_val, _ = top
            den_val, _ = bot
            if 2 <= num_val <= 16 and den_val in (2, 4, 8, 16):
                return (
                    f"{num_val}/{den_val}",
                    beats_per_bar_for_time_sig(num_val, den_val),
                    float(xa + gx1),
                )
    if top is not None and top[0] < 2:
        top = None
    if top is None and bot is None:
        return None
    # Secondary: cut along the middle line and re-read on the line-erased image. Accepted only
    # when it agrees with the half the primary read did get (it is unreliable on its own).
    for half_cut in (0.10, 0.18, 0.28):
        cut = clean.copy()
        y_a = max(0, int(np.floor(rel_y2 - half_cut * s)))
        y_b = min(cut.shape[0], int(np.ceil(rel_y2 + half_cut * s)) + 1)
        cut[y_a:y_b, gx0:gx1] = 0
        res = _read_stacked_fraction(cut, rel_ys, s, xa, strict_mid_measure)
        if res is None:
            continue
        num_s, den_s = res[0].split("/")
        if int(num_s) < 2 or int(den_s) not in (2, 4, 8, 16):
            continue
        if (top is None or int(num_s) == top[0]) and (bot is None or int(den_s) == bot[0]):
            return res
    return None


def _match_digit_line_masked(
    crop: np.ndarray,
    mask_rows: np.ndarray,
    allow_zero: bool,
    allowed: str | None = None,
) -> tuple[str, float, float]:
    """Match one digit crop against bold/plain serif digits, ignoring staff-line rows.

    Returns (digit, score, margin over the runner-up)."""
    from pageturner.barlines import _build_digit_templates

    ch, cw = crop.shape
    if ch < 6 or cw < 3:
        return ("?", 0.0, 0.0)
    aspect = cw / float(ch)
    hole_options = {
        _count_digit_holes(crop > 0, mask_rows, keep_edge_lines=False),
        _count_digit_holes(crop > 0, mask_rows, keep_edge_lines=True),
    }
    hole_options_with_or = hole_options | {
        _count_digit_holes(crop > 0, mask_rows, keep_edge_lines=True, bridge_or=True),
    }
    cand = (crop > 0).astype(np.float32)
    cand[mask_rows] = 0.0
    cand = cv2.GaussianBlur(cand, (3, 3), 0.6)
    if float(cand.std()) < 1e-3:
        return ("?", 0.0, 0.0)
    pool = "0123456789" if allow_zero else "123456789"
    if allowed is not None:
        pool = "".join(d for d in pool if d in allowed)
    best: dict[str, float] = {}
    for style in ("tibo", "hebo", "tiro"):
        for d, tmpl in _build_digit_templates(style).items():
            if d not in pool:
                continue
            t_aspect = tmpl.shape[1] / float(max(1, tmpl.shape[0]))
            if abs(t_aspect - aspect) > 0.45:
                continue
            tr = (cv2.resize(tmpl, (cw, ch), interpolation=cv2.INTER_AREA) > 90).astype(np.float32)
            tr[mask_rows] = 0.0
            tr = cv2.GaussianBlur(tr, (3, 3), 0.6)
            if float(tr.std()) < 1e-3:
                continue
            sc = float(cv2.matchTemplate(cand, tr, cv2.TM_CCOEFF_NORMED)[0, 0]) - 0.12 * abs(t_aspect - aspect)
            if sc > best.get(d, -1.0):
                best[d] = sc
    if not best:
        return ("?", 0.0, 0.0)
    all_scores = dict(best)
    # Topology check (font-independent): keep only digits whose closed loops match.
    # `bridge_or` bridges horizontal strokes lying on a line (e.g. a '6' loop), but can
    # falsely join a bold '9' ball terminal to its bowl into a second loop, so never use it for '8'.
    best = {
        d: sc
        for d, sc in best.items()
        if (hole_options if d == "8" else hole_options_with_or) & set(_DIGIT_HOLES[d])
    }
    if not best:
        return ("?", 0.0, 0.0)
    # A staff line across the open left side of a '3' can close it into loops (an '8' or '6'
    # to the loop count). When the digit is open on the left beside its inner staff line it
    # cannot be 0, 6 or 8, which have a left wall there.
    if _left_side_open(crop > 0, mask_rows):
        # The loop count was fooled by the line, so choose among all open-left digits.
        open_left = {d: sc for d, sc in all_scores.items() if d not in "068"}
        if open_left:
            best = open_left
    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
    margin = ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0.0)
    return (ranked[0][0], ranked[0][1], margin)


def _left_side_open(ink: np.ndarray, mask_rows: np.ndarray) -> bool:
    """True when a digit is open on the left where the inner staff line crosses it.

    The staff line through the middle of a stacked meter digit can close the open left side
    of a '3' so that it counts as two loops, like an '8'. Beside that line an '8' (and a '0' or
    '6') has its left wall, ink in the leftmost few columns; a '3' does not. Looks at up to two
    line-free rows directly above and below each inner line band (digit ink on both sides):
    open when one of those rows has no ink in its left half."""
    h, w = ink.shape
    rows = np.flatnonzero(mask_rows)
    if rows.size == 0 or w < 3:
        return False
    bands: list[tuple[int, int]] = []
    a = b = int(rows[0])
    for r in rows[1:]:
        r = int(r)
        if r == b + 1:
            b = r
        else:
            bands.append((a, b))
            a = b = r
    bands.append((a, b))
    lim = 0.50 * w
    for a, b in bands:
        above = [r for r in (a - 2, a - 1) if 0 <= r < h and not mask_rows[r] and ink[r].any()]
        below = [r for r in (b + 1, b + 2) if 0 <= r < h and not mask_rows[r] and ink[r].any()]
        if not above or not below:
            continue  # not an inner line: the digit is not on both sides of it
        if any(int(np.flatnonzero(ink[r])[0]) >= lim for r in above + below):
            return True
    return False


_DIGIT_HOLES: dict[str, tuple[int, ...]] = {
    "0": (1,), "1": (0,), "2": (0,), "3": (0,), "4": (0, 1),
    "5": (0,), "6": (1,), "7": (0,), "8": (2,), "9": (1,),
}


def _count_digit_holes(
    ink: np.ndarray, mask_rows: np.ndarray, keep_edge_lines: bool = False, bridge_or: bool = False
) -> int:
    """Closed loops in a digit after bridging staff-line rows (lines through a loop don't count).

    A line band on the crop edge is ambiguous (it may close a loop, as on the top of a bottom
    '8', or fake one, as under the curved top of a '2'), so callers try both settings."""
    d = ink.copy()
    h = d.shape[0]
    rows = np.where(mask_rows)[0]
    if len(rows):
        bands: list[tuple[int, int]] = []
        a = b = int(rows[0])
        for r in rows[1:]:
            r = int(r)
            if r == b + 1:
                b = r
            else:
                bands.append((a, b))
                a = b = r
        bands.append((a, b))
        for a, b in bands:
            if a - 1 >= 0 and b + 1 < h:
                # AND keeps only strokes crossing the line; OR also keeps a horizontal stroke
                # that lies on the line (e.g. the top of a '6' loop), so callers try both.
                if bridge_or:
                    bridge = d[a - 1] | d[b + 1]
                    # Close short gaps: a curved stroke hidden by the line (top of a '6' loop).
                    xs = np.where(bridge)[0]
                    max_gap = max(2, int(round(0.3 * d.shape[1])))
                    for x_l, x_r in zip(xs[:-1], xs[1:]):
                        if 1 < x_r - x_l <= max_gap:
                            bridge[x_l:x_r] = True
                else:
                    bridge = d[a - 1] & d[b + 1]
                d[a : b + 1, :] = bridge[None, :]
                continue
            # Band on the crop edge (the digit's top or bottom stroke lies on a line): keep the
            # line ink only across the digit's own width next to it, so its loop stays closed.
            inner = d[b + 1] if a - 1 < 0 and b + 1 < h else (d[a - 1] if a - 1 >= 0 else None)
            keep = np.zeros(d.shape[1], dtype=bool)
            if keep_edge_lines and inner is not None and inner.any():
                xs = np.where(inner)[0]
                keep[int(xs[0]) : int(xs[-1]) + 1] = True
            d[a : b + 1, :] &= keep[None, :]
    cnts, hier = cv2.findContours(d.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return 0
    min_area = 0.03 * d.size
    return sum(
        1 for i, c in enumerate(cnts) if hier[0][i][3] != -1 and cv2.contourArea(c) >= min_area
    )


def _read_ts_number_line_masked(
    raw: np.ndarray,
    rel_ys: tuple[float, ...],
    s: float,
    gx0: int,
    gx1: int,
    *,
    top: bool,
    strict: bool,
) -> tuple[int, float] | None:
    """Read the top (y0..y2) or bottom (y2..y4) number of a time signature on the raw image."""
    rel_y0, rel_y1, rel_y2, rel_y3, rel_y4 = rel_ys
    h = raw.shape[0]
    ya = max(0, int(round((rel_y0 if top else rel_y2) - 0.35 * s)))
    yb = min(h, int(round((rel_y2 if top else rel_y4) + 0.35 * s)) + 1)
    region = (raw[ya:yb, gx0:gx1] > 0)
    if region.size == 0:
        return None
    rh = region.shape[0]
    half_t = max(1, int(round(0.09 * s)))
    if raw.shape[1] >= 2.5 * s:
        line_hits = np.zeros(raw.shape[1], dtype=np.int32)
        for ly in rel_ys:
            yc_full = int(round(ly))
            r0_f = max(0, yc_full - half_t)
            r1_f = min(h, yc_full + half_t + 1)
            if r1_f > r0_f:
                line_hits += (raw[r0_f:r1_f, :] > 0).any(axis=0)
        staff_cols = line_hits >= 3
        sub_raw = raw[ya:yb, :] > 0
        raw_row_cov = sub_raw[:, staff_cols].mean(axis=1) if staff_cols.any() else sub_raw.mean(axis=1)
    else:
        raw_row_cov = np.zeros(rh)
    reach = half_t + 2 if raw.shape[1] >= 2.5 * s else half_t
    masked = np.zeros(rh, dtype=bool)
    for ly in rel_ys:
        yc = int(round(ly)) - ya
        y_top = min(rh, max(0, yc - half_t))
        y_bot = min(rh, max(0, yc + half_t + 1))
        r = y_top - 1
        while r >= max(0, yc - reach) and raw_row_cov[r] >= 0.6:
            y_top = r
            r -= 1
        r = y_bot
        while r < min(rh, yc + reach + 1) and raw_row_cov[r] >= 0.6:
            y_bot = r + 1
            r += 1
        if y_bot > y_top:
            masked[y_top:y_bot] = True
    # The middle line is the cut between the two numbers: it belongs to neither.
    mid_r = int(round(rel_y2)) - ya
    free = region.copy()
    free[masked, :] = False
    if top:
        free[max(0, mid_r - half_t) :, :] = False
    else:
        free[: min(rh, mid_r + half_t + 1), :] = False
    cols = free.any(axis=0)
    if not cols.any():
        return None
    # Split into digits at empty columns
    groups: list[tuple[int, int]] = []
    start = None
    for x, on in enumerate(cols.tolist() + [False]):
        if on and start is None:
            start = x
        elif not on and start is not None:
            if x - start >= max(2, int(round(0.18 * s))):
                groups.append((start, x))
            start = None
    if not groups or len(groups) > 2:
        return None
    digits: list[str] = []
    scores: list[float] = []
    max_tie_span = max(3, int(round(0.28 * s)))
    min_digit_w = max(3, int(round(0.25 * s)))
    for gi, (c0, c1) in enumerate(groups):
        # Trim thin horizontal tie/slur filaments entering the interior of a digit from outside.
        col_spans = [
            (int(ys[-1] - ys[0] + 1), int(ys[0]), int(ys[-1]))
            if len(ys := np.flatnonzero(free[:, c])) > 0
            else (0, 0, 0)
            for c in range(c0, c1)
        ]
        tall = [(sp, y_lo, y_hi) for sp, y_lo, y_hi in col_spans if sp >= int(round(0.70 * s))]
        if tall:
            body_lo = min(t[1] for t in tall)
            body_hi = max(t[2] for t in tall)
            pad_edge = max(2, int(round(0.22 * s)))
            while (c1 - c0) > min_digit_w:
                sp, y_lo, y_hi = col_spans[0]
                if sp <= max_tie_span and y_lo >= body_lo + pad_edge and y_hi <= body_hi - pad_edge:
                    c0 += 1
                    col_spans.pop(0)
                else:
                    break
            while (c1 - c0) > min_digit_w:
                sp, y_lo, y_hi = col_spans[-1]
                if sp <= max_tie_span and y_lo >= body_lo + pad_edge and y_hi <= body_hi - pad_edge:
                    c1 -= 1
                    col_spans.pop()
                else:
                    break
        rows = np.where(free[:, c0:c1].any(axis=1))[0]
        if len(rows) == 0:
            return None
        r0, r1 = int(rows[0]), int(rows[-1]) + 1
        # Extend through an adjacent staff-line band the digit runs into
        while r0 > 0 and masked[r0 - 1] and region[r0 - 1, c0:c1].any():
            r0 -= 1
        while r1 < rh and masked[r1] and region[r1, c0:c1].any():
            r1 += 1
        dh = r1 - r0
        if not (1.2 * s <= dh <= 2.7 * s) or (c1 - c0) > 2.2 * s:
            return None
        crop = region[r0:r1, c0:c1].astype(np.uint8) * 255
        # A denominator is a power of two (1, 2, 4, 8, 16, 32): read only digits that can form one.
        allowed = None
        if not top:
            if len(groups) == 1:
                allowed = "1248"
            elif gi == 0:
                allowed = "13"
            else:
                allowed = {"1": "6", "3": "2"}.get(digits[0], "")
        d, sc, margin = _match_digit_line_masked(crop, masked[r0:r1], allow_zero=(gi > 0), allowed=allowed)
        # With one allowed digit there is no runner-up: the score alone must hold.
        need_margin = 0.02 if (allowed is None or len(allowed) > 1) else 0.0
        if d == "?" or sc < (0.55 if strict else 0.48) or margin < need_margin:
            return None
        digits.append(d)
        scores.append(sc)
    return (int("".join(digits)), float(np.mean(scores)))


def _read_common_time(
    clean: np.ndarray,
    rel_ys: tuple[float, ...],
    s: float,
    xa: int,
    strict_mid_measure: bool,
) -> tuple[str, float, float] | None:
    """Single-glyph Common Time ('C') or Cut Time ('C|') centered around line 3 (y2)."""
    rel_y0, rel_y1, rel_y2, rel_y3, rel_y4 = rel_ys

    # 2. Single-glyph Common Time ('C') or Cut Time ('C|') centered around line 3 (y2)
    # Horizontally close up to 0.45*s so serif ball-terminals on 'C' stay unified with its left arc.
    c_tmpl_tibo = _build_word_template("C", "tibo")
    c_tmpl_tiro = _build_word_template("C", "tiro")
    closed_c = cv2.morphologyEx(
        clean,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(round(0.45 * s))), 1)),
    )
    n_c_lbl, _, c_stats, _ = cv2.connectedComponentsWithStats(closed_c, connectivity=8)
    best_c: tuple[str, float, float, float] | None = None
    for lbl in range(1, n_c_lbl):
        cx, cy, cw, ch, _ = [int(v) for v in c_stats[lbl]]
        if strict_mid_measure and cx > 1.8 * s:
            continue
        if cx > 2.4 * s:
            continue
        if not (1.45 * s <= ch <= 3.60 * s and 0.85 * s <= cw <= 2.40 * s):
            continue
        mid_y = cy + 0.5 * ch
        if abs(mid_y - rel_y2) > 0.65 * s:
            continue
        sub_c = clean[cy : cy + ch, cx : cx + cw]
        area = int((sub_c > 0).sum())
        fill = area / float(max(1, cw * ch))
        if fill > 0.65 or fill < 0.22:
            continue
        rmid = float((sub_c[ch // 3 : (2 * ch) // 3, int(0.65 * cw) :] > 0).mean())
        lspine = float((sub_c[ch // 5 : (4 * ch) // 5, : max(2, int(0.38 * cw))] > 0).mean())
        if lspine < 0.42 or rmid > 0.52:
            continue
        best_sc = 0.0
        for tmpl in (c_tmpl_tibo, c_tmpl_tiro):
            th, tw = tmpl.shape
            if th <= 0 or tw <= 0:
                continue
            res_c = cv2.resize(sub_c, (tw, th), interpolation=cv2.INTER_AREA)
            pad_c = np.pad(res_c.astype(np.float32), ((1, 1), (1, 1)))
            pad_t = tmpl.astype(np.float32)
            if float(pad_c.std()) > 1e-3 and float(pad_t.std()) > 1e-3:
                sc = float(cv2.matchTemplate(pad_c, pad_t, cv2.TM_CCOEFF_NORMED).max())
                best_sc = max(best_sc, sc)
        col_spans = (sub_c > 0).mean(axis=0)
        mid_cols = col_spans[max(0, int(0.28 * cw)) : min(cw, int(0.75 * cw))]
        is_cut_time = bool(
            ch >= 2.35 * s
            and mid_cols.size > 0
            and float(mid_cols.max()) >= 0.78
            and best_sc >= 0.26
        )
        if is_cut_time:
            rx1 = float(xa + cx + cw)
            if best_c is None or best_sc > best_c[3]:
                best_c = ("C|", 2.0, rx1, best_sc)
            continue
        if best_sc >= 0.44:
            rx1 = float(xa + cx + cw)
            if best_c is None or best_sc > best_c[3]:
                best_c = ("C", 4.0, rx1, best_sc)

    if best_c is not None:
        return (best_c[0], best_c[1], best_c[2])
    return None


def _count_note_stems(clean: np.ndarray, rel_ys: tuple[float, ...], s: float) -> int:
    """Separate vertical strokes >= 2.6 s tall in a staff-erased bar, away from its edges."""
    h, w = clean.shape
    y0 = max(0, int(round(rel_ys[0] - 3.0 * s)))
    y1 = min(h, int(round(rel_ys[4] + 3.0 * s)))
    edge = max(2, int(round(0.6 * s)))
    k = max(3, int(round(2.6 * s)))
    if y1 - y0 < k or w <= 2 * edge + 2:
        return 0
    region = clean[y0:y1, edge : w - edge]
    opened = cv2.morphologyEx(region, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    cols = (opened > 0).any(axis=0)
    return int(np.sum(cols[1:] & ~cols[:-1])) + int(cols[0]) if cols.size else 0


def _find_unnumbered_hbar(
    clean: np.ndarray, rel_ys: tuple[float, ...], s: float, min_width_s: float
) -> bool:
    """True when a staff-erased bar holds a lone multi-bar rest H-bar (count unread).

    The H-bar must be one connected shape (thick bar, optional end serifs) no taller than
    2.7 s, centred in the middle of the staff, with a solid core at least `min_width_s`
    wide (well over a whole rest's ~1.2 s, so a whole rest never passes), and nothing else in the bar: no stems and no other ink of note size. Beamed
    notes fail because their stems and noteheads join the beam into a taller shape."""
    h, w = clean.shape
    if w < 3 or h < 3:
        return False
    n_l, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    min_area = max(3, int(round(0.12 * s * s)))
    # Only shapes reaching into the staff count (a count digit above y0 that touches y0 does not)
    st_top, st_bot = rel_ys[0] - 0.3 * s, rel_ys[4] + 0.3 * s
    big = [
        lbl
        for lbl in range(1, n_l)
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area
        and stats[lbl, cv2.CC_STAT_TOP] + stats[lbl, cv2.CC_STAT_HEIGHT] > st_top
        and stats[lbl, cv2.CC_STAT_TOP] < st_bot
        and not (
            stats[lbl, cv2.CC_STAT_TOP] < rel_ys[0] - 0.15 * s
            and stats[lbl, cv2.CC_STAT_TOP] + stats[lbl, cv2.CC_STAT_HEIGHT] <= rel_ys[1] + 0.25 * s
        )
    ]
    if len(big) != 1:
        return False
    lbl = big[0]
    bx, by, bw, bh, _ = [int(v) for v in stats[lbl]]
    if not (min_width_s * s <= bw <= 0.85 * w and 0.40 * s <= bh <= 2.7 * s):
        return False
    cx_frac = (bx + 0.5 * bw) / float(w)
    cy = by + 0.5 * bh
    if not (0.18 <= cx_frac <= 0.82 and rel_ys[1] - 0.3 * s <= cy <= rel_ys[3] + 0.3 * s):
        return False
    comp = labels[by : by + bh, bx : bx + bw] == lbl
    core_rows = comp.sum(axis=1) >= 0.80 * bw
    best = run = 0
    for v in core_rows:
        run = run + 1 if v else 0
        best = max(best, run)
    if best < max(3, int(round(0.32 * s))):
        return False
    staff_only = clean.copy()
    staff_only[: max(0, int(st_top)), :] = 0
    staff_only[min(h, int(st_bot) + 1) :, :] = 0
    return _count_note_stems(staff_only, rel_ys, s) == 0


def _column_vertical_runs(patch_bw: np.ndarray) -> tuple[int, list[int]]:
    """Return `(max_run_px, per_col_max_runs)` of contiguous foreground runs per column."""
    if patch_bw.size == 0:
        return (0, [])
    h_p, w_p = patch_bw.shape
    col_runs: list[int] = []
    best_all = 0
    for col_i in range(w_p):
        col = patch_bw[:, col_i] > 0
        if not col.any():
            col_runs.append(0)
            continue
        if col.all():
            col_runs.append(h_p)
            if h_p > best_all:
                best_all = h_p
            continue
        padded = np.empty(h_p + 2, dtype=np.uint8)
        padded[0] = 0
        padded[1:-1] = col
        padded[-1] = 0
        diffs = np.diff(padded.view(np.int8))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)
        best_c = int((ends - starts).max()) if len(starts) > 0 else 0
        col_runs.append(best_c)
        if best_c > best_all:
            best_all = best_c
    return (best_all, col_runs)


def _has_double_vertical_bars(col_runs: list[int], ch: int, s: float) -> bool:
    """Detect `#` / natural accidental signature: two separated tall vertical bars with a center valley."""
    if ch <= 0 or len(col_runs) < 4:
        return False
    bar_thresh = 0.52 * ch
    valley_thresh = 0.44 * ch
    min_sep = max(2, int(round(0.20 * s)))
    in_bar = False
    bars: list[tuple[int, int]] = []
    b_start = 0
    for idx, val in enumerate(col_runs):
        if val >= bar_thresh:
            if not in_bar:
                in_bar = True
                b_start = idx
        elif val < valley_thresh and in_bar:
            bars.append((b_start, idx - 1))
            in_bar = False
    if in_bar:
        bars.append((b_start, len(col_runs) - 1))
    if len(bars) >= 2:
        return (bars[-1][0] - bars[0][1]) >= min_sep
    return False


def _skip_leading_key_signature_x(
    bw: np.ndarray,
    system: System,
    left_x: float,
    right_x: float,
) -> float:
    """Advance past a leading key-signature accidental cluster immediately after a double bar."""
    s = system.staff_space
    if right_x - left_x <= 2.2 * s:
        return left_x
    h, w = bw.shape
    y0, _, _, _, y4 = system.line_ys
    xa = max(0, int(round(left_x + 0.10 * s)))
    xb = min(w, int(round(min(right_x - 0.5 * s, left_x + 5.2 * s))))
    ya = max(0, int(round(y0 - 1.5 * s)))
    yb = min(h, int(round(y4 + 1.5 * s)))
    if xb <= xa + 4 or yb <= ya + 4:
        return left_x
    sub = bw[ya:yb, xa:xb]
    rel_ys = _refine_local_line_ys(sub, tuple(ly - ya for ly in system.line_ys), s)
    clean = erase_staff_lines(sub, rel_ys, s)
    nh_set = _extract_solid_notehead_boxes(clean, s)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    acc_spans: list[tuple[int, int]] = []
    for lbl in range(1, n_cc):
        cx, cy, cw, ch, area = [int(v) for v in stats[lbl]]
        if not (0.28 * s <= cw <= 1.25 * s and 1.25 * s <= ch <= 3.30 * s):
            continue
        fill = area / float(max(1, cw * ch))
        if fill > 0.65:
            continue
        abs_mid = ya + cy + 0.5 * ch
        if not (y0 - 0.7 * s <= abs_mid <= y4 + 0.7 * s):
            continue
        # Ensure it is not a normal oval notehead (flat/sharp/natural never contain a full oval >= 0.75*s)
        has_full_nh = any(
            nx >= cx - 2 and (nx + nw) <= (cx + cw + 2)
            and ny >= cy - 2 and (ny + nh) <= (cy + ch + 2)
            and nh >= 0.72 * s and nw >= 0.75 * s
            for (nx, ny, nw, nh) in nh_set
        )
        if not has_full_nh:
            acc_spans.append((cx, cx + cw))
    if not acc_spans:
        return left_x
    acc_spans.sort(key=lambda iv: iv[0])
    cursor = 0
    cluster_end = -1
    for x0_a, x1_a in acc_spans:
        limit = int(round(1.65 * s)) if cluster_end < 0 else cursor + int(round(1.15 * s))
        if x0_a <= limit:
            cluster_end = max(cluster_end, x1_a)
            cursor = cluster_end
        else:
            break
    if cluster_end > 0:
        return min(right_x - 0.5 * s, float(xa + cluster_end + 0.25 * s))
    return left_x


def _extract_solid_notehead_boxes(
    clean_bw: np.ndarray, s: float
) -> list[tuple[int, int, int, int]]:
    """Return `(x, y, width, height)` boxes for filled oval notehead blobs after opening thin stems."""
    if clean_bw.size == 0 or clean_bw.shape[0] < 4 or clean_bw.shape[1] < 4:
        return []
    k_sz = max(2, int(round(0.28 * s)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    opened = cv2.morphologyEx(clean_bw, cv2.MORPH_OPEN, kernel)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    heads: list[tuple[int, int, int, int]] = []
    min_h = max(3, int(round(0.28 * s)))
    max_h = max(6, int(round(1.30 * s)))
    min_w = max(3, int(round(0.32 * s)))
    max_w = int(round(1.85 * s))
    for lbl in range(1, n_cc):
        cx, cy, cw, ch, area = [int(v) for v in stats[lbl]]
        if not (min_h <= ch <= max_h and min_w <= cw <= max_w):
            continue
        aspect = cw / float(max(1, ch))
        fill = area / float(max(1, cw * ch))
        if 0.55 <= aspect <= 1.55 and fill >= 0.44:
            heads.append((cx, cy, cw, ch))
    return heads


def _extract_solid_noteheads(clean_bw: np.ndarray, s: float) -> list[tuple[int, int]]:
    """Return list of (width, height) for filled oval notehead blobs after opening thin stems."""
    return [(cw, ch) for (_, _, cw, ch) in _extract_solid_notehead_boxes(clean_bw, s)]


def _estimate_page_notehead_sizes(
    bw_cache: dict[int, np.ndarray],
    systems: list[System],
) -> tuple[dict[int, tuple[float, float]], tuple[float, float]]:
    """Estimate normal printed notehead (height_px, width_px) separately per page."""
    if not systems:
        return ({}, (10.0, 11.5))

    by_page_h: dict[int, list[int]] = {}
    by_page_w: dict[int, list[int]] = {}
    by_page_s: dict[int, list[float]] = {}
    all_heights: list[int] = []
    all_widths: list[int] = []

    for sys in systems:
        bw = bw_cache.get(sys.orig_page)
        if bw is None:
            continue
        s = sys.staff_space
        by_page_s.setdefault(sys.orig_page, []).append(s)
        ya = max(0, int(round(sys.line_ys[0] - 1.5 * s)))
        yb = min(bw.shape[0], int(round(sys.line_ys[4] + 1.5 * s)))
        xa = max(0, int(round(sys.content_x0 if sys.content_x0 > 0 else sys.staff_x0 + 3.0 * s)))
        xb = min(bw.shape[1], int(round(sys.staff_x1 - 0.3 * s)))
        if yb <= ya + 4 or xb <= xa + 8:
            continue
        sub = bw[ya:yb, xa:xb]
        rel_ys = tuple(ly - ya for ly in sys.line_ys)
        clean = erase_staff_lines(sub, rel_ys, s)
        for cw, ch in _extract_solid_noteheads(clean, s):
            if ch >= 0.58 * s and cw >= 0.65 * s:
                by_page_w.setdefault(sys.orig_page, []).append(cw)
                by_page_h.setdefault(sys.orig_page, []).append(ch)
                all_widths.append(cw)
                all_heights.append(ch)

    ref_s = float(np.median([sys.staff_space for sys in systems]))
    if len(all_heights) >= 6:
        global_size = (
            float(np.percentile(all_heights, 60)),
            float(np.percentile(all_widths, 60)),
        )
    else:
        global_size = (0.90 * ref_s, 1.05 * ref_s)

    per_page: dict[int, tuple[float, float]] = {}
    for p_num, s_list in by_page_s.items():
        hs = by_page_h.get(p_num, [])
        ws = by_page_w.get(p_num, [])
        if len(hs) >= 6:
            per_page[p_num] = (float(np.percentile(hs, 60)), float(np.percentile(ws, 60)))
        else:
            p_s = float(np.median(s_list))
            per_page[p_num] = (
                global_size[0] if len(all_heights) >= 6 else 0.90 * p_s,
                global_size[1] if len(all_widths) >= 6 else 1.05 * p_s,
            )
    return (per_page, global_size)


def _detect_mid_line_key_change(bw: np.ndarray, system: System, cut_x: float) -> bool:
    """Return True if an accidental cluster (new key signature) immediately follows a double bar."""
    s = system.staff_space
    y0, _, _, _, y4 = system.line_ys
    xa = max(0, int(round(cut_x + 0.15 * s)))
    xb = min(bw.shape[1], int(round(cut_x + 3.6 * s)))
    ya = max(0, int(round(y0 - 1.6 * s)))
    yb = min(bw.shape[0], int(round(y4 + 1.6 * s)))
    if xb <= xa + int(round(0.8 * s)) or yb <= ya + 4:
        return False
    sub = bw[ya:yb, xa:xb]
    clean = erase_staff_lines(sub, tuple(ly - ya for ly in system.line_ys), s)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    accs = 0
    for lbl in range(1, n_cc):
        _, _, cw, ch, area = [int(v) for v in stats[lbl]]
        if 0.28 * s <= cw <= 1.15 * s and 1.45 * s <= ch <= 3.6 * s and area <= 0.60 * cw * ch:
            accs += 1
    return accs >= 1


def _refine_local_line_ys(
    sub_bw: np.ndarray,
    nominal_rel_ys: tuple[float, ...],
    s: float,
) -> tuple[float, ...]:
    """Refine nominal 5 staff line y-rows within a horizontal sub-crop."""
    if sub_bw.shape[0] < 5 or sub_bw.shape[1] < 2:
        h_s = sub_bw.shape[0]
        return tuple(float(np.clip(ly, 0.0, float(max(0, h_s - 1)))) for ly in nominal_rel_ys)
    r = max(2, int(round(0.45 * s)))
    h_sub, w_sub = sub_bw.shape
    min_hits = 0.40 * w_sub
    row_sums = (sub_bw > 0).sum(axis=1)
    refined: list[float] = []
    for ly in nominal_rel_ys:
        nom = int(round(ly))
        r0 = max(0, nom - r)
        r1 = min(h_sub - 1, nom + r)
        if r1 >= r0:
            window = row_sums[r0 : r1 + 1]
            best_off = int(np.argmax(window))
            if window[best_off] >= min_hits:
                refined.append(float(r0 + best_off))
                continue
        refined.append(float(np.clip(ly, 0.0, float(h_sub - 1))))
    return tuple(refined)


_KEYSIG_SHARP_SLOTS: dict[str, tuple[int, ...]] = {
    "treble": (0, 3, -1, 2, 5, 1, 4),
    "bass": (2, 5, 1, 4, 7, 3, 6),
    "alto": (1, 4, 0, 3, 6, 2, 5),
    "tenor": (6, 2, 5, 1, 4, 0, 3),
}

_KEYSIG_FLAT_SLOTS: dict[str, tuple[int, ...]] = {
    "treble": (4, 1, 5, 2, 6, 3, 7),
    "bass": (6, 3, 7, 4, 8, 5, 9),
    "alto": (5, 2, 6, 3, 7, 4, 8),
    "tenor": (3, 0, 4, 1, 5, 2, 6),
}


def _accidental_is_flat(mask: np.ndarray) -> bool:
    """Flat or sharp, from its vertical strokes: a sharp has two tall strokes side by side, a flat
    one tall stem (its belly is short). Ink balance between the box halves is not reliable: a
    flat with a tall stem can carry as much ink in its top half as a sharp."""
    h = mask.shape[0]
    if h == 0 or mask.shape[1] == 0:
        return False
    runs = np.zeros(mask.shape[1], dtype=np.int32)
    for c in range(mask.shape[1]):
        col = mask[:, c].astype(np.int8)
        if col.any():
            edges = np.flatnonzero(np.diff(np.concatenate(([0], col, [0]))))
            runs[c] = int((edges[1::2] - edges[0::2]).max())
    tall = runs >= 0.6 * h
    strokes = int(np.count_nonzero(np.diff(np.concatenate(([0], tall.astype(np.int8)))) == 1))
    return strokes <= 1


def _is_valid_keysig_slot(
    clef: str,
    is_flat: bool,
    slot_idx: int,
    glyph_y: float,
    y0: float,
    s: float,
) -> bool:
    """Return True if glyph_y matches the expected staff slot for key-signature accidental slot_idx."""
    if slot_idx < 0 or slot_idx >= 7:
        return False
    table = _KEYSIG_FLAT_SLOTS if is_flat else _KEYSIG_SHARP_SLOTS
    slots = table.get(clef, table["treble"])
    expected_y = y0 + slots[slot_idx] * 0.5 * s
    return abs(glyph_y - expected_y) <= 0.48 * s


def _detect_opening_clef_and_key(
    bw: np.ndarray,
    system: System,
    cfg: Config,
) -> tuple[str, int, float, BBox, BBox | None, list[float]]:
    """Classify opening clef and measure header right edge (clef + key sig)."""
    h, w = bw.shape
    s = system.staff_space
    y0, y1, y2, y3, y4 = system.line_ys
    sx0 = int(round(system.staff_x0))

    # Find clef bounding box in [sx0, sx0 + 4.4s]: a clef can start ~1 s after the staff and be
    # ~2.8 s wide, so a narrower window cuts off its right side. Key-signature accidentals that
    # fall inside the window are separate components and are not taken into the clef.
    cx_start = max(0, sx0 + max(1, int(round(0.12 * s))))
    cx_end = min(w, sx0 + int(round(4.4 * s)))
    cy_top = max(0, int(round(y0 - 2.2 * s)))
    cy_bot = min(h, int(round(y4 + 2.2 * s)))

    sub = bw[cy_top:cy_bot, cx_start:cx_end]
    x_mid_page = 0.5 * w
    dx_clef = 0.5 * (cx_start + cx_end) - x_mid_page
    nom_clef_ys = tuple(ly + system.staff_slope * dx_clef - cy_top for ly in system.line_ys)
    rel_ys = _refine_local_line_ys(sub, nom_clef_ys, s)
    clean = erase_staff_lines(sub, rel_ys, s)

    # Find clef glyph using connected components (with staff lines erased) so a close
    # accidental to the right is never absorbed into clef_bbox.
    # Erasing a staff line cuts a glyph into pieces stacked above each other (e.g. the right bulge
    # of a treble clef's body); a short vertical closing rejoins them. A neighbouring accidental
    # sits beside the clef, not above or below it, so it is never joined.
    v_close = np.ones((max(3, int(round(0.4 * s))), 1), dtype=np.uint8)
    clean_cc = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, v_close)
    n_cc, _, cc_stats, _ = cv2.connectedComponentsWithStats(clean_cc, connectivity=8)
    min_cc_area = max(4, int(round(0.04 * s * s)))
    cands: list[tuple[int, int, int, int, int]] = []
    for lbl in range(1, n_cc):
        ax, ay, aw, ah, area = [int(v) for v in cc_stats[lbl]]
        if area < min_cc_area:
            continue
        # A clef always crosses the staff; bar numbers and marks above/below it never join it
        if cy_top + ay + ah - 1 < y0 - 0.3 * s or cy_top + ay > y4 + 0.3 * s:
            continue
        cands.append((ax, ay, aw, ah, area))
    cands.sort(key=lambda b: b[0])

    # Drop opening-barline slivers at the far left if a real clef body follows. On a skewed scan
    # the barline slants across the window edge, so only part of it may fall inside. A clef never
    # starts with a stroke this thin (a C-clef's thick bar is >= 0.25 s).
    while (
        len(cands) >= 2
        and cands[0][0] <= max(2, int(round(0.35 * s)))
        and cands[0][2] <= max(2, int(round(0.22 * s)))
        and cands[0][3] >= 1.5 * s
    ):
        cands = cands[1:]

    main_cands = [b for b in cands if b[3] >= 1.1 * s]
    if not main_cands:
        clef_bbox = BBox(float(sx0), y0 - s, float(sx0 + 2.2 * s), y4 + s)
        return ("treble", 0, sx0 + 2.6 * s, clef_bbox, None, [])

    # Leftmost substantial clef component (if two fragments overlap horizontally, take the larger one)
    first_x = main_cands[0][0]
    left_group = [b for b in main_cands if b[0] <= first_x + max(2, int(round(0.4 * s)))]
    main_box = max(left_group, key=lambda b: b[4])
    clef_c0 = main_box[0]
    clef_c1 = main_box[0] + main_box[2] - 1
    glyph_top = cy_top + main_box[1]
    glyph_bot = cy_top + main_box[1] + main_box[3] - 1

    # A C-clef (alto/tenor) starts with a thick bar spanning four staff spaces; once staff lines
    # are erased its thin bar and curves are usually separate components. They are part of the
    # clef when they span the same height and follow within 0.6 s. An accidental is never four
    # spaces tall, so it is never taken in.
    tallest = max(left_group, key=lambda b: b[3])
    c_bar = 3.4 * s <= tallest[3] <= 4.6 * s and 0.25 * s <= tallest[2] <= 0.8 * s  # not a thin barline
    bar_top = tallest[1]
    bar_bot = tallest[1] + tallest[3] - 1

    # Absorb the rest of the leftmost group (nothing that close can be an accidental), the
    # C-clef's thin bar, fragments overlapping/inside the clef's x-range, plus bass-clef dots
    for ax, ay, aw, ah, _ in cands:
        ax1 = ax + aw - 1
        in_left_group = ax <= first_x + max(2, int(round(0.4 * s))) and ah >= 1.1 * s
        c_clef_part = (
            c_bar
            and ax <= clef_c1 + max(2, int(round(0.6 * s)))
            and abs(ay - bar_top) <= 0.35 * s
            and abs((ay + ah - 1) - bar_bot) <= 0.35 * s
        )
        overlaps_clef_x = in_left_group or c_clef_part or (ax <= clef_c1 + 1 and ax1 >= clef_c0 - 1)
        is_bass_dot = (
            aw <= 0.45 * s
            and ah <= 0.45 * s
            and 0 <= (ax - clef_c1) <= int(round(0.85 * s))
            and (cy_top + ay) >= y0 - 0.2 * s
            and (cy_top + ay + ah) <= y3 + 0.2 * s
        )
        if overlaps_clef_x or is_bass_dot:
            clef_c0 = min(clef_c0, ax)
            clef_c1 = max(clef_c1, ax1)
            glyph_top = min(glyph_top, cy_top + ay)
            glyph_bot = max(glyph_bot, cy_top + ay + ah - 1)

    clef_patch = clean[:, clef_c0 : clef_c1 + 1]

    above_ext = (y0 - glyph_top) / s
    below_ext = (glyph_bot - y4) / s

    # Classify clef using invariant vertical geometry relative to [y0, y4]. A C-clef is named by
    # the line its centre sits on: middle line = alto, second line from the top = tenor.
    c_mid = cy_top + 0.5 * (bar_top + bar_bot)
    dy_c = system.staff_slope * (cx_start + tallest[0] - x_mid_page)
    if c_bar and abs(c_mid - (y1 + dy_c)) <= 0.5 * s:
        clef = "tenor"
    elif c_bar and abs(c_mid - (y2 + dy_c)) <= 0.5 * s:
        clef = "alto"
    elif above_ext >= 0.70 and below_ext >= 0.60:
        clef = "treble"
    elif glyph_bot <= y3 + 0.55 * s and above_ext <= 0.45:
        clef = "bass"
    elif above_ext <= 0.45 and below_ext <= 0.45:
        # Check alto vs bass: alto spans evenly [y0..y4] with thick left bar
        left_w = max(2, int(round(0.45 * (clef_c1 - clef_c0 + 1))))
        left_dens = float((clef_patch[int(y0 - cy_top) : int(y4 - cy_top + 1), :left_w] > 0).mean())
        bot_span = (glyph_bot - y2) / s
        clef = "alto" if (bot_span >= 1.55 and left_dens >= 0.25) else "bass"
    else:
        clef = "treble"

    abs_clef_x0 = float(cx_start + clef_c0)
    abs_clef_x1 = float(cx_start + clef_c1 + 1)
    clef_bbox = BBox(abs_clef_x0, float(glyph_top), abs_clef_x1, float(glyph_bot))

    # Scan right of clef for key signature accidentals (# or b)
    ks_search_x0 = int(round(abs_clef_x1))
    ks_search_x1 = min(w, int(round(abs_clef_x1 + 6.5 * s)))
    ks_y0 = max(0, int(round(y0 - 1.45 * s)))
    ks_y1 = min(h, int(round(y4 + 1.05 * s)))
    ks_sub = bw[ks_y0:ks_y1, ks_search_x0:ks_search_x1]
    dx_ks = 0.5 * (ks_search_x0 + ks_search_x1) - x_mid_page
    nom_ks_ys = tuple(ly + system.staff_slope * dx_ks - ks_y0 for ly in system.line_ys)
    ks_rel_ys = _refine_local_line_ys(ks_sub, nom_ks_ys, s)
    ks_clean = erase_staff_lines(ks_sub, ks_rel_ys, s)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(ks_clean, connectivity=8)
    raw_boxes: list[tuple[int, int, int, int, int]] = []
    for lbl in range(1, num_labels):
        ax, ay, aw, ah, area = [int(v) for v in stats[lbl]]
        if 0.85 * s <= ah <= 3.2 * s and 0.14 * s <= aw <= 1.25 * s and area >= max(4, int(0.12 * aw * ah)):
            abs_ay_mid = ks_y0 + ay + 0.5 * ah
            if (y0 - 0.9 * s) <= abs_ay_mid <= (y4 + 0.7 * s):
                raw_boxes.append((ax, ay, aw, ah, area))

    # Reject stacked time-signature digits (two boxes sharing roughly the same x column)
    # and solid wide glyphs (e.g. common-time C).
    filtered_boxes: list[tuple[int, int, int, int, int]] = []
    for i, (ax, ay, aw, ah, area) in enumerate(raw_boxes):
        cx_i = ax + 0.5 * aw
        cy_i = ay + 0.5 * ah
        # Time-signature digits: two full-width glyphs on one column, one above the middle line
        # and one below. A flat's stem split off by staff-line erasure is thin, so a key
        # signature's B-flat and the next flat's stem are never taken for digits.
        mid_rel = y2 - ks_y0
        stacked = aw >= 0.5 * s and any(
            j != i
            and bw_b >= 0.5 * s
            and max(aw, bw_b) <= 1.6 * min(aw, bw_b)
            and abs((bx + 0.5 * bw_b) - cx_i) <= 0.45 * s
            and abs((by + 0.5 * bh_b) - cy_i) >= 1.25 * s
            and (cy_i - mid_rel) * ((by + 0.5 * bh_b) - mid_rel) < 0
            for j, (bx, by, bw_b, bh_b, _) in enumerate(raw_boxes)
        )
        if stacked:
            continue
        if aw >= 0.75 * s and area >= 0.42 * aw * ah and ah <= 2.3 * s:
            continue
        filtered_boxes.append((ax, ay, aw, ah, area))

    # Merge split pieces of a single accidental (e.g. a flat's stem erased from its belly loop).
    # Keep complete accidentals separate from a trailing stem belonging to the next flat.
    filtered_boxes.sort(key=lambda b: b[0])
    merged_boxes: list[tuple[int, int, int, int]] = []
    for ax, ay, aw, ah, _ in filtered_boxes:
        merged_into_prev = False
        if merged_boxes:
            px, py, pw, ph = merged_boxes[-1]
            prev_is_frag = (pw < 0.42 * s) or (ph < 1.65 * s)
            inside_prev = ax >= px - 0.05 * s and (ax + aw) <= (px + pw + 0.12 * s)
            x_gap = ax - (px + pw)
            y_ov = min(ay + ah, py + ph) - max(ay, py)
            comb_x1 = max(px + pw, ax + aw)
            comb_w = comb_x1 - min(px, ax)
            # No accidental is taller than ~3 s: a whole flat never takes in the next flat's stem
            comb_h = max(py + ph, ay + ah) - min(py, ay)
            if (
                (prev_is_frag or inside_prev)
                and x_gap <= 0.16 * s
                and y_ov >= 0.45 * s
                and comb_w <= 1.25 * s
                and comb_h <= 3.0 * s
            ):
                nx0 = min(px, ax)
                ny0 = min(py, ay)
                nx1 = comb_x1
                ny1 = max(py + ph, ay + ah)
                merged_boxes[-1] = (nx0, ny0, nx1 - nx0, ny1 - ny0)
                merged_into_prev = True
        if not merged_into_prev:
            merged_boxes.append((ax, ay, aw, ah))

    # Require each accidental glyph to span realistic accidental width and height
    acc_boxes: list[tuple[int, int, int, int]] = [
        (ax, ay, aw, ah)
        for (ax, ay, aw, ah) in merged_boxes
        if aw >= 0.34 * s and ah >= 1.65 * s
    ]

    acc_boxes.sort(key=lambda b: b[0])
    # Keep tight contiguous cluster of accidentals starting near clef,
    # validating each accidental's type and vertical staff slot for the active clef.
    key_accs: list[tuple[int, int, int, int]] = []
    key_is_flat: bool | None = None
    cursor = 0
    for b in acc_boxes:
        bx, by, bw_a, bh_a = b
        if not key_accs:
            if bx > 1.4 * s:
                break
        elif bx - cursor > 1.1 * s:
            break

        p0 = ks_clean[by : by + bh_a, bx : bx + bw_a]
        looks_flat = _accidental_is_flat(p0 > 0)
        # Top line at this accidental's x (a skewed staff drifts away from its page-centre y)
        y0_here = y0 + system.staff_slope * (ks_search_x0 + bx + 0.5 * bw_a - x_mid_page)

        def _fits(as_flat: bool) -> bool:
            # A flat's pitch is its belly (~3/4 down its box, below the tall stem); a sharp's is
            # its centre.
            gy = float(ks_y0 + by + (0.74 if as_flat else 0.50) * bh_a)
            return _is_valid_keysig_slot(clef, as_flat, len(key_accs), gy, y0_here, s)

        if key_is_flat is not None and looks_flat != key_is_flat:
            break
        cand_is_flat = looks_flat
        if not _fits(cand_is_flat):
            break

        key_is_flat = cand_is_flat
        key_accs.append(b)
        cursor = bx + bw_a

    if key_accs:
        kx0 = float(ks_search_x0 + key_accs[0][0])
        kx1 = float(ks_search_x0 + max(b[0] + b[2] for b in key_accs))
        keysig_bbox: BBox | None = BBox(kx0, y0 - 1.2 * s, kx1, y4 + 0.8 * s)
        key_count = -len(key_accs) if key_is_flat else len(key_accs)
        content_x0 = kx1 + 0.4 * s
    else:
        keysig_bbox = None
        key_count = 0
        content_x0 = abs_clef_x1 + 0.4 * s

    return (clef, key_count, float(content_x0), clef_bbox, keysig_bbox, [float(ks_search_x0 + b[0] + b[2]) for b in key_accs])


def _detect_mid_system_clef_change(
    bw: np.ndarray,
    system: System,
    m_x0: float,
    m_x1: float,
) -> tuple[str, float] | None:
    """Detect genuine full-size mid-measure clef changes; returns `(clef, abs_x)` or None."""
    h, w = bw.shape
    s = system.staff_space
    y0, y1, y2, y3, y4 = system.line_ys
    xa = max(0, int(round(m_x0 + 0.25 * s)))
    xb = min(w, int(round(m_x1 - 0.25 * s)))
    if xb - xa < int(round(1.6 * s)):
        return None
    ya = max(0, int(round(y0 - 2.0 * s)))
    yb = min(h, int(round(y4 + 2.0 * s)))
    sub = bw[ya:yb, xa:xb]
    clean = erase_staff_lines(sub, tuple(ly - ya for ly in system.line_ys), s)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    detected_clef: str | None = None
    best_x = -1.0
    for lbl in range(1, num_labels):
        cx, cy, cw, ch, area = [int(v) for v in stats[lbl]]
        abs_top = ya + cy
        abs_bot = ya + cy + ch
        # Full-size treble clef extends way above y0 and below y4 (>= 5.4s tall)
        if (
            ch >= 5.2 * s
            and 0.9 * s <= cw <= 2.6 * s
            and (y0 - abs_top) >= 0.75 * s
            and (abs_bot - y4) >= 0.65 * s
        ):
            if cx > best_x:
                best_x = float(cx)
                detected_clef = "treble"
        # Full-size alto clef: double left vertical bar spanning [y0..y4], symmetric C-curves at y2
        elif (
            3.65 * s <= ch <= 4.35 * s
            and 1.15 * s <= cw <= 2.4 * s
            and abs(abs_top - y0) <= 0.35 * s
            and abs(abs_bot - y4) <= 0.35 * s
        ):
            patch = clean[cy : cy + ch, cx : cx + cw]
            # Check vertical symmetry around y2 (alto clef is vertically symmetric!)
            half_h = ch // 2
            top_p = (patch[:half_h, :] > 0).astype(np.float32)
            bot_p = np.flipud((patch[ch - half_h :, :] > 0).astype(np.float32))
            denom = float(np.sqrt(top_p.sum() * bot_p.sum()))
            sym = float((top_p * bot_p).sum()) / denom if denom > 0 else 0.0
            # Left thick double-bar must have high vertical span in >= 2 columns
            col_fill = (patch > 0).mean(axis=0)
            tall_left_cols = int((col_fill[: max(2, int(round(0.55 * cw)))] >= 0.78).sum())
            if sym >= 0.52 and tall_left_cols >= 2 and cx > best_x:
                best_x = float(cx)
                detected_clef = "alto"
        # Full-size bass clef: curved head at y0..y3.2 PLUS two distinct isolated dots in spaces 1 & 2
        elif (
            2.7 * s <= ch <= 3.6 * s
            and 1.15 * s <= cw <= 2.4 * s
            and abs(abs_top - y0) <= 0.35 * s
            and abs_bot <= y4 + 0.15 * s
        ):
            patch = clean[cy : cy + ch, cx : cx + cw]
            head_dens = float((patch[: int(0.55 * ch), : int(0.65 * cw)] > 0).mean())
            # Require two isolated dots to the right of the glyph in spaces 1 & 2, empty below
            dx0 = min(clean.shape[1], cx + cw + 1)
            dx1 = min(clean.shape[1], cx + cw + max(3, int(round(0.85 * s))))
            if head_dens >= 0.28 and dx1 > dx0:
                sp1_y0 = max(0, int(round(y0 - ya + 0.2 * s)))
                sp1_y1 = min(clean.shape[0], int(round(y0 - ya + 0.85 * s)))
                sp2_y0 = max(0, int(round(y0 - ya + 1.15 * s)))
                sp2_y1 = min(clean.shape[0], int(round(y0 - ya + 1.85 * s)))
                sp34_y0 = max(0, int(round(y0 - ya + 2.2 * s)))
                sp34_y1 = min(clean.shape[0], int(round(y4 - ya)))
                d1 = int((clean[sp1_y0:sp1_y1, dx0:dx1] > 0).sum())
                d2 = int((clean[sp2_y0:sp2_y1, dx0:dx1] > 0).sum())
                d34 = int((clean[sp34_y0:sp34_y1, dx0:dx1] > 0).sum())
                if d1 >= 2 and d2 >= 2 and d34 <= 2 and cx > best_x:
                    best_x = float(cx)
                    detected_clef = "bass"
    if detected_clef is None:
        return None
    return (detected_clef, float(xa + best_x))


def _find_mid_measure_clefs(
    clean_bw: np.ndarray,
    system: System,
    ya: int,
) -> list[tuple[str, int, int, int, int]]:
    """Return `(clef_name, x, y, w, h)` boxes for embedded clefs inside a measure crop."""
    if clean_bw.size == 0:
        return []
    s = system.staff_space
    y0, _, _, _, y4 = system.line_ys
    c_h, c_w = clean_bw.shape
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(clean_bw, connectivity=8)
    found: list[tuple[str, int, int, int, int]] = []
    for lbl in range(1, num_labels):
        cx, cy, cw, ch, area = [int(v) for v in stats[lbl]]
        abs_top = ya + cy
        abs_bot = ya + cy + ch
        # Bass clef (full-size or cue-sized, including its two spaces-1/2 dots to the right)
        if (
            1.55 * s <= ch <= 3.6 * s
            and 0.70 * s <= cw <= 2.4 * s
            and abs(abs_top - y0) <= 0.65 * s
            and abs_bot <= y4 + 0.35 * s
        ):
            patch = clean_bw[cy : cy + ch, cx : cx + cw]
            head_dens = float((patch[: max(1, int(0.55 * ch)), : max(1, int(0.65 * cw))] > 0).mean())
            dx0 = min(c_w, cx + cw)
            dx1 = min(c_w, cx + cw + max(3, int(round(1.05 * s))))
            if head_dens >= 0.24 and dx1 > dx0:
                sp1_y0 = max(0, int(round(y0 - ya + 0.15 * s)))
                sp1_y1 = min(c_h, int(round(y0 - ya + 0.90 * s)))
                sp2_y0 = max(0, int(round(y0 - ya + 1.05 * s)))
                sp2_y1 = min(c_h, int(round(y0 - ya + 1.90 * s)))
                sp34_y0 = max(0, int(round(y0 - ya + 2.2 * s)))
                sp34_y1 = min(c_h, int(round(y4 - ya)))
                d1 = int((clean_bw[sp1_y0:sp1_y1, dx0:dx1] > 0).sum())
                d2 = int((clean_bw[sp2_y0:sp2_y1, dx0:dx1] > 0).sum())
                d34 = int((clean_bw[sp34_y0:sp34_y1, dx0:dx1] > 0).sum())
                if d1 >= 2 and d2 >= 2 and d34 <= 3:
                    found.append(("bass", cx, cy, min(c_w - cx, cw + max(4, int(round(1.05 * s)))), ch))
        # Alto clef (symmetric double left vertical bar across y0..y4)
        elif (
            3.2 * s <= ch <= 4.4 * s
            and 0.95 * s <= cw <= 2.4 * s
            and abs(abs_top - y0) <= 0.45 * s
            and abs(abs_bot - y4) <= 0.45 * s
        ):
            patch = clean_bw[cy : cy + ch, cx : cx + cw]
            half_h = max(1, ch // 2)
            top_p = (patch[:half_h, :] > 0).astype(np.float32)
            bot_p = np.flipud((patch[ch - half_h :, :] > 0).astype(np.float32))
            denom = float(np.sqrt(top_p.sum() * bot_p.sum()))
            sym = float((top_p * bot_p).sum()) / denom if denom > 0 else 0.0
            col_fill = (patch > 0).mean(axis=0)
            tall_left_cols = int((col_fill[: max(2, int(round(0.55 * cw)))] >= 0.72).sum())
            if sym >= 0.50 and tall_left_cols >= 2:
                found.append(("alto", cx, cy, cw, ch))
        # Treble return clef (tall G-clef extending above y0 & below y4 with loop contours, never tall chords)
        elif (
            4.4 * s <= ch <= 7.4 * s
            and 0.85 * s <= cw <= 2.5 * s
            and 0.55 * s <= (y0 - abs_top) <= 2.4 * s
            and 0.45 * s <= (abs_bot - y4) <= 2.4 * s
            and area <= 0.55 * cw * ch
        ):
            patch = clean_bw[cy : cy + ch, cx : cx + cw]
            has_solid_nh = any(
                nh_h >= 0.70 * s and nh_w >= 0.72 * s
                for (_, _, nh_w, nh_h) in _extract_solid_notehead_boxes(patch, s)
            )
            if has_solid_nh:
                continue
            cnts_t, hier_t = cv2.findContours(patch, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            has_loop = bool(
                hier_t is not None
                and any(
                    hier_t[0][idx_t][3] != -1
                    and cv2.boundingRect(c_t)[2] >= 2
                    and cv2.boundingRect(c_t)[3] >= 2
                    for idx_t, c_t in enumerate(cnts_t)
                )
            )
            if has_loop:
                found.append(("treble", cx, cy, cw, ch))
    return found


def _rest_body_width(img: np.ndarray, x: int, y: int, w: int, h: int) -> int:
    """Width of a block at its middle row (its body), ignoring wider rows at its edges."""
    if w <= 0 or h <= 0:
        return w
    row = img[y + h // 2, x : x + w] > 0
    cols = np.flatnonzero(row)
    return int(cols[-1] - cols[0] + 1) if cols.size else w


def _has_ledger_stack(clean: np.ndarray, rel_ys: tuple[float, ...], s: float) -> bool:
    """Notes far above or below the staff: two or more short thin horizontal strokes (ledger
    lines) about one staff space apart, outside the staff. A bar with no rest symbol whose
    staff is empty is only silent if it has none (its notes may sit on ledger lines beyond the
    note search window)."""
    if clean.size == 0:
        return False
    k = max(3, int(round(0.8 * s)))
    opened = cv2.morphologyEx(
        (clean > 0).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1))
    )
    bands = (
        (0, max(0, int(rel_ys[0] - 0.6 * s))),
        (min(clean.shape[0], int(rel_ys[4] + 0.6 * s)), clean.shape[0]),
    )
    for b0, b1 in bands:
        if b1 - b0 < int(1.2 * s):
            continue
        n, _, st, _ = cv2.connectedComponentsWithStats(opened[b0:b1], connectivity=8)
        strokes = [
            (int(st[i][0]), int(st[i][1]), int(st[i][2]))
            for i in range(1, n)
            if 0.9 * s <= st[i][2] <= 3.2 * s and st[i][3] <= 0.35 * s
        ]
        for a in range(len(strokes)):
            for b in range(a + 1, len(strokes)):
                xa_, ya_, wa = strokes[a]
                xb_, yb_, wb = strokes[b]
                overlap = min(xa_ + wa, xb_ + wb) - max(xa_, xb_)
                if overlap >= 0.5 * min(wa, wb) and 0.7 * s <= abs(ya_ - yb_) <= 1.3 * s:
                    return True
    return False


def _read_isolated_rest_count(
    crop_gray: np.ndarray,
    staff_space: float,
    *,
    is_above: bool,
    staff_line_rel: int,
    rest_cx_rel: float,
    mw: int,
    eff_x0: int,
    cfg: Config,
) -> int | None:
    """Read an isolated integer count (1..99) printed above y0 or below y4 over a rest symbol."""
    if crop_gray.size == 0 or crop_gray.shape[1] < 4:
        return None
    s = staff_space
    erased = crop_gray.copy()
    half_band = max(1, int(round(0.18 * s)))
    if is_above:
        clear_y0 = max(0, staff_line_rel - half_band)
        if clear_y0 < erased.shape[0]:
            erased[clear_y0:, :] = 255
    else:
        clear_y1 = min(erased.shape[0], staff_line_rel + half_band + 1)
        if clear_y1 > 0:
            erased[:clear_y1, :] = 255

    val, _conf, bb = read_number_from_crop(
        erased,
        staff_space=s,
        min_digit_h_s=1.10,
        max_digit_h_s=2.55,
        font_styles=("tibo", "hebo", "tiro"),
        min_score=cfg.ncc_digit_min_score,
    )
    if val is None or not (1 <= val <= 99) or bb is None:
        return None
    if is_above and bb.y0 <= 1.0:
        return None
    if not is_above and bb.y1 >= erased.shape[0] - 1.0:
        return None

    abs_cx = eff_x0 + bb.cx
    cx_frac = abs_cx / float(max(1, mw))
    if not (0.12 <= cx_frac <= 0.88):
        return None
    if abs(abs_cx - rest_cx_rel) > max(2.2 * s, 0.38 * mw):
        return None

    _, c_bw = cv2.threshold(erased, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n_cc, _, st_cc, _ = cv2.connectedComponentsWithStats(c_bw, connectivity=8)
    for lbl in range(1, n_cc):
        ax, ay, aw, ah, _ = [int(v) for v in st_cc[lbl]]
        if ah < 0.45 * s:
            continue
        if (ax + aw < bb.x0 - 0.1 * s or ax > bb.x1 + 0.1 * s) and (
            ay < bb.y1 and ay + ah > bb.y0
        ):
            if abs(ax - bb.x1) < 1.6 * s or abs(bb.x0 - (ax + aw)) < 1.6 * s:
                return None

    if is_above:
        # Reject volta brackets ("1.", "2."): horizontal dark run >= 2.5s just above the numeral.
        vy0 = max(0, int(round(bb.y0 - 0.90 * s)))
        vy1 = min(c_bw.shape[0], int(round(bb.y0 + 0.15 * s)))
        vx0 = max(0, int(round(bb.x0 - 0.50 * s)))
        vx1 = min(c_bw.shape[1], int(round(bb.x1 + 2.50 * s)))
        if vy1 > vy0 and vx1 > vx0:
            roof_cols = (c_bw[vy0:vy1, vx0:vx1] > 0).any(axis=0)
            h_run = 0
            max_h_run = 0
            for flag in roof_cols:
                if flag:
                    h_run += 1
                    if h_run > max_h_run:
                        max_h_run = h_run
                else:
                    h_run = 0
            if max_h_run >= 2.5 * s:
                return None
    return int(val)


def _detect_numbered_rest_in_empty_bar(
    gray: np.ndarray,
    bw: np.ndarray,
    clean: np.ndarray,
    clean_no_clefs: np.ndarray,
    staff_clean: np.ndarray,
    hollow_boxes: list[tuple[int, int, int, int]],
    rel_ys: tuple[float, float, float, float, float],
    system: System,
    xa: int,
    xb: int,
    ya: int,
    cfg: Config,
) -> int | None:
    """General rule: in an otherwise empty bar containing any rest symbol (whole rest,
    H-bar, vertical block rest, or combinations), read a count printed above y0 or below y4."""
    s = system.staff_space
    mw = clean.shape[1]
    if mw < 4:
        return None
    y0, _y1, _y2, _y3, y4 = system.line_ys
    h_img = bw.shape[0]

    # Exclude any leading time signature inside [xa..xa+4.2s] before empty-bar checks.
    eff_x0 = 0
    if mw > 4.5 * s and (staff_clean[:, : min(mw, max(4, int(round(3.5 * s))))] > 0).any():
        lead_ts = read_time_signature_in_window(
            gray, bw, system, xa, min(xb, xa + int(round(4.2 * s))), strict_mid_measure=False
        )
        if lead_ts is not None and (lead_ts[2] - xa) <= 0.60 * mw:
            eff_x0 = min(mw - 4, max(0, int(round(lead_ts[2] - xa + 0.15 * s))))

    if any(hx >= eff_x0 for (hx, _, _, _) in hollow_boxes):
        return None

    c_slice = clean[:, eff_x0:]
    cnc_slice = clean_no_clefs[:, eff_x0:]
    sc_slice = staff_clean[:, eff_x0:]
    if c_slice.shape[1] < 4 or _has_ledger_stack(cnc_slice, rel_ys, s):
        return None

    r_y0 = max(0, int(round(rel_ys[0])))
    r_y1m = min(c_slice.shape[0], max(r_y0 + 1, int(round(rel_ys[1] - 0.15 * s))))
    r_y3 = max(0, int(round(rel_ys[3])))
    r_y3p = min(c_slice.shape[0], max(0, int(round(rel_ys[3] + 0.15 * s))))
    r_y4p = min(c_slice.shape[0], int(round(rel_ys[4])) + 1)
    if r_y4p <= r_y0:
        return None
    top_space_dens = float((c_slice[r_y0:r_y1m, :] > 0).mean()) if r_y1m > r_y0 else 1.0
    bot_space_dens = float((c_slice[r_y3p:r_y4p, :] > 0).mean()) if r_y4p > r_y3p else 1.0
    lower_dens_eff = float((c_slice[r_y3:r_y4p, :] > 0).mean()) if r_y4p > r_y3 else 1.0
    if top_space_dens >= 0.085 or bot_space_dens >= 0.085 or lower_dens_eff >= 0.12:
        return None

    rest_x_spans: list[tuple[int, int]] = []
    rest_boxes: list[tuple[int, int, int, int]] = []  # slice-relative (x0, y0, x1, y1) on c_slice
    hbar_spans: list[tuple[int, int]] = []

    # Detect any H-bar rest spanning >= 1.2s around y2
    mid_lo = max(0, int(round(rel_ys[2] - 0.70 * s)))
    mid_hi = min(c_slice.shape[0], int(round(rel_ys[2] + 0.70 * s)))
    if mid_hi > mid_lo:
        mid_b = c_slice[mid_lo:mid_hi, :]
        min_t = max(2, int(round(0.30 * s)))
        h_run = 0
        best_h = 0
        h_start = 0
        b_start = 0
        b_end = 0
        for ic in range(mid_b.shape[1]):
            v_run = 0
            v_best = 0
            for px in mid_b[:, ic]:
                if px > 0:
                    v_run += 1
                    if v_run > v_best:
                        v_best = v_run
                else:
                    v_run = 0
            if v_best >= min_t:
                if h_run == 0:
                    h_start = ic
                h_run += 1
                if h_run > best_h:
                    best_h = h_run
                    b_start = h_start
                    b_end = ic
            else:
                h_run = 0
        if best_h >= 1.2 * s:
            hbar_spans.append((b_start, b_end + 1))
            rest_x_spans.append((eff_x0 + b_start, eff_x0 + b_end + 1))

    # Classify components strictly inside the staff [y0..y4] (numerals kissing y0/y4 sit outside)
    max_rest_h = cfg.whole_half_rest_max_height_s * s + 1.0
    band_y0 = max(0, int(round(rel_ys[0] + 0.05 * s)))
    band_y1 = min(cnc_slice.shape[0], int(round(rel_ys[4] - 0.05 * s)))
    band_slice = cnc_slice[band_y0:band_y1, :]
    n_cc, _, st_cc, _ = cv2.connectedComponentsWithStats(band_slice, connectivity=8)
    min_comp_area = max(3, int(round(0.05 * s * s)))
    slice_w = cnc_slice.shape[1]
    serif_pad = max(2, int(round(0.40 * s)))

    for lbl in range(1, n_cc):
        cx, cy, cw, ch, area = [int(v) for v in st_cc[lbl]]
        if area < min_comp_area:
            continue
        abs_cy0 = band_y0 + cy
        abs_cy1 = abs_cy0 + ch
        abs_mid_y = abs_cy0 + 0.5 * ch
        fill = area / float(max(1, cw * ch))

        # Thin staff-line slivers or measure-edge barline stubs
        if ch <= max(3, int(round(0.28 * s))):
            continue
        if (
            (cx <= 0.40 * s or (cx + cw) >= slice_w - 0.40 * s)
            and cw <= 0.42 * s
            and abs_cy0 <= rel_ys[0] + 0.35 * s
            and abs_cy1 >= rel_ys[4] - 0.35 * s
            and fill >= 0.60
        ):
            continue

        # Whole rest (hanging below y1)
        body_w = _rest_body_width(band_slice, cx, cy, cw, ch)
        is_whole = (
            cfg.whole_half_rest_min_width_s * s <= body_w <= cfg.whole_half_rest_max_width_s * s
            and cfg.whole_half_rest_min_height_s * s <= ch <= max_rest_h
            and fill >= 0.55
            and abs(abs_mid_y - (rel_ys[1] + 0.30 * s)) <= 0.45 * s
        )
        # Vertical block rest (1-space y1..y2 or 2-space y1..y3 breve/longa block)
        is_block = (
            0.22 * s <= cw <= 1.25 * s
            and 0.65 * s <= ch <= 2.35 * s
            and fill >= 0.60
            and abs_cy0 >= rel_ys[1] - 0.25 * s
            and abs_cy1 <= rel_ys[3] + 0.25 * s
        )
        in_hbar = any(not (cx + cw < hx0 - serif_pad or cx > hx1 + serif_pad) for (hx0, hx1) in hbar_spans)
        if is_whole or is_block or in_hbar:
            rest_boxes.append((cx, abs_cy0, cx + cw, abs_cy1))
            if is_whole or is_block:
                rest_x_spans.append((eff_x0 + cx, eff_x0 + cx + cw))
        else:
            # Any non-rest played symbol inside the staff disqualifies "empty rest bar"
            return None

    if not rest_x_spans:
        return None

    # Collect solid noteheads outside rest shapes (ignoring sub-notehead digit serifs outside the staff)
    for nx, ny, nw, nh in _extract_solid_notehead_boxes(cnc_slice, s):
        nx_mid = nx + 0.5 * nw
        ny_mid = ny + 0.5 * nh
        if ny_mid < rel_ys[0] - 2.0 * s or ny_mid > rel_ys[4] + 2.0 * s:
            continue
        in_rest = any(
            (rx0 - 2 <= nx_mid <= rx1 + 2) and (ry0 - 2 <= ny_mid <= ry1 + 2)
            for (rx0, ry0, rx1, ry1) in rest_boxes
        ) or any((hx0 - serif_pad <= nx_mid <= hx1 + serif_pad) for (hx0, hx1) in hbar_spans)
        if in_rest:
            continue
        # Outside [y0-0.35s .. y4+0.35s], tiny (<0.62s) blobs belong to text/digit loops rather than noteheads
        if (ny_mid < rel_ys[0] - 0.35 * s or ny_mid > rel_ys[4] + 0.35 * s) and (
            nw < 0.62 * s or nh < 0.62 * s
        ):
            continue
        return None

    # Reject note stems outside classified rest symbols
    mask_stem = sc_slice.copy()
    for rx0, _, rx1, _ in rest_boxes:
        mask_stem[:, max(0, rx0 - 1) : min(slice_w, rx1 + 2)] = 0
    for hx0, hx1 in hbar_spans:
        mask_stem[:, max(0, hx0 - serif_pad) : min(slice_w, hx1 + serif_pad + 1)] = 0
    min_stem_h = max(4, int(round(1.6 * s)))
    stem_cols = int(((mask_stem > 0).sum(axis=0) >= min_stem_h).sum())
    if stem_cols > max(2, int(round(0.25 * s))):
        return None

    rest_cx = 0.5 * (min(a for a, _ in rest_x_spans) + max(b for _, b in rest_x_spans))
    xa_eff = xa + eff_x0

    above_y0 = max(0, int(round(y0 - 3.8 * s)))
    above_y1 = min(h_img, int(round(y0 + 0.25 * s)))
    if above_y1 > above_y0 + 4:
        val_ab = _read_isolated_rest_count(
            gray[above_y0:above_y1, xa_eff:xb],
            s,
            is_above=True,
            staff_line_rel=int(round(y0)) - above_y0,
            rest_cx_rel=rest_cx,
            mw=mw,
            eff_x0=eff_x0,
            cfg=cfg,
        )
        if val_ab is not None:
            return val_ab

    below_y0 = max(0, int(round(y4 - 0.25 * s)))
    below_cap = min(y4 + 3.8 * s, system.crop_y1) if system.crop_y1 > y4 else (y4 + 3.8 * s)
    below_y1 = min(h_img, int(round(below_cap)))
    if below_y1 > below_y0 + 4:
        val_bl = _read_isolated_rest_count(
            gray[below_y0:below_y1, xa_eff:xb],
            s,
            is_above=False,
            staff_line_rel=int(round(y4)) - below_y0,
            rest_cx_rel=rest_cx,
            mw=mw,
            eff_x0=eff_x0,
            cfg=cfg,
        )
        if val_bl is not None:
            return val_bl

    return None


def _analyze_measure_contents(
    gray: np.ndarray,
    bw: np.ndarray,
    system: System,
    m_x0: float,
    m_x1: float,
    cfg: Config,
    med_nh_size: tuple[float, float] | None = None,
    time_sig: tuple[int, int] = (4, 4),
    beats_per_bar: float = 4.0,
) -> dict:
    """Analyze musical content inside one measure [m_x0, m_x1] in the active time signature."""
    h, w = bw.shape
    s = system.staff_space
    y0, y1, y2, y3, y4 = system.line_ys
    ts_num, ts_denom = time_sig
    q_scale = _quarter_to_beat_scale(ts_num, ts_denom)

    bar_trim = 0.22 * s if (m_x1 - m_x0) >= 1.2 * s else 0.15 * s
    xa = max(0, int(round(m_x0 + bar_trim)))
    xb = min(w, int(round(m_x1 - bar_trim)))
    ya = max(0, int(round(y0 - 3.6 * s)))
    yb = min(h, int(round(y4 + 3.0 * s)))
    if xb <= xa + 2 or yb <= ya + 4:
        return {
            "has_multibar_rest": False,
            "multibar_count": 1,
            "hbar_count_unread": False,
            "has_whole_rest": False,
            "has_half_rest": False,
            "has_trailing_rest": False,
            "is_cue_rest": False,
            "is_full_rest_bar": False,
            "has_small_cue_notes": False,
            "has_cue_label": False,
            "has_held_note": False,
            "has_fermata": False,
            "is_busy_running": False,
            "trailing_rest_beats": 0.0,
            "leading_rest_beats": 0.0,
            "has_pickup_in_last_beat": False,
            "note_count": 0,
        }

    sub_bw = bw[ya:yb, xa:xb]
    # Refine each of the 5 staff line ys locally inside [xa..xb] so slight page skew
    # never leaves a 1-2px horizontal staff-line stub that mimics a beam or occludes whole rests.
    local_rel_ys: list[float] = []
    search_r = max(1, int(round(0.24 * s)))
    for ly in system.line_ys:
        ry_nom = int(round(ly - ya))
        r0 = max(0, ry_nom - search_r)
        r1 = min(sub_bw.shape[0] - 1, ry_nom + search_r)
        if r1 >= r0:
            row_sums = (sub_bw[r0 : r1 + 1, :] > 0).sum(axis=1)
            best_off = int(np.argmax(row_sums))
            if row_sums[best_off] >= 0.45 * sub_bw.shape[1]:
                local_rel_ys.append(float(r0 + best_off))
            else:
                local_rel_ys.append(float(ry_nom))
        else:
            local_rel_ys.append(float(ry_nom))
    rel_ys = tuple(local_rel_ys)
    clean = erase_staff_lines(sub_bw, rel_ys, s)

    staff_top = max(0, int(round(rel_ys[0])))
    staff_bot = min(clean.shape[0], int(round(rel_ys[4])) + 1)
    staff_clean = clean[staff_top:staff_bot, :]
    mw = clean.shape[1]

    # 1. Multi-bar rest:
    # Style A: thick H-bar centered on y2 (line 3) + bold printed count above staff.
    # Style B (Henle/classical): bold horizontal bar in space 2 [y1..y2] (width >= 1.25s)
    #          + tall bold numeral (1.50s..2.50s tall) centered above y0.
    has_multibar_rest = False
    multibar_count = 1
    above_y0 = max(0, int(round(y0 - 3.6 * s)))
    above_y1 = min(h, int(round(y0 + 0.35 * s)))
    above_crop = gray[above_y0:above_y1, xa:xb]
    staff_top_rel_ab = int(round(y0)) - above_y0
    tall_cnt, tall_conf, tall_bb = read_number_from_crop(
        above_crop,
        staff_space=s,
        min_digit_h_s=1.50,
        max_digit_h_s=2.50,
        font_styles=("tibo", "hebo", "tiro"),
        min_score=max(0.42, cfg.ncc_digit_min_score - 0.05),
        filter_staff_connected_y=staff_top_rel_ab,
    )
    # Helper to verify a candidate multi-bar numeral is isolated (not inside text like "Molto")
    # and centered over a sparse measure without running stems.
    _, ab_bw = cv2.threshold(above_crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n_ab, _, st_ab, _ = cv2.connectedComponentsWithStats(ab_bw, connectivity=8)

    def _is_isolated_multibar_numeral(bb: BBox) -> bool:
        if bb.y0 <= 1.0:
            return False
        cx_frac = bb.cx / float(max(1, xb - xa))
        if not (0.14 <= cx_frac <= 0.86):
            return False
        for lbl in range(1, n_ab):
            ax, ay, aw, ah, _ = [int(v) for v in st_ab[lbl]]
            if ah < 0.45 * s or ay + ah >= staff_top_rel_ab - 2:
                continue
            if (ax + aw < bb.x0 - 0.1 * s or ax > bb.x1 + 0.1 * s) and (
                ay < bb.y1 and ay + ah > bb.y0
            ):
                if abs(ax - bb.x1) < 1.8 * s or abs(bb.x0 - (ax + aw)) < 1.8 * s:
                    return False
        return True

    stem_cols = int(((staff_clean > 0).sum(axis=0) >= max(4, int(round(1.8 * s)))).sum())
    lower_staff = clean[int(round(rel_ys[3])) : staff_bot, :]
    lower_dens = float((lower_staff > 0).mean()) if lower_staff.size > 0 else 0.0

    if (
        tall_cnt is not None
        and 2 <= tall_cnt <= 99
        and tall_bb is not None
        and _is_isolated_multibar_numeral(tall_bb)
        and lower_dens < 0.14
    ):
        # Check horizontal rest bar in space 2 [y1+1 .. y2+0.45s] using row-run span
        bar_y0 = max(0, int(round(rel_ys[1] + 0.08 * s)))
        bar_y1 = min(clean.shape[0], int(round(rel_ys[2] + 0.45 * s)))
        bar_band = clean[bar_y0:bar_y1, :]
        if bar_band.size > 0:
            col_dark_rows = (bar_band > 0).sum(axis=0)
            thick_cols = col_dark_rows >= max(3, int(round(0.32 * s)))
            run = 0
            max_run = 0
            run_start = 0
            best_start = 0
            best_end = 0
            for idx_c, v in enumerate(thick_cols):
                if v:
                    if run == 0:
                        run_start = idx_c
                    run += 1
                    if run > max_run:
                        max_run = run
                        best_start = run_start
                        best_end = idx_c
                else:
                    run = 0
            bar_cx_frac = (0.5 * (best_start + best_end)) / float(max(1, mw))
            if max_run >= cfg.multibar_bar_min_width_s * s and 0.18 <= bar_cx_frac <= 0.82:
                # Check stems OUTSIDE the multi-bar rest H-bar + end-serifs
                mask_outside = staff_clean.copy()
                ex0 = max(0, best_start - max(2, int(round(0.35 * s))))
                ex1 = min(mw, best_end + max(3, int(round(0.35 * s))))
                mask_outside[:, ex0:ex1] = 0
                stem_cols_out = int(((mask_outside > 0).sum(axis=0) >= max(4, int(round(1.8 * s)))).sum())
                if stem_cols_out <= max(2, int(round(0.25 * s))):
                    has_multibar_rest = True
                    multibar_count = tall_cnt

    if not has_multibar_rest:
        mid_y_lo = max(0, int(round(rel_ys[2] - 0.70 * s)))
        mid_y_hi = min(clean.shape[0], int(round(rel_ys[2] + 0.70 * s)))
        mid_band = clean[mid_y_lo:mid_y_hi, :]
        if mid_band.size > 0:
            min_bar_t = max(2, int(round(0.32 * s)))
            thick_cols = np.zeros(mid_band.shape[1], dtype=bool)
            for idx_c in range(mid_band.shape[1]):
                v_run = 0
                v_best = 0
                for px in mid_band[:, idx_c]:
                    if px > 0:
                        v_run += 1
                        if v_run > v_best:
                            v_best = v_run
                    else:
                        v_run = 0
                thick_cols[idx_c] = v_best >= min_bar_t
            run = 0
            max_run = 0
            run_start = 0
            best_start_b = 0
            best_end_b = 0
            for idx_c, v in enumerate(thick_cols):
                if v:
                    if run == 0:
                        run_start = idx_c
                    run += 1
                    if run > max_run:
                        max_run = run
                        best_start_b = run_start
                        best_end_b = idx_c
                else:
                    run = 0
            strict_ok = stem_cols <= max(3, int(round(0.35 * s))) and lower_dens < 0.12
            wide_hbar_ok = False
            eff_x0 = 0
            bar_has_hollow = False
            if max_run >= cfg.multibar_bar_min_width_s * s:
                # Reject hollow half/whole noteheads overlapping the candidate bar segment.
                bar_x0 = max(0, best_start_b - 2)
                bar_x1 = min(staff_clean.shape[1], best_end_b + 3)
                hc_cnt, hc_hier = cv2.findContours(
                    staff_clean[:, bar_x0:bar_x1], cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
                )
                if hc_hier is not None:
                    for h_idx, h_cnt in enumerate(hc_cnt):
                        if hc_hier[0][h_idx][3] != -1:
                            _, _, hcw, hch = cv2.boundingRect(h_cnt)
                            hca = cv2.contourArea(h_cnt)
                            if (
                                0.56 * s <= hcw <= 1.45 * s
                                and 0.38 * s <= hch <= 1.10 * s
                                and hca >= 0.32 * hcw * hch
                            ):
                                bar_has_hollow = True
                                break
                if not strict_ok and max_run >= 1.8 * s and not bar_has_hollow:
                    # Relax stem/density checks only for wide H-bars (tall end-serifs or leading
                    # meter) when no solid noteheads or middle stems exist past any leading meter.
                    if best_start_b >= int(round(1.2 * s)):
                        lead_ts = read_time_signature_in_window(
                            gray, bw, system, xa, xa + best_start_b, strict_mid_measure=False
                        )
                        if lead_ts is not None:
                            eff_x0 = min(mw, max(0, int(round(lead_ts[2] - xa + 0.15 * s))))
                    mask_outside_b = staff_clean[:, eff_x0:].copy()
                    serif_pad = max(2, int(round(0.35 * s)))
                    for sx_c in (best_start_b, best_end_b):
                        ex0_b = max(0, sx_c - serif_pad - eff_x0)
                        ex1_b = min(mask_outside_b.shape[1], sx_c + serif_pad + 1 - eff_x0)
                        if ex1_b > ex0_b:
                            mask_outside_b[:, ex0_b:ex1_b] = 0
                    min_stem_h = max(4, int(round(1.8 * s)))
                    stem_cols_b = 0
                    for idx_c in range(mask_outside_b.shape[1]):
                        s_run = 0
                        s_best = 0
                        for px in mask_outside_b[:, idx_c]:
                            if px > 0:
                                s_run += 1
                                if s_run > s_best:
                                    s_best = s_run
                            else:
                                s_run = 0
                        if s_best >= min_stem_h:
                            stem_cols_b += 1
                    eff_lower = lower_staff[:, eff_x0:]
                    eff_lower_dens = float((eff_lower > 0).mean()) if eff_lower.size > 0 else 0.0
                    has_solid_nh = any(
                        nh_h >= 0.70 * s and nh_w >= 0.72 * s
                        for (_, _, nh_w, nh_h) in _extract_solid_notehead_boxes(staff_clean[:, eff_x0:], s)
                    )
                    wide_hbar_ok = (
                        stem_cols_b <= max(3, int(round(0.35 * s)))
                        and eff_lower_dens < 0.10
                        and not has_solid_nh
                    )
            if (
                not bar_has_hollow
                and max_run >= cfg.multibar_bar_min_width_s * s
                and (strict_ok or wide_hbar_ok)
            ):
                ab_crop_b = above_crop[:, eff_x0:] if eff_x0 > 0 else above_crop
                cnt, _, cnt_bb = read_number_from_crop(
                    ab_crop_b,
                    staff_space=s,
                    min_digit_h_s=1.45,
                    max_digit_h_s=2.50,
                    font_styles=("tibo", "hebo", "tiro"),
                    min_score=cfg.ncc_digit_min_score,
                    filter_staff_connected_y=staff_top_rel_ab,
                )
                if cnt_bb is not None and eff_x0 > 0:
                    cnt_bb = BBox(cnt_bb.x0 + eff_x0, cnt_bb.y0, cnt_bb.x1 + eff_x0, cnt_bb.y1)
                hbar_cx = 0.5 * (best_start_b + best_end_b)
                if (
                    (cnt is None or cnt < 2 or cnt > 99 or cnt_bb is None or not _is_isolated_multibar_numeral(cnt_bb))
                    and max_run >= cfg.hbar_unread_min_width_s * s
                ):
                    # Try reading count digits touching y0 (after clearing the top staff-line band)
                    # or slightly smaller counts centered directly over a wide confirmed H-bar.
                    above_erased = above_crop.copy()
                    half_ab = max(1, int(round(0.12 * s)))
                    y0_a = max(0, staff_top_rel_ab - half_ab)
                    y0_b = min(above_erased.shape[0], staff_top_rel_ab + half_ab + 1)
                    above_erased[y0_a:y0_b, :] = 255
                    if y0_b < above_erased.shape[0]:
                        above_erased[y0_b:, :] = 255
                    hx0 = max(eff_x0, int(round(best_start_b - 0.5 * s)))
                    hx1 = min(above_erased.shape[1], int(round(best_end_b + 0.5 * s)))
                    sub_ab = above_erased[:, hx0:hx1] if hx1 > hx0 + 4 else above_erased[:, eff_x0:]
                    sub_off = hx0 if hx1 > hx0 + 4 else eff_x0
                    cnt2, conf2, bb2 = read_number_from_crop(
                        sub_ab,
                        staff_space=s,
                        min_digit_h_s=1.20,
                        max_digit_h_s=2.50,
                        font_styles=("tibo", "hebo", "tiro"),
                        min_score=cfg.ncc_digit_min_score,
                    )
                    if cnt2 is not None and 2 <= cnt2 <= 99 and bb2 is not None:
                        abs_bb2 = BBox(bb2.x0 + sub_off, bb2.y0, bb2.x1 + sub_off, bb2.y1)
                        if _is_isolated_multibar_numeral(abs_bb2) and abs(abs_bb2.cx - hbar_cx) <= max(1.8 * s, 0.35 * max_run):
                            cnt, _, cnt_bb = cnt2, conf2, abs_bb2
                if (
                    (cnt is None or cnt < 2 or cnt > 99 or cnt_bb is None or not _is_isolated_multibar_numeral(cnt_bb))
                    and max_run >= cfg.hbar_unread_min_width_s * s
                ):
                    # Also handle rest counts set inside the upper staff (above y2, straddling y0)
                    # centered over a clear wide H-bar (modern editions setting digits inside the staff).
                    upper_lim = min(clean.shape[0], int(round(rel_ys[2] + 0.25 * s)))
                    sub_clean = clean[:upper_lim, best_start_b : best_end_b + 1]
                    if sub_clean.size > 0:
                        nc_u, lbls_u, st_u, _ = cv2.connectedComponentsWithStats(sub_clean, connectivity=8)
                        digit_mask = np.zeros_like(sub_clean)
                        for ui in range(1, nc_u):
                            ux, uy, uw, uh, _ = [int(v) for v in st_u[ui]]
                            if (
                                1.1 * s <= uh <= 2.6 * s
                                and uw <= 2.8 * s
                                and uy >= int(round(rel_ys[0] - 0.90 * s))
                                and int(round(rel_ys[0] - 0.05 * s)) <= (uy + uh) <= int(round(rel_ys[2] - 0.05 * s))
                            ):
                                digit_mask[lbls_u == ui] = 255
                        if digit_mask.any():
                            pad_img = np.full((upper_lim + 4, sub_clean.shape[1] + 8), 255, dtype=np.uint8)
                            pad_img[2 : 2 + upper_lim, 4 : 4 + sub_clean.shape[1]][digit_mask > 0] = 0
                            cnt3, conf3, bb3 = read_number_from_crop(
                                pad_img,
                                staff_space=s,
                                min_digit_h_s=1.20,
                                max_digit_h_s=2.50,
                                font_styles=("tibo", "hebo", "tiro"),
                                min_score=cfg.ncc_digit_min_score,
                            )
                            if cnt3 is not None and 2 <= cnt3 <= 99 and bb3 is not None:
                                cx3 = best_start_b + bb3.cx - 4
                                if abs(cx3 - hbar_cx) <= max(1.8 * s, 0.35 * max_run):
                                    cnt = cnt3
                                    cnt_bb = BBox(
                                        best_start_b + bb3.x0 - 4,
                                        bb3.y0,
                                        best_start_b + bb3.x1 - 4,
                                        bb3.y1,
                                    )
                                    has_multibar_rest = True
                                    multibar_count = cnt3
                if (
                    not has_multibar_rest
                    and cnt is not None
                    and 2 <= cnt <= 99
                    and cnt_bb is not None
                    and _is_isolated_multibar_numeral(cnt_bb)
                ):
                    has_multibar_rest = True
                    multibar_count = cnt

    # Style C (Henle/classical vertical breve/longa rest blocks instead of wide H-bars):
    # Isolated tall numeral above staff centered over a local column window whose ink sits
    # predominantly in the middle band [y1..y3] (handles trailing cue clefs inside the measure).
    if (
        not has_multibar_rest
        and tall_cnt is not None
        and 2 <= tall_cnt <= 99
        and tall_conf >= 0.45
        and tall_bb is not None
        # No H-bar confirms this style, so its numeral keeps the usual digit width: only an
        # H-bar style may use the wider limit (a pencilled fingering over notes is wide too).
        and tall_bb.width <= 1.55 * s
        and _is_isolated_multibar_numeral(tall_bb)
    ):
        st0 = max(0, int(round(rel_ys[0])))
        st1 = min(clean.shape[0], int(round(rel_ys[1])))
        st3 = min(clean.shape[0], int(round(rel_ys[3])))
        st4 = min(clean.shape[0], int(round(rel_ys[4])) + 1)
        wx0 = max(0, int(round(tall_bb.cx - 1.5 * s)))
        wx1 = min(mw, int(round(tall_bb.cx + 1.5 * s)))
        if wx1 <= wx0 + 2:
            wx0, wx1 = 0, mw
        top_band = clean[st0:st1, wx0:wx1]
        mid_band = clean[st1:st3, wx0:wx1]
        bot_band = clean[st3:st4, wx0:wx1]
        win_staff = clean[st0:st4, wx0:wx1]
        top_dens = float((top_band > 0).mean()) if top_band.size > 0 else 1.0
        mid_dens = float((mid_band > 0).mean()) if mid_band.size > 0 else 0.0
        bot_dens = float((bot_band > 0).mean()) if bot_band.size > 0 else 1.0
        tot_dens = float((win_staff > 0).mean()) if win_staff.size > 0 else 1.0
        if (
            top_dens < 0.085
            and bot_dens < 0.075
            and tot_dens < 0.16
            and mid_dens >= 0.035
            and mid_dens >= 1.55 * max(top_dens, bot_dens, 0.01)
            # A fingering over a run of played notes is not a rest count: reject when the
            # numeral is off-centre AND the bar has 5+ note stems (a real multi-rest bar may
            # share its bar with a few cue notes, but not with a run of stems).
            and not (
                abs(tall_bb.cx - 0.5 * mw) > max(1.5 * s, 0.22 * mw)
                and _count_note_stems(clean, rel_ys, s) >= 5
            )
        ):
            has_multibar_rest = True
            multibar_count = tall_cnt

    # Style D: an H-bar whose count could not be read. It is still a rest bar; its length
    # stays unknown here and is taken from the printed bar numbers when they show the gap.
    hbar_count_unread = bool(
        not has_multibar_rest
        and lower_dens < 0.14
        and _find_unnumbered_hbar(clean, rel_ys, s, cfg.hbar_unread_min_width_s)
    )

    # 2. Whole rest (hangs below line 2: y1) or half rest (sits on line 3: y2),
    # plus cue rests placed under/above the staff ([y0-1.5s..y0] or [y4..y4+1.5s]).
    has_whole_rest = False
    has_half_rest = False
    has_cue_edge_rest = False
    max_rest_h = cfg.whole_half_rest_max_height_s * s + 1.0
    num_l, _, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    for lbl in range(1, num_l):
        rx, ry, rw, rh, area = [int(v) for v in stats[lbl]]
        if (
            cfg.whole_half_rest_min_width_s * s
            <= _rest_body_width(clean, rx, ry, rw, rh)
            <= cfg.whole_half_rest_max_width_s * s
            and cfg.whole_half_rest_min_height_s * s <= rh <= max_rest_h
            and area >= 0.55 * rw * rh
        ):
            abs_cy = ya + ry + 0.5 * rh
            if abs(abs_cy - (y1 + 0.30 * s)) <= 0.35 * s:
                has_whole_rest = True
            elif abs(abs_cy - (y2 - 0.30 * s)) <= 0.35 * s:
                has_half_rest = True
            elif (y0 - 1.55 * s <= abs_cy <= y0 + 0.10 * s) or (y4 - 0.10 * s <= abs_cy <= y4 + 1.55 * s):
                has_cue_edge_rest = True

    # Extract embedded clefs so cue clefs (and return-to-part clefs) inside a cue passage
    # never mimic tall played stems or block cue recognition, while normal-size notes stay guarded.
    embedded_clefs = _find_mid_measure_clefs(clean, system, ya)
    has_foreign_cue_clef = any(cname != system.opening_clef for cname, *_ in embedded_clefs)
    clean_no_clefs = clean.copy() if embedded_clefs else clean
    for _, rx, ry, rw, rh in embedded_clefs:
        y_a = max(0, ry - 1)
        y_b = min(clean_no_clefs.shape[0], ry + rh + 2)
        x_a = max(0, rx - 1)
        x_b = min(clean_no_clefs.shape[1], rx + rw + 2)
        clean_no_clefs[y_a:y_b, x_a:x_b] = 0
    staff_no_clefs = clean_no_clefs[staff_top:staff_bot, :]

    # 3. Strict per-page cue-note detection:
    # A cue requires noteheads CLEARLY smaller than the page's normal noteheads,
    # zero normal-sized/hollow noteheads or tall stems (ignoring any embedded cue clef),
    # AND a corroborating rest under/alongside or an instrument label (Vla., Vc., Pno., Ob., etc.).
    staff_ink_dens = float((staff_no_clefs > 0).mean()) if staff_no_clefs.size > 0 else 0.0
    med_nh_h, med_nh_w = med_nh_size if med_nh_size is not None else (0.90 * s, 1.05 * s)

    # Extract hollow contours first (both for cue guard excluding clefs and full played-note detection).
    # Reject flat rectangular white gaps inside double-16th beams and tiny sub-notehead specks.
    has_held_note = False
    hollow_boxes: list[tuple[int, int, int, int]] = []
    contours, hierarchy = cv2.findContours(staff_clean, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            if hierarchy[0][idx][3] != -1:
                hx, hy, hw, hh = cv2.boundingRect(cnt)
                c_area = cv2.contourArea(cnt)
                aspect_h = hw / float(max(1, hh))
                rect_fill = c_area / float(max(1, hw * hh))
                is_beam_gap = (rect_fill >= 0.88 and aspect_h >= 1.75) or (hw > 1.35 * s)
                if (
                    0.56 * s <= hw <= 1.45 * s
                    and 0.38 * s <= hh <= 1.10 * s
                    and not is_beam_gap
                    and c_area >= 0.32 * hw * hh
                ):
                    has_held_note = True
                    hollow_boxes.append((hx, hy, hw, hh))

    has_held_note_no_clef = has_held_note
    if embedded_clefs and has_held_note:
        has_held_note_no_clef = False
        c_nc, h_nc = cv2.findContours(staff_no_clefs, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if h_nc is not None:
            for idx, cnt in enumerate(c_nc):
                if h_nc[0][idx][3] != -1:
                    hx, hy, hw, hh = cv2.boundingRect(cnt)
                    c_area = cv2.contourArea(cnt)
                    aspect_h = hw / float(max(1, hh))
                    rect_fill = c_area / float(max(1, hw * hh))
                    is_beam_gap = (rect_fill >= 0.88 and aspect_h >= 1.75) or (hw > 1.35 * s)
                    if (
                        0.56 * s <= hw <= 1.45 * s
                        and 0.38 * s <= hh <= 1.10 * s
                        and not is_beam_gap
                        and c_area >= 0.32 * hw * hh
                    ):
                        has_held_note_no_clef = True
                        break

    nh_band_y0 = max(0, int(round(rel_ys[0] - 2.0 * s)))
    nh_band_y1 = min(clean.shape[0], int(round(rel_ys[4] + 2.0 * s)))
    nh_band_clean = clean_no_clefs[nh_band_y0:nh_band_y1, :] if nh_band_y1 > nh_band_y0 else clean_no_clefs[0:0, :]
    nh_boxes_cue = _extract_solid_notehead_boxes(nh_band_clean, s)
    nh_blobs = [(cw, ch) for (_, _, cw, ch) in nh_boxes_cue]
    nh_heights = [ch for _, ch in nh_blobs]

    med_nh_blob_h = float(np.median(nh_heights)) if nh_heights else 0.0
    small_cue_ovals = [
        (cw, ch)
        for (cw, ch) in nh_blobs
        if (
            max(3, int(round(0.34 * s))) <= ch <= 0.74 * med_nh_h
            and max(3, int(round(0.38 * s))) <= cw <= 0.76 * med_nh_w
            and 0.72 <= (cw / float(max(1, ch))) <= 1.65
        )
    ]
    normal_solid_ovals = [
        (cw, ch)
        for (cw, ch) in nh_blobs
        if (
            ch >= 0.78 * med_nh_h
            and cw >= 0.78 * med_nh_w
            and 0.65 <= (cw / float(max(1, ch))) <= 1.55
        )
    ]
    has_normal_solid_nh = bool(normal_solid_ovals) and not (
        len(small_cue_ovals) >= max(3, 4 * len(normal_solid_ovals))
        and med_nh_blob_h <= 0.73 * med_nh_h
    )

    # Check single-stem vertical run inside measure (invariant to diagonal beamed cue arpeggios)
    max_stem_h = 0
    if not has_held_note_no_clef and (small_cue_ovals or has_foreign_cue_clef or (has_whole_rest and staff_ink_dens > 0.04)):
        max_stem_h, _ = _column_vertical_runs(nh_band_clean)

    # Check instrument cue label above or below staff if candidate small noteheads, foreign clef, or whole-rest + ink
    has_cue_label = False
    if (not has_held_note_no_clef and not has_normal_solid_nh and max_stem_h < int(round(2.75 * s))) and (
        len(small_cue_ovals) >= 1
        or has_foreign_cue_clef
        or (has_whole_rest and staff_ink_dens > 0.04)
    ):
        below_y0 = max(0, int(round(y4 - 0.25 * s)))
        below_y1 = min(h, int(round(y4 + 3.0 * s)))
        below_crop = gray[below_y0:below_y1, xa:xb] if below_y1 > below_y0 else gray[0:0, 0:0]
        lbl_thresh = 0.45 if (len(small_cue_ovals) >= 2 and med_nh_blob_h <= 0.74 * med_nh_h) else 0.58
        cue_lbl_above = _match_label_in_crop(above_crop, CUE_LABELS, s, min_score=lbl_thresh)
        cue_lbl_below = (
            None
            if cue_lbl_above is not None
            else _match_label_in_crop(below_crop, CUE_LABELS, s, min_score=lbl_thresh)
        )
        has_cue_label = (cue_lbl_above is not None) or (cue_lbl_below is not None)

    has_small_cue_notes = bool(
        not has_held_note_no_clef
        and not has_normal_solid_nh
        and max_stem_h < int(round(2.75 * s))
        and (len(small_cue_ovals) >= 2 or (len(small_cue_ovals) >= 1 and (has_cue_label or has_foreign_cue_clef)))
        and len(nh_heights) > 0
        and med_nh_blob_h <= 0.74 * med_nh_h
        and len(small_cue_ovals) >= int(0.75 * len(nh_blobs))
    )

    has_cue_rest_marker = bool(has_whole_rest or has_half_rest or has_cue_edge_rest)
    is_cue_rest = bool(
        not has_multibar_rest
        and not has_held_note_no_clef
        and not has_normal_solid_nh
        and (
            (has_small_cue_notes and (has_cue_rest_marker or has_cue_label or has_foreign_cue_clef))
            or (
                has_whole_rest
                and has_cue_label
                and staff_ink_dens > 0.04
                and max_stem_h < int(round(2.75 * s))
                and (not nh_heights or med_nh_blob_h <= 0.74 * med_nh_h)
            )
            or (
                has_foreign_cue_clef
                and has_cue_label
                and staff_ink_dens > 0.02
                and max_stem_h < int(round(2.75 * s))
                and (not nh_heights or med_nh_blob_h <= 0.74 * med_nh_h)
            )
        )
    )

    # 4. Fermata detection above y0 (symmetric downward-curving arc + centered dot)
    has_fermata = False
    above_clean = clean[: max(1, staff_top - int(round(0.25 * s))), :]
    if above_clean.size > 0:
        n_ab, _, st_ab, _ = cv2.connectedComponentsWithStats(above_clean, connectivity=8)
        for lbl in range(1, n_ab):
            fx, fy, fw, fh, farea = [int(v) for v in st_ab[lbl]]
            if 1.15 * s <= fw <= 2.4 * s and 0.45 * s <= fh <= 1.05 * s and farea <= 0.50 * fw * fh:
                arc = above_clean[fy : fy + fh, fx : fx + fw]
                top_mid = (arc[: max(1, fh // 2), fw // 3 : (2 * fw) // 3] > 0).sum()
                bot_mid = (arc[max(1, fh // 2) :, fw // 3 : (2 * fw) // 3] > 0).sum()
                if top_mid <= bot_mid:
                    continue
                dot_y0 = fy + int(round(0.50 * fh))
                dot_y1 = min(above_clean.shape[0], fy + fh + int(round(0.60 * s)))
                dot_x0 = fx + int(round(0.32 * fw))
                dot_x1 = fx + int(round(0.68 * fw))
                dot_patch = above_clean[dot_y0:dot_y1, dot_x0:dot_x1]
                dot_px = int((dot_patch > 0).sum()) if dot_patch.size > 0 else 0
                if max(2, int(round(0.04 * s * s))) <= dot_px <= max(12, int(round(0.30 * s * s))):
                    has_fermata = True
                    break

    # 5. Trailing rest & busy running 8ths/16ths detection
    trail_w = min(mw, max(4, int(round(2.6 * s))))
    trail = staff_clean[:, max(0, mw - trail_w) :]
    trail_dens = float((trail > 0).mean()) if trail.size > 0 else 0.0

    half_start = max(0, mw // 2)
    tail_half = clean[:, half_start:]
    beam_h = max(3, int(round(0.24 * s)))
    beam_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(4, int(round(1.5 * s))), beam_h))
    beams = cv2.morphologyEx(tail_half, cv2.MORPH_OPEN, beam_k)
    has_beam_in_tail = float((beams > 0).sum()) >= max(10.0, 0.95 * s * s)

    final_slice = staff_clean[:, max(0, mw - max(3, int(round(1.35 * s)))) :]
    final_dens = float((final_slice > 0).mean()) if final_slice.size > 0 else 0.0

    # 6. True unbroken note-to-note silence, rest glyphs, last-beat pickups, and note count
    trailing_rest_beats = 0.0
    leading_rest_beats = 0.0
    has_pickup_in_last_beat = False
    note_count = 0
    is_full_rest_bar = False

    if not has_multibar_rest and not is_cue_rest:
        gen_cnt = _detect_numbered_rest_in_empty_bar(
            gray,
            bw,
            clean,
            clean_no_clefs,
            staff_clean,
            hollow_boxes,
            rel_ys,
            system,
            xa,
            xb,
            ya,
            cfg,
        )
        if gen_cnt is not None:
            hbar_count_unread = False
            if gen_cnt >= 2:
                has_multibar_rest = True
                multibar_count = gen_cnt
            else:
                has_multibar_rest = False
                multibar_count = 1
                has_whole_rest = True
                is_full_rest_bar = True

    if has_multibar_rest:
        is_full_rest_bar = True
        trailing_rest_beats = float(beats_per_bar * multibar_count)
        leading_rest_beats = float(beats_per_bar * multibar_count)
    elif is_cue_rest or hbar_count_unread or is_full_rest_bar:
        is_full_rest_bar = True
        trailing_rest_beats = float(beats_per_bar)
        leading_rest_beats = float(beats_per_bar)
    else:
        pitch_y0 = max(0, int(round(rel_ys[0] - 3.4 * s)))
        pitch_y1 = min(clean_no_clefs.shape[0], int(round(rel_ys[4] + 2.8 * s)))
        pitch_clean = clean_no_clefs[pitch_y0:pitch_y1, :]
        n_pc, _, st_pc, _ = cv2.connectedComponentsWithStats(pitch_clean, connectivity=8)

        note_events: list[tuple[int, int]] = []  # (x0, x1) played notes/chords
        rest_glyphs: list[tuple[int, int, float]] = []  # (x0, x1, real_beats)
        rest_boxes: list[tuple[int, int, int, int]] = []  # (x0, y0, x1, y1) in clean-relative coords
        min_comp_area = max(3, int(round(0.05 * s * s)))
        note_band_top = rel_ys[0] - 1.50 * s
        note_band_bot = rel_ys[4] + 1.45 * s

        # Classify bar rests and standalone quarter/eighth rests FIRST so curved rest bellies
        # and eighth-rest dots are never miscounted as solid played noteheads.
        for lbl in range(1, n_pc):
            cx, cy, cw, ch, area = [int(v) for v in st_pc[lbl]]
            if area < min_comp_area:
                continue
            abs_cy0 = pitch_y0 + cy
            abs_cy1 = abs_cy0 + ch
            abs_mid_y = abs_cy0 + 0.5 * ch
            ry0_s = (abs_cy0 - rel_ys[0]) / float(max(1.0, s))
            ry1_s = (abs_cy1 - rel_ys[0]) / float(max(1.0, s))
            fill = area / float(max(1, cw * ch))

            # Bar rest block (whole/half rest strictly without attached stem/notehead). Its width
            # is judged on its body: the staff-line row it hangs from / sits on can stay attached
            # one pixel wider than the block, depending on how it falls on the pixel grid.
            body_w = _rest_body_width(pitch_clean, cx, cy, cw, ch)
            is_bar_rest = (
                cfg.whole_half_rest_min_width_s * s <= body_w <= cfg.whole_half_rest_max_width_s * s
                and cfg.whole_half_rest_min_height_s * s <= ch <= max_rest_h
                and fill >= 0.55
                and (
                    abs(abs_mid_y - (rel_ys[1] + 0.30 * s)) <= 0.40 * s
                    or abs(abs_mid_y - (rel_ys[2] - 0.30 * s)) <= 0.40 * s
                )
            )
            if is_bar_rest:
                rest_boxes.append((cx, abs_cy0, cx + cw, abs_cy1))
                if abs(abs_mid_y - (rel_ys[2] - 0.30 * s)) <= 0.40 * s:
                    half_b = min(max(0.5, beats_per_bar - 0.5), 2.0 * q_scale)
                    rest_glyphs.append((cx, cx + cw, half_b))
                continue

            # Standalone quarter / eighth rest inside staff (real engraved shape via vertical run + band,
            # or synthetic squiggly / rectangular quarter rest, excluding hollow notes & `#`/`b`/`nat` accidentals).
            overlaps_hollow = any(
                not (cx + cw <= hx or cx >= hx + hw) for (hx, _, hw, _) in hollow_boxes
            )
            if (
                not overlaps_hollow
                and abs_cy0 >= rel_ys[0] - 0.25 * s
                and abs_cy1 <= rel_ys[4] + 0.25 * s
                and 0.25 * s <= cw <= 1.40 * s
                and 0.95 * s <= ch <= 3.55 * s
            ):
                comp_sub = pitch_clean[cy : cy + ch, cx : cx + cw]
                max_vrun, col_runs = _column_vertical_runs(comp_sub)
                vrun_frac = max_vrun / float(max(1, ch))
                is_double_bar_acc = _has_double_vertical_bars(col_runs, ch, s)

                is_real_qrest = (
                    not is_double_bar_acc
                    and 0.15 <= ry0_s <= 0.95
                    and 3.05 <= ry1_s <= 3.85
                    and 0.80 * s <= cw <= 1.40 * s
                    and 2.50 * s <= ch <= 3.55 * s
                    and 0.22 <= fill <= 0.54
                    and vrun_frac <= 0.80
                )
                is_real_8rest = (
                    not is_double_bar_acc
                    and 0.85 <= ry0_s <= 1.65
                    and 2.60 <= ry1_s <= 3.55
                    and 0.65 * s <= cw <= 1.40 * s
                    and 1.40 * s <= ch <= 2.35 * s
                    and 0.20 <= fill <= 0.46
                    and vrun_frac <= 0.58
                )
                is_synth_rest = False
                if not is_real_qrest and not is_real_8rest:
                    has_nh_inside = bool(_extract_solid_notehead_boxes(comp_sub, s))
                    if not has_nh_inside and not is_double_bar_acc:
                        is_squiggly_rest = vrun_frac < 0.70 and fill <= 0.58
                        is_engraver_qrest = (
                            0.25 * s <= cw <= 0.52 * s and 1.25 * s <= ch <= 1.90 * s and fill >= 0.85
                        )
                        is_synth_rest = is_squiggly_rest or is_engraver_qrest

                if is_real_qrest or is_real_8rest or is_synth_rest:
                    if is_real_qrest:
                        raw_b = 1.0
                    elif is_real_8rest:
                        raw_b = 0.5
                    else:
                        raw_b = 1.0 if ch >= 1.55 * s else 0.5
                    rest_boxes.append((cx, abs_cy0, cx + cw, abs_cy1))
                    rest_glyphs.append((cx, cx + cw, min(beats_per_bar, raw_b * q_scale)))
                    continue

            # Ignore left/right barline slivers inside xa..xb
            if (
                (cx <= 0.40 * s or (cx + cw) >= mw - 0.40 * s)
                and cw <= 0.42 * s
                and abs_cy0 <= rel_ys[0] + 0.35 * s
                and abs_cy1 >= rel_ys[4] - 0.35 * s
                and fill >= 0.60
            ):
                continue

            # Ignore isolated thin wide slur/hairpin arcs
            if cw >= 1.40 * s and ch <= 0.95 * s and fill <= 0.42:
                continue
            # Ignore thin horizontal staff-line residuals or isolated flat dots
            if ch <= max(3, int(round(0.28 * s))):
                continue
            # Ignore out-of-band text/dynamics (above or below the ledger note zone);
            # high/low ledger notes with stems extending into the staff band are kept.
            if abs_cy1 < note_band_top or abs_cy0 > note_band_bot:
                continue
            # Ignore wide cursive words sitting low below y4 (e.g. "cresc.", "dolce")
            if abs_cy0 > rel_ys[4] + 0.50 * s and cw >= 1.50 * s and ch <= 1.25 * s:
                continue
            note_events.append((cx, cx + cw))

        # Include hollow noteheads (whole/half notes) and verified solid noteheads
        # (including high/low ledger notes) EXCEPT blobs belonging to classified rest glyphs
        # or out-of-band dynamics/text above/below the ledger note zone.
        for hx, _, hw, _ in hollow_boxes:
            note_events.append((hx, hx + hw))
        nh_full_boxes = _extract_solid_notehead_boxes(clean_no_clefs, s)
        for nx, ny, nw, nh in nh_full_boxes:
            nx_mid = nx + 0.5 * nw
            ny_mid = ny + 0.5 * nh
            if ny + nh < rel_ys[0] - 3.6 * s or ny > rel_ys[4] + 2.8 * s:
                continue
            if ny_mid < note_band_top or ny_mid > note_band_bot:
                if nw < 0.72 * med_nh_w or nh < 0.72 * med_nh_h:
                    continue
            inside_rest = any(
                (rx0 - 2 <= nx_mid <= rx1 + 2) and (ry0 - 2 <= ny_mid <= ry1 + 2)
                for (rx0, ry0, rx1, ry1) in rest_boxes
            )
            if not inside_rest:
                note_events.append((nx, nx + nw))

        if not note_events:
            empty_is_silent = (
                not rest_glyphs
                and staff_ink_dens < 0.03
                and not _has_ledger_stack(clean_no_clefs, rel_ys, s)
            )
            if has_whole_rest or empty_is_silent:
                is_full_rest_bar = True
                trailing_rest_beats = float(beats_per_bar)
                leading_rest_beats = float(beats_per_bar)
            elif rest_glyphs:
                tot_r = min(float(beats_per_bar), sum(b for _, _, b in rest_glyphs))
                is_full_rest_bar = bool(has_half_rest and tot_r >= beats_per_bar - 0.25)
                trailing_rest_beats = round(tot_r, 2)
                leading_rest_beats = round(tot_r, 2)
        else:
            # Played bar: NEVER mark as silent whole-rest bar!
            has_whole_rest = False
            is_full_rest_bar = False
            note_events.sort(key=lambda iv: iv[0])
            merged_x: list[tuple[int, int]] = []
            merge_gap = max(2, int(round(0.55 * s)))
            for x_a, x_b in note_events:
                if not merged_x or x_a - merged_x[-1][1] > merge_gap:
                    merged_x.append((x_a, x_b))
                else:
                    merged_x[-1] = (merged_x[-1][0], max(merged_x[-1][1], x_b))
            note_count = len(merged_x)
            first_note_x = merged_x[0][0]
            last_note_x = merged_x[-1][1]

            last_beat_frac = min(0.38, 1.0 / max(2.0, float(beats_per_bar)))
            last_beat_cutoff = mw - max(1.45 * s, last_beat_frac * mw)
            has_trailing_rest_glyph = any(rx0 >= last_note_x - 2 for rx0, _, _ in rest_glyphs)
            if (last_note_x >= last_beat_cutoff or (has_beam_in_tail and final_dens >= 0.08)) and not has_trailing_rest_glyph:
                has_pickup_in_last_beat = True
                trailing_rest_beats = 0.0
            else:
                # ONLY rest glyphs strictly AFTER the last played note count as trailing silence
                trail_glyph_beats = sum(b for rx0, _, b in rest_glyphs if rx0 >= last_note_x - 2)
                if trail_glyph_beats > 0.0:
                    trailing_rest_beats = round(min(max(0.5, beats_per_bar - 0.25), trail_glyph_beats), 2)

            # ONLY rest glyphs strictly BEFORE the first played note count as leading silence;
            # never let a wide measure (e.g. 32*s of 16th notes) discard a genuine beat-1 rest before note 1.
            lead_sep = max(2, int(round(0.15 * s)))
            if first_note_x < 1.05 * s:
                leading_rest_beats = 0.0
            else:
                lead_glyph_beats = sum(b for _, rx1, b in rest_glyphs if rx1 <= first_note_x - lead_sep)
                if lead_glyph_beats > 0.0:
                    leading_rest_beats = round(min(max(0.5, beats_per_bar - 0.25), lead_glyph_beats), 2)

            # Played note(s) occupy real rhythmic time inside the bar: cap total bar rest < beats_per_bar
            max_partial = max(0.0, float(beats_per_bar) - 0.25)
            if leading_rest_beats + trailing_rest_beats > max_partial:
                if trailing_rest_beats > 0.0 and leading_rest_beats > 0.0:
                    trailing_rest_beats = round(min(trailing_rest_beats, max(0.0, max_partial - leading_rest_beats)), 2)
                else:
                    leading_rest_beats = round(min(leading_rest_beats, max_partial), 2)
                    trailing_rest_beats = round(min(trailing_rest_beats, max_partial), 2)

    has_trailing_rest = bool(
        is_full_rest_bar or (not has_pickup_in_last_beat and trailing_rest_beats >= 0.5)
    )
    is_busy_running = bool(
        not is_full_rest_bar
        and trailing_rest_beats < 0.5
        and (has_beam_in_tail or final_dens >= 0.10 or trail_dens >= 0.14)
    )

    return {
        "has_multibar_rest": has_multibar_rest,
        "multibar_count": multibar_count,
        "hbar_count_unread": hbar_count_unread,
        "has_whole_rest": has_whole_rest,
        "has_half_rest": has_half_rest,
        "has_trailing_rest": has_trailing_rest,
        "is_cue_rest": is_cue_rest,
        "is_full_rest_bar": is_full_rest_bar,
        "has_small_cue_notes": has_small_cue_notes,
        "has_cue_label": has_cue_label,
        "has_held_note": has_held_note,
        "has_fermata": has_fermata,
        "is_busy_running": is_busy_running,
        "trailing_rest_beats": float(trailing_rest_beats),
        "leading_rest_beats": float(leading_rest_beats),
        "has_pickup_in_last_beat": has_pickup_in_last_beat,
        "note_count": int(note_count),
    }


def _detect_barline_slur_crossing(
    gray: np.ndarray,
    system: System,
    cut_x: float,
    is_system_end: bool,
) -> bool:
    """Detect slurs or ties crossing a barline (interior) or hanging open at system end."""
    h, w = gray.shape
    s = system.staff_space
    ya = max(0, int(round(system.crop_y0)))
    yb = min(h, int(round(system.crop_y1)))
    if yb <= ya + 4:
        return False

    if not is_system_end:
        xa = max(0, int(round(cut_x - 0.90 * s)))
        xb = min(w, int(round(cut_x + 0.90 * s)))
        if xb <= xa + 3:
            return False
        patch = gray[ya:yb, xa:xb]
        bw = (patch < 210).astype(np.uint8) * 255
        # Erase 5 horizontal staff lines and vertical barline stroke at cut_x
        line_half = max(1, int(round(0.18 * s)))
        for ly in system.line_ys:
            ry = int(round(ly - ya))
            bw[max(0, ry - line_half) : min(bw.shape[0], ry + line_half + 1), :] = 0
        rel_cut = int(round(cut_x - xa))
        bx0 = max(0, rel_cut - max(2, int(round(0.28 * s))))
        bx1 = min(bw.shape[1], rel_cut + max(2, int(round(0.28 * s))) + 1)
        st0 = max(0, int(round(system.line_ys[0] - ya - 0.25 * s)))
        st1 = min(bw.shape[0], int(round(system.line_ys[4] - ya + 0.25 * s)))
        bw[st0:st1, bx0:bx1] = 0

        min_area = max(4, int(round(0.08 * s * s)))
        min_span = max(4, int(round(0.45 * s)))
        n_l, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        for lbl in range(1, n_l):
            cx, cy, cw, ch, area = [int(v) for v in stats[lbl]]
            # Exclude horizontal text / word fragments strictly above/below normal slur band
            if cw >= min_span and cx < rel_cut - 1 and (cx + cw) > rel_cut + 1 and area >= min_area:
                if ch <= 1.6 * s and area <= 0.65 * cw * ch:
                    return True
        return False

    # System-end barline: check for a tie/slur arc overhanging right edge near staff_x1
    xa = max(0, int(round(cut_x - 2.2 * s)))
    xb = min(w, int(round(cut_x + 0.65 * s)))
    if xb <= xa + 3:
        return False
    patch = gray[ya:yb, xa:xb]
    bw = (patch < 210).astype(np.uint8) * 255
    for ly in system.line_ys:
        ry = int(round(ly - ya))
        line_half = max(1, int(round(0.18 * s)))
        bw[max(0, ry - line_half) : min(bw.shape[0], ry + line_half + 1), :] = 0
    rel_cut = int(round(cut_x - xa))
    st0 = max(0, int(round(system.line_ys[0] - ya - 0.25 * s)))
    st1 = min(bw.shape[0], int(round(system.line_ys[4] - ya + 0.25 * s)))
    bw[st0:st1, max(0, rel_cut - max(2, int(round(0.30 * s)))) :] = 0

    n_l, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    for lbl in range(1, n_l):
        cx, cy, cw, ch, area = [int(v) for v in stats[lbl]]
        abs_y_mid = ya + cy + 0.5 * ch
        in_slur_band = (
            (system.line_ys[0] - 2.6 * s <= abs_y_mid <= system.line_ys[0] - 0.15 * s)
            or (system.line_ys[4] + 0.15 * s <= abs_y_mid <= system.line_ys[4] + 2.6 * s)
        )
        if (
            in_slur_band
            and cw >= max(5, int(round(0.75 * s)))
            and ch <= 1.15 * s
            and area <= 0.48 * cw * ch
            and (cx + cw) >= rel_cut - max(1, int(round(0.15 * s)))
        ):
            return True
    return False


def analyze_systems_symbols(
    pages: list[PageImage],
    systems: list[System],
    cfg: Config = Config(),
    time_overrides: dict[int, str] | None = None,
) -> dict[tuple[str, int], ClefKeyState]:
    """Detect clefs, key signatures, rests, holds, cues, tempos, and busy runs across systems.

    Returns a dictionary mapping (clef, key_accidentals) -> representative ClefKeyState
    with clean engraved header coordinates for mid-line continuations.
    """
    page_map = {p.page_number: p for p in pages}
    bw_cache = {p.page_number: binarize_gray(p.gray) for p in pages}
    header_library: dict[tuple[str, int], ClefKeyState] = {}

    mvt_candidates = movement_start_candidates(pages, systems)
    mvt_start_indices = set(mvt_candidates)

    # Pass 0: Opening clef, key signature, and opening time signature per system
    sys_header_parts: list[tuple[BBox, BBox | None, list[float], float]] = []
    for sys_i, sys in enumerate(systems):
        page = page_map[sys.orig_page]
        bw = bw_cache[sys.orig_page]
        s = sys.staff_space

        op_clef, op_key, content_x0, clef_bbox, keysig_bbox, acc_x1s = _detect_opening_clef_and_key(
            bw, sys, cfg
        )
        sys_header_parts.append((clef_bbox, keysig_bbox, acc_x1s, content_x0))
        sys.opening_clef = op_clef
        sys.opening_key = op_key
        hdr_x1 = keysig_bbox.x1 if keysig_bbox is not None else clef_bbox.x1
        sys.header_bbox = BBox(
            sys.staff_x0,
            max(0.0, sys.line_ys[0] - 2.4 * s),
            _header_right_x(bw, sys, hdr_x1),
            min(float(page.height), sys.line_ys[4] + 2.2 * s),
        )

        ts_res = read_time_signature_in_window(
            page.gray,
            bw,
            sys,
            max(sys.staff_x0, content_x0 - 0.30 * s),
            content_x0 + 3.2 * s,
            strict_mid_measure=(sys_i not in mvt_start_indices),
        )
        if ts_res is None:
            # A line-start meter is the first thing after the clef/key, however far it is
            # spaced: look again from the first symbol after the header.
            ts_x0 = _first_ink_x_after(bw, sys, content_x0, max_gap_s=3.0)
            if ts_x0 > content_x0 + 0.5 * s:
                ts_res = read_time_signature_in_window(
                    page.gray,
                    bw,
                    sys,
                    ts_x0 - 0.30 * s,
                    ts_x0 + 3.2 * s,
                    strict_mid_measure=(sys_i not in mvt_start_indices),
                )
        if ts_res is not None:
            ts_label, ts_bpb, ts_x1 = ts_res
            sys.opening_time_sig = ts_label
            sys.opening_beats_per_bar = ts_bpb
            content_x0 = max(content_x0, ts_x1 + 0.30 * s)

        sys.content_x0 = content_x0
        sig_key = (op_clef, op_key)
        if sig_key not in header_library:
            header_library[sig_key] = ClefKeyState(
                clef=op_clef,
                key_accidentals=op_key,
                source_page=sys.orig_page,
                source_system=sys.orig_system,
                header_bbox=sys.header_bbox,
                clef_bbox=clef_bbox,
                keysig_bbox=keysig_bbox,
                staff_line_ys=sys.line_ys,
            )

    # Confirm movement starts now that opening meters are known (strong evidence only)
    confirmed_starts = confirm_movement_starts(mvt_candidates, systems)
    for sys_i, sys in enumerate(systems):
        sys.starts_new_movement = sys_i in confirmed_starts
        sys.movement_start_reasons = list(confirmed_starts.get(sys_i, []))
    mvt_start_indices = set(confirmed_starts)
    time_overrides = dict(time_overrides or {})

    # Meter per movement start: printed, fixes override, or a marked guess (never fatal)
    mvt_number = 0
    last_known_ts: str | None = None
    start_list = sorted(mvt_start_indices)
    for k_m, start_i in enumerate(start_list):
        mvt_number = k_m + 1
        end_i = start_list[k_m + 1] if k_m + 1 < len(start_list) else len(systems)
        sys0 = systems[start_i]
        if mvt_number in time_overrides:
            lbl = time_overrides[mvt_number]
            num, den = _parse_ts_nums(lbl)
            sys0.opening_time_sig = lbl
            sys0.opening_beats_per_bar = beats_per_bar_for_time_sig(num, den)
            sys0.time_sig_source = "fix"
        elif sys0.opening_time_sig is not None:
            sys0.time_sig_source = "printed"
        else:
            later = next(
                (systems[j].opening_time_sig for j in range(start_i + 1, end_i) if systems[j].opening_time_sig),
                None,
            )
            if last_known_ts is not None:
                guess, src = last_known_ts, "carried"
            elif later is not None:
                guess, src = later, "later-in-movement"
            else:
                guess, src = "4/4", "default"
            num, den = _parse_ts_nums(guess)
            sys0.opening_time_sig = guess
            sys0.opening_beats_per_bar = beats_per_bar_for_time_sig(num, den)
            sys0.time_sig_source = src
        for j in range(start_i, end_i):
            if systems[j].opening_time_sig is not None:
                last_known_ts = systems[j].opening_time_sig

        # Track active key signature across systems in this section: do not let a single
        # system with a first-note accidental invent a different key signature.
        sec_len = end_i - start_i
        if sec_len >= 2:
            sec_keys = [systems[j].opening_key for j in range(start_i, end_i)]
            # Majority/consensus key (prefer 0 on ties)
            counts: dict[int, int] = {}
            for kv in sec_keys:
                counts[kv] = counts.get(kv, 0) + 1
            consensus_key = max(counts, key=lambda kv: (counts[kv], kv == 0, -abs(kv)))
            if counts[consensus_key] >= 2:
                for j in range(start_i, end_i):
                    sj = systems[j]
                    if sj.opening_key == consensus_key:
                        continue
                    prev_same = j > start_i and systems[j - 1].opening_key == sj.opening_key
                    next_same = j + 1 < end_i and systems[j + 1].opening_key == sj.opening_key
                    if prev_same or next_same:
                        continue
                    # A real key change at a line break follows a double (or final/repeat)
                    # barline ending the previous line: keep it, even for a single line.
                    if j > start_i and any(
                        b.is_system_end and b.kind in ("double", "final", "repeat_end", "repeat_both")
                        for b in systems[j - 1].barlines
                    ):
                        continue
                    # Isolated outlier system: clamp to consensus_key (if 0 or smaller magnitude of same sign)
                    if consensus_key == 0 or (
                        sj.opening_key * consensus_key > 0 and abs(sj.opening_key) > abs(consensus_key)
                    ):
                        clef_bb, ks_bb, acc_x1s, _ = sys_header_parts[j]
                        s_j = sj.staff_space
                        page_j = page_map[sj.orig_page]
                        sj.opening_key = consensus_key
                        if consensus_key == 0:
                            new_hdr_x1 = clef_bb.x1
                            new_ks_bb = None
                        else:
                            idx_last = min(len(acc_x1s), abs(consensus_key)) - 1
                            new_hdr_x1 = acc_x1s[idx_last] if idx_last >= 0 else clef_bb.x1
                            new_ks_bb = BBox(ks_bb.x0, ks_bb.y0, new_hdr_x1, ks_bb.y1) if ks_bb is not None else None
                        sj.header_bbox = BBox(
                            sj.staff_x0,
                            max(0.0, sj.line_ys[0] - 2.4 * s_j),
                            _header_right_x(bw_cache[sj.orig_page], sj, new_hdr_x1),
                            min(float(page_j.height), sj.line_ys[4] + 2.2 * s_j),
                        )
                        sj.content_x0 = max(new_hdr_x1 + 0.4 * s_j, sj.staff_x0)
                        sig_key_j = (sj.opening_clef, consensus_key)
                        if sig_key_j not in header_library:
                            header_library[sig_key_j] = ClefKeyState(
                                clef=sj.opening_clef,
                                key_accidentals=consensus_key,
                                source_page=sj.orig_page,
                                source_system=sj.orig_system,
                                header_bbox=sj.header_bbox,
                                clef_bbox=clef_bb,
                                keysig_bbox=new_ks_bb,
                                staff_line_ys=sj.line_ys,
                            )

    # Measure normal notehead sizes per page (after exact content_x0 is known)
    page_nh_sizes, global_nh_size = _estimate_page_notehead_sizes(bw_cache, systems)

    cur_ts_label = "4/4"
    cur_bpb = 4.0
    inside_repeat = False
    cur_quarter_bpm = float(cfg.default_tempo_bpm)
    mvt_opening_quarter_bpm = float(cfg.default_tempo_bpm)
    cur_tempo_label = f"Moderato (default {int(round(cfg.default_tempo_bpm))})"
    cur_tempo_source = "default"
    cur_metronome_unit = "quarter"
    cur_beat_unit = beat_unit_for_time_sig(cur_ts_label)
    cur_beat_bpm = quarter_bpm_to_beat_bpm(cur_quarter_bpm, cur_ts_label)

    sys_measure_small_cue: list[list[bool]] = []
    sys_provisional_mvt: list[int] = []
    cur_mvt_num = 0

    # Pass 1: Analyze measures, cues, and tempo/meter changes
    for sys_i, sys in enumerate(systems):
        page = page_map[sys.orig_page]
        bw = bw_cache[sys.orig_page]
        s = sys.staff_space
        med_nh_size = page_nh_sizes.get(sys.orig_page, global_nh_size)

        is_mvt_start = sys_i in mvt_start_indices
        if is_mvt_start:
            cur_mvt_num += 1
            sys.starts_new_movement = True
            cur_quarter_bpm = float(cfg.default_tempo_bpm)
            mvt_opening_quarter_bpm = cur_quarter_bpm
            cur_tempo_label = f"Moderato (default {int(round(cfg.default_tempo_bpm))})"
            cur_tempo_source = "default"
            cur_metronome_unit = "quarter"
        sys_provisional_mvt.append(cur_mvt_num)

        if sys.opening_time_sig is not None and sys.opening_beats_per_bar is not None:
            cur_ts_label = sys.opening_time_sig
            cur_bpb = sys.opening_beats_per_bar

        prev_same_page_sys = (
            systems[sys_i - 1]
            if sys_i > 0 and systems[sys_i - 1].orig_page == sys.orig_page
            else None
        )
        prev_y_floor = (
            prev_same_page_sys.line_ys[4] + 1.2 * prev_same_page_sys.staff_space
            if prev_same_page_sys is not None
            else 0.0
        )

        # Check movement/system-start tempo heading above system opening
        open_tempo = detect_tempo_in_region(
            page.gray,
            sys,
            max(0.0, sys.staff_x0 - 1.5 * s),
            min(float(page.width), sys.staff_x0 + 36.0 * s),
            is_movement_start=is_mvt_start,
            prev_system_y_floor=prev_y_floor,
            current_quarter_bpm=cur_quarter_bpm,
            mvt_opening_quarter_bpm=mvt_opening_quarter_bpm,
        )
        sys_start_has_tempo = False
        if open_tempo is not None:
            cur_quarter_bpm = open_tempo.quarter_bpm
            cur_tempo_label = open_tempo.label
            cur_tempo_source = open_tempo.source
            cur_metronome_unit = open_tempo.metronome_unit
            if is_mvt_start:
                mvt_opening_quarter_bpm = cur_quarter_bpm
            else:
                sys_start_has_tempo = True

        cur_beat_unit = beat_unit_for_time_sig(cur_ts_label)
        if cur_tempo_source == "metronome":
            cur_beat_bpm = metronome_bpm_to_beat_bpm(
                cur_quarter_bpm / mm_unit_in_quarters(cur_metronome_unit),
                cur_metronome_unit,
                cur_ts_label,
            )
        else:
            cur_beat_bpm = quarter_bpm_to_beat_bpm(cur_quarter_bpm, cur_ts_label)
        cur_tempo_is_fast = cur_quarter_bpm >= 128.0

        non_start_bars = [b for b in sys.barlines if not b.is_system_start]
        if not non_start_bars:
            sys_measure_small_cue.append([])
            continue

        left_x = sys.content_x0
        analysis_left_x = sys.content_x0
        measures: list[Measure] = []
        small_cue_flags: list[bool] = []

        for idx, bar in enumerate(non_start_bars):
            right_x = bar.x
            analysis_right_x = min(right_x, float(bar.x_left)) if bar.x_left > 0 else right_x
            if idx == 0 and (
                (right_x - left_x) < 1.2 * s
                or (bar.kind in ("repeat_start", "repeat_both") and (right_x - left_x) <= 2.6 * s)
            ):
                left_x = max(left_x, right_x)
                analysis_left_x = max(analysis_left_x, float(bar.x_right) if bar.x_right > 0 else right_x)
                continue

            meter_read_here = False
            if measures and measures[-1].ends_with_kind not in ("double",) and cfg.read_meter_at_plain_barlines:
                # Meter changes printed at an ordinary barline (strict reads only)
                ts_xb = min(analysis_right_x, analysis_left_x + 3.8 * s)
                plain_ts = read_time_signature_in_window(
                    page.gray,
                    bw,
                    sys,
                    max(sys.staff_x0, analysis_left_x - 0.1 * s),
                    ts_xb,
                    strict_mid_measure=True,
                )
                if plain_ts is None:
                    plain_ts = read_time_signature_in_window(
                        page.gray,
                        bw,
                        sys,
                        min(ts_xb, analysis_left_x + 0.5),
                        ts_xb,
                        strict_mid_measure=True,
                    )
                if plain_ts is not None:
                    meter_read_here = True
                    cur_ts_label, cur_bpb, ts_x1 = plain_ts
                    cur_beat_unit = beat_unit_for_time_sig(cur_ts_label)
                    cur_beat_bpm = quarter_bpm_to_beat_bpm(cur_quarter_bpm, cur_ts_label)
                    analysis_left_x = max(
                        analysis_left_x, min(analysis_right_x - 0.2 * s, ts_x1 + 0.25 * s)
                    )
                    sys.meter_changes_read += 1
            if measures and measures[-1].ends_with_kind == "double":
                mid_ts = read_time_signature_in_window(
                    page.gray,
                    bw,
                    sys,
                    max(sys.staff_x0, analysis_left_x - 0.1 * s),
                    min(analysis_right_x, analysis_left_x + 3.8 * s),
                    strict_mid_measure=True,
                )
                if mid_ts is not None:
                    meter_read_here = True
                    cur_ts_label, cur_bpb, ts_x1 = mid_ts
                    cur_beat_unit = beat_unit_for_time_sig(cur_ts_label)
                    cur_beat_bpm = quarter_bpm_to_beat_bpm(cur_quarter_bpm, cur_ts_label)
                    analysis_left_x = max(
                        analysis_left_x, min(analysis_right_x - 0.2 * s, ts_x1 + 0.25 * s)
                    )
                analysis_left_x = _skip_leading_key_signature_x(
                    bw, sys, analysis_left_x, analysis_right_x
                )

            info = _analyze_measure_contents(
                page.gray,
                bw,
                sys,
                analysis_left_x,
                analysis_right_x,
                cfg,
                med_nh_size=med_nh_size,
                time_sig=_parse_ts_nums(cur_ts_label),
                beats_per_bar=cur_bpb,
            )

            # Propagate multi-bar cue passages within system
            if (
                not info["is_cue_rest"]
                and not info["has_multibar_rest"]
                and measures
                and measures[-1].is_cue_rest
                and info["has_small_cue_notes"]
            ):
                info["is_cue_rest"] = True

            if info["is_cue_rest"] and not info["has_multibar_rest"]:
                info["is_full_rest_bar"] = True
                info["trailing_rest_beats"] = max(float(cur_bpb), float(info["trailing_rest_beats"]))
                info["leading_rest_beats"] = max(float(cur_bpb), float(info["leading_rest_beats"]))
                info["has_pickup_in_last_beat"] = False
                info["is_busy_running"] = False
                info["note_count"] = 0

            prev_kind = measures[-1].ends_with_kind if measures else None
            has_tempo_start = bool(sys_start_has_tempo and not measures)
            # Mid-line tempo: after a double/repeat barline or a meter change any tempo mark counts;
            # at any other barline only a metronome mark over that bar (words are too easily
            # confused with other text there).
            section_start = bool(measures) and (
                prev_kind in ("double", "repeat_end", "repeat_start", "repeat_both") or meter_read_here
            )
            if measures:
                mid_tempo = detect_tempo_in_region(
                    page.gray,
                    sys,
                    max(0.0, left_x - 0.8 * s),
                    min(float(page.width), max(left_x + 22.0 * s, right_x) if section_start else right_x),
                    is_movement_start=False,
                    prev_system_y_floor=prev_y_floor,
                    current_quarter_bpm=cur_quarter_bpm,
                    mvt_opening_quarter_bpm=mvt_opening_quarter_bpm,
                )
                if mid_tempo is not None and not section_start and mid_tempo.source != "metronome":
                    mid_tempo = None
                if mid_tempo is not None:
                    cur_quarter_bpm = mid_tempo.quarter_bpm
                    cur_tempo_label = mid_tempo.label
                    cur_tempo_source = mid_tempo.source
                    cur_metronome_unit = mid_tempo.metronome_unit
                    cur_beat_unit = beat_unit_for_time_sig(cur_ts_label)
                    cur_beat_bpm = quarter_bpm_to_beat_bpm(cur_quarter_bpm, cur_ts_label)
                    cur_tempo_is_fast = cur_quarter_bpm >= 128.0
                    has_tempo_start = True

            if bar.kind == "repeat_start":
                inside_repeat = True
            bar.key_in_force = sys.opening_key
            bar.inside_repeat = inside_repeat
            if bar.kind == "repeat_end":
                inside_repeat = False
            elif bar.kind == "repeat_both":
                inside_repeat = True  # closes one repeat and opens the next

            is_sys_end_bar = bool(bar.is_system_end) or (idx == len(non_start_bars) - 1)
            slur_cross = _detect_barline_slur_crossing(page.gray, sys, right_x, is_sys_end_bar)
            has_key_after = bool(
                bar.kind == "double" and not is_sys_end_bar and _detect_mid_line_key_change(bw, sys, right_x)
            )
            m = Measure(
                orig_page=sys.orig_page,
                orig_system=sys.orig_system,
                movement_index=sys.movement_index,
                bar_start=0,
                bar_end=0,
                bar_span=info["multibar_count"],
                bbox=BBox(left_x, sys.crop_y0, right_x, sys.crop_y1),
                left_barline_x=left_x,
                right_barline_x=right_x,
                has_multibar_rest=info["has_multibar_rest"],
                multibar_count=info["multibar_count"],
                detected_multibar_count=info["multibar_count"] if info["has_multibar_rest"] else 1,
                multibar_count_source=(
                    "read"
                    if info["has_multibar_rest"]
                    else ("unread" if info.get("hbar_count_unread") else "")
                ),
                has_whole_rest=info["has_whole_rest"],
                has_half_rest=info["has_half_rest"],
                has_trailing_rest=info["has_trailing_rest"],
                is_cue_rest=info["is_cue_rest"],
                has_held_note=info["has_held_note"],
                has_fermata=info["has_fermata"],
                is_busy_running=info["is_busy_running"],
                inside_repeat=bar.inside_repeat,
                ends_with_kind=bar.kind,
                clef_after=sys.opening_clef,
                key_after=sys.opening_key,
                trailing_rest_beats=info["trailing_rest_beats"],
                leading_rest_beats=info["leading_rest_beats"],
                has_pickup_in_last_beat=info["has_pickup_in_last_beat"],
                has_slur_crossing_barline=slur_cross,
                note_count=info["note_count"],
                has_tempo_change_start=has_tempo_start,
                tempo_is_fast=cur_tempo_is_fast,
                is_section_end=bool(bar.kind in ("double", "repeat_end", "repeat_both", "final") or has_key_after),
                has_key_change_after=has_key_after,
                is_full_rest_bar=bool(info["is_full_rest_bar"]),
                time_sig=cur_ts_label,
                beats_per_bar=float(cur_bpb),
                tempo_bpm=float(cur_beat_bpm),
                tempo_label=cur_tempo_label,
                tempo_source=cur_tempo_source,
                beat_unit=cur_beat_unit,
            )
            measures.append(m)
            small_cue_flags.append(bool(info["has_small_cue_notes"]))
            left_x = right_x
            analysis_left_x = float(bar.x_right) if bar.x_right > 0 else right_x

        # Filter trailing courtesy key-signature trailer after a double barline near staff_x1
        if len(measures) >= 2 and measures[-2].ends_with_kind == "double":
            tail_m = measures[-1]
            if tail_m.bbox.width <= 6.8 * s and not tail_m.has_multibar_rest and not tail_m.has_whole_rest:
                measures.pop()
                small_cue_flags.pop()
                measures[-1].has_key_change_after = True
                measures[-1].is_section_end = True
                for b in sys.barlines:
                    if round(b.x, 2) == round(measures[-1].right_barline_x, 2):
                        b.is_system_end = True
                    elif b.is_system_end and b.x > measures[-1].right_barline_x:
                        b.is_system_end = False
        elif len(measures) >= 2 and measures[-1].bbox.width <= 4.5 * s:
            # Courtesy meter (or empty stub) printed after the last barline of a line: not a bar.
            tail_m = measures[-1]
            no_music = (
                tail_m.note_count == 0
                and not tail_m.has_multibar_rest
                and not tail_m.has_whole_rest
                and not tail_m.has_half_rest
                and not tail_m.is_cue_rest
            )
            c_xb = min(float(page.width), max(sys.staff_x1, tail_m.right_barline_x) + 1.5 * s)
            courtesy_ts = read_time_signature_in_window(
                page.gray,
                bw,
                sys,
                tail_m.left_barline_x,
                c_xb,
                strict_mid_measure=False,
            )
            if courtesy_ts is None and len(measures) >= 2:
                prev_bar_xr = next(
                    (b.x_right for b in sys.barlines if round(b.x, 2) == round(measures[-2].right_barline_x, 2)),
                    tail_m.left_barline_x,
                )
                c_xa2 = max(tail_m.left_barline_x, prev_bar_xr) + 1.5
                if c_xa2 < c_xb - 0.8 * s:
                    courtesy_ts = read_time_signature_in_window(
                        page.gray,
                        bw,
                        sys,
                        c_xa2,
                        c_xb,
                        strict_mid_measure=False,
                    )
            # Second opinion: the independent barline reader sees one bar fewer on this line,
            # so the narrow last "bar" is a courtesy meter whose digits did not read.
            second_reader_misses_it = False
            if courtesy_ts is None and not no_music:
                from pageturner.check import _independent_count_system_barlines

                n_ind = len(_independent_count_system_barlines(page, sys))
                second_reader_misses_it = n_ind == len(measures) - 1
            if courtesy_ts is not None or no_music or second_reader_misses_it:
                measures.pop()
                small_cue_flags.pop()
                measures[-1].is_section_end = True
                for b in sys.barlines:
                    if round(b.x, 2) == round(measures[-1].right_barline_x, 2):
                        b.is_system_end = True
                    elif b.is_system_end and b.x > measures[-1].right_barline_x:
                        b.is_system_end = False

        sys.measures = measures
        sys_measure_small_cue.append(small_cue_flags)
        kept_xs = {round(m.right_barline_x, 2) for m in measures}
        sys.barlines = [
            b for b in sys.barlines if b.is_system_start or round(b.x, 2) in kept_xs
        ]

    # Propagate multi-bar cue passages across system breaks within the same movement
    flat_refs: list[tuple[int, int, System, Measure, bool]] = []
    for sys_i, sys in enumerate(systems):
        flags = sys_measure_small_cue[sys_i] if sys_i < len(sys_measure_small_cue) else []
        mvt_n = sys_provisional_mvt[sys_i]
        for m_i, m in enumerate(sys.measures):
            has_sm = flags[m_i] if m_i < len(flags) else False
            flat_refs.append((sys_i, mvt_n, sys, m, has_sm))

    for k in range(1, len(flat_refs)):
        _, prev_mvt, _, prev_m, _ = flat_refs[k - 1]
        _, cur_mvt, _, cur_m, cur_sm = flat_refs[k]
        if (
            cur_mvt == prev_mvt
            and prev_m.is_cue_rest
            and not cur_m.is_cue_rest
            and not cur_m.has_multibar_rest
            and cur_sm
        ):
            cur_m.is_cue_rest = True
            cur_m.is_full_rest_bar = True
            cur_m.trailing_rest_beats = max(float(cur_m.beats_per_bar), float(cur_m.trailing_rest_beats))
            cur_m.leading_rest_beats = max(float(cur_m.beats_per_bar), float(cur_m.leading_rest_beats))
            cur_m.has_pickup_in_last_beat = False
            cur_m.is_busy_running = False
            cur_m.note_count = 0

    # Pass 2: Mid-system clef tracking with cue-clef guard (cue/rest bars & preparatory cue clefs NEVER change part clef)
    measure_idx_map = {(id(sys), id(m)): f_idx for f_idx, (_, _, sys, m, _) in enumerate(flat_refs)}
    for sys in systems:
        bw = bw_cache[sys.orig_page]
        cur_clef = sys.opening_clef
        non_start_bars = [b for b in sys.barlines if not b.is_system_start]
        for bar, m in zip(non_start_bars, sys.measures):
            if not (m.is_cue_rest or m.has_whole_rest or m.has_multibar_rest):
                mid_clef = _detect_mid_system_clef_change(bw, sys, m.left_barline_x, m.right_barline_x)
                if mid_clef is not None:
                    det_clef, clef_x = mid_clef
                    f_i = measure_idx_map.get((id(sys), id(m)), -1)
                    next_is_cue = (
                        0 <= f_i < len(flat_refs) - 1
                        and flat_refs[f_i + 1][1] == flat_refs[f_i][1]
                        and flat_refs[f_i + 1][3].is_cue_rest
                    )
                    bar_w = max(1.0, m.right_barline_x - m.left_barline_x)
                    in_trailing_prep = (clef_x - m.left_barline_x) >= 0.58 * bar_w
                    if not (next_is_cue and in_trailing_prep):
                        cur_clef = det_clef
            m.clef_after = cur_clef
            bar.clef_in_force = cur_clef

    # Unconfirmed clef filter: a mid-system change to a clef that never opens any line of the
    # piece has no engraved header to confirm it (e.g. a time signature whose digits touch
    # across the middle line looks like an alto clef). Drop it and record it as a guess.
    opening_clefs = {sys.opening_clef for sys in systems}
    for sys in systems:
        odd = sorted({m.clef_after for m in sys.measures} - opening_clefs)
        if not odd:
            continue
        prev = sys.opening_clef
        for m, bar in zip(sys.measures, [b for b in sys.barlines if not b.is_system_start]):
            if m.clef_after in opening_clefs:
                prev = m.clef_after
            else:
                m.clef_after = prev
                bar.clef_in_force = prev
        note = (
            f"S{sys.orig_system}: {'an' if odd[0][0] in 'aeiou' else 'a'} {'/'.join(odd)} clef was seen mid-line but no line of the piece "
            f"opens with it, so it was ignored (guess: not a clef)"
        )
        pg = page_map[sys.orig_page]
        if note not in pg.notes:
            pg.notes.append(note)

    # Cross-system persistence filter: if a mid-system clef change to C != opening_clef
    # does not persist to the next system's opening clef, revert transient false positives.
    for i, sys in enumerate(systems):
        if not sys.measures:
            continue
        if sys.measures[-1].clef_after != sys.opening_clef:
            next_op = systems[i + 1].opening_clef if i + 1 < len(systems) else sys.opening_clef
            if next_op == sys.opening_clef:
                for m in sys.measures:
                    m.clef_after = sys.opening_clef
                for b in sys.barlines:
                    b.clef_in_force = sys.opening_clef

    return header_library
