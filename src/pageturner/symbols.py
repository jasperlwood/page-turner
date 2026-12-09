"""Step 3: Rule-based musical symbol, rest, hold, beam, and clef/key detection."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
import pymupdf

from pageturner.barlines import read_number_from_crop
from pageturner.config import Config
from pageturner.models import Barline, BBox, ClefKeyState, Measure, PageImage, System
from pageturner.staffs import binarize_gray

CUE_LABELS: tuple[str, ...] = (
    "Vla.",
    "Vla",
    "Vc.",
    "Vc",
    "Pno.",
    "Pno",
    "Klav.",
    "Klav",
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


@lru_cache(maxsize=64)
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
        for word in labels:
            for font in font_styles:
                tmpl = _build_word_template(word, font_name=font)
                t_h, t_w = tmpl.shape
                if t_h <= 0 or t_w <= 0:
                    continue
                tmpl_aspect = t_w / float(t_h)
                if not (0.55 * tmpl_aspect <= cand_aspect <= 1.75 * tmpl_aspect):
                    continue
                resized = cv2.resize(tight, (t_w, t_h), interpolation=cv2.INTER_AREA)
                pad_c = np.pad(resized.astype(np.float32), ((1, 1), (1, 1)))
                pad_t = tmpl.astype(np.float32)
                if float(pad_t.std()) < 1e-3 or float(pad_c.std()) < 1e-3:
                    continue
                res = cv2.matchTemplate(pad_c, pad_t, cv2.TM_CCOEFF_NORMED)
                sc = float(res.max())
                if sc > best_score:
                    best_score = sc
                    best_label = word
    return best_label


def _extract_solid_noteheads(clean_bw: np.ndarray, s: float) -> list[tuple[int, int]]:
    """Return list of (width, height) for filled oval notehead blobs after opening thin stems."""
    if clean_bw.size == 0 or clean_bw.shape[0] < 4 or clean_bw.shape[1] < 4:
        return []
    k_sz = max(2, int(round(0.28 * s)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    opened = cv2.morphologyEx(clean_bw, cv2.MORPH_OPEN, kernel)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    heads: list[tuple[int, int]] = []
    min_h = max(3, int(round(0.28 * s)))
    max_h = max(6, int(round(1.30 * s)))
    for lbl in range(1, n_cc):
        _, _, cw, ch, area = [int(v) for v in stats[lbl]]
        if not (min_h <= ch <= max_h and max(3, int(round(0.32 * s))) <= cw <= int(round(1.85 * s))):
            continue
        aspect = cw / float(max(1, ch))
        fill = area / float(max(1, cw * ch))
        if 0.55 <= aspect <= 2.10 and fill >= 0.44:
            heads.append((cw, ch))
    return heads


def _estimate_median_notehead_size(
    bw_cache: dict[int, np.ndarray],
    systems: list[System],
) -> tuple[float, float]:
    """Estimate normal printed notehead (height_px, width_px) robustly across the score."""
    if not systems:
        return (10.0, 11.5)
    step = max(1, len(systems) // 20)
    sampled = systems[::step][:20]
    heights: list[int] = []
    widths: list[int] = []
    for sys in sampled:
        bw = bw_cache.get(sys.orig_page)
        if bw is None:
            continue
        s = sys.staff_space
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
            if ch >= 0.55 * s:
                widths.append(cw)
                heights.append(ch)
    ref_s = float(np.median([sys.staff_space for sys in sampled]))
    if len(heights) < 6:
        return (0.90 * ref_s, 1.05 * ref_s)
    return (float(np.percentile(heights, 60)), float(np.percentile(widths, 60)))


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


def erase_staff_lines(
    bw_crop: np.ndarray,
    line_ys_rel: tuple[float, ...],
    s: float,
) -> np.ndarray:
    """Remove horizontal staff lines while preserving symbols crossing them."""
    out = bw_crop.copy()
    h, w = out.shape
    probe = max(1, int(round(0.14 * s)))
    half_t = max(1, int(round(0.08 * s)))
    for ly in line_ys_rel:
        yc = int(round(ly))
        y_top = max(0, yc - half_t)
        y_bot = min(h, yc + half_t + 1)
        y_above = max(0, y_top - probe)
        y_below = min(h - 1, y_bot + probe - 1)
        # Only erase column pixels on the staff line where ink does NOT continue above and below
        above_ink = (bw_crop[y_above:y_top, :] > 0).any(axis=0) if y_top > y_above else np.zeros(w, dtype=bool)
        below_ink = (bw_crop[y_bot : y_below + 1, :] > 0).any(axis=0) if y_below >= y_bot else np.zeros(w, dtype=bool)
        # Erase pixels not anchored both/either strongly above & below
        erase_cols = ~(above_ink | below_ink)
        out[y_top:y_bot, erase_cols] = 0
    return out


def _refine_local_line_ys(
    sub_bw: np.ndarray,
    nominal_rel_ys: tuple[float, ...],
    s: float,
) -> tuple[float, ...]:
    """Refine nominal 5 staff line y-rows within a horizontal sub-crop."""
    if sub_bw.shape[0] < 5 or sub_bw.shape[1] < 2:
        return nominal_rel_ys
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
        refined.append(float(ly))
    return tuple(refined)


def _detect_opening_clef_and_key(
    bw: np.ndarray,
    system: System,
    cfg: Config,
) -> tuple[str, int, float, BBox, BBox | None]:
    """Classify opening clef and measure header right edge (clef + key sig)."""
    h, w = bw.shape
    s = system.staff_space
    y0, y1, y2, y3, y4 = system.line_ys
    sx0 = int(round(system.staff_x0))

    # Find clef bounding box in [sx0, sx0 + 3.2s]
    cx_start = max(0, sx0 + max(1, int(round(0.12 * s))))
    cx_end = min(w, sx0 + int(round(3.2 * s)))
    cy_top = max(0, int(round(y0 - 2.2 * s)))
    cy_bot = min(h, int(round(y4 + 2.2 * s)))

    sub = bw[cy_top:cy_bot, cx_start:cx_end]
    x_mid_page = 0.5 * w
    dx_clef = 0.5 * (cx_start + cx_end) - x_mid_page
    nom_clef_ys = tuple(ly + system.staff_slope * dx_clef - cy_top for ly in system.line_ys)
    rel_ys = _refine_local_line_ys(sub, nom_clef_ys, s)
    clean = erase_staff_lines(sub, rel_ys, s)

    # Scan columns to find the first glyph (clef)
    col_sums = (clean > 0).sum(axis=0)
    active = np.where(col_sums >= max(2, int(round(0.25 * s))))[0]
    if len(active) == 0:
        clef_bbox = BBox(float(sx0), y0 - s, float(sx0 + 2.2 * s), y4 + s)
        return ("treble", 0, sx0 + 2.6 * s, clef_bbox, None)

    # Find first contiguous glyph cluster (allowing 0.35s gap inside clef)
    clef_c0 = int(active[0])
    clef_c1 = clef_c0
    max_gap = max(2, int(round(0.35 * s)))
    for c in active[1:]:
        ci = int(c)
        if ci - clef_c1 <= max_gap:
            clef_c1 = ci
        else:
            break
    # Ensure minimum clef width (~1.1s)
    if clef_c1 - clef_c0 < 0.7 * s:
        end_limit = min(clean.shape[1] - 1, clef_c0 + int(round(2.0 * s)))
        more = active[(active > clef_c1) & (active <= end_limit)]
        if len(more) > 0:
            clef_c1 = int(more[-1])

    clef_patch = clean[:, clef_c0 : clef_c1 + 1]
    ys_c, xs_c = np.where(clef_patch > 0)
    if len(ys_c) > 0:
        glyph_top = cy_top + int(ys_c.min())
        glyph_bot = cy_top + int(ys_c.max())
    else:
        glyph_top, glyph_bot = int(y0), int(y4)

    above_ext = (y0 - glyph_top) / s
    below_ext = (glyph_bot - y4) / s

    # Classify clef using invariant vertical geometry relative to [y0, y4]
    if above_ext >= 0.70 and below_ext >= 0.60:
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
    ks_search_x0 = int(round(abs_clef_x1 + 0.15 * s))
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
        stacked = any(
            j != i
            and abs((bx + 0.5 * bw_b) - cx_i) <= 0.45 * s
            and abs((by + 0.5 * bh_b) - cy_i) >= 1.25 * s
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
            if (prev_is_frag or inside_prev) and x_gap <= 0.16 * s and y_ov >= 0.45 * s and comb_w <= 1.25 * s:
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
    # Keep tight contiguous cluster of accidentals starting near clef
    key_accs: list[tuple[int, int, int, int]] = []
    cursor = 0
    for b in acc_boxes:
        if not key_accs:
            if b[0] <= 1.4 * s:
                key_accs.append(b)
                cursor = b[0] + b[2]
            else:
                break
        else:
            if b[0] - cursor <= 1.1 * s:
                key_accs.append(b)
                cursor = b[0] + b[2]
            else:
                break

    if key_accs:
        kx0 = float(ks_search_x0 + key_accs[0][0])
        kx1 = float(ks_search_x0 + max(b[0] + b[2] for b in key_accs))
        keysig_bbox: BBox | None = BBox(kx0, y0 - 1.2 * s, kx1, y4 + 0.8 * s)
        # Estimate sharp (+) vs flat (-) from median bottom/top ink ratio across detected accidentals
        ratios: list[float] = []
        for bx, by, bw_a, bh_a in key_accs:
            p0 = ks_clean[by : by + bh_a, bx : bx + bw_a]
            top_half = float((p0[: bh_a // 2, :] > 0).sum())
            bot_half = float((p0[bh_a // 2 :, :] > 0).sum())
            ratios.append(bot_half / max(1.0, top_half))
        is_flat = float(np.median(ratios)) > 1.35
        key_count = -len(key_accs) if is_flat else len(key_accs)
        content_x0 = kx1 + 0.4 * s
    else:
        keysig_bbox = None
        key_count = 0
        content_x0 = abs_clef_x1 + 0.4 * s

    return (clef, key_count, float(content_x0), clef_bbox, keysig_bbox)


def _detect_mid_system_clef_change(
    bw: np.ndarray,
    system: System,
    m_x0: float,
    m_x1: float,
) -> str | None:
    """Detect genuine full-size mid-measure clef changes (ignoring cue clefs and chords)."""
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
    return detected_clef


def _analyze_measure_contents(
    gray: np.ndarray,
    bw: np.ndarray,
    system: System,
    m_x0: float,
    m_x1: float,
    cfg: Config,
    med_nh_size: tuple[float, float] | None = None,
) -> dict:
    """Analyze musical content inside one measure [m_x0, m_x1]."""
    h, w = bw.shape
    s = system.staff_space
    y0, y1, y2, y3, y4 = system.line_ys

    xa = max(0, int(round(m_x0 + 0.15 * s)))
    xb = min(w, int(round(m_x1 - 0.15 * s)))
    ya = max(0, int(round(y0 - 2.8 * s)))
    yb = min(h, int(round(y4 + 2.8 * s)))
    if xb <= xa + 2 or yb <= ya + 4:
        return {
            "has_multibar_rest": False,
            "multibar_count": 1,
            "has_whole_rest": False,
            "has_half_rest": False,
            "has_trailing_rest": False,
            "is_cue_rest": False,
            "has_shifted_whole_rest": False,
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

    if not has_multibar_rest and stem_cols <= max(3, int(round(0.35 * s))) and lower_dens < 0.12:
        mid_y_lo = max(0, int(round(rel_ys[2] - 0.70 * s)))
        mid_y_hi = min(clean.shape[0], int(round(rel_ys[2] + 0.70 * s)))
        mid_band = clean[mid_y_lo:mid_y_hi, :]
        if mid_band.size > 0:
            col_dark_rows = (mid_band > 0).sum(axis=0)
            thick_cols = col_dark_rows >= max(2, int(round(0.35 * s)))
            run = 0
            max_run = 0
            for v in thick_cols:
                run = run + 1 if v else 0
                if run > max_run:
                    max_run = run
            if max_run >= cfg.multibar_bar_min_width_s * s:
                cnt, conf, cnt_bb = read_number_from_crop(
                    above_crop,
                    staff_space=s,
                    min_digit_h_s=1.45,
                    max_digit_h_s=2.50,
                    font_styles=("tibo", "hebo", "tiro"),
                    min_score=cfg.ncc_digit_min_score,
                    filter_staff_connected_y=staff_top_rel_ab,
                )
                if cnt is not None and 2 <= cnt <= 99 and cnt_bb is not None and _is_isolated_multibar_numeral(cnt_bb):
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
        ):
            has_multibar_rest = True
            multibar_count = tall_cnt

    # 2. Whole rest (hangs below line 2: y1) or half rest (sits on line 3: y2)
    has_whole_rest = False
    has_half_rest = False
    max_rest_h = cfg.whole_half_rest_max_height_s * s + 1.0
    num_l, _, stats, _ = cv2.connectedComponentsWithStats(staff_clean, connectivity=8)
    for lbl in range(1, num_l):
        rx, ry, rw, rh, area = [int(v) for v in stats[lbl]]
        if (
            cfg.whole_half_rest_min_width_s * s <= rw <= cfg.whole_half_rest_max_width_s * s
            and cfg.whole_half_rest_min_height_s * s <= rh <= max_rest_h
            and area >= 0.55 * rw * rh
        ):
            abs_cy = y0 + ry + 0.5 * rh
            if abs(abs_cy - (y1 + 0.30 * s)) <= 0.35 * s:
                has_whole_rest = True
            elif abs(abs_cy - (y2 - 0.30 * s)) <= 0.35 * s:
                has_half_rest = True

    # 3. Cue rest & cue-note detection:
    # (a) whole rest + cue ink, (b) shifted whole rest + cue ink,
    # (c) cue instrument label ("Vla", "Vc", "Pno", "Ob", etc.), or
    # (d) cue-sized small noteheads with zero full-size noteheads.
    staff_ink_dens = float((staff_clean > 0).mean()) if staff_clean.size > 0 else 0.0
    med_nh_h, med_nh_w = med_nh_size if med_nh_size is not None else (0.90 * s, 1.05 * s)

    # Shifted whole/half rest block anywhere vertically across [y0-1.2s..y4+1.2s]
    has_shifted_whole_rest = False
    sh_y0 = max(0, int(round(rel_ys[0] - 1.2 * s)))
    sh_y1 = min(clean.shape[0], int(round(rel_ys[4] + 1.2 * s)))
    if sh_y1 > sh_y0:
        sh_clean = clean[sh_y0:sh_y1, :]
        n_sh, _, st_sh, _ = cv2.connectedComponentsWithStats(sh_clean, connectivity=8)
        for lbl in range(1, n_sh):
            rx, ry, rw, rh, area = [int(v) for v in st_sh[lbl]]
            if (
                cfg.whole_half_rest_min_width_s * s <= rw <= cfg.whole_half_rest_max_width_s * s
                and max(2, int(round(0.24 * s))) <= rh <= max_rest_h
                and area >= 0.58 * rw * rh
            ):
                # Require horizontal isolation (left & right neighbor strip mostly clear so beams don't match)
                l_pad = max(0, rx - max(2, int(round(0.35 * s))))
                r_pad = min(sh_clean.shape[1], rx + rw + max(2, int(round(0.35 * s))))
                l_clear = (sh_clean[ry : ry + rh, l_pad:rx] > 0).sum() == 0 if rx > l_pad else True
                r_clear = (
                    (sh_clean[ry : ry + rh, rx + rw : r_pad] > 0).sum() == 0
                    if r_pad > rx + rw
                    else True
                )
                if l_clear and r_clear and staff_ink_dens > 0.04:
                    has_shifted_whole_rest = True
                    break

    # Notehead size comparison for cue notes
    nh_band_y0 = max(0, int(round(rel_ys[0] - 2.0 * s)))
    nh_band_y1 = min(clean.shape[0], int(round(rel_ys[4] + 2.0 * s)))
    nh_blobs = _extract_solid_noteheads(clean[nh_band_y0:nh_band_y1, :], s) if nh_band_y1 > nh_band_y0 else []
    nh_heights = [ch for _, ch in nh_blobs]
    nh_widths = [cw for cw, _ in nh_blobs]
    has_small_cue_notes = bool(
        len(nh_heights) >= 2
        and float(np.median(nh_heights)) <= 0.72 * med_nh_h
        and float(np.median(nh_widths)) <= 0.78 * med_nh_w
        and max(nh_heights) < 0.88 * med_nh_h
    )
    distinctly_small_cues = bool(
        len(nh_heights) >= 2
        and float(np.median(nh_heights)) <= 0.68 * med_nh_h
        and max(nh_heights) < 0.84 * med_nh_h
    )

    below_y0 = max(0, int(round(y4 - 0.25 * s)))
    below_y1 = min(h, int(round(y4 + 3.0 * s)))
    below_crop = gray[below_y0:below_y1, xa:xb] if below_y1 > below_y0 else gray[0:0, 0:0]
    cue_lbl_above = _match_label_in_crop(above_crop, CUE_LABELS, s, min_score=0.56)
    cue_lbl_below = (
        None
        if cue_lbl_above is not None
        else _match_label_in_crop(below_crop, CUE_LABELS, s, min_score=0.56)
    )
    has_cue_label = (cue_lbl_above is not None) or (cue_lbl_below is not None)

    is_cue_rest = bool(
        not has_multibar_rest
        and (
            (has_whole_rest and staff_ink_dens > 0.06)
            or has_shifted_whole_rest
            or distinctly_small_cues
            or (has_cue_label and (has_small_cue_notes or has_whole_rest or staff_ink_dens > 0.025))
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
                # Check upward arch geometry: top-center has ink while bottom-center is hollow
                top_mid = (arc[: max(1, fh // 2), fw // 3 : (2 * fw) // 3] > 0).sum()
                bot_mid = (arc[max(1, fh // 2) :, fw // 3 : (2 * fw) // 3] > 0).sum()
                if top_mid <= bot_mid:
                    continue
                # Check for isolated small central dot right underneath arc
                dot_y0 = fy + int(round(0.50 * fh))
                dot_y1 = min(above_clean.shape[0], fy + fh + int(round(0.60 * s)))
                dot_x0 = fx + int(round(0.32 * fw))
                dot_x1 = fx + int(round(0.68 * fw))
                dot_patch = above_clean[dot_y0:dot_y1, dot_x0:dot_x1]
                dot_px = int((dot_patch > 0).sum()) if dot_patch.size > 0 else 0
                if max(2, int(round(0.04 * s * s))) <= dot_px <= max(12, int(round(0.30 * s * s))):
                    has_fermata = True
                    break

    # 5. Held note detection (hollow oval notehead inside measure)
    has_held_note = False
    contours, hierarchy = cv2.findContours(staff_clean, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            # Look for inner hole (parent != -1) sized like a whole/half notehead interior
            if hierarchy[0][idx][3] != -1:
                _, _, hw, hh = cv2.boundingRect(cnt)
                if 0.35 * s <= hw <= 1.3 * s and 0.30 * s <= hh <= 1.0 * s:
                    has_held_note = True
                    break

    # 6. Trailing rest & busy running 8ths/16ths detection
    # Inspect the trailing slice right before the right barline
    trail_w = min(mw, max(4, int(round(2.6 * s))))
    trail = staff_clean[:, max(0, mw - trail_w) :]
    trail_dens = float((trail > 0).mean()) if trail.size > 0 else 0.0

    # Detect beams (long horizontal/slanted thick strokes >= 1.5s wide and >= 0.22s tall)
    half_start = max(0, mw // 2)
    tail_half = clean[:, half_start:]
    beam_h = max(3, int(round(0.24 * s)))
    beam_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(4, int(round(1.5 * s))), beam_h))
    beams = cv2.morphologyEx(tail_half, cv2.MORPH_OPEN, beam_k)
    has_beam_in_tail = float((beams > 0).sum()) >= max(10.0, 0.95 * s * s)

    # Check if measure ends cleanly (low ink in final ~1.2s) vs active running notes
    final_slice = staff_clean[:, max(0, mw - max(3, int(round(1.35 * s)))) :]
    final_dens = float((final_slice > 0).mean()) if final_slice.size > 0 else 0.0

    has_trailing_rest = bool(
        not has_multibar_rest
        and not has_whole_rest
        and not is_cue_rest
        and (has_half_rest or (final_dens < 0.045 and trail_dens < 0.095 and not has_beam_in_tail))
    )
    is_busy_running = bool(
        not has_multibar_rest
        and not has_whole_rest
        and not is_cue_rest
        and (has_beam_in_tail or final_dens >= 0.10 or (trail_dens >= 0.14 and not has_half_rest))
    )

    # 7. Beat-level trailing rest, leading rest, last-beat pickup, and note-count estimation
    trailing_rest_beats = 0.0
    leading_rest_beats = 0.0
    has_pickup_in_last_beat = False
    note_count = 0

    if has_multibar_rest:
        trailing_rest_beats = float(4.0 * multibar_count)
        leading_rest_beats = float(4.0 * multibar_count)
    elif has_whole_rest or is_cue_rest:
        trailing_rest_beats = 4.0
        leading_rest_beats = 4.0
    else:
        pitch_y0 = max(0, int(round(rel_ys[0] - 2.2 * s)))
        pitch_y1 = min(clean.shape[0], int(round(rel_ys[4] + 2.2 * s)))
        pitch_clean = clean[pitch_y0:pitch_y1, :]
        n_pc, _, st_pc, _ = cv2.connectedComponentsWithStats(pitch_clean, connectivity=8)

        note_events: list[tuple[int, int]] = []  # (x0, x1) inside pitch band
        rest_glyphs: list[tuple[int, int, float]] = []  # (x0, x1, beats)
        min_comp_area = max(3, int(round(0.05 * s * s)))
        note_band_top = rel_ys[0] - 1.45 * s
        note_band_bot = rel_ys[4] + 1.35 * s

        for lbl in range(1, n_pc):
            cx, cy, cw, ch, area = [int(v) for v in st_pc[lbl]]
            if area < min_comp_area:
                continue
            abs_cy0 = pitch_y0 + cy
            abs_cy1 = abs_cy0 + ch
            abs_mid_y = abs_cy0 + 0.5 * ch
            fill = area / float(max(1, cw * ch))

            # Skip whole/half rest bars already handled
            is_bar_rest = (
                cfg.whole_half_rest_min_width_s * s <= cw <= cfg.whole_half_rest_max_width_s * s
                and cfg.whole_half_rest_min_height_s * s <= ch <= max_rest_h
                and fill >= 0.55
                and (
                    abs(abs_mid_y - (rel_ys[1] + 0.30 * s)) <= 0.40 * s
                    or abs(abs_mid_y - (rel_ys[2] - 0.30 * s)) <= 0.40 * s
                )
            )
            if is_bar_rest:
                if abs(abs_mid_y - (rel_ys[2] - 0.30 * s)) <= 0.40 * s:
                    rest_glyphs.append((cx, cx + cw, 2.0))
                continue

            # Check standalone quarter or eighth rest strictly inside the staff
            if (
                abs_cy0 >= rel_ys[0] - 0.25 * s
                and abs_cy1 <= rel_ys[4] + 0.25 * s
                and 0.30 * s <= cw <= 1.35 * s
                and 0.95 * s <= ch <= 3.30 * s
            ):
                comp_sub = pitch_clean[cy : cy + ch, cx : cx + cw]
                max_col_fill = float((comp_sub > 0).sum(axis=0).max()) / float(max(1, ch))
                if max_col_fill < 0.70 and fill <= 0.58:
                    beats = 1.0 if ch >= 1.65 * s else 0.5
                    rest_glyphs.append((cx, cx + cw, beats))
                    continue

            # Ignore isolated thin wide slur/hairpin arcs
            if cw >= 1.40 * s and ch <= 0.95 * s and fill <= 0.42:
                continue
            # Ignore out-of-band text/dynamics (above or below the ledger note zone)
            if abs_cy1 < note_band_top or abs_cy0 > note_band_bot:
                continue
            # Ignore wide cursive words sitting low below y4 (e.g. "cresc.", "dolce")
            if abs_cy0 > rel_ys[4] + 0.50 * s and cw >= 1.50 * s and ch <= 1.25 * s:
                continue
            note_events.append((cx, cx + cw))

        if not note_events:
            if has_half_rest or rest_glyphs:
                tot_r = min(4.0, sum(b for _, _, b in rest_glyphs))
                trailing_rest_beats = float(max(2.0 if has_half_rest else 0.0, tot_r))
                leading_rest_beats = trailing_rest_beats
            elif staff_ink_dens < 0.03:
                trailing_rest_beats = 4.0
                leading_rest_beats = 4.0
        else:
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

            last_beat_cutoff = mw - max(1.55 * s, 0.25 * mw)
            if last_note_x >= last_beat_cutoff or (has_beam_in_tail and final_dens >= 0.08):
                has_pickup_in_last_beat = True
                trailing_rest_beats = 0.0
            else:
                trail_glyph_beats = sum(b for rx0, _, b in rest_glyphs if rx0 >= last_note_x - 2)
                if has_half_rest and last_note_x <= 0.65 * mw and trail_glyph_beats < 2.0:
                    trail_glyph_beats = max(trail_glyph_beats, 2.0)
                trail_frac = max(0.0, (mw - last_note_x) / float(max(1, mw)))
                if trail_glyph_beats > 0.0 or trail_frac >= 0.24:
                    trailing_rest_beats = round(
                        min(3.75, max(trail_glyph_beats, trail_frac * 4.0)), 2
                    )

            lead_glyph_beats = sum(b for _, rx1, b in rest_glyphs if rx1 <= first_note_x + 2)
            if has_half_rest and first_note_x >= 0.35 * mw and lead_glyph_beats < 2.0:
                lead_glyph_beats = max(lead_glyph_beats, 2.0)
            lead_frac = max(0.0, first_note_x / float(max(1, mw)))
            if lead_glyph_beats > 0.0 or lead_frac >= 0.28:
                leading_rest_beats = round(
                    min(3.75, max(lead_glyph_beats, lead_frac * 4.0)), 2
                )

    return {
        "has_multibar_rest": has_multibar_rest,
        "multibar_count": multibar_count,
        "has_whole_rest": has_whole_rest,
        "has_half_rest": has_half_rest,
        "has_trailing_rest": has_trailing_rest,
        "is_cue_rest": is_cue_rest,
        "has_shifted_whole_rest": has_shifted_whole_rest,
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
) -> dict[tuple[str, int], ClefKeyState]:
    """Detect clefs, key signatures, rests, holds, and busy runs across systems.

    Returns a dictionary mapping (clef, key_accidentals) -> representative ClefKeyState
    with clean engraved header coordinates for mid-line continuations.
    """
    page_map = {p.page_number: p for p in pages}
    bw_cache = {p.page_number: binarize_gray(p.gray) for p in pages}
    header_library: dict[tuple[str, int], ClefKeyState] = {}

    med_nh_size = _estimate_median_notehead_size(bw_cache, systems)
    cur_clef = "treble"
    cur_key = 0
    inside_repeat = False
    cur_tempo_is_fast = False

    for sys in systems:
        page = page_map[sys.orig_page]
        bw = bw_cache[sys.orig_page]
        s = sys.staff_space

        # Opening clef and key signature
        op_clef, op_key, content_x0, clef_bbox, keysig_bbox = _detect_opening_clef_and_key(
            bw, sys, cfg
        )
        sys.opening_clef = op_clef
        sys.opening_key = op_key
        sys.content_x0 = content_x0
        hdr_x1 = keysig_bbox.x1 if keysig_bbox is not None else clef_bbox.x1
        sys.header_bbox = BBox(
            sys.staff_x0,
            max(0.0, sys.line_ys[0] - 2.4 * s),
            hdr_x1 + 0.15 * s,
            min(float(page.height), sys.line_ys[4] + 2.2 * s),
        )

        # Register into header library (prefer full clean headers)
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

        cur_clef = op_clef
        cur_key = op_key
        if sys.starts_new_movement:
            cur_tempo_is_fast = False

        # Build Measure objects between consecutive non-start barlines
        # First bar content starts after opening header (clef + key + optional time sig)
        non_start_bars = [b for b in sys.barlines if not b.is_system_start]
        if not non_start_bars:
            continue

        left_x = content_x0
        analysis_left_x = content_x0
        measures: list[Measure] = []
        for idx, bar in enumerate(non_start_bars):
            right_x = bar.x
            analysis_right_x = min(right_x, float(bar.x_left)) if bar.x_left > 0 else right_x
            if idx == 0 and (
                (right_x - left_x) < 1.2 * s
                or (bar.kind == "repeat_start" and (right_x - left_x) <= 2.6 * s)
            ):
                # Skip tiny spurious barline inside time signature or opening '|:' repeat sign
                left_x = max(left_x, right_x)
                analysis_left_x = max(analysis_left_x, float(bar.x_right) if bar.x_right > 0 else right_x)
                continue
            info = _analyze_measure_contents(
                page.gray, bw, sys, analysis_left_x, analysis_right_x, cfg, med_nh_size=med_nh_size
            )
            # Propagate multi-bar cue passages cleanly across adjacent cue bars
            if (
                not info["is_cue_rest"]
                and not info["has_multibar_rest"]
                and measures
                and measures[-1].is_cue_rest
                and (info["has_small_cue_notes"] or info["has_shifted_whole_rest"])
            ):
                info["is_cue_rest"] = True

            if info["is_cue_rest"] and not info["has_multibar_rest"]:
                info["trailing_rest_beats"] = max(4.0, float(info["trailing_rest_beats"]))
                info["leading_rest_beats"] = max(4.0, float(info["leading_rest_beats"]))
                info["has_pickup_in_last_beat"] = False
                info["is_busy_running"] = False
                info["note_count"] = 0

            # Tempo heading check at system start or section boundaries
            prev_kind = measures[-1].ends_with_kind if measures else None
            has_tempo_start = False
            if (not measures and sys.orig_system >= 1) or prev_kind in (
                "double",
                "repeat_end",
                "repeat_start",
            ):
                t_xa = int(round(sys.staff_x0 if not measures else max(0.0, left_x - 0.6 * s)))
                t_xb = min(page.width, int(round(max(t_xa + 12.0 * s, right_x))))
                t_ya = max(0, int(round(sys.line_ys[0] - 4.0 * s)))
                t_yb = max(t_ya + 1, int(round(sys.line_ys[0] - 0.15 * s)))
                t_crop = page.gray[t_ya:t_yb, t_xa:t_xb]
                slow_lbl = _match_label_in_crop(t_crop, SLOW_TEMPO_LABELS, s, min_score=0.56)
                if slow_lbl is not None:
                    cur_tempo_is_fast = False
                    if measures or not sys.starts_new_movement:
                        has_tempo_start = True
                else:
                    fast_lbl = _match_label_in_crop(t_crop, FAST_TEMPO_LABELS, s, min_score=0.56)
                    if fast_lbl is not None:
                        cur_tempo_is_fast = True
                        if measures or not sys.starts_new_movement:
                            has_tempo_start = True

            # Never treat cue-clef inside a rest/cue measure as an instrument clef change
            if not (info["is_cue_rest"] or info["has_whole_rest"] or info["has_multibar_rest"]):
                mid_clef = _detect_mid_system_clef_change(bw, sys, left_x, right_x)
                if mid_clef is not None:
                    cur_clef = mid_clef

            if bar.kind == "repeat_start":
                inside_repeat = True
            bar.clef_in_force = cur_clef
            bar.key_in_force = cur_key
            bar.inside_repeat = inside_repeat
            if bar.kind == "repeat_end":
                inside_repeat = False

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
                has_whole_rest=info["has_whole_rest"],
                has_half_rest=info["has_half_rest"],
                has_trailing_rest=info["has_trailing_rest"],
                is_cue_rest=info["is_cue_rest"],
                has_held_note=info["has_held_note"],
                has_fermata=info["has_fermata"],
                is_busy_running=info["is_busy_running"],
                inside_repeat=bar.inside_repeat,
                ends_with_kind=bar.kind,
                clef_after=cur_clef,
                key_after=cur_key,
                trailing_rest_beats=info["trailing_rest_beats"],
                leading_rest_beats=info["leading_rest_beats"],
                has_pickup_in_last_beat=info["has_pickup_in_last_beat"],
                has_slur_crossing_barline=slur_cross,
                note_count=info["note_count"],
                has_tempo_change_start=has_tempo_start,
                tempo_is_fast=cur_tempo_is_fast,
                is_section_end=bool(bar.kind in ("double", "repeat_end", "final") or has_key_after),
                has_key_change_after=has_key_after,
            )
            measures.append(m)
            left_x = right_x
            analysis_left_x = float(bar.x_right) if bar.x_right > 0 else right_x

        # Filter trailing courtesy key-signature trailer after a double barline near staff_x1
        # (e.g., key-change courtesy accidentals printed after the final barline of a system)
        if len(measures) >= 2 and measures[-2].ends_with_kind == "double":
            tail_m = measures[-1]
            if tail_m.bbox.width <= 6.8 * s and not tail_m.has_multibar_rest and not tail_m.has_whole_rest:
                measures.pop()
                measures[-1].has_key_change_after = True
                measures[-1].is_section_end = True
                for b in sys.barlines:
                    if round(b.x, 2) == round(measures[-1].right_barline_x, 2):
                        b.is_system_end = True
                    elif b.is_system_end and b.x > measures[-1].right_barline_x:
                        b.is_system_end = False

        sys.measures = measures
        # Filter barlines to keep system_start + those matching kept measures
        kept_xs = {round(m.right_barline_x, 2) for m in measures}
        sys.barlines = [
            b for b in sys.barlines if b.is_system_start or round(b.x, 2) in kept_xs
        ]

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
