"""Step 2: Barline detection, digit reading, movement tracking, and bar numbering."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
import pymupdf

from pageturner.check import BarCountMismatchError
from pageturner.config import Config
from pageturner.models import Barline, BBox, Measure, Movement, PageImage, System
from pageturner.staffs import binarize_gray, erase_staff_lines, refine_local_line_ys

ROMAN_NUMERALS = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X")


@lru_cache(maxsize=12)
def _build_digit_templates(font_name: str = "tiit") -> dict[str, np.ndarray]:
    """Render normalized 0-9 glyph templates deterministically via PyMuPDF."""
    templates: dict[str, np.ndarray] = {}
    doc = pymupdf.open()
    for d in "0123456789":
        page = doc.new_page(width=64, height=64)
        page.insert_text((12, 48), d, fontname=font_name, fontsize=40, color=(0, 0, 0))
        pix = page.get_pixmap(dpi=144, colorspace=pymupdf.csGRAY)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        bw = (arr < 180).astype(np.uint8) * 255
        ys, xs = np.where(bw > 0)
        if len(ys) > 0:
            crop = bw[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
            templates[d] = crop
        else:
            templates[d] = np.zeros((24, 16), dtype=np.uint8)
    doc.close()
    return templates


def match_digit_scores(
    comp_bw: np.ndarray,
    font_styles: tuple[str, ...] = ("tiit", "tiro", "tibo"),
    allowed_digits: str = "0123456789",
) -> dict[str, float]:
    """Return per-digit best template match scores for a binary digit crop."""
    ch, cw = comp_bw.shape
    if ch < 5 or cw < 2:
        return {}
    aspect = cw / float(ch)
    if aspect > 1.25 or aspect < 0.18:
        return {}

    per_digit_best: dict[str, float] = {}
    th, tw = 24, max(8, min(24, int(round(24 * aspect))))
    resized = cv2.resize(comp_bw, (tw, th), interpolation=cv2.INTER_LINEAR)
    cand_pad = np.zeros((th + 6, tw + 6), dtype=np.float32)
    cand_pad[3 : 3 + th, 3 : 3 + tw] = resized.astype(np.float32) / 255.0
    cand_blur = cv2.GaussianBlur(cand_pad, (3, 3), 0.45)

    for style in font_styles:
        tmpls = _build_digit_templates(style)
        for d, tmpl in tmpls.items():
            if d not in allowed_digits:
                continue
            t_aspect = tmpl.shape[1] / float(max(1, tmpl.shape[0]))
            if abs(t_aspect - aspect) > 0.50:
                continue
            t_res = cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA)
            t_blur = cv2.GaussianBlur(t_res.astype(np.float32) / 255.0, (3, 3), 0.45)
            res = cv2.matchTemplate(cand_blur, t_blur, cv2.TM_CCOEFF_NORMED)
            score = float(np.max(res)) - 0.12 * abs(t_aspect - aspect)
            if d not in per_digit_best or score > per_digit_best[d]:
                per_digit_best[d] = score
    return per_digit_best


def match_digit_component_with_margin(
    comp_bw: np.ndarray,
    font_styles: tuple[str, ...] = ("tiit", "tiro", "tibo"),
) -> tuple[str, float, float]:
    """Match a binary digit crop against templates, returning (digit, best_score, margin)."""
    per_digit_best = match_digit_scores(comp_bw, font_styles=font_styles)
    if not per_digit_best:
        return ("?", 0.0, 0.0)
    ranked = sorted(per_digit_best.items(), key=lambda kv: kv[1], reverse=True)
    best_digit, best_score = ranked[0]
    # An '8' has two closed loops; a bold '3' with ball ends can still match '8' best. When '3'
    # is close behind and the shape has no enclosed hole at all, it is a '3'.
    if (
        best_digit == "8"
        and per_digit_best.get("3", 0.0) >= best_score - 0.15
        and _count_enclosed_holes(comp_bw) == 0
    ):
        del per_digit_best["8"]
        ranked = sorted(per_digit_best.items(), key=lambda kv: kv[1], reverse=True)
        best_digit, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    return (best_digit, best_score, best_score - second_score)


def _count_enclosed_holes(comp_bw: np.ndarray) -> int:
    """Background regions fully enclosed by ink (ignoring specks under 1% of the box)."""
    if comp_bw.size == 0:
        return 0
    bg = (comp_bw == 0).astype(np.uint8)
    bg = np.pad(bg, 1, constant_values=1)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bg, connectivity=4)
    border = lab[0, 0]
    min_area = max(2, int(0.01 * comp_bw.shape[0] * comp_bw.shape[1]))
    return sum(1 for l in range(1, n) if l != border and st[l, cv2.CC_STAT_AREA] >= min_area)


def match_digit_component(
    comp_bw: np.ndarray,
    font_styles: tuple[str, ...] = ("tiit", "tiro", "tibo"),
) -> tuple[str, float]:
    """Match a single binary digit crop against serif/italic digit templates."""
    digit, score, _ = match_digit_component_with_margin(comp_bw, font_styles=font_styles)
    return (digit, score)


def read_number_from_crop(
    crop_gray: np.ndarray,
    staff_space: float,
    min_digit_h_s: float = 0.38,
    max_digit_h_s: float = 1.95,
    font_styles: tuple[str, ...] = ("tiit", "tiro", "tibo"),
    min_score: float = 0.45,
    min_margin: float = 0.0,
    filter_staff_connected_y: int | None = None,
) -> tuple[int | None, float, BBox | None]:
    """Read an integer (1-3 digits) from a clean grayscale crop."""
    if crop_gray.size == 0:
        return (None, 0.0, None)
    _, bw = cv2.threshold(crop_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)

    min_h = max(5.0, min_digit_h_s * staff_space)
    max_h = max(min_h + 4.0, max_digit_h_s * staff_space)
    # Tall multi-rest counts can be wider than the 1.55 s that suits bar numbers. A printed
    # digit is at most ~0.8 of its own height wide; a wider one is only accepted in those
    # proportions (pencilled fingerings are broader: 0.84-0.95 of their height).
    narrow_w = max(8.0, 1.55 * staff_space)
    max_w = max(narrow_w, 0.80 * max_h)

    comps: list[tuple[int, int, int, int]] = []
    rejected_mask = np.zeros_like(bw)
    for lbl in range(1, num_labels):
        x, y, w, h, area = [int(v) for v in stats[lbl]]
        if filter_staff_connected_y is not None:
            # Exclude components connected down into the top staff line (e.g. treble clef top curl)
            if y + h >= filter_staff_connected_y - max(2, int(round(0.15 * staff_space))):
                rejected_mask[labels == lbl] = 255
                continue
        if h < min_h or h > max_h or w < 2 or w > max_w or (w > narrow_w and w > 0.82 * h):
            if h >= 0.70 * min_h and area >= max(6, int(0.10 * staff_space * staff_space)):
                rejected_mask[labels == lbl] = 255
            continue
        if area < max(5, int(0.10 * w * h)):
            continue
        comps.append((x, y, w, h))

    if not comps:
        return (None, 0.0, None)

    comps.sort(key=lambda c: c[0])
    # Group components that sit on roughly the same baseline and close x spacing
    groups: list[list[tuple[int, int, int, int]]] = []
    for c in comps:
        placed = False
        for g in groups:
            last = g[-1]
            same_y = abs((c[1] + c[3]) - (last[1] + last[3])) <= 0.28 * staff_space
            same_h = (min(c[3], last[3]) / float(max(1, max(c[3], last[3])))) >= 0.72
            close_x = -0.25 * staff_space <= (c[0] - (last[0] + last[2])) <= 0.75 * staff_space
            if same_y and same_h and close_x:
                g.append(c)
                placed = True
                break
        if not placed:
            groups.append([c])

    best_val: int | None = None
    best_conf = 0.0
    best_bbox: BBox | None = None

    for g in groups:
        if len(g) > 3:
            continue
        gx0 = min(c[0] for c in g)
        gy0 = min(c[1] for c in g)
        gx1 = max(c[0] + c[2] for c in g)
        gy1 = max(c[1] + c[3] for c in g)
        pad_r = max(2, int(round(0.45 * staff_space)))
        adj_rejected = rejected_mask[gy0:gy1, max(0, gx0 - pad_r) : min(bw.shape[1], gx1 + pad_r)]
        if adj_rejected.size > 0 and int((adj_rejected > 0).sum()) >= max(
            4, int(round(0.08 * staff_space * staff_space))
        ):
            continue
        digits: list[str] = []
        scores: list[float] = []
        for x, y, w, h in g:
            sub = bw[y : y + h, x : x + w]
            d, sc, margin = match_digit_component_with_margin(sub, font_styles=font_styles)
            if d == "?" or sc < min_score or margin < min_margin:
                digits = []
                break
            digits.append(d)
            scores.append(sc)
        if not digits:
            continue
        val = int("".join(digits))
        if val <= 0:
            continue
        conf = float(np.mean(scores))
        # Prefer multi-digit or higher-confidence match closest to left
        if conf > best_conf:
            best_conf = conf
            best_val = val
            best_bbox = BBox(
                float(min(c[0] for c in g)),
                float(min(c[1] for c in g)),
                float(max(c[0] + c[2] for c in g)),
                float(max(c[1] + c[3] for c in g)),
            )

    return (best_val, best_conf, best_bbox)


def _has_notehead_attached(
    bw: np.ndarray,
    xl: int,
    xr: int,
    line_ys: tuple[float, float, float, float, float],
    slope: float,
    x_mid: float,
    s: float,
    *,
    page_gray: np.ndarray | None = None,
    system: System | None = None,
) -> bool:
    """Return True if 0-gap connected ink forms a filled/hollow notehead or attached beam."""
    h, w = bw.shape
    xc = 0.5 * (xl + xr)
    dy = slope * (xc - x_mid)
    local_ys = tuple(ly + dy for ly in line_ys)

    r_x = max(8, int(round(1.35 * s)))
    xa = max(0, xl - r_x)
    xb = min(w, xr + r_x + 1)
    ya = max(0, int(round(local_ys[0] - 1.15 * s)))
    yb = min(h, int(round(local_ys[4] + 1.15 * s)))
    if xb <= xa + 2 or yb <= ya + 4:
        return False

    sub = bw[ya:yb, xa:xb]
    rel_ys = refine_local_line_ys(sub, tuple(ly - ya for ly in local_ys), s)
    clean = erase_staff_lines(sub, rel_ys, s)

    rel_xl = max(0, xl - xa)
    rel_xr = min(clean.shape[1] - 1, xr - xa)
    rel_y0 = max(0, int(round(rel_ys[0])))
    rel_y4 = min(clean.shape[0] - 1, int(round(rel_ys[4])))
    if rel_y4 <= rel_y0:
        return False
    clean[rel_y0 : rel_y4 + 1, rel_xl : rel_xr + 1] = sub[rel_y0 : rel_y4 + 1, rel_xl : rel_xr + 1]

    _, labels, _, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    stroke_labels = set(np.unique(labels[rel_y0 : rel_y4 + 1, rel_xl : rel_xr + 1]).tolist()) - {0}
    if not stroke_labels:
        return False
    conn = np.isin(labels, list(stroke_labels))

    def _outward_wing_has_notehead(wing: np.ndarray) -> bool:
        if wing.shape[1] < 3 or not wing[:, 0].any():
            return False
        # Require immediate 0-1 col contact to already have notehead thickness (>= 0.48s)
        # so thin crossing slurs/ties cannot chain outward into a neighboring measure's note.
        c0_ys = np.where(wing[:, 0])[0]
        c1_ys = np.where(wing[:, 1])[0] if wing.shape[1] > 1 else c0_ys
        span0 = (int(c0_ys[-1] - c0_ys[0] + 1)) if len(c0_ys) > 0 else 0
        span1 = (int(c1_ys[-1] - c1_ys[0] + 1)) if len(c1_ys) > 0 else 0
        min_contact_span = max(5, int(round(0.48 * s)))
        if max(span0, span1) < min_contact_span:
            return False
        # A 1-px vertical barline edge sliver (span0 > 2.2s) followed by a thin horizontal tie
        # (span1 < min_contact_span) must not chain outward into a distant notehead.
        if span0 > 2.2 * s and span1 < min_contact_span:
            return False

        cols_out = 0
        tall_cols = 0
        min_col_span = max(6, int(round(0.54 * s)))
        for ci in range(wing.shape[1]):
            ys = np.where(wing[:, ci])[0]
            if len(ys) == 0:
                break
            col_span = int(ys[-1] - ys[0] + 1)
            if ci >= 1 and col_span < max(2, int(round(0.24 * s))):
                break
            cols_out += 1
            if col_span >= min_col_span:
                tall_cols += 1
        return cols_out >= max(3, int(round(0.35 * s))) and tall_cols >= max(2, int(round(0.22 * s)))

    nh_y0 = max(0, int(round(rel_ys[0] - 0.40 * s)))
    nh_y1 = min(clean.shape[0], int(round(rel_ys[4] + 0.45 * s)))
    nh_conn = conn[nh_y0:nh_y1, :].copy()
    # Clear thin symmetric tie/slur filaments crossing both sides of the barline at the same y
    l_adj = max(0, rel_xl - 1)
    r_adj = min(nh_conn.shape[1] - 1, rel_xr + 1)
    max_tie_h = max(4, int(round(0.45 * s)))
    for yr in range(nh_conn.shape[0]):
        y_a = max(0, yr - 1)
        y_b = min(nh_conn.shape[0], yr + 2)
        if nh_conn[y_a:y_b, l_adj].any() and nh_conn[y_a:y_b, r_adj].any():
            # Verify vertical span on both adjacent sides is thin (tie/slur, not double noteheads)
            l_band = nh_conn[max(0, yr - max_tie_h) : min(nh_conn.shape[0], yr + max_tie_h + 1), l_adj]
            r_band = nh_conn[max(0, yr - max_tie_h) : min(nh_conn.shape[0], yr + max_tie_h + 1), r_adj]
            if int(l_band.sum()) < max_tie_h and int(r_band.sum()) < max_tie_h:
                nh_conn[yr, :] = False

    def _wing_has_beam(wing: np.ndarray) -> bool:
        if wing.shape[1] < 6 or not wing[:, 0].any():
            return False
        cols_out = 0
        thick_cols = 0
        min_beam_t = max(3, int(round(0.31 * s)))
        for ci in range(wing.shape[1]):
            col = wing[:, ci]
            if not col.any():
                break
            cols_out += 1
            # Require a single solid contiguous vertical run (rejects separate 1-2px slur + staff line)
            max_run = 0
            cur_run = 0
            for v in col:
                if v:
                    cur_run += 1
                    if cur_run > max_run:
                        max_run = cur_run
                else:
                    cur_run = 0
            if max_run >= min_beam_t:
                thick_cols += 1
        return cols_out >= max(6, int(round(0.85 * s))) and thick_cols >= max(4, (cols_out * 2) // 3)

    top_b0 = max(0, int(round(rel_ys[0] - 0.95 * s)))
    top_b1 = min(clean.shape[0], int(round(rel_ys[0] + 0.25 * s)))
    bot_b0 = max(0, int(round(rel_ys[4] - 0.25 * s)))
    bot_b1 = min(clean.shape[0], int(round(rel_ys[4] + 0.95 * s)))
    for b0, b1 in ((top_b0, top_b1), (bot_b0, bot_b1)):
        if b1 > b0:
            if _wing_has_beam(conn[b0:b1, :rel_xl][:, ::-1]) or _wing_has_beam(conn[b0:b1, rel_xr + 1 :]):
                return True

    left_wing = nh_conn[:, :rel_xl][:, ::-1]
    right_wing = nh_conn[:, rel_xr + 1 :]
    if _outward_wing_has_notehead(left_wing):
        return True
    if _outward_wing_has_notehead(right_wing):
        # A stacked time signature touching the right edge of a barline spans most of the
        # staff vertically (unlike a localized notehead); keep the barline when a meter reads there.
        ys_rw = np.where(right_wing)[0]
        if (
            page_gray is not None
            and system is not None
            and len(ys_rw) > 0
            and int(ys_rw[-1] - ys_rw[0] + 1) >= int(round(2.8 * s))
        ):
            from pageturner.symbols import read_time_signature_in_window

            ts = read_time_signature_in_window(
                page_gray,
                bw,
                system,
                float(xr + 1),
                min(float(w), float(xr) + 4.2 * s),
                strict_mid_measure=True,
            )
            if ts is not None:
                return False
        return True
    return False


def _vertical_overhang_clear(
    bw: np.ndarray,
    x_col: int,
    y0: int,
    y4: int,
    s: float,
) -> bool:
    """Verify vertical stroke terminates cleanly near y0 and y4 (unlike a treble clef or tall stem)."""
    h, w = bw.shape
    x_lo = max(0, x_col - 1)
    x_hi = min(w, x_col + 2)
    above_y0 = max(0, y0 - int(round(1.35 * s)))
    above_y1 = max(0, y0 - int(round(0.45 * s)))
    below_y0 = min(h, y4 + int(round(0.45 * s)))
    below_y1 = min(h, y4 + int(round(1.35 * s)))

    above_dens = 0.0
    if above_y1 > above_y0:
        above_dens = float((bw[above_y0:above_y1, x_lo:x_hi] > 0).any(axis=1).mean())
    below_dens = 0.0
    if below_y1 > below_y0:
        below_dens = float((bw[below_y0:below_y1, x_lo:x_hi] > 0).any(axis=1).mean())
    # Barlines don't run continuously above y0 or below y4 at the exact barline x
    return (above_dens < 0.65) and (below_dens < 0.65)


def _repeat_dots_range(
    bw: np.ndarray,
    x_ref: int,
    line_ys: tuple[float, float, float, float, float],
    s: float,
    direction: int,
) -> tuple[int, int] | None:
    """Find repeat dots in spaces 2 and 3 left (-1) or right (+1) of a stroke; return (min_x, max_x).

    A repeat dot is a small, solid, isolated blob sitting inside its space: it touches neither
    staff line, is no wider or taller than 0.75 s, and does not run on past the dot zone.
    The two dots must line up vertically and match in size. Noteheads (which fill the space
    from line to line and are wider), stems, beams and slurs therefore never count as dots.
    """
    h, w = bw.shape
    far = int(round(1.5 * s))
    # Window starts right beside the stroke (dots can sit as close as ~0.3 s on real scans);
    # anti-aliased stroke edges are tall and fail the size test below.
    if direction < 0:
        xa, xb = max(0, x_ref - far), max(0, x_ref)
    else:
        xa, xb = min(w, x_ref + 1), min(w, x_ref + far + 1)
    if xb - xa < 3:
        return None
    max_dim = 0.75 * s
    min_dim = max(2.0, 0.2 * s)
    dot_zone = 1.15 * s  # dot must end within this distance of the stroke
    half_band = max(2, int(round(0.4 * s)))

    found: list[tuple[float, int, int, int]] = []  # (x_center, x_min, x_max, width)
    for k in (1, 2):
        sy = 0.5 * (line_ys[k] + line_ys[k + 1])
        ya = max(0, int(round(sy)) - half_band)
        yb = min(h, int(round(sy)) + half_band + 1)
        if yb - ya < 3:
            return None
        patch = (bw[ya:yb, xa:xb] > 0).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(patch, connectivity=8)
        best = None
        for i in range(1, n):
            cx, cy, cw, ch, area = (int(v) for v in stats[i])
            if cw < min_dim or ch < min_dim or cw > max_dim or ch > max_dim:
                continue
            # Isolated inside the space: not joined to a staff line, stem or other glyph
            if cy == 0 or cy + ch >= patch.shape[0]:
                continue
            # Must end inside the window on the far side (not part of a longer glyph)
            if (direction > 0 and cx + cw >= patch.shape[1]) or (direction < 0 and cx == 0):
                continue
            if area < 0.5 * cw * ch:
                continue
            gx0, gx1 = xa + cx, xa + cx + cw - 1
            dist = (x_ref - gx1) if direction < 0 else (gx0 - x_ref)
            far_dist = (x_ref - gx0) if direction < 0 else (gx1 - x_ref)
            if dist < 1 or far_dist > dot_zone:
                continue
            if best is None or dist < best[0]:
                best = (dist, gx0, gx1, cw)
        if best is None:
            return None
        found.append((0.5 * (best[1] + best[2]), best[1], best[2], best[3]))
    (c2, l2, r2, w2), (c3, l3, r3, w3) = found
    if abs(c2 - c3) > max(2.0, 0.3 * s):
        return None
    if max(w2, w3) > 1.6 * min(w2, w3) + 1:
        return None
    return (min(l2, l3), max(r2, r3))


def detect_system_barlines(
    page: PageImage,
    system: System,
    cfg: Config = Config(),
) -> list[Barline]:
    """Detect and classify all vertical barlines across a 5-line system."""
    bw = binarize_gray(page.gray)
    h, w = bw.shape
    s = system.staff_space
    y0_f, y4_f = system.line_ys[0], system.line_ys[4]
    y0 = max(0, int(round(y0_f)))
    y4 = min(h - 1, int(round(y4_f)))
    staff_h = max(1, y4 - y0 + 1)

    sx0 = max(0, int(round(system.staff_x0 - 0.5 * s)))
    sx1 = min(w - 1, int(round(system.staff_x1 + 0.5 * s)))
    x_mid = 0.5 * (system.staff_x0 + system.staff_x1)
    slope = system.staff_slope

    # Scan columns inside slope-adjusted [y0(x), y4(x)] for vertical strokes spanning >= 85% of staff
    close_k = np.ones((max(2, int(round(0.18 * s))), 1), dtype=np.uint8)
    cand_cols_list: list[int] = []
    # Vectorize when slope is negligible, or sample locally per column
    if abs(slope) * (sx1 - sx0) <= 0.8:
        band = bw[y0 : y4 + 1, sx0 : sx1 + 1] > 0
        closed = cv2.morphologyEx(band.astype(np.uint8) * 255, cv2.MORPH_CLOSE, close_k)
        col_span = (closed > 0).sum(axis=0) / float(staff_h)
        cand_cols_list = [int(c) + sx0 for c in np.where(col_span >= cfg.barline_min_span_ratio)[0]]
    else:
        for col in range(sx0, sx1 + 1):
            dy = int(round(slope * (col - x_mid)))
            ya = max(0, y0 + dy)
            yb = min(h - 1, y4 + dy)
            if yb <= ya + 2:
                continue
            col_vec = (bw[ya : yb + 1, col : col + 1] > 0).astype(np.uint8) * 255
            closed_col = cv2.morphologyEx(col_vec, cv2.MORPH_CLOSE, close_k)
            if (closed_col > 0).sum() / float(yb - ya + 1) >= cfg.barline_min_span_ratio:
                cand_cols_list.append(col)
    cand_cols = np.array(cand_cols_list, dtype=np.int32)

    # Group contiguous columns into individual strokes (x_left, x_right)
    strokes: list[tuple[int, int]] = []
    if len(cand_cols) > 0:
        cur_l = int(cand_cols[0])
        cur_r = int(cand_cols[0])
        for c in cand_cols[1:]:
            ci = int(c)
            if ci - cur_r <= 1:
                cur_r = ci
            else:
                strokes.append((cur_l, cur_r))
                cur_l = ci
                cur_r = ci
        strokes.append((cur_l, cur_r))

    # Filter out note stems and clef spines
    pre_strokes: list[tuple[int, int, bool]] = []
    for xl, xr in strokes:
        xc = (xl + xr) // 2
        sw = xr - xl + 1
        if sw > max(4, int(round(0.65 * s))):
            # Too wide horizontally for a barline stroke -> likely solid block/clef mass
            continue
        is_near_end = abs(xc - system.staff_x1) <= 1.0 * s
        is_near_start = abs(xc - system.staff_x0) <= 1.0 * s
        dy_col = int(round(slope * (xc - x_mid)))
        y0_c = max(0, y0 + dy_col)
        y4_c = min(h - 1, y4 + dy_col)
        if not is_near_end and not is_near_start:
            # Reject false splits bridged across a wide whitespace gap (e.g. text above a half-note stem)
            row_ink = (bw[y0_c : y4_c + 1, xl : xr + 1] > 0).any(axis=1)
            max_gap = 0
            cur_gap = 0
            for present in row_ink:
                if present:
                    cur_gap = 0
                else:
                    cur_gap += 1
                    if cur_gap > max_gap:
                        max_gap = cur_gap
            if max_gap > max(2, int(round(0.18 * s))):
                continue
            if not _vertical_overhang_clear(bw, xc, y0_c, y4_c, s):
                continue
        pre_strokes.append((xl, xr, is_near_end or is_near_start))

    max_dist = max(3.0, cfg.barline_cluster_dist_s * s)
    max_thin_stroke = max(4, int(round(0.38 * s)))
    max_pair_gap = max(6, int(round(0.65 * s)))
    valid_strokes: list[tuple[int, int]] = []
    i = 0
    while i < len(pre_strokes):
        xl, xr, bypass = pre_strokes[i]
        if bypass:
            valid_strokes.append((xl, xr))
            i += 1
            continue
        # Test a tight double-barline pair as one combined span so the two strokes don't
        # mistake each other for attached noteheads across a staff-line sliver, while
        # rejecting pairs bridged by interior digit curves (e.g. stacked 3/8, 5/8, 6/8).
        pair_accepted = False
        if (
            i + 1 < len(pre_strokes)
            and not pre_strokes[i + 1][2]
            and (xr - xl + 1) <= max_thin_stroke
        ):
            xl2, xr2, _ = pre_strokes[i + 1]
            gap_w = xl2 - xr - 1
            if (
                1 <= gap_w <= max_pair_gap
                and (xr2 - xl2 + 1) <= max_thin_stroke
                and (xr2 - xl + 1) <= max(8, int(round(1.2 * s)))
            ):
                pair_xc = 0.5 * (xl + xr2)
                pair_dy = slope * (pair_xc - x_mid)
                local_ys = tuple(ly + pair_dy for ly in system.line_ys)
                g_ya = max(0, int(round(local_ys[0] - 0.5 * s)))
                g_yb = min(h, int(round(local_ys[4] + 0.5 * s)))
                g_sub = bw[g_ya:g_yb, xl : xr2 + 1]
                if g_sub.shape[0] > 4 and g_sub.shape[1] >= 3:
                    g_rel_ys = refine_local_line_ys(g_sub, tuple(ly - g_ya for ly in local_ys), s)
                    g_clean = erase_staff_lines(g_sub, g_rel_ys, s)
                    gy0 = max(0, int(round(g_rel_ys[0])))
                    gy4 = min(g_clean.shape[0], int(round(g_rel_ys[4])) + 1)
                    interior = g_clean[gy0:gy4, xr - xl + 1 : xl2 - xl]
                    if interior.size > 0:
                        rows_with_ink = int((interior > 0).any(axis=1).sum())
                        ink_frac = float((interior > 0).mean())
                        if (
                            rows_with_ink <= max(3, int(round(0.35 * s)))
                            and ink_frac < 0.08
                            and not _has_notehead_attached(
                                bw, xl, xr2, system.line_ys, slope, x_mid, s, page_gray=page.gray, system=system
                            )
                        ):
                            valid_strokes.append((xl, xr))
                            valid_strokes.append((xl2, xr2))
                            i += 2
                            pair_accepted = True
        if pair_accepted:
            continue
        if not _has_notehead_attached(
            bw, xl, xr, system.line_ys, slope, x_mid, s, page_gray=page.gray, system=system
        ):
            valid_strokes.append((xl, xr))
        i += 1

    # Cluster strokes within barline_cluster_dist_s into barlines
    clusters: list[list[tuple[int, int]]] = []
    for st in valid_strokes:
        if not clusters or (st[0] - clusters[-1][-1][1]) > max_dist:
            clusters.append([st])
        else:
            clusters[-1].append(st)

    barlines: list[Barline] = []
    for cl in clusters:
        xl = cl[0][0]
        xr = cl[-1][1]
        xc = 0.5 * (xl + xr)
        is_start = abs(xc - system.staff_x0) <= 1.2 * s
        is_end = abs(xc - system.staff_x1) <= 1.2 * s

        # Skip opening clef spine inside the left header zone (keep system_start barline if needed only as anchor)
        if not is_start and (xc - system.staff_x0) < cfg.barline_min_gap_from_header_s * s:
            continue

        kind = "single"
        end_part_xr = 0.0
        start_part_xl = 0.0
        # A repeat sign always has a heavy part: a stroke pair (thin+thick, thick+thick) or one
        # thick stroke. A plain thin barline is never read as a repeat, however dot-like the ink
        # beside it (e.g. augmentation dots of a chord in spaces 2 and 3).
        multi = len(cl) >= 2
        thick_thresh = max(5, int(round(0.35 * s)))
        heavy = multi or (xr - xl + 1) >= thick_thresh
        left_dots = _repeat_dots_range(bw, xl, system.line_ys, s, direction=-1) if heavy else None
        right_dots = _repeat_dots_range(bw, xr, system.line_ys, s, direction=+1) if heavy else None
        stroke_xl, stroke_xr = xl, xr
        if left_dots is not None and right_dots is not None:
            kind = "repeat_both"
            # Back-to-back repeat: the earlier line keeps dots..end of its stroke group, the new
            # line starts with its stroke group..dots. A shared middle stroke (thin-thick-thin)
            # goes to both lines, so each shows a complete repeat sign.
            if len(cl) >= 3:
                widths = [st[1] - st[0] + 1 for st in cl[1:-1]]
                shared = cl[1 + int(np.argmax(widths))]
                end_part_xr = float(shared[1])
                start_part_xl = float(shared[0])
            else:
                end_part_xr = float(cl[0][1])
                start_part_xl = float(cl[-1][0])
            xl = min(xl, left_dots[0])
            xr = max(xr, right_dots[1])
        elif multi:
            w_left = cl[0][1] - cl[0][0] + 1
            w_right = cl[-1][1] - cl[-1][0] + 1
            cluster_w = stroke_xr - stroke_xl + 1
            if w_right >= thick_thresh and w_right >= 1.8 * max(1, w_left) and cluster_w >= max(8, int(round(0.65 * s))):
                if left_dots is not None:
                    kind = "repeat_end"
                    xl = min(xl, left_dots[0])
                else:
                    kind = "final"
            elif w_left >= thick_thresh and w_left >= 1.8 * max(1, w_right) and cluster_w >= max(8, int(round(0.65 * s))):
                if right_dots is not None:
                    kind = "repeat_start"
                    xr = max(xr, right_dots[1])
                else:
                    kind = "double"
            elif left_dots is not None:
                kind = "repeat_end"
                xl = min(xl, left_dots[0])
            elif right_dots is not None:
                kind = "repeat_start"
                xr = max(xr, right_dots[1])
            else:
                kind = "double"
        elif left_dots is not None:
            kind = "repeat_end"  # one heavy stroke with dots on its left
            xl = min(xl, left_dots[0])
        elif right_dots is not None:
            kind = "repeat_start"  # one heavy stroke with dots on its right
            xr = max(xr, right_dots[1])
        else:
            # Single merged stroke near right end might be a thin+thick final where thin+gap merged
            if is_end and (xr - xl + 1) >= max(8, int(round(0.65 * s))):
                kind = "final"

        barlines.append(
            Barline(
                orig_page=page.page_number,
                orig_system=system.orig_system,
                x=float(xc),
                x_left=float(xl),
                x_right=float(xr),
                y0=float(y0_f),
                y4=float(y4_f),
                kind=kind,
                is_system_start=is_start,
                is_system_end=is_end,
                end_part_x_right=end_part_xr,
                start_part_x_left=start_part_xl,
            )
        )

    # Ensure every system has a system-end barline at staff_x1
    if not any(b.is_system_end for b in barlines):
        barlines.append(
            Barline(
                orig_page=page.page_number,
                orig_system=system.orig_system,
                x=float(system.staff_x1),
                x_left=float(system.staff_x1),
                x_right=float(system.staff_x1),
                y0=float(y0_f),
                y4=float(y4_f),
                kind="single",
                is_system_end=True,
            )
        )

    barlines.sort(key=lambda b: b.x)
    return barlines


def detect_printed_system_bar_number(
    page: PageImage,
    system: System,
    cfg: Config = Config(),
) -> tuple[int | None, float, BBox | None]:
    """Read printed bar number above top staff line near staff_x0."""
    s = system.staff_space
    h, w = page.gray.shape
    x0 = max(0, int(round(system.staff_x0 - 0.8 * s)))
    x1 = min(w, int(round(system.staff_x0 + 2.8 * s)))
    y0 = max(0, int(round(system.line_ys[0] - 3.6 * s)))
    # Extend slightly into top staff line so connected-component filter can reject staff/clef strokes
    y1 = min(h, int(round(system.line_ys[0] + 0.35 * s)))
    staff_top_rel = int(round(system.line_ys[0])) - y0

    crop = page.gray[y0:y1, x0:x1]
    val, conf, rel_bbox = read_number_from_crop(
        crop,
        staff_space=s,
        min_digit_h_s=0.38,
        max_digit_h_s=1.45,
        font_styles=("tiro", "tibo", "tiit"),
        min_score=0.73,
        min_margin=0.06,
        filter_staff_connected_y=staff_top_rel,
    )
    if val is None or rel_bbox is None:
        return (None, 0.0, None)
    abs_bbox = BBox(
        x0 + rel_bbox.x0,
        y0 + rel_bbox.y0,
        x0 + rel_bbox.x1,
        y0 + rel_bbox.y1,
    )
    # Some layouts set the number further left or right: a leading or trailing digit can fall
    # outside the window ("129" read as "29", "131" as "13"). Re-read with a wider window; keep
    # the longer number only if it extends this one on that side and shares its baseline.
    xw = max(0, int(round(system.staff_x0 - 4.0 * s)))
    xr = min(w, int(round(system.staff_x0 + 4.6 * s)))
    if xr > x1:
        val_r, conf_r, bb_r = read_number_from_crop(
            page.gray[y0:y1, x0:xr],
            staff_space=s,
            min_digit_h_s=0.38,
            max_digit_h_s=1.45,
            font_styles=("tiro", "tibo", "tiit"),
            min_score=0.73,
            min_margin=0.06,
            filter_staff_connected_y=staff_top_rel,
        )
        if (
            val_r is not None
            and bb_r is not None
            and len(str(val_r)) > len(str(val))
            and str(val_r).startswith(str(val))
            and abs((x0 + bb_r.x0) - abs_bbox.x0) <= max(2.0, 0.25 * s)
            and abs((y0 + bb_r.y1) - abs_bbox.y1) <= max(2.0, 0.25 * s)
        ):
            val, conf = val_r, conf_r
            abs_bbox = BBox(x0 + bb_r.x0, y0 + bb_r.y0, x0 + bb_r.x1, y0 + bb_r.y1)
    if xw < x0:
        val_w, conf_w, bb_w = read_number_from_crop(
            page.gray[y0:y1, xw:x1],
            staff_space=s,
            min_digit_h_s=0.38,
            max_digit_h_s=1.45,
            font_styles=("tiro", "tibo", "tiit"),
            min_score=0.73,
            min_margin=0.06,
            filter_staff_connected_y=staff_top_rel,
        )
        if (
            val_w is not None
            and bb_w is not None
            and len(str(val_w)) > len(str(val))
            and str(val_w).endswith(str(val))
            and abs((xw + bb_w.x1) - abs_bbox.x1) <= max(2.0, 0.25 * s)
            and abs((y0 + bb_w.y1) - abs_bbox.y1) <= max(2.0, 0.25 * s)
        ):
            val, conf = val_w, conf_w
            abs_bbox = BBox(xw + bb_w.x0, y0 + bb_w.y0, xw + bb_w.x1, y0 + bb_w.y1)
    return (val, conf, abs_bbox)


def detect_printed_bar_number_presence(
    page: PageImage,
    system: System,
    owner_map: np.ndarray | None = None,
    local_idx: int | None = None,
) -> tuple[bool, BBox | None]:
    """Check whether an intact printed bar number is visually present above top-left staff start.

    Unlike `detect_printed_system_bar_number` (which requires strict template OCR confidence
    for bar-count anchor verification), this checks visually for 1-3 digit-sized dark glyphs
    owned by `system` in the bar-number zone so every line ends up with exactly one bar number.
    """
    if system.printed_bar_number_bbox is not None:
        return (True, system.printed_bar_number_bbox)

    s = system.staff_space
    h, w = page.gray.shape
    x0 = max(0, int(round(system.staff_x0 - 1.0 * s)))
    x1 = min(w, int(round(system.staff_x0 + 2.8 * s)))
    y0 = max(0, int(round(system.line_ys[0] - 3.6 * s)))
    y1 = min(h, int(round(system.line_ys[0] + 0.35 * s)))
    if x1 <= x0 + 2 or y1 <= y0 + 4:
        return (False, None)

    crop = page.gray[y0:y1, x0:x1]
    bw = (crop < 215).astype(np.uint8) * 255
    if owner_map is not None and local_idx is not None:
        own_sub = owner_map[y0:y1, x0:x1]
        bw[own_sub != local_idx] = 0

    staff_top_rel = int(round(system.line_ys[0])) - y0
    clear_bot_rel = staff_top_rel - max(2, int(round(0.35 * s)))
    min_h = max(4.0, 0.38 * s)
    max_h = max(min_h + 3.0, 1.55 * s)
    min_w = max(2.0, 0.12 * s)
    max_w = max(6.0, 1.25 * s)
    min_area = max(4, int(round(0.06 * s * s)))

    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    cands: list[tuple[int, int, int, int]] = []
    for lbl in range(1, n_lbl):
        cx, cy, cw, ch, area = [int(v) for v in stats[lbl]]
        if (cy + ch) > clear_bot_rel:
            continue
        if not (min_h <= ch <= max_h and min_w <= cw <= max_w and area >= min_area):
            continue
        cands.append((cx, cy, cw, ch))

    if not cands:
        return (False, None)

    cands.sort(key=lambda c: c[0])
    clusters: list[list[tuple[int, int, int, int]]] = []
    for c in cands:
        placed = False
        for cl in clusters:
            last = cl[-1]
            same_y = abs((c[1] + c[3]) - (last[1] + last[3])) <= 0.40 * s
            close_x = -0.25 * s <= (c[0] - (last[0] + last[2])) <= 0.85 * s
            if same_y and close_x:
                cl.append(c)
                placed = True
                break
        if not placed:
            clusters.append([c])

    best_bbox: BBox | None = None
    best_dist = 1e9
    for cl in clusters:
        if not (1 <= len(cl) <= 4):
            continue
        if len(cl) > 1:
            hs = [c[3] for c in cl]
            if min(hs) / float(max(1, max(hs))) < 0.60:
                continue
        else:
            # Reject isolated tiny punctuation/accent ticks
            if cl[0][2] < 0.18 * s and cl[0][3] < 0.50 * s:
                continue
        gx0 = min(c[0] for c in cl)
        gy0 = min(c[1] for c in cl)
        gx1 = max(c[0] + c[2] for c in cl)
        gy1 = max(c[1] + c[3] for c in cl)
        if (gx1 - gx0) > 3.2 * s or (gy1 - gy0) > 1.65 * s:
            continue
        abs_x0 = float(x0 + gx0)
        if abs_x0 > system.staff_x0 + 1.5 * s:
            continue
        abs_y0 = float(y0 + gy0)
        abs_x1 = float(x0 + gx1)
        abs_y1 = float(y0 + gy1)
        dist = abs(abs_x0 - system.staff_x0) + 0.3 * abs((system.line_ys[0] - abs_y1) - 2.3 * s)
        if dist < best_dist:
            best_dist = dist
            best_bbox = BBox(abs_x0, abs_y0, abs_x1, abs_y1)

    if best_bbox is None:
        return (False, None)
    return (True, best_bbox)


def _detect_movement_heading_above(
    page: PageImage,
    system: System,
    prev_system: System | None,
) -> bool:
    """Detect whether a system has a large whitespace gap + movement title above it."""
    s = system.staff_space
    gap = system.line_ys[0] - (prev_system.line_ys[4] if prev_system else 0.0)
    if prev_system is None:
        if system.line_ys[0] > 0.18 * page.height:
            return True
    else:
        if gap > 10.2 * s:
            return True
    return False


def _detect_movement_title_above(
    page: PageImage,
    system: System,
    prev_system: System | None,
) -> bool:
    """Detect an isolated centered movement title above a system (without fixed keywords)."""
    s = system.staff_space
    y_lo = (
        int(round(prev_system.line_ys[4] + 2.4 * s))
        if prev_system is not None
        else int(round(max(0.03 * page.height, 2.0 * s)))
    )
    y_hi = int(round(system.line_ys[0] - 2.4 * s))
    if y_hi - y_lo < max(8, int(round(1.8 * s))):
        return False

    x_lo = max(0, int(round(system.staff_x0)))
    x_hi = min(page.width, int(round(system.staff_x1)))
    staff_w = float(x_hi - x_lo)
    if staff_w < 10.0 * s:
        return False

    crop_gray = page.gray[y_lo:y_hi, x_lo:x_hi]
    if crop_gray.size == 0:
        return False
    bw = (crop_gray < 200).astype(np.uint8) * 255

    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    min_h = 1.15 * s
    max_h = 3.8 * s
    min_w = max(1.5, 0.08 * s)
    max_w = 2.8 * s
    min_area = max(5, int(round(0.06 * s * s)))

    glyphs: list[tuple[int, int, int, int]] = []
    for lbl in range(1, n_cc):
        gx, gy, gw, gh, area = [int(v) for v in stats[lbl]]
        if min_h <= gh <= max_h and min_w <= gw <= max_w and area >= min_area:
            glyphs.append((gx, gy, gw, gh))
    if len(glyphs) < 2:
        return False

    glyphs.sort(key=lambda c: c[0])
    clusters: list[list[tuple[int, int, int, int]]] = []
    for g in glyphs:
        placed = False
        for cl in clusters:
            last = cl[-1]
            same_base = abs((g[1] + g[3]) - (last[1] + last[3])) <= 0.35 * s
            sim_h = (min(g[3], last[3]) / float(max(1, max(g[3], last[3])))) >= 0.62
            h_gap = g[0] - (last[0] + last[2])
            if same_base and sim_h and (-0.25 * s <= h_gap <= 1.6 * s):
                cl.append(g)
                placed = True
                break
        if not placed:
            clusters.append([g])

    ch_bw, cw_bw = bw.shape
    min_tall_h = max(3, int(round(0.60 * s)))
    req_h_iso = int(round(4.0 * s))
    req_v_iso = max(3, int(round(0.65 * s)))

    for cl in clusters:
        if len(cl) < 2:
            continue
        gx0 = min(c[0] for c in cl)
        gy0 = min(c[1] for c in cl)
        gx1 = max(c[0] + c[2] for c in cl)
        gy1 = max(c[1] + c[3] for c in cl)
        cl_w = gx1 - gx0
        if cl_w > 0.48 * staff_w:
            continue
        cl_cx = 0.5 * (gx0 + gx1)
        if abs(cl_cx - 0.5 * staff_w) > 0.10 * staff_w:
            continue

        # Horizontal isolation: at least 4.0*s on BOTH left & right has zero tall ink (>= 0.6s)
        by0 = max(0, int(round(gy0 - 0.2 * s)))
        by1 = min(ch_bw, int(round(gy1 + 0.2 * s)))
        l_x1 = gx0
        l_x0 = max(0, l_x1 - req_h_iso)
        r_x0 = gx1
        r_x1 = min(cw_bw, r_x0 + req_h_iso)
        if (l_x1 - l_x0) < req_h_iso or (r_x1 - r_x0) < req_h_iso:
            continue
        left_band = bw[by0:by1, l_x0:l_x1]
        right_band = bw[by0:by1, r_x0:r_x1]
        if int((left_band > 0).sum(axis=0).max(initial=0)) >= min_tall_h:
            continue
        if int((right_band > 0).sum(axis=0).max(initial=0)) >= min_tall_h:
            continue

        # Vertical isolation: >= 0.65*s of clean rows (< 3 dark pixels in [gx0..gx1]) below and above
        if ch_bw - gy1 < req_v_iso:
            continue
        below_rows = (bw[gy1 : gy1 + req_v_iso, gx0:gx1] > 0).sum(axis=1)
        if int((below_rows >= 3).sum()) > 0:
            continue
        if gy0 >= req_v_iso:
            above_rows = (bw[gy0 - req_v_iso : gy0, gx0:gx1] > 0).sum(axis=1)
            if int((above_rows >= 3).sum()) > 0:
                continue

        # Exclude centered page numbers near the top of a page
        if prev_system is None and (y_lo + gy0) < 0.10 * page.height and len(cl) <= 3:
            pad_x0 = max(0, gx0 - 2)
            pad_x1 = min(crop_gray.shape[1], gx1 + 2)
            pad_y0 = max(0, gy0 - 2)
            pad_y1 = min(crop_gray.shape[0], gy1 + 2)
            pnum_val, _, _ = read_number_from_crop(
                crop_gray[pad_y0:pad_y1, pad_x0:pad_x1], staff_space=s
            )
            if pnum_val is not None:
                continue

        return True

    return False


def movement_start_candidates(
    pages: list[PageImage],
    systems: list[System],
) -> dict[int, list[str]]:
    """Systems that may start a movement, with the evidence seen for each (before meters are read).

    Evidence tags: 'first system', 'final barline before', 'new page', 'heading gap above',
    'movement title above', 'bar numbers restart'. A candidate is confirmed later by
    `confirm_movement_starts`.
    """
    if not systems:
        return {}
    page_map = {p.page_number: p for p in pages}
    cands: dict[int, list[str]] = {0: ["first system"]}
    for idx in range(1, len(systems)):
        prev_sys = systems[idx - 1]
        curr_sys = systems[idx]
        prev_ended_final = any(
            b.kind == "final" and (b.is_system_end or b.x >= prev_sys.staff_x1 - 2.5 * prev_sys.staff_space)
            for b in prev_sys.barlines
        )
        same_page = prev_sys.orig_page == curr_sys.orig_page
        same_page_prev = prev_sys if same_page else None
        has_heading_gap = _detect_movement_heading_above(
            page_map[curr_sys.orig_page], curr_sys, same_page_prev
        )
        has_title = _detect_movement_title_above(
            page_map[curr_sys.orig_page], curr_sys, same_page_prev
        )
        curr_pnum = curr_sys.printed_bar_number
        is_explicit_reset = (
            has_heading_gap
            and curr_pnum is not None
            and curr_pnum <= 12
            and prev_sys.printed_bar_number is not None
            and prev_sys.printed_bar_number > 40
        )
        if (prev_ended_final and (not same_page or has_heading_gap)) or is_explicit_reset or has_title:
            ev: list[str] = []
            if prev_ended_final:
                ev.append("final barline before")
            if not same_page:
                ev.append("new page")
            if has_heading_gap:
                ev.append("heading gap above")
            if has_title:
                ev.append("movement title above")
            if is_explicit_reset:
                ev.append(f"bar numbers restart ({prev_sys.printed_bar_number} -> {curr_pnum})")
            cands[idx] = ev
    return cands


def confirm_movement_starts(
    candidates: dict[int, list[str]],
    systems: list[System],
) -> dict[int, list[str]]:
    """Keep only movement starts with strong evidence; return {system index: reasons}.

    Rule: the first system always starts movement I. A centered movement title above a
    system starts a movement unless printed bar numbers continue monotonically across it.
    Otherwise a start needs two independent clues: a final barline before it AND
    (a heading gap above, a bar-number restart, or a time signature printed at its opening),
    or a heading gap AND a bar-number restart. A page break is never evidence by itself.
    """
    confirmed: dict[int, list[str]] = {}
    for idx, ev in sorted(candidates.items()):
        if idx == 0:
            confirmed[idx] = list(ev)
            continue
        reasons = list(ev)
        sys = systems[idx]
        if sys.opening_time_sig is not None:
            reasons.append(f"time signature {sys.opening_time_sig} at its start")
        has_final = "final barline before" in ev
        has_gap = "heading gap above" in ev
        has_title = "movement title above" in ev
        has_reset = any(r.startswith("bar numbers restart") for r in ev)
        has_meter = sys.opening_time_sig is not None

        prev_p = systems[idx - 1].printed_bar_number
        curr_p = sys.printed_bar_number
        next_p = systems[idx + 1].printed_bar_number if idx + 1 < len(systems) else None
        bar_numbers_continue = (
            prev_p is not None and curr_p is not None and curr_p > 12 and curr_p > prev_p
        ) or (
            prev_p is not None
            and curr_p is None
            and next_p is not None
            and next_p > 20
            and next_p > prev_p
        )

        if (
            (has_title and not bar_numbers_continue)
            or (has_final and (has_title or has_gap or has_reset or has_meter))
            or (has_gap and has_reset)
        ):
            confirmed[idx] = [r for r in reasons if r != "new page"] or reasons
    return confirmed


def find_movement_start_indices(
    pages: list[PageImage],
    systems: list[System],
) -> set[int]:
    """Return 0-based indices into `systems` where each movement begins.

    After symbol analysis the confirmed starts are stored on the systems
    (`starts_new_movement`); before it, the unconfirmed candidates are returned.
    """
    if not systems:
        return set()
    flagged = {i for i, s in enumerate(systems) if s.starts_new_movement}
    if flagged:
        return flagged | {0}
    return set(movement_start_candidates(pages, systems))


_TS_SOURCE_TEXT = {
    "carried": "not readable; carried over from the previous movement",
    "later-in-movement": "not readable; using the first meter read later in this movement",
    "default": "not readable and nothing to carry; assumed 4/4",
}


def _describe_movement_reading(mvt: Movement, sub: list[System], printed_frac_max: float = 0.25) -> None:
    """Fill the movement's reading facts (meter/tempo source, bar numbers) and its guesses."""
    first = sub[0]
    mvt.time_sig = first.opening_time_sig or ""
    mvt.time_sig_source = first.time_sig_source or "printed"
    mvt.start_reasons = list(first.movement_start_reasons) or (
        ["first system"] if first.global_index == 0 else []
    )
    if mvt.time_sig_source in _TS_SOURCE_TEXT:
        mvt.guesses.append(
            f"Meter {mvt.time_sig}: {_TS_SOURCE_TEXT[mvt.time_sig_source]} "
            f"(p{first.orig_page} S{first.orig_system}). Fix with 'time {mvt.label} <meter>'."
        )
    first_m = next((m for s in sub for m in s.measures), None)
    if first_m is not None:
        mvt.tempo_label = first_m.tempo_label
        mvt.tempo_source = first_m.tempo_source
        if first_m.tempo_source == "default":
            mvt.guesses.append(
                f"Tempo: no tempo word or metronome mark read at the start; default "
                f"{first_m.tempo_label} used for silence seconds. "
                f"Fix with 'tempo {mvt.label}:1 <quarter bpm>'."
            )
    mvt.lines = len(sub)
    mvt.printed_bar_number_lines = sum(
        1 for s in sub if s.trusted_printed_bar_number is not None or s.has_printed_bar_number
    )
    later_lines = max(1, len(sub) - 1)  # the first line usually has no number
    later_printed = sum(
        1 for s in sub[1:] if s.trusted_printed_bar_number is not None or s.has_printed_bar_number
    )
    frac = later_printed / float(later_lines)
    if len(sub) <= 1 or frac >= 0.75:
        mvt.bar_numbers = "printed"
    elif frac > printed_frac_max:
        mvt.bar_numbers = "partly-printed"
    else:
        mvt.bar_numbers = "counted"
    if mvt.bar_numbers != "printed":
        checked = sum(1 for s in sub if s.trusted_printed_bar_number is not None)
        mvt.guesses.append(
            f"Bar numbers {'counted from barlines' if mvt.bar_numbers == 'counted' else 'mostly counted'}: "
            f"printed numbers seen on {mvt.printed_bar_number_lines} of {len(sub)} lines, "
            f"{checked} read and matched. Numbers added in the output are counted, not printed."
        )


def _number_system(sys: System, b_cur: int, m_idx: int) -> int:
    """Assign bar numbers to one system's measures starting at b_cur; returns the next bar."""
    sys.first_bar = b_cur
    for m in sys.measures:
        m.movement_index = m_idx
        if m.bar_span == 0:
            m.bar_start = 0
            m.bar_end = 0
            continue
        m.bar_start = b_cur
        m.bar_end = b_cur + m.bar_span - 1
        b_cur = m.bar_end + 1
    sys.last_bar = max(sys.first_bar, b_cur - 1)

    non_start_bars = [b for b in sys.barlines if not b.is_system_start]
    for b in sys.barlines:
        b.movement_index = m_idx
        if b.is_system_start:
            b.cut_after_bar = max(0, sys.first_bar - 1)
    for b, m in zip(non_start_bars, sys.measures):
        b.cut_after_bar = m.bar_end
    return b_cur


def _set_rest_length(m: Measure, count: int, source: str) -> None:
    """Make `m` a multi-bar rest of `count` bars whose full length is silence for turns."""
    m.has_multibar_rest = True
    m.is_full_rest_bar = True
    m.detected_multibar_count = count
    m.bar_span = m.multibar_count = count
    m.multibar_count_source = source
    m.trailing_rest_beats = m.leading_rest_beats = float(m.beats_per_bar * count)


def _repair_rest_count(segment: list[System], d: int, backed: bool) -> tuple[str, bool] | None:
    """Absorb a bar-count gap `d` (printed minus counted) into the one rest that can explain it.

    Only when exactly one measure in the segment qualifies, in this order: an H-bar whose
    number was not read (it becomes a 1 + d bar rest), a multi-bar rest whose count stays
    >= 2 after the change, or (when bars are missing) a full-rest bar, which becomes a
    multi-bar rest of 1 + d bars. `backed` says a second printed bar number agrees.

    Returns `(description, confirmed)` or None when no single rest explains the gap. The
    gap is a confirmation (not a guess) when an H-bar's count was simply unread, or when a
    misread count is corrected and a second printed number backs the correction."""
    if d == 0:
        return None
    unread = [
        (sy, m)
        for sy in segment
        for m in sy.measures
        if m.multibar_count_source == "unread" and not m.has_multibar_rest and m.bar_span == 1
    ]
    if d > 0 and len(unread) == 1:
        sy, m = unread[0]
        _set_rest_length(m, 1 + d, "bar-numbers")
        return (
            f"the H-bar rest at p{sy.orig_page} S{sy.orig_system} (its number was not read) is a "
            f"{m.detected_multibar_count}-bar rest: the printed bar numbers show the gap",
            True,
        )
    multis = [
        (sy, m)
        for sy in segment
        for m in sy.measures
        if m.has_multibar_rest and m.bar_span > 0 and m.detected_multibar_count + d >= 2
    ]
    if len(multis) == 1:
        sy, m = multis[0]
        old = m.detected_multibar_count
        _set_rest_length(m, old + d, "bar-numbers")
        return (
            f"the rest at p{sy.orig_page} S{sy.orig_system} read as {old} bars is a "
            f"{m.detected_multibar_count}-bar rest: the printed bar numbers show the gap",
            backed,
        )
    if d > 0 and not multis and not unread:
        rests = [
            (sy, m)
            for sy in segment
            for m in sy.measures
            if m.bar_span == 1 and not m.has_multibar_rest and (m.is_full_rest_bar or m.has_whole_rest)
        ]
        if len(rests) == 1:
            sy, m = rests[0]
            _set_rest_length(m, 1 + d, "bar-numbers")
            return (
                f"the rest bar at p{sy.orig_page} S{sy.orig_system} was taken as a "
                f"{m.detected_multibar_count}-bar rest (no multi-bar rest sign or number was read)",
                False,
            )
    return None


def _note_multibar_rests(mvt: Movement, sub: list[System]) -> None:
    """Report each multi-bar rest whose length the printed bar numbers confirm, and each
    H-bar whose length nothing showed (a guess)."""
    matched = [
        f"p{sy.orig_page} S{sy.orig_system} {m.detected_multibar_count} bars ({m.bar_start}-{m.bar_end})"
        for sy in sub
        for m in sy.measures
        if m.has_multibar_rest and m.multibar_count_source == "confirmed"
    ]
    if matched:
        mvt.confirmations.append(
            "Multi-bar rest counts read and matched by the printed bar numbers: " + "; ".join(matched) + "."
        )
    for sy in sub:
        for m in sy.measures:
            if m.multibar_count_source == "unread" and not m.has_multibar_rest:
                mvt.guesses.append(
                    f"H-bar rest at p{sy.orig_page} S{sy.orig_system} (bar {m.bar_start}): its number "
                    f"was not read and no printed bar number shows its length, so it is counted as "
                    f"1 bar. Check the bar numbers after it."
                )


def _system_bar_span(sys: System) -> int:
    """Bars covered by a system's measures (multi-bar rests count fully; pickups count 0)."""
    total = 0
    for m in sys.measures:
        if m.bar_span == 0 and not m.has_multibar_rest:
            continue
        total += m.detected_multibar_count if m.has_multibar_rest else 1
    return total


def reconcile_movements_and_bar_numbers(
    pages: list[PageImage],
    systems: list[System],
) -> list[Movement]:
    """Assign movement indices and consistent bar numbers across all systems.

    Uses structural measure spans (1 + multi-bar rest counts), final barlines,
    movement heading gaps, and printed system-start bar numbers.
    """
    if not systems:
        return []

    # Step 1: Identify movement boundaries
    movement_starts = sorted(find_movement_start_indices(pages, systems))

    # Split systems into movement slices
    mvt_ranges: list[tuple[int, int]] = []
    for k, start_i in enumerate(movement_starts):
        end_i = movement_starts[k + 1] if k + 1 < len(movement_starts) else len(systems)
        mvt_ranges.append((start_i, end_i))

    from pageturner.symbols import TimeSignatureError

    movements: list[Movement] = []
    for m_idx, (s_start, s_end) in enumerate(mvt_ranges, start=1):
        sub = systems[s_start:s_end]
        sub[0].starts_new_movement = True

        label = ROMAN_NUMERALS[m_idx - 1] if m_idx - 1 < len(ROMAN_NUMERALS) else str(m_idx)
        if sub[0].opening_time_sig is None or sub[0].opening_beats_per_bar is None:
            # Only reachable when symbol analysis was skipped; analysis always fills a meter
            # (printed, fix, or a marked guess), so a missing meter is never fatal there.
            raise TimeSignatureError(
                f"Could not read opening time signature for Movement {label} "
                f"at p{sub[0].orig_page} S{sub[0].orig_system}."
            )
        b_cur = 1
        misread_notes: list[str] = []
        confirm_notes: list[str] = []
        anchor_k, anchor_bar = 0, 1  # first system after the last confirmed number, and its bar
        for k, sys in enumerate(sub):
            sys.movement_index = m_idx
            for m in sys.measures:
                m.bar_span = m.detected_multibar_count if m.has_multibar_rest else 1
                m.multibar_count = m.bar_span

            # Movement-opening anacrusis (pickup bar < 58% width of subsequent bars, confirmed by sys[1] printed bar number)
            if (
                k == 0
                and len(sys.measures) >= 3
                and not sys.measures[0].has_multibar_rest
                and len(sub) > 1
                and sub[1].printed_bar_number is not None
            ):
                med_full_w = float(np.median([mm.bbox.width for mm in sys.measures[1:]]))
                tail_bars = sum(
                    mm.detected_multibar_count if mm.has_multibar_rest else 1
                    for mm in sys.measures[1:]
                )
                if (
                    sys.measures[0].bbox.width <= 0.72 * med_full_w
                    and sub[1].printed_bar_number == tail_bars + 1
                ):
                    sys.measures[0].bar_span = 0
                    sys.measures[0].multibar_count = 0

            if sys.printed_bar_number is not None and sys.printed_bar_number != b_cur:
                # One misread printed number must not stop the run: if the NEXT printed number
                # agrees with the count, this one is the outlier (a misread) and is ignored.
                b_sim = b_cur + _system_bar_span(sys)
                next_agrees = None
                for nxt in sub[k + 1 :]:
                    if nxt.printed_bar_number is not None:
                        next_agrees = nxt.printed_bar_number == b_sim
                        break
                    b_sim += _system_bar_span(nxt)
                # Otherwise, if the next printed number agrees with THIS one, the printed
                # numbers are right and a rest count since the last confirmed number was misread.
                p_sim = sys.printed_bar_number + _system_bar_span(sys)
                printed_confirmed = False
                later_printed = False
                for nxt in sub[k + 1 :]:
                    if nxt.printed_bar_number is not None:
                        later_printed = True
                        printed_confirmed = nxt.printed_bar_number == p_sim
                        break
                    p_sim += _system_bar_span(nxt)
                # A gap that one rest explains is taken from the printed number unless a later
                # printed number contradicts it (then nothing here can be trusted: keep the count).
                repaired = None
                if not next_agrees and (printed_confirmed or not later_printed):
                    repaired = _repair_rest_count(
                        sub[anchor_k:k], sys.printed_bar_number - b_cur, backed=printed_confirmed
                    )
                if next_agrees:
                    misread_notes.append(
                        f"Printed bar number at p{sys.orig_page} S{sys.orig_system} read as "
                        f"{sys.printed_bar_number} but the count says {b_cur} and the next printed "
                        f"number agrees with the count: treated as a misread."
                    )
                elif repaired is not None:
                    b_re = anchor_bar
                    for prev in sub[anchor_k:k]:
                        b_re = _number_system(prev, b_re, m_idx)
                    what, confirmed = repaired
                    backing = (
                        " and the next printed number agree"
                        if printed_confirmed
                        else " (no later printed number to compare)"
                    )
                    if confirmed:
                        confirm_notes.append(
                            f"Printed bar number {sys.printed_bar_number} (p{sys.orig_page} "
                            f"S{sys.orig_system}){backing}; the count without it said {b_cur}: {what}."
                        )
                    else:
                        misread_notes.append(
                            f"Printed bar number {sys.printed_bar_number} (p{sys.orig_page} "
                            f"S{sys.orig_system}){backing}, but the count said {b_cur}: {what} (guess)."
                        )
                    b_cur = b_re
                else:
                    misread_notes.append(
                        f"Printed bar number at p{sys.orig_page} S{sys.orig_system} read as "
                        f"{sys.printed_bar_number} but the count says {b_cur}; not confirmed by the "
                        f"next printed number, so the count is kept. Either the number was misread "
                        f"or a barline was missed/extra before this line: check bar numbers here."
                    )
                if repaired is None:
                    sys.printed_bar_number = None
            if sys.printed_bar_number is not None:
                sys.trusted_printed_bar_number = sys.printed_bar_number
                if sys.printed_bar_number != b_cur:
                    prev_sys = sub[k - 1] if k > 0 else None
                    prev_info = (
                        f" (preceded by p{prev_sys.orig_page} S{prev_sys.orig_system} "
                        f"bars {prev_sys.first_bar}-{prev_sys.last_bar})"
                        if prev_sys is not None
                        else ""
                    )
                    raise BarCountMismatchError(
                        f"Bar-number disagreement in Movement {label} at p{sys.orig_page} S{sys.orig_system}: "
                        f"printed bar number {sys.printed_bar_number} != counted bar {b_cur}{prev_info}."
                    )

            if sys.printed_bar_number is not None:
                # Every rest count read since the last printed number now matches the printed
                # numbers on both sides of it: confirmed.
                for prev in sub[anchor_k:k]:
                    for pm in prev.measures:
                        if pm.has_multibar_rest and pm.multibar_count_source == "read":
                            pm.multibar_count_source = "confirmed"
                anchor_k, anchor_bar = k, b_cur
            b_cur = _number_system(sys, b_cur, m_idx)

        # Finalize key-change and section-end flags now that movement boundaries are exact
        for k, sys in enumerate(sub):
            if not sys.measures:
                continue
            if k == 0:
                sys.measures[0].has_tempo_change_start = False
            if k + 1 < len(sub) and sub[k + 1].opening_key != sys.opening_key:
                last_m = sys.measures[-1]
                last_m.has_key_change_after = True
                last_m.is_section_end = True
            if k == len(sub) - 1:
                sys.measures[-1].is_section_end = True
            for m_i, m in enumerate(sys.measures):
                next_m = (
                    sys.measures[m_i + 1]
                    if m_i + 1 < len(sys.measures)
                    else (sub[k + 1].measures[0] if (k + 1 < len(sub) and sub[k + 1].measures) else None)
                )
                if next_m is not None and next_m.has_tempo_change_start:
                    m.is_section_end = True
                if m.ends_with_kind in ("double", "repeat_end", "final") or m.has_key_change_after:
                    m.is_section_end = True

        movements.append(
            Movement(
                index=m_idx,
                label=label,
                name=f"Movement {label}",
                start_page=sub[0].orig_page,
                start_system=sub[0].orig_system,
                end_page=sub[-1].orig_page,
                end_system=sub[-1].orig_system,
                bar_count=sub[-1].last_bar,
            )
        )
        _describe_movement_reading(movements[-1], sub)
        movements[-1].guesses.extend(misread_notes)
        movements[-1].confirmations.extend(confirm_notes)
        _note_multibar_rests(movements[-1], sub)

    return movements
