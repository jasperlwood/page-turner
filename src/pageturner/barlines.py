"""Step 2: Barline detection, digit reading, movement tracking, and bar numbering."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import cv2
import numpy as np
import pymupdf

from pageturner.config import Config
from pageturner.models import Barline, BBox, Measure, Movement, PageImage, System
from pageturner.staffs import binarize_gray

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


def match_digit_component(
    comp_bw: np.ndarray,
    font_styles: tuple[str, ...] = ("tiit", "tiro", "tibo"),
) -> tuple[str, float]:
    """Match a single binary digit crop against serif/italic digit templates."""
    ch, cw = comp_bw.shape
    if ch < 5 or cw < 2:
        return ("?", 0.0)
    aspect = cw / float(ch)
    if aspect > 1.25 or aspect < 0.18:
        return ("?", 0.0)

    best_digit = "?"
    best_score = -1.0
    th, tw = 24, max(8, min(24, int(round(24 * aspect))))
    resized = cv2.resize(comp_bw, (tw, th), interpolation=cv2.INTER_LINEAR)
    cand_pad = np.zeros((th + 6, tw + 6), dtype=np.float32)
    cand_pad[3 : 3 + th, 3 : 3 + tw] = resized.astype(np.float32) / 255.0
    cand_blur = cv2.GaussianBlur(cand_pad, (3, 3), 0.7)

    for style in font_styles:
        tmpls = _build_digit_templates(style)
        for d, tmpl in tmpls.items():
            t_aspect = tmpl.shape[1] / float(max(1, tmpl.shape[0]))
            if abs(t_aspect - aspect) > 0.50:
                continue
            t_res = cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA)
            t_blur = cv2.GaussianBlur(t_res.astype(np.float32) / 255.0, (3, 3), 0.7)
            res = cv2.matchTemplate(cand_blur, t_blur, cv2.TM_CCOEFF_NORMED)
            score = float(np.max(res)) - 0.12 * abs(t_aspect - aspect)
            if score > best_score:
                best_score = score
                best_digit = d
    return (best_digit, best_score)


def read_number_from_crop(
    crop_gray: np.ndarray,
    staff_space: float,
    min_digit_h_s: float = 0.38,
    max_digit_h_s: float = 1.95,
    font_styles: tuple[str, ...] = ("tiit", "tiro", "tibo"),
    min_score: float = 0.45,
    filter_staff_connected_y: int | None = None,
) -> tuple[int | None, float, BBox | None]:
    """Read an integer (1-3 digits) from a clean grayscale crop."""
    if crop_gray.size == 0:
        return (None, 0.0, None)
    _, bw = cv2.threshold(crop_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)

    min_h = max(5.0, min_digit_h_s * staff_space)
    max_h = max(min_h + 4.0, max_digit_h_s * staff_space)
    max_w = max(8.0, 1.55 * staff_space)

    comps: list[tuple[int, int, int, int]] = []
    for lbl in range(1, num_labels):
        x, y, w, h, area = [int(v) for v in stats[lbl]]
        if filter_staff_connected_y is not None:
            # Exclude components connected down into the top staff line (e.g. treble clef top curl)
            if y + h >= filter_staff_connected_y - max(2, int(round(0.15 * staff_space))):
                continue
        if h < min_h or h > max_h or w < 2 or w > max_w:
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
            same_y = abs((c[1] + c[3]) - (last[1] + last[3])) <= 0.45 * staff_space
            close_x = 0 <= (c[0] - (last[0] + last[2])) <= 0.75 * staff_space
            if same_y and close_x:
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
        digits: list[str] = []
        scores: list[float] = []
        for x, y, w, h in g:
            sub = bw[y : y + h, x : x + w]
            d, sc = match_digit_component(sub, font_styles=font_styles)
            if d == "?" or sc < min_score:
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
    x_col: int,
    y0: int,
    y4: int,
    s: float,
) -> bool:
    """Return True if a round notehead blob touches the vertical stroke."""
    h, w = bw.shape
    r_x = max(3, int(round(0.95 * s)))
    # Check small horizontal bands inside [y0 - 0.5s, y4 + 0.5s] on left or right
    band_top = max(0, y0 - int(round(0.4 * s)))
    band_bot = min(h, y4 + int(round(0.4 * s)))
    # Measure peak horizontal overhang thickness immediately touching x_col
    left_slice = bw[band_top:band_bot, max(0, x_col - r_x) : x_col]
    right_slice = bw[band_top:band_bot, x_col + 1 : min(w, x_col + 1 + r_x)]
    for sl in (left_slice, right_slice):
        if sl.shape[1] < 2:
            continue
        # Remove horizontal staff lines roughly by requiring >= 0.45*s vertical thickness
        col_ink = (sl > 0).sum(axis=1)
        # Notehead creates a contiguous vertical run of wide ink (>= 0.4*s tall, >= 0.55*s wide)
        wide_rows = (col_ink >= max(2, int(round(0.50 * sl.shape[1])))).astype(np.uint8)
        run = 0
        max_run = 0
        for v in wide_rows:
            run = run + 1 if v else 0
            if run > max_run:
                max_run = run
        if max_run >= max(3, int(round(0.48 * s))):
            # Confirm it isn't just a repeat dot pair or horizontal beam at top/bottom edge
            # Noteheads are filled or oval around ~0.6-1.0s tall
            if max_run <= max(4, int(round(1.35 * s))):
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


def _has_repeat_dots(
    bw: np.ndarray,
    x_ref: int,
    line_ys: tuple[float, float, float, float, float],
    s: float,
    direction: int,
) -> bool:
    """Check for two repeat dots in spaces 2 and 3 to left (-1) or right (+1)."""
    h, w = bw.shape
    dx1 = int(round(0.35 * s))
    dx2 = int(round(1.05 * s))
    if direction < 0:
        xa, xb = max(0, x_ref - dx2), max(0, x_ref - dx1)
    else:
        xa, xb = min(w, x_ref + dx1), min(w, x_ref + dx2)
    if xb <= xa:
        return False

    space2_y = 0.5 * (line_ys[1] + line_ys[2])
    space3_y = 0.5 * (line_ys[2] + line_ys[3])
    tol = max(1, int(round(0.28 * s)))
    dot_hits = 0
    for sy in (space2_y, space3_y):
        ya = max(0, int(round(sy)) - tol)
        yb = min(h, int(round(sy)) + tol + 1)
        patch = bw[ya:yb, xa:xb]
        if patch.size > 0 and (patch > 0).sum() >= max(2, int(round(0.06 * s * s))):
            dot_hits += 1
    return dot_hits == 2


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
    valid_strokes: list[tuple[int, int]] = []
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
            if not _vertical_overhang_clear(bw, xc, y0_c, y4_c, s):
                continue
            if _has_notehead_attached(bw, xc, y0_c, y4_c, s):
                continue
        valid_strokes.append((xl, xr))

    # Cluster strokes within barline_cluster_dist_s into barlines
    clusters: list[list[tuple[int, int]]] = []
    max_dist = max(3.0, cfg.barline_cluster_dist_s * s)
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
        if len(cl) >= 2:
            w_left = cl[0][1] - cl[0][0] + 1
            w_right = cl[-1][1] - cl[-1][0] + 1
            cluster_w = xr - xl + 1
            thick_thresh = max(5, int(round(0.35 * s)))
            if w_right >= thick_thresh and w_right >= 1.8 * max(1, w_left) and cluster_w >= max(8, int(round(0.65 * s))):
                if _has_repeat_dots(bw, xl, system.line_ys, s, direction=-1):
                    kind = "repeat_end"
                else:
                    kind = "final"
            elif w_left >= thick_thresh and w_left >= 1.8 * max(1, w_right) and cluster_w >= max(8, int(round(0.65 * s))):
                if _has_repeat_dots(bw, xr, system.line_ys, s, direction=+1):
                    kind = "repeat_start"
                else:
                    kind = "double"
            else:
                kind = "double"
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
        font_styles=("tiit", "tiro"),
        min_score=cfg.ncc_digit_min_score,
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
    return (val, conf, abs_bbox)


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

    page_map = {p.page_number: p for p in pages}

    # Step 1: Identify movement boundaries
    movement_starts: list[int] = [0]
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
        curr_pnum = curr_sys.printed_bar_number
        is_explicit_reset = (
            has_heading_gap
            and curr_pnum is not None
            and curr_pnum <= 12
            and prev_sys.printed_bar_number is not None
            and prev_sys.printed_bar_number > 40
        )
        if (prev_ended_final and (not same_page or has_heading_gap)) or is_explicit_reset:
            movement_starts.append(idx)

    # Split systems into movement slices
    mvt_ranges: list[tuple[int, int]] = []
    for k, start_i in enumerate(movement_starts):
        end_i = movement_starts[k + 1] if k + 1 < len(movement_starts) else len(systems)
        mvt_ranges.append((start_i, end_i))

    movements: list[Movement] = []
    for m_idx, (s_start, s_end) in enumerate(mvt_ranges, start=1):
        sub = systems[s_start:s_end]
        sub[0].starts_new_movement = True

        sys_bar_counts = [max(1, sum(m.bar_span for m in sys.measures)) for sys in sub]
        min_sys_spans = [
            max(
                1,
                sum(m.detected_multibar_count for m in sys.measures if m.has_multibar_rest)
                + (1 if any(not m.has_multibar_rest for m in sys.measures) else 0),
            )
            for sys in sub
        ]

        # Build a trusted monotonic anchor chain of printed bar numbers via DP:
        # filter out OCR outliers (e.g. a lone 127 between 321 and 335, or 136 between 127 and 144).
        n_sub = len(sub)
        raw_pnums = [s.printed_bar_number for s in sub]
        # Candidate anchors: (sys_idx, val) where val > 1 and compatible with cumulative bar count
        anchors: dict[int, int] = {0: 1}
        # Rough prefix sums for plausibility bounding
        raw_cum = [1]
        for bc in sys_bar_counts[:-1]:
            raw_cum.append(raw_cum[-1] + bc)

        valid_pts: list[tuple[int, int]] = [(0, 1)]
        for k in range(1, n_sub):
            pv = raw_pnums[k]
            if pv is None or pv <= 1:
                continue
            # Plausibility: printed bar number cannot be vastly smaller than min_sys_spans or > raw_cum[k]*1.8 + 40
            if pv < max(2, k * 2) or pv > int(raw_cum[k] * 1.8) + 40:
                continue
            valid_pts.append((k, pv))

        # Longest weighted chain of valid_pts where step delta matches bar count sum closely
        if len(valid_pts) > 1:
            dp_score = [1.0] * len(valid_pts)
            dp_prev = [-1] * len(valid_pts)
            for j in range(1, len(valid_pts)):
                kj, vj = valid_pts[j]
                for i in range(j):
                    ki, vi = valid_pts[i]
                    if vj <= vi:
                        continue
                    est_span = sum(sys_bar_counts[ki:kj])
                    min_possible = sum(min_sys_spans[ki:kj])
                    if (vj - vi) < min_possible:
                        continue
                    half_floor = sum(
                        max(1, len(sub[x].measures) // 2) for x in range(ki, kj)
                    )
                    if (vj - vi) < half_floor:
                        continue
                    diff = abs((vj - vi) - est_span)
                    if diff <= max(10, 4 * (kj - ki)):
                        # Strongly prefer chains that agree closely with structural bar counts
                        cand = dp_score[i] + 2.0 - 0.20 * diff
                        if cand > dp_score[j]:
                            dp_score[j] = cand
                            dp_prev[j] = i
            best_end = int(np.argmax(dp_score))
            cur_p = best_end
            while cur_p != -1:
                ak, av = valid_pts[cur_p]
                anchors[ak] = av
                cur_p = dp_prev[cur_p]

        # Interpolate/accumulate bar starts cleanly between trusted anchors
        # distributing any anchor delta proportionally across intermediate systems
        # so no single system overflows or overlaps its successor.
        cum_starts = [1] * n_sub
        sorted_ak = sorted(anchors.keys())
        for idx_a, ak in enumerate(sorted_ak):
            cum_starts[ak] = anchors[ak]
            next_ak = sorted_ak[idx_a + 1] if idx_a + 1 < len(sorted_ak) else n_sub
            if next_ak < n_sub:
                target_span = anchors[next_ak] - anchors[ak]
                adj_spans = list(sys_bar_counts[ak:next_ak])
                while sum(adj_spans) > target_span:
                    reducible = [
                        r for r in range(len(adj_spans))
                        if adj_spans[r] > min_sys_spans[ak + r]
                    ]
                    if not reducible:
                        break
                    best_r = max(
                        reducible,
                        key=lambda r: (
                            adj_spans[r] - min_sys_spans[ak + r],
                            sum(1 for m in sub[ak + r].measures if not m.has_multibar_rest),
                        ),
                    )
                    adj_spans[best_r] -= 1
                while sum(adj_spans) < target_span:
                    best_r = max(
                        range(len(adj_spans)),
                        key=lambda r: (
                            max(
                                (m.bbox.width for m in sub[ak + r].measures if not m.has_multibar_rest),
                                default=0.0,
                            ),
                            len(sub[ak + r].measures),
                        ),
                    )
                    adj_spans[best_r] += 1
                for r in range(len(adj_spans) - 1):
                    cum_starts[ak + r + 1] = cum_starts[ak + r] + adj_spans[r]
                cum_starts[next_ak] = anchors[next_ak]
            else:
                for k in range(ak, n_sub - 1):
                    cum_starts[k + 1] = cum_starts[k] + sys_bar_counts[k]

        # Record trusted printed bar-number anchors accepted from monotonic chain
        for ak, av in anchors.items():
            if ak > 0 and sub[ak].printed_bar_number == av:
                sub[ak].trusted_printed_bar_number = av

        # Enforce strictly increasing cum_starts so no system overlaps the next
        for k in range(n_sub - 1):
            if cum_starts[k + 1] <= cum_starts[k]:
                cum_starts[k + 1] = cum_starts[k] + min_sys_spans[k]

        for k, sys in enumerate(sub):
            sys.movement_index = m_idx
            b_cur = cum_starts[k]
            sys.first_bar = b_cur
            target_end = (cum_starts[k + 1] - 1) if k + 1 < len(sub) else None
            if target_end is not None and target_end >= b_cur:
                actual_total = target_end - b_cur + 1
                cur_total = sum(m.bar_span for m in sys.measures)
                if actual_total != cur_total and len(sys.measures) > 0:
                    delta = actual_total - cur_total
                    if actual_total > cur_total:
                        non_mb = [m for m in sys.measures if not m.has_multibar_rest]
                        cands = [
                            m
                            for m in non_mb
                            if m.has_whole_rest or m.is_cue_rest or m.has_trailing_rest
                        ]
                        pool = cands if cands else (non_mb if non_mb else sys.measures)
                        target_m = max(pool, key=lambda x: x.bbox.width)
                        target_m.bar_span += delta
                    elif actual_total < cur_total and len(sys.measures) >= 2:
                        # Merge narrowest non-multibar interior bar split when an extra stem/split occurred
                        while sum(m.bar_span for m in sys.measures) > actual_total and len(sys.measures) >= 2:
                            mergeable = [
                                idx_m for idx_m, mm in enumerate(sys.measures) if not mm.has_multibar_rest
                            ]
                            if not mergeable:
                                break
                            narrow_i = min(mergeable, key=lambda idx_m: sys.measures[idx_m].bbox.width)
                            if narrow_i + 1 < len(sys.measures) and not sys.measures[narrow_i + 1].has_multibar_rest:
                                nxt = sys.measures[narrow_i + 1]
                                cur_m = sys.measures[narrow_i]
                                sys.measures[narrow_i + 1] = Measure(
                                    orig_page=cur_m.orig_page,
                                    orig_system=cur_m.orig_system,
                                    movement_index=m_idx,
                                    bar_start=0,
                                    bar_end=0,
                                    bar_span=1,
                                    bbox=BBox(cur_m.left_barline_x, cur_m.bbox.y0, nxt.right_barline_x, cur_m.bbox.y1),
                                    left_barline_x=cur_m.left_barline_x,
                                    right_barline_x=nxt.right_barline_x,
                                    has_whole_rest=nxt.has_whole_rest,
                                    has_half_rest=nxt.has_half_rest,
                                    has_trailing_rest=nxt.has_trailing_rest,
                                    is_cue_rest=nxt.is_cue_rest,
                                    has_held_note=nxt.has_held_note,
                                    has_fermata=nxt.has_fermata,
                                    is_busy_running=nxt.is_busy_running,
                                    inside_repeat=nxt.inside_repeat,
                                    ends_with_kind=nxt.ends_with_kind,
                                    clef_after=nxt.clef_after,
                                    key_after=nxt.key_after,
                                )
                                sys.measures.pop(narrow_i)
                            elif narrow_i > 0 and not sys.measures[narrow_i - 1].has_multibar_rest:
                                prev_m = sys.measures[narrow_i - 1]
                                cur_m = sys.measures[narrow_i]
                                sys.measures[narrow_i - 1] = Measure(
                                    orig_page=prev_m.orig_page,
                                    orig_system=prev_m.orig_system,
                                    movement_index=m_idx,
                                    bar_start=0,
                                    bar_end=0,
                                    bar_span=1,
                                    bbox=BBox(prev_m.left_barline_x, prev_m.bbox.y0, cur_m.right_barline_x, prev_m.bbox.y1),
                                    left_barline_x=prev_m.left_barline_x,
                                    right_barline_x=cur_m.right_barline_x,
                                    has_whole_rest=cur_m.has_whole_rest,
                                    has_half_rest=cur_m.has_half_rest,
                                    has_trailing_rest=cur_m.has_trailing_rest,
                                    is_cue_rest=cur_m.is_cue_rest,
                                    has_held_note=cur_m.has_held_note,
                                    has_fermata=cur_m.has_fermata,
                                    is_busy_running=cur_m.is_busy_running,
                                    inside_repeat=cur_m.inside_repeat,
                                    ends_with_kind=cur_m.ends_with_kind,
                                    clef_after=cur_m.clef_after,
                                    key_after=cur_m.key_after,
                                )
                                sys.measures.pop(narrow_i)
                            else:
                                break
                        kept_xs = {round(m.right_barline_x, 2) for m in sys.measures}
                        sys.barlines = [
                            b for b in sys.barlines if b.is_system_start or round(b.x, 2) in kept_xs
                        ]

            for m_i, m in enumerate(sys.measures):
                m.movement_index = m_idx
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

        label = ROMAN_NUMERALS[m_idx - 1] if m_idx - 1 < len(ROMAN_NUMERALS) else str(m_idx)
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

    return movements
