"""Step 1b: Resolution-independent staff line, system, and title page detection."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import median_filter

from pageturner.config import Config
from pageturner.models import PageImage, System
from pageturner.ownership import PageOwnership, compute_page_staff_ownership


def binarize_gray(gray: np.ndarray) -> np.ndarray:
    """Return binary foreground ink mask (255 = ink, 0 = background)."""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw


def erase_staff_lines(
    bw_crop: np.ndarray,
    line_ys_rel: tuple[float, ...],
    s: float,
    *,
    fit_line_thickness: bool = True,
) -> np.ndarray:
    """Remove horizontal staff lines while preserving symbols crossing them.

    `fit_line_thickness`: widen each line's band over neighbouring rows that are (nearly)
    full-width ink, so a line thicker than the nominal band leaves no sliver joining symbols on
    it (bold engraving, heavy scans). Only for crops several staff spaces wide: in a narrow crop
    a vertical stroke (a barline) fills every row and would be cut."""
    out = bw_crop.copy()
    h, w = out.shape
    if h == 0 or w == 0:
        return out
    probe = max(1, int(round(0.14 * s)))
    half_t = max(1, int(round(0.08 * s)))
    row_cov = (bw_crop > 0).mean(axis=1)
    reach = half_t + 2 if (fit_line_thickness and w >= 2.5 * s) else 0
    for ly in line_ys_rel:
        yc = int(round(ly))
        if yc < 0 or yc >= h:
            continue
        y_top = max(0, yc - half_t)
        y_bot = min(h, yc + half_t + 1)
        r = y_top - 1
        while r >= max(0, yc - reach) and r < h and row_cov[r] >= 0.6:
            y_top = r
            r -= 1
        r = y_bot
        while r < min(h, yc + reach + 1) and row_cov[r] >= 0.6:
            y_bot = r + 1
            r += 1
        y_above = max(0, y_top - probe)
        y_below = min(h - 1, y_bot + probe - 1)
        # Only erase column pixels on the staff line where ink does NOT continue above and below
        above_ink = (bw_crop[y_above:y_top, :] > 0).any(axis=0) if y_top > y_above else np.zeros(w, dtype=bool)
        below_ink = (bw_crop[y_bot : y_below + 1, :] > 0).any(axis=0) if y_below >= y_bot else np.zeros(w, dtype=bool)
        # Erase pixels not anchored both/either strongly above & below
        erase_cols = ~(above_ink | below_ink)
        out[y_top:y_bot, erase_cols] = 0
    return out


def refine_local_line_ys(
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


def _find_horizontal_line_peaks(
    bw: np.ndarray,
    cfg: Config,
) -> list[tuple[float, float]]:
    """Find candidate horizontal staff-line y-centroids and strengths."""
    h, w = bw.shape
    ink = (bw > 0).astype(np.float32)
    row_dark = ink.sum(axis=1)

    med_win = max(9, int(round(0.008 * h)) | 1)
    bg = median_filter(row_dark, size=med_win)
    sharp = row_dark - bg

    min_sharp = 0.11 * w
    min_total = 0.14 * w
    cand = np.where((sharp > min_sharp) & (row_dark > min_total))[0]
    if len(cand) == 0:
        return []

    max_merge = max(2, int(round(0.0015 * h)))
    peaks: list[tuple[float, float]] = []
    grp = [int(cand[0])]
    for y in cand[1:]:
        if int(y) - grp[-1] <= max_merge:
            grp.append(int(y))
        else:
            g = np.array(grp, dtype=np.int32)
            wt = np.maximum(sharp[g], 1.0)
            y_c = float(np.sum(g * wt) / np.sum(wt))
            peaks.append((y_c, float(np.max(row_dark[g]))))
            grp = [int(y)]
    g = np.array(grp, dtype=np.int32)
    wt = np.maximum(sharp[g], 1.0)
    peaks.append((float(np.sum(g * wt) / np.sum(wt)), float(np.max(row_dark[g]))))
    return peaks


def _estimate_staff_space(peaks: list[tuple[float, float]], page_h: int, cfg: Config) -> float | None:
    """Estimate dominant staff-line spacing s in pixels for the page."""
    if len(peaks) < 5:
        return None
    ys = np.array([p[0] for p in peaks], dtype=np.float32)
    s_min = cfg.staff_space_min_frac_h * page_h
    s_max = cfg.staff_space_max_frac_h * page_h

    # Prefer consecutive peak differences so 2*s harmonics never outweigh fundamental s.
    consec = np.diff(ys)
    diffs = consec[(consec >= s_min) & (consec <= s_max)]
    if len(diffs) < 4:
        fallback: list[float] = []
        for i in range(len(ys)):
            for j in range(i + 1, min(i + 3, len(ys))):
                d = float(ys[j] - ys[i])
                if s_min <= d <= s_max:
                    fallback.append(d)
        if len(fallback) < 4:
            return None
        diffs = np.array(fallback, dtype=np.float32)

    # Sliding-window mode: find value with maximum neighbor support within +-15%
    best_center = float(np.median(diffs))
    best_count = -1
    for d in np.sort(diffs):
        tol = max(1.5, 0.15 * float(d))
        cnt = int(np.sum(np.abs(diffs - d) <= tol))
        if cnt > best_count:
            best_count = cnt
            best_center = float(d)
    near = diffs[np.abs(diffs - best_center) <= max(1.5, 0.15 * best_center)]
    return float(np.median(near)) if len(near) > 0 else best_center


def _fit_five_lines_in_band(
    band_ys: list[float],
    row_dark: np.ndarray,
    s_est: float,
    page_w: int,
    cfg: Config,
) -> tuple[float, float, float, float, float] | None:
    """Fit the best 5-line arithmetic grid inside a candidate peak band."""
    h = len(row_dark)
    med_win = max(9, int(round(0.008 * h)) | 1)
    sharp = np.maximum(0.0, row_dark - median_filter(row_dark, size=med_win))
    best_score = -1.0
    best_lines: tuple[float, float, float, float, float] | None = None

    tol = max(1.5, 0.22 * s_est)
    # Search candidate top-line starts from peaks in the upper part of the band
    # as well as grid steps around s_est
    s_candidates = np.linspace(0.90 * s_est, 1.10 * s_est, 11)
    y_min = band_ys[0] - 0.15 * s_est
    y_max = band_ys[-1] - 3.6 * s_est
    start_candidates: list[float] = []
    for py in band_ys:
        if py <= y_max + tol:
            start_candidates.append(py)
    # Also allow starting one or two s_est above the first peak in case line 0 (or lines 0-1)
    # had weak sharpness on bowed scans / dense notation.
    if len(band_ys) >= 4:
        start_candidates.append(band_ys[0] - s_est)
        start_candidates.append(band_ys[0] - 2.0 * s_est)

    for y0_init in start_candidates:
        if y0_init < max(0.0, y_min - 2.0 * s_est):
            continue
        for s_try in s_candidates:
            grid = [y0_init + k * s_try for k in range(5)]
            if grid[0] < 1 or grid[-1] >= h - 1:
                continue
            score = 0.0
            support_count = 0
            refined: list[float] = []
            for gk in grid:
                lo = max(0, int(round(gk - tol * 0.55)))
                hi = min(h - 1, int(round(gk + tol * 0.55)))
                seg = row_dark[lo : hi + 1]
                local_max = float(np.max(seg))
                score += 0.65 * float(np.max(sharp[lo : hi + 1])) + 0.35 * local_max
                if local_max >= 0.14 * page_w:
                    support_count += 1
                # Sub-pixel centroid around local max
                w_seg = np.maximum(seg - 0.25 * local_max, 0.0)
                if np.sum(w_seg) > 0:
                    ys_seg = np.arange(lo, hi + 1, dtype=np.float32)
                    refined.append(float(np.sum(ys_seg * w_seg) / np.sum(w_seg)))
                else:
                    refined.append(float(gk))
            if support_count < 4:
                continue
            diffs = np.diff(refined)
            med_d = float(np.median(diffs))
            if np.any(np.abs(diffs - med_d) > max(2.2, cfg.staff_line_uniformity_tol * med_d)):
                continue
            if support_count == 5:
                score += 0.15 * page_w
            score -= 0.45 * page_w * abs(s_try - s_est) / max(1.0, s_est)
            if score > best_score:
                best_score = score
                best_lines = (
                    refined[0],
                    refined[1],
                    refined[2],
                    refined[3],
                    refined[4],
                )
    return best_lines


def _estimate_system_slope_and_span(
    bw: np.ndarray,
    line_ys: tuple[float, float, float, float, float],
    s: float,
) -> tuple[float, float, float]:
    """Estimate vertical staff skew slope (dy/dx) and full unclipped [staff_x0, staff_x1]."""
    h, w = bw.shape
    # Step 1: Find rough horizontal core where staff lines exist (wide vertical tolerance)
    rough_tol = max(3, int(round(0.32 * s)))
    rough_present = np.zeros((5, w), dtype=np.uint8)
    for k, ly in enumerate(line_ys):
        lo = max(0, int(round(ly)) - rough_tol)
        hi = min(h - 1, int(round(ly)) + rough_tol)
        rough_present[k] = (bw[lo : hi + 1, :] > 0).any(axis=0).astype(np.uint8)
    rough_xs = np.where(rough_present.sum(axis=0) >= 3)[0]
    if len(rough_xs) == 0:
        return (0.0, 0.05 * w, 0.95 * w)

    rx0, rx1 = int(rough_xs[0]), int(rough_xs[-1])
    x_mid = 0.5 * (rx0 + rx1)

    # Step 2: Measure local 5-line comb y-offset across horizontal strips to fit linear slope
    n_strips = 7
    xs_strip: list[float] = []
    dys_strip: list[float] = []
    strip_w = max(20, (rx1 - rx0) // n_strips)
    max_shift = max(4, int(round(0.65 * s)))
    for i in range(n_strips):
        sx_a = rx0 + i * strip_w
        sx_b = rx1 if i == n_strips - 1 else min(rx1, sx_a + strip_w)
        if sx_b - sx_a < 15:
            continue
        best_dy = 0
        best_hits = -1
        for dy in range(-max_shift, max_shift + 1):
            hits = 0
            for ly in line_ys:
                yy = int(round(ly + dy))
                if 0 <= yy < h:
                    hits += int((bw[yy, sx_a:sx_b] > 0).sum())
            if hits > best_hits:
                best_hits = hits
                best_dy = dy
        if best_hits >= 2 * (sx_b - sx_a):
            xs_strip.append(0.5 * (sx_a + sx_b))
            dys_strip.append(float(best_dy))

    slope = 0.0
    if len(xs_strip) >= 3:
        # Robust linear fit (clamp slope to plausible scan tilt <= 1.5 deg ~ 0.026)
        x_arr = np.array(xs_strip, dtype=np.float64) - x_mid
        y_arr = np.array(dys_strip, dtype=np.float64)
        denom = float(np.sum(x_arr * x_arr))
        if denom > 1.0:
            raw_slope = float(np.sum(x_arr * y_arr) / denom)
            if abs(raw_slope) <= 0.026:
                slope = raw_slope

    # Step 3: Evaluate slope-adjusted 5-line presence across full width [0, w-1]
    xs_all = np.arange(w, dtype=np.float64)
    dx_all = xs_all - x_mid
    tol = max(2, int(round(0.24 * s)))
    line_present = np.zeros((5, w), dtype=np.uint8)
    for k, ly in enumerate(line_ys):
        y_pred = np.round(ly + slope * dx_all).astype(np.int32)
        for dy in range(-tol, tol + 1):
            yy = np.clip(y_pred + dy, 0, h - 1)
            line_present[k] |= (bw[yy, xs_all.astype(np.int32)] > 0).astype(np.uint8)

    count_per_x = line_present.sum(axis=0)
    win = max(3, int(round(0.55 * s)) | 1)
    kernel = np.ones(win, dtype=np.float32) / win
    avg_lines = np.convolve((count_per_x >= 3).astype(np.float32), kernel, mode="same")
    active = avg_lines >= 0.40

    xs = np.where(active)[0]
    if len(xs) == 0:
        return (slope, 0.05 * w, 0.95 * w)

    # Bridge internal gaps up to 6.0 * s (dense chords/rests/cues) inside the staff
    max_gap = int(round(6.0 * s))
    runs: list[tuple[int, int]] = []
    start = int(xs[0])
    prev = int(xs[0])
    for x in xs[1:]:
        xi = int(x)
        if xi - prev <= max_gap:
            prev = xi
        else:
            runs.append((start, prev))
            start = xi
            prev = xi
    runs.append((start, prev))

    x0, x1 = max(runs, key=lambda r: r[1] - r[0])

    # Refine edges outward to exact outermost >= 4-line boundary (handles border barlines)
    pad = max(3, int(round(1.5 * s)))
    for x in range(max(0, x0 - pad), min(w, x0 + pad + 1)):
        if count_per_x[x] >= 4:
            x0 = x
            break
    for x in range(min(w - 1, x1 + pad), max(0, x1 - pad) - 1, -1):
        if count_per_x[x] >= 4:
            x1 = x
            break

    return (float(slope), float(x0), float(x1))


def _faint_lines_continue(
    gray: np.ndarray,
    lines: tuple[float, ...],
    slope: float,
    x_mid: float,
    xa: int,
    xb: int,
    s: float,
    direction: int = 1,
) -> int:
    """Rightmost x in [xa, xb) up to which >= 3 of 5 lines continue at a light threshold
    (strips of ~1 s; the first offset is searched within +-0.45 s, then re-fit within +-1 px
    per strip, following a bowed page); xa - 1 if they do not."""
    h, w = gray.shape
    ink = gray < 215
    step = max(6, int(round(1.0 * s)))
    cur = 0
    last_ok = xa - 1 if direction > 0 else xb
    misses = 0
    x = xa if direction > 0 else xb - step
    wide = max(2, int(round(0.45 * s)))
    first = True
    while (x + step <= min(xb, w)) if direction > 0 else (x >= max(xa, 0)):
        best_n, best_dy = -1, cur
        span = range(cur - wide, cur + wide + 1) if first else range(cur - 1, cur + 2)
        for dy in span:
            n = 0
            for ly in lines:
                yy = int(round(ly + slope * (x + 0.5 * step - x_mid))) + dy
                if 1 <= yy < h - 1 and ink[yy - 1 : yy + 2, x : x + step].any(axis=0).mean() >= 0.5:
                    n += 1
            if n > best_n or (n == best_n and abs(dy - cur) < abs(best_dy - cur)):
                best_n, best_dy = n, dy
        if best_n >= 3:
            cur = best_dy
            last_ok = x + step - 1 if direction > 0 else x
            misses = 0
            first = False
        else:
            misses += 1
            if misses > 2:
                break
        x += step * direction
    return last_ok


def _recover_gap_staves(
    bw: np.ndarray,
    row_dark: np.ndarray,
    s_est: float,
    staves: list[tuple[tuple[float, float, float, float, float], float, float, float, float]],
    cfg: Config,
) -> list[tuple[tuple[float, float, float, float, float], float, float, float, float]]:
    """Recover bowed/tilted staves sitting in wide vertical gaps where global sharpness fell below 0.11*w."""
    if not staves:
        return staves
    h, w = bw.shape
    ordered = sorted(staves, key=lambda st: st[0][0])
    pad = 1.8 * s_est
    gaps: list[tuple[int, int]] = []
    if ordered[0][0][0] - pad >= 6.5 * s_est:
        gaps.append((0, int(round(ordered[0][0][0] - pad))))
    for a, b in zip(ordered, ordered[1:]):
        ya = int(round(a[0][4] + pad))
        yb = int(round(b[0][0] - pad))
        if yb - ya >= 6.5 * s_est:
            gaps.append((ya, yb))
    if (h - ordered[-1][0][4] - pad) >= 6.5 * s_est:
        gaps.append((int(round(ordered[-1][0][4] + pad)), h))
    if not gaps:
        return staves

    med_win = max(9, int(round(0.008 * h)) | 1)
    bg = median_filter(row_dark, size=med_win)
    sharp = row_dark - bg
    min_sharp = 0.045 * w
    min_tot = 0.14 * w
    max_merge = max(2, int(round(0.0015 * h)))

    recovered = list(ordered)
    for ya, yb in gaps:
        cand = np.where((sharp[ya:yb] > min_sharp) & (row_dark[ya:yb] > min_tot))[0] + ya
        if len(cand) < 4:
            continue
        peaks: list[float] = []
        grp = [int(cand[0])]
        for y in cand[1:]:
            if int(y) - grp[-1] <= max_merge:
                grp.append(int(y))
            else:
                g = np.array(grp, dtype=np.int32)
                wt = np.maximum(sharp[g], 1.0)
                peaks.append(float(np.sum(g * wt) / np.sum(wt)))
                grp = [int(y)]
        g = np.array(grp, dtype=np.int32)
        wt = np.maximum(sharp[g], 1.0)
        peaks.append(float(np.sum(g * wt) / np.sum(wt)))

        bands: list[list[float]] = []
        cur: list[float] = []
        for py in peaks:
            if not cur or (py - cur[-1]) <= 3.2 * s_est:
                cur.append(py)
            else:
                if len(cur) >= 4:
                    bands.append(cur)
                cur = [py]
        if len(cur) >= 4:
            bands.append(cur)

        for band in bands:
            lines = _fit_five_lines_in_band(band, row_dark, s_est, w, cfg)
            if lines is None:
                continue
            s_sys = float(np.median(np.diff(lines)))
            if abs(s_sys - s_est) > 0.12 * s_est:
                continue
            tol_r = max(2, int(round(0.22 * s_sys)))
            line_maxes = [
                float(np.max(row_dark[max(0, int(round(ly)) - tol_r) : min(h, int(round(ly)) + tol_r + 1)]))
                for ly in lines
            ]
            if min(line_maxes) < 0.16 * w or float(np.median(line_maxes)) < 0.22 * w:
                continue
            slope, sx0, sx1 = _estimate_system_slope_and_span(bw, lines, s_sys)
            if (sx1 - sx0) < 0.45 * w:
                continue
            recovered.append((lines, s_sys, sx0, sx1, slope))

    recovered.sort(key=lambda st: st[0][0])
    return recovered


def _drop_crowded_staves(staves: list[tuple], page: PageImage) -> list[tuple]:
    """Two staves closer than 1.5 s cannot both be real (e.g. a ladder of ledger lines over
    dense notes passes as five lines): keep the one with the longer span."""
    if len(staves) < 2:
        return staves
    order = sorted(range(len(staves)), key=lambda i: staves[i][0][0])
    keep = [True] * len(staves)
    for a, b in zip(order, order[1:]):
        if not (keep[a] and keep[b]):
            continue
        la, sa, xa0, xa1, _ = staves[a]
        lb, sb, xb0, xb1, _ = staves[b]
        if lb[0] - la[4] < 1.5 * max(sa, sb):
            drop = a if (xa1 - xa0) < (xb1 - xb0) else b
            keep[drop] = False
            ld = staves[drop][0]
            page.notes.append(
                f"dropped a false staff at y={int(ld[0])}-{int(ld[4])} (too close to another; "
                f"likely ledger lines)"
            )
    return [st for i, st in enumerate(staves) if keep[i]]


def _extend_short_staff_ends(
    gray: np.ndarray,
    staves: list[tuple],
    page: PageImage,
) -> list[tuple]:
    """A staff ending > 4 s short of the page's common right (or left) edge is re-checked with
    a lighter ink threshold, and extended as far as its lines really continue (faint scans,
    bowed pages, or lines hidden under dense beams that threw off the straight-line fit)."""
    if len(staves) < 3:
        return staves
    med_x1 = float(np.median([st[3] for st in staves]))
    med_x0 = float(np.median([st[2] for st in staves]))
    out = []
    for lines, s_sys, sx0, sx1, slope in staves:
        if med_x1 - sx1 > 4.0 * s_sys:
            x_mid = 0.5 * (sx0 + sx1)
            new_x1 = _faint_lines_continue(gray, lines, slope, x_mid, int(sx1) + 1, int(med_x1 + 1.0 * s_sys), s_sys)
            if new_x1 > sx1 + 2.0 * s_sys:
                note = (
                    f"staff {len(out) + 1}: faint staff lines followed past x={int(sx1)} to x={new_x1}"
                )
                page.notes.append(note)
                sx1 = float(min(new_x1, med_x1 + 0.5 * s_sys))
        if sx0 - med_x0 > 4.0 * s_sys:
            x_mid = 0.5 * (sx0 + sx1)
            new_x0 = _faint_lines_continue(
                gray, lines, slope, x_mid, int(med_x0 - 1.0 * s_sys), int(sx0), s_sys, direction=-1
            )
            if new_x0 < sx0 - 2.0 * s_sys:
                page.notes.append(
                    f"staff {len(out) + 1}: faint staff lines followed back from x={int(sx0)} to x={new_x0}"
                )
                sx0 = float(max(new_x0, med_x0 - 0.5 * s_sys))
        out.append((lines, s_sys, sx0, sx1, slope))
    return out


def detect_systems_on_page(
    page: PageImage,
    global_start_index: int = 0,
    cfg: Config = Config(),
    ownership_out: dict[int, PageOwnership] | None = None,
) -> list[System]:
    """Detect all 5-line systems on a page, or mark it as a title page."""
    bw = binarize_gray(page.gray)
    h, w = bw.shape
    row_dark = (bw > 0).sum(axis=1).astype(np.float32)

    peaks = _find_horizontal_line_peaks(bw, cfg)
    s_est = _estimate_staff_space(peaks, h, cfg)
    if s_est is None:
        page.is_title_page = True
        page.title_bbox = None
        return []

    # Group peaks into candidate system bands (consecutive gap <= 3.2 * s_est)
    bands: list[list[float]] = []
    cur: list[float] = []
    for py, _ in peaks:
        if not cur or (py - cur[-1]) <= 3.2 * s_est:
            cur.append(py)
        else:
            if len(cur) >= 4:
                bands.append(cur)
            cur = [py]
    if len(cur) >= 4:
        bands.append(cur)

    detected_staves: list[tuple[tuple[float, float, float, float, float], float, float, float, float]] = []
    for band in bands:
        sub_bands: list[list[float]] = []
        queue: list[list[float]] = [band]
        while queue:
            sb = queue.pop(0)
            if sb[-1] - sb[0] > 7.5 * s_est and len(sb) >= 9:
                diffs = np.diff(sb)
                split_idx = int(np.argmax(diffs)) + 1
                if float(diffs[split_idx - 1]) > 1.5 * s_est:
                    queue.insert(0, sb[split_idx:])
                    queue.insert(0, sb[:split_idx])
                    continue
            sub_bands.append(sb)

        for sb in sub_bands:
            if len(sb) < 4:
                continue
            lines = _fit_five_lines_in_band(sb, row_dark, s_est, w, cfg)
            if lines is None:
                continue
            s_sys = float(np.median(np.diff(lines)))
            slope, sx0, sx1 = _estimate_system_slope_and_span(bw, lines, s_sys)
            if (sx1 - sx0) < cfg.staff_line_min_span_frac * w:
                continue
            detected_staves.append((lines, s_sys, sx0, sx1, slope))

    if not detected_staves:
        page.is_title_page = True
        page.title_bbox = None
        return []

    detected_staves = _drop_crowded_staves(detected_staves, page)
    detected_staves = _recover_gap_staves(bw, row_dark, s_est, detected_staves, cfg)
    detected_staves = _drop_crowded_staves(detected_staves, page)
    detected_staves = _extend_short_staff_ends(page.gray, detected_staves, page)

    systems: list[System] = []
    for idx, (lines, s_sys, sx0, sx1, slope) in enumerate(detected_staves):
        y0, y4 = lines[0], lines[4]
        systems.append(
            System(
                orig_page=page.page_number,
                orig_system=idx + 1,
                global_index=global_start_index + idx,
                line_ys=lines,
                staff_space=s_sys,
                staff_x0=sx0,
                staff_x1=sx1,
                crop_y0=float(max(0.0, y0 - 2.0 * s_sys)),
                crop_y1=float(min(float(h), y4 + 2.0 * s_sys)),
                content_x0=sx0 + 4.0 * s_sys,
                staff_slope=slope,
            )
        )

    ownership = compute_page_staff_ownership(page, systems, cfg=cfg)
    for note in ownership.notes:
        if note not in page.notes:
            page.notes.append(note)
    if ownership_out is not None:
        ownership_out[page.page_number] = ownership
    for sys_obj, (ya, yb) in zip(systems, ownership.crop_bounds):
        sys_obj.crop_y0 = float(ya)
        sys_obj.crop_y1 = float(yb)
    return systems


def detect_all_systems(
    pages: list[PageImage],
    cfg: Config = Config(),
    ownership_out: dict[int, PageOwnership] | None = None,
) -> list[System]:
    """Detect systems across all pages and return flat list in reading order."""
    all_systems: list[System] = []
    for page in pages:
        sys_list = detect_systems_on_page(
            page,
            global_start_index=len(all_systems),
            cfg=cfg,
            ownership_out=ownership_out,
        )
        all_systems.extend(sys_list)
    return all_systems
