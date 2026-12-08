"""Step 1b: Resolution-independent staff line, system, and title page detection."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import median_filter

from pageturner.config import Config
from pageturner.models import BBox, PageImage, System


def binarize_gray(gray: np.ndarray) -> np.ndarray:
    """Return binary foreground ink mask (255 = ink, 0 = background)."""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw


def erase_staff_lines(
    bw_crop: np.ndarray,
    line_ys_rel: tuple[float, ...],
    s: float,
) -> np.ndarray:
    """Erase horizontal staff lines while preserving crossing stems, notes, and rests."""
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
        above_ink = (bw_crop[y_above:y_top, :] > 0).any(axis=0) if y_top > y_above else np.zeros(w, dtype=bool)
        below_ink = (bw_crop[y_bot : y_below + 1, :] > 0).any(axis=0) if y_below >= y_bot else np.zeros(w, dtype=bool)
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
    # Also allow starting one s_est above the 2nd line in case line 0 peak was weak
    if len(band_ys) >= 4:
        start_candidates.append(band_ys[0] - s_est)

    for y0_init in start_candidates:
        if y0_init < max(0.0, y_min - s_est):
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
                score += float(np.max(sharp[lo : hi + 1]))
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


def _find_top_crop_bound(
    bw: np.ndarray,
    y0: float,
    s: float,
    page_h: int,
    sx0: float,
    sx1: float,
    is_first_on_page: bool,
    prev_y4: float | None,
) -> float:
    """Compute safe top crop bound keeping bar numbers/tempo while dropping running headers."""
    # Ignore far-left part names (e.g. "Violine") when scanning whitespace above staff
    xa = max(0, int(round(sx0 - 1.2 * s)))
    xb = min(bw.shape[1], int(round(sx1 + 0.5 * s)))
    row_ink = (bw[:, xa:xb] > 0).sum(axis=1)

    if not is_first_on_page and prev_y4 is not None:
        mid = 0.5 * (prev_y4 + y0)
        return float(max(mid, y0 - max(4.2 * s, 0.55 * (y0 - prev_y4))))

    # Top system on page: exclude running page header band at very top (< 7.5% of page height)
    # and stop at the first clean horizontal whitespace gap (>= 1.2s) above bar numbers/tempo.
    min_header_floor = 0.075 * page_h
    start_scan = max(0, int(round(y0 - 1.6 * s)))
    stop_scan = max(int(round(min_header_floor)), int(round(y0 - 6.0 * s)))
    min_blank_run = max(3, int(round(1.15 * s)))

    blank_run = 0
    for y in range(start_scan, max(0, stop_scan) - 1, -1):
        if row_ink[y] <= max(2, int(round(0.004 * (xb - xa)))):
            blank_run += 1
            if blank_run >= min_blank_run:
                return float(max(min_header_floor, y + blank_run // 2))
        else:
            blank_run = 0

    return float(max(min_header_floor, y0 - 4.4 * s))


def _find_bottom_crop_bound(
    bw: np.ndarray,
    y4: float,
    s: float,
    page_h: int,
    sx0: float,
    sx1: float,
    is_last_on_page: bool,
    next_y0: float | None,
) -> float:
    """Compute safe bottom crop bound keeping dynamics while dropping page footers."""
    if not is_last_on_page and next_y0 is not None:
        mid = 0.5 * (y4 + next_y0)
        return float(min(mid, y4 + max(3.8 * s, 0.55 * (next_y0 - y4))))

    xa = max(0, int(round(sx0 - 1.2 * s)))
    xb = min(bw.shape[1], int(round(sx1 + 0.5 * s)))
    row_ink = (bw[:, xa:xb] > 0).sum(axis=1)
    max_footer_ceil = 0.935 * page_h
    start_scan = min(page_h - 1, int(round(y4 + 1.4 * s)))
    stop_scan = min(int(round(max_footer_ceil)), int(round(y4 + 4.0 * s)))
    min_blank_run = max(3, int(round(1.15 * s)))

    blank_run = 0
    for y in range(start_scan, stop_scan + 1):
        if row_ink[y] <= max(2, int(round(0.004 * (xb - xa)))):
            blank_run += 1
            if blank_run >= min_blank_run:
                return float(min(max_footer_ceil, y - blank_run // 2))
        else:
            blank_run = 0

    return float(min(max_footer_ceil, y4 + 3.5 * s))


def detect_systems_on_page(
    page: PageImage,
    global_start_index: int = 0,
    cfg: Config = Config(),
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
        sub_bands: list[list[float]] = [band]
        if band[-1] - band[0] > 7.5 * s_est and len(band) >= 9:
            diffs = np.diff(band)
            split_idx = int(np.argmax(diffs)) + 1
            sub_bands = [band[:split_idx], band[split_idx:]]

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

    systems: list[System] = []
    for idx, (lines, s_sys, sx0, sx1, slope) in enumerate(detected_staves):
        y0, y4 = lines[0], lines[4]
        prev_y4 = detected_staves[idx - 1][0][4] if idx > 0 else None
        next_y0 = detected_staves[idx + 1][0][0] if idx < len(detected_staves) - 1 else None
        crop_y0 = _find_top_crop_bound(
            bw, y0, s_sys, h, sx0, sx1, is_first_on_page=(idx == 0), prev_y4=prev_y4
        )
        crop_y1 = _find_bottom_crop_bound(
            bw,
            y4,
            s_sys,
            h,
            sx0,
            sx1,
            is_last_on_page=(idx == len(detected_staves) - 1),
            next_y0=next_y0,
        )

        systems.append(
            System(
                orig_page=page.page_number,
                orig_system=idx + 1,
                global_index=global_start_index + idx,
                line_ys=lines,
                staff_space=s_sys,
                staff_x0=sx0,
                staff_x1=sx1,
                crop_y0=float(crop_y0),
                crop_y1=float(crop_y1),
                content_x0=sx0 + 4.0 * s_sys,
                staff_slope=slope,
            )
        )
    return systems


def detect_all_systems(
    pages: list[PageImage],
    cfg: Config = Config(),
) -> list[System]:
    """Detect systems across all pages and return flat list in reading order."""
    all_systems: list[System] = []
    for page in pages:
        sys_list = detect_systems_on_page(
            page, global_start_index=len(all_systems), cfg=cfg
        )
        all_systems.extend(sys_list)
    return all_systems
