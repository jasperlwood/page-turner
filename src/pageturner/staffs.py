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
                score += local_max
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


def _measure_staff_horizontal_span(
    bw: np.ndarray,
    line_ys: tuple[float, float, float, float, float],
    s: float,
) -> tuple[float, float]:
    """Measure exact [staff_x0, staff_x1] where the 5 staff lines span."""
    h, w = bw.shape
    tol = max(1, int(round(0.14 * s)))
    # Check each of the 5 lines across all x columns
    line_present = np.zeros((5, w), dtype=np.uint8)
    for k, ly in enumerate(line_ys):
        lo = max(0, int(round(ly)) - tol)
        hi = min(h - 1, int(round(ly)) + tol)
        line_present[k] = (bw[lo : hi + 1, :] > 0).any(axis=0).astype(np.uint8)

    count_per_x = line_present.sum(axis=0)
    # Smooth slightly across x so single-column gaps don't break span
    win = max(3, int(round(0.55 * s)) | 1)
    kernel = np.ones(win, dtype=np.float32) / win
    avg_lines = np.convolve((count_per_x >= 3).astype(np.float32), kernel, mode="same")
    active = avg_lines >= 0.45

    # Find longest contiguous True run (or merge gaps smaller than 2*s)
    xs = np.where(active)[0]
    if len(xs) == 0:
        return (0.05 * w, 0.95 * w)

    # Merge gaps shorter than 3*s inside the staff
    max_gap = int(round(3.0 * s))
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

    # Pick the longest run (staff spans at least 12% of page width)
    x0, x1 = max(runs, key=lambda r: r[1] - r[0])

    # Refine edges cleanly to exact column where >= 4 lines (or vertical barline across lines) start/end
    pad = max(2, int(round(1.0 * s)))
    search_left = max(0, x0 - pad)
    for x in range(search_left, min(w, x0 + pad + 1)):
        if count_per_x[x] >= 4:
            x0 = x
            break
    search_right = min(w - 1, x1 + pad)
    for x in range(search_right, max(0, x1 - pad) - 1, -1):
        if count_per_x[x] >= 4:
            x1 = x
            break

    return float(x0), float(x1)


def _extract_title_bbox(page: PageImage, cfg: Config) -> BBox:
    """Extract compact title-block crop bbox from a non-music title page."""
    bw = binarize_gray(page.gray)
    h, w = bw.shape
    row_ink = (bw > 0).sum(axis=1)
    active_rows = np.where(row_ink > max(2, int(0.004 * w)))[0]
    if len(active_rows) == 0:
        return BBox(0.05 * w, 0.05 * h, 0.95 * w, 0.40 * h)

    # Cluster vertical ink bands separated by big whitespace (> 10% of page height)
    min_gap = int(round(0.10 * h))
    bands: list[tuple[int, int]] = []
    start = int(active_rows[0])
    prev = int(active_rows[0])
    for y in active_rows[1:]:
        yi = int(y)
        if yi - prev > min_gap:
            bands.append((start, prev))
            start = yi
        prev = yi
    bands.append((start, prev))

    # Keep upper bands (composer, work title, instrument) before publisher footer
    # Stop before any band starting below 70% of page height unless it's the only band
    kept = [b for b in bands if b[0] < 0.70 * h]
    if not kept:
        kept = [bands[0]]

    y0 = max(0, kept[0][0] - int(round(0.015 * h)))
    y1 = min(h, kept[-1][1] + int(round(0.015 * h)))

    col_ink = (bw[y0:y1, :] > 0).sum(axis=0)
    active_cols = np.where(col_ink > 0)[0]
    if len(active_cols) == 0:
        x0, x1 = int(0.05 * w), int(0.95 * w)
    else:
        x0 = max(0, int(active_cols[0]) - int(round(0.02 * w)))
        x1 = min(w, int(active_cols[-1]) + int(round(0.02 * w)))

    return BBox(float(x0), float(y0), float(x1), float(y1))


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
        page.title_bbox = _extract_title_bbox(page, cfg)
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

    detected_staves: list[tuple[tuple[float, float, float, float, float], float, float, float]] = []
    for band in bands:
        # Handle possibility of two closely-spaced staves merged into one band (rare)
        # by splitting if band span > 7.5 * s_est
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
            sx0, sx1 = _measure_staff_horizontal_span(bw, lines, s_sys)
            if (sx1 - sx0) < cfg.staff_line_min_span_frac * w:
                continue
            detected_staves.append((lines, s_sys, sx0, sx1))

    if not detected_staves:
        page.is_title_page = True
        page.title_bbox = _extract_title_bbox(page, cfg)
        return []

    systems: list[System] = []
    for idx, (lines, s_sys, sx0, sx1) in enumerate(detected_staves):
        y0, y4 = lines[0], lines[4]
        if idx == 0:
            # Allow extra space at top of page for movement titles / tempo markings
            top_pad = max(cfg.system_crop_above_s * s_sys, min(0.14 * h, y0 - 0.03 * h))
            crop_y0 = max(0.0, y0 - top_pad)
        else:
            prev_y4 = detected_staves[idx - 1][0][4]
            mid = 0.5 * (prev_y4 + y0)
            crop_y0 = max(mid, y0 - max(cfg.system_crop_above_s * s_sys, 0.55 * (y0 - prev_y4)))

        if idx == len(detected_staves) - 1:
            crop_y1 = min(float(h), y4 + cfg.system_crop_below_s * s_sys)
        else:
            next_y0 = detected_staves[idx + 1][0][0]
            mid = 0.5 * (y4 + next_y0)
            crop_y1 = min(mid, y4 + max(cfg.system_crop_below_s * s_sys, 0.55 * (next_y0 - y4)))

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
