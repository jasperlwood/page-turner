"""Step 1a': general scan cleanup before staff detection.

Rules (no piece-specific values):
- A page counts as a *dirty scan* when it has more than `scan_speck_gate_per_mp` tiny (<= 4 px)
  ink specks per megapixel. Clean engravings and clean scans have well under 100.
  Dirty pages are descreened: ink density is smoothed over about one halftone cell, a page
  threshold (Otsu, clamped to a sane density range) separates printed music from show-through
  and dust, the original pixels are kept inside the kept area, and specks smaller than a
  notehead dot are removed.
- A scanned page tilted at least `deskew_min_deg` is straightened, but only if that finds more
  staff lines (so straight pages and pages already read well are never resampled).
- A page with no staves but music-like ink (many ink rows across the page) is flagged in the
  report instead of being silently treated as a title page.

Every action is written to `PageImage.notes` so the report shows what was done.
"""

from __future__ import annotations

import cv2
import numpy as np

from pageturner.config import Config
from pageturner.models import PageImage


def _nominal_staff_space_px(page: PageImage, cfg: Config) -> float:
    return max(4.0, float(cfg.scan_nominal_staff_space_in) * 0.5 * (page.dpi_x + page.dpi_y))


def speck_density_per_mp(gray: np.ndarray) -> float:
    """Tiny (<= 4 px) dark components per megapixel."""
    n, _, stats, _ = cv2.connectedComponentsWithStats((gray < 232).astype(np.uint8), connectivity=8)
    if n <= 1:
        return 0.0
    tiny = int((stats[1:, cv2.CC_STAT_AREA] <= 4).sum())
    return tiny / max(1e-6, gray.size / 1e6)


def remove_small_specks(gray: np.ndarray, max_area: int) -> tuple[np.ndarray, int]:
    """Whiten connected ink components smaller than `max_area` pixels."""
    ink = (gray < 232).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return gray, 0
    small = np.zeros(n, dtype=bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] < max_area
    count = int(small.sum())
    if count == 0:
        return gray, 0
    out = gray.copy()
    out[small[labels]] = 255
    return out, count


def descreen_page(gray: np.ndarray, dpi: float, cfg: Config) -> tuple[np.ndarray, float]:
    """Keep printed music, drop halftone show-through / dust. Returns (clean_gray, density_threshold)."""
    ink = (gray < 128).astype(np.float32)
    sigma = max(1.0, float(dpi) / 150.0)
    density = cv2.GaussianBlur(ink, (0, 0), sigma)
    d8 = np.clip(255.0 * (1.0 - density), 0, 255).astype(np.uint8)
    otsu_t, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = 1.0 - float(otsu_t) / 255.0
    thr = min(float(cfg.scan_density_max), max(float(cfg.scan_density_min), thr))
    keep = density >= thr
    # Keep the original pixels inside the kept area (never redraw the engraving).
    out = np.where(keep, gray, np.uint8(255)).astype(np.uint8)
    return out, thr


def _staff_peak_count(gray: np.ndarray, cfg: Config) -> tuple[int, float | None]:
    from pageturner.staffs import _estimate_staff_space, _find_horizontal_line_peaks, binarize_gray

    bw = binarize_gray(gray)
    peaks = _find_horizontal_line_peaks(bw, cfg)
    return len(peaks), _estimate_staff_space(peaks, gray.shape[0], cfg)


def estimate_skew_deg(gray: np.ndarray, cfg: Config) -> float:
    """Page skew (degrees) maximizing the sharpness of the row-ink profile."""
    small = cv2.resize(255 - gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
    h, w = small.shape
    best_a, best_sc = 0.0, -1.0
    max_a = float(cfg.deskew_max_deg)
    for a in np.arange(-max_a, max_a + 1e-6, 0.1):
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(a), 1.0)
        r = cv2.warpAffine(small, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        prof = r.sum(axis=1)
        sc = float(np.sum(np.diff(prof) ** 2))
        if sc > best_sc:
            best_sc, best_a = sc, float(a)
    return round(best_a, 1)


def rotate_page(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle_deg), 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)


def looks_like_unread_music(gray: np.ndarray) -> bool:
    """True if ink is spread down most of the page in many separate rows (music, not a title page)."""
    h, w = gray.shape
    ink = gray < 160
    row_frac = ink.sum(axis=1) / float(max(1, w))
    rows = row_frac > 0.04
    if rows.mean() < 0.35:
        return False
    # Count separate horizontal ink bands (music lines) down the page
    bands = int(np.sum(rows[1:] & ~rows[:-1])) + int(rows[0])
    return bands >= 5


def _edges_with_ink(gray: np.ndarray, min_frac: float = 0.05) -> list[str]:
    """Page edges whose outermost 2 px rows/columns carry real ink (>= 5% dark)."""
    out = []
    for name, band in (
        ("top", gray[:2, :]),
        ("bottom", gray[-2:, :]),
        ("left", gray[:, :2].T),
        ("right", gray[:, -2:].T),
    ):
        if float((band < 160).any(axis=0).mean()) >= min_frac:
            out.append(name)
    return out


def preprocess_pages(pages: list[PageImage], cfg: Config = Config()) -> None:
    """Clean dirty scans in place and record notes. Clean pages are left untouched."""
    for page in pages:
        page.music_like_ink = looks_like_unread_music(page.gray)
        if not page.is_scan:
            continue
        gray = page.gray
        dens = speck_density_per_mp(gray)
        if dens > cfg.scan_speck_gate_per_mp:
            s_nom = _nominal_staff_space_px(page, cfg)
            clean, thr = descreen_page(gray, page.dpi_x, cfg)
            max_area = max(2, int(round(cfg.scan_speck_max_area_s2 * s_nom * s_nom)))
            clean, n_removed = remove_small_specks(clean, max_area)
            page.gray = clean
            page.notes.append(
                f"dirty scan ({dens:,.0f} tiny specks per megapixel): descreened at ink density "
                f">= {thr:.2f}, removed {n_removed:,} specks under {max_area} px"
            )

        cut = _edges_with_ink(gray)
        if cut:
            page.notes.append(
                f"ink runs off the {' and '.join(cut)} edge of the scanned page: music there may be "
                f"cut off in the scan itself"
            )

        skew = estimate_skew_deg(page.gray, cfg)
        if abs(skew) >= cfg.deskew_min_deg:
            n_peaks, _ = _staff_peak_count(page.gray, cfg)
            rot = rotate_page(page.gray, skew)
            n_rot, s_rot = _staff_peak_count(rot, cfg)
            if s_rot is not None and n_rot >= max(5, int(np.ceil(1.2 * n_peaks))):
                page.gray = rot
                page.notes.append(
                    f"straightened by {skew:+.1f} deg (staff-line rows found: {n_peaks} -> {n_rot})"
                )
