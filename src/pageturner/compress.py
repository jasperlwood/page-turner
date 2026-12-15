"""Page compression by ink outline: stack lines closer than their crop boxes allow.

A line's crop box runs from its highest marking to its lowest across the whole width, so two
boxes stacked with a normal gap usually leave far more white between the actual markings. When
a page does not fit at normal layout, its lines may instead be stacked by their ink outlines:
neighbouring lines are moved together until the nearest markings (with a small sideways margin)
are `clearance` apart. The clearance is reduced first (normal gap down to a minimum fraction),
and only then is the whole page scaled uniformly, down to `min_scale`. Nothing is re-engraved:
the same line images are placed closer, with white made transparent so no line hides another.

The planner measures outlines on the source page (all ink in the line's band, so it can only
over-estimate the composed line); the composer measures the composed crops again and places them.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import cv2
import numpy as np

from pageturner.config import Config
from pageturner.models import LineSlice, PageImage, PagePlan, System, TurnCandidate

_NO_TOP = 1.0e7
_NO_BOT = -1.0e7


@dataclass(frozen=True)
class CompressFit:
    """Least compression that fits a page: clearance first, then uniform scale."""

    fits: bool
    scale: float  # needed scale (may be < min_scale when it does not fit)
    clearance_px: float  # clearance between nearest markings, in source pixels (before scaling)
    gap_frac: float  # clearance / normal gap
    n_lines: int


def ink_outline(ink: np.ndarray, pad_px: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-column first and last ink row of a boolean image, widened sideways by `pad_px`.

    Columns without ink get +/- infinity stand-ins so they never constrain stacking.
    """
    h, w = ink.shape
    any_col = ink.any(axis=0)
    first = np.where(any_col, ink.argmax(axis=0), _NO_TOP).astype(np.float32)
    last = np.where(any_col, h - 1 - ink[::-1].argmax(axis=0), _NO_BOT).astype(np.float32)
    if pad_px > 0 and w > 0:
        k = np.ones((1, 2 * pad_px + 1), np.uint8)
        first = cv2.erode(first.reshape(1, -1), k, borderType=cv2.BORDER_REPLICATE).ravel()
        last = cv2.dilate(last.reshape(1, -1), k, borderType=cv2.BORDER_REPLICATE).ravel()
    return first, last


def stack_offset(bot_upper: np.ndarray, top_lower: np.ndarray, clearance: float) -> float:
    """Distance from the upper line's top edge to the lower line's top edge.

    Outlines are in each line's own rows, on a shared column grid (aligned at staff start).
    """
    n = min(len(bot_upper), len(top_lower))
    d = float(np.max(bot_upper[:n] - top_lower[:n])) if n else 0.0
    return max(0.0, d) + clearance


def least_compression(
    pair_dists: list[float],
    last_h: float,
    usable_h: float,
    normal_gap: float,
    cfg: Config,
) -> CompressFit:
    """Least compression for lines whose neighbour ink distances are `pair_dists`.

    Height at clearance c is sum(pair_dists) + (n-1)*c + last_h. Clearance shrinks first
    (normal_gap down to compress_min_gap_frac*normal_gap), then the page scales uniformly.
    """
    n = len(pair_dists) + 1
    base = float(sum(pair_dists)) + float(last_h)
    min_gap = cfg.compress_min_gap_frac * normal_gap
    if n == 1:
        sc = min(1.0, usable_h / base) if base > 0 else 1.0
        return CompressFit(sc >= cfg.min_scale - 1e-6, sc, 0.0, 1.0, 1)
    room = (usable_h - base) / (n - 1)
    if room >= min_gap:
        c = min(normal_gap, room)
        return CompressFit(True, 1.0, c, c / normal_gap if normal_gap > 0 else 1.0, n)
    sc = usable_h / (base + (n - 1) * min_gap)
    return CompressFit(bool(sc >= cfg.min_scale - 1e-6), float(sc), min_gap, cfg.compress_min_gap_frac, n)


class CompressModel:
    """Ink outlines of every line in the part, for the planner's compressed-page fits."""

    def __init__(
        self,
        pages: list[PageImage],
        systems: list[System],
        page_h: float,
        cfg: Config,
        bar_number_box: tuple[float, float, float] | None = None,
    ) -> None:
        """`bar_number_box` = (dx_s, dy_above_y0_s, font_height_s) of added bar numbers."""
        self.cfg = cfg
        self.systems = systems
        self.usable_h = page_h * (1.0 - cfg.top_margin_frac - cfg.bottom_margin_frac)
        page_map = {p.page_number: p for p in pages}
        n = len(systems)
        self.h = [0.0] * n
        self.top: list[np.ndarray | None] = [None] * n
        self.bot: list[np.ndarray | None] = [None] * n
        self.origin = 0
        widths = []
        for s in systems:
            pg = page_map.get(s.orig_page)
            if pg is not None:
                widths.append(pg.width)
        max_w = max(widths) if widths else 0
        # Shared column grid: column u <-> page x = staff_x0 + (u - origin)
        self.origin = int(max_w)
        grid_w = 2 * int(max_w) + 1
        for k, s in enumerate(systems):
            pg = page_map.get(s.orig_page)
            if pg is None or not s.measures:
                continue
            y0 = int(np.floor(s.crop_y0))
            y1 = int(np.ceil(s.crop_y1))
            band = pg.gray[max(0, y0) : max(0, y1), :] < cfg.compress_ink_threshold
            pad = max(1, int(round(cfg.compress_ink_hpad_s * s.staff_space)))
            first, last = ink_outline(band, pad)
            first += max(0, y0) - y0
            last += max(0, y0) - y0
            has_printed = (
                s.has_printed_bar_number
                or s.printed_bar_number_bbox is not None
                or s.printed_bar_number is not None
            )
            if not has_printed and bar_number_box is not None:
                # Reserve room for the bar number the composer will add above the line start
                dx_s, dy_s, fh_s = bar_number_box
                sp = s.staff_space
                digits = len(str(max(1, s.first_bar)))
                bx0 = int(np.floor(s.staff_x0 + (dx_s - 0.3) * sp)) - pad
                bx1 = int(np.ceil(s.staff_x0 + (dx_s + 0.3 + 0.75 * fh_s * digits) * sp)) + pad
                b_top = s.line_ys[0] - (dy_s + 1.2 * fh_s) * sp - y0
                b_bot = s.line_ys[0] - (dy_s - 0.35 * fh_s) * sp - y0
                bx0, bx1 = max(0, bx0), min(len(first), bx1)
                if bx1 > bx0:
                    first[bx0:bx1] = np.minimum(first[bx0:bx1], b_top)
                    last[bx0:bx1] = np.maximum(last[bx0:bx1], b_bot)
            top_g = np.full(grid_w, _NO_TOP, np.float32)
            bot_g = np.full(grid_w, _NO_BOT, np.float32)
            shift = self.origin - int(round(s.staff_x0))
            lo = max(0, shift)
            hi = min(grid_w, shift + len(first))
            top_g[lo:hi] = first[lo - shift : hi - shift]
            bot_g[lo:hi] = last[lo - shift : hi - shift]
            self.top[k] = top_g
            self.bot[k] = bot_g
            self.h[k] = float(y1 - y0)
        self._pair_cache: dict[tuple[int, int], float] = {}

    def with_min_scale(self, min_scale: float) -> "CompressModel":
        """The same outlines with a different scale limit (to see what the limits cost)."""
        other = copy.copy(self)
        other.cfg = replace(self.cfg, min_scale=min_scale)
        return other

    def _pair(self, a: int, b: int) -> float:
        key = (a, b)
        if key not in self._pair_cache:
            ba, tb = self.bot[a], self.top[b]
            if ba is None or tb is None:
                self._pair_cache[key] = self.h[a]
            else:
                self._pair_cache[key] = max(0.0, float(np.max(ba - tb)))
        return self._pair_cache[key]

    def span_fit(self, c_start: TurnCandidate, c_end: TurnCandidate) -> CompressFit | None:
        """Least compression for the page (c_start, c_end], or None for an empty span."""
        s_first = c_start.global_system_index + (1 if c_start.index > 0 and not c_start.mid_line else 0)
        s_last = c_end.global_system_index
        idx = [k for k in range(s_first, s_last + 1) if 0 <= k < len(self.systems) and self.systems[k].measures]
        if not idx:
            return None
        cont_first = c_start.index > 0 and c_start.mid_line and idx[0] == c_start.global_system_index
        half_last = c_end.mid_line and not c_end.is_piece_end
        return self._fit_lines(idx, cont_first, half_last)

    def lines_fit(self, lines: list[LineSlice]) -> CompressFit | None:
        """Least compression for an already planned page's lines."""
        idx = [ln.global_system_index for ln in lines]
        if not idx or any(not (0 <= k < len(self.systems)) for k in idx):
            return None
        return self._fit_lines(idx, lines[0].is_continuation, lines[-1].is_half_left)

    def _fit_lines(self, idx: list[int], cont_first: bool, half_last: bool) -> CompressFit:
        dists: list[float] = []
        for p, (a, b) in enumerate(zip(idx, idx[1:])):
            first_pair = p == 0
            last_pair = p == len(idx) - 2
            flat_a = first_pair and cont_first  # continuation: pasted header, treat as a box
            flat_b = last_pair and half_last  # half line: treat as a box
            if flat_a and flat_b:
                dists.append(self.h[a])
            elif flat_a:
                tb = self.top[b]
                dists.append(self.h[a] - (float(np.min(tb)) if tb is not None else 0.0))
            elif flat_b:
                ba = self.bot[a]
                dists.append(float(np.max(ba)) if ba is not None else self.h[a])
            else:
                dists.append(self._pair(a, b))
        s_med = float(np.mean([self.systems[k].staff_space for k in idx]))
        normal_gap = self.cfg.normal_system_gap_s * s_med
        return least_compression(dists, self.h[idx[-1]], self.usable_h, normal_gap, self.cfg)


def restack_shrunk_pages(
    plans: list[PagePlan],
    pages: list[PageImage],
    systems: list[System],
    page_h: float,
    cfg: Config,
    bar_number_box: tuple[float, float, float] | None = None,
    compress_model: CompressModel | None = None,
) -> list[int]:
    """Least compression for pages already planned below 100%: re-lay them by ink outline
    when that needs less scaling (often none, only closer lines). Turns and line content are
    unchanged. Returns the output pages switched."""
    shrunk = [pl for pl in plans if pl.scale < 1.0 - 1e-6 and not pl.compressed and pl.lines]
    if not shrunk:
        return []
    model = compress_model or CompressModel(pages, systems, page_h, cfg, bar_number_box=bar_number_box)
    switched: list[int] = []
    for pl in shrunk:
        fit = model.lines_fit(pl.lines)
        if fit is None or not fit.fits or fit.scale <= pl.scale + 1e-4:
            continue
        box_pct = int(round(pl.scale * 100))
        why = pl.scale_reason or "lines do not fit at normal layout"
        pl.compressed = True
        pl.scale = round(fit.scale, 4)
        pl.system_gap_px = round(fit.clearance_px, 2)
        pl.compress_gap_frac = round(fit.gap_frac, 4)
        pl.compression_note = (
            f"{why.split('; scaled')[0]}; lines stacked by ink outline instead of "
            f"shrinking their boxes to {box_pct}%"
        )
        pl.scale_reason = "" if fit.scale >= 1.0 - 1e-6 else pl.compression_note
        switched.append(pl.output_page)
    return switched
