"""Step 5: Image slicing, stray-ink removal, crossing detection, continuation headers, and PDF composition."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from pageturner.barnumbers import BarNumberStyle, draw_missing_bar_numbers, measure_bar_number_style
from pageturner.compress import CompressFit, ink_outline, least_compression
from pageturner.config import Config
from pageturner.integrity import ImageIntegrityError, PastedLineRecord, verify_image_integrity
from pageturner.models import (
    BBox,
    ClefKeyState,
    FlaggedCrossing,
    LineSlice,
    PageImage,
    PagePlan,
    RenderedLineMetrics,
    System,
)
from pageturner.ownership import (
    CORE_INK_THRESHOLD,
    PageOwnership,
    build_foreign_mask,
    compute_page_staff_ownership,
)


class MissingClefKeyHeaderError(RuntimeError):
    """Raised when no engraved clef/key header exists within 1 full line back from a cut."""


@dataclass
class _PreparedCrop:
    """Internal composed line crop plus exact source provenance prior to PDF placement."""

    ln: LineSlice
    crop: np.ndarray
    sx0_in_crop: float
    rel_y0: float
    rel_y4: float
    src_ya: int
    src_yb: int
    src_xa: int
    src_xb: int
    local_system_index: int
    music_x_offset: int
    foreign_mask: np.ndarray
    printed_bn_bbox_orig: tuple[float, float, float, float] | None
    cut_clear_mask: np.ndarray | None = None
    music_y_offset: int = 0
    hdr_orig_page: int | None = None
    hdr_orig_system: int | None = None
    hdr_local_system_index: int | None = None
    hdr_src_ya: int = 0
    hdr_src_yb: int = 0
    hdr_src_xa: int = 0
    hdr_src_xb: int = 0
    hdr_dst_y0: int = 0
    hdr_dst_y1: int = 0
    hdr_w: int = 0
    bridge_w: int = 0
    hdr_clear_top_y: int = 0
    hdr_foreign_mask: np.ndarray | None = None
    hdr_clear_mask: np.ndarray | None = None
    bridge_line_ys_rel: tuple[float, ...] | None = None
    bridge_line_ys_start_rel: tuple[float, ...] | None = None
    bridge_line_ys_end_rel: tuple[float, ...] | None = None


def _detect_cut_crossings(
    page: PageImage,
    ln: LineSlice,
    output_page: int,
) -> list[FlaggedCrossing]:
    """Flag (without altering) non-staff, non-barline ink components crossing a mid-line cut."""
    if not ln.is_half_left:
        return []
    s = ln.staff_space
    cut_x = ln.x_end
    h, w = page.gray.shape
    xa = max(0, int(round(cut_x - 0.8 * s)))
    xb = min(w, int(round(cut_x + 0.8 * s)))
    ya = max(0, int(round(ln.crop_y0)))
    yb = min(h, int(round(ln.crop_y1)))
    if xb <= xa + 2 or yb <= ya + 2:
        return []

    patch = page.gray[ya:yb, xa:xb]
    bw = (patch < 200).astype(np.uint8) * 255
    # Mask out the 5 horizontal staff lines and the vertical barline at cut_x
    for ly in ln.line_ys:
        ry = int(round(ly - ya))
        r0 = max(0, ry - max(1, int(round(0.16 * s))))
        r1 = min(bw.shape[0], ry + max(1, int(round(0.16 * s))) + 1)
        bw[r0:r1, :] = 0
    rel_cut = int(round(cut_x - xa))
    bx0 = max(0, rel_cut - max(2, int(round(0.28 * s))))
    bx1 = min(bw.shape[1], rel_cut + max(2, int(round(0.28 * s))) + 1)
    y_st0 = max(0, int(round(ln.line_ys[0] - ya - 0.25 * s)))
    y_st1 = min(bw.shape[0], int(round(ln.line_ys[4] - ya + 0.25 * s)))
    bw[y_st0:y_st1, bx0:bx1] = 0

    flagged: list[FlaggedCrossing] = []
    nl, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    for lbl in range(1, nl):
        cx, cy, cw, ch, area = [int(v) for v in stats[lbl]]
        # Component must genuinely cross left and right of cut_x
        if cx < rel_cut - 1 and (cx + cw) > rel_cut + 1 and area >= max(4, int(round(0.10 * s * s))):
            flagged.append(
                FlaggedCrossing(
                    output_page=output_page,
                    orig_page=ln.orig_page,
                    orig_system=ln.orig_system,
                    cut_after_bar=ln.bar_end,
                    cut_x=float(cut_x),
                    bbox=BBox(xa + cx, ya + cy, xa + cx + cw, ya + cy + ch),
                    description="marking (slur/tie/hairpin) crosses mid-line cut",
                )
            )
    return flagged


def find_recent_clef_key_header(
    ln: LineSlice,
    systems: list[System],
    page_map: dict[int, PageImage],
) -> System:
    """Scan back from the cut at most one full line for an engraved clef+key header.

    Searches the cut's own system start (0 lines back) and the immediately
    preceding full system (1 line back) within the same movement. Fails loudly
    with MissingClefKeyHeaderError if no valid engraved header is found.
    """
    target_key = (ln.continuation_clef, ln.continuation_key)
    for idx in (ln.global_system_index, ln.global_system_index - 1):
        if idx < 0 or idx >= len(systems):
            continue
        cand = systems[idx]
        if cand.movement_index != ln.movement_index:
            continue
        if (cand.opening_clef, cand.opening_key) != target_key:
            continue
        hb = cand.header_bbox
        if hb is None or hb.x1 <= cand.staff_x0:
            continue
        src_page = page_map.get(cand.orig_page)
        if src_page is None:
            continue
        s = max(4.0, cand.staff_space)
        hx0 = max(0, int(round(cand.staff_x0)))
        hx1 = min(src_page.width, int(round(hb.x1)))
        hy0 = max(0, int(round(cand.line_ys[0] - 2.0 * s)))
        hy1 = min(src_page.height, int(round(cand.line_ys[4] + 2.0 * s)))
        if hx1 <= hx0 + 2 or hy1 <= hy0 + 4:
            continue
        patch = src_page.gray[hy0:hy1, hx0:hx1]
        min_ink = max(6, int(round(0.15 * s * s)))
        if int((patch < 200).sum()) >= min_ink:
            return cand

    raise MissingClefKeyHeaderError(
        f"Could not find engraved clef/key header ({ln.continuation_clef}, "
        f"key={ln.continuation_key}) within 1 full line back from cut on "
        f"orig page {ln.orig_page} system {ln.orig_system} (bar {ln.bar_start})."
    )


def _locate_local_staff_ys(
    strip: np.ndarray,
    nominal_ys: tuple[float, ...],
    s: float,
) -> tuple[float, ...]:
    """Refine the 5 staff line rows to sub-pixel precision on clean horizontal staff columns."""
    if strip.shape[1] < 2 or strip.shape[0] < 5:
        return nominal_ys
    r_search = max(2, int(round(0.35 * s)))
    # Filter out columns heavily occupied by stems/accidentals between staff lines
    y_st0 = max(0, int(round(nominal_ys[0])))
    y_st4 = min(strip.shape[0], int(round(nominal_ys[4])) + 1)
    if y_st4 > y_st0 + 4:
        col_dark_frac = (strip[y_st0:y_st4, :] < 200).mean(axis=0)
        clean_cols = np.where(col_dark_frac <= 0.42)[0]
    else:
        clean_cols = np.arange(strip.shape[1])
    sub_strip = strip[:, clean_cols] if len(clean_cols) >= 2 else strip

    darkness = np.maximum(0.0, 255.0 - sub_strip.astype(np.float64)).mean(axis=1)
    refined: list[float] = []
    for ly in nominal_ys:
        nom = int(round(ly))
        r0 = max(0, nom - r_search)
        r1 = min(strip.shape[0] - 1, nom + r_search)
        if r1 >= r0:
            win = darkness[r0 : r1 + 1]
            best_i = int(np.argmax(win))
            if win[best_i] >= 35.0:
                p_row = r0 + best_i
                w0 = max(0, p_row - 1)
                w1 = min(strip.shape[0] - 1, p_row + 1)
                rows = np.arange(w0, w1 + 1, dtype=np.float64)
                wts = darkness[w0 : w1 + 1]
                tot_w = float(wts.sum())
                if tot_w > 0.0:
                    refined.append(float((rows * wts).sum() / tot_w))
                    continue
                refined.append(float(p_row))
                continue
        refined.append(float(ly))
    shifts = [refined[k] - nominal_ys[k] for k in range(len(refined))]
    med_shift = float(np.median(shifts))
    max_dev = max(2.0, 0.14 * max(4.0, float(s)))
    return tuple(
        float(nominal_ys[k] + med_shift) if abs(shifts[k] - med_shift) > max_dev else refined[k]
        for k in range(len(refined))
    )


def _sample_staff_line_profile(
    ref_patch: np.ndarray,
    line_ys_rel: tuple[float, ...],
    s: float,
) -> tuple[np.ndarray, int]:
    """Sample empirical anti-aliased grayscale vertical profile across clean staff columns."""
    r = max(2, int(round(0.22 * s)))
    h, w = ref_patch.shape
    # Find clean staff-line columns where inter-line spaces have almost no ink
    space_rows: list[int] = []
    for k in range(4):
        mid = int(round(0.5 * (line_ys_rel[k] + line_ys_rel[k + 1])))
        if 0 <= mid < h:
            space_rows.append(mid)
    if space_rows and w > 0:
        sp_dark = (ref_patch[space_rows, :] < 225).sum(axis=0)
        clean_cols = np.where(sp_dark == 0)[0]
    else:
        clean_cols = np.array([], dtype=np.int64)
    if len(clean_cols) < 3:
        # Fallback: take columns with lowest vertical density in [y0..y4]
        y0_i = max(0, int(round(line_ys_rel[0])))
        y4_i = min(h, int(round(line_ys_rel[4])) + 1)
        if y4_i > y0_i and w > 0:
            col_dark = (ref_patch[y0_i:y4_i, :] < 210).sum(axis=0)
            n_pick = max(1, min(16, w // 4))
            clean_cols = np.argsort(col_dark)[:n_pick]

    samples: list[np.ndarray] = []
    offsets = np.arange(-r, r + 1, dtype=np.float64)
    if len(clean_cols) > 0:
        med_col = np.median(ref_patch[:, clean_cols], axis=1)
        col_rows = np.arange(h, dtype=np.float64)
        for ly in line_ys_rel:
            if 1 <= int(round(ly)) < h - 1:
                samples.append(np.interp(ly + offsets, col_rows, med_col, left=255.0, right=255.0))
    if samples:
        profile = np.median(np.vstack(samples), axis=0)
        profile = np.clip(profile, 0.0, 255.0)
        if float(profile.min()) < 175.0:
            return (profile, r)

    # Fallback profile matching realistic thickness ~0.10 * s
    sigma = max(0.45, 0.055 * s)
    profile = 255.0 - 210.0 * np.exp(-0.5 * (offsets / sigma) ** 2)
    return (profile, r)


def _draw_continuous_staff_bridge(
    canvas: np.ndarray,
    x_start: int,
    x_end: int,
    hdr_ys_rel: tuple[float, ...],
    music_ys_rel: tuple[float, ...],
    s: float,
    ref_patch: np.ndarray,
    ref_y_offset: int,
) -> tuple[float, ...]:
    """Bridge the gap between continuation header and music with matching empirical staff lines."""
    if x_end <= x_start:
        return music_ys_rel
    h = canvas.shape[0]
    ref_ys_local = tuple(ly - ref_y_offset for ly in music_ys_rel)
    profile, r = _sample_staff_line_profile(ref_patch, ref_ys_local, s)
    offsets = np.arange(-r, r + 1, dtype=np.float64)
    peak_val = min(float(profile.min()), 165.0)

    bridge_w = x_end - x_start
    for col_off in range(bridge_w):
        cx = x_start + col_off
        alpha = (col_off + 0.5) / float(bridge_w)
        for k in range(5):
            yc = (1.0 - alpha) * hdr_ys_rel[k] + alpha * music_ys_rel[k]
            y_lo = max(0, int(np.floor(yc - r)) - 1)
            y_hi = min(h, int(np.ceil(yc + r)) + 2)
            if y_hi <= y_lo:
                continue
            ys_grid = np.arange(y_lo, y_hi, dtype=np.float64)
            vals = np.interp(ys_grid - yc, offsets, profile, left=255.0, right=255.0)
            best_idx = int(np.argmin(np.abs(ys_grid - yc)))
            vals[best_idx] = min(float(vals[best_idx]), peak_val)
            vals_u8 = np.clip(np.round(vals), 0, 255).astype(np.uint8)
            canvas[y_lo:y_hi, cx] = np.minimum(canvas[y_lo:y_hi, cx], vals_u8)

    return tuple(0.5 * (hdr_ys_rel[k] + music_ys_rel[k]) for k in range(5))


def _allowed_staff_mask(
    ya: int,
    yb: int,
    abs_x: int,
    ln: LineSlice,
    cur_slope: float,
    x_mid_s: float,
    line_band: int,
) -> tuple[np.ndarray, list[float]]:
    """Return boolean mask of pixels inside the 5 staff-line bands at column `abs_x`."""
    dy = cur_slope * (abs_x - x_mid_s)
    local_lys = [ly + dy - ya for ly in ln.line_ys]
    allowed = np.zeros(max(0, yb - ya), dtype=bool)
    for ly_rel in local_lys:
        r0 = max(0, int(np.floor(ly_rel)) - line_band)
        r1 = min(yb - ya, int(np.ceil(ly_rel)) + line_band + 1)
        allowed[r0:r1] = True
    return allowed, local_lys


def _extend_half_left_right_edge(
    src_page: PageImage,
    own_map: np.ndarray,
    local_k: int,
    ya: int,
    yb: int,
    right_edge: float,
    ln: LineSlice,
    cur_slope: float,
    x_mid_s: float,
    line_band: int,
) -> int:
    """Compute clean right crop bound `xb` for a mid-line cut without slicing overhangs."""
    s = ln.staff_space
    base_xb = min(src_page.width, int(np.ceil(right_edge)) + 1)
    xb = base_xb
    # Step 1: Step past up to 4 cols of vertical barline stroke inside [y0..y4]
    for _ in range(4):
        if xb >= src_page.width:
            break
        allowed, local_lys = _allowed_staff_mask(ya, yb, xb - 1, ln, cur_slope, x_mid_s, line_band)
        r_c0 = max(0, int(np.floor(local_lys[0])))
        r_c1 = min(yb - ya, int(np.ceil(local_lys[4])) + 1)
        col_dark = src_page.gray[ya:yb, xb - 1] < 200
        if r_c1 > r_c0 and (col_dark[r_c0:r_c1] & (~allowed[r_c0:r_c1])).any():
            xb += 1
        else:
            break
    # Step 2: Find the earliest clean white column within 1.6s past the barline.
    # If a crossing marking (e.g. slur/tie) prevents a completely white column, do not march
    # into the next bar's notes/accidentals: pick the column with fewest dark pixels near base_xb.
    max_r_ext = min(src_page.width, base_xb + max(4, int(round(1.6 * s))))
    best_xb = base_xb
    best_dark_cnt: int | None = None
    near_limit = min(src_page.width, base_xb + max(3, int(round(0.55 * s))))
    cur_xb = base_xb
    while cur_xb < max_r_ext:
        allowed, _ = _allowed_staff_mask(ya, yb, cur_xb - 1, ln, cur_slope, x_mid_s, line_band)
        col_dark = (src_page.gray[ya:yb, cur_xb - 1] < 200) & (~allowed) & (own_map[ya:yb, cur_xb - 1] == local_k)
        cnt = int(col_dark.sum())
        if cnt == 0:
            return cur_xb
        if cur_xb <= near_limit and (best_dark_cnt is None or cnt < best_dark_cnt):
            best_dark_cnt = cnt
            best_xb = cur_xb
        cur_xb += 1
    return best_xb


def _mask_next_bar_components(
    crop: np.ndarray,
    ya: int,
    yb: int,
    xa: int,
    xb: int,
    ln: LineSlice,
    cur_slope: float,
    x_mid_s: float,
    line_band: int,
    foreign_mask: np.ndarray | None = None,
) -> None:
    """Whiten non-staff ink components lying strictly right of the ending barline (next bar)."""
    if ln.end_barline_kind in ("repeat_start", "repeat_both") or ln.end_barline_x_right <= 0.0:
        return
    bar_rx = int(np.ceil(ln.end_barline_x_right)) - xa
    if bar_rx < 0 or bar_rx >= crop.shape[1] - 1:
        return
    # Build non-staff dark mask on the right tail [bar_rx + 1 .. end]
    tail_x0 = bar_rx + 1
    tail = crop[:, tail_x0:]
    if tail.size == 0:
        return
    dark = (tail < 200).astype(np.uint8)
    for col_rel in range(tail.shape[1]):
        allowed, _ = _allowed_staff_mask(ya, yb, xa + tail_x0 + col_rel, ln, cur_slope, x_mid_s, line_band)
        dark[allowed, col_rel] = 0
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    for lbl in range(1, n_cc):
        cx = int(stats[lbl, cv2.CC_STAT_LEFT])
        # Only remove components strictly detached to the right of the barline (not touching bar_rx+1)
        if cx > 0:
            comp_mask = labels == lbl
            crop[:, tail_x0:][comp_mask] = 255
            if foreign_mask is not None:
                foreign_mask[:, tail_x0:] |= comp_mask


def _edge_col_has_ink(
    src_page: PageImage,
    own_map: np.ndarray,
    local_k: int,
    ya: int,
    yb: int,
    x: int,
    ln: LineSlice,
    cur_slope: float,
    x_mid_s: float,
    line_band: int,
) -> bool:
    """True if column `x` holds this staff's dark ink outside the five staff-line bands."""
    if x < 0 or x >= src_page.width:
        return False
    allowed, _ = _allowed_staff_mask(ya, yb, x, ln, cur_slope, x_mid_s, line_band)
    return bool(((src_page.gray[ya:yb, x] < 200) & (~allowed) & (own_map[ya:yb, x] == local_k)).any())


def _half_left_right_edge_xb(
    src_page: PageImage,
    own_map: np.ndarray,
    local_k: int,
    ya: int,
    yb: int,
    xa: int,
    ln: LineSlice,
    cur_slope: float,
    x_mid_s: float,
    line_band: int,
) -> int:
    """Exclusive right crop bound for a line that ends at a mid-line cut.

    - single / double / final / end repeat: the whole barline group closes this line; step past
      its last stroke and any overhanging owned ink, exactly as for a plain barline.
    - start repeat: it opens the next line complete, so stop just left of its first stroke.
    - back-to-back repeat: keep the end-repeat part (dots up to end_barline_x_right) and stop
      just past it, before the start-repeat dots.
    """
    s = ln.staff_space
    aa = max(1, int(round(0.25 * s)))  # anti-aliased stroke edge, never a glyph
    kind = ln.end_barline_kind
    if kind == "repeat_start" and ln.end_barline_x_left > 0.0:
        xb = int(np.floor(ln.end_barline_x_left))
        for _ in range(aa):
            if not _edge_col_has_ink(src_page, own_map, local_k, ya, yb, xb - 1, ln, cur_slope, x_mid_s, line_band):
                break
            xb -= 1
        return max(xa + 4, xb)
    if kind == "repeat_both" and ln.end_barline_x_right > 0.0:
        xb = min(src_page.width, int(np.ceil(ln.end_barline_x_right)) + 1)
        for _ in range(aa):
            if xb >= src_page.width or not _edge_col_has_ink(
                src_page, own_map, local_k, ya, yb, xb - 1, ln, cur_slope, x_mid_s, line_band
            ):
                break
            xb += 1
        return xb
    right_edge = ln.end_barline_x_right if ln.end_barline_x_right > 0.0 else ln.x_end
    return _extend_half_left_right_edge(
        src_page, own_map, local_k, ya, yb, right_edge, ln, cur_slope, x_mid_s, line_band
    )


def _compose_line_crop(
    ln: LineSlice,
    systems: list[System],
    sys_by_idx: dict[int, System],
    local_idx_map: dict[tuple[int, int], int],
    ownership_by_page: dict[int, PageOwnership],
    page_map: dict[int, PageImage],
    cfg: Config,
) -> _PreparedCrop:
    """Extract and optionally prepend continuation header for one LineSlice."""
    src_page = page_map[ln.orig_page]
    src_sys = sys_by_idx[ln.global_system_index]
    own = ownership_by_page[ln.orig_page]
    local_k = local_idx_map[(ln.orig_page, ln.global_system_index)]
    s = ln.staff_space
    cur_slope = src_sys.staff_slope
    x_mid_s = 0.5 * (ln.staff_x0 + ln.staff_x1)
    line_band = max(2, int(round(0.28 * s)))

    ya = max(0, int(round(ln.crop_y0)))
    yb = min(src_page.height, int(round(ln.crop_y1)))
    if (
        not ln.needs_bar_number
        and src_sys.printed_bar_number_bbox is not None
    ):
        bb = src_sys.printed_bar_number_bbox
        printed_bn_tuple: tuple[float, float, float, float] | None = (
            float(bb.x0),
            float(bb.y0),
            float(bb.x1),
            float(bb.y1),
        )
        # Ensure source crop always encompasses an intact printed bar number
        ya = min(ya, max(0, int(np.floor(bb.y0)) - 2))
    else:
        printed_bn_tuple = None

    if not ln.is_continuation:
        pad_left = max(3, int(round(1.1 * s)))
        xa = max(0, int(round(ln.staff_x0 - pad_left)))
        if printed_bn_tuple is not None:
            xa = min(xa, max(0, int(np.floor(printed_bn_tuple[0])) - 2))
        # Owned ink (e.g. a clef on a scan whose staff lines start faint or curve) may begin left
        # of the padded staff start: widen until the left edge is clear, as the right edge does.
        # The walk stops at the first clean column, so margin marks apart from the staff stay out.
        min_xa = max(0, xa - max(4, int(round(3.0 * s))))
        while xa > min_xa and (
            (src_page.gray[ya:yb, xa] < 200) & (own.owner_map[ya:yb, xa] == local_k)
        ).any():
            xa -= 1
        if ln.is_half_left:
            xb = _half_left_right_edge_xb(
                src_page, own.owner_map, local_k, ya, yb, xa, ln, cur_slope, x_mid_s, line_band
            )
        else:
            right_edge = max(ln.x_end, ln.end_barline_x_right)
            base_xb = min(src_page.width, int(np.ceil(right_edge + max(2.0, 0.35 * s))))
            xb = base_xb
            # Widen while owned ink touches the edge (a curved staff's last bar can run past the
            # barline estimate); the walk stops at the first clean column.
            max_r_ext = min(src_page.width, base_xb + max(4, int(round(8.0 * s))))
            while xb < max_r_ext and (
                (src_page.gray[ya:yb, xb - 1] < 200)
                & (own.owner_map[ya:yb, xb - 1] == local_k)
            ).any():
                xb += 1
        crop = src_page.gray[ya:yb, xa:xb].copy()
        rel_y0 = ln.line_ys[0] - ya
        rel_y4 = ln.line_ys[4] - ya
        owner_sub = own.owner_map[ya:yb, xa:xb]
        f_mask = build_foreign_mask(owner_sub, local_k, crop)
        # Also mask any non-owned dark chrome left of opening barline (e.g. close "Violine" label)
        staff_x0_in_crop = ln.staff_x0 - xa
        mask_x = max(0, int(round(staff_x0_in_crop - 0.35 * s)))
        mask_y = max(0, int(round(rel_y0 - 0.55 * s)))
        if mask_x > 0 and mask_y < crop.shape[0]:
            left_non_owned = (owner_sub[mask_y:, :mask_x] != local_k) & (crop[mask_y:, :mask_x] < 245)
            f_mask[mask_y:, :mask_x] |= left_non_owned
        crop[f_mask] = 255
        cut_clear_mask: np.ndarray | None = None
        if ln.is_half_left:
            cut_clear_mask = np.zeros(crop.shape, dtype=bool)
            _mask_next_bar_components(
                crop, ya, yb, xa, xb, ln, cur_slope, x_mid_s, line_band, foreign_mask=cut_clear_mask
            )
        return _PreparedCrop(
            ln=ln,
            crop=crop,
            sx0_in_crop=float(staff_x0_in_crop),
            rel_y0=float(rel_y0),
            rel_y4=float(rel_y4),
            src_ya=ya,
            src_yb=yb,
            src_xa=xa,
            src_xb=xb,
            local_system_index=local_k,
            music_x_offset=0,
            foreign_mask=f_mask,
            cut_clear_mask=cut_clear_mask,
            printed_bn_bbox_orig=printed_bn_tuple,
        )

    # Mid-line continuation: crop music cleanly right of the cut barline (or include
    # start_repeat / start-repeat half of repeat_both complete) and prepend an unclipped header.
    keep_start_repeat = (
        ln.start_barline_kind in ("repeat_start", "repeat_both") and ln.start_barline_x_left > 0.0
    )
    if keep_start_repeat:
        # The start repeat opens this line complete: begin just left of its first stroke,
        # stepping past the stroke's anti-aliased edge so no ink touches the cut.
        music_xa = max(0, int(np.floor(ln.start_barline_x_left)) - 1)
        for _ in range(max(1, int(round(0.25 * s)))):
            if music_xa <= 0 or not _edge_col_has_ink(
                src_page, own.owner_map, local_k, ya, yb, music_xa, ln, cur_slope, x_mid_s, line_band
            ):
                break
            music_xa -= 1
    else:
        cut_xr = ln.start_barline_x_right if ln.start_barline_x_right > 0.0 else (ln.x_start + max(1.0, 0.15 * s))
        music_xa = max(0, int(np.ceil(cut_xr)) + 1)
    if ln.is_half_left:
        music_xb = _half_left_right_edge_xb(
            src_page, own.owner_map, local_k, ya, yb, music_xa, ln, cur_slope, x_mid_s, line_band
        )
    else:
        right_edge = max(ln.x_end, ln.end_barline_x_right)
        base_xb = min(src_page.width, int(np.ceil(right_edge + max(2.0, 0.35 * s))))
        music_xb = base_xb
        max_r_ext = min(src_page.width, base_xb + max(4, int(round(8.0 * s))))
        while music_xb < max_r_ext and (
            (src_page.gray[ya:yb, music_xb - 1] < 200)
            & (own.owner_map[ya:yb, music_xb - 1] == local_k)
        ).any():
            music_xb += 1

    # Strip up to 4 cols of residual vertical cut-barline ink inside inter-line spaces
    # (only for plain/closing cuts; never strip a start_repeat opening the new line).
    if not keep_start_repeat:
        for _ in range(4):
            if music_xa + 4 >= music_xb:
                break
            allowed, local_lys = _allowed_staff_mask(ya, yb, music_xa, ln, cur_slope, x_mid_s, line_band)
            dark_rel = src_page.gray[ya:yb, music_xa] < 200
            out_r0 = max(0, int(np.floor(local_lys[0])) - 2)
            out_r1 = min(yb - ya, int(np.ceil(local_lys[4])) + 3)
            sp_dark_in_staff = int((dark_rel[out_r0:out_r1] & (~allowed[out_r0:out_r1])).sum())
            if sp_dark_in_staff == 0 and not (dark_rel & (~allowed)).any():
                break
            unmasked_in_staff = int((~allowed[out_r0:out_r1]).sum())
            tall_barline_edge = (
                unmasked_in_staff > 0
                and sp_dark_in_staff >= max(3, int(round(0.55 * unmasked_in_staff)))
            )
            # Only ink that stays in the crop counts: another staff's ink here is whitened anyway.
            # Staff-line pixels are not glyph ink either (on scans a line can sit a few px off its fit).
            kept_dark = (
                dark_rel
                & ~allowed
                & ~build_foreign_mask(own.owner_map[ya:yb, music_xa : music_xa + 1], local_k)[:, 0]
            )
            outside_dark = kept_dark[:out_r0].any() or kept_dark[out_r1:].any()
            if tall_barline_edge or (sp_dark_in_staff > 0 and not outside_dark):
                music_xa += 1
            else:
                break

        max_l_trim = min(music_xb - 4, music_xa + max(4, int(round(1.6 * s))))
        while music_xa < max_l_trim:
            allowed, local_lys = _allowed_staff_mask(ya, yb, music_xa, ln, cur_slope, x_mid_s, line_band)
            dark_rel = (src_page.gray[ya:yb, music_xa] < 200) & (~allowed) & (own.owner_map[ya:yb, music_xa] == local_k)
            if not dark_rel.any():
                break
            band_r0 = max(0, int(np.floor(local_lys[0] - 0.5 * s)))
            band_r1 = min(yb - ya, int(np.ceil(local_lys[4] + 0.5 * s)))
            inside_band_dark = dark_rel[band_r0:band_r1].any() if band_r1 > band_r0 else False
            if not inside_band_dark:
                music_xa += 1
            else:
                break

    music_crop = src_page.gray[ya:yb, music_xa:music_xb].copy()
    rel_y0 = ln.line_ys[0] - ya
    rel_y4 = ln.line_ys[4] - ya
    music_f_mask = build_foreign_mask(
        own.owner_map[ya:yb, music_xa:music_xb], local_k, src_page.gray[ya:yb, music_xa:music_xb]
    )
    music_crop[music_f_mask] = 255
    cut_clear_mask: np.ndarray | None = None
    if ln.is_half_left:
        cut_clear_mask = np.zeros(music_crop.shape, dtype=bool)
        _mask_next_bar_components(
            music_crop,
            ya,
            yb,
            music_xa,
            music_xb,
            ln,
            cur_slope,
            x_mid_s,
            line_band,
            foreign_mask=cut_clear_mask,
        )

    hdr_sys = find_recent_clef_key_header(ln, systems, page_map)
    hdr_page = page_map[hdr_sys.orig_page]
    hdr_own = ownership_by_page[hdr_sys.orig_page]
    hdr_local_k = local_idx_map[(hdr_sys.orig_page, hdr_sys.global_index)]
    hb = hdr_sys.header_bbox
    assert hb is not None

    nom_rel_lines = tuple(ly - ya for ly in ln.line_ys)
    seam_strip_w = min(36, music_crop.shape[1])
    seam_lines = _locate_local_staff_ys(music_crop[:, :seam_strip_w], nom_rel_lines, s)

    pad_left = max(4, int(round(1.15 * s)))
    hxa = max(0, int(round(hdr_sys.staff_x0 - pad_left)))
    hxb = min(hdr_page.width, int(np.ceil(hb.x1)) + 1)

    hdr_end_strip_x0 = max(hxa, int(round(hxb - min(2.0 * s, max(4.0, hxb - hxa)))))
    hdr_end_strip_x1 = min(hdr_page.width, hxb + max(4, int(round(0.45 * s))))
    hdr_end_ys = _locate_local_staff_ys(
        hdr_page.gray[:, hdr_end_strip_x0:hdr_end_strip_x1], hdr_sys.line_ys, s
    )
    dy_hdr = int(round(float(np.median([hdr_end_ys[k] - seam_lines[k] for k in range(5)]))))

    # Expand vertical bounds if needed so the prepended clef is NEVER clipped at top or bottom
    hdr_min_y = max(0, int(np.floor(hdr_end_ys[0] - 2.35 * s)))
    hdr_max_y = min(hdr_page.height, int(np.ceil(hdr_end_ys[4] + 2.35 * s)))
    # Owned header ink still touching an edge (a clef on a scan can start left of the found
    # staff start, or reach further up/down): widen until the edge is clear, within limits.
    def _owned_dark(y0: int, y1: int, x0: int, x1: int) -> bool:
        return bool(
            ((hdr_page.gray[y0:y1, x0:x1] < 200) & (hdr_own.owner_map[y0:y1, x0:x1] == hdr_local_k)).any()
        )

    ext = max(4, int(round(3.0 * s)))
    hxa_min = max(0, hxa - ext)
    while hxa > hxa_min and _owned_dark(hdr_min_y, hdr_max_y, hxa, hxa + 1):
        hxa -= 1
    y_min_lim = max(0, hdr_min_y - max(2, int(round(1.0 * s))))
    while hdr_min_y > y_min_lim and _owned_dark(hdr_min_y, hdr_min_y + 1, hxa, hxb):
        hdr_min_y -= 1
    y_max_lim = min(hdr_page.height, hdr_max_y + max(2, int(round(1.0 * s))))
    while hdr_max_y < y_max_lim and _owned_dark(hdr_max_y - 1, hdr_max_y, hxa, hxb):
        hdr_max_y += 1
    mh = music_crop.shape[0]
    rel_comb_top = min(0, hdr_min_y - dy_hdr)
    rel_comb_bot = max(mh, hdr_max_y - dy_hdr)
    comb_h = rel_comb_bot - rel_comb_top
    music_y_offset = -rel_comb_top

    hdr_w = max(1, hxb - hxa)
    src_y0 = max(0, hdr_min_y)
    src_y1 = min(hdr_page.height, hdr_max_y)
    dst_y0 = src_y0 - dy_hdr - rel_comb_top
    dst_y1 = dst_y0 + max(0, src_y1 - src_y0)

    hdr_patch_raw = hdr_page.gray[src_y0:src_y1, hxa:hxb].copy()
    hdr_f_sub = build_foreign_mask(
        hdr_own.owner_map[src_y0:src_y1, hxa:hxb], hdr_local_k, hdr_page.gray[src_y0:src_y1, hxa:hxb]
    )
    hdr_patch_raw[hdr_f_sub] = 255

    # Erase ONLY hdr_sys's printed bar number / disconnected above-staff text (never touch connected clef curl)
    hdr_clear_mask = np.zeros(hdr_patch_raw.shape, dtype=bool)
    if hdr_sys.printed_bar_number_bbox is not None:
        pbb = hdr_sys.printed_bar_number_bbox
        bx0 = max(0, int(np.floor(pbb.x0)) - 2 - hxa)
        bx1 = min(hdr_w, int(np.ceil(pbb.x1)) + 2 - hxa)
        by0 = max(0, int(np.floor(pbb.y0)) - 2 - src_y0)
        by1 = min(hdr_patch_raw.shape[0], int(np.ceil(pbb.y1)) + 2 - src_y0)
        if bx1 > bx0 and by1 > by0:
            hdr_clear_mask[by0:by1, bx0:bx1] = True
    rel_hdr_y0 = hdr_end_ys[0] - src_y0
    ab_bw = (hdr_patch_raw < 225).astype(np.uint8)
    n_hl, h_lbls, h_stats, _ = cv2.connectedComponentsWithStats(ab_bw, connectivity=8)
    clear_extra = np.zeros(hdr_patch_raw.shape, dtype=np.uint8)
    for lbl in range(1, n_hl):
        _, cy, _, ch, _ = [int(v) for v in h_stats[lbl]]
        # Strictly disconnected from staff line 0 (clef curl descends into y0; bar numbers sit above)
        if (cy + ch) <= rel_hdr_y0 - max(2, int(round(0.45 * s))):
            clear_extra[h_lbls == lbl] = 1
    if clear_extra.any():
        hdr_clear_mask |= cv2.dilate(clear_extra, np.ones((3, 3), np.uint8)) > 0
    hdr_patch_raw[hdr_clear_mask] = 255

    bridge_w = max(4, int(round(cfg.continuation_gap_after_key_s * s)))
    total_w = hdr_w + bridge_w + music_crop.shape[1]
    combined = np.full((comb_h, total_w), 255, dtype=np.uint8)
    if dst_y1 > dst_y0:
        combined[dst_y0:dst_y1, :hdr_w] = hdr_patch_raw
    combined[music_y_offset : music_y_offset + mh, hdr_w + bridge_w :] = music_crop

    hdr_ys_comb = tuple(hdr_end_ys[k] - dy_hdr - rel_comb_top for k in range(5))
    music_ys_comb = tuple(seam_lines[k] + music_y_offset for k in range(5))
    bridge_ys_comb = _draw_continuous_staff_bridge(
        combined,
        hdr_w,
        hdr_w + bridge_w,
        hdr_ys_comb,
        music_ys_comb,
        s,
        music_crop,
        music_y_offset,
    )
    staff_x0_in_crop = hdr_sys.staff_x0 - hxa
    return _PreparedCrop(
        ln=ln,
        crop=combined,
        sx0_in_crop=float(staff_x0_in_crop),
        rel_y0=float(music_ys_comb[0]),
        rel_y4=float(music_ys_comb[4]),
        src_ya=ya,
        src_yb=yb,
        src_xa=music_xa,
        src_xb=music_xb,
        local_system_index=local_k,
        music_x_offset=hdr_w + bridge_w,
        foreign_mask=music_f_mask,
        cut_clear_mask=cut_clear_mask,
        printed_bn_bbox_orig=None,
        music_y_offset=music_y_offset,
        hdr_orig_page=hdr_sys.orig_page,
        hdr_orig_system=hdr_sys.orig_system,
        hdr_local_system_index=hdr_local_k,
        hdr_src_ya=src_y0,
        hdr_src_yb=src_y1,
        hdr_src_xa=hxa,
        hdr_src_xb=hxb,
        hdr_dst_y0=dst_y0,
        hdr_dst_y1=dst_y1,
        hdr_w=hdr_w,
        bridge_w=bridge_w,
        hdr_clear_top_y=0,
        hdr_foreign_mask=hdr_f_sub,
        hdr_clear_mask=hdr_clear_mask,
        bridge_line_ys_rel=bridge_ys_comb,
        bridge_line_ys_start_rel=hdr_ys_comb,
        bridge_line_ys_end_rel=music_ys_comb,
    )


def _trim_prepared_whitespace(prep: _PreparedCrop, s: float) -> _PreparedCrop:
    """Trim pure blank white rows top/bottom while updating exact source provenance."""
    bw = prep.crop < CORE_INK_THRESHOLD
    active = np.where(bw.any(axis=1))[0]
    if len(active) == 0:
        return prep

    pad = max(2, int(round(0.15 * s)))
    y_top = max(0, int(active[0]) - pad)
    y_top = min(y_top, max(0, int(np.floor(prep.rel_y0 - 0.8 * s))))
    y_bot = min(prep.crop.shape[0], int(active[-1]) + 1 + pad)
    y_bot = max(y_bot, min(prep.crop.shape[0], int(np.ceil(prep.rel_y4 + 0.8 * s))))
    if y_bot <= y_top + 4 or (y_top == 0 and y_bot == prep.crop.shape[0]):
        return prep

    pre_m0 = prep.music_y_offset
    pre_m1 = pre_m0 + (prep.src_yb - prep.src_ya)
    keep_m0 = max(y_top, pre_m0)
    keep_m1 = min(y_bot, pre_m1)
    delta_m0 = max(0, keep_m0 - pre_m0)
    delta_m1 = max(delta_m0, keep_m1 - pre_m0)

    prep.crop = prep.crop[y_top:y_bot, :]
    prep.rel_y0 -= y_top
    prep.rel_y4 -= y_top
    prep.src_ya = prep.src_ya + delta_m0
    prep.src_yb = prep.src_ya + (delta_m1 - delta_m0)
    prep.foreign_mask = prep.foreign_mask[delta_m0:delta_m1, :]
    if prep.cut_clear_mask is not None:
        prep.cut_clear_mask = prep.cut_clear_mask[delta_m0:delta_m1, :]
    prep.music_y_offset = keep_m0 - y_top

    if prep.hdr_orig_page is not None:
        new_dst_y0 = max(0, prep.hdr_dst_y0 - y_top)
        new_dst_y1 = max(new_dst_y0, min(y_bot, prep.hdr_dst_y1) - y_top)
        delta_start = (new_dst_y0 + y_top) - prep.hdr_dst_y0
        keep_len = new_dst_y1 - new_dst_y0
        prep.hdr_src_ya = prep.hdr_src_ya + delta_start
        prep.hdr_src_yb = prep.hdr_src_ya + keep_len
        if prep.hdr_foreign_mask is not None and prep.hdr_foreign_mask.size > 0:
            prep.hdr_foreign_mask = prep.hdr_foreign_mask[delta_start : delta_start + keep_len, :]
        if prep.hdr_clear_mask is not None and prep.hdr_clear_mask.size > 0:
            prep.hdr_clear_mask = prep.hdr_clear_mask[delta_start : delta_start + keep_len, :]
        prep.hdr_dst_y0 = new_dst_y0
        prep.hdr_dst_y1 = new_dst_y1
        prep.hdr_clear_top_y = max(0, prep.hdr_clear_top_y - y_top)
        if prep.bridge_line_ys_rel is not None:
            prep.bridge_line_ys_rel = tuple(ly - y_top for ly in prep.bridge_line_ys_rel)
        if prep.bridge_line_ys_start_rel is not None:
            prep.bridge_line_ys_start_rel = tuple(ly - y_top for ly in prep.bridge_line_ys_start_rel)
        if prep.bridge_line_ys_end_rel is not None:
            prep.bridge_line_ys_end_rel = tuple(ly - y_top for ly in prep.bridge_line_ys_end_rel)

    return prep


def _ink_stack_layout(
    prepared: list[_PreparedCrop],
    cfg: Config,
    style: BarNumberStyle,
    avail_h_px: float,
) -> tuple[list[float], CompressFit]:
    """Line tops (unscaled px from the first line's top) for a page stacked by ink outline.

    Uses the composed crops themselves, plus the box of any bar number that will be added
    above a line start, so the clearance holds for everything that is drawn.
    """
    outlines: list[tuple[np.ndarray, np.ndarray]] = []
    sx0s = [int(round(prep.sx0_in_crop)) for prep in prepared]
    origin = max(sx0s)
    grid_w = origin + max(prep.crop.shape[1] - sx0 for prep, sx0 in zip(prepared, sx0s)) + 1
    for prep, sx0 in zip(prepared, sx0s):
        s = prep.ln.staff_space
        pad = max(1, int(round(cfg.compress_ink_hpad_s * s)))
        first, last = ink_outline(prep.crop < cfg.compress_ink_threshold, pad)
        if prep.ln.needs_bar_number:
            fs = style.font_height_s * s
            text_w = pymupdf.get_text_length(str(prep.ln.bar_start), fontname=style.fontname, fontsize=fs)
            bx0 = int(np.floor(prep.sx0_in_crop + style.dx_s * s - 0.2 * s)) - pad
            bx1 = int(np.ceil(prep.sx0_in_crop + style.dx_s * s + text_w + 0.2 * s)) + pad
            base_y = prep.rel_y0 - style.dy_above_y0_s * s
            lo, hi = max(0, bx0), min(len(first), bx1)
            if hi > lo:
                first[lo:hi] = np.minimum(first[lo:hi], base_y - 1.05 * fs)
                last[lo:hi] = np.maximum(last[lo:hi], base_y + 0.3 * fs)
        top_g = np.full(grid_w, 1.0e7, np.float32)
        bot_g = np.full(grid_w, -1.0e7, np.float32)
        shift = origin - sx0
        top_g[shift : shift + len(first)] = first
        bot_g[shift : shift + len(last)] = last
        outlines.append((top_g, bot_g))
    dists = [
        max(0.0, float(np.max(outlines[k][1] - outlines[k + 1][0]))) for k in range(len(prepared) - 1)
    ]
    s_med = float(np.mean([prep.ln.staff_space for prep in prepared]))
    fit = least_compression(
        dists, float(prepared[-1].crop.shape[0]), avail_h_px, cfg.normal_system_gap_s * s_med, cfg
    )
    tops = [0.0]
    for d in dists:
        tops.append(tops[-1] + d + fit.clearance_px)
    return tops, fit


def _flatten_strip_on_white(gray: np.ndarray) -> np.ndarray:
    """Opaque grayscale on white, with no alpha channel.

    Inserting these strips with a soft mask made PyMuPDF write a 1-bit /SMask
    whose /ColorSpace was the page's ICCBased profile. A soft mask must be
    DeviceGray, and Acrobat and poppler reject that file. The strip is ink on
    white, so the white is the background and no mask is required.
    """
    arr = np.asarray(gray)
    if arr.ndim == 2:
        flat = arr
    elif arr.ndim == 3 and arr.shape[2] == 4:
        bgr = arr[:, :, :3].astype(np.float32)
        alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
        flat_bgr = bgr * alpha + 255.0 * (1.0 - alpha)
        flat = cv2.cvtColor(np.clip(flat_bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    elif arr.ndim == 3 and arr.shape[2] == 2:
        channel = arr[:, :, 0].astype(np.float32)
        alpha = arr[:, :, 1].astype(np.float32) / 255.0
        flat = channel * alpha + 255.0 * (1.0 - alpha)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        flat = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"strip image has unexpected shape {getattr(arr, 'shape', None)}")
    if flat.dtype != np.uint8:
        flat = np.clip(np.rint(flat), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(flat)


def _gray_to_png_bytes(gray: np.ndarray) -> bytes:
    """Encode grayscale numpy array as lossless PNG bytes."""
    ok, buf = cv2.imencode(".png", gray)
    if not ok:
        raise RuntimeError("Failed to encode crop as PNG")
    return buf.tobytes()


def _composite_strips_darken(
    placements: list[tuple[pymupdf.Rect, np.ndarray]],
    px_per_pt_x: float,
    px_per_pt_y: float,
    scale: float,
) -> tuple[np.ndarray, pymupdf.Rect]:
    """Lay strips on white and keep the darker pixel wherever their boxes overlap.

    The result is one opaque grayscale image. It has no alpha channel, so the
    PDF image is written with no soft mask.
    """
    scale = max(float(scale), 1e-6)

    def _origin(rect: pymupdf.Rect) -> tuple[float, float]:
        return (rect.x0 * px_per_pt_x / scale, rect.y0 * px_per_pt_y / scale)

    origins = [_origin(rect) for rect, _arr in placements]
    ox = min(x for x, _y in origins)
    oy = min(y for _x, y in origins)
    pastes: list[tuple[int, int, np.ndarray]] = []
    for (rect, arr), (x, y) in zip(placements, origins):
        flat = _flatten_strip_on_white(arr)
        pastes.append((int(round(x - ox)), int(round(y - oy)), flat))
    width = max(ix + flat.shape[1] for ix, _iy, flat in pastes)
    height = max(iy + flat.shape[0] for _ix, iy, flat in pastes)
    canvas = np.full((height, width), 255, np.uint8)
    for ix, iy, flat in pastes:
        y0 = max(0, iy)
        x0 = max(0, ix)
        y1 = min(height, iy + flat.shape[0])
        x1 = min(width, ix + flat.shape[1])
        if y1 <= y0 or x1 <= x0:
            continue
        src = flat[y0 - iy : y0 - iy + (y1 - y0), x0 - ix : x0 - ix + (x1 - x0)]
        canvas[y0:y1, x0:x1] = np.minimum(canvas[y0:y1, x0:x1], src)
    comp_rect = pymupdf.Rect(
        ox * scale / px_per_pt_x,
        oy * scale / px_per_pt_y,
        (ox + width) * scale / px_per_pt_x,
        (oy + height) * scale / px_per_pt_y,
    )
    return canvas, comp_rect


def _page_plan_signature(plan: PagePlan, *, include_footer: bool) -> tuple:
    """Stable signature of a rendered PagePlan's geometry and content for incremental reuse."""
    return (
        plan.output_page if include_footer else 0,
        bool(plan.include_title),
        round(float(plan.scale), 4),
        round(float(plan.system_gap_px), 2),
        bool(plan.compressed),
        round(float(plan.compress_gap_frac), 4),
        tuple(
            (
                ln.orig_page,
                ln.orig_system,
                ln.global_system_index,
                ln.movement_index,
                ln.bar_start,
                ln.bar_end,
                bool(ln.is_half_left),
                bool(ln.is_continuation),
                bool(ln.needs_bar_number),
                round(float(ln.x_start), 2),
                round(float(ln.x_end), 2),
                ln.continuation_clef,
                int(ln.continuation_key),
            )
            for ln in plan.lines
        ),
    )


def _untouched_orig_page(
    plan: PagePlan,
    orig_page_systems: dict[int, list[System]],
) -> int | None:
    """Return orig_page if `plan` is a complete, unsplit original page in order, else None."""
    if not plan.lines or plan.compressed:
        return None
    if any(ln.is_half_left or ln.is_continuation for ln in plan.lines):
        return None
    orig_pg = plan.lines[0].orig_page
    if any(ln.orig_page != orig_pg for ln in plan.lines):
        return None
    page_syss = [sy for sy in orig_page_systems.get(orig_pg, []) if sy.measures]
    if not page_syss or len(plan.lines) != len(page_syss):
        return None
    for ln, sy in zip(plan.lines, page_syss):
        if ln.orig_system != sy.orig_system:
            return None
        if ln.global_system_index != sy.global_index:
            return None
    return orig_pg


def compose_output_pdf(
    pages: list[PageImage],
    systems: list[System],
    page_plans: list[PagePlan],
    header_library: dict[tuple[str, int], ClefKeyState],
    out_pdf_path: Path,
    cfg: Config = Config(),
    integrity_out: dict | None = None,
    ownership_by_page: dict[int, PageOwnership] | None = None,
    include_footer: bool = True,
    *,
    prev_pdf_path: Path | None = None,
    prev_page_plans: list[PagePlan] | None = None,
    prev_rendered_metrics: list[RenderedLineMetrics] | None = None,
    prev_flagged_crossings: list[FlaggedCrossing] | None = None,
) -> tuple[list[RenderedLineMetrics], list[FlaggedCrossing], float]:
    """Compose, verify pixel-by-pixel, and atomically write the repaginated iPad portrait PDF.

    When `prev_pdf_path` and `prev_page_plans` match any unchanged output pages, copies those
    pages directly instead of re-cropping and re-verifying them.
    Returns (rendered_line_metrics, flagged_crossings, max_staff_x0_dev_px).
    """
    page_map = {p.page_number: p for p in pages}
    music_pages = [p for p in pages if not p.is_title_page]
    ref_page = music_pages[0] if music_pages else pages[0]
    page_w_pt = ref_page.page_width_pt
    page_h_pt = ref_page.page_height_pt
    px_per_pt_x = ref_page.width / page_w_pt
    px_per_pt_y = ref_page.height / page_h_pt

    sys_by_idx = {s.global_index: s for s in systems}
    page_sys_map: dict[int, list[System]] = {}
    for s in sorted(systems, key=lambda item: (item.orig_page, item.orig_system)):
        page_sys_map.setdefault(s.orig_page, []).append(s)
    local_idx_map: dict[tuple[int, int], int] = {
        (s.orig_page, s.global_index): k
        for pg_syss in page_sys_map.values()
        for k, s in enumerate(pg_syss)
    }
    if ownership_by_page is None:
        ownership_by_page = {
            p.page_number: compute_page_staff_ownership(p, page_sys_map.get(p.page_number, []))
            for p in pages
            if p.page_number in page_sys_map
        }

    all_sx0 = [s.staff_x0 for s in systems]
    target_staff_x0_px = float(np.median(all_sx0)) if all_sx0 else cfg.left_margin_frac * ref_page.width
    bar_num_style: BarNumberStyle = measure_bar_number_style(systems, pages=pages)

    prev_sig_index: dict[tuple, int] = {}
    prev_metrics_by_page: dict[int, list[RenderedLineMetrics]] = {}
    prev_fc_by_page: dict[int, list[FlaggedCrossing]] = {}
    prev_doc: pymupdf.Document | None = None
    if (
        prev_pdf_path is not None
        and prev_pdf_path.is_file()
        and prev_page_plans is not None
        and prev_rendered_metrics is not None
    ):
        for rm_item in prev_rendered_metrics:
            prev_metrics_by_page.setdefault(rm_item.output_page, []).append(rm_item)
        for fc_item in prev_flagged_crossings or ():
            prev_fc_by_page.setdefault(fc_item.output_page, []).append(fc_item)
        for idx_p, prev_pl in enumerate(prev_page_plans):
            sig = _page_plan_signature(prev_pl, include_footer=include_footer)
            if sig not in prev_sig_index:
                prev_sig_index[sig] = idx_p
        prev_doc = pymupdf.open(str(prev_pdf_path))

    out_doc = pymupdf.open()
    rendered_metrics: list[RenderedLineMetrics] = []
    flagged_crossings: list[FlaggedCrossing] = []
    pasted_records: list[PastedLineRecord] = []
    footer_rects_by_page: dict[int, tuple[float, float, float, float]] = {}
    max_x_dev_px = 0.0
    reused_pages: set[int] = set()
    reused_line_count = 0

    orig_page_systems: dict[int, list[System]] = {}
    for sy in sorted(systems, key=lambda item: (item.orig_page, item.orig_system)):
        orig_page_systems.setdefault(sy.orig_page, []).append(sy)

    try:
        for plan in page_plans:
            cur_sig = _page_plan_signature(plan, include_footer=include_footer)
            prev_idx = prev_sig_index.get(cur_sig)
            if prev_doc is not None and prev_idx is not None and 0 <= prev_idx < len(prev_doc):
                prev_page_no = prev_page_plans[prev_idx].output_page  # type: ignore[index]
                cached_ms = prev_metrics_by_page.get(prev_page_no, [])
                if len(cached_ms) == len(plan.lines):
                    out_doc.insert_pdf(prev_doc, from_page=prev_idx, to_page=prev_idx)
                    pg_x0s = [m.rendered_staff_x0 for m in cached_ms]
                    if pg_x0s:
                        dev = max(pg_x0s) - min(pg_x0s)
                        if dev > max_x_dev_px:
                            max_x_dev_px = dev
                    for rm_item in cached_ms:
                        rendered_metrics.append(replace(rm_item, output_page=plan.output_page))
                        reused_line_count += 1
                    for fc_item in prev_fc_by_page.get(prev_page_no, []):
                        flagged_crossings.append(replace(fc_item, output_page=plan.output_page))
                    reused_pages.add(plan.output_page)
                    continue

            untouched_pg = _untouched_orig_page(plan, orig_page_systems)
            if untouched_pg is not None and untouched_pg in page_map:
                src_pg = page_map[untouched_pg]
                out_page = out_doc.new_page(width=page_w_pt, height=page_h_pt)
                src_rect = pymupdf.Rect(0.0, 0.0, float(page_w_pt), float(page_h_pt))
                out_page.insert_image(
                    src_rect,
                    stream=_gray_to_png_bytes(src_pg.gray),
                    alpha=0,
                    keep_proportion=True,
                )
                plan.scale = 1.0
                sx_ratio = page_w_pt / max(1.0, float(src_pg.width))
                sy_ratio = page_h_pt / max(1.0, float(src_pg.height))
                fit_scale = min(sx_ratio, sy_ratio)
                img_w_pt = float(src_pg.width) * fit_scale
                img_h_pt = float(src_pg.height) * fit_scale
                off_x_pt = 0.5 * (page_w_pt - img_w_pt)
                off_y_pt = 0.5 * (page_h_pt - img_h_pt)
                pg_x0s = [ln.staff_x0 for ln in plan.lines]
                if pg_x0s:
                    dev = max(pg_x0s) - min(pg_x0s)
                    if dev > max_x_dev_px:
                        max_x_dev_px = dev
                line_positions_for_bn: list[tuple[LineSlice, float, float]] = []
                for idx_l, ln in enumerate(plan.lines):
                    rendered_metrics.append(
                        RenderedLineMetrics(
                            output_page=plan.output_page,
                            line_index=idx_l + 1,
                            orig_page=ln.orig_page,
                            orig_system=ln.orig_system,
                            bar_start=ln.bar_start,
                            bar_end=ln.bar_end,
                            rendered_staff_x0=round(ln.staff_x0, 3),
                            rendered_width=round(max(1.0, ln.staff_x1 - ln.staff_x0), 2),
                            is_half_left=False,
                            is_continuation=False,
                            added_bar_number=ln.bar_start if (ln.needs_bar_number and cfg.include_bar_numbers) else None,
                        )
                    )
                    reused_line_count += 1
                    out_sx0_px = (off_x_pt + ln.staff_x0 * fit_scale) * px_per_pt_x
                    out_y0_px = (off_y_pt + ln.line_ys[0] * fit_scale) * px_per_pt_y
                    line_positions_for_bn.append((ln, out_sx0_px, out_y0_px))
                if cfg.include_bar_numbers:
                    draw_missing_bar_numbers(
                        out_page=out_page,
                        line_positions=line_positions_for_bn,
                        scale=1.0,
                        px_per_pt_x=px_per_pt_x,
                        px_per_pt_y=px_per_pt_y,
                        style=bar_num_style,
                    )
                reused_pages.add(plan.output_page)
                continue

            out_page = out_doc.new_page(width=page_w_pt, height=page_h_pt)
            scale = plan.scale
            cur_y_px = cfg.top_margin_frac * ref_page.height

            prepared: list[_PreparedCrop] = []
            for ln in plan.lines:
                flagged_crossings.extend(_detect_cut_crossings(page_map[ln.orig_page], ln, plan.output_page))
                prep = _compose_line_crop(
                    ln=ln,
                    systems=systems,
                    sys_by_idx=sys_by_idx,
                    local_idx_map=local_idx_map,
                    ownership_by_page=ownership_by_page,
                    page_map=page_map,
                    cfg=cfg,
                )
                prep = _trim_prepared_whitespace(prep, ln.staff_space)
                prepared.append(prep)

            safe_left_px = max(4.0, 0.015 * ref_page.width)
            safe_right_px = ref_page.width - safe_left_px
            printable_w_px = max(1.0, safe_right_px - safe_left_px)
            max_crop_w = max((float(item.crop.shape[1]) for item in prepared), default=1.0)
            if max_crop_w * scale > printable_w_px:
                scale = min(scale, printable_w_px / max_crop_w)
                plan.scale = round(scale, 4)

            # Enforce strictly non-overlapping spacing above bottom margin
            usable_bot_px = ref_page.height * (1.0 - cfg.bottom_margin_frac)
            avail_h_px = max(1.0, usable_bot_px - cur_y_px)
            sum_raw_h = float(sum(item.crop.shape[0] for item in prepared))
            min_gap_px = 1.5 if len(prepared) > 1 else 0.0
            min_gaps_total = max(0, len(prepared) - 1) * min_gap_px
            total_scaled_h = sum_raw_h * scale
            ink_tops: list[float] | None = None
            page_top_px = cur_y_px
            if plan.compressed and prepared:
                # Compressed page: stack by ink outline, least compression measured on the real crops
                ink_tops, fit = _ink_stack_layout(prepared, cfg, bar_num_style, avail_h_px)
                if not fit.fits:
                    raise ImageIntegrityError(
                        f"Output p{plan.output_page}: compressed lines exceed usable height even at the "
                        f"limits ({fit.scale * 100:.1f}% < {cfg.min_scale * 100:.0f}% with gaps at "
                        f"{cfg.compress_min_gap_frac * 100:.0f}%)."
                    )
                scale = fit.scale
                plan.scale = round(scale, 4)
                plan.system_gap_px = round(fit.clearance_px, 2)
                plan.compress_gap_frac = round(fit.gap_frac, 4)
                plan.scale_reason = (
                    f"{plan.compression_note}; scaled {len(prepared)} lines to {int(round(scale * 100))}%"
                    if scale < 1.0 - 1e-6
                    else ""
                )
                total_scaled_h = (ink_tops[-1] + prepared[-1].crop.shape[0]) * scale
            elif total_scaled_h + min_gaps_total > avail_h_px:
                needed_scale = (avail_h_px - min_gaps_total) / max(1.0, sum_raw_h)
                floor_scale = (
                    min(cfg.manual_min_scale, scale) - 0.05
                    if plan.allow_below_min_scale
                    else cfg.min_scale
                )
                if needed_scale < floor_scale - 1e-6:
                    raise ImageIntegrityError(
                        f"Output p{plan.output_page} lines exceed usable height even at min_scale "
                        f"({needed_scale * 100:.1f}% < {floor_scale * 100:.0f}%)."
                    )
                scale = min(scale, needed_scale)
                plan.scale = round(scale, 4)
                if not plan.scale_reason:
                    plan.scale_reason = "scaled to fit trimmed crops without overlap"
                total_scaled_h = sum_raw_h * scale

            if ink_tops is not None:
                gap_px = plan.system_gap_px * scale
            elif len(prepared) > 1:
                avail_gap_total = max(min_gaps_total, avail_h_px - total_scaled_h)
                gap_px = max(
                    min_gap_px,
                    min(plan.system_gap_px * scale, avail_gap_total / (len(prepared) - 1)),
                )
            else:
                gap_px = 0.0

            page_x0s: list[float] = []
            line_positions_for_bn: list[tuple[LineSlice, float, float]] = []
            pending_records: list[PastedLineRecord] = []
            placements: list[tuple[pymupdf.Rect, np.ndarray]] = []
            for idx_l, prep in enumerate(prepared):
                ln = prep.ln
                if ink_tops is not None:
                    cur_y_px = page_top_px + ink_tops[idx_l] * scale
                disp_w = prep.crop.shape[1] * scale
                disp_h = prep.crop.shape[0] * scale
                x_left_px = target_staff_x0_px - prep.sx0_in_crop * scale
                if x_left_px < safe_left_px:
                    x_left_px = safe_left_px
                if x_left_px + disp_w > safe_right_px:
                    x_left_px = max(safe_left_px, safe_right_px - disp_w)
                realized_sx0_px = x_left_px + prep.sx0_in_crop * scale
                page_x0s.append(realized_sx0_px)

                rect_tuple = (
                    x_left_px / px_per_pt_x,
                    cur_y_px / px_per_pt_y,
                    (x_left_px + disp_w) / px_per_pt_x,
                    (cur_y_px + disp_h) / px_per_pt_y,
                )
                rect = pymupdf.Rect(*rect_tuple)
                placements.append((rect, prep.crop))
                rendered_y0_px = cur_y_px + prep.rel_y0 * scale
                line_positions_for_bn.append((ln, realized_sx0_px, rendered_y0_px))

                pending_records.append(
                    PastedLineRecord(
                        output_page=plan.output_page,
                        line_index=idx_l + 1,
                        orig_page=ln.orig_page,
                        orig_system=ln.orig_system,
                        local_system_index=prep.local_system_index,
                        global_system_index=ln.global_system_index,
                        bar_start=ln.bar_start,
                        bar_end=ln.bar_end,
                        scale=scale,
                        is_continuation=ln.is_continuation,
                        dest_rect_pt=rect_tuple,
                        src_ya=prep.src_ya,
                        src_yb=prep.src_yb,
                        src_xa=prep.src_xa,
                        src_xb=prep.src_xb,
                        crop_shape=(int(prep.crop.shape[0]), int(prep.crop.shape[1])),
                        music_x_offset=prep.music_x_offset,
                        music_y_offset=prep.music_y_offset,
                        foreign_mask=prep.foreign_mask,
                        cut_clear_mask=prep.cut_clear_mask,
                        needs_bar_number=bool(ln.needs_bar_number and cfg.include_bar_numbers),
                        is_half_left=ln.is_half_left,
                        start_barline_x_left=ln.start_barline_x_left,
                        start_barline_x_right=ln.start_barline_x_right,
                        start_barline_kind=ln.start_barline_kind,
                        end_barline_x_left=ln.end_barline_x_left,
                        end_barline_x_right=ln.end_barline_x_right,
                        end_barline_kind=ln.end_barline_kind,
                        printed_bn_bbox_orig=prep.printed_bn_bbox_orig,
                        hdr_orig_page=prep.hdr_orig_page,
                        hdr_orig_system=prep.hdr_orig_system,
                        hdr_local_system_index=prep.hdr_local_system_index,
                        hdr_src_ya=prep.hdr_src_ya,
                        hdr_src_yb=prep.hdr_src_yb,
                        hdr_src_xa=prep.hdr_src_xa,
                        hdr_src_xb=prep.hdr_src_xb,
                        hdr_dst_y0=prep.hdr_dst_y0,
                        hdr_dst_y1=prep.hdr_dst_y1,
                        hdr_w=prep.hdr_w,
                        bridge_w=prep.bridge_w,
                        hdr_clear_top_y=prep.hdr_clear_top_y,
                        hdr_foreign_mask=prep.hdr_foreign_mask,
                        hdr_clear_mask=prep.hdr_clear_mask,
                        bridge_line_ys_rel=prep.bridge_line_ys_rel,
                        bridge_line_ys_start_rel=prep.bridge_line_ys_start_rel,
                        bridge_line_ys_end_rel=prep.bridge_line_ys_end_rel,
                        ink_stacked=ink_tops is not None,
                    )
                )

                rendered_metrics.append(
                    RenderedLineMetrics(
                        output_page=plan.output_page,
                        line_index=idx_l + 1,
                        orig_page=ln.orig_page,
                        orig_system=ln.orig_system,
                        bar_start=ln.bar_start,
                        bar_end=ln.bar_end,
                        rendered_staff_x0=round(realized_sx0_px, 3),
                        rendered_width=round(disp_w, 2),
                        is_half_left=ln.is_half_left,
                        is_continuation=ln.is_continuation,
                        added_bar_number=ln.bar_start if (ln.needs_bar_number and cfg.include_bar_numbers) else None,
                    )
                )
                cur_y_px += disp_h + gap_px

            if placements:
                # Keep each strip in the file so the engraving check can still read it,
                # then cover the page with one opaque darken composite. The composite
                # is what is seen: white from a later strip cannot hide earlier ink,
                # and no soft mask is written.
                for rect, crop in placements:
                    out_page.insert_image(
                        rect,
                        stream=_gray_to_png_bytes(_flatten_strip_on_white(crop)),
                        alpha=0,
                        keep_proportion=True,
                    )
                canvas, comp_rect = _composite_strips_darken(
                    placements, px_per_pt_x, px_per_pt_y, scale
                )
                out_page.insert_image(
                    comp_rect,
                    stream=_gray_to_png_bytes(canvas),
                    alpha=0,
                    keep_proportion=False,
                )

            if page_x0s:
                dev = max(page_x0s) - min(page_x0s)
                if dev > max_x_dev_px:
                    max_x_dev_px = dev

            if cfg.include_bar_numbers:
                placed_bn_pts = draw_missing_bar_numbers(
                    out_page=out_page,
                    line_positions=line_positions_for_bn,
                    scale=scale,
                    px_per_pt_x=px_per_pt_x,
                    px_per_pt_y=px_per_pt_y,
                    style=bar_num_style,
                )
            else:
                placed_bn_pts = {}
            for idx_l, rec in enumerate(pending_records):
                rec.bn_point_pt = placed_bn_pts.get(idx_l)
                pasted_records.append(rec)

            if include_footer:
                # Small light-grey per-page footer strictly inside the bottom margin below music
                scale_pct_int = int(round(scale * 100.0))
                footer_text = f"p. {plan.output_page} \u00b7 {scale_pct_int}%"
                footer_font_pt = max(6.5, 0.0115 * page_h_pt)
                text_w_pt = pymupdf.get_text_length(footer_text, fontname="helv", fontsize=footer_font_pt)
                footer_x_pt = 0.5 * (page_w_pt - text_w_pt)
                last_music_bot_px = (cur_y_px - gap_px) if prepared else (cfg.top_margin_frac * ref_page.height)
                last_music_bot_pt = last_music_bot_px / px_per_pt_y
                footer_baseline_pt = min(
                    page_h_pt * 0.985,
                    max(
                        last_music_bot_pt + footer_font_pt + 4.0,
                        (ref_page.height * (1.0 - 0.35 * cfg.bottom_margin_frac)) / px_per_pt_y,
                    ),
                )
                out_page.insert_text(
                    pymupdf.Point(footer_x_pt, footer_baseline_pt),
                    footer_text,
                    fontname="helv",
                    fontsize=footer_font_pt,
                    color=(0.58, 0.58, 0.58),
                )
                footer_rects_by_page[plan.output_page] = (
                    footer_x_pt,
                    footer_baseline_pt - footer_font_pt * 1.05,
                    footer_x_pt + text_w_pt,
                    footer_baseline_pt + footer_font_pt * 0.25,
                )

        out_doc.set_metadata(
            {
                "producer": "Page Turner",
                "creator": "Page Turner",
                "creationDate": "",
                "modDate": "",
            }
        )
        pdf_bytes = out_doc.tobytes(deflate=True, garbage=3, no_new_id=True)
    finally:
        out_doc.close()
        if prev_doc is not None:
            prev_doc.close()

    integrity_summary = verify_image_integrity(
        pdf_bytes=pdf_bytes,
        pages=pages,
        systems=systems,
        ownership_by_page=ownership_by_page,
        pasted_records=pasted_records,
        footer_rects_by_page=footer_rects_by_page,
        px_per_pt_x=px_per_pt_x,
        px_per_pt_y=px_per_pt_y,
        reused_pages=reused_pages,
        include_bar_numbers=cfg.include_bar_numbers,
    )
    if reused_line_count:
        integrity_summary["verified_lines"] = int(integrity_summary.get("verified_lines", 0)) + reused_line_count
        integrity_summary["reused_lines"] = reused_line_count
    if integrity_out is not None:
        integrity_out.update(integrity_summary)

    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    out_pdf_path.write_bytes(pdf_bytes)
    return (rendered_metrics, flagged_crossings, float(max_x_dev_px))
