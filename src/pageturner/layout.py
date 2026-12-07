"""Step 5: Image slicing, stray-ink removal, crossing detection, continuation headers, and PDF composition."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf

from pageturner.barnumbers import BarNumberStyle, draw_missing_bar_numbers, measure_bar_number_style
from pageturner.config import Config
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


def _clean_stray_neighbor_ink(
    crop: np.ndarray,
    rel_y0: float,
    rel_y4: float,
    s: float,
) -> np.ndarray:
    """Remove ink components belonging to adjacent systems above or below."""
    out = crop.copy()
    ch, cw = out.shape
    bw = (out < 210).astype(np.uint8) * 255
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)

    safe_top = rel_y0 - 2.3 * s
    safe_bot = rel_y4 + 2.0 * s
    for lbl in range(1, num_labels):
        cx, cy, c_w, c_h, area = [int(v) for v in stats[lbl]]
        touches_top = cy <= 1
        touches_bot = (cy + c_h) >= (ch - 2)
        comp_cy = cy + 0.5 * c_h
        # Remove border-touching components sitting outside the system's vertical ownership band
        if touches_top and comp_cy < safe_top and (cy + c_h) < rel_y0 - 0.35 * s:
            out[labels == lbl] = 255
        elif touches_bot and comp_cy > safe_bot and cy > rel_y4 + 0.35 * s:
            out[labels == lbl] = 255
    return out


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


def _lookup_header(
    ln: LineSlice,
    header_library: dict[tuple[str, int], ClefKeyState],
) -> ClefKeyState | None:
    """Find best matching engraved (clef, key) header from the original score."""
    key = (ln.continuation_clef, ln.continuation_key)
    if key in header_library:
        return header_library[key]
    for (c, _), st in header_library.items():
        if c == ln.continuation_clef:
            return st
    return next(iter(header_library.values()), None)


def _draw_continuous_staff_bridge(
    canvas: np.ndarray,
    x_start: int,
    x_end: int,
    line_ys_rel: tuple[float, ...],
    s: float,
    ref_patch: np.ndarray,
) -> None:
    """Bridge the small gap between continuation header and first bar with matching staff lines."""
    if x_end <= x_start:
        return
    h = canvas.shape[0]
    thickness = max(1, int(round(0.085 * s)))
    # Sample median ink intensity of staff lines from ref_patch
    line_vals: list[int] = []
    for ly in line_ys_rel:
        ri = max(0, min(ref_patch.shape[0] - 1, int(round(ly))))
        row_min = int(np.percentile(ref_patch[ri, :], 15))
        line_vals.append(min(110, max(10, row_min)))
    ink_val = int(np.median(line_vals)) if line_vals else 35

    for ly in line_ys_rel:
        yc = int(round(ly))
        y0 = max(0, yc - thickness // 2)
        y1 = min(h, y0 + thickness)
        canvas[y0:y1, x_start:x_end] = ink_val


def _compose_line_crop(
    ln: LineSlice,
    page_map: dict[int, PageImage],
    header_library: dict[tuple[str, int], ClefKeyState],
    cfg: Config,
) -> tuple[np.ndarray, float, float, float]:
    """Extract and optionally prepend continuation header for one LineSlice.

    Returns (crop_gray, staff_x0_in_crop, rel_y0, rel_y4).
    """
    src_page = page_map[ln.orig_page]
    s = ln.staff_space
    # Tight vertical window around crop_y0..crop_y1
    ya = max(0, int(round(ln.crop_y0)))
    yb = min(src_page.height, int(round(ln.crop_y1)))
    if not ln.is_continuation:
        # Include enough left margin for printed bar numbers, and for instrument labels on bar 1
        pad_left_s = 7.2 if (ln.bar_start == 1 and not ln.is_continuation) else 1.8
        pad_left = max(4, int(round(pad_left_s * s)))
        xa = max(0, int(round(ln.x_start - pad_left)))
        xb = min(src_page.width, int(round(ln.x_end + max(3, int(round(0.35 * s))))))
        crop = src_page.gray[ya:yb, xa:xb].copy()
        rel_y0 = ln.line_ys[0] - ya
        rel_y4 = ln.line_ys[4] - ya
        crop = _clean_stray_neighbor_ink(crop, rel_y0, rel_y4, s)
        staff_x0_in_crop = ln.staff_x0 - xa
        return (crop, float(staff_x0_in_crop), float(rel_y0), float(rel_y4))

    # Mid-line continuation: crop music starting just before the first barline content
    # (right of the cut barline), and prepend original engraved clef + key signature.
    music_xa = max(0, int(round(ln.x_start + max(1, int(round(0.15 * s))))))
    music_xb = min(src_page.width, int(round(ln.x_end + max(3, int(round(0.35 * s))))))
    music_crop = src_page.gray[ya:yb, music_xa:music_xb].copy()
    rel_y0 = ln.line_ys[0] - ya
    rel_y4 = ln.line_ys[4] - ya
    music_crop = _clean_stray_neighbor_ink(music_crop, rel_y0, rel_y4, s)

    hdr_state = _lookup_header(ln, header_library)
    if hdr_state is None or hdr_state.header_bbox is None:
        return (music_crop, 0.0, float(rel_y0), float(rel_y4))

    hdr_page = page_map[hdr_state.source_page]
    hb = hdr_state.header_bbox
    pad_left = max(4, int(round(1.4 * s)))
    hxa = max(0, int(round(hb.x0 - pad_left)))
    hxb = min(hdr_page.width, int(round(hb.x1)))
    hdr_y0_ref = hdr_state.staff_line_ys[0]
    # Vertical shift so hdr_state's line_ys[0] aligns exactly to music_crop's rel_y0
    hya = int(round(hdr_y0_ref - rel_y0))
    hyb = hya + music_crop.shape[0]

    hdr_patch = np.full((music_crop.shape[0], hxb - hxa), 255, dtype=np.uint8)
    src_y0 = max(0, hya)
    src_y1 = min(hdr_page.height, hyb)
    dst_y0 = src_y0 - hya
    dst_y1 = dst_y0 + (src_y1 - src_y0)
    if src_y1 > src_y0 and hxb > hxa:
        hdr_patch[dst_y0:dst_y1, :] = hdr_page.gray[src_y0:src_y1, hxa:hxb]

    # Erase any printed bar number inside hdr_patch above y0 (we render the true continuation bar number later)
    hdr_patch[: max(0, int(round(rel_y0 - 1.3 * s))), :] = 255
    hdr_patch = _clean_stray_neighbor_ink(hdr_patch, rel_y0, rel_y4, s)

    bridge_w = max(4, int(round(cfg.continuation_gap_after_key_s * s)))
    total_w = hdr_patch.shape[1] + bridge_w + music_crop.shape[1]
    combined = np.full((music_crop.shape[0], total_w), 255, dtype=np.uint8)
    combined[:, : hdr_patch.shape[1]] = hdr_patch
    combined[:, hdr_patch.shape[1] + bridge_w :] = music_crop

    rel_lines = tuple(ly - ya for ly in ln.line_ys)
    _draw_continuous_staff_bridge(
        combined,
        hdr_patch.shape[1] - 1,
        hdr_patch.shape[1] + bridge_w + 1,
        rel_lines,
        s,
        music_crop,
    )
    staff_x0_in_crop = hb.x0 - hxa
    return (combined, float(staff_x0_in_crop), float(rel_y0), float(rel_y4))


def _trim_vertical_whitespace(
    crop: np.ndarray,
    rel_y0: float,
    rel_y4: float,
    s: float,
    keep_top_full: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Trim pure blank whitespace rows while preserving all bar numbers and markings."""
    bw = crop < 225
    row_has = bw.any(axis=1)
    active = np.where(row_has)[0]
    if len(active) == 0:
        return (crop, rel_y0, rel_y4)

    pad = max(2, int(round(0.20 * s)))
    if keep_top_full:
        y_top = 0
    else:
        y_top = max(0, int(active[0]) - pad)
        y_top = min(y_top, max(0, int(round(rel_y0 - 1.8 * s))))
    y_bot = min(crop.shape[0], int(active[-1]) + pad)
    y_bot = max(y_bot, min(crop.shape[0], int(round(rel_y4 + 1.4 * s))))

    if y_bot <= y_top + 4:
        return (crop, rel_y0, rel_y4)
    trimmed = crop[y_top:y_bot, :]
    return (trimmed, rel_y0 - y_top, rel_y4 - y_top)


def _gray_to_png_bytes(gray: np.ndarray) -> bytes:
    """Encode grayscale numpy array as lossless PNG bytes."""
    ok, buf = cv2.imencode(".png", gray)
    if not ok:
        raise RuntimeError("Failed to encode crop as PNG")
    return buf.tobytes()


def compose_output_pdf(
    pages: list[PageImage],
    systems: list[System],
    page_plans: list[PagePlan],
    header_library: dict[tuple[str, int], ClefKeyState],
    out_pdf_path: Path,
    cfg: Config = Config(),
) -> tuple[list[RenderedLineMetrics], list[FlaggedCrossing], float]:
    """Compose and write the repaginated iPad portrait PDF.

    Returns (rendered_line_metrics, flagged_crossings, max_staff_x0_dev_px).
    """
    page_map = {p.page_number: p for p in pages}
    music_pages = [p for p in pages if not p.is_title_page]
    ref_page = music_pages[0] if music_pages else pages[0]
    page_w_pt = ref_page.page_width_pt
    page_h_pt = ref_page.page_height_pt
    px_per_pt_x = ref_page.width / page_w_pt
    px_per_pt_y = ref_page.height / page_h_pt

    # Compute target staff_x0 in pixels on output pages from median normal line staff_x0
    all_sx0 = [s.staff_x0 for s in systems]
    target_staff_x0_px = float(np.median(all_sx0)) if all_sx0 else cfg.left_margin_frac * ref_page.width
    bar_num_style: BarNumberStyle = measure_bar_number_style(systems)

    out_doc = pymupdf.open()
    rendered_metrics: list[RenderedLineMetrics] = []
    flagged_crossings: list[FlaggedCrossing] = []
    max_x_dev_px = 0.0

    for plan in page_plans:
        out_page = out_doc.new_page(width=page_w_pt, height=page_h_pt)
        scale = plan.scale
        cur_y_px = cfg.top_margin_frac * ref_page.height

        # Optional title block on output page 1
        if plan.include_title and pages[0].is_title_page and pages[0].title_bbox is not None:
            tb = pages[0].title_bbox
            title_crop = pages[0].gray[
                int(round(tb.y0)) : int(round(tb.y1)),
                int(round(tb.x0)) : int(round(tb.x1)),
            ]
            max_th = cfg.title_block_max_frac * ref_page.height
            t_scale = min(1.0, max_th / max(1.0, float(title_crop.shape[0])))
            disp_w_px = title_crop.shape[1] * t_scale
            disp_h_px = title_crop.shape[0] * t_scale
            x_center_px = 0.5 * (ref_page.width - disp_w_px)
            rect = pymupdf.Rect(
                x_center_px / px_per_pt_x,
                cur_y_px / px_per_pt_y,
                (x_center_px + disp_w_px) / px_per_pt_x,
                (cur_y_px + disp_h_px) / px_per_pt_y,
            )
            out_page.insert_image(rect, stream=_gray_to_png_bytes(title_crop), keep_proportion=True)
            s_ref = plan.lines[0].staff_space if plan.lines else 14.0
            cur_y_px += disp_h_px + cfg.title_to_music_gap_s * s_ref

        # Prepare all cropped lines for this page
        prepared: list[tuple[LineSlice, np.ndarray, float, float, float]] = []
        for idx_l, ln in enumerate(plan.lines):
            flagged_crossings.extend(_detect_cut_crossings(page_map[ln.orig_page], ln, plan.output_page))
            crop, sx0_in_crop, rel_y0, rel_y4 = _compose_line_crop(
                ln, page_map, header_library, cfg
            )
            keep_top = (idx_l == 0) or (ln.bar_start == 1 and not ln.is_continuation)
            crop, rel_y0, rel_y4 = _trim_vertical_whitespace(
                crop, rel_y0, rel_y4, ln.staff_space, keep_top_full=keep_top
            )
            prepared.append((ln, crop, sx0_in_crop, rel_y0, rel_y4))

        # Recompute exact vertical spacing so all scaled lines fit cleanly inside page bounds
        usable_bot_px = ref_page.height * (1.0 - cfg.bottom_margin_frac)
        total_scaled_h = sum(item[1].shape[0] * scale for item in prepared)
        if len(prepared) > 1:
            avail_gap_total = max(0.0, (usable_bot_px - cur_y_px) - total_scaled_h)
            gap_px = min(plan.system_gap_px * scale, avail_gap_total / (len(prepared) - 1))
        else:
            gap_px = 0.0

        # Place every line with exact staff_x0 registration
        page_x0s: list[float] = []
        line_positions_for_bn: list[tuple[LineSlice, float, float]] = []
        for idx_l, (ln, crop, sx0_in_crop, rel_y0, _) in enumerate(prepared):
            disp_w = crop.shape[1] * scale
            disp_h = crop.shape[0] * scale
            # Align scaled staff_x0 exactly to target_staff_x0_px
            x_left_px = target_staff_x0_px - sx0_in_crop * scale
            realized_sx0_px = x_left_px + sx0_in_crop * scale
            page_x0s.append(realized_sx0_px)

            rect = pymupdf.Rect(
                x_left_px / px_per_pt_x,
                cur_y_px / px_per_pt_y,
                (x_left_px + disp_w) / px_per_pt_x,
                (cur_y_px + disp_h) / px_per_pt_y,
            )
            out_page.insert_image(rect, stream=_gray_to_png_bytes(crop), keep_proportion=True)
            rendered_y0_px = cur_y_px + rel_y0 * scale
            line_positions_for_bn.append((ln, realized_sx0_px, rendered_y0_px))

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
                    added_bar_number=ln.bar_start if ln.needs_bar_number else None,
                )
            )
            cur_y_px += disp_h + gap_px

        if page_x0s:
            dev = max(page_x0s) - min(page_x0s)
            if dev > max_x_dev_px:
                max_x_dev_px = dev

        # Step 6a: Add missing line-start bar numbers in original style/position
        draw_missing_bar_numbers(
            out_page=out_page,
            line_positions=line_positions_for_bn,
            scale=scale,
            px_per_pt_x=px_per_pt_x,
            px_per_pt_y=px_per_pt_y,
            style=bar_num_style,
        )

    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    out_doc.save(str(out_pdf_path), deflate=True, garbage=3)
    out_doc.close()
    return (rendered_metrics, flagged_crossings, float(max_x_dev_px))
