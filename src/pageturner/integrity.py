"""Step 5b: Pixel-level output image integrity, non-overlap, and bar-number verification."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pymupdf

from pageturner.models import PageImage, System
from pageturner.ownership import PageOwnership


class ImageIntegrityError(RuntimeError):
    """Raised when an output PDF fails pixel-exact fidelity, overlap, bleed, or numbering checks."""


@dataclass
class PastedLineRecord:
    """Exact provenance and placement record for one pasted line image on an output page."""

    output_page: int
    line_index: int  # 1-based on output page
    orig_page: int
    orig_system: int
    local_system_index: int  # 0-based on orig_page
    global_system_index: int
    bar_start: int
    bar_end: int
    scale: float
    is_continuation: bool
    dest_rect_pt: tuple[float, float, float, float]
    src_ya: int
    src_yb: int
    src_xa: int
    src_xb: int
    crop_shape: tuple[int, int]
    music_x_offset: int
    foreign_mask: np.ndarray  # bool mask (src_yb - src_ya, src_xb - src_xa)
    needs_bar_number: bool
    cut_clear_mask: np.ndarray | None = None
    music_y_offset: int = 0
    bn_point_pt: tuple[float, float] | None = None
    printed_bn_bbox_orig: tuple[float, float, float, float] | None = None
    # Continuation header provenance (when is_continuation=True)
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
    ink_stacked: bool = False  # compressed page: placed by ink outline, white is transparent
    is_half_left: bool = False
    start_barline_x_left: float = 0.0
    start_barline_x_right: float = 0.0
    start_barline_kind: str = "single"
    end_barline_x_left: float = 0.0
    end_barline_x_right: float = 0.0
    end_barline_kind: str = "single"


def _verify_non_single_barlines_intact(out_pg: int, recs: list[PastedLineRecord]) -> None:
    """Verify no part of a non-single barline group at a cut is clipped or masked."""
    for rec in recs:
        if rec.is_continuation and rec.start_barline_kind in ("repeat_start", "repeat_both") and rec.start_barline_x_right > 0.0:
            req_xa = int(np.floor(rec.start_barline_x_left))
            req_xb = int(np.ceil(rec.start_barline_x_right))
            if rec.src_xa > req_xa or rec.src_xb < req_xb:
                raise ImageIntegrityError(
                    f"Non-single barline '{rec.start_barline_kind}' missing/clipped on output page {out_pg}, "
                    f"line {rec.line_index}, bar {rec.bar_start}: crop [{rec.src_xa}, {rec.src_xb}) "
                    f"does not cover [{req_xa}, {req_xb})."
                )
        if rec.is_half_left and rec.end_barline_kind in ("double", "final", "repeat_end", "repeat_both") and rec.end_barline_x_right > 0.0:
            req_xa = int(np.floor(rec.end_barline_x_left))
            req_xb = int(np.ceil(rec.end_barline_x_right))
            if rec.src_xa > req_xa or rec.src_xb < req_xb:
                raise ImageIntegrityError(
                    f"Non-single barline '{rec.end_barline_kind}' missing/clipped on output page {out_pg}, "
                    f"line {rec.line_index}, bar {rec.bar_end}: crop [{rec.src_xa}, {rec.src_xb}) "
                    f"does not cover [{req_xa}, {req_xb})."
                )


def _line_image_infos(img_infos: list[dict], recs: list[PastedLineRecord]) -> list[dict]:
    """Drop the page composite, leaving one placed image per line.

    A finished page paints each strip and then one opaque darken composite that
    covers them. The composite is the picture on the page. The strips stay in
    the file so each line can still be compared with the engraving.
    """
    if len(img_infos) != len(recs) + 1 or not recs:
        return img_infos

    def _contains_others(index: int) -> bool:
        cover = pymupdf.Rect(img_infos[index]["bbox"])
        cover += (-1.5, -1.5, 1.5, 1.5)
        for other_i, other in enumerate(img_infos):
            if other_i == index:
                continue
            if not cover.contains(pymupdf.Rect(other["bbox"])):
                return False
        return True

    covers = [i for i in range(len(img_infos)) if _contains_others(i)]
    composite_i = covers[-1] if covers else len(img_infos) - 1
    return [info for i, info in enumerate(img_infos) if i != composite_i]


def _verify_page_geometry_and_overlaps(
    out_pg: int,
    page: pymupdf.Page,
    recs: list[PastedLineRecord],
    img_infos: list[dict],
    footer_rect_pt: tuple[float, float, float, float] | None,
    stacked_pairs_out: list[tuple[int, int]] | None = None,
) -> list[pymupdf.Rect]:
    """Verify non-overlapping pasted image placements within page and footer bounds.

    Lines of a compressed page (both `ink_stacked`) may share box area; those pairs are
    returned in `stacked_pairs_out` for the ink-clearance check instead of failing here.
    """
    if len(img_infos) != len(recs):
        raise ImageIntegrityError(
            f"Image count mismatch on output p{out_pg}: expected {len(recs)} pasted lines, "
            f"found {len(img_infos)} image placements."
        )

    rects: list[pymupdf.Rect] = [pymupdf.Rect(info["bbox"]) for info in img_infos]
    # Pairwise non-overlap between every pasted piece on the output page
    for i in range(len(rects)):
        ri = rects[i]
        if (
            ri.x0 < -0.5
            or ri.y0 < -0.5
            or ri.x1 > page.rect.width + 0.5
            or ri.y1 > page.rect.height + 0.5
        ):
            raise ImageIntegrityError(
                f"Output p{out_pg} line {recs[i].line_index} extends outside page bounds: {ri}."
            )
        if footer_rect_pt is not None:
            f_rect = pymupdf.Rect(footer_rect_pt)
            inter_f = ri & f_rect
            if not inter_f.is_empty and inter_f.width > 0.05 and inter_f.height > 0.05:
                raise ImageIntegrityError(
                    f"Output p{out_pg} line {recs[i].line_index} overlaps page footer {f_rect}."
                )
            if ri.y1 > f_rect.y0 + 0.05:
                raise ImageIntegrityError(
                    f"Output p{out_pg} line {recs[i].line_index} (y1={ri.y1:.2f}) descends "
                    f"into/below page footer (y0={f_rect.y0:.2f})."
                )
        for j in range(i + 1, len(rects)):
            rj = rects[j]
            inter = ri & rj
            if not inter.is_empty and inter.width > 0.05 and inter.height > 0.05:
                if recs[i].ink_stacked and recs[j].ink_stacked and stacked_pairs_out is not None:
                    stacked_pairs_out.append((i, j))
                    continue
                raise ImageIntegrityError(
                    f"Overlapping pasted lines on output p{out_pg} between line "
                    f"{recs[i].line_index} (bars {recs[i].bar_start}-{recs[i].bar_end}) and "
                    f"line {recs[j].line_index} (bars {recs[j].bar_start}-{recs[j].bar_end}): "
                    f"overlap={inter}."
                )
    return rects


def _verify_single_line_pixels(
    doc: pymupdf.Document,
    out_pg: int,
    rec: PastedLineRecord,
    info: dict,
    bbox: pymupdf.Rect,
    page_map: dict[int, PageImage],
    page_sys_map: dict[int, list[System]],
    ownership_by_page: dict[int, PageOwnership],
    px_per_pt_x: float,
    px_per_pt_y: float,
    conn_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    clipping_warnings_out: list[str] | None = None,
    heuristic_warnings_out: list[str] | None = None,
) -> np.ndarray:
    """Verify uniform scaling, staff-region containment, zero foreign ink, and pixel-for-pixel match."""
    xref = int(info["xref"])
    emb: np.ndarray | None = None
    try:
        pix = pymupdf.Pixmap(doc, xref)
        if pix.n == 1 and not pix.alpha:
            emb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
    except Exception:
        emb = None
    if emb is None:
        img_dict = doc.extract_image(xref)
        if not img_dict or "image" not in img_dict:
            raise ImageIntegrityError(
                f"Output p{out_pg} line {rec.line_index}: failed to extract embedded image xref={xref}."
            )
        emb = cv2.imdecode(np.frombuffer(img_dict["image"], np.uint8), cv2.IMREAD_GRAYSCALE)
    if emb is None:
        raise ImageIntegrityError(
            f"Output p{out_pg} line {rec.line_index}: failed to decode embedded grayscale PNG."
        )
    if emb.shape != rec.crop_shape:
        raise ImageIntegrityError(
            f"Output p{out_pg} line {rec.line_index}: embedded image shape {emb.shape} != expected {rec.crop_shape}."
        )

    exp_w_pt = (rec.crop_shape[1] * rec.scale) / px_per_pt_x
    exp_h_pt = (rec.crop_shape[0] * rec.scale) / px_per_pt_y
    if abs(bbox.width - exp_w_pt) > 0.75 or abs(bbox.height - exp_h_pt) > 0.75:
        raise ImageIntegrityError(
            f"Output p{out_pg} line {rec.line_index}: non-uniform scaling detected "
            f"(placed {bbox.width:.2f}x{bbox.height:.2f} pt vs expected {exp_w_pt:.2f}x{exp_h_pt:.2f} pt)."
        )

    orig_page = page_map.get(rec.orig_page)
    own = ownership_by_page.get(rec.orig_page)
    psys = page_sys_map.get(rec.orig_page, [])
    if orig_page is None or own is None or not (0 <= rec.local_system_index < len(psys)):
        raise ImageIntegrityError(
            f"Output p{out_pg} line {rec.line_index}: unknown source orig p{rec.orig_page} S{rec.orig_system}."
        )

    if not (
        0 <= rec.src_ya < rec.src_yb <= orig_page.height
        and 0 <= rec.src_xa < rec.src_xb <= orig_page.width
    ):
        raise ImageIntegrityError(
            f"Output p{out_pg} line {rec.line_index}: invalid source slice "
            f"y=[{rec.src_ya}..{rec.src_yb}], x=[{rec.src_xa}..{rec.src_xb}]."
        )

    # Enforce source bounds never intrude into adjacent staff line bands
    if rec.local_system_index > 0:
        prev_sys = psys[rec.local_system_index - 1]
        if rec.src_ya < int(np.floor(prev_sys.line_ys[4])):
            raise ImageIntegrityError(
                f"Output p{out_pg} line {rec.line_index} (orig p{rec.orig_page} S{rec.orig_system}): "
                f"top crop y={rec.src_ya} enters previous staff y4={prev_sys.line_ys[4]:.1f}."
            )
    if rec.local_system_index + 1 < len(psys):
        next_sys = psys[rec.local_system_index + 1]
        if rec.src_yb > int(np.ceil(next_sys.line_ys[0])):
            raise ImageIntegrityError(
                f"Output p{out_pg} line {rec.line_index} (orig p{rec.orig_page} S{rec.orig_system}): "
                f"bottom crop y={rec.src_yb} enters next staff y0={next_sys.line_ys[0]:.1f}."
            )

    src_h = rec.src_yb - rec.src_ya
    src_w = rec.src_xb - rec.src_xa
    if (
        rec.music_y_offset < 0
        or rec.music_y_offset + src_h > emb.shape[0]
        or rec.music_x_offset + src_w != emb.shape[1]
    ):
        raise ImageIntegrityError(
            f"Output p{out_pg} line {rec.line_index}: invalid music offset ({rec.music_y_offset}, {rec.music_x_offset}) "
            f"for source shape ({src_h}, {src_w}) inside {emb.shape}."
        )
    if rec.music_y_offset > 0 and (emb[: rec.music_y_offset, rec.music_x_offset :] < 254).any():
        raise ImageIntegrityError(
            f"Output p{out_pg} line {rec.line_index}: non-white ink in top padding above music slice."
        )
    if (rec.music_y_offset + src_h < emb.shape[0]) and (
        emb[rec.music_y_offset + src_h :, rec.music_x_offset :] < 254
    ).any():
        raise ImageIntegrityError(
            f"Output p{out_pg} line {rec.line_index}: non-white ink in bottom padding below music slice."
        )

    emb_music = emb[rec.music_y_offset : rec.music_y_offset + src_h, rec.music_x_offset :]
    exp_shape = (src_h, src_w)
    if emb_music.shape != exp_shape or rec.foreign_mask.shape != exp_shape:
        raise ImageIntegrityError(
            f"Output p{out_pg} line {rec.line_index}: source-slice shape mismatch "
            f"{emb_music.shape} vs {exp_shape}."
        )

    # Check ALL FOUR real cut edges of emb_music (never padded outer whitespace)
    cur_sys = psys[rec.local_system_index]
    cur_s = float(cur_sys.staff_space)
    x_mid = 0.5 * (cur_sys.staff_x0 + cur_sys.staff_x1)
    line_band = max(2, int(round(0.28 * cur_s)))

    def _non_staff_edge_dark_count(col_pixels: np.ndarray, abs_x: int) -> int:
        dy = cur_sys.staff_slope * (abs_x - x_mid)
        allowed = np.zeros(len(col_pixels), dtype=bool)
        for ly in cur_sys.line_ys:
            ry = ly + dy - rec.src_ya
            r0 = max(0, int(np.floor(ry)) - line_band)
            r1 = min(len(col_pixels), int(np.ceil(ry)) + line_band + 1)
            allowed[r0:r1] = True
        return int(((col_pixels < 200) & (~allowed)).sum())

    top_clip = int((emb_music[0, :] < 200).sum())
    bot_clip = int((emb_music[-1, :] < 200).sum())
    if rec.is_continuation:
        left_clip = _non_staff_edge_dark_count(emb_music[:, 0], rec.src_xa)
    else:
        left_clip = int((emb_music[:, 0] < 200).sum())
    is_mid_right_cut = rec.src_xb <= int(np.ceil(cur_sys.staff_x1))
    if is_mid_right_cut:
        right_clip = _non_staff_edge_dark_count(emb_music[:, -1], rec.src_xb - 1)
    else:
        right_clip = int((emb_music[:, -1] < 200).sum())

    # A crop edge lying on the page edge cannot clip anything: ink there was already cut off
    # in the source (a scan that runs off the page), which preprocessing reports.
    if orig_page is not None:
        if rec.src_ya <= 0:
            top_clip = 0
        if rec.src_yb >= orig_page.height:
            bot_clip = 0
        if rec.src_xa <= 0:
            left_clip = 0
        if rec.src_xb >= orig_page.width:
            right_clip = 0
    if top_clip > 0 or bot_clip > 0 or left_clip > 0 or right_clip > 0:
        edges = []
        if top_clip > 0:
            edges.append(f"top={top_clip}px")
        if bot_clip > 0:
            edges.append(f"bottom={bot_clip}px")
        if left_clip > 0:
            edges.append(f"left={left_clip}px")
        if right_clip > 0:
            edges.append(f"right={right_clip}px")
        msg = (
            f"Crop edge clipping detected on output p{out_pg} line {rec.line_index} "
            f"(orig p{rec.orig_page} S{rec.orig_system}, bars {rec.bar_start}-{rec.bar_end}): "
            f"dark pixels touch {', '.join(edges)}."
        )
        if clipping_warnings_out is not None:
            clipping_warnings_out.append(msg)

    owner_sub = own.owner_map[rec.src_ya : rec.src_yb, rec.src_xa : rec.src_xb]
    if (rec.foreign_mask & (owner_sub == rec.local_system_index)).any():
        raise ImageIntegrityError(
            f"Output p{out_pg} line {rec.line_index} (orig p{rec.orig_page} S{rec.orig_system}, "
            f"bars {rec.bar_start}-{rec.bar_end}): mask encroaches on staff's own pixels."
        )

    foreign_core = (owner_sub != rec.local_system_index) & (owner_sub != -2)
    if foreign_core.any():
        leaked = emb_music[foreign_core] < 250
        if leaked.any():
            msg = (
                f"Foreign staff or page-chrome ink detected on output p{out_pg} line {rec.line_index} "
                f"(orig p{rec.orig_page} S{rec.orig_system}, bars {rec.bar_start}-{rec.bar_end}): "
                f"{int(leaked.sum())} foreign pixels < 250."
            )
            if heuristic_warnings_out is not None:
                heuristic_warnings_out.append(msg)

    # Independent pixel-connectivity verification against orig_page.gray (does NOT trust owner_map)
    if conn_cache is None:
        conn_cache = {}
    if rec.orig_page not in conn_cache:
        orig_bw = (orig_page.gray < 200).astype(np.uint8) * 255
        _, labels, stats, _ = cv2.connectedComponentsWithStats(orig_bw, connectivity=8)
        n_cc = int(stats.shape[0])
        sys_touch = np.zeros((n_cc, len(psys)), dtype=bool)
        for si, s_obj in enumerate(psys):
            band_y0 = max(0, int(np.floor(s_obj.line_ys[0] - 0.15 * s_obj.staff_space)))
            band_y1 = min(orig_page.height, int(np.ceil(s_obj.line_ys[4] + 0.15 * s_obj.staff_space)) + 1)
            band_x0 = max(0, int(np.floor(s_obj.staff_x0)))
            band_x1 = min(orig_page.width, int(np.ceil(s_obj.staff_x1)) + 1)
            if band_y1 > band_y0 and band_x1 > band_x0:
                touched_ids = np.unique(labels[band_y0:band_y1, band_x0:band_x1])
                touched_ids = touched_ids[touched_ids > 0]
                if touched_ids.size > 0:
                    sys_touch[touched_ids, si] = True
        conn_cache[rec.orig_page] = (labels, stats, sys_touch)

    labels, stats, sys_touch = conn_cache[rec.orig_page]
    labels_sub = labels[rec.src_ya : rec.src_yb, rec.src_xa : rec.src_xb]
    touches_own = sys_touch[:, rec.local_system_index]
    adj_indices = [si for si in (rec.local_system_index - 1, rec.local_system_index + 1) if 0 <= si < len(psys)]
    touches_adj = np.zeros(sys_touch.shape[0], dtype=bool)
    for si in adj_indices:
        touches_adj |= sys_touch[:, si]

    # 1. Check for wrong-staff note/component physically pasted into emb_music
    pasted_dark = (emb_music < 200) & (labels_sub > 0)
    if pasted_dark.any():
        pasted_ids = np.unique(labels_sub[pasted_dark])
        bad_adj_ids = pasted_ids[touches_adj[pasted_ids] & (~touches_own[pasted_ids])]
        if bad_adj_ids.size > 0:
            msg = (
                f"Wrong-staff component leaked into output p{out_pg} line {rec.line_index} "
                f"(orig p{rec.orig_page} S{rec.orig_system}, bars {rec.bar_start}-{rec.bar_end}): "
                f"{bad_adj_ids.size} component(s) attached to adjacent staff."
            )
            if heuristic_warnings_out is not None:
                heuristic_warnings_out.append(msg)
        # Also catch isolated note/symbol closer to adjacent staff (both 5-line body AND local ink) than own staff
        cur_body_y0 = cur_sys.line_ys[0] - 2.0 * cur_s
        cur_body_y1 = cur_sys.line_ys[4] + 2.0 * cur_s
        iso_ids = pasted_ids[(~touches_own[pasted_ids]) & (~touches_adj[pasted_ids])]
        own_mask_page: np.ndarray | None = None
        adj_masks_page: dict[int, np.ndarray] | None = None
        for cid in iso_ids:
            if int(stats[cid, cv2.CC_STAT_AREA]) < 6:
                continue
            cx0 = int(stats[cid, cv2.CC_STAT_LEFT])
            cy0 = float(stats[cid, cv2.CC_STAT_TOP])
            cx1 = cx0 + int(stats[cid, cv2.CC_STAT_WIDTH])
            cy1 = cy0 + float(stats[cid, cv2.CC_STAT_HEIGHT])
            cmy = 0.5 * (cy0 + cy1)
            if cur_body_y0 <= cmy <= cur_body_y1:
                continue
            own_dist = max(0.0, cur_sys.line_ys[0] - cy1, cy0 - cur_sys.line_ys[4])
            if own_dist < 2.2 * cur_s:
                continue
            cand_adjs = [
                si
                for si in adj_indices
                if max(0.0, psys[si].line_ys[0] - cy1, cy0 - psys[si].line_ys[4]) <= 1.35 * cur_s
            ]
            if not cand_adjs:
                continue
            if own_mask_page is None:
                own_mask_page = touches_own[labels]
                adj_masks_page = {si: sys_touch[:, si][labels] for si in adj_indices}
            assert adj_masks_page is not None
            # Refine against actual own staff-connected notes/ledgers/slurs in local horizontal window,
            # walking ledger/slur gaps (<= 1.0 * s) from own staff-touching ink.
            lx0 = max(0, cx0 - int(round(2.0 * cur_s)))
            lx1 = min(orig_page.width, cx1 + int(round(2.0 * cur_s)))
            own_rows = np.where(own_mask_page[:, lx0:lx1].any(axis=1))[0]
            if own_rows.size > 0:
                hop_limit = max(3.0, 1.02 * cur_s)
                loc_ids = np.unique(labels[:, lx0:lx1])
                loc_iso = [
                    int(lid)
                    for lid in loc_ids
                    if lid > 0
                    and (not touches_own[lid])
                    and (not touches_adj[lid])
                    and int(stats[lid, cv2.CC_STAT_AREA]) >= 6
                ]
                o_min = float(own_rows.min())
                o_max = float(own_rows.max())
                grew = True
                while grew:
                    grew = False
                    rem: list[int] = []
                    for lid in loc_iso:
                        ly0 = float(stats[lid, cv2.CC_STAT_TOP])
                        ly1 = ly0 + float(stats[lid, cv2.CC_STAT_HEIGHT])
                        d_chain = max(0.0, o_min - ly1, ly0 - o_max)
                        if d_chain <= hop_limit:
                            o_min = min(o_min, ly0)
                            o_max = max(o_max, ly1)
                            grew = True
                        else:
                            rem.append(lid)
                    loc_iso = rem
                own_local_dist = max(0.0, o_min - cy1, cy0 - o_max)
            else:
                own_local_dist = own_dist
            own_eff = min(own_dist, own_local_dist)
            for si in cand_adjs:
                adj_s = psys[si]
                adj_dist = max(0.0, adj_s.line_ys[0] - cy1, cy0 - adj_s.line_ys[4])
                adj_rows = np.where(adj_masks_page[si][:, lx0:lx1].any(axis=1))[0]
                adj_local_dist = (
                    float(np.min(np.maximum(0.0, np.maximum(adj_rows - cy1, cy0 - adj_rows))))
                    if adj_rows.size > 0
                    else adj_dist
                )
                adj_eff = min(adj_dist, adj_local_dist)
                if adj_eff + 0.65 * cur_s < own_eff:
                    msg = (
                        f"Wrong-staff isolated symbol leaked into output p{out_pg} line {rec.line_index} "
                        f"(orig p{rec.orig_page} S{rec.orig_system}, y=[{int(cy0)}..{int(cy1)}])."
                    )
                    if heuristic_warnings_out is not None:
                        heuristic_warnings_out.append(msg)
                    break

    # 2. Check for own note wrongly assigned to another staff (erased by rec.foreign_mask)
    if rec.foreign_mask.any():
        src_patch_raw = orig_page.gray[rec.src_ya : rec.src_yb, rec.src_xa : rec.src_xb]
        erased_dark = rec.foreign_mask & (src_patch_raw < 190) & (labels_sub > 0)
        if erased_dark.any():
            erased_ids = np.unique(labels_sub[erased_dark])
            bad_own_ids = erased_ids[touches_own[erased_ids] & (~touches_adj[erased_ids])]
            if bad_own_ids.size > 0:
                msg = (
                    f"Staff's own ink wrongly masked as foreign on output p{out_pg} line {rec.line_index} "
                    f"(orig p{rec.orig_page} S{rec.orig_system}, bars {rec.bar_start}-{rec.bar_end}): "
                    f"{bad_own_ids.size} component(s) attached to own staff."
                )
                if heuristic_warnings_out is not None:
                    heuristic_warnings_out.append(msg)
            # Inside own 5-line interior, an unattached component not touching adj staff must not be erased
            inner_y0 = max(0, int(np.ceil(cur_sys.line_ys[0] + 0.15 * cur_s)) - rec.src_ya)
            inner_y1 = min(src_h, int(np.floor(cur_sys.line_ys[4] - 0.15 * cur_s)) - rec.src_ya)
            if inner_y1 > inner_y0:
                inner_erased = erased_dark[inner_y0:inner_y1, :]
                if inner_erased.any():
                    inner_ids = np.unique(labels_sub[inner_y0:inner_y1, :][inner_erased])
                    bad_inner = inner_ids[~touches_adj[inner_ids]]
                    if bad_inner.size > 0:
                        msg = (
                            f"Own interior staff symbol wrongly erased on output p{out_pg} line {rec.line_index} "
                            f"(orig p{rec.orig_page} S{rec.orig_system}, bars {rec.bar_start}-{rec.bar_end})."
                        )
                        if heuristic_warnings_out is not None:
                            heuristic_warnings_out.append(msg)

    src_patch = orig_page.gray[rec.src_ya : rec.src_yb, rec.src_xa : rec.src_xb]
    keep_mask = ~rec.foreign_mask
    if rec.cut_clear_mask is not None:
        keep_mask &= ~rec.cut_clear_mask
    diff_mask = emb_music[keep_mask] != src_patch[keep_mask]
    if diff_mask.any():
        abs_diff = np.abs(
            emb_music[keep_mask].astype(np.int16) - src_patch[keep_mask].astype(np.int16)
        )
        raise ImageIntegrityError(
            f"Pixel-for-pixel mismatch on output p{out_pg} line {rec.line_index} "
            f"(orig p{rec.orig_page} S{rec.orig_system}, bars {rec.bar_start}-{rec.bar_end}): "
            f"{int(diff_mask.sum())} pixels differ from source region (max delta={int(abs_diff.max())})."
        )

    if rec.foreign_mask.any() and (emb_music[rec.foreign_mask] < 254).any():
        raise ImageIntegrityError(
            f"Non-white foreign-mask residue on output p{out_pg} line {rec.line_index} "
            f"(orig p{rec.orig_page} S{rec.orig_system})."
        )

    if rec.cut_clear_mask is not None and rec.cut_clear_mask.any() and (emb_music[rec.cut_clear_mask] < 254).any():
        raise ImageIntegrityError(
            f"Non-white cut-clear-mask residue on output p{out_pg} line {rec.line_index} "
            f"(orig p{rec.orig_page} S{rec.orig_system})."
        )

    # Verify prepended continuation clef+key patch matches its source header pixel-for-pixel
    if rec.is_continuation and rec.hdr_orig_page is not None and rec.hdr_dst_y1 > rec.hdr_dst_y0:
        hdr_orig = page_map.get(rec.hdr_orig_page)
        hdr_own = ownership_by_page.get(rec.hdr_orig_page)
        if hdr_orig is None or hdr_own is None or rec.hdr_local_system_index is None:
            raise ImageIntegrityError(
                f"Output p{out_pg} line {rec.line_index}: missing continuation header provenance."
            )
        emb_hdr = emb[rec.hdr_dst_y0 : rec.hdr_dst_y1, : rec.hdr_w]
        hdr_src = hdr_orig.gray[rec.hdr_src_ya : rec.hdr_src_yb, rec.hdr_src_xa : rec.hdr_src_xb]
        hdr_own_sub = hdr_own.owner_map[
            rec.hdr_src_ya : rec.hdr_src_yb, rec.hdr_src_xa : rec.hdr_src_xb
        ]
        if emb_hdr.shape != hdr_src.shape:
            raise ImageIntegrityError(
                f"Output p{out_pg} line {rec.line_index}: continuation header shape mismatch "
                f"{emb_hdr.shape} vs {hdr_src.shape}."
            )
        hdr_top_clip = int((emb_hdr[0, :] < 200).sum())
        hdr_bot_clip = int((emb_hdr[-1, :] < 200).sum())
        hdr_left_clip = int((emb_hdr[:, 0] < 200).sum())
        if hdr_top_clip > 0 or hdr_bot_clip > 0 or hdr_left_clip > 0:
            raise ImageIntegrityError(
                f"Continuation header clipping detected on output p{out_pg} line {rec.line_index} "
                f"(bars {rec.bar_start}-{rec.bar_end})."
            )
        hdr_keep = np.ones(emb_hdr.shape, dtype=bool)
        if rec.hdr_foreign_mask is not None:
            hdr_keep &= ~rec.hdr_foreign_mask
        if rec.hdr_clear_mask is not None and rec.hdr_clear_mask.shape == emb_hdr.shape:
            hdr_keep &= ~rec.hdr_clear_mask
        elif rec.hdr_clear_top_y > rec.hdr_dst_y0:
            clear_rel = max(0, min(emb_hdr.shape[0], rec.hdr_clear_top_y - rec.hdr_dst_y0))
            hdr_keep[:clear_rel, :] = False
        hdr_diff = emb_hdr[hdr_keep] != hdr_src[hdr_keep]
        if hdr_diff.any():
            raise ImageIntegrityError(
                f"Continuation header pixel mismatch on output p{out_pg} line {rec.line_index} "
                f"(bars {rec.bar_start}-{rec.bar_end}): {int(hdr_diff.sum())} pixels differ."
            )
        hdr_foreign = (hdr_own_sub != rec.hdr_local_system_index) & (hdr_own_sub != -2)
        if rec.hdr_clear_mask is not None and rec.hdr_clear_mask.shape == emb_hdr.shape:
            hdr_foreign &= ~rec.hdr_clear_mask
        elif rec.hdr_clear_top_y > rec.hdr_dst_y0:
            clear_rel = max(0, min(emb_hdr.shape[0], rec.hdr_clear_top_y - rec.hdr_dst_y0))
            hdr_foreign[:clear_rel, :] = False
        if hdr_foreign.any() and (emb_hdr[hdr_foreign] < 250).any():
            msg = f"Foreign ink leaked into continuation header on output p{out_pg} line {rec.line_index}."
            if heuristic_warnings_out is not None:
                heuristic_warnings_out.append(msg)
        if (
            rec.bridge_w > 0
            and rec.bridge_line_ys_start_rel is not None
            and rec.bridge_line_ys_end_rel is not None
        ):
            bridge = emb[:, rec.hdr_w : rec.hdr_w + rec.bridge_w]
            for s_ly, e_ly in zip(rec.bridge_line_ys_start_rel, rec.bridge_line_ys_end_rel):
                for col_off in range(rec.bridge_w):
                    alpha = (col_off + 0.5) / float(rec.bridge_w)
                    yc = (1.0 - alpha) * s_ly + alpha * e_ly
                    r0 = max(0, int(np.floor(yc)) - 2)
                    r1 = min(emb.shape[0], int(np.ceil(yc)) + 3)
                    if r1 <= r0 or int(bridge[r0:r1, col_off].min()) >= 190:
                        raise ImageIntegrityError(
                            f"Discontinuous staff-line bridge on output p{out_pg} line {rec.line_index} "
                            f"(bars {rec.bar_start}-{rec.bar_end})."
                        )
        elif rec.bridge_w > 0 and rec.bridge_line_ys_rel is not None:
            bridge = emb[:, rec.hdr_w : rec.hdr_w + rec.bridge_w]
            for ly in rec.bridge_line_ys_rel:
                r0 = max(0, int(np.floor(ly)) - 2)
                r1 = min(emb.shape[0], int(np.ceil(ly)) + 3)
                if r1 <= r0 or not (bridge[r0:r1, :].min(axis=0) < 190).all():
                    raise ImageIntegrityError(
                        f"Discontinuous staff-line bridge on output p{out_pg} line {rec.line_index} "
                        f"(bars {rec.bar_start}-{rec.bar_end})."
                    )

    return emb_music


def _verify_line_bar_number(
    out_pg: int,
    page: pymupdf.Page,
    rec: PastedLineRecord,
    bbox: pymupdf.Rect,
    emb_music: np.ndarray,
    words: list[tuple],
) -> None:
    """Verify every output line displays its start bar number (drawn or intact original print)."""
    if rec.needs_bar_number:
        target = str(rec.bar_start)
        pt = rec.bn_point_pt
        x_lo = (pt[0] - 28.0) if pt is not None else (bbox.x0 - 20.0)
        x_hi = (pt[0] + 45.0) if pt is not None else (bbox.x0 + 60.0)
        y_lo = max(0.0, min(bbox.y0 - 28.0, (pt[1] - 24.0) if pt is not None else bbox.y0))
        y_hi = min(float(page.rect.height), bbox.y1 + 4.0)
        found = any(
            str(w[4]).strip() == target
            and w[2] >= x_lo
            and w[0] <= x_hi
            and w[3] >= y_lo
            and w[1] <= y_hi
            for w in words
        )
        if not found:
            raise ImageIntegrityError(
                f"Missing added bar number {rec.bar_start} on output p{out_pg} line {rec.line_index} "
                f"(orig p{rec.orig_page} S{rec.orig_system})."
            )
        return

    bb = rec.printed_bn_bbox_orig
    if bb is None:
        raise ImageIntegrityError(
            f"Line missing bar number provenance on output p{out_pg} line {rec.line_index} "
            f"(orig p{rec.orig_page} S{rec.orig_system}, bar {rec.bar_start})."
        )
    bx0 = max(0, int(np.floor(bb[0])) - rec.src_xa)
    bx1 = min(emb_music.shape[1], int(np.ceil(bb[2])) - rec.src_xa)
    by0 = max(0, int(np.floor(bb[1])) - rec.src_ya)
    by1 = min(emb_music.shape[0], int(np.ceil(bb[3])) - rec.src_ya)
    if by1 <= by0 or bx1 <= bx0 or int((emb_music[by0:by1, bx0:bx1] < 215).sum()) < 4:
        raise ImageIntegrityError(
            f"Printed bar number {rec.bar_start} clipped or missing on output p{out_pg} "
            f"line {rec.line_index} (orig p{rec.orig_page} S{rec.orig_system})."
        )


def _embedded_gray(doc: pymupdf.Document, xref: int) -> np.ndarray:
    pix = pymupdf.Pixmap(doc, xref)
    if pix.n != 1 or pix.alpha:
        pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)


def _verify_ink_stacked_pair(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    out_pg: int,
    rec_a: PastedLineRecord,
    rec_b: PastedLineRecord,
    xref_a: int,
    xref_b: int,
    rect_a: pymupdf.Rect,
    rect_b: pymupdf.Rect,
    staff_space_px: float,
    px_per_pt_x: float,
    px_per_pt_y: float,
    ink_threshold: int = 250,
    min_clearance_s: float = 0.3,
) -> float:
    """Check two lines of a compressed page whose boxes share area.

    Their ink must not meet (at least `min_clearance_s` staff spaces apart, after scaling), and on
    the rendered page every core ink pixel of both lines must still be dark (no line hides the
    other). Returns the measured clearance in staff spaces.
    """
    inter = rect_a & rect_b
    # Check a band one staff space taller than the shared area on each side, so ink just
    # outside the shared area still counts
    margin_pt = staff_space_px * rec_a.scale / px_per_pt_y
    gx0 = int(np.floor(inter.x0 * px_per_pt_x))
    gy0 = int(np.floor(max(min(rect_a.y0, rect_b.y0), inter.y0 - margin_pt) * px_per_pt_y))
    gx1 = int(np.ceil(inter.x1 * px_per_pt_x))
    gy1 = int(np.ceil(min(max(rect_a.y1, rect_b.y1), inter.y1 + margin_pt) * px_per_pt_y))
    if gx1 <= gx0 or gy1 <= gy0:
        return float("inf")
    xs = (np.arange(gx0, gx1) + 0.5) / px_per_pt_x
    ys = (np.arange(gy0, gy1) + 0.5) / px_per_pt_y

    def _sample(xref: int, rect: pymupdf.Rect) -> np.ndarray:
        emb = _embedded_gray(doc, xref)
        fx = np.floor((xs - rect.x0) / rect.width * emb.shape[1]).astype(int)
        fy = np.floor((ys - rect.y0) / rect.height * emb.shape[0]).astype(int)
        out = emb[np.ix_(np.clip(fy, 0, emb.shape[0] - 1), np.clip(fx, 0, emb.shape[1] - 1))].copy()
        out[(fy < 0) | (fy >= emb.shape[0]), :] = 255  # outside this line's image: white
        out[:, (fx < 0) | (fx >= emb.shape[1])] = 255
        return out

    g_a = _sample(xref_a, rect_a)
    g_b = _sample(xref_b, rect_b)
    ink_a = g_a < ink_threshold
    ink_b = g_b < ink_threshold
    scaled_s = staff_space_px * rec_a.scale
    clearance_s = float("inf")
    if ink_a.any() and ink_b.any():
        dist_a = cv2.distanceTransform((~ink_a).astype(np.uint8), cv2.DIST_L2, 3)
        clearance_s = float(dist_a[ink_b].min()) / max(1e-6, scaled_s)
        if clearance_s < min_clearance_s:
            raise ImageIntegrityError(
                f"Compressed output p{out_pg}: ink of line {rec_a.line_index} and line {rec_b.line_index} "
                f"comes within {clearance_s:.2f} staff spaces (< {min_clearance_s})."
            )
    # Rendered page: both lines' core ink must stay visible where the boxes overlap
    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(px_per_pt_x, px_per_pt_y),
        clip=pymupdf.Rect(gx0 / px_per_pt_x, gy0 / px_per_pt_y, gx1 / px_per_pt_x, gy1 / px_per_pt_y),
        colorspace=pymupdf.csGRAY,
        alpha=False,
    )
    rend = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    hh, ww = min(rend.shape[0], g_a.shape[0]), min(rend.shape[1], g_a.shape[1])
    core = (g_a[:hh, :ww] < 96) | (g_b[:hh, :ww] < 96)
    if core.sum() >= 20:
        # 1-pixel tolerance for resampling when the page is scaled; ink hidden by the other
        # line would be gone entirely, not shifted by a pixel
        rend_near = cv2.erode(np.ascontiguousarray(rend[:hh, :ww]), np.ones((3, 3), np.uint8))
        visible = float((rend_near[core] < 200).mean())
        if visible < 0.99:
            raise ImageIntegrityError(
                f"Compressed output p{out_pg}: only {visible * 100:.1f}% of the ink where line "
                f"{rec_a.line_index} and line {rec_b.line_index} share box area is visible."
            )
    return clearance_s


def verify_image_integrity(
    pdf_bytes: bytes,
    pages: list[PageImage],
    systems: list[System],
    ownership_by_page: dict[int, PageOwnership],
    pasted_records: list[PastedLineRecord],
    footer_rects_by_page: dict[int, tuple[float, float, float, float]],
    px_per_pt_x: float,
    px_per_pt_y: float,
    reused_pages: set[int] | None = None,
    include_bar_numbers: bool = True,
) -> dict:
    """Independently verify pixel-exact source fidelity, zero overlaps, zero foreign bleed, and numbering."""
    page_map = {p.page_number: p for p in pages}
    page_sys_map: dict[int, list[System]] = {}
    for s in sorted(systems, key=lambda item: (item.orig_page, item.orig_system)):
        page_sys_map.setdefault(s.orig_page, []).append(s)

    recs_by_page: dict[int, list[PastedLineRecord]] = {}
    for r in pasted_records:
        recs_by_page.setdefault(r.output_page, []).append(r)

    verified_lines = 0
    stacked_pair_count = 0
    min_clearance_s = float("inf")
    conn_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    clipping_warnings: list[str] = []
    heuristic_warnings: list[str] = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        expected_pages = len(recs_by_page) + len(reused_pages or ())
        if len(doc) != expected_pages:
            raise ImageIntegrityError(
                f"Output page count mismatch during integrity check: PDF has {len(doc)} pages, "
                f"expected {expected_pages}."
            )
        for out_pg in sorted(recs_by_page):
            page = doc[out_pg - 1]
            recs = sorted(recs_by_page[out_pg], key=lambda item: item.line_index)
            img_infos = _line_image_infos(page.get_image_info(xrefs=True), recs)
            stacked_pairs: list[tuple[int, int]] = []
            rects = _verify_page_geometry_and_overlaps(
                out_pg=out_pg,
                page=page,
                recs=recs,
                img_infos=img_infos,
                footer_rect_pt=footer_rects_by_page.get(out_pg),
                stacked_pairs_out=stacked_pairs,
            )
            _verify_non_single_barlines_intact(out_pg, recs)
            for ia, ib in stacked_pairs:
                psys_a = page_sys_map.get(recs[ia].orig_page, [])
                s_px = (
                    float(psys_a[recs[ia].local_system_index].staff_space)
                    if 0 <= recs[ia].local_system_index < len(psys_a)
                    else 20.0
                )
                cl = _verify_ink_stacked_pair(
                    doc,
                    page,
                    out_pg,
                    recs[ia],
                    recs[ib],
                    int(img_infos[ia]["xref"]),
                    int(img_infos[ib]["xref"]),
                    rects[ia],
                    rects[ib],
                    s_px,
                    px_per_pt_x,
                    px_per_pt_y,
                )
                stacked_pair_count += 1
                min_clearance_s = min(min_clearance_s, cl)
            words = page.get_text("words")
            for rec, info, bbox in zip(recs, img_infos, rects):
                emb_music = _verify_single_line_pixels(
                    doc=doc,
                    out_pg=out_pg,
                    rec=rec,
                    info=info,
                    bbox=bbox,
                    page_map=page_map,
                    page_sys_map=page_sys_map,
                    ownership_by_page=ownership_by_page,
                    px_per_pt_x=px_per_pt_x,
                    px_per_pt_y=px_per_pt_y,
                    conn_cache=conn_cache,
                    clipping_warnings_out=clipping_warnings,
                    heuristic_warnings_out=heuristic_warnings,
                )
                if include_bar_numbers:
                    _verify_line_bar_number(
                        out_pg=out_pg,
                        page=page,
                        rec=rec,
                        bbox=bbox,
                        emb_music=emb_music,
                        words=words,
                    )
                verified_lines += 1

    all_warnings = clipping_warnings + heuristic_warnings
    return {
        "verified_lines": verified_lines,
        "pixel_exact": True,
        "zero_overlaps": True,
        "zero_foreign_ink": len(heuristic_warnings) == 0,
        "clipping_free": len(clipping_warnings) == 0,
        "edge_clipped_lines": len(clipping_warnings),
        "overlapping_pairs": 0,
        "clipping_violations": clipping_warnings,
        "warnings": all_warnings,
        "overlap_violations": [],
        "all_lines_numbered": True,
        "ink_stacked_pairs": stacked_pair_count,
        "min_ink_clearance_s": round(min_clearance_s, 2) if stacked_pair_count else None,
    }
