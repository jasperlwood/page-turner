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


def _verify_page_geometry_and_overlaps(
    out_pg: int,
    page: pymupdf.Page,
    recs: list[PastedLineRecord],
    img_infos: list[dict],
    footer_rect_pt: tuple[float, float, float, float] | None,
) -> list[pymupdf.Rect]:
    """Verify non-overlapping pasted image placements within page and footer bounds."""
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
) -> np.ndarray:
    """Verify uniform scaling, staff-region containment, zero foreign ink, and pixel-for-pixel match."""
    xref = int(info["xref"])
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

    # Verify zero dark pixels touch top, bottom, or left crop edges (no clipped notes, slurs, or clefs)
    top_clip = int((emb[0, :] < 200).sum())
    bot_clip = int((emb[-1, :] < 200).sum())
    left_clip = int((emb[:, 0] < 200).sum())
    if top_clip > 0 or bot_clip > 0 or left_clip > 0:
        edges = []
        if top_clip > 0:
            edges.append(f"top={top_clip}px")
        if bot_clip > 0:
            edges.append(f"bottom={bot_clip}px")
        if left_clip > 0:
            edges.append(f"left={left_clip}px")
        raise ImageIntegrityError(
            f"Crop edge clipping detected on output p{out_pg} line {rec.line_index} "
            f"(orig p{rec.orig_page} S{rec.orig_system}, bars {rec.bar_start}-{rec.bar_end}): "
            f"dark pixels touch {', '.join(edges)}."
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
            raise ImageIntegrityError(
                f"Foreign staff or page-chrome ink detected on output p{out_pg} line {rec.line_index} "
                f"(orig p{rec.orig_page} S{rec.orig_system}, bars {rec.bar_start}-{rec.bar_end}): "
                f"{int(leaked.sum())} foreign pixels < 250."
            )

    src_patch = orig_page.gray[rec.src_ya : rec.src_yb, rec.src_xa : rec.src_xb]
    keep_mask = ~rec.foreign_mask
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
            raise ImageIntegrityError(
                f"Foreign ink leaked into continuation header on output p{out_pg} line {rec.line_index}."
            )
        if rec.bridge_w > 0 and rec.bridge_line_ys_rel is not None:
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


def verify_image_integrity(
    pdf_bytes: bytes,
    pages: list[PageImage],
    systems: list[System],
    ownership_by_page: dict[int, PageOwnership],
    pasted_records: list[PastedLineRecord],
    footer_rects_by_page: dict[int, tuple[float, float, float, float]],
    px_per_pt_x: float,
    px_per_pt_y: float,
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
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        if len(doc) != len(recs_by_page):
            raise ImageIntegrityError(
                f"Output page count mismatch during integrity check: PDF has {len(doc)} pages, "
                f"expected {len(recs_by_page)}."
            )
        for out_pg in sorted(recs_by_page):
            page = doc[out_pg - 1]
            recs = sorted(recs_by_page[out_pg], key=lambda item: item.line_index)
            img_infos = page.get_image_info(xrefs=True)
            rects = _verify_page_geometry_and_overlaps(
                out_pg=out_pg,
                page=page,
                recs=recs,
                img_infos=img_infos,
                footer_rect_pt=footer_rects_by_page.get(out_pg),
            )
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
                )
                _verify_line_bar_number(
                    out_pg=out_pg,
                    page=page,
                    rec=rec,
                    bbox=bbox,
                    emb_music=emb_music,
                    words=words,
                )
                verified_lines += 1

    return {
        "verified_lines": verified_lines,
        "pixel_exact": True,
        "zero_overlaps": True,
        "zero_foreign_ink": True,
        "clipping_free": True,
        "edge_clipped_lines": 0,
        "overlapping_pairs": 0,
        "clipping_violations": [],
        "overlap_violations": [],
        "all_lines_numbered": True,
    }
