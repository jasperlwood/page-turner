"""Step 1c: Page-level 2D connected-component ownership partitioning across staves."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from pageturner.models import PageImage, System

CORE_INK_THRESHOLD = 232


@dataclass
class PageOwnership:
    """Per-pixel ownership map and tight crop bounds for all systems on one page.

    owner_map values:
        -2: background (gray >= 232)
        -1: dropped page chrome (running headers/footers, page numbers, margin part names)
        0..K-1: local system index on the page
    """

    page_number: int
    owner_map: np.ndarray
    crop_bounds: list[tuple[int, int]]


def _seed_ledger_direction(
    direction: int,
    anchor_y: float,
    limit_y: float,
    sys: System,
    k: int,
    n_lbl: int,
    stats: np.ndarray,
    owner_of_lbl: np.ndarray,
) -> None:
    """Seed ledger-line ladders and attached noteheads/beams above y0 (-1) or below y4 (+1)."""
    s = sys.staff_space
    active_steps: list[tuple[int, int, int, int]] = []  # (cx, cx1, cy, cy1)

    for m in range(1, 6):
        target_y = anchor_y + direction * m * s
        if direction < 0 and target_y <= limit_y:
            break
        if direction > 0 and target_y >= limit_y:
            break

        step_boxes: list[tuple[int, int, int, int]] = []
        for lbl in range(1, n_lbl):
            if owner_of_lbl[lbl] != -2:
                continue
            cx, cy, cw, ch, _ = [int(v) for v in stats[lbl]]
            cy_mid = cy + 0.5 * ch
            if cx + cw < sys.staff_x0 or cx > sys.staff_x1:
                continue
            is_ledger = (
                ch <= 0.55 * s
                and 0.65 * s <= cw <= 3.6 * s
                and abs(cy_mid - target_y) <= 0.38 * s
            )
            if not is_ledger:
                continue
            if m == 1 or any(
                not (cx + cw + 0.5 * s < ax0 or cx - 0.5 * s > ax1)
                for ax0, ax1, _, _ in active_steps
            ):
                owner_of_lbl[lbl] = k
                step_boxes.append((cx, cx + cw, cy, cy + ch))
        if not step_boxes:
            break
        active_steps.extend(step_boxes)

    if not active_steps:
        return

    changed = True
    while changed:
        changed = False
        for lbl in range(1, n_lbl):
            if owner_of_lbl[lbl] != -2:
                continue
            cx, cy, cw, ch, _ = [int(v) for v in stats[lbl]]
            if ch < 0.75 * s:
                continue
            cy1 = cy + ch - 1
            if direction < 0 and cy <= limit_y - 0.5 * s:
                continue
            if direction > 0 and cy1 >= limit_y + 0.5 * s:
                continue
            for ax0, ax1, atop, abot in active_steps:
                if cx + cw + 0.4 * s < ax0 or cx - 0.4 * s > ax1:
                    continue
                if direction < 0:
                    touches_step = (atop - 1.15 * s) <= cy1 <= (atop + 1.5 * s)
                else:
                    touches_step = (abot - 1.5 * s) <= cy <= (abot + 1.15 * s)
                if touches_step:
                    owner_of_lbl[lbl] = k
                    active_steps.append((cx, cx + cw, cy, cy + ch))
                    changed = True
                    break


def _assign_outer_margin_band(
    direction: int,
    sys: System,
    sys_idx: int,
    labels: np.ndarray,
    stats: np.ndarray,
    owner_of_lbl: np.ndarray,
    page_h: int,
    page_w: int,
) -> None:
    """Assign components above top system (-1) or below bottom system (+1), dropping page chrome."""
    s = sys.staff_space
    n_lbl = len(owner_of_lbl)
    if direction < 0:
        # Reject running headers/page numbers (e.g. p16's "16" or top "Violine") without
        # clipping tall notes/slurs whose bottom descends below the top running-header band.
        header_band_ceil = 0.062 * page_h if sys.line_ys[0] > 0.075 * page_h else 0.0
        y_a = 0
        y_b = min(page_h, int(round(sys.line_ys[4] + 0.5 * s)))
        max_dist = 2.2 * s
    else:
        header_band_ceil = 0.0
        ceil_y = 0.94 * page_h if sys.line_ys[4] < 0.91 * page_h else float(page_h)
        y_a = max(0, int(round(sys.line_ys[0] - 0.5 * s)))
        y_b = page_h
        max_dist = 2.4 * s

    sub_lbl = labels[y_a:y_b, :]
    candidates: list[int] = []
    for lbl in range(1, n_lbl):
        if owner_of_lbl[lbl] != -2:
            continue
        cx, cy, cw, ch, _ = [int(v) for v in stats[lbl]]
        cy_mid = cy + 0.5 * ch
        if direction < 0 and cy_mid < sys.line_ys[0]:
            if (cy + ch) <= header_band_ceil or (cy + ch) < sys.line_ys[0] - 4.8 * s:
                owner_of_lbl[lbl] = -1
            else:
                candidates.append(lbl)
        elif direction > 0 and cy_mid > sys.line_ys[4]:
            if (cy + ch) > ceil_y or cy > sys.line_ys[4] + 4.8 * s:
                owner_of_lbl[lbl] = -1
            else:
                candidates.append(lbl)

    mask_sys = owner_of_lbl[sub_lbl] == sys_idx
    while candidates:
        dt = cv2.distanceTransform((~mask_sys).astype(np.uint8), cv2.DIST_L2, 5)
        changed = False
        remaining: list[int] = []
        for lbl in candidates:
            cx, cy, cw, ch, _ = [int(v) for v in stats[lbl]]
            r0 = max(0, cy - y_a)
            r1 = min(y_b - y_a, cy + ch - y_a)
            c0 = max(0, cx)
            c1 = min(page_w, cx + cw)
            ys, xs = np.where(sub_lbl[r0:r1, c0:c1] == lbl)
            if len(ys) == 0:
                remaining.append(lbl)
                continue
            d = float(np.percentile(dt[ys + r0, xs + c0], 25))
            in_bn_zone = (
                direction < 0
                and cx >= sys.staff_x0 - 1.0 * s
                and (cx + cw) <= sys.staff_x0 + 3.0 * s
                and cy >= sys.line_ys[0] - 3.6 * s
                and ch <= 1.8 * s
            )
            if d <= max_dist or in_bn_zone:
                owner_of_lbl[lbl] = sys_idx
                mask_sys[ys + r0, xs + c0] = True
                changed = True
            else:
                remaining.append(lbl)
        candidates = remaining
        if not changed:
            break

    for lbl in candidates:
        owner_of_lbl[lbl] = -1


def compute_page_staff_ownership(
    page: PageImage,
    page_systems: list[System],
) -> PageOwnership:
    """Partition every ink component on `page` to its owning system or chrome (-1)."""
    h, w = page.gray.shape
    k_total = len(page_systems)
    if k_total == 0:
        return PageOwnership(
            page_number=page.page_number,
            owner_map=np.full((h, w), -2, dtype=np.int32),
            crop_bounds=[],
        )

    bw = (page.gray < CORE_INK_THRESHOLD).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    owner_of_lbl = np.full(n_lbl, -2, dtype=np.int32)

    # 1. Seed components touching core staff bands
    split_lbls: list[tuple[int, list[int]]] = []
    for lbl in range(1, n_lbl):
        cx, cy, cw, ch, _ = [int(v) for v in stats[lbl]]
        cy1 = cy + ch - 1
        cx1 = cx + cw - 1
        hits: list[int] = []
        for k, sys in enumerate(page_systems):
            s = sys.staff_space
            if cx1 >= sys.staff_x0 - 1.0 * s and cx <= sys.staff_x1 + 1.0 * s:
                if cy1 >= sys.line_ys[0] - 0.35 * s and cy <= sys.line_ys[4] + 0.35 * s:
                    hits.append(k)
        if len(hits) == 1:
            owner_of_lbl[lbl] = hits[0]
        elif len(hits) > 1:
            split_lbls.append((lbl, hits))

    # 1b. Seed ledger-line ladders & attached high/low notes before growing neighboring dynamics
    for k, sys in enumerate(page_systems):
        s = sys.staff_space
        prev_limit = (page_systems[k - 1].line_ys[4] + 2.5 * s) if k > 0 else -1e9
        next_limit = (page_systems[k + 1].line_ys[0] - 2.5 * s) if k + 1 < k_total else 1e9
        _seed_ledger_direction(-1, sys.line_ys[0], prev_limit, sys, k, n_lbl, stats, owner_of_lbl)
        _seed_ledger_direction(+1, sys.line_ys[4], next_limit, sys, k, n_lbl, stats, owner_of_lbl)

    # 2. Seed far-left margin chrome (e.g. "Violine")
    min_sx0 = min(sys.staff_x0 for sys in page_systems)
    med_s = float(np.median([sys.staff_space for sys in page_systems]))
    for lbl in range(1, n_lbl):
        if owner_of_lbl[lbl] != -2:
            continue
        cx, _, cw, _, _ = [int(v) for v in stats[lbl]]
        if (cx + cw - 1) < min_sx0 - 1.2 * med_s:
            owner_of_lbl[lbl] = -1

    # 3. Assign inter-system markings closest-first via 2D Euclidean distance transform
    for k in range(1, k_total):
        prev_sys = page_systems[k - 1]
        curr_sys = page_systems[k]
        s = 0.5 * (prev_sys.staff_space + curr_sys.staff_space)
        y_a = max(0, int(round(prev_sys.line_ys[0] - 0.5 * s)))
        y_b = min(h, int(round(curr_sys.line_ys[4] + 0.5 * s)))
        sub_lbl = labels[y_a:y_b, :]

        unassigned: list[int] = []
        for lbl in range(1, n_lbl):
            if owner_of_lbl[lbl] != -2:
                continue
            _, cy, _, ch, _ = [int(v) for v in stats[lbl]]
            cy_mid = cy + 0.5 * ch
            if prev_sys.line_ys[4] <= cy_mid <= curr_sys.line_ys[0]:
                unassigned.append(lbl)
        if not unassigned:
            continue

        comp_pts: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for lbl in unassigned:
            cx, cy, cw, ch, _ = [int(v) for v in stats[lbl]]
            r0 = max(0, cy - y_a)
            r1 = min(y_b - y_a, cy + ch - y_a)
            c0 = max(0, cx)
            c1 = min(w, cx + cw)
            ys, xs = np.where(sub_lbl[r0:r1, c0:c1] == lbl)
            comp_pts[lbl] = (ys + r0, xs + c0)

        mask_prev = owner_of_lbl[sub_lbl] == (k - 1)
        mask_curr = owner_of_lbl[sub_lbl] == k

        while unassigned:
            dt_prev = cv2.distanceTransform((~mask_prev).astype(np.uint8), cv2.DIST_L2, 5)
            dt_curr = cv2.distanceTransform((~mask_curr).astype(np.uint8), cv2.DIST_L2, 5)
            scored: list[tuple[float, int, int]] = []
            for lbl in unassigned:
                ys, xs = comp_pts[lbl]
                if len(ys) == 0:
                    scored.append((1e9, k, lbl))
                    continue
                dp = float(np.percentile(dt_prev[ys, xs], 25))
                dc = float(np.percentile(dt_curr[ys, xs], 25))
                cx, cy, cw, ch, _ = [int(v) for v in stats[lbl]]
                in_bn_zone = (
                    cx >= curr_sys.staff_x0 - 1.0 * s
                    and (cx + cw) <= curr_sys.staff_x0 + 3.0 * s
                    and cy >= curr_sys.line_ys[0] - 3.8 * s
                    and ch <= 1.8 * s
                    and dp > 0.8 * s
                )
                if in_bn_zone:
                    dc *= 0.45
                own = (k - 1) if dp <= dc else k
                scored.append((min(dp, dc), own, lbl))
            scored.sort(key=lambda item: (item[0], item[2]))
            cutoff = scored[0][0] + 1.5
            assigned_set: set[int] = set()
            for d, own, lbl in scored:
                if d <= cutoff or not assigned_set:
                    owner_of_lbl[lbl] = own
                    ys, xs = comp_pts[lbl]
                    if own == k - 1:
                        mask_prev[ys, xs] = True
                    else:
                        mask_curr[ys, xs] = True
                    assigned_set.add(lbl)
                else:
                    break
            unassigned = [lbl for lbl in unassigned if lbl not in assigned_set]

    # 4 & 5. Above S_0 and below S_{K-1}
    _assign_outer_margin_band(-1, page_systems[0], 0, labels, stats, owner_of_lbl, h, w)
    _assign_outer_margin_band(+1, page_systems[-1], k_total - 1, labels, stats, owner_of_lbl, h, w)

    # 6. Build pixel ownership map and split rare components touching two adjacent staves
    owner_map = owner_of_lbl[labels]
    for lbl, hits in split_lbls:
        cx, _, cw, _, _ = [int(v) for v in stats[lbl]]
        mask = labels == lbl
        ys_m, xs_m = np.where(mask)
        for idx_h in range(len(hits) - 1):
            ka, kb = hits[idx_h], hits[idx_h + 1]
            s_pair = 0.5 * (page_systems[ka].staff_space + page_systems[kb].staff_space)
            band_y0 = max(0, int(round(page_systems[ka].line_ys[4] + 0.4 * s_pair)))
            band_y1 = min(h, int(round(page_systems[kb].line_ys[0] - 0.4 * s_pair)))
            if band_y1 > band_y0:
                row_counts = bw[band_y0:band_y1, max(0, cx) : min(w, cx + cw)].sum(axis=1)
                y_split = band_y0 + int(np.argmin(row_counts))
            else:
                y_split = int(round(0.5 * (page_systems[ka].line_ys[4] + page_systems[kb].line_ys[0])))
            above_mask = ys_m <= y_split
            below_mask = ys_m > y_split
            if idx_h == 0:
                owner_map[ys_m[above_mask], xs_m[above_mask]] = ka
            owner_map[ys_m[below_mask], xs_m[below_mask]] = kb

    # 7. Compute tight non-intrusive crop bounds covering all owned ink for each system
    crop_bounds: list[tuple[int, int]] = []
    for k, sys in enumerate(page_systems):
        s = sys.staff_space
        xa = max(0, int(round(sys.staff_x0 - 1.1 * s)))
        xb = min(w, int(np.ceil(sys.staff_x1 + 0.35 * s)))
        owned_ys = np.where((owner_map[:, xa:xb] == k).any(axis=1))[0]
        if len(owned_ys) > 0:
            ya = min(int(round(sys.line_ys[0] - 1.4 * s)), int(owned_ys.min()) - 2)
            yb = max(int(round(sys.line_ys[4] + 1.4 * s)), int(owned_ys.max()) + 3)
        else:
            ya = int(round(sys.line_ys[0] - 2.0 * s))
            yb = int(round(sys.line_ys[4] + 2.0 * s))
        ya = max(0, ya)
        yb = min(h, yb)
        if k > 0:
            ya = max(ya, int(round(page_systems[k - 1].line_ys[4] + 0.35 * s)))
        if k + 1 < k_total:
            yb = min(yb, int(round(page_systems[k + 1].line_ys[0] - 0.35 * s)))
        if yb <= ya + 4:
            ya = max(0, int(round(sys.line_ys[0] - 1.0 * s)))
            yb = min(h, int(round(sys.line_ys[4] + 1.0 * s)))
        crop_bounds.append((int(ya), int(yb)))

    return PageOwnership(
        page_number=page.page_number,
        owner_map=owner_map,
        crop_bounds=crop_bounds,
    )


def build_foreign_mask(
    owner_sub: np.ndarray,
    system_local_idx: int,
) -> np.ndarray:
    """Return boolean mask of foreign-staff / chrome ink (with anti-aliased fringe), protecting owned ink."""
    foreign_core = ((owner_sub != system_local_idx) & (owner_sub != -2)).astype(np.uint8)
    if not foreign_core.any():
        return np.zeros(owner_sub.shape, dtype=bool)
    owned_core = (owner_sub == system_local_idx).astype(np.uint8)
    f_dil = cv2.dilate(foreign_core, np.ones((5, 5), np.uint8)) > 0
    o_dil = cv2.dilate(owned_core, np.ones((3, 3), np.uint8)) > 0
    return f_dil & (~o_dil)
