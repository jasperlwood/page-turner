"""Step 1c: Page-level 2D connected-component ownership partitioning across staves."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from pageturner.config import Config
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
    notes: list[str] = field(default_factory=list)


class _Budget:
    """Per-page wall-clock budget; once spent, loops switch to a one-shot fallback."""

    def __init__(self, limit_s: float | None) -> None:
        self.deadline = None if not limit_s or limit_s <= 0 else time.monotonic() + float(limit_s)
        self.hit: list[str] = []

    def spent(self, where: str) -> bool:
        if self.deadline is None or time.monotonic() < self.deadline:
            return False
        if where not in self.hit:
            self.hit.append(where)
        return True


def _seed_ledger_direction(
    direction: int,
    anchor_y: float,
    limit_y: float,
    sys: System,
    k: int,
    n_lbl: int,
    stats: np.ndarray,
    owner_of_lbl: np.ndarray,
    budget: _Budget | None = None,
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
        if budget is not None and budget.spent("ledger seeding"):
            break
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


def _fast_p25(arr: np.ndarray) -> float:
    """Fast exact 25th percentile (linear interpolation) avoiding np.percentile wrapper overhead."""
    n = arr.size
    if n == 0:
        return 0.0
    if n == 1:
        return float(arr.flat[0])
    s_arr = np.sort(arr.ravel())
    pos = 0.25 * (n - 1)
    lo = int(pos)
    frac = pos - lo
    if frac == 0.0:
        return float(s_arr[lo])
    return float(s_arr[lo] + frac * (s_arr[lo + 1] - s_arr[lo]))


def _update_dt_incremental(
    dt: np.ndarray,
    added_pts: list[tuple[np.ndarray, np.ndarray]],
    max_cand_d: float,
) -> tuple[int, int]:
    """Update Euclidean distance transform `dt` from newly added ink points only.

    Since `dt_new(p) = min(dt_old(p), dist(p, added_pts))`, only a horizontal slice around
    the added points plus `pad = ceil(max_cand_d) + 2` can decrease for any active candidate.
    Returns the affected horizontal interval `[loc_x0, loc_x1)`.
    """
    if not added_pts:
        return (0, 0)
    h_s, w_s = dt.shape
    min_x = min(int(xs.min()) for _, xs in added_pts if xs.size > 0)
    max_x = max(int(xs.max()) for _, xs in added_pts if xs.size > 0)
    pad = min(w_s, max(4, int(np.ceil(min(max_cand_d, float(w_s)))) + 2))
    loc_x0 = max(0, min_x - pad)
    loc_x1 = min(w_s, max_x + pad + 1)
    loc_mask = np.ones((h_s, loc_x1 - loc_x0), dtype=np.uint8)
    for ys, xs in added_pts:
        loc_mask[ys, xs - loc_x0] = 0
    dt_add = cv2.distanceTransform(loc_mask, cv2.DIST_L2, 5)
    np.minimum(dt[:, loc_x0:loc_x1], dt_add, out=dt[:, loc_x0:loc_x1])
    return (loc_x0, loc_x1)


def _assign_outer_margin_band(
    direction: int,
    sys: System,
    sys_idx: int,
    labels: np.ndarray,
    stats: np.ndarray,
    owner_of_lbl: np.ndarray,
    page_h: int,
    page_w: int,
    budget: _Budget | None = None,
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
            if sys.orig_page == 1 and sys.orig_system == 1 and sys.line_ys[0] > 0.12 * page_h:
                if (cx + cw) >= sys.staff_x0 - 3.0 * s and cx <= sys.staff_x1 + 3.0 * s:
                    owner_of_lbl[lbl] = sys_idx
                else:
                    owner_of_lbl[lbl] = -1
            elif (cy + ch) <= header_band_ceil or (cy + ch) < sys.line_ys[0] - 4.8 * s:
                owner_of_lbl[lbl] = -1
            else:
                candidates.append(lbl)
        elif direction > 0 and cy_mid > sys.line_ys[4]:
            if (cy + ch) > ceil_y or cy > sys.line_ys[4] + 4.8 * s:
                owner_of_lbl[lbl] = -1
            else:
                candidates.append(lbl)

    mask_sys = owner_of_lbl[sub_lbl] == sys_idx
    comp_pts: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for lbl in candidates:
        cx, cy, cw, ch, _ = [int(v) for v in stats[lbl]]
        r0 = max(0, cy - y_a)
        r1 = min(y_b - y_a, cy + ch - y_a)
        c0 = max(0, cx)
        c1 = min(page_w, cx + cw)
        ys, xs = np.where(sub_lbl[r0:r1, c0:c1] == lbl)
        if len(ys) > 0:
            comp_pts[lbl] = (ys + r0, xs + c0)
    dt = cv2.distanceTransform((~mask_sys).astype(np.uint8), cv2.DIST_L2, 5)
    d_cache: dict[int, float] = {}
    upd_x0, upd_x1 = 0, page_w
    while candidates:
        changed = False
        remaining: list[int] = []
        added_pts: list[tuple[np.ndarray, np.ndarray]] = []
        for lbl in candidates:
            pts = comp_pts.get(lbl)
            if pts is None:
                remaining.append(lbl)
                continue
            ys, xs = pts
            cx, cy, cw, ch, _ = [int(v) for v in stats[lbl]]
            if lbl not in d_cache or (cx < upd_x1 and (cx + cw) > upd_x0):
                d_cache[lbl] = _fast_p25(dt[ys, xs])
            d = d_cache[lbl]
            in_bn_zone = (
                direction < 0
                and cx >= sys.staff_x0 - 1.0 * s
                and (cx + cw) <= sys.staff_x0 + 3.0 * s
                and cy >= sys.line_ys[0] - 3.6 * s
                and ch <= 1.8 * s
            )
            if d <= max_dist or in_bn_zone:
                owner_of_lbl[lbl] = sys_idx
                added_pts.append((ys, xs))
                changed = True
            else:
                remaining.append(lbl)
        candidates = remaining
        if not changed or not candidates:
            break
        if budget is not None and budget.spent("outer margin bands"):
            # One-shot fallback: keep what is already close enough, drop the rest as chrome.
            for lbl in candidates:
                if d_cache.get(lbl, 1e9) <= max_dist:
                    owner_of_lbl[lbl] = sys_idx
            candidates = [lbl for lbl in candidates if owner_of_lbl[lbl] != sys_idx]
            break
        upd_x0, upd_x1 = _update_dt_incremental(dt, added_pts, max_dist + 4.0)

    for lbl in candidates:
        owner_of_lbl[lbl] = -1


def _reassign_stray_isolated_marks(
    page_systems: list[System],
    labels: np.ndarray,
    stats: np.ndarray,
    owner_of_lbl: np.ndarray,
) -> int:
    """Move isolated marks that the integrity check would call wrong-staff. Returns count moved."""
    k_total = len(page_systems)
    if k_total < 2:
        return 0
    h, w = labels.shape
    n_lbl = stats.shape[0]
    sys_touch = np.zeros((n_lbl, k_total), dtype=bool)
    for si, so in enumerate(page_systems):
        by0 = max(0, int(np.floor(so.line_ys[0] - 0.15 * so.staff_space)))
        by1 = min(h, int(np.ceil(so.line_ys[4] + 0.15 * so.staff_space)) + 1)
        bx0 = max(0, int(np.floor(so.staff_x0)))
        bx1 = min(w, int(np.ceil(so.staff_x1)) + 1)
        if by1 > by0 and bx1 > bx0:
            ids = np.unique(labels[by0:by1, bx0:bx1])
            sys_touch[ids[ids > 0], si] = True
    isolated = ~sys_touch.any(axis=1)
    isolated[0] = False
    cand = [
        int(l)
        for l in np.nonzero(isolated)[0]
        if 0 <= owner_of_lbl[l] < k_total and int(stats[l, cv2.CC_STAT_AREA]) >= 6
    ]
    if not cand:
        return 0
    touch_masks: dict[int, np.ndarray] = {}

    def _touch_mask(si: int) -> np.ndarray:
        if si not in touch_masks:
            touch_masks[si] = sys_touch[:, si][labels]
        return touch_masks[si]

    def _local_dist(si: int, cy0: float, cy1: float, lx0: int, lx1: int, chain: bool, s: float) -> float:
        so = page_systems[si]
        staff_d = max(0.0, so.line_ys[0] - cy1, cy0 - so.line_ys[4])
        rows = np.where(_touch_mask(si)[:, lx0:lx1].any(axis=1))[0]
        if rows.size == 0:
            return staff_d
        if not chain:
            return min(staff_d, float(np.min(np.maximum(0.0, np.maximum(rows - cy1, cy0 - rows)))))
        o_min, o_max = float(rows.min()), float(rows.max())
        hop = max(3.0, 1.02 * s)
        loc = [
            int(l)
            for l in np.unique(labels[:, lx0:lx1])
            if l > 0 and isolated[l] and int(stats[l, cv2.CC_STAT_AREA]) >= 6
            and owner_of_lbl[l] == si
        ]
        grew = True
        while grew:
            grew = False
            rem = []
            for l in loc:
                ly0 = float(stats[l, cv2.CC_STAT_TOP])
                ly1 = ly0 + float(stats[l, cv2.CC_STAT_HEIGHT])
                if max(0.0, o_min - ly1, ly0 - o_max) <= hop:
                    o_min, o_max, grew = min(o_min, ly0), max(o_max, ly1), True
                else:
                    rem.append(l)
            loc = rem
        return min(staff_d, max(0.0, o_min - cy1, cy0 - o_max))

    # Decide per word, not per letter: group candidates with the same owner that sit side by
    # side (horizontal gap <= 1 s, overlapping rows), so a word like "Tempo I." moves whole.
    s_med = float(np.median([so.staff_space for so in page_systems]))
    groups: list[list[int]] = []
    for l in sorted(cand, key=lambda q: (int(owner_of_lbl[q]), int(stats[q, cv2.CC_STAT_LEFT]))):
        x0 = int(stats[l, cv2.CC_STAT_LEFT])
        y0 = int(stats[l, cv2.CC_STAT_TOP])
        y1 = y0 + int(stats[l, cv2.CC_STAT_HEIGHT])
        placed = False
        for g in groups:
            if int(owner_of_lbl[g[0]]) != int(owner_of_lbl[l]):
                continue
            gx1 = max(int(stats[q, cv2.CC_STAT_LEFT] + stats[q, cv2.CC_STAT_WIDTH]) for q in g)
            gy0 = min(int(stats[q, cv2.CC_STAT_TOP]) for q in g)
            gy1 = max(int(stats[q, cv2.CC_STAT_TOP] + stats[q, cv2.CC_STAT_HEIGHT]) for q in g)
            if x0 - gx1 <= 1.0 * s_med and min(y1, gy1) - max(y0, gy0) > 0:
                g.append(l)
                placed = True
                break
        if not placed:
            groups.append([l])

    def _decide(g: list[int]) -> int | None:
        si = int(owner_of_lbl[g[0]])
        so = page_systems[si]
        s = float(so.staff_space)
        cx0 = min(int(stats[q, cv2.CC_STAT_LEFT]) for q in g)
        cy0 = float(min(int(stats[q, cv2.CC_STAT_TOP]) for q in g))
        cx1 = max(int(stats[q, cv2.CC_STAT_LEFT] + stats[q, cv2.CC_STAT_WIDTH]) for q in g)
        cy1 = float(max(int(stats[q, cv2.CC_STAT_TOP] + stats[q, cv2.CC_STAT_HEIGHT]) for q in g))
        cmy = 0.5 * (cy0 + cy1)
        if so.line_ys[0] - 2.0 * s <= cmy <= so.line_ys[4] + 2.0 * s:
            return None
        if max(0.0, so.line_ys[0] - cy1, cy0 - so.line_ys[4]) < 2.2 * s:
            return None
        lx0 = max(0, cx0 - int(round(2.0 * s)))
        lx1 = min(w, cx1 + int(round(2.0 * s)))
        best = None
        for aj in (si - 1, si + 1):
            if not 0 <= aj < k_total:
                continue
            ao = page_systems[aj]
            if max(0.0, ao.line_ys[0] - cy1, cy0 - ao.line_ys[4]) > 1.35 * s:
                continue
            adj_eff = _local_dist(aj, cy0, cy1, lx0, lx1, False, s)
            # A mark reaching into the 0.35 s keep-out next to the other staff cannot fit in its
            # owner's crop (it would be clipped), so it goes to the staff it sits on.
            if aj > si:
                outside_owner_crop = cy1 > ao.line_ys[0] - 0.35 * s - 1.0
            else:
                outside_owner_crop = cy0 < ao.line_ys[4] + 0.35 * s + 1.0
            own_eff = float("inf") if outside_owner_crop else _local_dist(si, cy0, cy1, lx0, lx1, True, s)
            if adj_eff + 0.65 * s < own_eff and (best is None or adj_eff < best[0]):
                best = (adj_eff, aj)
        return None if best is None else best[1]

    # Decide per word; when a word stays, each of its marks still gets its own decision.
    moved = 0
    for g in groups:
        target = _decide(g)
        if target is not None:
            for q in g:
                owner_of_lbl[q] = target
            moved += len(g)
            continue
        if len(g) > 1:
            for q in g:
                tq = _decide([q])
                if tq is not None:
                    owner_of_lbl[q] = tq
                    moved += 1
    return moved


def compute_page_staff_ownership(
    page: PageImage,
    page_systems: list[System],
    cfg: Config | None = None,
) -> PageOwnership:
    """Partition every ink component on `page` to its owning system or chrome (-1).

    Work is capped: above `cfg.ownership_max_components` components, nearby specks are
    grouped first, and after `cfg.ownership_page_time_limit_s` seconds the remaining
    components are assigned in one shot (nearest staff) with a warning in `notes`.
    """
    cfg = cfg or Config()
    budget = _Budget(cfg.ownership_page_time_limit_s)
    notes: list[str] = []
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
    cap = int(cfg.ownership_max_components)
    if cap > 0 and n_lbl - 1 > cap:
        n_raw = n_lbl - 1
        k = 3
        while True:
            grouped = cv2.dilate(bw, np.ones((k, k), np.uint8))
            n_g, lab_g, stats_g, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
            if n_g - 1 <= cap or k >= 15:
                break
            k += 2
        labels = (lab_g * bw).astype(np.int32)
        n_lbl, stats = n_g, stats_g
        notes.append(
            f"{n_raw:,} ink pieces on the page (over the {cap:,} cap): grouped pieces within "
            f"{k} px into {n_lbl - 1:,} before assigning them to staves"
        )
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
        _seed_ledger_direction(-1, sys.line_ys[0], prev_limit, sys, k, n_lbl, stats, owner_of_lbl, budget)
        _seed_ledger_direction(+1, sys.line_ys[4], next_limit, sys, k, n_lbl, stats, owner_of_lbl, budget)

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
        # Ink joined to BOTH staves (split later, in step 6) is still each staff's own ink on
        # its side of the gap: without it a staff can look empty and lose its gap markings.
        y_mid = 0.5 * (prev_sys.line_ys[4] + curr_sys.line_ys[0])
        rows = np.arange(y_a, y_b)[:, None]
        for lbl_sp, hits_sp in split_lbls:
            in_prev, in_curr = (k - 1) in hits_sp, k in hits_sp
            if not (in_prev or in_curr):
                continue
            on = sub_lbl == lbl_sp
            if not on.any():
                continue
            if in_prev and in_curr:
                mask_prev |= on & (rows <= y_mid)
                mask_curr |= on & (rows > y_mid)
            elif in_prev:
                mask_prev |= on
            else:
                mask_curr |= on
        dt_prev = cv2.distanceTransform((~mask_prev).astype(np.uint8), cv2.DIST_L2, 5)
        dt_curr = cv2.distanceTransform((~mask_curr).astype(np.uint8), cv2.DIST_L2, 5)
        dp_cache: dict[int, float] = {}
        dc_cache: dict[int, float] = {}
        p_x0, p_x1 = 0, w
        c_x0, c_x1 = 0, w

        while unassigned:
            scored: list[tuple[float, int, int]] = []
            for lbl in unassigned:
                ys, xs = comp_pts[lbl]
                if len(ys) == 0:
                    scored.append((1e9, k, lbl))
                    continue
                cx, cy, cw, ch, _ = [int(v) for v in stats[lbl]]
                if lbl not in dp_cache or (cx < p_x1 and (cx + cw) > p_x0):
                    dp_cache[lbl] = _fast_p25(dt_prev[ys, xs])
                if lbl not in dc_cache or (cx < c_x1 and (cx + cw) > c_x0):
                    dc_cache[lbl] = _fast_p25(dt_curr[ys, xs])
                dp = dp_cache[lbl]
                dc = dc_cache[lbl]
                in_bn_zone = (
                    cx >= curr_sys.staff_x0 - 2.5 * s  # some layouts set numbers left of the staff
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
            added_prev: list[tuple[np.ndarray, np.ndarray]] = []
            added_curr: list[tuple[np.ndarray, np.ndarray]] = []
            for d, own, lbl in scored:
                if d <= cutoff or not assigned_set:
                    owner_of_lbl[lbl] = own
                    if own == k - 1:
                        added_prev.append(comp_pts[lbl])
                    else:
                        added_curr.append(comp_pts[lbl])
                    assigned_set.add(lbl)
                else:
                    break
            unassigned = [lbl for lbl in unassigned if lbl not in assigned_set]
            if not unassigned:
                break
            if budget.spent("between-staff markings"):
                # One-shot fallback: give every remaining piece to its currently nearer staff.
                for lbl in unassigned:
                    dp = dp_cache.get(lbl, 1e9)
                    dc = dc_cache.get(lbl, 1e9)
                    owner_of_lbl[lbl] = (k - 1) if dp <= dc else k
                unassigned = []
                break
            max_rem_p = max(dp_cache.get(lbl, 0.0) for lbl in unassigned)
            max_rem_c = max(dc_cache.get(lbl, 0.0) for lbl in unassigned)
            p_x0, p_x1 = _update_dt_incremental(dt_prev, added_prev, max_rem_p)
            c_x0, c_x1 = _update_dt_incremental(dt_curr, added_curr, max_rem_c)

    # 3b. Second opinion on isolated between-staff marks (the same rule the output integrity
    # check applies): a mark far from the staff it was chained to but right next to the
    # other staff belongs to that other staff (e.g. a tempo word above a line on a busy scan).
    moved = _reassign_stray_isolated_marks(page_systems, labels, stats, owner_of_lbl)
    if moved:
        notes.append(f"moved {moved} isolated mark(s) to the staff they sit next to")

    # 4 & 5. Above S_0 and below S_{K-1}
    _assign_outer_margin_band(-1, page_systems[0], 0, labels, stats, owner_of_lbl, h, w, budget)
    _assign_outer_margin_band(+1, page_systems[-1], k_total - 1, labels, stats, owner_of_lbl, h, w, budget)
    if budget.hit:
        notes.append(
            f"ownership time limit ({cfg.ownership_page_time_limit_s:g}s) reached in "
            f"{', '.join(budget.hit)}: remaining marks were given to the nearest staff in one step"
        )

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
        _keep_dark_pieces_whole(page, page_systems, labels, lbl, stats, hits, owner_map)

    # 6b. Same second opinion at the output check's ink threshold (gray < 200): marks that are
    # isolated at that threshold may be joined to staff ink by light pixels at 232.
    moved_px = _reassign_dark_isolated_pieces(page, page_systems, owner_map)
    if moved_px:
        notes.append(f"moved {moved_px} isolated dark mark(s) to the staff they sit next to")

    # 7. Compute tight non-intrusive crop bounds covering all owned ink for each system
    crop_bounds: list[tuple[int, int]] = []
    for k, sys in enumerate(page_systems):
        s = sys.staff_space
        xa = max(0, int(round(sys.staff_x0 - 1.1 * s)))
        xb = min(w, int(np.ceil(sys.staff_x1 + 0.35 * s)))
        owned_ys = np.where((owner_map[:, xa:xb] == k).any(axis=1))[0]
        # Layout may widen a line's crop sideways (up to ~3 s left, 8 s right) to keep owned
        # ink whole; dark owned ink in those margins must fit vertically too.
        xa_w = max(0, int(round(sys.staff_x0 - 4.1 * s)))
        xb_w = min(w, int(np.ceil(sys.staff_x1 + 8.4 * s)))
        side = np.zeros(h, dtype=bool)
        for c0, c1 in ((xa_w, xa), (xb, xb_w)):
            if c1 > c0:
                side |= ((owner_map[:, c0:c1] == k) & (page.gray[:, c0:c1] < 200)).any(axis=1)
        if side.any():
            owned_ys = np.union1d(owned_ys, np.where(side)[0])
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
            # Owned ink cut by the keep-out row: grow toward the neighbour, stopping 2 px short.
            ya_lim = int(np.floor(page_systems[k - 1].line_ys[4])) + 2
            while ya > ya_lim and _owned_dark_row(page.gray, owner_map, k, ya, xa, xb):
                ya -= 1
        if k + 1 < k_total:
            yb = min(yb, int(round(page_systems[k + 1].line_ys[0] - 0.35 * s)))
            yb_lim = int(np.ceil(page_systems[k + 1].line_ys[0])) - 1
            while yb < yb_lim and _owned_dark_row(page.gray, owner_map, k, yb - 1, xa, xb):
                yb += 1
        if yb <= ya + 4:
            ya = max(0, int(round(sys.line_ys[0] - 1.0 * s)))
            yb = min(h, int(round(sys.line_ys[4] + 1.0 * s)))
        crop_bounds.append((int(ya), int(yb)))

    return PageOwnership(
        page_number=page.page_number,
        owner_map=owner_map,
        crop_bounds=crop_bounds,
        notes=notes,
    )


def _reassign_dark_isolated_pieces(
    page: PageImage, page_systems: list[System], owner_map: np.ndarray
) -> int:
    if len(page_systems) < 2:
        return 0
    dark = (page.gray < 200).astype(np.uint8)
    n_d, lab_d, st_d, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    if n_d <= 1:
        return 0
    # Majority owner of each dark piece (unowned pixels ignored).
    flat_lab = lab_d.ravel()
    flat_own = owner_map.ravel()
    sel = (flat_lab > 0) & (flat_own >= 0)
    owner_d = np.full(n_d, -2, dtype=np.int32)
    if sel.any():
        k_total = len(page_systems)
        counts = np.zeros((n_d, k_total), dtype=np.int64)
        np.add.at(counts, (flat_lab[sel], flat_own[sel]), 1)
        has = counts.sum(axis=1) > 0
        owner_d[has] = np.argmax(counts[has], axis=1)
    before = owner_d.copy()
    moved = _reassign_stray_isolated_marks(page_systems, lab_d, st_d, owner_d)
    if not moved:
        return 0
    changed = np.nonzero(owner_d != before)[0]
    h, w = owner_map.shape
    for c in changed:
        x, y, cw, ch, _ = [int(v) for v in st_d[c]]
        x0, y0 = max(0, x - 2), max(0, y - 2)
        x1, y1 = min(w, x + cw + 2), min(h, y + ch + 2)
        piece = (lab_d[y0:y1, x0:x1] == c).astype(np.uint8)
        # The piece plus its light fringe that still belongs to the old staff.
        ring = cv2.dilate(piece, np.ones((3, 3), np.uint8)) > 0
        sub = owner_map[y0:y1, x0:x1]
        sub[(piece > 0) | (ring & (sub == before[c]))] = int(owner_d[c])
    return int(len(changed))


def _owned_dark_row(gray: np.ndarray, owner_map: np.ndarray, k: int, y: int, xa: int, xb: int) -> bool:
    if not 0 <= y < gray.shape[0]:
        return False
    return bool(((gray[y, xa:xb] < 200) & (owner_map[y, xa:xb] == k)).any())


def _keep_dark_pieces_whole(
    page: PageImage,
    page_systems: list[System],
    labels: np.ndarray,
    lbl: int,
    stats: np.ndarray,
    hits: list[int],
    owner_map: np.ndarray,
) -> None:
    """After a row cut through a light-ink blob spanning two staves, give each darker piece
    (gray < 200, as the output check sees ink) that touches only ONE of those staves wholly
    to that staff, so the cut never slices a glyph or line that belongs to one staff."""
    cx, cy, cw, ch, _ = [int(v) for v in stats[lbl]]
    sub_lbl = labels[cy : cy + ch, cx : cx + cw] == lbl
    dark = (sub_lbl & (page.gray[cy : cy + ch, cx : cx + cw] < 200)).astype(np.uint8)
    n, lab, _, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    if n <= 1:
        return
    touch = np.zeros((n, len(hits)), dtype=bool)
    for j, k in enumerate(hits):
        so = page_systems[k]
        by0 = max(0, int(np.floor(so.line_ys[0] - 0.15 * so.staff_space)) - cy)
        by1 = min(ch, int(np.ceil(so.line_ys[4] + 0.15 * so.staff_space)) + 1 - cy)
        bx0 = max(0, int(np.floor(so.staff_x0)) - cx)
        bx1 = min(cw, int(np.ceil(so.staff_x1)) + 1 - cx)
        if by1 > by0 and bx1 > bx0:
            ids = np.unique(lab[by0:by1, bx0:bx1])
            touch[ids[ids > 0], j] = True
    sub_owner = owner_map[cy : cy + ch, cx : cx + cw]
    for piece in range(1, n):
        js = np.nonzero(touch[piece])[0]
        if len(js) == 1:
            sub_owner[lab == piece] = hits[int(js[0])]


def build_foreign_mask(
    owner_sub: np.ndarray,
    system_local_idx: int,
    gray_sub: np.ndarray | None = None,
) -> np.ndarray:
    """Return boolean mask of foreign-staff / chrome ink (with anti-aliased fringe), protecting owned ink.

    With `gray_sub`, foreign pixels that are visibly dark (< 250) are always masked, even right
    next to owned ink: where one blob of ink is split between two staves (common on scans),
    the other staff's half must not stay in this crop."""
    foreign_core_b = (owner_sub != system_local_idx) & (owner_sub != -2)
    if not foreign_core_b.any():
        return np.zeros(owner_sub.shape, dtype=bool)
    foreign_core = foreign_core_b.astype(np.uint8)
    owned_core = (owner_sub == system_local_idx).astype(np.uint8)
    f_dil = cv2.dilate(foreign_core, np.ones((7, 7), np.uint8)) > 0
    o_dil = cv2.dilate(owned_core, np.ones((3, 3), np.uint8)) > 0
    mask = f_dil & (~o_dil)
    if gray_sub is not None:
        mask |= foreign_core_b & (gray_sub < 250)
    return mask
