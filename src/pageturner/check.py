"""Step 6b: Independent per-movement bar continuity verification (fail loudly on mismatch)."""

from __future__ import annotations

import cv2
import numpy as np

from pageturner.models import (
    BarCountCheck,
    LineSlice,
    Movement,
    PageImage,
    PagePlan,
    RenderedLineMetrics,
    System,
)
from pageturner.staffs import erase_staff_lines, refine_local_line_ys


class BarCountMismatchError(RuntimeError):
    """Raised when bars are missing, duplicated, out of order, or altered across movements."""


def _format_bar_range(start_bar: int, end_bar: int) -> str:
    return str(start_bar) if start_bar == end_bar else f"{start_bar}-{end_bar}"


def _independent_count_system_barlines(page: PageImage, sys: System) -> list[float]:
    """Count interior/ending barlines directly on `page.gray` independently of `barlines.py`.

    Uses morphological vertical opening to extract vertical strokes spanning `[y0..y4]`,
    followed by local staff-line erasure and morphological notehead/beam/hollow-notehead
    rejection before clustering multi-stroke (double/repeat/final) barlines.
    """
    s = float(sys.staff_space)
    if s <= 0.0:
        return []
    h, w = page.gray.shape
    xa = max(0, int(round(sys.staff_x0)))
    xb = min(w, int(round(sys.staff_x1)) + 4)
    x_mid = 0.5 * (sys.staff_x0 + sys.staff_x1)
    y0_min = min(
        sys.line_ys[0],
        sys.line_ys[0] + sys.staff_slope * (xb - x_mid),
        sys.line_ys[0] + sys.staff_slope * (xa - x_mid),
    )
    y4_max = max(
        sys.line_ys[4],
        sys.line_ys[4] + sys.staff_slope * (xb - x_mid),
        sys.line_ys[4] + sys.staff_slope * (xa - x_mid),
    )
    ya = max(0, int(round(y0_min - 1.8 * s)))
    yb = min(h, int(round(y4_max + 1.8 * s)))
    if xb <= xa + 6 or yb <= ya + 8:
        return []

    sub = page.gray[ya:yb, xa:xb]
    bw = (sub < 195).astype(np.uint8) * 255
    bw_c = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
    v_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(5, int(round(3.4 * s)))))
    v_only = cv2.morphologyEx(bw_c, cv2.MORPH_OPEN, v_k)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(v_only, connectivity=8)

    hdr_cut = max(sys.staff_x0 + 1.0 * s, sys.content_x0 - 0.35 * s)
    e_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (max(3, int(round(0.42 * s))), max(3, int(round(0.42 * s)))),
    )
    b_k = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(5, int(round(0.95 * s))), max(3, int(round(0.26 * s)))),
    )
    pad_x = max(8, int(round(1.4 * s)))

    strokes: list[tuple[float, bool]] = []
    for lbl in range(1, n_cc):
        cx, cy, cw, ch, _ = [int(v) for v in stats[lbl]]
        ax = xa + cx + 0.5 * cw
        if ax < hdr_cut:
            continue
        dy = sys.staff_slope * (ax - x_mid)
        y0_rel = sys.line_ys[0] + dy - ya
        y4_rel = sys.line_ys[4] + dy - ya
        top_err = (cy - y0_rel) / s
        bot_err = (cy + ch - y4_rel) / s
        if not (-0.48 <= top_err <= 0.28 and -0.22 <= bot_err <= 0.65 and 3.85 * s <= ch <= 4.85 * s):
            continue

        if cw >= max(4, int(round(0.42 * s))):
            strokes.append((ax, True))
            continue

        lx0 = max(0, cx - pad_x)
        lx1 = min(bw.shape[1], cx + cw + pad_x)
        loc = bw[:, lx0:lx1]
        loc_ys = refine_local_line_ys(loc, tuple(ly + dy - ya for ly in sys.line_ys), s)
        lcl = erase_staff_lines(loc, loc_ys, s)
        sx0 = cx - lx0
        sx1 = sx0 + cw
        lnv = lcl.copy()
        lnv[:, max(0, sx0 - 1) : min(lnv.shape[1], sx1 + 1)] = 0

        ny0 = max(0, int(round(loc_ys[0] - 0.8 * s)))
        ny1 = min(loc.shape[0], int(round(loc_ys[4] + 0.8 * s)))
        if ny1 <= ny0:
            continue

        nh = cv2.morphologyEx(lnv, cv2.MORPH_OPEN, e_k)
        if int((nh[ny0:ny1, max(0, sx0 - 2) : min(nh.shape[1], sx1 + 2)] > 0).sum()) >= max(
            4, int(round(0.10 * s * s))
        ):
            continue

        bm_lcl = cv2.morphologyEx(lcl, cv2.MORPH_OPEN, b_k)
        c_lcl = int((bm_lcl[ny0:ny1, max(0, sx0 - 2) : min(bm_lcl.shape[1], sx1 + 2)] > 0).sum())
        if c_lcl >= max(12, int(round(0.14 * s * s))):
            continue

        cnts, hier = cv2.findContours(lnv[ny0:ny1, :], cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        has_hollow = False
        if hier is not None:
            for ci, c in enumerate(cnts):
                if hier[0][ci][3] != -1:
                    hx, _, hw, hh = cv2.boundingRect(c)
                    if (
                        0.35 * s <= hw <= 1.3 * s
                        and 0.30 * s <= hh <= 1.0 * s
                        and hx <= sx1 + 3
                        and hx + hw >= sx0 - 3
                    ):
                        has_hollow = True
                        break
        if has_hollow:
            continue

        strokes.append((ax, False))

    if not strokes:
        return []

    strokes.sort(key=lambda t: t[0])
    clustered: list[list[tuple[float, bool]]] = []
    cluster_gap = max(3.0, 0.90 * s)
    for ax, thk in strokes:
        if not clustered or ax - clustered[-1][-1][0] > cluster_gap:
            clustered.append([(ax, thk)])
        else:
            clustered[-1].append((ax, thk))

    out: list[float] = []
    for grp in clustered:
        gx = float(sum(t[0] for t in grp) / len(grp))
        has_thk = any(t[1] for t in grp)
        if not out and (gx - sys.content_x0 < 1.2 * s or (has_thk and gx - sys.content_x0 <= 2.6 * s)):
            continue
        out.append(gx)
    return out


def verify_bar_counts(
    systems: list[System],
    page_plans: list[PagePlan],
    movements: list[Movement],
    rendered_metrics: list[RenderedLineMetrics] | None = None,
    pages: list[PageImage] | None = None,
    reading_warnings: list[str] | None = None,
) -> list[BarCountCheck]:
    """Independently verify complete, exact-once, in-order bar continuity per movement.

    If `reading_warnings` is given, a disagreement between the two barline readers on an
    original line is recorded there (a reading guess) instead of stopping the run; the
    original-vs-output checks below always stay strict.

    Enforces:
    - Raw detected multi-bar rest counts on every measure are never silently altered.
    - Independent second-pass barline count on page images agrees with detected measures.
    - Trusted printed bar-number anchors match system and output start bars.
    - Every original system is covered in non-decreasing order with full bar span.
    - Every bar 1..movement.bar_count in each movement appears exact-once in order.
    - Mid-line splits preserve exact contiguous bar numbers and unmutated system spans.
    - Rendered line metrics match planned slices identically when provided.
    """
    mvt_map = {m.index: m for m in movements}
    sys_by_idx = {sys.global_index: sys for sys in systems}
    page_map = {p.page_number: p for p in pages} if pages is not None else {}

    # 1. Check original system & detected multi-bar rest integrity
    orig_by_mvt: dict[int, int] = {}
    for sys in systems:
        label = mvt_map.get(sys.movement_index).label if sys.movement_index in mvt_map else str(sys.movement_index)
        if page_map and sys.orig_page in page_map and not page_map[sys.orig_page].is_title_page:
            ind_bars = _independent_count_system_barlines(page_map[sys.orig_page], sys)
            if len(ind_bars) != len(sys.measures):
                msg = (
                    f"Independent barline count mismatch in Movement {label} "
                    f"(orig p{sys.orig_page} S{sys.orig_system}): "
                    f"detected_measures={len(sys.measures)} != independent_barlines={len(ind_bars)}"
                )
                if reading_warnings is None:
                    raise BarCountMismatchError(msg)
                note = (
                    f"Movement {label} p{sys.orig_page} S{sys.orig_system} (bars {sys.first_bar}-{sys.last_bar}): "
                    f"the two barline readers disagree ({len(sys.measures)} vs {len(ind_bars)} bars); "
                    f"kept {len(sys.measures)}. Check this line's bar numbers."
                )
                if note not in reading_warnings:
                    reading_warnings.append(note)
        if sys.trusted_printed_bar_number is not None and sys.first_bar != sys.trusted_printed_bar_number:
            raise BarCountMismatchError(
                f"Bar anchor mismatch in Movement {label} (p{sys.orig_page} S{sys.orig_system}): "
                f"printed bar number {sys.trusted_printed_bar_number} != assigned start bar {sys.first_bar}"
            )
        for m in sys.measures:
            if m.bar_span == 0 and m.bar_start == 0 and m.bar_end == 0:
                continue
            m_span = m.bar_end - m.bar_start + 1
            if m.has_multibar_rest and m_span != m.detected_multibar_count:
                raise BarCountMismatchError(
                    f"Multi-bar rest mismatch in Movement {label} (p{sys.orig_page} S{sys.orig_system}): "
                    f"detected {m.detected_multibar_count}-bar rest was assigned bars {m.bar_start}-{m.bar_end}"
                )
        sys_bars = sum(m.bar_span for m in sys.measures)
        orig_by_mvt[sys.movement_index] = orig_by_mvt.get(sys.movement_index, 0) + sys_bars

    # 2. Collect planned output slices & enforce system/anchor/mid-line invariants
    out_by_mvt: dict[int, int] = {}
    out_ranges_by_mvt: dict[int, list[tuple[int, int]]] = {}
    seen_sys_ranges: dict[int, list[tuple[int, int]]] = {}
    all_planned: list[tuple[int, LineSlice]] = []

    prev_sys_idx = -1
    for plan in page_plans:
        for ln in plan.lines:
            all_planned.append((plan.output_page, ln))
            m_idx = ln.movement_index
            label = mvt_map.get(m_idx).label if m_idx in mvt_map else str(m_idx)

            src_sys = sys_by_idx.get(ln.global_system_index)
            if src_sys is None:
                raise BarCountMismatchError(
                    f"Unknown system index {ln.global_system_index} on output page {plan.output_page} "
                    f"in Movement {label} (bars {_format_bar_range(ln.bar_start, ln.bar_end)})"
                )
            if ln.global_system_index < prev_sys_idx:
                raise BarCountMismatchError(
                    f"Out-of-order system p{ln.orig_page} S{ln.orig_system} on output page {plan.output_page} "
                    f"in Movement {label} (bars {_format_bar_range(ln.bar_start, ln.bar_end)})"
                )
            prev_sys_idx = ln.global_system_index

            if not ln.is_continuation and ln.bar_start != src_sys.first_bar:
                raise BarCountMismatchError(
                    f"System start mismatch in Movement {label} (output p{plan.output_page}, "
                    f"orig p{ln.orig_page} S{ln.orig_system}): expected bar {src_sys.first_bar}, got {ln.bar_start}"
                )
            if (
                not ln.is_continuation
                and src_sys.trusted_printed_bar_number is not None
                and ln.bar_start != src_sys.trusted_printed_bar_number
            ):
                raise BarCountMismatchError(
                    f"Printed bar anchor mismatch in Movement {label} (output p{plan.output_page}, "
                    f"orig p{ln.orig_page} S{ln.orig_system}): printed {src_sys.trusted_printed_bar_number}, "
                    f"got {ln.bar_start}"
                )

            span = ln.bar_end - ln.bar_start + 1
            if span <= 0:
                raise BarCountMismatchError(
                    f"Invalid empty bar range [{ln.bar_start}..{ln.bar_end}] in Movement {label}"
                )
            out_by_mvt[m_idx] = out_by_mvt.get(m_idx, 0) + span
            out_ranges_by_mvt.setdefault(m_idx, []).append((ln.bar_start, ln.bar_end))
            seen_sys_ranges.setdefault(ln.global_system_index, []).append((ln.bar_start, ln.bar_end))

    # 3. Verify every original system is completely covered in exact order, including mid-line splits
    for sys in systems:
        label = mvt_map.get(sys.movement_index).label if sys.movement_index in mvt_map else str(sys.movement_index)
        cov = seen_sys_ranges.get(sys.global_index, [])
        if not cov:
            raise BarCountMismatchError(
                f"Missing original system in Movement {label} (orig p{sys.orig_page} S{sys.orig_system}): "
                f"missing bars {_format_bar_range(sys.first_bar, sys.last_bar)}"
            )
        exp_sys_bar = sys.first_bar
        for bs, be in cov:
            if bs > exp_sys_bar:
                raise BarCountMismatchError(
                    f"Bar gap in Movement {label} (orig p{sys.orig_page} S{sys.orig_system}): "
                    f"missing bars {_format_bar_range(exp_sys_bar, bs - 1)}"
                )
            if bs < exp_sys_bar:
                raise BarCountMismatchError(
                    f"Bar overlap in Movement {label} (orig p{sys.orig_page} S{sys.orig_system}): "
                    f"duplicate bars {_format_bar_range(bs, min(be, exp_sys_bar - 1))}"
                )
            exp_sys_bar = be + 1
        if exp_sys_bar - 1 != sys.last_bar:
            raise BarCountMismatchError(
                f"Truncated system in Movement {label} (orig p{sys.orig_page} S{sys.orig_system}): "
                f"missing bars {_format_bar_range(exp_sys_bar, sys.last_bar)} "
                f"(covered {sys.first_bar}..{exp_sys_bar - 1} of {sys.first_bar}..{sys.last_bar})"
            )

    for idx_l in range(len(all_planned) - 1):
        p_a, ln_a = all_planned[idx_l]
        p_b, ln_b = all_planned[idx_l + 1]
        if ln_a.global_system_index == ln_b.global_system_index:
            label = mvt_map.get(ln_a.movement_index).label if ln_a.movement_index in mvt_map else str(ln_a.movement_index)
            if not (ln_a.is_half_left and ln_b.is_continuation) or ln_a.bar_end + 1 != ln_b.bar_start:
                raise BarCountMismatchError(
                    f"Invalid mid-line split in Movement {label} (output p{p_a}->{p_b}, "
                    f"orig p{ln_a.orig_page} S{ln_a.orig_system}): left={ln_a.bar_start}..{ln_a.bar_end}, "
                    f"right={ln_b.bar_start}..{ln_b.bar_end}"
                )
            if abs(ln_a.x_end - ln_b.x_start) > 1.0:
                raise BarCountMismatchError(
                    f"Mid-line cut coordinate mismatch in Movement {label} (orig p{ln_a.orig_page} S{ln_a.orig_system}): "
                    f"x_end={ln_a.x_end:.1f} vs x_start={ln_b.x_start:.1f}"
                )
            src_sys = sys_by_idx[ln_a.global_system_index]
            raw_sum = sum(
                0 if m.bar_span == 0 and m.bar_start == 0 else (m.detected_multibar_count if m.has_multibar_rest else 1)
                for m in src_sys.measures
            )
            any_altered = any(
                (0 if m.bar_span == 0 and m.bar_start == 0 else (m.bar_end - m.bar_start + 1))
                != (0 if m.bar_span == 0 and m.bar_start == 0 else (m.detected_multibar_count if m.has_multibar_rest else 1))
                for m in src_sys.measures
            )
            if any_altered or raw_sum != (src_sys.last_bar - src_sys.first_bar + 1):
                raise BarCountMismatchError(
                    f"Mid-line split on altered system spans in Movement {label} "
                    f"(orig p{src_sys.orig_page} S{src_sys.orig_system}, cut bar {ln_a.bar_end}): "
                    f"raw_span={raw_sum}, reconciled=[{src_sys.first_bar}..{src_sys.last_bar}]"
                )

    # 4. Cross-check rendered metrics if provided
    if rendered_metrics is not None:
        if len(rendered_metrics) != len(all_planned):
            raise BarCountMismatchError(
                f"Rendered line count mismatch: planned={len(all_planned)}, rendered={len(rendered_metrics)}"
            )
        for rm, (out_pg, ln) in zip(rendered_metrics, all_planned):
            if (rm.output_page, rm.orig_page, rm.orig_system, rm.bar_start, rm.bar_end) != (
                out_pg,
                ln.orig_page,
                ln.orig_system,
                ln.bar_start,
                ln.bar_end,
            ):
                raise BarCountMismatchError(
                    f"Rendered line mismatch on output p{out_pg}: "
                    f"planned=({ln.orig_page}, S{ln.orig_system}, {ln.bar_start}-{ln.bar_end}), "
                    f"rendered=({rm.orig_page}, S{rm.orig_system}, {rm.bar_start}-{rm.bar_end})"
                )

    # 5. Per-movement exact-once ascending bar check 1..movement.bar_count
    checks: list[BarCountCheck] = []
    all_mvts = sorted(set(orig_by_mvt.keys()) | set(out_by_mvt.keys()) | set(mvt_map.keys()))

    for m_idx in all_mvts:
        label = mvt_map[m_idx].label if m_idx in mvt_map else str(m_idx)
        orig_cnt = orig_by_mvt.get(m_idx, 0)
        out_cnt = out_by_mvt.get(m_idx, 0)
        target_cnt = mvt_map[m_idx].bar_count if m_idx in mvt_map else orig_cnt

        ranges = out_ranges_by_mvt.get(m_idx, [])
        expected_next = 1
        for bs, be in ranges:
            if bs > expected_next:
                missing_str = _format_bar_range(expected_next, bs - 1)
                raise BarCountMismatchError(
                    f"Bar sequence gap in Movement {label}: missing bars {missing_str} "
                    f"(expected bar {expected_next}, got {bs}..{be}; original={orig_cnt}, output={out_cnt})"
                )
            if bs < expected_next:
                dup_str = _format_bar_range(bs, min(be, expected_next - 1))
                raise BarCountMismatchError(
                    f"Bar sequence duplicate in Movement {label}: duplicate bars {dup_str} "
                    f"(expected bar {expected_next}, got {bs}..{be}; original={orig_cnt}, output={out_cnt})"
                )
            expected_next = be + 1

        if expected_next - 1 != target_cnt:
            missing_str = _format_bar_range(expected_next, target_cnt)
            raise BarCountMismatchError(
                f"Bar-count mismatch in Movement {label}: missing bars {missing_str} "
                f"(original={orig_cnt}, output={expected_next - 1}, expected_end={target_cnt})"
            )

        if orig_cnt != out_cnt:
            raise BarCountMismatchError(
                f"Bar-count mismatch in Movement {label}: original={orig_cnt}, output={out_cnt}"
            )

        checks.append(
            BarCountCheck(
                movement_index=m_idx,
                movement_label=label,
                original_bars=orig_cnt,
                output_bars=out_cnt,
                matched=True,
            )
        )

    return checks
