"""Step 6b: Independent per-movement bar continuity verification (fail loudly on mismatch)."""

from __future__ import annotations

from pageturner.models import BarCountCheck, LineSlice, Movement, PagePlan, RenderedLineMetrics, System


class BarCountMismatchError(RuntimeError):
    """Raised when bars are missing, duplicated, out of order, or altered across movements."""


def _format_bar_range(start_bar: int, end_bar: int) -> str:
    return str(start_bar) if start_bar == end_bar else f"{start_bar}-{end_bar}"


def verify_bar_counts(
    systems: list[System],
    page_plans: list[PagePlan],
    movements: list[Movement],
    rendered_metrics: list[RenderedLineMetrics] | None = None,
) -> list[BarCountCheck]:
    """Independently verify complete, exact-once, in-order bar continuity per movement.

    Enforces:
    - Raw detected multi-bar rest counts on every measure are never silently altered.
    - Trusted printed bar-number anchors match system and output start bars.
    - Every original system is covered in non-decreasing order with full bar span.
    - Every bar 1..movement.bar_count in each movement appears exact-once in order.
    - Mid-line splits preserve exact contiguous bar numbers and unmutated system spans.
    - Rendered line metrics match planned slices identically when provided.
    """
    mvt_map = {m.index: m for m in movements}
    sys_by_idx = {sys.global_index: sys for sys in systems}

    # 1. Check original system & detected multi-bar rest integrity
    orig_by_mvt: dict[int, int] = {}
    for sys in systems:
        label = mvt_map.get(sys.movement_index).label if sys.movement_index in mvt_map else str(sys.movement_index)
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
