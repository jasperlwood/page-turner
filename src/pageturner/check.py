"""Step 6b: Independent per-movement bar-count verification (fail loudly on mismatch)."""

from __future__ import annotations

from dataclasses import dataclass

from pageturner.models import BarCountCheck, Movement, PagePlan, RenderedLineMetrics, System


class BarCountMismatchError(RuntimeError):
    """Raised when original and output bar counts differ in any movement."""


def verify_bar_counts(
    systems: list[System],
    page_plans: list[PagePlan],
    movements: list[Movement],
    rendered_metrics: list[RenderedLineMetrics] | None = None,
) -> list[BarCountCheck]:
    """Independently verify bar counts per movement between original and output.

    Raises BarCountMismatchError naming the movement and both counts if any
    movement mismatches or has skipped/duplicated bars.
    """
    orig_by_mvt: dict[int, int] = {}
    for sys in systems:
        m_idx = sys.movement_index
        sys_bars = sum(m.bar_span for m in sys.measures)
        orig_by_mvt[m_idx] = orig_by_mvt.get(m_idx, 0) + sys_bars

    out_by_mvt: dict[int, int] = {}
    out_ranges_by_mvt: dict[int, list[tuple[int, int]]] = {}
    for plan in page_plans:
        for ln in plan.lines:
            m_idx = ln.movement_index
            span = ln.bar_end - ln.bar_start + 1
            out_by_mvt[m_idx] = out_by_mvt.get(m_idx, 0) + span
            out_ranges_by_mvt.setdefault(m_idx, []).append((ln.bar_start, ln.bar_end))

    if rendered_metrics is not None:
        # Cross-check rendered metrics match page_plans slice counts identically
        rendered_by_page_total = len(rendered_metrics)
        planned_total = sum(len(p.lines) for p in page_plans)
        if rendered_by_page_total != planned_total:
            raise BarCountMismatchError(
                f"Rendered line count mismatch: planned={planned_total}, rendered={rendered_by_page_total}"
            )

    checks: list[BarCountCheck] = []
    all_mvts = sorted(set(orig_by_mvt.keys()) | set(out_by_mvt.keys()))
    mvt_label_map = {m.index: m.label for m in movements}

    for m_idx in all_mvts:
        label = mvt_label_map.get(m_idx, str(m_idx))
        orig_cnt = orig_by_mvt.get(m_idx, 0)
        out_cnt = out_by_mvt.get(m_idx, 0)
        if orig_cnt != out_cnt:
            raise BarCountMismatchError(
                f"Bar-count mismatch in Movement {label}: original={orig_cnt}, output={out_cnt}"
            )

        # Verify contiguous non-overlapping bar coverage in output
        ranges = out_ranges_by_mvt.get(m_idx, [])
        if ranges:
            expected_next = 1
            for bs, be in ranges:
                if bs != expected_next:
                    raise BarCountMismatchError(
                        f"Bar sequence gap/overlap in Movement {label}: "
                        f"expected bar {expected_next}, got [{bs}..{be}] "
                        f"(original={orig_cnt}, output={out_cnt})"
                    )
                expected_next = be + 1
            if expected_next - 1 != orig_cnt:
                raise BarCountMismatchError(
                    f"Bar-count mismatch in Movement {label}: "
                    f"original={orig_cnt}, output_end={expected_next - 1}"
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
