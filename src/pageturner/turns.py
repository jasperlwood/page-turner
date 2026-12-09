"""Step 4: Rule-based turn scoring and Dynamic Programming page-fit planner."""

from __future__ import annotations

from dataclasses import replace

from pageturner.config import Config
from pageturner.fixes import FixesError, ResolvedFixes
from pageturner.models import (
    LineSlice,
    Measure,
    Movement,
    PageImage,
    PagePlan,
    System,
    TurnCandidate,
)


class ManualTurnError(ValueError):
    """Raised when user-supplied --turns are invalid, out of order, or cannot fit >= min_scale."""


def _effective_trailing_beats(m: Measure) -> float:
    if m.has_multibar_rest and m.trailing_rest_beats <= 0.0:
        return float(m.beats_per_bar * max(2, m.multibar_count))
    return float(m.trailing_rest_beats)


def _effective_leading_beats(m: Measure | None) -> float:
    if m is None:
        return 0.0
    if m.has_multibar_rest and m.leading_rest_beats <= 0.0:
        return float(m.beats_per_bar * max(2, m.multibar_count))
    return float(m.leading_rest_beats)


def _contiguous_rest_beats(
    flat_measures: list[tuple[int, int, System, Measure]],
    fm_i: int,
) -> tuple[float, float, float]:
    """Sum unbroken note-to-note silence backward from `fm_i` and forward from `fm_i + 1`."""
    cur_mvt = flat_measures[fm_i][3].movement_index

    def _is_all_rest_bar(bar_m: Measure) -> bool:
        return bool(
            bar_m.is_full_rest_bar
            or bar_m.has_multibar_rest
            or (bar_m.note_count == 0 and (bar_m.has_whole_rest or bar_m.is_cue_rest))
        )

    trail = 0.0
    m0 = flat_measures[fm_i][3]
    if _is_all_rest_bar(m0) or not m0.has_pickup_in_last_beat:
        trail += _effective_trailing_beats(m0)
        if _is_all_rest_bar(m0):
            k = fm_i - 1
            while k >= 0:
                mk = flat_measures[k][3]
                if mk.movement_index != cur_mvt:
                    break
                if _is_all_rest_bar(mk):
                    trail += _effective_trailing_beats(mk)
                    k -= 1
                else:
                    if not mk.has_pickup_in_last_beat:
                        trail += _effective_trailing_beats(mk)
                    break

    lead = 0.0
    k = fm_i + 1
    while k < len(flat_measures):
        mk = flat_measures[k][3]
        if mk.movement_index != cur_mvt:
            break
        if _is_all_rest_bar(mk):
            lead += _effective_leading_beats(mk)
            k += 1
        else:
            lead += _effective_leading_beats(mk)
            break

    return (round(trail + lead, 2), round(trail, 2), round(lead, 2))


def _measure_turn_score(
    m: Measure,
    next_m: Measure | None,
    sys: System,
    is_orig_page_end: bool,
    is_mvt_end: bool,
    mid_line: bool,
    cfg: Config,
    comb_beats_override: float | None = None,
    tr_beats_override: float | None = None,
    ld_beats_override: float | None = None,
) -> tuple[float, str, tuple[str, ...], float, float, float, bool]:
    """Compute shape-based turn score from steeply rising contiguous rest and section structure."""
    reasons: list[str] = []
    flags: list[str] = []
    score = 0.0

    same_mvt_next = (
        next_m
        if (next_m is not None and next_m.movement_index == sys.movement_index)
        else None
    )
    trail_beats = (
        tr_beats_override if tr_beats_override is not None else _effective_trailing_beats(m)
    )
    lead_beats = (
        ld_beats_override
        if ld_beats_override is not None
        else _effective_leading_beats(same_mvt_next)
    )
    combined_beats = (
        comb_beats_override
        if comb_beats_override is not None
        else round(trail_beats + lead_beats, 2)
    )
    slur_cross = bool(m.has_slur_crossing_barline)
    pickup_end = bool(m.has_pickup_in_last_beat and not m.is_full_rest_bar)

    if is_mvt_end:
        score += cfg.score_movement_end
        reasons.append("end of movement")
        flags.append("movement_end")

    # Main factor: unbroken note-to-note silence across barline (steeply rising curve)
    has_adjacent_full_bar = bool(
        m.is_full_rest_bar
        or m.has_multibar_rest
        or (
            same_mvt_next is not None
            and (same_mvt_next.is_full_rest_bar or same_mvt_next.has_multibar_rest)
        )
    )
    if not slur_cross and not pickup_end:
        if combined_beats >= 15.0:
            extra_bars = min(4.0, (combined_beats - 15.0) / 4.0)
            score += cfg.score_rest_4plus_bars_base + cfg.score_rest_4plus_bars_per_bar * extra_bars
            reasons.append(f"{combined_beats:.1f}-beat rest ({trail_beats:.1f} end + {lead_beats:.1f} start)")
            flags.append("multibar_rest")
        elif combined_beats >= 11.0:
            score += cfg.score_rest_3_bars
            reasons.append(
                f"{m.multibar_count}-bar rest"
                if m.has_multibar_rest and lead_beats < 0.5
                else f"{combined_beats:.1f}-beat rest ({trail_beats:.1f} end + {lead_beats:.1f} start)"
            )
            flags.append("multibar_rest")
        elif combined_beats >= 7.0:
            score += cfg.score_rest_2_bars
            reasons.append(
                f"{m.multibar_count}-bar rest"
                if m.has_multibar_rest and lead_beats < 0.5
                else f"{combined_beats:.1f}-beat rest ({trail_beats:.1f} end + {lead_beats:.1f} start)"
            )
            flags.append("multibar_rest")
        elif combined_beats >= cfg.excellent_rest_beats_threshold:
            score += cfg.score_rest_whole_bar
            if has_adjacent_full_bar:
                score += cfg.score_full_bar_rest_bonus
            if m.is_cue_rest and lead_beats < 0.5:
                reasons.append("cue rest bar")
                flags.append("cue_rest")
            elif m.has_whole_rest and lead_beats < 0.5:
                reasons.append("whole rest")
                flags.append("whole_rest")
            elif trail_beats < 0.5 and lead_beats >= 3.5:
                reasons.append(f"next page starts with {lead_beats:.1f}-beat rest")
                flags.append("starts_with_rest")
            else:
                reasons.append(f"{combined_beats:.1f}-beat rest ({trail_beats:.1f} end + {lead_beats:.1f} start)")
                flags.append("combined_rest")
        elif combined_beats >= 2.0:
            score += cfg.score_rest_2_beats_base + cfg.score_rest_2_beats_per_beat * (
                combined_beats - 2.0
            )
            if has_adjacent_full_bar:
                score += cfg.score_full_bar_rest_bonus
            if m.is_cue_rest and lead_beats < 0.5:
                reasons.append("cue rest bar")
                flags.append("cue_rest")
            elif m.has_whole_rest and lead_beats < 0.5:
                reasons.append(f"whole rest ({combined_beats:.1f}b)")
                flags.append("whole_rest")
            elif trail_beats < 0.5 and lead_beats >= 1.5:
                reasons.append(f"next page starts with {lead_beats:.1f}-beat rest")
                flags.append("starts_with_rest")
            else:
                reasons.append(f"{combined_beats:.1f}-beat rest ({trail_beats:.1f} end + {lead_beats:.1f} start)")
                flags.append("combined_rest")
        elif combined_beats >= 1.25:
            short_mult = cfg.fast_tempo_short_rest_factor if m.tempo_is_fast else 1.0
            score += cfg.score_rest_1_5_beats * short_mult
            reasons.append(f"{combined_beats:.1f}-beat partial rest ({trail_beats:.1f} end + {lead_beats:.1f} start)")
            flags.append("partial_rest")
        elif combined_beats >= 0.5:
            short_mult = cfg.fast_tempo_short_rest_factor if m.tempo_is_fast else 1.0
            score += cfg.score_rest_1_beat * short_mult
            reasons.append(f"{combined_beats:.1f}-beat partial rest ({trail_beats:.1f} end + {lead_beats:.1f} start)")
            flags.append("partial_rest")

    # Section-end & fermata preferences
    if m.has_fermata and (m.has_held_note or m.ends_with_kind in ("final", "repeat_end", "double")):
        score += cfg.score_held_note_fermata
        reasons.append("held note with fermata")
        flags.append("fermata")
    elif m.has_held_note and not m.is_busy_running and not slur_cross and not m.is_cue_rest:
        score += cfg.score_held_note
        reasons.append("held note")
        flags.append("held_note")

    if m.is_section_end and not is_mvt_end:
        if combined_beats >= 1.5 and not slur_cross and not pickup_end:
            score += cfg.score_section_end_with_rest
        elif combined_beats >= 0.5 and not slur_cross and not pickup_end:
            score += cfg.score_section_end_partial_rest
        else:
            score += cfg.score_section_end_no_rest
        if m.ends_with_kind == "repeat_end":
            reasons.append("repeat section end")
        elif m.has_key_change_after:
            reasons.append("section end / key change")
        else:
            reasons.append("section end")
        flags.append("section_end")

    if lead_beats >= 1.5:
        flags.append("rest_follows")

    # Heavy shape penalties: slur/tie across turn, pickup in final beat, or busy running passage
    if slur_cross and not is_mvt_end:
        score += cfg.penalty_slur_crossing_turn
        reasons.append("slur/tie crosses turn")
        flags.append("slur_crossing")

    if pickup_end and not is_mvt_end and not m.has_multibar_rest and not m.is_full_rest_bar:
        score += cfg.penalty_pickup_last_beat
        reasons.append("pickup in last beat")
        flags.append("pickup_last_beat")

    if (
        m.is_busy_running
        and not is_mvt_end
        and not m.has_multibar_rest
        and not m.has_whole_rest
        and not m.is_cue_rest
        and combined_beats < 1.0
        and m.ends_with_kind != "repeat_end"
    ):
        score += cfg.penalty_running_passage
        if "pickup_last_beat" not in flags:
            reasons.append("busy running notes")
        flags.append("busy_running")

    # Slight preference for sparser bars on hard no-rest spans (fewest notes tiebreaker)
    if combined_beats < 1.0 and m.note_count > 0 and not is_mvt_end:
        score -= 3.0 * min(16, m.note_count)

    # Avoid turning inside repeat blocks unless at repeat end or movement end
    if m.inside_repeat and m.ends_with_kind not in ("repeat_end", "final") and not is_mvt_end:
        score += cfg.penalty_inside_repeat
        flags.append("inside_repeat")

    # Retain good original page turns when musically sound
    if is_orig_page_end and score >= 25.0 and not slur_cross and not pickup_end:
        score += cfg.score_original_good_turn_bonus
        flags.append("original_good_turn")

    if mid_line:
        score += cfg.penalty_mid_line_cut
        flags.append("mid_line")

    is_hard = bool(
        not is_mvt_end
        and (
            slur_cross
            or pickup_end
            or combined_beats < cfg.hard_turn_rest_threshold
        )
    )

    if not reasons:
        reasons.append("barline (fewest notes)" if m.note_count <= 4 else "continuous passage")
    return (
        float(score),
        "; ".join(reasons),
        tuple(flags),
        combined_beats,
        trail_beats,
        lead_beats,
        is_hard,
    )


def build_turn_candidates(
    systems: list[System],
    movements: list[Movement],
    cfg: Config = Config(),
    required_cuts: set[tuple[int, int]] | None = None,
) -> list[TurnCandidate]:
    """Enumerate all candidate cut points (index 0 = start, index N = end of piece)."""
    if not systems:
        return []

    req_cuts = required_cuts or set()
    mvt_last_bar = {m.index: m.bar_count for m in movements}
    last_sys_on_page: dict[int, int] = {}
    for sys in systems:
        last_sys_on_page[sys.orig_page] = max(
            last_sys_on_page.get(sys.orig_page, 0), sys.orig_system
        )

    candidates: list[TurnCandidate] = [
        TurnCandidate(
            index=0,
            orig_page=systems[0].orig_page,
            orig_system=systems[0].orig_system,
            global_system_index=systems[0].global_index,
            x=systems[0].staff_x0,
            movement_index=systems[0].movement_index,
            cut_after_bar=max(0, systems[0].first_bar - 1),
            mid_line=False,
            reason="start of music",
        )
    ]

    flat_measures: list[tuple[int, int, System, Measure]] = []
    for sys in systems:
        for m_idx, m in enumerate(sys.measures):
            flat_measures.append((sys.global_index, m_idx, sys, m))

    for fm_i, (s_idx, m_idx, sys, m) in enumerate(flat_measures):
        is_last_in_sys = m_idx == len(sys.measures) - 1
        mid_line = not is_last_in_sys
        is_req = (sys.movement_index, m.bar_end) in req_cuts
        staff_w = max(1.0, sys.staff_x1 - sys.staff_x0)
        left_frac = (m.right_barline_x - sys.staff_x0) / staff_w
        right_frac = (sys.staff_x1 - m.right_barline_x) / staff_w
        if mid_line and not is_req:
            if (
                left_frac < cfg.min_half_line_width_frac
                or right_frac < cfg.min_remainder_width_frac
            ) and not (
                m.has_multibar_rest
                or m.has_whole_rest
                or _effective_trailing_beats(m) >= 2.0
            ):
                continue

        prev_m = flat_measures[fm_i - 1][3] if fm_i > 0 else None
        next_m = flat_measures[fm_i + 1][3] if fm_i + 1 < len(flat_measures) else None
        is_orig_page_end = (not mid_line) and (
            sys.orig_system == last_sys_on_page[sys.orig_page]
        )
        is_piece_end = fm_i == len(flat_measures) - 1
        is_mvt_end = is_piece_end or (
            m.bar_end == mvt_last_bar.get(sys.movement_index, -1)
            and (
                m.ends_with_kind == "final"
                or (next_m is not None and next_m.movement_index != sys.movement_index)
            )
        )
        comb_ov, tr_ov, ld_ov = _contiguous_rest_beats(flat_measures, fm_i)
        sc, reason, flags, comb_beats, tr_beats, ld_beats, is_hard = _measure_turn_score(
            m,
            next_m,
            sys,
            is_orig_page_end,
            is_mvt_end,
            mid_line,
            cfg,
            comb_beats_override=comb_ov,
            tr_beats_override=tr_ov,
            ld_beats_override=ld_ov,
        )
        is_multi_bar = bool(m.has_multibar_rest and m.multibar_count >= 2) or (
            (m.is_full_rest_bar or m.has_whole_rest or m.is_cue_rest)
            and prev_m is not None
            and prev_m.movement_index == m.movement_index
            and (prev_m.is_full_rest_bar or prev_m.has_multibar_rest or prev_m.has_whole_rest or prev_m.is_cue_rest)
        )
        is_good_rest_turn = bool(
            is_piece_end
            or is_mvt_end
            or is_req
            or (
                not m.has_slur_crossing_barline
                and (not m.has_pickup_in_last_beat or m.is_full_rest_bar)
                and (
                    is_multi_bar
                    or comb_beats >= cfg.min_acceptable_rest_beats
                    or m.has_fermata
                )
            )
        )
        matched_bl = min(
            sys.barlines,
            key=lambda b: abs(b.x - m.right_barline_x),
            default=None,
        )
        if matched_bl is not None and abs(matched_bl.x - m.right_barline_x) <= 0.8 * sys.staff_space:
            bl_xl = float(matched_bl.x_left)
            bl_xr = float(matched_bl.x_right)
        else:
            bl_xl = float(m.right_barline_x)
            bl_xr = float(m.right_barline_x)

        candidates.append(
            TurnCandidate(
                index=len(candidates),
                orig_page=sys.orig_page,
                orig_system=sys.orig_system,
                global_system_index=s_idx,
                x=m.right_barline_x,
                x_left=bl_xl,
                x_right=bl_xr,
                movement_index=sys.movement_index,
                cut_after_bar=m.bar_end,
                mid_line=mid_line,
                is_piece_end=is_piece_end,
                is_movement_end=is_mvt_end,
                is_original_page_end=is_orig_page_end,
                clef_in_force=m.clef_after,
                key_in_force=m.key_after,
                is_good_rest_turn=is_good_rest_turn,
                score=sc,
                reason=reason,
                flags=flags,
                combined_rest_beats=comb_beats,
                trailing_rest_beats=tr_beats,
                leading_rest_beats=ld_beats,
                has_pickup=m.has_pickup_in_last_beat,
                has_slur_crossing=m.has_slur_crossing_barline,
                is_hard_turn=is_hard,
                is_section_end=bool(m.is_section_end),
            )
        )

    return candidates


def _slice_system_span(
    systems: list[System],
    c_start: TurnCandidate,
    c_end: TurnCandidate,
) -> list[LineSlice]:
    """Convert cut interval (c_start, c_end] into ordered LineSlice objects."""
    slices: list[LineSlice] = []
    s_first = c_start.global_system_index
    if c_start.index > 0 and not c_start.mid_line:
        s_first += 1
    s_last = c_end.global_system_index

    for s_idx in range(s_first, s_last + 1):
        sys = systems[s_idx]
        if not sys.measures:
            continue

        is_cont = (s_idx == s_first) and c_start.index > 0 and c_start.mid_line
        is_half_l = (s_idx == s_last) and c_end.mid_line and not c_end.is_piece_end

        if is_cont:
            x0 = c_start.x
            start_bl_xr = c_start.x_right if c_start.x_right > 0.0 else c_start.x
            b_start = c_start.cut_after_bar + 1
        else:
            x0 = sys.staff_x0
            start_bl_xr = sys.staff_x0
            b_start = sys.first_bar

        if is_half_l:
            x1 = c_end.x
            end_bl_xr = c_end.x_right if c_end.x_right > 0.0 else c_end.x
            b_end = c_end.cut_after_bar
        else:
            x1 = sys.staff_x1
            sys_end_bls = [b.x_right for b in sys.barlines if b.is_system_end]
            end_bl_xr = max([sys.staff_x1] + sys_end_bls)
            b_end = sys.last_bar

        if b_end < b_start:
            continue

        has_printed = (
            sys.has_printed_bar_number
            or sys.printed_bar_number_bbox is not None
            or sys.printed_bar_number is not None
        )
        needs_bn = is_cont or (not has_printed)
        slices.append(
            LineSlice(
                orig_page=sys.orig_page,
                orig_system=sys.orig_system,
                global_system_index=s_idx,
                movement_index=sys.movement_index,
                x_start=float(x0),
                x_end=float(x1),
                staff_x0=float(sys.staff_x0),
                staff_x1=float(sys.staff_x1),
                crop_y0=float(sys.crop_y0),
                crop_y1=float(sys.crop_y1),
                line_ys=sys.line_ys,
                staff_space=sys.staff_space,
                bar_start=b_start,
                bar_end=b_end,
                start_barline_x_right=float(start_bl_xr),
                end_barline_x_right=float(end_bl_xr),
                staff_slope=float(sys.staff_slope),
                is_half_left=is_half_l,
                is_continuation=is_cont,
                needs_bar_number=needs_bn,
                continuation_clef=c_start.clef_in_force if is_cont else sys.opening_clef,
                continuation_key=c_start.key_in_force if is_cont else sys.opening_key,
            )
        )
    return slices


def compute_page_fit(
    lines: list[LineSlice],
    page_h: float,
    cfg: Config = Config(),
    title_height_px: float = 0.0,
) -> tuple[bool, float, float]:
    """Determine if `lines` fit on an output page (tighten gaps first, then shrink >= min_scale).

    Returns (fits, scale, system_gap_px).
    """
    if not lines:
        return (False, 1.0, 0.0)

    usable_h = page_h * (1.0 - cfg.top_margin_frac - cfg.bottom_margin_frac)
    s_med = float(sum(ln.staff_space for ln in lines) / len(lines))
    if title_height_px > 0.0:
        usable_h -= title_height_px + cfg.title_to_music_gap_s * s_med

    if usable_h <= 0.0:
        return (False, 0.0, 0.0)

    # Use honest owned crop height with a resolution-independent optical floor (~10.8s)
    # so tall staves (e.g. high ledger lines) never overflow compose_output_pdf and bare
    # staves keep comfortable spacing identically across 72/150/300 dpi.
    line_heights: list[float] = [
        max(10.8 * ln.staff_space, ln.crop_y1 - ln.crop_y0) for ln in lines
    ]

    n_lines = len(lines)
    sum_line_h = sum(line_heights)
    default_gap = 2.4 * s_med
    min_gap = cfg.min_system_gap_s * s_med

    # Step 1: Fit at scale 1.0 by tightening inter-system gaps down to min_gap
    if n_lines == 1:
        if sum_line_h <= usable_h:
            return (True, 1.0, 0.0)
        scale = usable_h / sum_line_h
        return (scale >= cfg.min_scale, float(scale), 0.0)

    avail_for_gaps = usable_h - sum_line_h
    if avail_for_gaps >= (n_lines - 1) * min_gap:
        gap = min(default_gap, avail_for_gaps / (n_lines - 1))
        return (True, 1.0, float(gap))

    # Step 2: Tighten gap to min_gap, then shrink uniformly down to cfg.min_scale
    tightened_h = sum_line_h + (n_lines - 1) * min_gap
    scale = usable_h / tightened_h
    fits = scale >= cfg.min_scale - 1e-6
    return (bool(fits), float(max(0.0, scale)), float(min_gap))


def _explain_scaled_page(
    all_systems: list[System],
    candidates: list[TurnCandidate],
    start_idx: int,
    end_idx: int,
    scale: float,
    n_lines: int,
    page_h: float,
    cfg: Config,
) -> str:
    """Return a concise explanation whenever an output page is scaled below 100%."""
    if scale >= 1.0 - 1e-6:
        return ""

    scale_pct = int(round(scale * 100.0))
    c_start = candidates[start_idx]
    c_end = candidates[end_idx]
    best_good_min = -1
    best_any_min = -1

    for k in range(start_idx + 1, end_idx):
        ck = candidates[k]
        left_slices = _slice_system_span(all_systems, c_start, ck)
        right_slices = _slice_system_span(all_systems, ck, c_end)
        if not left_slices or not right_slices:
            continue
        fits_l, sc_l, _ = compute_page_fit(left_slices, page_h, cfg, title_height_px=0.0)
        fits_r, sc_r, _ = compute_page_fit(right_slices, page_h, cfg, title_height_px=0.0)
        if fits_l and sc_l >= 1.0 - 1e-6 and fits_r and sc_r >= 1.0 - 1e-6:
            min_pair = min(len(left_slices), len(right_slices))
            if min_pair > best_any_min:
                best_any_min = min_pair
            if ck.is_good_rest_turn or any(
                f in ck.flags for f in ("whole_rest", "cue_rest", "multibar_rest", "fermata", "repeat_end")
            ):
                if min_pair > best_good_min:
                    best_good_min = min_pair

    min_req = cfg.min_lines_without_scaling
    if 0 <= best_good_min < min_req:
        return (
            f"staying at 100% at the available rest turn would create a {best_good_min}-line page "
            f"(< {min_req} lines); scaled {n_lines} lines to {scale_pct}%"
        )
    if 0 <= best_any_min < min_req:
        return (
            f"staying at 100% would create a {best_any_min}-line page "
            f"(< {min_req} lines); scaled {n_lines} lines to {scale_pct}%"
        )
    if best_any_min < 0:
        return (
            f"staying at 100% would create a < {min_req}-line page or overflow 100% capacity; "
            f"scaled {n_lines} lines to {scale_pct}%"
        )
    if c_end.combined_rest_beats >= cfg.excellent_rest_beats_threshold or c_end.is_section_end:
        return (
            f"no acceptable rest turn at 100%; scaled {n_lines} lines to {scale_pct}% "
            f"to reach {c_end.combined_rest_beats:.1f}-beat rest ({c_end.reason})"
        )
    return (
        f"no good rest turn available at 100% without creating a < {min_req}-line page; "
        f"scaled {n_lines} lines to {scale_pct}%"
    )


def _build_fix_constraints(
    candidates: list[TurnCandidate],
    fixes: ResolvedFixes | None,
) -> tuple[list[int], set[int], set[int], dict[int, int]]:
    """Map resolved fix directives onto candidate indices for DP planning."""
    n_c = len(candidates)
    if fixes is None:
        return ([n_c - 1] * n_c, set(), set(), {})

    key_to_idx: dict[tuple[int, int], int] = {
        (c.movement_index, c.cut_after_bar): c.index for c in candidates[1:]
    }
    req_set: set[int] = {key_to_idx[k] for k in fixes.forced_cuts if k in key_to_idx}
    forbidden_set: set[int] = {
        key_to_idx[k] for k in fixes.forbidden_cuts if k in key_to_idx
    }

    locked_jump: dict[int, int] = {}
    for start_cut, end_cut, _ in fixes.locked_pages:
        if start_cut is None:
            si = 0
        elif start_cut in key_to_idx:
            si = key_to_idx[start_cut]
        else:
            continue
        if end_cut is None:
            ei = n_c - 1
        elif end_cut in key_to_idx:
            ei = key_to_idx[end_cut]
        else:
            continue
        locked_jump[si] = ei

    req_sorted = sorted(req_set)
    next_req_after = [n_c - 1] * n_c
    r_ptr = 0
    for i in range(n_c - 1):
        while r_ptr < len(req_sorted) and req_sorted[r_ptr] <= i:
            r_ptr += 1
        if r_ptr < len(req_sorted):
            next_req_after[i] = req_sorted[r_ptr]

    return (next_req_after, req_set, forbidden_set, locked_jump)


def _run_dp_pass(
    all_systems: list[System],
    candidates: list[TurnCandidate],
    page_h: float,
    cfg: Config,
    strict_100: bool,
    fixes: ResolvedFixes | None = None,
) -> tuple[list[int], dict[int, float], dict[int, float]] | None:
    """Execute one unified whole-part DP pass over all candidates; returns (path, scale_at, gap_at) or None."""
    n_c = len(candidates)
    next_req_after, req_set, forbidden_set, locked_jump = _build_fix_constraints(
        candidates, fixes
    )
    no_shrink = bool(fixes and fixes.no_shrink)
    ok_shrink_pages = fixes.ok_to_shrink_pages if fixes is not None else set()
    sys_by_idx = {sys.global_index: sys for sys in all_systems}

    def _slice_ends_section(sl: LineSlice, next_sl: LineSlice | None) -> bool:
        if next_sl is not None and next_sl.movement_index != sl.movement_index:
            return True
        sys_obj = sys_by_idx.get(sl.global_system_index)
        if sys_obj is None:
            return False
        for mm in sys_obj.measures:
            if mm.bar_end >= sl.bar_start and mm.bar_start <= sl.bar_end and mm.is_section_end:
                return True
        return False

    # Precompute for each start i whether an acceptable (>= 2b/fermata) >=4-line turn fits at 100% scale.
    has_acceptable_100_at: list[bool] = [False] * n_c
    for ii in range(n_c - 1):
        cs = candidates[ii]
        for kk in range(ii + 1, n_c - 1):
            ck = candidates[kk]
            if ck.global_system_index - cs.global_system_index > 16:
                break
            if kk in forbidden_set and kk != locked_jump.get(ii, -1):
                continue
            if not ck.is_good_rest_turn:
                continue
            sls = _slice_system_span(all_systems, cs, ck)
            if len(sls) < cfg.min_lines_without_scaling and not ck.is_movement_end:
                continue
            fits_k, sc_k, _ = compute_page_fit(sls, page_h, cfg, title_height_px=0.0)
            if fits_k and sc_k >= 1.0 - 1e-6:
                has_acceptable_100_at[ii] = True
                break

    def _has_valid_100_split(i: int, j: int) -> bool:
        cs, ce = candidates[i], candidates[j]
        for kk in range(i + 1, j):
            if kk in forbidden_set or not candidates[kk].is_good_rest_turn:
                continue
            sl1 = _slice_system_span(all_systems, cs, candidates[kk])
            sl2 = _slice_system_span(all_systems, candidates[kk], ce)
            if (
                len(sl1) < cfg.min_lines_without_scaling and not candidates[kk].is_movement_end
            ) or len(sl2) < cfg.min_lines_without_scaling:
                continue
            f1, s1, _ = compute_page_fit(sl1, page_h, cfg, title_height_px=0.0)
            f2, s2, _ = compute_page_fit(sl2, page_h, cfg, title_height_px=0.0)
            if f1 and s1 >= 1.0 - 1e-6 and f2 and s2 >= 1.0 - 1e-6:
                return True
        return False

    def _score_transition(
        i: int,
        j: int,
        next_page_num: int,
        slices: list[LineSlice],
        scale: float,
    ) -> float | None:
        c_end = candidates[j]
        n_lines = len(slices)
        is_single_span = (i == 0) and c_end.is_piece_end
        is_forced = (i in req_set) or (j in req_set) or (i in locked_jump)

        if no_shrink and scale < 1.0 - 1e-6:
            return None

        page_ok_shrink = next_page_num in ok_shrink_pages
        is_sub4 = (
            (n_lines < cfg.min_lines_without_scaling)
            and not is_single_span
            and not is_forced
        )
        short_pen = 0.0
        if is_sub4:
            short_pen = cfg.penalty_sub4_page
        elif (
            not c_end.is_piece_end
            and not c_end.is_movement_end
            and not is_forced
            and n_lines < cfg.min_lines_normal_page
        ):
            if n_lines <= 4:
                short_pen = cfg.penalty_short_page_4_lines
            elif n_lines == 5:
                short_pen = cfg.penalty_short_page_5_lines
            elif n_lines == 6:
                short_pen = cfg.penalty_short_page_6_lines
            elif n_lines == 7:
                short_pen = cfg.penalty_short_page_7_lines

        # Avoid leaving a 1- or 2-line stub at page top right before a section end
        stub_pen = 0.0
        if i > 0 and not is_forced and n_lines >= 2:
            if _slice_ends_section(slices[0], slices[1]):
                stub_pen = cfg.penalty_stub_before_section_end_1
            elif n_lines >= 3 and _slice_ends_section(slices[1], slices[2]):
                stub_pen = cfg.penalty_stub_before_section_end_2

        if scale < 1.0 - 1e-6:
            if page_ok_shrink:
                scale_pen = 220.0 - 10.0 * (1.0 - scale)
            elif strict_100:
                return None
            else:
                has_interior_good = any(
                    k not in forbidden_set
                    and candidates[k].is_good_rest_turn
                    and not candidates[k].is_piece_end
                    for k in range(i + 1, j)
                )
                is_excellent_target = bool(
                    c_end.combined_rest_beats >= cfg.excellent_rest_beats_threshold
                    or (c_end.is_section_end and c_end.combined_rest_beats >= 1.5 and not c_end.is_hard_turn)
                    or ("fermata" in c_end.flags and not c_end.is_hard_turn)
                )
                if c_end.is_piece_end or c_end.is_movement_end:
                    # Prefer 100% split if one exists with >= 4 lines; never shrink continuous no-rest spans
                    if not is_forced:
                        if _has_valid_100_split(i, j):
                            return None
                        if n_lines >= 2 * cfg.min_lines_without_scaling and not has_interior_good:
                            return None
                elif not is_forced:
                    # Only scale an interior turn down if 100% offered NO acceptable turn AND target is excellent
                    if has_acceptable_100_at[i] or not is_excellent_target or n_lines < cfg.min_lines_without_scaling:
                        return None
                scale_pen = cfg.penalty_scaled_page_base + cfg.penalty_scale_below_one * (
                    1.0 - scale
                )
        else:
            scale_pen = 0.0

        fill_bonus = cfg.page_fill_bonus_per_line * min(n_lines, cfg.target_lines_per_page)
        turn_reward = 0.0 if c_end.is_piece_end else c_end.score
        return (
            turn_reward
            + short_pen
            + stub_pen
            + scale_pen
            + fill_bonus
            + cfg.penalty_page_count
        )

    # Fast 1D DP when page-number-specific `ok to shrink page <n>` is absent
    if not ok_shrink_pages:
        neg_inf = -1e18
        dp = [neg_inf] * n_c
        prev = [-1] * n_c
        best_scale_at: dict[int, float] = {}
        best_gap_at: dict[int, float] = {}
        dp[0] = 0.0

        for i in range(n_c - 1):
            if dp[i] <= neg_inf / 2:
                continue
            c_start = candidates[i]
            if i in locked_jump:
                j_targets: Iterable[int] = (locked_jump[i],)
            else:
                j_max = min(n_c - 1, next_req_after[i])
                j_targets = range(i + 1, j_max + 1)

            for j in j_targets:
                c_end = candidates[j]
                if j != n_c - 1 and j in forbidden_set and j != locked_jump.get(i, -1):
                    continue
                if i not in locked_jump and (c_end.global_system_index - c_start.global_system_index > 17):
                    break
                slices = _slice_system_span(all_systems, c_start, c_end)
                if not slices:
                    continue
                fits, scale, gap_px = compute_page_fit(slices, page_h, cfg, title_height_px=0.0)
                if not fits:
                    if i not in locked_jump and len(slices) > 15:
                        break
                    continue

                trans = _score_transition(i, j, 0, slices, scale)
                if trans is None:
                    continue
                cand_val = dp[i] + trans
                if cand_val > dp[j]:
                    dp[j] = cand_val
                    prev[j] = i
                    best_scale_at[j] = scale
                    best_gap_at[j] = gap_px

        end_idx = n_c - 1
        if prev[end_idx] == -1:
            return None

        path: list[int] = []
        cur = end_idx
        while cur != -1:
            path.append(cur)
            cur = prev[cur]
        path.reverse()
        return (path, best_scale_at, best_gap_at)

    # Sparse 2D DP keyed by `(page_count_so_far, cand_idx)` so `ok to shrink page <n>` targets exact page `<n>`
    max_pages = max(max(ok_shrink_pages) + 4, len(all_systems) + 4)
    layers: list[dict[int, float]] = [{} for _ in range(max_pages + 1)]
    parent: dict[tuple[int, int], tuple[int, int, float, float]] = {}
    layers[0][0] = 0.0

    for p_cnt in range(max_pages):
        layer = layers[p_cnt]
        if not layer:
            continue
        next_page_num = p_cnt + 1
        for i, base_val in layer.items():
            if i >= n_c - 1:
                continue
            c_start = candidates[i]
            if i in locked_jump:
                j_targets = (locked_jump[i],)
            else:
                j_max = min(n_c - 1, next_req_after[i])
                j_targets = range(i + 1, j_max + 1)

            for j in j_targets:
                c_end = candidates[j]
                if j != n_c - 1 and j in forbidden_set and j != locked_jump.get(i, -1):
                    continue
                if i not in locked_jump and (c_end.global_system_index - c_start.global_system_index > 17):
                    break
                slices = _slice_system_span(all_systems, c_start, c_end)
                if not slices:
                    continue
                fits, scale, gap_px = compute_page_fit(slices, page_h, cfg, title_height_px=0.0)
                if not fits:
                    if i not in locked_jump and len(slices) > 15:
                        break
                    continue

                trans = _score_transition(i, j, next_page_num, slices, scale)
                if trans is None:
                    continue
                cand_val = base_val + trans
                nxt_layer = layers[next_page_num]
                if j not in nxt_layer or cand_val > nxt_layer[j]:
                    nxt_layer[j] = cand_val
                    parent[(next_page_num, j)] = (p_cnt, i, scale, gap_px)

    end_idx = n_c - 1
    best_end_p = -1
    best_end_score = -1e18
    for p_cnt in range(1, max_pages + 1):
        val = layers[p_cnt].get(end_idx)
        if val is not None and val > best_end_score:
            best_end_score = val
            best_end_p = p_cnt

    if best_end_p == -1:
        return None

    path = []
    scale_by_end: dict[int, float] = {}
    gap_by_end: dict[int, float] = {}
    cur_state = (best_end_p, end_idx)
    while True:
        cur_p, cur_i = cur_state
        path.append(cur_i)
        if cur_p == 0:
            break
        prev_p, prev_i, sc, gp = parent[cur_state]
        scale_by_end[cur_i] = sc
        gap_by_end[cur_i] = gp
        cur_state = (prev_p, prev_i)
    path.reverse()
    return (path, scale_by_end, gap_by_end)


def _compute_alternatives_for_span(
    all_systems: list[System],
    candidates: list[TurnCandidate],
    i_start: int,
    i_end: int,
    chosen_lines: int,
    page_h: float,
    cfg: Config,
) -> list[TurnCandidate]:
    """Rank alternative cut points fitting on this page for runner-up / Needs-Your-Decision reporting."""
    c_start = candidates[i_start]
    c_end = candidates[i_end]
    ranked: list[tuple[float, float, int, TurnCandidate]] = []
    lo = max(i_start + 1, i_end - 24)
    hi = min(len(candidates) - 1, i_end + 18)
    for k in range(lo, hi):
        ck = candidates[k]
        if k == i_end or ck.is_piece_end:
            continue
        if (ck.movement_index, ck.cut_after_bar) == (c_end.movement_index, c_end.cut_after_bar):
            continue
        if abs(ck.global_system_index - c_start.global_system_index) > 17:
            continue
        slices = _slice_system_span(all_systems, c_start, ck)
        if not slices or (len(slices) < cfg.min_lines_without_scaling and not ck.is_movement_end):
            continue
        fits, sc, _ = compute_page_fit(slices, page_h, cfg, title_height_px=0.0)
        if not fits:
            continue
        if ck.is_hard_turn and sc < 1.0 - 1e-6 and len(slices) >= cfg.min_lines_without_scaling:
            continue
        ranked.append((ck.score, ck.combined_rest_beats, -abs(len(slices) - chosen_lines), ck))
    ranked.sort(key=lambda t: (t[0], t[1], t[2], -t[3].cut_after_bar), reverse=True)
    return [t[3] for t in ranked[:2]]


def _plan_auto_segment(
    all_systems: list[System],
    sub_systems: list[System],
    movements: list[Movement],
    page_h: float,
    cfg: Config,
    fixes: ResolvedFixes | None = None,
) -> list[PagePlan]:
    """Plan pages for `sub_systems`, strongly preferring 100%-scale solutions."""
    if not sub_systems:
        return []
    req_cuts = fixes.forced_cuts if fixes is not None else None
    candidates = build_turn_candidates(sub_systems, movements, cfg, required_cuts=req_cuts)
    if len(candidates) < 2:
        return []

    # Unified whole-part DP over all candidates (prefers 100% scale, unlocks scaling when needed)
    dp_res = _run_dp_pass(
        all_systems, candidates, page_h, cfg, strict_100=False, fixes=fixes
    )
    if dp_res is None:
        if fixes is not None:
            raise FixesError(
                f"Unable to find a valid page-turn layout satisfying fixes in {fixes.source_name} "
                f"(min_scale={cfg.min_scale:.2f}, no_shrink={fixes.no_shrink})."
            )
        raise RuntimeError(
            "Unable to find a valid page-turn layout respecting min_scale="
            f"{cfg.min_scale:.2f}."
        )

    path, best_scale_at, best_gap_at = dp_res
    plans: list[PagePlan] = []
    for p_idx in range(len(path) - 1):
        i_start = path[p_idx]
        i_end = path[p_idx + 1]
        ci = candidates[i_start]
        cj = candidates[i_end]
        slices = _slice_system_span(all_systems, ci, cj)
        scale_val = round(best_scale_at[i_end], 4)
        out_p_no = p_idx + 1
        if scale_val < 1.0 - 1e-6 and fixes is not None and out_p_no in fixes.ok_to_shrink_pages:
            reason_str = (
                f"permitted by fix 'ok to shrink page {out_p_no}'; "
                f"scaled {len(slices)} lines to {int(round(best_scale_at[i_end] * 100))}%"
            )
        else:
            reason_str = _explain_scaled_page(
                all_systems,
                candidates,
                i_start,
                i_end,
                best_scale_at[i_end],
                len(slices),
                page_h,
                cfg,
            )
        turn_obj: TurnCandidate | None = None
        alts: list[TurnCandidate] = []
        if not cj.is_piece_end:
            turn_obj = cj
            if fixes is not None:
                f_reason = fixes.forced_reasons.get((cj.movement_index, cj.cut_after_bar))
                if f_reason:
                    new_reason = f"{cj.reason}; {f_reason}" if cj.reason else f_reason
                    turn_obj = replace(cj, reason=new_reason)
            alts = _compute_alternatives_for_span(
                all_systems, candidates, i_start, i_end, len(slices), page_h, cfg
            )
        plans.append(
            PagePlan(
                output_page=out_p_no,
                include_title=False,
                scale=scale_val,
                system_gap_px=round(best_gap_at[i_end], 2),
                lines=slices,
                turn_after=turn_obj,
                scale_reason=reason_str,
                runner_up=alts[0] if alts else None,
                alternatives=alts,
            )
        )
    return plans


def plan_pages(
    pages: list[PageImage],
    systems: list[System],
    movements: list[Movement],
    cfg: Config = Config(),
    fixes: ResolvedFixes | None = None,
) -> list[PagePlan]:
    """Run deterministic DP over turn candidates to produce optimal output pages."""
    if not systems:
        return []

    music_pages = [p for p in pages if not p.is_title_page]
    ref_page = music_pages[0] if music_pages else pages[0]
    page_h = float(ref_page.height)
    return _plan_auto_segment(systems, systems, movements, page_h, cfg, fixes=fixes)


def parse_manual_turns(turns_spec: str, movements: list[Movement]) -> list[tuple[int, int]]:
    """Parse `--turns` specification into ordered (movement_index, page_start_bar) pairs."""
    if not turns_spec or not turns_spec.strip():
        raise ManualTurnError("--turns cannot be empty.")

    mvt_by_idx = {m.index: m for m in movements}
    mvt_by_key: dict[str, Movement] = {}
    for m in movements:
        mvt_by_key[m.label.upper()] = m
        mvt_by_key[str(m.index)] = m

    parsed: list[tuple[int, int]] = []
    cur_mvt = movements[0].index if movements else 1
    valid_labels = ", ".join(m.label for m in movements)

    for raw_tok in turns_spec.split(","):
        tok = raw_tok.strip()
        if not tok:
            raise ManualTurnError(f"Empty turn entry in --turns specification {turns_spec!r}.")
        if ":" in tok:
            parts = tok.split(":")
            if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
                raise ManualTurnError(f"Invalid movement-prefixed turn {tok!r} in --turns.")
            prefix = parts[0].strip().upper()
            bar_str = parts[1].strip()
            target_mvt = mvt_by_key.get(prefix)
            if target_mvt is None:
                raise ManualTurnError(
                    f"Unknown movement prefix {parts[0].strip()!r} in --turns (valid: {valid_labels})."
                )
            cur_mvt = target_mvt.index
        else:
            bar_str = tok
            target_mvt = mvt_by_idx.get(cur_mvt)
            if target_mvt is None:
                raise ManualTurnError(f"Movement {cur_mvt} not found in score.")

        try:
            bar_num = int(bar_str)
        except ValueError as exc:
            raise ManualTurnError(f"Invalid bar number {bar_str!r} in --turns.") from exc

        if bar_num < 1 or bar_num > target_mvt.bar_count:
            raise ManualTurnError(
                f"Requested turn bar {target_mvt.label}:{bar_num} does not exist "
                f"(Movement {target_mvt.label} has bars 1-{target_mvt.bar_count})."
            )
        if cur_mvt == 1 and bar_num == 1:
            raise ManualTurnError(
                "Bar I:1 already starts page 1; pass the bar numbers that start pages 2+."
            )
        if parsed and (cur_mvt, bar_num) <= parsed[-1]:
            prev_m = mvt_by_idx[parsed[-1][0]]
            raise ManualTurnError(
                f"Manual turn {target_mvt.label}:{bar_num} must be strictly after "
                f"previous turn {prev_m.label}:{parsed[-1][1]}."
            )
        parsed.append((cur_mvt, bar_num))

    return parsed


def _make_movement_start_candidate(sys: System) -> TurnCandidate:
    """Create a synthetic start-of-movement TurnCandidate (index=0)."""
    return TurnCandidate(
        index=0,
        orig_page=sys.orig_page,
        orig_system=sys.orig_system,
        global_system_index=sys.global_index,
        x=sys.staff_x0,
        movement_index=sys.movement_index,
        cut_after_bar=max(0, sys.first_bar - 1),
        mid_line=False,
        reason=f"start of Movement {sys.movement_index}",
    )


def _make_movement_end_candidate(
    systems: list[System],
    movements: list[Movement],
    mvt_idx: int,
    is_piece_end: bool,
) -> TurnCandidate:
    """Create a TurnCandidate at the closing barline of `mvt_idx`."""
    mvt = next(m for m in movements if m.index == mvt_idx)
    mvt_syss = [s for s in systems if s.movement_index == mvt_idx and s.measures]
    end_sys = mvt_syss[-1]
    end_m = end_sys.measures[-1]
    matched_bl = min(
        end_sys.barlines,
        key=lambda b: abs(b.x - end_m.right_barline_x),
        default=None,
    )
    bl_xl = (
        float(matched_bl.x_left)
        if matched_bl is not None and abs(matched_bl.x - end_m.right_barline_x) <= 0.8 * end_sys.staff_space
        else float(end_m.right_barline_x)
    )
    bl_xr = (
        float(matched_bl.x_right)
        if matched_bl is not None and abs(matched_bl.x - end_m.right_barline_x) <= 0.8 * end_sys.staff_space
        else float(end_m.right_barline_x)
    )
    return TurnCandidate(
        index=max(1, end_sys.last_bar),
        orig_page=end_sys.orig_page,
        orig_system=end_sys.orig_system,
        global_system_index=end_sys.global_index,
        x=float(end_m.right_barline_x),
        x_left=bl_xl,
        x_right=bl_xr,
        movement_index=mvt_idx,
        cut_after_bar=end_m.bar_end,
        mid_line=False,
        is_piece_end=is_piece_end,
        is_movement_end=True,
        is_original_page_end=False,
        clef_in_force=end_m.clef_after,
        key_in_force=end_m.key_after,
        is_good_rest_turn=True,
        score=0.0,
        reason=f"end of Movement {mvt.label}",
        flags=("movement_end",),
    )


def _find_manual_cut_candidate(
    systems: list[System],
    movements: list[Movement],
    mvt_idx: int,
    start_bar: int,
) -> TurnCandidate:
    """Resolve page-start bar `mvt_idx:start_bar` to the exact preceding barline TurnCandidate."""
    mvt_map = {m.index: m for m in movements}
    mvt = mvt_map[mvt_idx]
    if start_bar == 1 and mvt_idx > 1:
        end_cand = _make_movement_end_candidate(systems, movements, mvt_idx - 1, is_piece_end=False)
        end_cand.reason = f"manual turn before {mvt.label}:1 (end of Movement {mvt_map[mvt_idx - 1].label})"
        end_cand.flags = ("manual", "movement_end")
        return end_cand

    target_cut_bar = start_bar - 1
    enclosing_mbr: Measure | None = None
    for sys in systems:
        if sys.movement_index != mvt_idx:
            continue
        for m_idx, m in enumerate(sys.measures):
            if m.bar_end == target_cut_bar:
                mid_line = m_idx != (len(sys.measures) - 1)
                matched_bl = min(
                    sys.barlines,
                    key=lambda b: abs(b.x - m.right_barline_x),
                    default=None,
                )
                bl_xl = (
                    float(matched_bl.x_left)
                    if matched_bl is not None and abs(matched_bl.x - m.right_barline_x) <= 0.8 * sys.staff_space
                    else float(m.right_barline_x)
                )
                bl_xr = (
                    float(matched_bl.x_right)
                    if matched_bl is not None and abs(matched_bl.x - m.right_barline_x) <= 0.8 * sys.staff_space
                    else float(m.right_barline_x)
                )
                return TurnCandidate(
                    index=max(1, target_cut_bar),
                    orig_page=sys.orig_page,
                    orig_system=sys.orig_system,
                    global_system_index=sys.global_index,
                    x=float(m.right_barline_x),
                    x_left=bl_xl,
                    x_right=bl_xr,
                    movement_index=mvt_idx,
                    cut_after_bar=m.bar_end,
                    mid_line=mid_line,
                    is_piece_end=False,
                    is_movement_end=(m.bar_end == mvt.bar_count),
                    is_original_page_end=False,
                    clef_in_force=m.clef_after,
                    key_in_force=m.key_after,
                    is_good_rest_turn=False,
                    score=0.0,
                    reason=f"manual turn before {mvt.label}:{start_bar}",
                    flags=("manual", "mid_line") if mid_line else ("manual",),
                )
            if m.has_multibar_rest and m.bar_start <= start_bar <= m.bar_end:
                enclosing_mbr = m

    if enclosing_mbr is not None:
        raise ManualTurnError(
            f"Cannot start a page at bar {mvt.label}:{start_bar}: it falls inside a "
            f"{enclosing_mbr.bar_span}-bar rest (bars {enclosing_mbr.bar_start}-{enclosing_mbr.bar_end}); "
            "turns must land on a barline."
        )
    raise ManualTurnError(
        f"Requested turn bar {mvt.label}:{start_bar} could not be mapped to a detected barline."
    )


def plan_manual_pages(
    pages: list[PageImage],
    systems: list[System],
    movements: list[Movement],
    turns_spec: str,
    cfg: Config = Config(),
) -> list[PagePlan]:
    """Plan pages from user-specified `--turns` (auto-planning movements with no turns given)."""
    if not systems:
        return []

    parsed = parse_manual_turns(turns_spec, movements)
    explicit_mvt_boundaries = {m_idx for m_idx, bar in parsed if bar == 1 and m_idx > 1}
    interior_by_mvt: dict[int, list[int]] = {}
    for m_idx, bar in parsed:
        if bar > 1:
            interior_by_mvt.setdefault(m_idx, []).append(bar)

    music_pages = [p for p in pages if not p.is_title_page]
    ref_page = music_pages[0] if music_pages else pages[0]
    page_h = float(ref_page.height)

    all_candidates = build_turn_candidates(systems, movements, cfg)
    cand_by_cut = {(c.movement_index, c.cut_after_bar): c for c in all_candidates[1:]}
    cand_idx_by_cut = {(c.movement_index, c.cut_after_bar): c.index for c in all_candidates}

    all_plans: list[PagePlan] = []
    pos = 0
    n_mvts = len(movements)
    while pos < n_mvts:
        m = movements[pos]
        if m.index in interior_by_mvt:
            m_syss = [s for s in systems if s.movement_index == m.index and s.measures]
            if not m_syss:
                pos += 1
                continue
            cut_cands = [
                _find_manual_cut_candidate(systems, movements, m.index, b)
                for b in interior_by_mvt[m.index]
            ]
            end_c = _make_movement_end_candidate(
                systems,
                movements,
                m.index,
                is_piece_end=(pos == n_mvts - 1),
            )
            prev_c = _make_movement_start_candidate(m_syss[0])
            for next_c in cut_cands + [end_c]:
                slices = _slice_system_span(systems, prev_c, next_c)
                if not slices:
                    raise ManualTurnError(
                        f"Empty page slice encountered in Movement {m.label} at cut {next_c.cut_after_bar}."
                    )
                fits, scale, gap_px = compute_page_fit(slices, page_h, cfg, title_height_px=0.0)
                if not fits:
                    raise ManualTurnError(
                        f"Manual turn span in Movement {m.label} (bars {slices[0].bar_start}-"
                        f"{slices[-1].bar_end}, {len(slices)} lines, p{slices[0].orig_page} "
                        f"S{slices[0].orig_system}..p{slices[-1].orig_page} S{slices[-1].orig_system}) "
                        f"cannot fit on one page even at {int(round(cfg.min_scale * 100))}% "
                        f"(needs ~{int(round(scale * 100))}% scale)."
                    )
                scale_pct = int(round(scale * 100.0))
                reason_str = (
                    ""
                    if scale >= 1.0 - 1e-6
                    else (
                        f"manual turn span ({len(slices)} lines, bars {slices[0].bar_start}-"
                        f"{slices[-1].bar_end}) requires {scale_pct}% scale to fit on one page"
                    )
                )
                scored_c = cand_by_cut.get((next_c.movement_index, next_c.cut_after_bar))
                if scored_c is not None:
                    next_c = replace(
                        next_c,
                        combined_rest_beats=scored_c.combined_rest_beats,
                        trailing_rest_beats=scored_c.trailing_rest_beats,
                        leading_rest_beats=scored_c.leading_rest_beats,
                        has_pickup=scored_c.has_pickup,
                        has_slur_crossing=scored_c.has_slur_crossing,
                        is_hard_turn=scored_c.is_hard_turn,
                        score=scored_c.score,
                    )
                i_s = cand_idx_by_cut.get((prev_c.movement_index, prev_c.cut_after_bar), 0)
                i_e = cand_idx_by_cut.get((next_c.movement_index, next_c.cut_after_bar), -1)
                alts = (
                    _compute_alternatives_for_span(
                        systems, all_candidates, i_s, i_e, len(slices), page_h, cfg
                    )
                    if (not next_c.is_piece_end and i_e > i_s)
                    else []
                )
                all_plans.append(
                    PagePlan(
                        output_page=len(all_plans) + 1,
                        include_title=False,
                        scale=round(scale, 4),
                        system_gap_px=round(gap_px, 2),
                        lines=slices,
                        turn_after=None if next_c.is_piece_end else next_c,
                        scale_reason=reason_str,
                        runner_up=alts[0] if alts else None,
                        alternatives=alts,
                    )
                )
                prev_c = next_c
            pos += 1
        else:
            # Contiguous run of movements without interior manual turns (split at explicit X:1 boundaries)
            run_mvts = [m]
            run_pos = pos + 1
            while run_pos < n_mvts:
                nxt = movements[run_pos]
                if nxt.index in interior_by_mvt or nxt.index in explicit_mvt_boundaries:
                    break
                run_mvts.append(nxt)
                run_pos += 1
            run_ids = {rm.index for rm in run_mvts}
            sub_syss = [s for s in systems if s.movement_index in run_ids]
            seg_plans = _plan_auto_segment(systems, sub_syss, movements, page_h, cfg)
            is_last_segment = run_pos >= n_mvts
            if not is_last_segment and seg_plans:
                seg_plans[-1].turn_after = _make_movement_end_candidate(
                    systems,
                    movements,
                    run_mvts[-1].index,
                    is_piece_end=False,
                )
            elif is_last_segment and seg_plans:
                seg_plans[-1].turn_after = None
            all_plans.extend(seg_plans)
            pos = run_pos

    for p_idx, plan in enumerate(all_plans, start=1):
        plan.output_page = p_idx
        if p_idx == len(all_plans):
            plan.turn_after = None
    return all_plans
