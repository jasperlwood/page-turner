"""Step 4: Rule-based turn scoring and Dynamic Programming page-fit planner."""

from __future__ import annotations

from pageturner.config import Config
from pageturner.models import (
    LineSlice,
    Measure,
    Movement,
    PageImage,
    PagePlan,
    System,
    TurnCandidate,
)


def _measure_turn_score(
    m: Measure,
    next_m: Measure | None,
    sys: System,
    is_orig_page_end: bool,
    is_mvt_end: bool,
    mid_line: bool,
    cfg: Config,
) -> tuple[float, str, tuple[str, ...]]:
    """Compute deterministic turn quality score and human-readable reason."""
    reasons: list[str] = []
    flags: list[str] = []
    score = 0.0

    if is_mvt_end:
        # Full-page-end movement finale scores highest; mid-page movement end still scores well
        # without forcing tiny split pages when the next movement's opening fits cleanly below.
        score += cfg.score_movement_end if is_orig_page_end else 75.0
        reasons.append("end of movement")
        flags.append("movement_end")

    if m.has_multibar_rest:
        score += cfg.score_multibar_rest_base + cfg.score_multibar_rest_per_bar * min(
            6, m.multibar_count
        )
        reasons.append(f"{m.multibar_count}-bar rest")
        flags.append("multibar_rest")
    elif m.is_cue_rest:
        score += cfg.score_cue_rest
        reasons.append("cue rest bar")
        flags.append("cue_rest")
    elif m.has_whole_rest:
        score += cfg.score_whole_rest
        reasons.append("whole rest")
        flags.append("whole_rest")
    elif m.has_fermata and (m.has_held_note or m.ends_with_kind in ("final", "repeat_end")):
        score += cfg.score_held_note_fermata
        reasons.append("held note with fermata")
        flags.append("fermata")
    elif m.ends_with_kind == "repeat_end":
        score += 55.0
        reasons.append("repeat section end")
        flags.append("repeat_end")
    elif m.has_held_note and not m.is_busy_running:
        score += cfg.score_held_note
        reasons.append("held note")
        flags.append("held_note")
    elif m.has_trailing_rest and not m.is_busy_running:
        score += cfg.score_partial_rest
        reasons.append("trailing rest")
        flags.append("partial_rest")

    if m.ends_with_kind == "double" and score > 0.0:
        score += 12.0
        flags.append("section_double_bar")

    # Check if next measure opens with rest/cue (adds turnaround breathing room)
    if next_m is not None and (next_m.has_multibar_rest or next_m.has_whole_rest or next_m.is_cue_rest):
        score += 18.0
        reasons.append("rest/cue follows")
        flags.append("rest_follows")

    # Running 8ths/16ths penalty unless we already have a strong rest, repeat end, or movement end
    if (
        m.is_busy_running
        and not is_mvt_end
        and not m.has_multibar_rest
        and not m.has_whole_rest
        and m.ends_with_kind != "repeat_end"
    ):
        score += cfg.penalty_running_passage
        reasons.append("busy running notes")
        flags.append("busy_running")

    # Avoid turning inside repeat blocks unless at repeat end or movement end
    if m.inside_repeat and m.ends_with_kind not in ("repeat_end", "final") and not is_mvt_end:
        score += cfg.penalty_inside_repeat
        flags.append("inside_repeat")

    # Retain good original page turns when musically sound
    if is_orig_page_end and score >= 20.0:
        score += cfg.score_original_good_turn_bonus
        flags.append("original_good_turn")

    if mid_line:
        score += cfg.penalty_mid_line_cut
        flags.append("mid_line")

    if not reasons:
        reasons.append("barline")
    return (float(score), "; ".join(reasons), tuple(flags))


def build_turn_candidates(
    systems: list[System],
    movements: list[Movement],
    cfg: Config = Config(),
) -> list[TurnCandidate]:
    """Enumerate all candidate cut points (index 0 = start, index N = end of piece)."""
    if not systems:
        return []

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
            global_system_index=0,
            x=systems[0].staff_x0,
            movement_index=systems[0].movement_index,
            cut_after_bar=0,
            mid_line=False,
            reason="start of music",
        )
    ]

    flat_measures: list[tuple[int, int, System, Measure]] = []
    for s_idx, sys in enumerate(systems):
        for m_idx, m in enumerate(sys.measures):
            flat_measures.append((s_idx, m_idx, sys, m))

    for fm_i, (s_idx, m_idx, sys, m) in enumerate(flat_measures):
        is_last_in_sys = m_idx == len(sys.measures) - 1
        mid_line = not is_last_in_sys
        staff_w = max(1.0, sys.staff_x1 - sys.staff_x0)
        left_frac = (m.right_barline_x - sys.staff_x0) / staff_w
        right_frac = (sys.staff_x1 - m.right_barline_x) / staff_w
        if mid_line:
            if (
                left_frac < cfg.min_half_line_width_frac
                or right_frac < cfg.min_remainder_width_frac
            ) and not (m.has_multibar_rest or m.has_whole_rest):
                continue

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

        sc, reason, flags = _measure_turn_score(
            m, next_m, sys, is_orig_page_end, is_mvt_end, mid_line, cfg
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
                score=sc,
                reason=reason,
                flags=flags,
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

        needs_bn = is_cont or (sys.printed_bar_number is None and b_start > 1)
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

    # Use realistic engraving height (~10.4s) so 14 lines ~ 91% and 15 lines < 90%.
    line_heights: list[float] = []
    for idx, ln in enumerate(lines):
        raw_h = ln.crop_y1 - ln.crop_y0
        s = ln.staff_space
        tight_h = min(raw_h, (4.0 + 3.8 + 3.2) * s)
        # Keep full crop_y0 height when top margin includes a movement heading
        if idx == 0 or (ln.bar_start == 1 and not ln.is_continuation):
            tight_h = min(raw_h, (ln.line_ys[4] - ln.crop_y0) + 3.0 * s)
        line_heights.append(max(4.0 * s, tight_h))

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


def plan_pages(
    pages: list[PageImage],
    systems: list[System],
    movements: list[Movement],
    cfg: Config = Config(),
) -> list[PagePlan]:
    """Run deterministic DP over turn candidates to produce optimal output pages."""
    if not systems:
        return []

    candidates = build_turn_candidates(systems, movements, cfg)
    n_c = len(candidates)
    if n_c < 2:
        return []

    music_pages = [p for p in pages if not p.is_title_page]
    ref_page = music_pages[0] if music_pages else pages[0]
    page_h = float(ref_page.height)

    title_h = 0.0
    has_title = False

    # DP state for page 1 (start index = 0) vs subsequent pages:
    # We use two-tier or standard DP tracking (best_score[j], prev[j], page_count[j]).
    neg_inf = -1e18
    dp = [neg_inf] * n_c
    prev = [-1] * n_c
    page_num_at = [0] * n_c
    best_scale_at = [1.0] * n_c
    best_gap_at = [0.0] * n_c
    dp[0] = 0.0

    # First handle transitions from 0 -> j (Output Page 1, includes title if present)
    p1_title_h = title_h if has_title else 0.0
    for j in range(1, n_c):
        c_end = candidates[j]
        if c_end.global_system_index > 18:
            break
        slices = _slice_system_span(systems, candidates[0], c_end)
        if not slices:
            continue
        fits, scale, gap_px = compute_page_fit(
            slices, page_h, cfg, title_height_px=p1_title_h
        )
        if not fits:
            if len(slices) > 12:
                break
            continue

        # Evaluate page 1 utility: if page 1 includes title, natural capacity is smaller (~7 lines)
        n_lines = len(slices)
        min_p1 = max(3, cfg.min_lines_normal_page - 3) if has_title else max(4, cfg.min_lines_normal_page - 1)
        short_pen = 0.0
        if not c_end.is_movement_end and not c_end.is_piece_end and n_lines < min_p1:
            short_pen = cfg.penalty_short_page_per_line * (min_p1 - n_lines)
        scale_pen = cfg.penalty_scale_below_one * max(0.0, 1.0 - scale)
        turn_reward = 0.0 if c_end.is_piece_end else c_end.score
        score = turn_reward + short_pen + scale_pen + cfg.penalty_page_count
        dp[j] = score
        prev[j] = 0
        page_num_at[j] = 1
        best_scale_at[j] = scale
        best_gap_at[j] = gap_px

    # Transitions i -> j (Output Pages 2..K)
    for i in range(1, n_c - 1):
        if dp[i] <= neg_inf / 2:
            continue
        c_start = candidates[i]
        for j in range(i + 1, n_c):
            c_end = candidates[j]
            if c_end.global_system_index - c_start.global_system_index > 17:
                break
            slices = _slice_system_span(systems, c_start, c_end)
            if not slices:
                continue
            fits, scale, gap_px = compute_page_fit(slices, page_h, cfg, title_height_px=0.0)
            if not fits:
                if len(slices) > 15:
                    break
                continue

            n_lines = len(slices)
            short_pen = 0.0
            if (
                not c_end.is_piece_end
                and not c_end.is_movement_end
                and n_lines < cfg.min_lines_normal_page
            ):
                short_pen = cfg.penalty_short_page_per_line * (
                    cfg.min_lines_normal_page - n_lines
                )
            scale_pen = cfg.penalty_scale_below_one * max(0.0, 1.0 - scale)
            # Mild preference for fuller pages around target_lines_per_page
            fill_bonus = 0.6 * min(n_lines, cfg.target_lines_per_page)
            turn_reward = 0.0 if c_end.is_piece_end else c_end.score
            cand_val = (
                dp[i]
                + turn_reward
                + short_pen
                + scale_pen
                + fill_bonus
                + cfg.penalty_page_count
            )
            if cand_val > dp[j]:
                dp[j] = cand_val
                prev[j] = i
                page_num_at[j] = page_num_at[i] + 1
                best_scale_at[j] = scale
                best_gap_at[j] = gap_px

    # Reconstruct optimal path from 0 to n_c - 1
    end_idx = n_c - 1
    if prev[end_idx] == -1:
        raise RuntimeError(
            "Unable to find a valid page-turn layout respecting min_scale="
            f"{cfg.min_scale:.2f}."
        )

    path: list[int] = []
    cur = end_idx
    while cur != -1:
        path.append(cur)
        cur = prev[cur]
    path.reverse()

    plans: list[PagePlan] = []
    for p_idx in range(len(path) - 1):
        ci = candidates[path[p_idx]]
        cj = candidates[path[p_idx + 1]]
        slices = _slice_system_span(systems, ci, cj)
        is_first = p_idx == 0
        plans.append(
            PagePlan(
                output_page=p_idx + 1,
                include_title=bool(is_first and has_title),
                scale=round(best_scale_at[path[p_idx + 1]], 4),
                system_gap_px=round(best_gap_at[path[p_idx + 1]], 2),
                lines=slices,
                turn_after=None if cj.is_piece_end else cj,
            )
        )
    return plans
