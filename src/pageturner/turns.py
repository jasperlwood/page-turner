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


class ManualTurnError(ValueError):
    """Raised when user-supplied --turns are invalid, out of order, or cannot fit >= min_scale."""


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
        staff_w = max(1.0, sys.staff_x1 - sys.staff_x0)
        left_frac = (m.right_barline_x - sys.staff_x0) / staff_w
        right_frac = (sys.staff_x1 - m.right_barline_x) / staff_w
        if mid_line:
            if (
                left_frac < cfg.min_half_line_width_frac
                or right_frac < cfg.min_remainder_width_frac
            ) and not (m.has_multibar_rest or m.has_whole_rest):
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
        is_gt1_bar_rest = (m.has_multibar_rest and m.multibar_count >= 2) or (
            (m.has_whole_rest or m.is_cue_rest)
            and prev_m is not None
            and prev_m.movement_index == m.movement_index
            and (prev_m.has_multibar_rest or prev_m.has_whole_rest or prev_m.is_cue_rest)
        )
        is_good_rest_turn = bool(is_piece_end or is_mvt_end or is_gt1_bar_rest)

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
                is_good_rest_turn=is_good_rest_turn,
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
    return (
        f"no good rest turn available at 100% without creating a < {min_req}-line page; "
        f"scaled {n_lines} lines to {scale_pct}%"
    )


def _run_dp_pass(
    all_systems: list[System],
    candidates: list[TurnCandidate],
    page_h: float,
    cfg: Config,
    strict_100: bool,
) -> tuple[list[int], list[float], list[float]] | None:
    """Execute one DP pass over candidates; returns (path, scale_at, gap_at) or None."""
    n_c = len(candidates)
    neg_inf = -1e18
    dp = [neg_inf] * n_c
    prev = [-1] * n_c
    best_scale_at = [1.0] * n_c
    best_gap_at = [0.0] * n_c
    dp[0] = 0.0

    for i in range(n_c - 1):
        if dp[i] <= neg_inf / 2:
            continue
        c_start = candidates[i]
        for j in range(i + 1, n_c):
            c_end = candidates[j]
            if c_end.global_system_index - c_start.global_system_index > 17:
                break
            slices = _slice_system_span(all_systems, c_start, c_end)
            if not slices:
                continue
            fits, scale, gap_px = compute_page_fit(slices, page_h, cfg, title_height_px=0.0)
            if not fits:
                if len(slices) > 15:
                    break
                continue

            n_lines = len(slices)
            is_single_span = (i == 0) and c_end.is_piece_end

            if strict_100:
                if scale < 1.0 - 1e-6:
                    continue
                if not c_end.is_good_rest_turn:
                    continue
                if n_lines < cfg.min_lines_without_scaling and not is_single_span:
                    continue
                short_pen = 0.0
                if (
                    not c_end.is_piece_end
                    and not c_end.is_movement_end
                    and n_lines < cfg.min_lines_normal_page
                ):
                    short_pen = cfg.penalty_short_page_per_line * (
                        cfg.min_lines_normal_page - n_lines
                    )
                scale_pen = 0.0
            else:
                is_sub4 = (n_lines < cfg.min_lines_without_scaling) and not is_single_span
                short_pen = 0.0
                if is_sub4:
                    short_pen = cfg.penalty_sub4_page
                elif (
                    not c_end.is_piece_end
                    and not c_end.is_movement_end
                    and n_lines < cfg.min_lines_normal_page
                ):
                    short_pen = cfg.penalty_short_page_per_line * (
                        cfg.min_lines_normal_page - n_lines
                    )
                if scale < 1.0 - 1e-6:
                    scale_pen = cfg.penalty_scaled_page_base + cfg.penalty_scale_below_one * (
                        1.0 - scale
                    )
                else:
                    scale_pen = 0.0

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


def _plan_auto_segment(
    all_systems: list[System],
    sub_systems: list[System],
    movements: list[Movement],
    page_h: float,
    cfg: Config,
) -> list[PagePlan]:
    """Plan pages for `sub_systems`, strongly preferring 100%-scale solutions."""
    if not sub_systems:
        return []
    candidates = build_turn_candidates(sub_systems, movements, cfg)
    if len(candidates) < 2:
        return []

    # Pass 1: Strict 100%-scale DP using good >1-bar rest turns and >= min_lines_without_scaling
    dp_res = _run_dp_pass(all_systems, candidates, page_h, cfg, strict_100=True)
    # Pass 2: Fall back to 100%-preferred DP allowing >= 90% scaling only to avoid < 4-line pages
    if dp_res is None:
        dp_res = _run_dp_pass(all_systems, candidates, page_h, cfg, strict_100=False)
    if dp_res is None:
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
        plans.append(
            PagePlan(
                output_page=p_idx + 1,
                include_title=False,
                scale=scale_val,
                system_gap_px=round(best_gap_at[i_end], 2),
                lines=slices,
                turn_after=None if cj.is_piece_end else cj,
                scale_reason=reason_str,
            )
        )
    return plans


def plan_pages(
    pages: list[PageImage],
    systems: list[System],
    movements: list[Movement],
    cfg: Config = Config(),
) -> list[PagePlan]:
    """Run deterministic DP over turn candidates to produce optimal output pages."""
    if not systems:
        return []

    music_pages = [p for p in pages if not p.is_title_page]
    ref_page = music_pages[0] if music_pages else pages[0]
    page_h = float(ref_page.height)
    return _plan_auto_segment(systems, systems, movements, page_h, cfg)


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
                all_plans.append(
                    PagePlan(
                        output_page=len(all_plans) + 1,
                        include_title=False,
                        scale=round(scale, 4),
                        system_gap_px=round(gap_px, 2),
                        lines=slices,
                        turn_after=None if next_c.is_piece_end else next_c,
                        scale_reason=reason_str,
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
