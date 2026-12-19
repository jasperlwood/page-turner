"""Step 4: Rule-based turn scoring and Dynamic Programming page-fit planner."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import numpy as np

from pageturner.barnumbers import measure_bar_number_style
from pageturner.compress import CompressFit, CompressModel
from pageturner.config import Config
from pageturner.fixes import FixesError, ResolvedFixes, page_start_for_cut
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


class MinimumLinesPerPageError(ValueError):
    """Raised when a layout would produce a page with fewer than `min_lines_without_scaling` lines."""


class TurnPlacementError(ValueError):
    """Raised when an automatic page turn lands immediately before a played note followed by rests."""


def starts_with_played_note_then_rests(m: Measure) -> bool:
    """Return True if measure `m` opens with a played note followed by significant rests."""
    if m.is_full_rest_bar or m.has_multibar_rest or m.is_cue_rest:
        return False
    return bool(
        m.note_count >= 1
        and m.leading_rest_beats < 0.25
        and not m.has_pickup_in_last_beat
        and m.trailing_rest_beats >= max(1.0, 0.5 * float(m.beats_per_bar))
    )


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


def _contiguous_rest_stats(
    flat_measures: list[tuple[int, int, System, Measure]],
    fm_i: int,
) -> tuple[float, float, float, float]:
    """Sum unbroken note-to-note silence backward from `fm_i` and forward from `fm_i + 1`.

    Returns `(combined_beats, trail_beats, lead_beats, silence_seconds)` using the
    active beat-unit tempo in each contributing measure.
    """
    cur_mvt = flat_measures[fm_i][3].movement_index

    def _is_all_rest_bar(bar_m: Measure) -> bool:
        return bool(
            bar_m.is_full_rest_bar
            or bar_m.has_multibar_rest
            or (bar_m.note_count == 0 and (bar_m.has_whole_rest or bar_m.is_cue_rest))
        )

    def _bar_secs(beats: float, bar_m: Measure) -> float:
        bpm = max(20.0, float(getattr(bar_m, "tempo_bpm", 100.0) or 100.0))
        return float(beats) * 60.0 / bpm

    trail = 0.0
    trail_secs = 0.0
    m0 = flat_measures[fm_i][3]
    if _is_all_rest_bar(m0) or (not m0.has_pickup_in_last_beat and _effective_trailing_beats(m0) > 0.0):
        b0 = _effective_trailing_beats(m0)
        trail += b0
        trail_secs += _bar_secs(b0, m0)
        if _is_all_rest_bar(m0):
            k = fm_i - 1
            while k >= 0:
                mk = flat_measures[k][3]
                if mk.movement_index != cur_mvt:
                    break
                if _is_all_rest_bar(mk):
                    bk = _effective_trailing_beats(mk)
                    trail += bk
                    trail_secs += _bar_secs(bk, mk)
                    k -= 1
                else:
                    if not mk.has_pickup_in_last_beat and _effective_trailing_beats(mk) > 0.0:
                        bk = _effective_trailing_beats(mk)
                        trail += bk
                        trail_secs += _bar_secs(bk, mk)
                    break

    lead = 0.0
    lead_secs = 0.0
    k = fm_i + 1
    while k < len(flat_measures):
        mk = flat_measures[k][3]
        if mk.movement_index != cur_mvt:
            break
        if _is_all_rest_bar(mk):
            bk = _effective_leading_beats(mk)
            lead += bk
            lead_secs += _bar_secs(bk, mk)
            k += 1
        else:
            bk = _effective_leading_beats(mk)
            if bk > 0.0:
                lead += bk
                lead_secs += _bar_secs(bk, mk)
            break

    return (
        round(trail + lead, 2),
        round(trail, 2),
        round(lead, 2),
        round(trail_secs + lead_secs, 2),
    )


def grade_turn(
    silence_seconds: float,
    *,
    is_mvt_end: bool,
    is_piece_end: bool,
    slur_cross: bool,
    pickup_end: bool,
    has_fermata: bool,
    cfg: Config,
    combined_beats: float = 0.0,
    beats_per_bar: float = 4.0,
) -> tuple[str, int]:
    """Grade turn quality from approximate silence duration in seconds (and full-bar rest check).

    Returns `(grade_label, grade_rank)` where:
      - `"excellent"` (4): piece/movement end, `>= 5.0s`, or fermata with `>= 2.0s`
      - `"good"` (3): clean silence `>= 3.0s` to `< 5.0s`
      - `"ok"` (2): clean silence `>= 2.0s` to `< 3.0s`
      - `"poor"` (1): clean silence `>= 1.0s` to `< 2.0s`, at least one full bar of rest (`combined_beats >= beats_per_bar`), or bare fermata
      - `"bad"` (0): under `1.0s` (and not full-bar rest), pickup in last beat, or slur crossing
    """
    if is_piece_end or is_mvt_end:
        return ("excellent", 4)
    if not slur_cross and not pickup_end:
        if silence_seconds >= cfg.excellent_turn_min_seconds:
            return ("excellent", 4)
        if has_fermata and silence_seconds >= cfg.ok_turn_min_seconds:
            return ("excellent", 4)
        if silence_seconds >= cfg.good_turn_min_seconds:
            return ("good", 3)
        if silence_seconds >= cfg.ok_turn_min_seconds:
            return ("ok", 2)
        is_full_bar_or_more = bool(combined_beats >= max(1.5, float(beats_per_bar) - 0.05))
        if silence_seconds >= cfg.poor_turn_min_seconds or is_full_bar_or_more or has_fermata:
            return ("poor", 1)
    return ("bad", 0)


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
    silence_secs_override: float | None = None,
    is_single_bar_orphan: bool = False,
) -> tuple[float, str, tuple[str, ...], float, float, float, float, str, int, bool]:
    """Compute shape- and seconds-based turn score and grade (`bad`/`poor`/`ok`/`good`/`excellent`)."""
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
    m_bpm = max(20.0, float(getattr(m, "tempo_bpm", cfg.default_tempo_bpm) or cfg.default_tempo_bpm))
    if silence_secs_override is not None:
        silence_secs = round(float(silence_secs_override), 2)
    else:
        nxt_bpm = (
            max(20.0, float(getattr(same_mvt_next, "tempo_bpm", m_bpm) or m_bpm))
            if same_mvt_next is not None
            else m_bpm
        )
        silence_secs = round(trail_beats * 60.0 / m_bpm + lead_beats * 60.0 / nxt_bpm, 2)

    slur_cross = bool(m.has_slur_crossing_barline)
    pickup_end = bool(m.has_pickup_in_last_beat and not m.is_full_rest_bar)

    if is_mvt_end:
        score += cfg.score_movement_end
        reasons.append("end of movement")
        flags.append("movement_end")

    valid_fermata = bool(
        m.has_fermata and (m.has_held_note or m.ends_with_kind in ("final", "repeat_end", "repeat_both", "double"))
    )
    grade_lbl, grade_rank = grade_turn(
        silence_secs,
        is_mvt_end=is_mvt_end,
        is_piece_end=False,
        slur_cross=slur_cross,
        pickup_end=pickup_end,
        has_fermata=valid_fermata,
        cfg=cfg,
        combined_beats=combined_beats,
        beats_per_bar=m.beats_per_bar,
    )

    has_adjacent_full_bar = bool(
        m.is_full_rest_bar
        or m.has_multibar_rest
        or (
            same_mvt_next is not None
            and (same_mvt_next.is_full_rest_bar or same_mvt_next.has_multibar_rest)
        )
    )

    if not slur_cross and not pickup_end:
        if silence_secs >= cfg.excellent_turn_min_seconds:
            extra_s = silence_secs - cfg.excellent_turn_min_seconds
            score += min(
                cfg.score_grade_excellent_max,
                cfg.score_grade_excellent_base + cfg.score_grade_excellent_per_sec * extra_s,
            )
            if has_adjacent_full_bar:
                score += cfg.score_full_bar_rest_bonus
            if m.has_multibar_rest and lead_beats < 0.5:
                reasons.append(f"{m.multibar_count}-bar rest (~{silence_secs:.1f}s)")
                flags.append("multibar_rest")
            elif m.is_cue_rest and lead_beats < 0.5:
                reasons.append(f"cue rest (~{silence_secs:.1f}s)")
                flags.append("cue_rest")
            else:
                reasons.append(
                    f"~{silence_secs:.1f}s rest ({combined_beats:.1f}b: {trail_beats:.1f} end + {lead_beats:.1f} start)"
                )
                flags.append("multibar_rest" if combined_beats >= 7.0 else "combined_rest")
        elif silence_secs >= cfg.good_turn_min_seconds:
            frac = (silence_secs - cfg.good_turn_min_seconds) / max(
                0.1, cfg.excellent_turn_min_seconds - cfg.good_turn_min_seconds
            )
            score += cfg.score_grade_good_base + frac * (
                cfg.score_grade_good_top - cfg.score_grade_good_base
            )
            if has_adjacent_full_bar:
                score += cfg.score_full_bar_rest_bonus
            if m.is_cue_rest and lead_beats < 0.5:
                reasons.append(f"cue rest bar (~{silence_secs:.1f}s)")
                flags.append("cue_rest")
            elif m.has_whole_rest and lead_beats < 0.5:
                reasons.append(f"whole rest (~{silence_secs:.1f}s, {combined_beats:.1f}b)")
                flags.append("whole_rest")
            elif trail_beats < 0.5 and lead_beats >= 2.0:
                reasons.append(f"next page starts with ~{silence_secs:.1f}s rest ({lead_beats:.1f}b)")
                flags.append("starts_with_rest")
            else:
                reasons.append(
                    f"~{silence_secs:.1f}s rest ({combined_beats:.1f}b: {trail_beats:.1f} end + {lead_beats:.1f} start)"
                )
                flags.append("combined_rest")
        elif silence_secs >= cfg.ok_turn_min_seconds:
            frac = (silence_secs - cfg.ok_turn_min_seconds) / max(
                0.1, cfg.good_turn_min_seconds - cfg.ok_turn_min_seconds
            )
            score += cfg.score_grade_ok_base + frac * (
                cfg.score_grade_ok_top - cfg.score_grade_ok_base
            )
            if has_adjacent_full_bar:
                score += cfg.score_full_bar_rest_bonus
            if m.is_cue_rest and lead_beats < 0.5:
                reasons.append(f"cue rest bar (~{silence_secs:.1f}s)")
                flags.append("cue_rest")
            elif m.has_whole_rest and lead_beats < 0.5:
                reasons.append(f"whole rest (~{silence_secs:.1f}s, {combined_beats:.1f}b)")
                flags.append("whole_rest")
            elif trail_beats < 0.5 and lead_beats >= 2.0:
                reasons.append(f"next page starts with ~{silence_secs:.1f}s rest ({lead_beats:.1f}b)")
                flags.append("starts_with_rest")
            else:
                reasons.append(
                    f"~{silence_secs:.1f}s rest ({combined_beats:.1f}b: {trail_beats:.1f} end + {lead_beats:.1f} start)"
                )
                flags.append("combined_rest")
        elif silence_secs >= cfg.poor_turn_min_seconds or grade_rank >= 1:
            if silence_secs >= cfg.poor_turn_min_seconds:
                frac = (silence_secs - cfg.poor_turn_min_seconds) / max(
                    0.1, cfg.ok_turn_min_seconds - cfg.poor_turn_min_seconds
                )
                score += cfg.score_grade_poor_base + frac * (
                    cfg.score_grade_poor_top - cfg.score_grade_poor_base
                )
            else:
                frac = min(1.0, max(0.0, silence_secs / max(0.1, cfg.poor_turn_min_seconds)))
                score += cfg.score_grade_poor_fast_bar_base + frac * (
                    cfg.score_grade_poor_base - cfg.score_grade_poor_fast_bar_base
                )
            if has_adjacent_full_bar:
                score += cfg.score_full_bar_rest_bonus
            if m.is_cue_rest and lead_beats < 0.5:
                reasons.append(f"cue rest bar (~{silence_secs:.1f}s)")
                flags.append("cue_rest")
            elif m.has_whole_rest and lead_beats < 0.5:
                reasons.append(f"whole rest (~{silence_secs:.1f}s, {combined_beats:.1f}b)")
                flags.append("whole_rest")
            elif trail_beats < 0.5 and lead_beats >= 1.5:
                reasons.append(f"next page starts with ~{silence_secs:.1f}s rest ({lead_beats:.1f}b)")
                flags.append("starts_with_rest")
            else:
                reasons.append(
                    f"~{silence_secs:.1f}s rest ({combined_beats:.1f}b: {trail_beats:.1f} end + {lead_beats:.1f} start)"
                )
                flags.append("combined_rest")
        elif combined_beats >= 1.05 and silence_secs >= 0.4:
            frac = min(1.0, max(0.0, silence_secs / max(0.1, cfg.poor_turn_min_seconds)))
            score += cfg.score_grade_bad_partial_max * frac
            reasons.append(
                f"~{silence_secs:.1f}s partial rest ({combined_beats:.1f}b: {trail_beats:.1f} end + {lead_beats:.1f} start)"
            )
            flags.append("partial_rest")
        elif combined_beats >= 0.25 or silence_secs >= 0.1:
            reasons.append(
                f"~{silence_secs:.1f}s sub-beat rest ({combined_beats:.1f}b: {trail_beats:.1f} end + {lead_beats:.1f} start)"
            )
            flags.append("sub_beat_rest")

    # Section-end & fermata preferences
    if m.has_fermata and (m.has_held_note or m.ends_with_kind in ("final", "repeat_end", "repeat_both", "double")):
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
        if m.ends_with_kind in ("repeat_end", "repeat_both"):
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
        and m.ends_with_kind not in ("repeat_end", "repeat_both")
    ):
        score += cfg.penalty_running_passage
        if "pickup_last_beat" not in flags:
            reasons.append("busy running notes")
        flags.append("busy_running")

    # Slight preference for sparser bars on hard no-rest spans (fewest notes tiebreaker)
    if combined_beats < 1.0 and m.note_count > 0 and not is_mvt_end:
        score -= 3.0 * min(16, m.note_count)

    # Avoid turning inside repeat blocks unless at repeat end or movement end
    if m.inside_repeat and m.ends_with_kind not in ("repeat_end", "repeat_both", "final") and not is_mvt_end:
        score += cfg.penalty_inside_repeat
        flags.append("inside_repeat")

    # Retain good original page turns when musically sound
    if is_orig_page_end and not slur_cross and not pickup_end and (
        is_mvt_end
        or m.has_multibar_rest
        or m.has_whole_rest
        or silence_secs >= cfg.good_turn_min_seconds
        or score >= 25.0
    ):
        score += cfg.score_original_good_turn_bonus
        flags.append("original_good_turn")

    if mid_line:
        score += cfg.penalty_mid_line_cut
        flags.append("mid_line")
        if is_single_bar_orphan and not is_mvt_end:
            flags.append("single_bar_orphan_line")

    is_hard = bool(not is_mvt_end and grade_rank == 0)
    if is_hard:
        score += cfg.penalty_bad_turn

    if not reasons:
        reasons.append("barline (fewest notes)" if m.note_count <= 4 else "continuous passage")
    return (
        float(score),
        "; ".join(reasons),
        tuple(flags),
        combined_beats,
        trail_beats,
        lead_beats,
        silence_secs,
        grade_lbl,
        grade_rank,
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
        left_bars = sum(mm.bar_span for mm in sys.measures[: m_idx + 1])
        right_bars = sum(mm.bar_span for mm in sys.measures[m_idx + 1 :])
        is_single_bar_orphan = bool(
            mid_line and not is_piece_end and not is_mvt_end and m_idx == 0 and m.bar_span == 1
        )
        is_fragment_mid_line = bool(
            mid_line
            and not is_piece_end
            and not is_mvt_end
            and (left_bars <= 2 or right_bars <= 2)
        )
        comb_ov, tr_ov, ld_ov, secs_ov = _contiguous_rest_stats(flat_measures, fm_i)
        (
            sc,
            reason,
            flags,
            comb_beats,
            tr_beats,
            ld_beats,
            silence_secs,
            grade_lbl,
            grade_rank,
            is_hard,
        ) = _measure_turn_score(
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
            silence_secs_override=secs_ov,
            is_single_bar_orphan=is_single_bar_orphan,
        )
        if is_piece_end:
            grade_lbl = "excellent"
            grade_rank = 4
        same_mvt_next = (
            next_m
            if (next_m is not None and next_m.movement_index == sys.movement_index)
            else None
        )
        next_starts_note_then_rest = bool(
            same_mvt_next is not None
            and not is_piece_end
            and not is_mvt_end
            and starts_with_played_note_then_rests(same_mvt_next)
        )
        if next_starts_note_then_rest and "next_starts_note_then_rest" not in flags:
            flags = tuple(list(flags) + ["next_starts_note_then_rest"])
        is_good_rest_turn = bool(
            is_piece_end
            or is_mvt_end
            or is_req
            or (grade_rank >= 3 and not next_starts_note_then_rest)
        )
        matched_bl = min(
            sys.barlines,
            key=lambda b: abs(b.x - m.right_barline_x),
            default=None,
        )
        if matched_bl is not None and abs(matched_bl.x - m.right_barline_x) <= 0.8 * sys.staff_space:
            bl_xl = float(matched_bl.x_left)
            bl_xr = float(matched_bl.x_right)
            bl_kind = matched_bl.kind
            bl_end_part = float(matched_bl.end_part_x_right)
            bl_start_part = float(matched_bl.start_part_x_left)
        else:
            # No detected barline geometry here: crop as a plain barline (the edge check still
            # guards against clipped ink).
            bl_xl = float(m.right_barline_x)
            bl_xr = float(m.right_barline_x)
            bl_kind = "single"
            bl_end_part = 0.0
            bl_start_part = 0.0

        candidates.append(
            TurnCandidate(
                index=len(candidates),
                orig_page=sys.orig_page,
                orig_system=sys.orig_system,
                global_system_index=s_idx,
                x=m.right_barline_x,
                x_left=bl_xl,
                x_right=bl_xr,
                barline_kind=bl_kind,
                end_part_x_right=bl_end_part,
                start_part_x_left=bl_start_part,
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
                silence_seconds=silence_secs,
                turn_grade=grade_lbl,
                grade_rank=grade_rank,
                tempo_bpm=float(getattr(m, "tempo_bpm", cfg.default_tempo_bpm) or cfg.default_tempo_bpm),
                next_starts_note_then_rest=next_starts_note_then_rest,
                is_single_bar_orphan=is_single_bar_orphan,
                is_fragment_mid_line=is_fragment_mid_line,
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
            start_bl_xl = c_start.x_left if c_start.x_left > 0.0 else c_start.x
            start_bl_xr = c_start.x_right if c_start.x_right > 0.0 else c_start.x
            start_bl_kind = c_start.barline_kind
            if start_bl_kind == "repeat_both" and c_start.start_part_x_left > 0.0:
                start_bl_xl = c_start.start_part_x_left
            b_start = c_start.cut_after_bar + 1
        else:
            x0 = sys.staff_x0
            start_bl_xl = sys.staff_x0
            start_bl_xr = sys.staff_x0
            start_bl_kind = "single"
            b_start = sys.first_bar

        if is_half_l:
            x1 = c_end.x
            end_bl_xl = c_end.x_left if c_end.x_left > 0.0 else c_end.x
            end_bl_xr = c_end.x_right if c_end.x_right > 0.0 else c_end.x
            end_bl_kind = c_end.barline_kind
            if end_bl_kind == "repeat_both" and c_end.end_part_x_right > 0.0:
                end_bl_xr = c_end.end_part_x_right
            b_end = c_end.cut_after_bar
        else:
            x1 = sys.staff_x1
            sys_end_bls = [b for b in sys.barlines if b.is_system_end]
            end_bl_xl = min([sys.staff_x1] + [b.x_left for b in sys_end_bls])
            end_bl_xr = max([sys.staff_x1] + [b.x_right for b in sys_end_bls])
            end_bl_kind = sys_end_bls[-1].kind if sys_end_bls else "single"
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
                start_barline_x_left=float(start_bl_xl),
                start_barline_x_right=float(start_bl_xr),
                start_barline_kind=start_bl_kind,
                end_barline_x_left=float(end_bl_xl),
                end_barline_x_right=float(end_bl_xr),
                end_barline_kind=end_bl_kind,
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
    all_orig_page_counts: dict[int, int] | None = None,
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
    n_lines = len(lines)
    no_split = all(not ln.is_half_left and not ln.is_continuation for ln in lines)
    same_orig_page = no_split and len({ln.orig_page for ln in lines}) == 1
    if (
        same_orig_page
        and all_orig_page_counts is not None
        and n_lines == all_orig_page_counts.get(lines[0].orig_page, -1)
        and [ln.orig_system for ln in lines] == sorted(ln.orig_system for ln in lines)
    ):
        return (True, 1.0, 0.0)
    use_raw = same_orig_page
    if use_raw:
        line_heights: list[float] = [
            max(1.0, float(ln.crop_y1 - ln.crop_y0)) for ln in lines
        ]
    else:
        line_heights = [
            max(10.8 * ln.staff_space, ln.crop_y1 - ln.crop_y0) for ln in lines
        ]

    sum_line_h = sum(line_heights)
    default_gap = 2.4 * s_med
    min_gap = cfg.min_system_gap_s * s_med
    eff_min_gap = min(min_gap, 0.15 * s_med) if use_raw else min_gap

    # Step 1: Fit at scale 1.0 by tightening inter-system gaps down to eff_min_gap
    if n_lines == 1:
        if sum_line_h <= usable_h:
            return (True, 1.0, 0.0)
        scale = usable_h / sum_line_h
        return (scale >= cfg.min_scale, float(scale), 0.0)

    avail_for_gaps = usable_h - sum_line_h
    if avail_for_gaps >= (n_lines - 1) * min_gap:
        gap = min(default_gap, avail_for_gaps / (n_lines - 1))
        return (True, 1.0, float(gap))
    if avail_for_gaps >= (n_lines - 1) * eff_min_gap:
        gap = avail_for_gaps / (n_lines - 1)
        return (True, 1.0, float(gap))

    # Step 2: Tighten gap to eff_min_gap, then shrink uniformly down to cfg.min_scale
    tightened_h = sum_line_h + (n_lines - 1) * eff_min_gap
    scale = usable_h / tightened_h
    fits = scale >= cfg.min_scale - 1e-6
    return (bool(fits), float(max(0.0, scale)), float(eff_min_gap))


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
    if c_end.grade_rank >= 1:
        return (
            f"improved turn grade to {c_end.turn_grade} (~{c_end.silence_seconds:.1f}s, "
            f"{c_end.combined_rest_beats:.1f}b: {c_end.reason}); scaled {n_lines} lines to {scale_pct}%"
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
    bypass_penalties_for_forced: bool = True,
    compress: CompressModel | None = None,
    compressed_out: dict[int, CompressFit] | None = None,
) -> tuple[list[int], dict[int, float], dict[int, float], float, dict[str, int]] | None:
    """Execute one unified whole-part DP pass over all candidates; returns (path, scale_at, gap_at, total_score, stats) or None.

    With `compress`, a page that does not fit (or is not allowed) at normal layout may be
    compressed by ink outline when that serves a real-rest turn; `compressed_out` receives the
    chosen path's compressed pages (keyed by end candidate).
    """
    n_c = len(candidates)
    n_sys = len(all_systems)
    next_req_after, req_set, forbidden_set, locked_jump = _build_fix_constraints(
        candidates, fixes
    )
    no_shrink = bool(fixes and fixes.no_shrink)
    ok_shrink_pages = fixes.ok_to_shrink_pages if fixes is not None else set()

    # O(1) prefix-sum tables over `all_systems` so DP inner loop avoids constructing LineSlice lists
    usable_h = page_h * (1.0 - cfg.top_margin_frac - cfg.bottom_margin_frac)
    min_scale = cfg.min_scale
    min_sys_gap_s = cfg.min_system_gap_s

    prefix_cnt: list[int] = [0] * (n_sys + 1)
    prefix_h: list[float] = [0.0] * (n_sys + 1)
    prefix_h_raw: list[float] = [0.0] * (n_sys + 1)
    prefix_s: list[float] = [0.0] * (n_sys + 1)
    non_empty_indices: list[int] = []
    sys_has_sec: list[bool] = [False] * n_sys
    sys_mvts: list[int] = [0] * n_sys
    orig_page_cnt: dict[int, int] = {}
    for idx_s, sys_obj in enumerate(all_systems):
        has_m = bool(sys_obj.measures)
        prefix_cnt[idx_s + 1] = prefix_cnt[idx_s] + (1 if has_m else 0)
        if has_m:
            orig_page_cnt[sys_obj.orig_page] = orig_page_cnt.get(sys_obj.orig_page, 0) + 1
            h_raw = max(1.0, float(sys_obj.crop_y1 - sys_obj.crop_y0))
            h_line = max(10.8 * sys_obj.staff_space, h_raw)
            prefix_h[idx_s + 1] = prefix_h[idx_s] + h_line
            prefix_h_raw[idx_s + 1] = prefix_h_raw[idx_s] + h_raw
            prefix_s[idx_s + 1] = prefix_s[idx_s] + sys_obj.staff_space
            non_empty_indices.append(idx_s)
            sys_has_sec[idx_s] = any(mm.is_section_end for mm in sys_obj.measures)
            sys_mvts[idx_s] = sys_obj.movement_index
        else:
            prefix_h[idx_s + 1] = prefix_h[idx_s]
            prefix_h_raw[idx_s + 1] = prefix_h_raw[idx_s]
            prefix_s[idx_s + 1] = prefix_s[idx_s]
            sys_mvts[idx_s] = sys_obj.movement_index

    next_non_empty: list[int] = [-1] * (n_sys + 1)
    nxt_ne = -1
    for idx_s in range(n_sys - 1, -1, -1):
        if all_systems[idx_s].measures:
            nxt_ne = idx_s
        next_non_empty[idx_s] = nxt_ne

    def _span_fit_fast(
        c_start: TurnCandidate,
        c_end: TurnCandidate,
        min_scale_override: float | None = None,
    ) -> tuple[bool, float, float, int]:
        s_first = c_start.global_system_index + (1 if c_start.index > 0 and not c_start.mid_line else 0)
        s_last = c_end.global_system_index
        if s_last < s_first or s_first >= n_sys:
            return (False, 1.0, 0.0, 0)
        # Rare edge case: same-system mid-line cut backwards check
        if s_first == s_last and c_start.index > 0 and c_start.mid_line and c_end.mid_line and not c_end.is_piece_end:
            if c_end.cut_after_bar < c_start.cut_after_bar + 1:
                return (False, 1.0, 0.0, 0)
        n_lines = prefix_cnt[s_last + 1] - prefix_cnt[s_first]
        if n_lines <= 0 or usable_h <= 0.0:
            return (False, 0.0, 0.0, 0)
        eff_min_scale = min_scale if min_scale_override is None else float(min_scale_override)
        no_split = not (c_start.index > 0 and c_start.mid_line) and not (
            not c_end.is_piece_end and c_end.mid_line
        )
        same_orig_page = no_split and all_systems[s_first].orig_page == all_systems[s_last].orig_page
        if same_orig_page and n_lines == orig_page_cnt.get(all_systems[s_first].orig_page, -1):
            return (True, 1.0, 0.0, n_lines)
        use_raw = same_orig_page
        sum_h = (prefix_h_raw if use_raw else prefix_h)[s_last + 1] - (prefix_h_raw if use_raw else prefix_h)[s_first]
        s_med = (prefix_s[s_last + 1] - prefix_s[s_first]) / float(n_lines)
        default_gap = 2.4 * s_med
        min_gap = min_sys_gap_s * s_med
        eff_min_gap = min(min_gap, 0.15 * s_med) if use_raw else min_gap
        if n_lines == 1:
            if sum_h <= usable_h:
                return (True, 1.0, 0.0, 1)
            sc = usable_h / sum_h
            return (sc >= eff_min_scale - 1e-6, float(sc), 0.0, 1)
        avail = usable_h - sum_h
        req_gap = (n_lines - 1) * min_gap
        if avail >= req_gap:
            return (True, 1.0, float(min(default_gap, avail / (n_lines - 1))), n_lines)
        eff_req_gap = (n_lines - 1) * eff_min_gap
        if avail >= eff_req_gap:
            return (True, 1.0, float(avail / (n_lines - 1)), n_lines)
        sc = usable_h / (sum_h + eff_req_gap)
        return (bool(sc >= eff_min_scale - 1e-6), float(max(0.0, sc)), float(eff_min_gap), n_lines)

    def _sys_range_ends_section(sys_idx: int, b_start: int, b_end: int, next_sys_idx: int) -> bool:
        if next_sys_idx >= 0 and sys_mvts[next_sys_idx] != sys_mvts[sys_idx]:
            return True
        sys_obj = all_systems[sys_idx]
        if b_start <= sys_obj.first_bar and b_end >= sys_obj.last_bar:
            return sys_has_sec[sys_idx]
        for mm in sys_obj.measures:
            if mm.bar_end >= b_start and mm.bar_start <= b_end and mm.is_section_end:
                return True
        return False

    def _fast_stub_penalty(c_start: TurnCandidate, c_end: TurnCandidate, n_lines: int) -> float:
        if c_start.index <= 0 or n_lines < 2:
            return 0.0
        s_first = c_start.global_system_index + (1 if not c_start.mid_line else 0)
        i0 = next_non_empty[s_first]
        if i0 < 0:
            return 0.0
        i1 = next_non_empty[i0 + 1]
        if i1 < 0:
            return 0.0
        sys0 = all_systems[i0]
        b0_start = (c_start.cut_after_bar + 1) if (i0 == s_first and c_start.mid_line) else sys0.first_bar
        if _sys_range_ends_section(i0, b0_start, sys0.last_bar, i1):
            return cfg.penalty_stub_before_section_end_1
        if n_lines >= 3:
            i2 = next_non_empty[i1 + 1]
            if i2 >= 0:
                sys1 = all_systems[i1]
                s_last = c_end.global_system_index
                b1_end = c_end.cut_after_bar if (i1 == s_last and c_end.mid_line and not c_end.is_piece_end) else sys1.last_bar
                if _sys_range_ends_section(i1, sys1.first_bar, b1_end, i2):
                    return cfg.penalty_stub_before_section_end_2
        return 0.0

    def _empty_line_cost(empty_lines: int) -> float:
        if empty_lines <= 0:
            return 0.0
        table = cfg.empty_line_penalties
        if empty_lines < len(table):
            return float(table[empty_lines])
        excess = empty_lines - (len(table) - 1)
        return float(table[-1] - 95.0 * excess)

    # Precompute remaining lines to end from every candidate k
    end_cand = candidates[n_c - 1]
    end_sys_idx = end_cand.global_system_index
    rem_lines_from: list[int] = [0] * n_c
    for kk in range(n_c - 1):
        ck = candidates[kk]
        s_f = ck.global_system_index + (1 if ck.index > 0 and not ck.mid_line else 0)
        rem_lines_from[kk] = max(0, prefix_cnt[end_sys_idx + 1] - prefix_cnt[s_f])

    # Precompute full page-window statistics at 100% scale from every start index i:
    # - full_lines_100[i] / effective_full_100[i]: max legal 100% lines fit from i
    # - best_full_grade_100_at[i]: best reachable grade rank on fuller pages (> half-empty zone) at 100%
    # - best_grade_by_lines_100[i][L]: best grade rank at exact 100%-scale line count L
    full_lines_100: list[int] = [0] * n_c
    effective_full_100: list[int] = [0] * n_c
    best_full_grade_100_at: list[int] = [-1] * n_c
    best_full_secs_100_at: list[float] = [0.0] * n_c
    best_grade_by_lines_100: list[dict[int, int]] = [{} for _ in range(n_c)]
    best_secs_by_lines_100: list[dict[int, float]] = [{} for _ in range(n_c)]

    for ii in range(n_c - 1):
        cs = candidates[ii]
        rem_ii = rem_lines_from[ii]
        for kk in range(ii + 1, n_c):
            ck = candidates[kk]
            if ck.global_system_index - cs.global_system_index > 17:
                break
            fits_k, sc_k, _, n_l = _span_fit_fast(cs, ck)
            if not fits_k and n_l > 15:
                break
            if fits_k and sc_k >= 1.0 - 1e-6:
                if n_l > full_lines_100[ii]:
                    full_lines_100[ii] = n_l
                if kk != n_c - 1 and kk in forbidden_set and kk != locked_jump.get(ii, -1):
                    continue
                if (
                    kk != n_c - 1
                    and ck.next_starts_note_then_rest
                    and kk not in req_set
                    and kk != locked_jump.get(ii, -1)
                ):
                    continue
                is_single_k = (ii == 0) and ck.is_piece_end
                if n_l < cfg.min_lines_without_scaling and not is_single_k:
                    continue
                rem_after = rem_lines_from[kk]
                if 0 < rem_after < cfg.min_lines_without_scaling:
                    continue
                g_map = best_grade_by_lines_100[ii]
                s_map = best_secs_by_lines_100[ii]
                if ck.grade_rank > g_map.get(n_l, -1):
                    g_map[n_l] = ck.grade_rank
                    s_map[n_l] = ck.silence_seconds
                elif ck.grade_rank == g_map.get(n_l, -1) and ck.silence_seconds > s_map.get(n_l, 0.0):
                    s_map[n_l] = ck.silence_seconds

        raw_full = full_lines_100[ii] if full_lines_100[ii] > 0 else min(rem_ii, cfg.min_lines_without_scaling)
        if rem_ii > raw_full and (rem_ii - raw_full) < cfg.min_lines_without_scaling:
            eff = min(raw_full, max(cfg.min_lines_without_scaling, rem_ii - cfg.min_lines_without_scaling))
        else:
            eff = min(raw_full, rem_ii)
        eff_val = max(1, eff)
        effective_full_100[ii] = eff_val
        half_cut = int(cfg.half_empty_max_frac * eff_val)
        best_full_gr = max(
            (gr for l2, gr in best_grade_by_lines_100[ii].items() if l2 > half_cut),
            default=-1,
        )
        best_full_grade_100_at[ii] = best_full_gr
        if best_full_gr >= 0:
            best_full_secs_100_at[ii] = max(
                (
                    best_secs_by_lines_100[ii].get(l2, 0.0)
                    for l2, gr in best_grade_by_lines_100[ii].items()
                    if l2 > half_cut and gr == best_full_gr
                ),
                default=0.0,
            )

    best_any_grade_100_at: list[int] = [
        max(g_map.values(), default=-1) for g_map in best_grade_by_lines_100
    ]

    def _real_rest(c: TurnCandidate) -> bool:
        return c.is_movement_end or (
            c.grade_rank >= 1 and c.combined_rest_beats >= cfg.min_acceptable_rest_beats
        )

    def _is_very_short_rest(c: TurnCandidate) -> bool:
        return bool(
            c.grade_rank == 0
            or (
                c.combined_rest_beats < cfg.min_acceptable_rest_beats
                and c.silence_seconds < cfg.poor_turn_min_seconds
            )
        )

    def _score_compressed(
        i: int, j: int, n_lines: int
    ) -> tuple[float | None, CompressFit | None]:
        """Score page (i, j] compressed by ink outline, or (None, None) when not allowed.

        Compression must serve a real-rest turn: the turn ending the page is a real rest that
        beats every turn reachable from i at normal layout, or the turn starting the page is a
        real rest and no good turn is reachable after it at normal layout (so compressing is
        never just a way to save a page when the turns are already good).
        """
        assert compress is not None
        if n_lines > 15 or no_shrink or strict_100:
            return (None, None)
        c_start = candidates[i]
        c_end = candidates[j]
        is_final = c_end.is_piece_end or c_end.is_movement_end
        is_single_span = (i == 0) and c_end.is_piece_end
        is_forced = (i in req_set) or (j in req_set) or (i in locked_jump)
        bypass_rules = bool(is_forced and bypass_penalties_for_forced)
        if not bypass_rules and not is_final and c_end.next_starts_note_then_rest:
            return (None, None)
        if n_lines < cfg.min_lines_without_scaling and not is_single_span and not bypass_rules:
            return (None, None)
        start_rest = i > 0 and _real_rest(c_start)
        end_rest = (not is_final) and _real_rest(c_end)
        justified = (end_rest and c_end.grade_rank > best_full_grade_100_at[i]) or (
            start_rest and best_any_grade_100_at[i] < 3
        )
        if not justified and not bypass_rules:
            return (None, None)
        cf = compress.span_fit(c_start, c_end)
        if cf is None:
            return (None, None)
        if not cf.fits:
            return (None, None)
        min_frac = cfg.compress_min_gap_frac
        gap_part = (1.0 - cf.gap_frac) / max(1e-6, 1.0 - min_frac)
        scale_part = (1.0 - cf.scale) / max(1e-6, 1.0 - cfg.min_scale)
        comp_pen = (
            (cfg.penalty_compressed_final_page if is_final else cfg.penalty_compressed_page)
            + cfg.penalty_compress_gap_full * max(0.0, gap_part)
            + cfg.penalty_compress_scale_full * max(0.0, scale_part)
        )
        stub_pen = 0.0 if bypass_rules else _fast_stub_penalty(c_start, c_end, n_lines)
        orphan_pen = (
            cfg.penalty_single_bar_orphan_line
            if (not bypass_rules and not is_final and c_end.is_single_bar_orphan)
            else 0.0
        )
        frag_pen = (
            cfg.penalty_mid_line_short_fragment
            if (
                not bypass_rules
                and not is_final
                and c_end.mid_line
                and c_end.is_fragment_mid_line
                and _is_very_short_rest(c_end)
            )
            else 0.0
        )
        fill_bonus = cfg.page_fill_bonus_per_line * min(n_lines, cfg.target_lines_per_page)
        turn_reward = 0.0 if c_end.is_piece_end else c_end.score
        return (
            turn_reward + orphan_pen + frag_pen + stub_pen + comp_pen + fill_bonus + cfg.penalty_page_count,
            cf,
        )

    def _has_valid_100_split(i: int, j: int) -> bool:
        cs, ce = candidates[i], candidates[j]
        for kk in range(i + 1, j):
            if kk in forbidden_set or candidates[kk].grade_rank < 3:
                continue
            f1, s1, _, n1 = _span_fit_fast(cs, candidates[kk])
            if n1 < cfg.min_lines_without_scaling or not f1 or s1 < 1.0 - 1e-6:
                continue
            f2, s2, _, n2 = _span_fit_fast(candidates[kk], ce)
            if n2 >= cfg.min_lines_without_scaling and f2 and s2 >= 1.0 - 1e-6:
                return True
        return False

    def _score_transition(
        i: int,
        j: int,
        next_page_num: int,
        n_lines: int,
        scale: float,
    ) -> float | None:
        c_start = candidates[i]
        c_end = candidates[j]
        is_single_span = (i == 0) and c_end.is_piece_end
        is_forced = (
            (i in locked_jump)
            or (j in req_set)
            or ((i in req_set) and (c_end.is_piece_end or c_end.is_movement_end))
        )
        bypass_rules = bool(is_forced and bypass_penalties_for_forced)

        if no_shrink and scale < 1.0 - 1e-6:
            return None

        # Cut-inside-silence invariant: never take an unforced interior cut right before
        # a bar that starts with a played note followed by rests.
        if (
            not bypass_rules
            and not c_end.is_piece_end
            and not c_end.is_movement_end
            and c_end.next_starts_note_then_rest
        ):
            return None

        # Hard minimum 4-lines-per-page rule (no <4-line pages anywhere in auto mode)
        if n_lines < cfg.min_lines_without_scaling and not is_single_span and not bypass_rules:
            return None

        page_ok_shrink = next_page_num in ok_shrink_pages
        eff_full = effective_full_100[i]
        empty_lines = max(0, eff_full - n_lines)
        very_short_mid = bool(
            not bypass_rules
            and not c_end.is_piece_end
            and not c_end.is_movement_end
            and c_end.mid_line
            and _is_very_short_rest(c_end)
        )
        short_pen = 0.0
        if (
            not c_end.is_piece_end
            and not c_end.is_movement_end
            and not bypass_rules
            and scale >= 1.0 - 1e-6
        ):
            if very_short_mid and empty_lines >= 2 and best_full_grade_100_at[i] >= c_end.grade_rank:
                return None
            # Short / half-empty pages (including 4-line pages!) are allowed ONLY when
            # no "good" turn is reachable on a fuller page AND the shorter page improves
            # the turn by at least one whole grade over all fuller pages.
            if n_lines <= int(cfg.half_empty_max_frac * eff_full):
                g_map = best_grade_by_lines_100[i]
                best_fuller_grade = max(
                    (gr for l2, gr in g_map.items() if l2 > n_lines),
                    default=-1,
                )
                if best_fuller_grade >= 3:
                    return None
                if best_fuller_grade >= 0 and c_end.grade_rank < best_fuller_grade + 1:
                    return None
            short_pen = _empty_line_cost(empty_lines)
            if empty_lines >= 3 and best_full_grade_100_at[i] >= c_end.grade_rank and c_end.grade_rank < 4:
                short_pen -= 40.0 * (empty_lines - 2)

        stub_pen = 0.0 if bypass_rules else _fast_stub_penalty(c_start, c_end, n_lines)

        if scale < 1.0 - 1e-6:
            if page_ok_shrink:
                scale_pen = 220.0 - 10.0 * (1.0 - scale)
            elif strict_100:
                return None
            else:
                has_interior_rest = any(
                    k not in forbidden_set
                    and (candidates[k].grade_rank >= 3 or candidates[k].is_good_rest_turn)
                    and not candidates[k].is_piece_end
                    for k in range(i + 1, j)
                )
                if c_end.is_piece_end or c_end.is_movement_end:
                    # Prefer 100% split if one exists with >= 4 lines; never shrink continuous no-rest spans
                    if not bypass_rules:
                        if _has_valid_100_split(i, j):
                            return None
                        if n_lines >= 2 * cfg.min_lines_without_scaling and not has_interior_rest:
                            return None
                elif not bypass_rules:
                    # Allow shrinking slightly below 100% whenever full 100% pages have only
                    # ok/poor/bad turns (< "good") AND shrinking improves the turn by >= 1 whole grade,
                    # or merges past an "ok"/"poor" turn to a meaningfully longer rest (>= +1.0s).
                    full_gr = best_full_grade_100_at[i]
                    better_ok_or_poor = (
                        full_gr in (1, 2)
                        and c_end.grade_rank == full_gr
                        and c_end.silence_seconds >= best_full_secs_100_at[i] + 1.0
                    )
                    if (
                        full_gr >= 3
                        or (c_end.grade_rank < max(1, full_gr + 1) and not better_ok_or_poor)
                        or n_lines < cfg.min_lines_without_scaling
                    ):
                        return None
                if bypass_rules:
                    if scale < cfg.min_scale - 1e-6:
                        scale_pen = -1150.0 - 800.0 * (cfg.min_scale - scale)
                    else:
                        scale_pen = -120.0 * (1.0 - scale)
                else:
                    scale_pen = cfg.penalty_scaled_page_base + cfg.penalty_scale_below_one * (
                        1.0 - scale
                    )
        else:
            scale_pen = 0.0

        fill_bonus = cfg.page_fill_bonus_per_line * min(n_lines, cfg.target_lines_per_page)
        orphan_pen = (
            cfg.penalty_single_bar_orphan_line
            if (
                not bypass_rules
                and not c_end.is_piece_end
                and not c_end.is_movement_end
                and c_end.is_single_bar_orphan
            )
            else 0.0
        )
        frag_pen = (
            cfg.penalty_mid_line_short_fragment
            if (very_short_mid and c_end.is_fragment_mid_line)
            else 0.0
        )
        mvt_cross_pen = (
            -900.0
            if (
                not bypass_rules
                and not c_end.is_movement_end
                and not c_end.is_piece_end
                and any(candidates[k].is_movement_end for k in range(i + 1, j))
            )
            else 0.0
        )
        turn_reward = 0.0 if c_end.is_piece_end else c_end.score
        return (
            turn_reward
            + orphan_pen
            + frag_pen
            + short_pen
            + stub_pen
            + scale_pen
            + mvt_cross_pen
            + fill_bonus
            + cfg.penalty_page_count
        )

    dp_stats: dict[str, int] = {
        "transitions_evaluated": 0,
        "transitions_scored": 0,
        "full_100_scored": 0,
        "short_100_scored": 0,
        "four_line_scored": 0,
        "shrunk_scored": 0,
        "compressed_scored": 0,
    }

    def _record_dp_stat(i_idx: int, n_l_val: int, scale_val: float) -> None:
        dp_stats["transitions_scored"] += 1
        if scale_val < 1.0 - 1e-6:
            dp_stats["shrunk_scored"] += 1
        else:
            half_cut_i = int(cfg.half_empty_max_frac * effective_full_100[i_idx])
            if n_l_val <= half_cut_i:
                dp_stats["short_100_scored"] += 1
            else:
                dp_stats["full_100_scored"] += 1
            if n_l_val == cfg.min_lines_without_scaling:
                dp_stats["four_line_scored"] += 1

    # Fast 1D DP when page-number-specific `ok to shrink page <n>` is absent
    if not ok_shrink_pages:
        neg_inf = -1e18
        dp = [neg_inf] * n_c
        prev = [-1] * n_c
        best_scale_at: dict[int, float] = {}
        best_gap_at: dict[int, float] = {}
        comp_at: dict[int, CompressFit | None] = {}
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
                is_forced_target = (i in locked_jump) or (j in req_set) or (
                    (i in req_set) and (c_end.is_piece_end or c_end.is_movement_end)
                )
                sys_span = c_end.global_system_index - c_start.global_system_index
                if not is_forced_target and sys_span > 17:
                    if next_req_after[i] in req_set:
                        continue
                    break
                eff_min_s = cfg.manual_min_scale if (is_forced_target and bypass_penalties_for_forced) else None
                fits, scale, gap_px, n_l = _span_fit_fast(c_start, c_end, min_scale_override=eff_min_s)
                dp_stats["transitions_evaluated"] += 1
                trans = _score_transition(i, j, 0, n_l, scale) if fits else None
                cfit: CompressFit | None = None
                if trans is None and compress is not None:
                    trans, cfit = _score_compressed(i, j, n_l)
                if trans is None:
                    if not fits and not is_forced_target and n_l > 15:
                        if next_req_after[i] in req_set:
                            continue
                        break
                    continue
                if cfit is not None:
                    scale, gap_px = cfit.scale, cfit.clearance_px
                    dp_stats["compressed_scored"] += 1
                _record_dp_stat(i, n_l, scale)
                cand_val = dp[i] + trans
                if cand_val > dp[j]:
                    dp[j] = cand_val
                    prev[j] = i
                    best_scale_at[j] = scale
                    best_gap_at[j] = gap_px
                    comp_at[j] = cfit

        end_idx = n_c - 1
        if prev[end_idx] == -1:
            return None

        path: list[int] = []
        cur = end_idx
        while cur != -1:
            path.append(cur)
            cur = prev[cur]
        path.reverse()
        if compressed_out is not None:
            for k_p in path[1:]:
                cf_k = comp_at.get(k_p)
                if cf_k is not None:
                    compressed_out[k_p] = cf_k
        return (path, best_scale_at, best_gap_at, float(dp[end_idx]), dp_stats)

    # Sparse 2D DP keyed by `(page_count_so_far, cand_idx)` so `ok to shrink page <n>` targets exact page `<n>`
    max_pages = max(max(ok_shrink_pages) + 4, n_sys + 4)
    layers: list[dict[int, float]] = [{} for _ in range(max_pages + 1)]
    parent: dict[tuple[int, int], tuple[int, int, float, float]] = {}
    comp_2d: dict[tuple[int, int], CompressFit | None] = {}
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
                is_forced_target = (i in locked_jump) or (j in req_set) or (
                    (i in req_set) and (c_end.is_piece_end or c_end.is_movement_end)
                )
                sys_span = c_end.global_system_index - c_start.global_system_index
                if not is_forced_target and sys_span > 17:
                    if next_req_after[i] in req_set:
                        continue
                    break
                eff_min_s = cfg.manual_min_scale if (is_forced_target and bypass_penalties_for_forced) else None
                fits, scale, gap_px, n_l = _span_fit_fast(c_start, c_end, min_scale_override=eff_min_s)
                dp_stats["transitions_evaluated"] += 1
                trans = _score_transition(i, j, next_page_num, n_l, scale) if fits else None
                cfit2: CompressFit | None = None
                if trans is None and compress is not None:
                    trans, cfit2 = _score_compressed(i, j, n_l)
                if trans is None:
                    if not fits and not is_forced_target and n_l > 15:
                        if next_req_after[i] in req_set:
                            continue
                        break
                    continue
                if cfit2 is not None:
                    scale, gap_px = cfit2.scale, cfit2.clearance_px
                    dp_stats["compressed_scored"] += 1
                _record_dp_stat(i, n_l, scale)
                cand_val = base_val + trans
                nxt_layer = layers[next_page_num]
                if j not in nxt_layer or cand_val > nxt_layer[j]:
                    nxt_layer[j] = cand_val
                    parent[(next_page_num, j)] = (p_cnt, i, scale, gap_px)
                    comp_2d[(next_page_num, j)] = cfit2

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
        cf_2d = comp_2d.get(cur_state)
        if cf_2d is not None and compressed_out is not None:
            compressed_out[cur_i] = cf_2d
        cur_state = (prev_p, prev_i)
    path.reverse()
    return (path, scale_by_end, gap_by_end, float(best_end_score), dp_stats)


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
        if k == i_end or ck.is_piece_end or ck.next_starts_note_then_rest:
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


def _analyze_poor_or_bad_alternative(
    all_systems: list[System],
    candidates: list[TurnCandidate],
    movements: list[Movement],
    i_start: int,
    i_end: int,
    chosen_turn_indices: set[int],
    chosen_pages: int,
    chosen_total_score: float,
    chosen_bad_count: int,
    page_h: float,
    cfg: Config,
    fixes: ResolvedFixes | None,
    compress: CompressModel | None = None,
) -> dict | None:
    """Find the best unchosen same-movement alternative within +/- 1 page for a `poor`/`bad` turn and explain why it lost."""
    c_start = candidates[i_start]
    c_end = candidates[i_end]
    if c_end.grade_rank > 1 or c_end.is_piece_end or c_end.is_movement_end:
        return None

    mvt_label_map = {m.index: m.label for m in movements}
    forbidden_cuts = fixes.forbidden_cuts if fixes is not None else set()
    window = cfg.target_lines_per_page
    other_chosen_systems = {
        candidates[idx].global_system_index for idx in chosen_turn_indices if idx != i_end
    }
    other_chosen_bars = [
        (candidates[idx].movement_index, candidates[idx].cut_after_bar)
        for idx in chosen_turn_indices
        if idx != i_end
    ]

    base_pool = [
        ck
        for ck in candidates[1:-1]
        if ck.index != i_end
        and ck.index not in chosen_turn_indices
        and ck.movement_index == c_end.movement_index
        and not ck.is_movement_end
        and not ck.is_piece_end
        and not ck.next_starts_note_then_rest
        and (ck.movement_index, ck.cut_after_bar) not in forbidden_cuts
        and abs(ck.global_system_index - c_end.global_system_index) <= window
    ]
    distinct_pool = [
        ck
        for ck in base_pool
        if ck.global_system_index not in other_chosen_systems
        and not any(
            oc_m == ck.movement_index and abs(oc_b - ck.cut_after_bar) <= 2
            for oc_m, oc_b in other_chosen_bars
        )
    ]
    pool = distinct_pool if distinct_pool else base_pool
    if not pool:
        return None

    better_grade = [ck for ck in pool if ck.grade_rank > c_end.grade_rank]
    search_pool = better_grade if better_grade else [
        ck for ck in pool if ck.silence_seconds > c_end.silence_seconds + 0.05 or ck.score > c_end.score + 5.0
    ]
    no_higher_grade = not bool(better_grade)
    if not search_pool:
        search_pool = pool

    search_pool.sort(
        key=lambda ck: (
            ck.grade_rank,
            round(ck.silence_seconds, 2),
            round(ck.score, 2),
            -abs(ck.global_system_index - c_end.global_system_index),
        ),
        reverse=True,
    )
    alt = search_pool[0]
    m_lbl = mvt_label_map.get(alt.movement_index, str(alt.movement_index))
    sys_offset = alt.global_system_index - c_end.global_system_index

    # Check direct single-page span from c_start to alt (when alt follows c_start)
    direct_lines = 0
    direct_scale_pct = 0.0
    direct_fits = False
    direct_note = ""
    if alt.index > i_start:
        dir_slices = _slice_system_span(all_systems, c_start, alt)
        direct_lines = len(dir_slices)
        if dir_slices:
            fits_d, sc_d, _ = compute_page_fit(dir_slices, page_h, cfg, title_height_px=0.0)
            direct_fits = bool(fits_d)
            direct_scale_pct = round(sc_d * 100.0, 1)
            if direct_lines < cfg.min_lines_without_scaling:
                direct_note = f"direct page would have only {direct_lines} lines (< {cfg.min_lines_without_scaling}-line hard min)"
            elif not fits_d:
                direct_note = f"direct page needs {direct_lines} lines (~{direct_scale_pct:.1f}% < {int(round(cfg.min_scale * 100))}% scale floor)"
            elif sc_d < 1.0 - 1e-6:
                direct_note = f"direct page fits at {direct_lines} lines ({direct_scale_pct:.1f}% scale)"
            else:
                direct_note = f"direct page fits at {direct_lines} lines (100% scale)"
        else:
            direct_note = "direct page slice is empty"
    else:
        direct_note = f"lies {-sys_offset} lines earlier on previous page"

    # Evaluate exact whole-part DP outcome under strict auto rules first (replacing c_end with alt)
    replaced_cut = (c_end.movement_index, c_end.cut_after_bar)
    if fixes is not None:
        forced_fixes = ResolvedFixes(
            source_name=fixes.source_name,
            applied_lines=fixes.applied_lines,
            forced_cuts=set(fixes.forced_cuts) | {(alt.movement_index, alt.cut_after_bar)},
            forbidden_cuts=set(fixes.forbidden_cuts) | {replaced_cut},
            locked_pages=fixes.locked_pages,
            ok_to_shrink_pages=set(fixes.ok_to_shrink_pages),
            no_shrink=fixes.no_shrink,
            tempo_overrides=dict(fixes.tempo_overrides),
            forced_reasons=dict(fixes.forced_reasons),
        )
    else:
        forced_fixes = ResolvedFixes(
            source_name="alternative_eval",
            applied_lines=[],
            forced_cuts={(alt.movement_index, alt.cut_after_bar)},
            forbidden_cuts={replaced_cut},
            locked_pages=[],
            ok_to_shrink_pages=set(),
            no_shrink=False,
        )

    alt_dp = _run_dp_pass(
        all_systems,
        candidates,
        page_h,
        cfg,
        strict_100=False,
        fixes=forced_fixes,
        bypass_penalties_for_forced=False,
        compress=compress,
    )
    reasons_lost: list[str] = []
    if no_higher_grade:
        reasons_lost.append(
            f"no higher-grade turn exists within +/- {window} lines ({alt.turn_grade} vs {c_end.turn_grade})"
        )
    if direct_note:
        reasons_lost.append(direct_note)

    if alt_dp is not None:
        alt_path, alt_scales, _, alt_total_score, _ = alt_dp
        alt_pages = len(alt_path) - 1
        alt_bad_count = sum(
            1
            for k_idx in alt_path[1:-1]
            if candidates[k_idx].grade_rank == 0 and not candidates[k_idx].is_movement_end
        )
        alt_shrunk = sum(1 for k_idx in alt_path[1:] if alt_scales.get(k_idx, 1.0) < 1.0 - 1e-6)
        delta_score = alt_total_score - chosen_total_score
        detail_bits: list[str] = []
        if alt_pages != chosen_pages:
            detail_bits.append(f"{alt_pages} pages vs {chosen_pages}")
        if alt_bad_count > chosen_bad_count:
            detail_bits.append(f"{alt_bad_count} bad turns vs {chosen_bad_count}")
        if alt_shrunk > 0:
            detail_bits.append(f"{alt_shrunk} shrunk page(s)")
        extra = f" ({', '.join(detail_bits)})" if detail_bits else ""
        reasons_lost.append(
            f"whole-part DP totals {alt_total_score:.0f} vs {chosen_total_score:.0f} ({delta_score:+.0f}){extra}"
        )
    else:
        forced_dp = _run_dp_pass(
            all_systems,
            candidates,
            page_h,
            cfg,
            strict_100=False,
            fixes=forced_fixes,
            bypass_penalties_for_forced=True,
            compress=compress,
        )
        if forced_dp is None:
            reasons_lost.append(
                "infeasible in whole-part DP (violates >=4-line minimum or >=90% scale floor)"
            )
        else:
            f_path, f_scales, _, f_score, _ = forced_dp
            f_pages = len(f_path) - 1
            f_shrunk = sum(1 for k_idx in f_path[1:] if f_scales.get(k_idx, 1.0) < 1.0 - 1e-6)
            reasons_lost.append(
                f"blocked by auto half-empty/shrink guard (only reachable via forced fix: "
                f"{f_pages} pages vs {chosen_pages}, {f_shrunk} shrunk, score {f_score:.0f} vs {chosen_total_score:.0f})"
            )

    return {
        "movement_index": alt.movement_index,
        "movement_label": m_lbl,
        "orig_page": alt.orig_page,
        "orig_system": alt.orig_system,
        "cut_after_bar": alt.cut_after_bar,
        "mid_line": bool(alt.mid_line),
        "sys_offset_lines": int(sys_offset),
        "silence_seconds": round(float(alt.silence_seconds), 2),
        "combined_rest_beats": round(float(alt.combined_rest_beats), 2),
        "turn_grade": alt.turn_grade,
        "score": round(float(alt.score), 2),
        "reason": alt.reason,
        "direct_lines": int(direct_lines),
        "direct_scale_pct": float(direct_scale_pct),
        "direct_fits": bool(direct_fits),
        "why_lost": "; ".join(reasons_lost),
        "fix_directive": f"page starts at {page_start_for_cut(movements, alt.movement_index, alt.cut_after_bar)[2]}",
    }


def _filter_uncuttable_midline_candidates(
    candidates: list[TurnCandidate],
    all_systems: list[System],
    pages: list[PageImage],
    required_cuts: set[tuple[int, int]] | None,
    *,
    ownership_by_page: dict[int, object] | None = None,
    uncuttable_cache: set[tuple[int, int]] | None = None,
) -> list[TurnCandidate]:
    """Drop non-required mid-line cuts where owned ink crosses the barline past `1.6 s`
    so `layout.compose_output_pdf` will never slice a symbol on the right crop edge."""
    req = required_cuts or set()
    if uncuttable_cache is not None:
        kept = [
            c
            for c in candidates
            if (
                not c.mid_line
                or c.is_piece_end
                or c.is_movement_end
                or (c.movement_index, c.cut_after_bar) in req
                or (c.movement_index, c.cut_after_bar) not in uncuttable_cache
            )
        ]
        for new_idx, c in enumerate(kept):
            c.index = new_idx
        return kept

    page_map = {p.page_number: p for p in pages}
    sys_by_idx = {s.global_index: s for s in all_systems}
    sys_by_page: dict[int, list[System]] = {}
    for s in all_systems:
        sys_by_page.setdefault(s.orig_page, []).append(s)

    from pageturner.ownership import compute_page_staff_ownership

    own_cache: dict[int, tuple] = {}
    if ownership_by_page:
        for pg_no, own_obj in ownership_by_page.items():
            psys = sorted(sys_by_page.get(pg_no, []), key=lambda x: x.orig_system)
            idx_map = {ss.global_index: k for k, ss in enumerate(psys)}
            own_cache[pg_no] = (own_obj.owner_map, idx_map)
    kept: list[TurnCandidate] = []
    for c in candidates:
        if (
            not c.mid_line
            or c.is_piece_end
            or c.is_movement_end
            or (c.movement_index, c.cut_after_bar) in req
        ):
            kept.append(c)
            continue
        pg = page_map.get(c.orig_page)
        sys_obj = sys_by_idx.get(c.global_system_index)
        if pg is None or sys_obj is None:
            kept.append(c)
            continue
        s = float(sys_obj.staff_space)
        ya = max(0, int(round(sys_obj.crop_y0)))
        yb = min(pg.height, int(round(sys_obj.crop_y1)))
        if yb <= ya + 2:
            kept.append(c)
            continue
        right_edge = c.x_right if c.x_right > 0.0 else c.x
        base_xb = min(pg.width, int(np.ceil(right_edge)) + 1)
        line_band = max(2, int(round(0.28 * s)))
        x_mid_s = 0.5 * (sys_obj.staff_x0 + sys_obj.staff_x1)
        slope = float(sys_obj.staff_slope)

        def _allowed_col(abs_x: int) -> tuple[np.ndarray, list[float]]:
            dx = abs_x - x_mid_s
            local_lys = [ly + slope * dx - ya for ly in sys_obj.line_ys]
            allowed = np.zeros(yb - ya, dtype=bool)
            for ly_rel in local_lys:
                r0 = max(0, int(np.floor(ly_rel)) - line_band)
                r1 = min(yb - ya, int(np.ceil(ly_rel)) + line_band + 1)
                allowed[r0:r1] = True
            return allowed, local_lys

        # Fast check: if base_xb - 1 already has no non-staff dark ink, it's definitely clean
        if base_xb >= pg.width:
            kept.append(c)
            continue
        allowed0, _ = _allowed_col(base_xb - 1)
        if not ((pg.gray[ya:yb, base_xb - 1] < 200) & (~allowed0)).any():
            kept.append(c)
            continue

        if c.orig_page not in own_cache:
            psys = sorted(sys_by_page.get(c.orig_page, []), key=lambda x: x.orig_system)
            own = compute_page_staff_ownership(pg, psys)
            idx_map = {ss.global_index: k for k, ss in enumerate(psys)}
            own_cache[c.orig_page] = (own.owner_map, idx_map)
        own_map, idx_map = own_cache[c.orig_page]
        local_k = idx_map.get(sys_obj.global_index, -1)
        if local_k < 0:
            kept.append(c)
            continue

        xb = base_xb
        for _ in range(4):
            if xb >= pg.width:
                break
            allowed, local_lys = _allowed_col(xb - 1)
            r_c0 = max(0, int(np.floor(local_lys[0])))
            r_c1 = min(yb - ya, int(np.ceil(local_lys[4])) + 1)
            col_dark = pg.gray[ya:yb, xb - 1] < 200
            if r_c1 > r_c0 and (col_dark[r_c0:r_c1] & (~allowed[r_c0:r_c1])).any():
                xb += 1
            else:
                break
        max_r_ext = min(pg.width, base_xb + max(4, int(round(1.6 * s))))
        clean_found = False
        while xb <= max_r_ext:
            if xb >= pg.width:
                clean_found = True
                break
            allowed, _ = _allowed_col(xb - 1)
            col_dark = (pg.gray[ya:yb, xb - 1] < 200) & (~allowed) & (own_map[ya:yb, xb - 1] == local_k)
            if not col_dark.any():
                clean_found = True
                break
            xb += 1
        if clean_found:
            kept.append(c)
    for new_idx, c in enumerate(kept):
        c.index = new_idx
    return kept


def _plan_auto_segment(
    all_systems: list[System],
    sub_systems: list[System],
    movements: list[Movement],
    page_h: float,
    cfg: Config,
    fixes: ResolvedFixes | None = None,
    dp_diagnostics_out: dict[str, int] | None = None,
    pages: list[PageImage] | None = None,
    compression_fallbacks_out: list[dict] | None = None,
    *,
    ownership_by_page: dict[int, object] | None = None,
    uncuttable_cache: set[tuple[int, int]] | None = None,
    compress_model_cache: CompressModel | None = None,
    skip_compression_fallbacks: bool = False,
) -> list[PagePlan]:
    """Plan pages for `sub_systems`, strongly preferring 100%-scale solutions."""
    if not sub_systems:
        return []
    req_cuts = fixes.forced_cuts if fixes is not None else None
    candidates = build_turn_candidates(sub_systems, movements, cfg, required_cuts=req_cuts)
    if pages is not None:
        candidates = _filter_uncuttable_midline_candidates(
            candidates,
            all_systems,
            pages,
            req_cuts,
            ownership_by_page=ownership_by_page,
            uncuttable_cache=uncuttable_cache,
        )
    if len(candidates) < 2:
        return []

    # Unified whole-part DP over all candidates (prefers 100% scale, unlocks scaling when needed)
    dp_res = _run_dp_pass(
        all_systems, candidates, page_h, cfg, strict_100=False, fixes=fixes
    )
    if dp_res is None:
        min_req = cfg.min_lines_without_scaling
        if fixes is not None and not fixes.no_shrink:
            raise FixesError(
                f"Unable to find a valid page-turn layout satisfying fixes in {fixes.source_name} "
                f"(min_lines={min_req}, min_scale={cfg.min_scale:.2f})."
            )
        raise MinimumLinesPerPageError(
            f"Cannot lay out score without creating a page with fewer than {min_req} lines "
            f"(min_scale={cfg.min_scale:.2f}"
            + (", no_shrink=True" if fixes is not None and fixes.no_shrink else "")
            + ")."
        )

    # Second pass: may compress a page (ink-outline stacking, then uniform scale) to reach a
    # real-rest turn. Used only when its turns are better than the normal-layout plan's.
    compressed_at: dict[int, CompressFit] = {}
    compress_model: CompressModel | None = None
    full_model: CompressModel | None = None
    if pages is not None and not (fixes is not None and fixes.no_shrink):
        if compress_model_cache is not None:
            compress_model = compress_model_cache
        else:
            bn = measure_bar_number_style(all_systems, pages=pages)
            compress_model = CompressModel(
                pages, all_systems, page_h, cfg, bar_number_box=(bn.dx_s, bn.dy_above_y0_s, bn.font_height_s)
            )
        full_model = compress_model
        comp_out: dict[int, CompressFit] = {}
        dp_b = _run_dp_pass(
            all_systems,
            candidates,
            page_h,
            cfg,
            strict_100=False,
            fixes=fixes,
            compress=compress_model,
            compressed_out=comp_out,
        )
        if dp_b is not None and comp_out and _turns_better(candidates, dp_b[0], dp_res[0]):
            dp_res = dp_b
            compressed_at = comp_out
        else:
            compress_model = None

    path, best_scale_at, best_gap_at, chosen_total_score, dp_stats = dp_res
    if (
        not skip_compression_fallbacks
        and compression_fallbacks_out is not None
        and full_model is not None
    ):
        # What did the limits cost? Plan again with the scale limit lowered a little: a rest turn
        # that plan would use, next to a page needing more than the limits, is a reported fallback.
        relaxed_out: dict[int, CompressFit] = {}
        dp_c = _run_dp_pass(
            all_systems,
            candidates,
            page_h,
            cfg,
            strict_100=False,
            fixes=fixes,
            compress=full_model.with_min_scale(max(0.5, cfg.min_scale - cfg.compress_report_scale_margin)),
            compressed_out=relaxed_out,
        )
        if dp_c is not None and _turns_better(candidates, dp_c[0], path):
            compression_fallbacks_out.extend(
                _compression_fallbacks(candidates, path, dp_c[0], relaxed_out, movements, cfg)
            )
    if dp_diagnostics_out is not None:
        for k_s, v_s in dp_stats.items():
            dp_diagnostics_out[k_s] = dp_diagnostics_out.get(k_s, 0) + int(v_s)

    chosen_turn_indices = set(path[1:-1])
    chosen_pages = len(path) - 1
    chosen_bad_count = sum(
        1
        for k_idx in path[1:-1]
        if candidates[k_idx].grade_rank == 0 and not candidates[k_idx].is_movement_end
    )

    forced_cuts_set = fixes.forced_cuts if fixes is not None else set()
    plans: list[PagePlan] = []
    for p_idx in range(len(path) - 1):
        i_start = path[p_idx]
        i_end = path[p_idx + 1]
        ci = candidates[i_start]
        cj = candidates[i_end]
        slices = _slice_system_span(all_systems, ci, cj)
        scale_val = round(best_scale_at[i_end], 4)
        out_p_no = p_idx + 1
        cf_page = compressed_at.get(i_end)
        end_is_forced = (not cj.is_piece_end) and ((cj.movement_index, cj.cut_after_bar) in forced_cuts_set)
        start_is_auto_interior = (
            i_start > 0
            and ((ci.movement_index, ci.cut_after_bar) not in forced_cuts_set)
        )
        is_overflow_split = False
        if end_is_forced and start_is_auto_interior and p_idx > 0:
            # Find previous forced anchor (or piece start 0) and see if direct span exceeded manual_min_scale
            anchor_idx = 0
            for prev_k in range(p_idx - 1, -1, -1):
                c_anc = candidates[path[prev_k]]
                if path[prev_k] == 0 or (c_anc.movement_index, c_anc.cut_after_bar) in forced_cuts_set:
                    anchor_idx = path[prev_k]
                    break
            direct_slices = _slice_system_span(all_systems, candidates[anchor_idx], cj)
            if direct_slices:
                fit_d, sc_d, _ = compute_page_fit(direct_slices, page_h, cfg, title_height_px=0.0)
                if not fit_d and sc_d < cfg.manual_min_scale - 1e-6:
                    is_overflow_split = True
        allow_below = bool(scale_val < cfg.min_scale - 1e-6 and (end_is_forced or is_overflow_split))
        if cf_page is not None:
            reason_str = ""
        elif scale_val < 1.0 - 1e-6 and fixes is not None and out_p_no in fixes.ok_to_shrink_pages:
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
        best_win_alt: dict | None = None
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
            if cj.grade_rank <= 1 and not cj.is_movement_end:
                best_win_alt = _analyze_poor_or_bad_alternative(
                    all_systems,
                    candidates,
                    movements,
                    i_start,
                    i_end,
                    chosen_turn_indices,
                    chosen_pages,
                    chosen_total_score,
                    chosen_bad_count,
                    page_h,
                    cfg,
                    fixes,
                    compress=compress_model,
                )
        comp_note = ""
        if cf_page is not None:
            served: list[str] = []
            if i_start > 0 and not ci.is_piece_end:
                served.append(f"the turn before it (after bar {ci.cut_after_bar}, {ci.turn_grade})")
            if not cj.is_piece_end and not cj.is_movement_end:
                served.append(f"its own turn (after bar {cj.cut_after_bar}, {cj.turn_grade})")
            comp_note = (
                f"{len(slices)} lines do not fit at normal layout; compressed to keep "
                + " and ".join(served or ["a rest turn"])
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
                best_window_alternative=best_win_alt,
                compressed=cf_page is not None,
                compress_gap_frac=round(cf_page.gap_frac, 4) if cf_page is not None else 1.0,
                compression_note=comp_note,
                allow_below_min_scale=allow_below,
                overflow_split=is_overflow_split,
            )
        )
    return plans


def _turn_quality(candidates: list[TurnCandidate], path: list[int]) -> tuple[int, float]:
    """(turns without a real rest, summed turn score) of a planned path."""
    turns = [candidates[k] for k in path[1:-1]]
    bad = sum(1 for c in turns if c.grade_rank == 0 and not c.is_movement_end)
    return bad, float(sum(c.score for c in turns))


def _turns_better(candidates: list[TurnCandidate], path_b: list[int], path_a: list[int]) -> bool:
    """True when plan B has fewer no-rest turns, or as many with fewer pages at >= mean score (or higher sum on equal pages)."""
    if path_b == path_a:
        return False
    bad_b, sum_b = _turn_quality(candidates, path_b)
    bad_a, sum_a = _turn_quality(candidates, path_a)
    if bad_b != bad_a:
        return bad_b < bad_a
    if len(path_b) < len(path_a):
        mean_b = sum_b / float(max(1, len(path_b) - 2))
        mean_a = sum_a / float(max(1, len(path_a) - 2))
        return mean_b >= mean_a - 1e-6
    if len(path_b) == len(path_a):
        return sum_b > sum_a + 1e-6
    return False


def _compression_fallbacks(
    candidates: list[TurnCandidate],
    path: list[int],
    relaxed_path: list[int],
    relaxed_compressed: dict[int, CompressFit],
    movements: list[Movement],
    cfg: Config,
) -> list[dict]:
    """Pages the plan would compress beyond the scale limit, and what the limit cost there.

    `relaxed_path` was planned with a lower scale limit. For each of its pages that needs more
    than the real limits: the rest turns it keeps that the real plan does not use, and the real
    plan's turns inside that page (extra or replacement turns, usually worse).
    """
    on_path = set(path)
    relaxed_set = set(relaxed_path)
    mvt_label = {m.index: m.label for m in movements}

    def _name(c: TurnCandidate) -> str:
        return f"{mvt_label.get(c.movement_index, str(c.movement_index))}:{c.cut_after_bar}"

    out: list[dict] = []
    for a, b in zip(relaxed_path, relaxed_path[1:]):
        cf = relaxed_compressed.get(b)
        if cf is None or cf.scale >= cfg.min_scale - 1e-6:
            continue
        lost = [
            candidates[k]
            for k in (a, b)
            if k != 0
            and k not in on_path
            and not candidates[k].is_piece_end
            and (candidates[k].is_movement_end or (
                candidates[k].grade_rank >= 1
                and candidates[k].combined_rest_beats >= cfg.min_acceptable_rest_beats
            ))
        ]
        used = [candidates[k] for k in path[1:-1] if a < k < b and k not in relaxed_set]
        if not lost and not used:
            continue
        ca, cb = candidates[a], candidates[b]
        if a == 0:
            span = f"the opening {cf.n_lines}-line page"
        elif cb.is_piece_end:
            span = f"the {cf.n_lines}-line last page after {_name(ca)}"
        else:
            span = f"the {cf.n_lines}-line page from after {_name(ca)} to {_name(cb)}"
        parts = [
            f"{span} would need {cf.scale * 100:.1f}% scale with gaps at {cf.gap_frac * 100:.0f}% "
            f"(limits {cfg.min_scale * 100:.0f}% / {cfg.compress_min_gap_frac * 100:.0f}%)"
        ]
        if lost:
            parts.append(
                "rest turn "
                + ", ".join(f"after {_name(c)} ({c.turn_grade}, ~{c.silence_seconds:.1f}s)" for c in lost)
                + " not used"
            )
        if used:
            parts.append(
                "turned after "
                + ", ".join(f"{_name(c)} ({c.turn_grade})" for c in used)
                + (" instead" if lost else " as well")
            )
        out.append(
            {
                "page_after_turn": _name(ca) if a != 0 else None,
                "page_ends_at": None if cb.is_piece_end else _name(cb),
                "lines": cf.n_lines,
                "needed_scale": round(cf.scale, 4),
                "needed_gap_frac": round(cf.gap_frac, 4),
                "lost_rest_turns": [_name(c) for c in lost],
                "turns_used_instead": [{"turn": _name(c), "grade": c.turn_grade} for c in used],
                "note": "; ".join(parts),
            }
        )
    return out


def plan_pages(
    pages: list[PageImage],
    systems: list[System],
    movements: list[Movement],
    cfg: Config = Config(),
    fixes: ResolvedFixes | None = None,
    dp_diagnostics_out: dict[str, int] | None = None,
    compression_fallbacks_out: list[dict] | None = None,
    *,
    ownership_by_page: dict[int, object] | None = None,
    uncuttable_cache: set[tuple[int, int]] | None = None,
    compress_model: CompressModel | None = None,
    skip_compression_fallbacks: bool = False,
) -> list[PagePlan]:
    """Run deterministic DP over turn candidates to produce optimal output pages."""
    if not systems:
        return []

    music_pages = [p for p in pages if not p.is_title_page]
    ref_page = music_pages[0] if music_pages else pages[0]
    page_h = float(ref_page.height)
    return _plan_auto_segment(
        systems,
        systems,
        movements,
        page_h,
        cfg,
        fixes=fixes,
        dp_diagnostics_out=dp_diagnostics_out,
        pages=pages,
        compression_fallbacks_out=compression_fallbacks_out,
        ownership_by_page=ownership_by_page,
        uncuttable_cache=uncuttable_cache,
        compress_model_cache=compress_model,
        skip_compression_fallbacks=skip_compression_fallbacks,
    )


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
        silence_seconds=float(end_m.trailing_rest_beats) * 60.0 / max(20.0, float(getattr(end_m, "tempo_bpm", 100.0))),
        turn_grade="excellent",
        grade_rank=4,
        tempo_bpm=float(getattr(end_m, "tempo_bpm", 100.0)),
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
                bl_matched = (
                    matched_bl is not None and abs(matched_bl.x - m.right_barline_x) <= 0.8 * sys.staff_space
                )
                bl_kind = matched_bl.kind if bl_matched else "single"
                bl_end_part = float(matched_bl.end_part_x_right) if bl_matched else 0.0
                bl_start_part = float(matched_bl.start_part_x_left) if bl_matched else 0.0
                return TurnCandidate(
                    index=max(1, target_cut_bar),
                    orig_page=sys.orig_page,
                    orig_system=sys.orig_system,
                    global_system_index=sys.global_index,
                    x=float(m.right_barline_x),
                    x_left=bl_xl,
                    x_right=bl_xr,
                    barline_kind=bl_kind,
                    end_part_x_right=bl_end_part,
                    start_part_x_left=bl_start_part,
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
    dp_diagnostics_out: dict[str, int] | None = None,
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
            orig_page_counts: dict[int, int] = {}
            for _sy in systems:
                if _sy.measures:
                    orig_page_counts[_sy.orig_page] = orig_page_counts.get(_sy.orig_page, 0) + 1
            for next_c in cut_cands + [end_c]:
                slices = _slice_system_span(systems, prev_c, next_c)
                if not slices:
                    raise ManualTurnError(
                        f"Empty page slice encountered in Movement {m.label} at cut {next_c.cut_after_bar}."
                    )
                fits, scale, gap_px = compute_page_fit(
                    slices, page_h, cfg, title_height_px=0.0, all_orig_page_counts=orig_page_counts
                )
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
                        silence_seconds=scored_c.silence_seconds,
                        turn_grade=scored_c.turn_grade,
                        grade_rank=scored_c.grade_rank,
                        tempo_bpm=scored_c.tempo_bpm,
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
            seg_plans = _plan_auto_segment(
                systems,
                sub_syss,
                movements,
                page_h,
                cfg,
                dp_diagnostics_out=dp_diagnostics_out,
            )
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


def verify_min_lines_per_page(
    page_plans: list[PagePlan],
    systems: list[System],
    cfg: Config = Config(),
    *,
    allow_explicit_short_pages: bool = False,
) -> None:
    """Enforce the hard minimum of `cfg.min_lines_without_scaling` (4) lines per output page."""
    if not page_plans or allow_explicit_short_pages:
        return
    min_req = cfg.min_lines_without_scaling
    # Only a tiny complete piece whose entire score has < min_req systems fits cleanly on 1 page
    if len(page_plans) == 1 and len(systems) < min_req:
        return
    bad_pages = [
        (p.output_page, len(p.lines))
        for p in page_plans
        if len(p.lines) < min_req
    ]
    if bad_pages:
        desc = ", ".join(f"page {p_no} ({n} lines)" for p_no, n in bad_pages)
        raise MinimumLinesPerPageError(
            f"Hard minimum-lines check failed: {desc} has fewer than {min_req} lines."
        )


def verify_turns_inside_silence(
    page_plans: list[PagePlan],
    systems: list[System],
    movements: list[Movement],
    *,
    allow_explicit_cuts: set[tuple[int, int]] | None = None,
) -> None:
    """Fail if any auto page turn places a bar starting with a played note then rests at the top of the next page."""
    if len(page_plans) <= 1:
        return

    explicit = allow_explicit_cuts or set()
    mvt_label_map = {m.index: m.label for m in movements}
    measure_by_mvt_start: dict[tuple[int, int], Measure] = {}
    for sys in systems:
        for m in sys.measures:
            measure_by_mvt_start[(sys.movement_index, m.bar_start)] = m

    violations: list[str] = []
    for idx in range(1, len(page_plans)):
        prev_turn = page_plans[idx - 1].turn_after
        cur_plan = page_plans[idx]
        if prev_turn is None or not cur_plan.lines:
            continue
        first_ln = cur_plan.lines[0]
        if prev_turn.is_movement_end or first_ln.movement_index != prev_turn.movement_index:
            continue
        if (prev_turn.movement_index, prev_turn.cut_after_bar) in explicit:
            continue
        first_m = measure_by_mvt_start.get((first_ln.movement_index, first_ln.bar_start))
        if first_m is not None and starts_with_played_note_then_rests(first_m):
            m_lbl = mvt_label_map.get(first_ln.movement_index, str(first_ln.movement_index))
            violations.append(
                f"output p.{cur_plan.output_page} starts at Mvt {m_lbl} bar {first_m.bar_start} "
                f"(played note followed by {first_m.trailing_rest_beats:.1f}b/{first_m.beats_per_bar:.1f}b rests)"
            )

    if violations:
        raise TurnPlacementError(
            "Cut-inside-silence check failed ("
            + "; ".join(violations)
            + "); place the turn after that played note inside the silence."
        )
