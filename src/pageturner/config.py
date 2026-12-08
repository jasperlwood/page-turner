"""Centralized configuration for Page Turner.

Every size threshold is expressed in staff-space units (s) or page fractions
so the pipeline adapts cleanly from 72 dpi scans to 300-400 dpi rescans.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Config:
    """Tunable parameters for detection, scoring, planning, and layout."""

    # Input / output resolution
    dpi: str | int = "auto"
    vector_default_dpi: int = 300
    min_scale: float = 0.90
    alignment_tolerance_inches: float = 0.01  # 3 px @ 300 dpi, ~0.72 px @ 72 dpi
    default_private_dir: str = "/home/antigravity/upload"

    # Page layout margins & spacing (in page fractions or staff spaces s)
    top_margin_frac: float = 0.055
    bottom_margin_frac: float = 0.055
    left_margin_frac: float = 0.065
    right_margin_frac: float = 0.055
    title_block_max_frac: float = 0.20
    title_to_music_gap_s: float = 1.8
    min_system_gap_s: float = 1.1
    system_crop_above_s: float = 4.2
    system_crop_below_s: float = 3.8

    # Staff line & system detection
    staff_line_min_span_frac: float = 0.20
    staff_space_min_frac_h: float = 0.0025
    staff_space_max_frac_h: float = 0.025
    staff_line_uniformity_tol: float = 0.25
    staff_strip_count: int = 6

    # Barline detection (in staff spaces s)
    barline_min_span_ratio: float = 0.85
    barline_cluster_dist_s: float = 0.85
    barline_final_thickness_ratio: float = 2.0
    barline_stem_notehead_radius_s: float = 0.75
    barline_stem_overhang_tol_s: float = 0.85
    barline_min_gap_from_header_s: float = 2.2

    # Symbol & rest detection (in staff spaces s)
    multibar_bar_min_width_s: float = 1.15
    multibar_bar_min_height_s: float = 0.40
    multibar_bar_max_height_s: float = 1.25
    whole_half_rest_min_width_s: float = 0.65
    whole_half_rest_max_width_s: float = 1.45
    whole_half_rest_min_height_s: float = 0.30
    whole_half_rest_max_height_s: float = 0.75
    ncc_digit_min_score: float = 0.48
    ncc_clef_min_score: float = 0.42
    ncc_rest_min_score: float = 0.50
    ncc_fermata_min_score: float = 0.52
    busy_beam_density_threshold: float = 0.28

    # Continuation header splicing (in staff spaces s)
    continuation_gap_after_key_s: float = 0.65
    continuation_bar_num_offset_above_s: float = 1.25
    continuation_bar_num_height_s: float = 1.45

    # Turn candidate scoring weights
    score_movement_end: float = 115.0
    score_multibar_rest_base: float = 90.0
    score_multibar_rest_per_bar: float = 4.0
    score_whole_rest: float = 75.0
    score_cue_rest: float = 80.0
    score_held_note_fermata: float = 60.0
    score_held_note: float = 14.0
    score_partial_rest: float = 24.0
    score_original_good_turn_bonus: float = 14.0
    penalty_mid_line_cut: float = -16.0
    penalty_running_passage: float = -180.0
    penalty_pickup_last_beat: float = -140.0
    penalty_slur_crossing_turn: float = -180.0
    min_acceptable_rest_beats: float = 2.0
    hard_turn_rest_threshold: float = 1.5
    penalty_inside_repeat: float = -85.0
    penalty_short_page_per_line: float = -26.0
    penalty_sub4_page: float = -1000.0
    penalty_scaled_page_base: float = -290.0
    penalty_scale_below_one: float = -200.0
    penalty_page_count: float = -390.0
    min_lines_without_scaling: int = 4
    min_lines_normal_page: int = 8
    target_lines_per_page: int = 11
    min_half_line_width_frac: float = 0.14
    min_remainder_width_frac: float = 0.14

    # Reference / diagnostics
    known_clef_names: tuple[str, ...] = field(
        default=("treble", "alto", "bass")
    )
