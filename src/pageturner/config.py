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

    # Page compression to reach a better turn (general rules; see DECISIONS 2026-12-13).
    # A page that does not fit at normal layout may be stacked by its lines' ink outlines
    # instead of their crop boxes: first the clearance between the nearest markings of
    # neighbouring lines is reduced (normal_system_gap_s down to compress_min_gap_frac of it),
    # then, only if still needed, the whole page is scaled uniformly down to min_scale.
    normal_system_gap_s: float = 2.4
    compress_min_gap_frac: float = 0.40
    compress_ink_threshold: int = 250  # pixels darker than this are ink (and opaque when stacked)
    compress_ink_hpad_s: float = 0.5  # markings of neighbouring lines keep this sideways margin too
    penalty_compressed_page: float = -600.0
    penalty_compressed_final_page: float = -500.0  # cheaper on a movement's / the piece's last page
    penalty_compress_gap_full: float = -100.0  # at the minimum gap (linear in the gap reduction)
    penalty_compress_scale_full: float = -200.0  # at min_scale (linear in the scale reduction)
    compress_report_scale_margin: float = 0.10  # report rest turns lost to the limit by up to this much scale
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
    # An H-bar with no readable number must be clearly wider than a whole rest (<= 1.45 s)
    hbar_unread_min_width_s: float = 2.0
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

    # =========================================================================
    # Turn-Choice Weights & Fullness Table (all general; no part-specific rules)
    # -------------------------------------------------------------------------
    # Category              | Parameter                           | Default
    # ----------------------|-------------------------------------|----------
    # Seconds-based grading | default_tempo_bpm (quarter)         |   100.0
    #   (5-tier thresholds: | poor_turn_min_seconds               |     1.0
    #    <1 bad, 1-<2 poor, | ok_turn_min_seconds                 |     2.0
    #    2-<3 ok, 3-<5 good,| good_turn_min_seconds               |     3.0
    #    >=5 excellent)     | excellent_turn_min_seconds          |     5.0
    #                       | score_grade_bad_partial_max         |   +25.0
    #                       | score_grade_poor_fast_bar_base      |  +150.0
    #                       | score_grade_poor_base               |  +200.0
    #                       | score_grade_poor_top                |  +300.0
    #                       | score_grade_ok_base                 |  +340.0
    #                       | score_grade_ok_top                  |  +440.0
    #                       | score_grade_good_base               |  +480.0
    #                       | score_grade_good_top                |  +620.0
    #                       | score_grade_excellent_base          |  +740.0
    #                       | score_grade_excellent_per_sec       |   +12.0
    #                       | score_grade_excellent_max           |  +880.0
    #                       | score_full_bar_rest_bonus           |   +45.0
    #                       | fast_tempo_short_rest_factor        |     0.5
    #                       | excellent_rest_beats_threshold      |     3.5
    #                       | min_acceptable_rest_beats           |     2.0
    #                       | hard_turn_rest_threshold            |     1.5
    # Section & musical     | score_movement_end                  |  +380.0
    #                       | score_section_end_with_rest (>=1.5) |   +95.0
    #                       | score_section_end_partial_rest      |   +35.0
    #                       | score_section_end_no_rest (tie)     |   +15.0
    #                       | score_held_note_fermata             |  +120.0
    #                       | score_held_note                     |   +20.0
    #                       | score_original_good_turn_bonus      |   +80.0
    # Turn hazards          | penalty_bad_turn (<1.8s / hazard)   |  -820.0
    #                       | penalty_slur_crossing_turn          |  -220.0
    #                       | penalty_pickup_last_beat            |  -160.0
    #                       | penalty_running_passage             |  -180.0
    #                       | penalty_inside_repeat               |   -85.0
    #                       | penalty_single_bar_orphan_line      |  -120.0
    #                       | penalty_mid_line_cut                |   -16.0
    # Fullness & DP layout  | penalty_page_count                  |  -960.0
    #   (hard >=4 lines/pg; | full_page_slack_lines               |     2
    #    half-empty <=0.62  | half_empty_max_frac                 |    0.62
    #    & shrink <100%     | empty_line_penalties (0..7 empty)   | 0,-8,-22,-45,-80,-125,-180,-245
    #    both require >=+1  | penalty_short_page_7..4_lines       | -18/-48/-115/-260
    #    grade gain & no    | penalty_stub_before_section_end_1/2 | -280/-140
    #    full-page "good"   | penalty_scaled_page_base            |   -95.0
    #    turn; floor=90%)   | penalty_scale_below_one             |  -600.0
    # =========================================================================
    default_tempo_bpm: float = 100.0
    poor_turn_min_seconds: float = 1.0
    ok_turn_min_seconds: float = 2.0
    good_turn_min_seconds: float = 3.0
    excellent_turn_min_seconds: float = 5.0
    score_grade_bad_partial_max: float = 25.0
    score_grade_poor_fast_bar_base: float = 150.0
    score_grade_poor_base: float = 200.0
    score_grade_poor_top: float = 300.0
    score_grade_ok_base: float = 340.0
    score_grade_ok_top: float = 440.0
    score_grade_good_base: float = 480.0
    score_grade_good_top: float = 620.0
    score_grade_excellent_base: float = 740.0
    score_grade_excellent_per_sec: float = 12.0
    score_grade_excellent_max: float = 880.0
    full_page_slack_lines: int = 2
    half_empty_max_frac: float = 0.62
    empty_line_penalties: tuple[float, ...] = (0.0, -8.0, -22.0, -45.0, -80.0, -125.0, -180.0, -245.0)

    score_rest_1_beat: float = 20.0
    score_rest_1_5_beats: float = 55.0
    score_rest_2_beats_base: float = 160.0
    score_rest_2_beats_per_beat: float = 60.0
    score_rest_whole_bar: float = 360.0
    score_full_bar_rest_bonus: float = 45.0
    score_rest_2_bars: float = 480.0
    score_rest_3_bars: float = 560.0
    score_rest_4plus_bars_base: float = 620.0
    score_rest_4plus_bars_per_bar: float = 15.0
    fast_tempo_short_rest_factor: float = 0.5
    excellent_rest_beats_threshold: float = 3.5
    min_acceptable_rest_beats: float = 2.0
    hard_turn_rest_threshold: float = 1.5

    score_movement_end: float = 380.0
    score_section_end_with_rest: float = 95.0
    score_section_end_partial_rest: float = 35.0
    score_section_end_no_rest: float = 15.0
    score_held_note_fermata: float = 120.0
    score_held_note: float = 20.0
    score_original_good_turn_bonus: float = 80.0

    penalty_bad_turn: float = -820.0
    penalty_slur_crossing_turn: float = -220.0
    penalty_pickup_last_beat: float = -160.0
    penalty_running_passage: float = -180.0
    penalty_inside_repeat: float = -85.0
    penalty_single_bar_orphan_line: float = -120.0
    penalty_mid_line_short_fragment: float = -260.0
    penalty_mid_line_cut: float = -16.0

    penalty_page_count: float = -960.0
    penalty_short_page_7_lines: float = -18.0
    penalty_short_page_6_lines: float = -48.0
    penalty_short_page_5_lines: float = -115.0
    penalty_short_page_4_lines: float = -260.0
    penalty_short_page_per_line: float = -12.0
    penalty_sub4_page: float = -1200.0
    penalty_stub_before_section_end_1: float = -280.0
    penalty_stub_before_section_end_2: float = -140.0
    penalty_scaled_page_base: float = -95.0
    penalty_scale_below_one: float = -600.0
    page_fill_bonus_per_line: float = 0.6
    min_lines_without_scaling: int = 4
    min_lines_normal_page: int = 8
    target_lines_per_page: int = 11
    manual_min_scale: float = 0.50
    min_half_line_width_frac: float = 0.14
    min_remainder_width_frac: float = 0.14

    # Scan cleanup & reading limits (general rules, not tuned to any part)
    scan_speck_gate_per_mp: float = 1500.0  # tiny (<= 4 px) specks per megapixel that mark a dirty scan
    scan_speck_max_area_s2: float = 0.045  # specks smaller than this x s^2 are removed (a staccato dot is ~0.1 s^2)
    scan_nominal_staff_space_in: float = 0.0675  # nominal staff space (inches) before staves are found
    scan_density_min: float = 0.25  # lowest ink density kept after descreening
    scan_density_max: float = 0.60  # highest density threshold Otsu may choose
    deskew_min_deg: float = 0.25  # straighten a scan only when tilted at least this much
    deskew_max_deg: float = 2.0
    ownership_max_components: int = 20000  # above this, nearby specks are grouped before ownership
    ownership_page_time_limit_s: float = 45.0  # per-page ownership budget before a one-shot fallback
    counted_bar_numbers_max_printed_frac: float = 0.25
    read_meter_at_plain_barlines: bool = True  # also look for meter changes at ordinary barlines  # below this share of printed numbers => "counted"

    # Output options
    include_bar_numbers: bool = False

    # Reference / diagnostics
    known_clef_names: tuple[str, ...] = field(
        default=("treble", "alto", "tenor", "bass")
    )
