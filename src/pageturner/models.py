"""Data structures carrying coordinates and metadata across pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class BBox:
    """Axis-aligned pixel bounding box (x0, y0, x1, y1)."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)

    def to_dict(self) -> dict[str, float]:
        return {
            "x0": round(self.x0, 2),
            "y0": round(self.y0, 2),
            "x1": round(self.x1, 2),
            "y1": round(self.y1, 2),
        }


@dataclass
class PageImage:
    """Rendered grayscale page image with native resolution metadata."""

    page_number: int  # 1-based original PDF page
    gray: np.ndarray  # uint8 (H, W)
    width: int
    height: int
    dpi_x: float
    dpi_y: float
    page_width_pt: float
    page_height_pt: float
    is_title_page: bool = False
    title_bbox: Optional[BBox] = None
    is_scan: bool = False  # raster page image covering most of the page
    music_like_ink: bool = False  # ink spread over many rows (set before cleanup)
    notes: list[str] = field(default_factory=list)  # reading notes (cleanup, deskew, limits)


@dataclass
class ClefKeyState:
    """Clef and key signature in force at a given point."""

    clef: str = "treble"  # "treble", "alto", "tenor", "bass"
    key_accidentals: int = 0  # +N sharps, -N flats, 0 natural
    source_page: int = 0
    source_system: int = 0
    header_bbox: Optional[BBox] = None
    clef_bbox: Optional[BBox] = None
    keysig_bbox: Optional[BBox] = None
    staff_line_ys: tuple[float, ...] = ()

    @property
    def signature_key(self) -> tuple[str, int]:
        return (self.clef, self.key_accidentals)


@dataclass
class Barline:
    """A detected vertical barline within a system."""

    orig_page: int
    orig_system: int
    x: float
    x_left: float
    x_right: float
    y0: float
    y4: float
    kind: str = "single"  # "single", "double", "final", "repeat_start", "repeat_end", "repeat_both"
    # repeat_both only: right end of the end-repeat part / left end of the start-repeat part
    end_part_x_right: float = 0.0
    start_part_x_left: float = 0.0
    is_system_start: bool = False
    is_system_end: bool = False
    movement_index: int = 1
    cut_after_bar: int = 0
    clef_in_force: str = "treble"
    key_in_force: int = 0
    inside_repeat: bool = False


@dataclass
class Measure:
    """A measure bounded by two barlines on a system."""

    orig_page: int
    orig_system: int
    movement_index: int
    bar_start: int
    bar_end: int
    bar_span: int
    bbox: BBox
    left_barline_x: float
    right_barline_x: float
    has_multibar_rest: bool = False
    multibar_count: int = 1
    detected_multibar_count: int = 1
    # Where a multi-bar rest's length came from: "read" (its number), "confirmed" (its number,
    # matched by the printed bar numbers), "bar-numbers" (the printed bar-number gap it explains),
    # "unread" (an H-bar whose number was not read and no printed number showed its length).
    multibar_count_source: str = ""
    has_whole_rest: bool = False
    has_half_rest: bool = False
    has_trailing_rest: bool = False
    is_cue_rest: bool = False
    has_held_note: bool = False
    has_fermata: bool = False
    is_busy_running: bool = False
    inside_repeat: bool = False
    ends_with_kind: str = "single"
    clef_after: str = "treble"
    key_after: int = 0
    trailing_rest_beats: float = 0.0
    leading_rest_beats: float = 0.0
    has_pickup_in_last_beat: bool = False
    has_slur_crossing_barline: bool = False
    note_count: int = 0
    has_tempo_change_start: bool = False
    tempo_is_fast: bool = False
    is_section_end: bool = False
    has_key_change_after: bool = False
    time_sig: str = "4/4"
    beats_per_bar: float = 4.0
    is_full_rest_bar: bool = False
    tempo_bpm: float = 100.0
    tempo_label: str = "Moderato (default)"
    tempo_source: str = "default"
    beat_unit: str = "quarter"


@dataclass
class System:
    """A 5-line musical staff system on an original page."""

    orig_page: int
    orig_system: int  # 1-based on page
    global_index: int  # 0-based across piece
    line_ys: tuple[float, float, float, float, float]
    staff_space: float
    staff_x0: float
    staff_x1: float
    crop_y0: float
    crop_y1: float
    content_x0: float  # right edge of opening clef/key/time header
    staff_slope: float = 0.0
    printed_bar_number: Optional[int] = None
    printed_bar_number_bbox: Optional[BBox] = None
    trusted_printed_bar_number: Optional[int] = None
    has_printed_bar_number: bool = False
    opening_clef: str = "treble"
    opening_key: int = 0
    opening_time_sig: Optional[str] = None
    opening_beats_per_bar: Optional[float] = None
    header_bbox: Optional[BBox] = None
    movement_index: int = 1
    first_bar: int = 1
    last_bar: int = 1
    barlines: list[Barline] = field(default_factory=list)
    measures: list[Measure] = field(default_factory=list)
    starts_new_movement: bool = False
    movement_title: str = ""
    movement_start_reasons: list[str] = field(default_factory=list)
    time_sig_source: str = ""  # on movement-start systems: printed | fix | carried | later-in-movement | default
    meter_changes_read: int = 0  # meters read at plain (non-double) barlines in this system


@dataclass
class Movement:
    """A detected movement in the score."""

    index: int  # 1-based
    label: str  # "I", "II", ...
    name: str
    start_page: int
    start_system: int
    end_page: int
    end_system: int
    bar_count: int
    time_sig: str = ""
    time_sig_source: str = "printed"  # printed | carried | later-in-movement | default | fix
    tempo_label: str = ""
    tempo_source: str = ""  # metronome | word | default | fix
    bar_numbers: str = "printed"  # printed | partly-printed | counted
    printed_bar_number_lines: int = 0
    lines: int = 0
    start_reasons: list[str] = field(default_factory=list)
    guesses: list[str] = field(default_factory=list)
    confirmations: list[str] = field(default_factory=list)


@dataclass
class TurnCandidate:
    """A candidate cut point (on a barline) evaluated by the planner."""

    index: int  # 0 = start of music, 1..N-1 = interior/end barlines, N = end of piece
    orig_page: int
    orig_system: int
    global_system_index: int
    x: float
    movement_index: int
    cut_after_bar: int
    mid_line: bool
    x_left: float = 0.0
    x_right: float = 0.0
    barline_kind: str = "single"
    end_part_x_right: float = 0.0  # repeat_both: where the earlier line's end repeat stops
    start_part_x_left: float = 0.0  # repeat_both: where the new line's start repeat begins
    is_piece_end: bool = False
    is_movement_end: bool = False
    is_original_page_end: bool = False
    clef_in_force: str = "treble"
    key_in_force: int = 0
    is_good_rest_turn: bool = False
    score: float = 0.0
    reason: str = ""
    flags: tuple[str, ...] = ()
    combined_rest_beats: float = 0.0
    trailing_rest_beats: float = 0.0
    leading_rest_beats: float = 0.0
    has_pickup: bool = False
    has_slur_crossing: bool = False
    is_hard_turn: bool = False
    is_section_end: bool = False
    silence_seconds: float = 0.0
    turn_grade: str = "bad"
    grade_rank: int = 0
    tempo_bpm: float = 100.0
    next_starts_note_then_rest: bool = False
    is_single_bar_orphan: bool = False
    is_fragment_mid_line: bool = False


@dataclass
class LineSlice:
    """One horizontal staff slice (full line, left half, or continuation right half)."""

    orig_page: int
    orig_system: int
    global_system_index: int
    movement_index: int
    x_start: float
    x_end: float
    staff_x0: float
    staff_x1: float
    crop_y0: float
    crop_y1: float
    line_ys: tuple[float, float, float, float, float]
    staff_space: float
    bar_start: int
    bar_end: int
    start_barline_x_left: float = 0.0
    start_barline_x_right: float = 0.0
    start_barline_kind: str = "single"
    end_barline_x_left: float = 0.0
    end_barline_x_right: float = 0.0
    end_barline_kind: str = "single"
    staff_slope: float = 0.0
    is_half_left: bool = False
    is_continuation: bool = False
    needs_bar_number: bool = False
    continuation_clef: str = "treble"
    continuation_key: int = 0


@dataclass
class PagePlan:
    """Planned layout for one output iPad portrait page."""

    output_page: int  # 1-based
    include_title: bool
    scale: float
    system_gap_px: float
    lines: list[LineSlice]
    turn_after: Optional[TurnCandidate] = None
    scale_reason: str = ""
    runner_up: Optional[TurnCandidate] = None
    alternatives: list[TurnCandidate] = field(default_factory=list)
    best_window_alternative: Optional[dict] = None
    # Compressed page: lines stacked by ink outline, `system_gap_px` is then the planned
    # clearance between the nearest markings of neighbouring lines (before scaling).
    compressed: bool = False
    compress_gap_frac: float = 1.0  # clearance as a fraction of the normal gap
    compression_note: str = ""
    allow_below_min_scale: bool = False
    overflow_split: bool = False


@dataclass
class FlaggedCrossing:
    """Ink marking (slur, tie, hairpin) that crosses a chosen cut line."""

    output_page: int
    orig_page: int
    orig_system: int
    cut_after_bar: int
    cut_x: float
    bbox: BBox
    description: str

    def to_dict(self) -> dict:
        return {
            "output_page": self.output_page,
            "orig_page": self.orig_page,
            "orig_system": self.orig_system,
            "cut_after_bar": self.cut_after_bar,
            "cut_x": round(self.cut_x, 2),
            "bbox": self.bbox.to_dict(),
            "description": self.description,
        }


@dataclass
class RenderedLineMetrics:
    """Verified placement metrics for a line rendered on an output page."""

    output_page: int
    line_index: int
    orig_page: int
    orig_system: int
    bar_start: int
    bar_end: int
    rendered_staff_x0: float
    rendered_width: float
    is_half_left: bool
    is_continuation: bool
    added_bar_number: Optional[int] = None


@dataclass
class BarCountCheck:
    """Per-movement bar-count verification result."""

    movement_index: int
    movement_label: str
    original_bars: int
    output_bars: int
    matched: bool

    def to_dict(self) -> dict:
        return {
            "movement_index": self.movement_index,
            "movement_label": self.movement_label,
            "original_bars": self.original_bars,
            "output_bars": self.output_bars,
            "matched": self.matched,
        }
