"""Synthetic unit tests for continuation header accidental exclusion."""

import numpy as np

from pageturner.config import Config
from pageturner.layout import _compose_line_crop
from pageturner.models import Barline, LineSlice, PageImage, System
from pageturner.ownership import compute_page_staff_ownership
from pageturner.symbols import analyze_systems_symbols


def _draw_treble_clef(gray: np.ndarray, x0: int, y0: float, y4: float, s: float) -> int:
    """Draw a synthetic treble-clef-like glyph extending above y0 and below y4; return x1."""
    yt = max(0, int(round(y0 - 0.8 * s)))
    yb = min(gray.shape[0], int(round(y4 + 0.8 * s)))
    gray[yt:yb, x0 + 6 : x0 + 9] = 0
    gray[int(round(y0 + s)) : int(round(y4 - 0.3 * s)), x0 + 2 : x0 + 13] = 0
    return x0 + 15


def _draw_sharp(gray: np.ndarray, x0: int, cy: float, s: float) -> tuple[int, int]:
    """Draw a symmetric sharp (#) centered at cy; return (x0, x1)."""
    bh = max(14, int(round(2.1 * s)))
    bw = max(6, int(round(0.55 * s)))
    y_top = int(round(cy - 0.5 * bh))
    y_bot = y_top + bh
    x1 = x0 + bw
    # Two vertical bars + two symmetric horizontal bars
    gray[y_top:y_bot, x0 + 1 : x0 + 3] = 0
    gray[y_top:y_bot, x1 - 3 : x1 - 1] = 0
    gray[int(round(cy - 0.25 * s)) : int(round(cy - 0.25 * s)) + 2, x0:x1] = 0
    gray[int(round(cy + 0.25 * s)) : int(round(cy + 0.25 * s)) + 2, x0:x1] = 0
    return (x0, x1)


def _draw_flat(gray: np.ndarray, x0: int, belly_y: float, s: float) -> tuple[int, int]:
    """Draw a flat (b) with tall ascender above belly_y; return (x0, x1)."""
    y_top = int(round(belly_y - 1.35 * s))
    y_bot = int(round(belly_y + 0.45 * s))
    bw = max(6, int(round(0.52 * s)))
    x1 = x0 + bw
    gray[y_top:y_bot, x0 : x0 + 2] = 0
    gray[int(round(belly_y - 0.35 * s)) : y_bot, x0:x1] = 0
    return (x0, x1)


def _make_system_page(
    systems_spec: list[dict],
) -> tuple[PageImage, list[System]]:
    """Build a synthetic page with one or more 5-line systems."""
    h, w = 220 * len(systems_spec) + 40, 800
    gray = np.full((h, w), 255, dtype=np.uint8)
    s = 12.0
    systems: list[System] = []

    for idx, spec in enumerate(systems_spec):
        y0 = 70.0 + idx * 210.0
        line_ys = tuple(y0 + k * s for k in range(5))
        yi0, yi4 = int(round(line_ys[0])), int(round(line_ys[4]))
        for ly in line_ys:
            gray[int(round(ly)) - 1 : int(round(ly)) + 1, 60:740] = 0
        gray[yi0 : yi4 + 1, 60:62] = 0
        gray[yi0 : yi4 + 1, 400:402] = 0
        gray[yi0 : yi4 + 1, 738:740] = 0

        clef_x1 = _draw_treble_clef(gray, 70, y0, line_ys[4], s)
        cur_x = clef_x1 + 8
        for acc_kind, slot_step in spec.get("keysig", []):
            cy = y0 + slot_step * 0.5 * s
            if acc_kind == "sharp":
                _, cur_x = _draw_sharp(gray, cur_x, cy, s)
            else:
                _, cur_x = _draw_flat(gray, cur_x, cy, s)
            cur_x += 4

        local_acc = spec.get("local_acc")
        if local_acc is not None:
            acc_kind, slot_step = local_acc
            cy = y0 + slot_step * 0.5 * s
            if acc_kind == "sharp":
                _, ax1 = _draw_sharp(gray, cur_x + 4, cy, s)
            else:
                _, ax1 = _draw_flat(gray, cur_x + 4, cy, s)
            note_x = ax1 + 6
        else:
            note_x = cur_x + 20

        # Draw a notehead after the header/accidental
        gray[int(round(y0 + 2 * s)) - 4 : int(round(y0 + 2 * s)) + 4, note_x : note_x + 10] = 0

        sys = System(
            orig_page=1,
            orig_system=idx + 1,
            global_index=idx,
            line_ys=line_ys,
            staff_space=s,
            staff_x0=60.0,
            staff_x1=740.0,
            crop_y0=y0 - 40.0,
            crop_y1=line_ys[4] + 40.0,
            content_x0=float(clef_x1 + 6),
            barlines=[
                Barline(1, idx + 1, 61.0, 60.0, 62.0, y0, line_ys[4], "single", is_system_start=True),
                Barline(1, idx + 1, 401.0, 400.0, 402.0, y0, line_ys[4], "single"),
                Barline(1, idx + 1, 739.0, 738.0, 740.0, y0, line_ys[4], "single", is_system_end=True),
            ],
        )
        systems.append(sys)

    page = PageImage(
        page_number=1,
        gray=gray,
        width=w,
        height=h,
        dpi_x=150.0,
        dpi_y=150.0,
        page_width_pt=w * 72.0 / 150.0,
        page_height_pt=h * 72.0 / 150.0,
    )
    return page, systems


def test_zero_accidental_system_excludes_first_note_accidental_from_continuation_header() -> None:
    """0-accidental system with a first-note sharp on bottom space keeps only the clef in header_bbox."""
    page, systems = _make_system_page([
        {"keysig": []},
        {"keysig": [], "local_acc": ("sharp", 7)},  # bottom space F#4 in treble (invalid key-sig slot!)
        {"keysig": []},
    ])
    analyze_systems_symbols([page], systems, Config())
    sys1 = systems[1]
    assert sys1.opening_key == 0
    assert sys1.header_bbox is not None
    # Clef ends at x=85; local sharp starts at x=97 -> header_bbox.x1 must stop before x=95
    assert sys1.header_bbox.x1 < 95.0

    own = compute_page_staff_ownership(page, systems)
    ln = LineSlice(
        orig_page=1,
        orig_system=2,
        global_system_index=1,
        movement_index=1,
        x_start=401.0,
        x_end=740.0,
        staff_x0=sys1.staff_x0,
        staff_x1=sys1.staff_x1,
        crop_y0=sys1.crop_y0,
        crop_y1=sys1.crop_y1,
        line_ys=sys1.line_ys,
        staff_space=sys1.staff_space,
        bar_start=2,
        bar_end=2,
        start_barline_x_right=402.0,
        end_barline_x_right=740.0,
        is_continuation=True,
        continuation_clef="treble",
        continuation_key=0,
    )
    prep = _compose_line_crop(ln, systems, {i: s for i, s in enumerate(systems)}, {(1, i): i for i in range(len(systems))}, {1: own}, {1: page}, Config())
    # Prepend header must NOT include the local sharp at x=97..104
    assert prep.hdr_src_xb <= 96


def test_real_keysig_system_excludes_trailing_local_accidental_from_continuation_header() -> None:
    """2-flat system with a trailing local sharp on the first note keeps only the 2 flats in header_bbox."""
    page, systems = _make_system_page([
        {"keysig": [("flat", 4), ("flat", 1)]},
        {"keysig": [("flat", 4), ("flat", 1)], "local_acc": ("sharp", 3)},
        {"keysig": [("flat", 4), ("flat", 1)]},
    ])
    analyze_systems_symbols([page], systems, Config())
    sys1 = systems[1]
    assert sys1.opening_key == -2
    assert sys1.header_bbox is not None
    # Two flats end around x=109; local sharp starts at x=117 -> header_bbox.x1 must stop before x=116
    assert sys1.header_bbox.x1 < 116.0


def test_isolated_system_with_first_note_sharp_on_top_line_clamped_by_section() -> None:
    """0-accidental section clamps an isolated system whose first-note sharp sits on F#5 (step 0)."""
    page, systems = _make_system_page([
        {"keysig": []},
        {"keysig": [], "local_acc": ("sharp", 0)},  # top line F#5 (looks like 1-sharp slot in isolation!)
        {"keysig": []},
    ])
    analyze_systems_symbols([page], systems, Config())
    sys1 = systems[1]
    assert sys1.opening_key == 0
    assert sys1.header_bbox is not None
    assert sys1.header_bbox.x1 < 95.0


def test_close_accidental_within_02s_of_clef_not_swallowed_into_clef_bbox() -> None:
    """0-accidental system with a sharp ~0.2*s (3px) after treble clef excludes the sharp from clef_bbox."""
    page, systems = _make_system_page([
        {"keysig": []},
        {"keysig": []},
    ])
    # Draw a sharp on system 0 at x=88 (clef ends at x=85 -> gap = 3px = 0.25*s, well under 0.35*s)
    sys0 = systems[0]
    s = sys0.staff_space
    cy = sys0.line_ys[0] + 7 * 0.5 * s  # bottom space F#4
    _draw_sharp(page.gray, 87, cy, s)  # gap = 2px (~0.17*s < 0.35*s)

    analyze_systems_symbols([page], systems, Config())
    assert sys0.opening_key == 0
    assert sys0.header_bbox is not None
    assert sys0.header_bbox.x1 < 87.5

    own = compute_page_staff_ownership(page, systems)
    ln = LineSlice(
        orig_page=1,
        orig_system=1,
        global_system_index=0,
        movement_index=1,
        x_start=401.0,
        x_end=740.0,
        staff_x0=sys0.staff_x0,
        staff_x1=sys0.staff_x1,
        crop_y0=sys0.crop_y0,
        crop_y1=sys0.crop_y1,
        line_ys=sys0.line_ys,
        staff_space=sys0.staff_space,
        bar_start=2,
        bar_end=2,
        start_barline_x_right=402.0,
        end_barline_x_right=740.0,
        is_continuation=True,
        continuation_clef="treble",
        continuation_key=0,
    )
    prep = _compose_line_crop(ln, systems, {0: sys0, 1: systems[1]}, {(1, 0): 0, (1, 1): 1}, {1: own}, {1: page}, Config())
    assert prep.hdr_src_xb <= 87
