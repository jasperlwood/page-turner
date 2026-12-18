"""Synthetic unit tests for continuation header accidental exclusion."""

import cv2
import numpy as np
import pytest

from pageturner.config import Config
from pageturner.layout import _compose_line_crop
from pageturner.models import Barline, LineSlice, PageImage, System
from pageturner.ownership import compute_page_staff_ownership
from pageturner.symbols import _accidental_is_flat, analyze_systems_symbols


def _draw_treble_clef(gray: np.ndarray, x0: int, y0: float, y4: float, s: float) -> int:
    """Draw a synthetic treble-clef-like glyph extending above y0 and below y4; return x1."""
    yt = max(0, int(round(y0 - 0.8 * s)))
    yb = min(gray.shape[0], int(round(y4 + 0.8 * s)))
    gray[yt:yb, x0 + 6 : x0 + 9] = 0
    gray[int(round(y0 + s)) : int(round(y4 - 0.3 * s)), x0 + 2 : x0 + 13] = 0
    return x0 + 15


def _draw_wide_treble_clef(gray: np.ndarray, x0: int, y0: float, y4: float, s: float) -> int:
    """A printed-size treble clef: stem plus a hollow body whose right bulge ends ~3.7 s past the
    staff start (Brahms and Chaconne scans); return x1."""
    yt = max(0, int(round(y0 - 1.2 * s)))
    yb = min(gray.shape[0], int(round(y4 + 1.0 * s)))
    gray[yt:yb, x0 + 10 : x0 + 13] = 0
    cx, cy = x0 + 18, int(round(y0 + 2.6 * s))
    cv2.ellipse(gray, (cx, cy), (16, int(round(1.4 * s))), 0, 0, 360, 0, 3)
    return cx + 16 + 2


def _draw_c_clef(gray: np.ndarray, x0: int, centre_y: float, s: float) -> int:
    """C-clef centred on centre_y: thick bar, thin bar 0.25 s right of it, two curves; return x1."""
    yt, yb = int(round(centre_y - 2.0 * s)), int(round(centre_y + 2.0 * s))
    gray[yt : yb + 1, x0 : x0 + 5] = 0  # thick bar (0.42 s)
    gray[yt : yb + 1, x0 + 8 : x0 + 10] = 0  # thin bar, separate from the thick one
    for cy in (centre_y - 1.0 * s, centre_y + 1.0 * s):
        cv2.ellipse(gray, (x0 + 10, int(round(cy))), (8, int(round(0.9 * s))), 0, -90, 90, 0, 2)
    return x0 + 19


def _draw_bass_clef(gray: np.ndarray, x0: int, y0: float, s: float) -> int:
    """Bass clef: head on the F line, curved body, two dots in spaces 1 and 2; return x1."""
    cv2.circle(gray, (x0 + 4, int(round(y0 + 1.0 * s))), 3, 0, -1)
    cv2.ellipse(gray, (x0 + 3, int(round(y0 + 1.6 * s))), (10, int(round(1.5 * s))), 0, -90, 90, 0, 3)
    for dy in (0.5, 1.5):
        cv2.circle(gray, (x0 + 17, int(round(y0 + dy * s))), 2, 0, -1)
    return x0 + 20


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
    skew_deg: float = 0.0,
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

        clef_name = spec.get("clef", "treble")
        if clef_name == "alto":
            clef_x1 = _draw_c_clef(gray, 70, line_ys[2], s)
        elif clef_name == "tenor":
            clef_x1 = _draw_c_clef(gray, 70, line_ys[1], s)
        elif clef_name == "treble_wide":
            clef_x1 = _draw_wide_treble_clef(gray, 70, y0, line_ys[4], s)
        elif clef_name == "bass":
            clef_x1 = _draw_bass_clef(gray, 70, y0, s)
        else:
            clef_x1 = _draw_treble_clef(gray, 70, y0, line_ys[4], s)
        cur_x = clef_x1 + 8
        for acc_kind, slot_step in spec.get("keysig", []):
            cy = y0 + slot_step * 0.5 * s
            if acc_kind == "sharp":
                _, cur_x = _draw_sharp(gray, cur_x, cy, s)
            elif acc_kind == "sharp_low":
                # Beams drawn thick and low: the bottom half outweighs the top, like a flat's
                x1 = cur_x + max(6, int(round(0.55 * s)))
                yt, yb = int(round(cy - 1.05 * s)), int(round(cy + 1.05 * s))
                gray[yt:yb, cur_x + 1 : cur_x + 3] = 0
                gray[yt:yb, x1 - 3 : x1 - 1] = 0
                for dy in (0.05, 0.6):
                    ya = int(round(cy + dy * s))
                    gray[ya : ya + 3, cur_x:x1] = 0
                cur_x = x1
            else:
                _, cur_x = _draw_flat(gray, cur_x, cy, s)
            cur_x += 4

        spec["_hdr_x1"] = (cur_x - 8) if not spec.get("keysig") else (cur_x - 4)  # exclusive
        local_acc = spec.get("local_acc")
        if local_acc is not None:
            acc_kind, slot_step = local_acc
            cy = y0 + slot_step * 0.5 * s
            # "local_acc_gap": px between the last header glyph and the first note's accidental
            acc_x0 = (cur_x - 8 if not spec.get("keysig") else cur_x - 4) + spec.get("local_acc_gap", 8)
            spec["_acc_x0"] = acc_x0
            if acc_kind == "sharp":
                _, ax1 = _draw_sharp(gray, acc_x0, cy, s)
            else:
                _, ax1 = _draw_flat(gray, acc_x0, cy, s)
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
                Barline(
                    1, idx + 1, 739.0, 738.0, 740.0, y0, line_ys[4], spec.get("end_kind", "single"), is_system_end=True
                ),
            ],
        )
        systems.append(sys)

    if skew_deg:
        # Rotate the whole scan about its centre; staff positions stay measured at the page centre
        rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), skew_deg, 1.0)
        gray = cv2.warpAffine(gray, rot, (w, h), flags=cv2.INTER_NEAREST, borderValue=255)
        for sy in systems:
            yc = sy.line_ys[2]
            shift = lambda x: float(rot[0, 0] * x + rot[0, 1] * yc + rot[0, 2]) - x  # noqa: E731
            sy.staff_slope = -float(np.tan(np.radians(skew_deg)))
            sy.line_ys = tuple(
                float(rot[1, 0] * (w / 2.0) + rot[1, 1] * ly + rot[1, 2]) for ly in sy.line_ys
            )
            sy.staff_x0 += shift(sy.staff_x0)
            sy.staff_x1 += shift(sy.staff_x1)
            sy.content_x0 += shift(sy.content_x0)
            for b in sy.barlines:
                d = shift(b.x)
                b.x, b.x_left, b.x_right = b.x + d, b.x_left + d, b.x_right + d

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


def _header_line(page: PageImage, systems: list[System], k: int, clef: str, key: int):
    """Compose the continuation line of system k after its middle barline (header copied from source)."""
    own = compute_page_staff_ownership(page, systems)
    sk = systems[k]
    ln = LineSlice(
        orig_page=1,
        orig_system=k + 1,
        global_system_index=k,
        movement_index=1,
        x_start=401.0,
        x_end=740.0,
        staff_x0=sk.staff_x0,
        staff_x1=sk.staff_x1,
        crop_y0=sk.crop_y0,
        crop_y1=sk.crop_y1,
        line_ys=sk.line_ys,
        staff_space=sk.staff_space,
        bar_start=2,
        bar_end=2,
        start_barline_x_right=402.0,
        end_barline_x_right=740.0,
        is_continuation=True,
        continuation_clef=clef,
        continuation_key=key,
    )
    return _compose_line_crop(
        ln, systems, dict(enumerate(systems)), {(1, i): i for i in range(len(systems))}, {1: own}, {1: page}, Config()
    )


@pytest.mark.parametrize(
    "clef, keysig, key",
    [
        ("alto", [("sharp", 1)], 1),  # F#4 on the fourth line
        ("tenor", [("sharp", 6), ("sharp", 2)], 2),  # F#3, C#4 (tenor's own sharp pattern)
        ("tenor", [], 0),
        ("bass", [("flat", 6)], -1),  # Bb2 on the second line
        ("bass", [], 0),
    ],
)
def test_clef_and_key_measured_whole_with_a_close_first_note_accidental(clef, keysig, key) -> None:
    """The whole clef (both C-clef bars and curves, both bass-clef dots) and the key signature are
    the header; a first-note sharp 0.25 s (3 px) after them is not, and the clef is named right.
    The sharp is on the first system, the one every later continuation header is copied from."""
    spec = {"clef": clef, "keysig": keysig}
    first = {**spec, "local_acc": ("sharp", 7), "local_acc_gap": 3}
    page, systems = _make_system_page([first, dict(spec), dict(spec)])
    hdr_x1, acc_x0 = first["_hdr_x1"], first["_acc_x0"]
    analyze_systems_symbols([page], systems, Config())
    sys0 = systems[0]
    assert [sy.opening_clef for sy in systems] == [clef] * 3
    assert [sy.opening_key for sy in systems] == [key] * 3
    assert sys0.header_bbox.x0 <= 70
    assert hdr_x1 <= sys0.header_bbox.x1 < acc_x0

    # A mid-line continuation of that line copies its own header: clef and key complete, none of
    # the sharp's ink
    prep = _header_line(page, systems, 0, clef, key)
    assert prep.hdr_src_xa <= 70 and hdr_x1 <= prep.hdr_src_xb <= acc_x0


@pytest.mark.parametrize("skew_deg", [-1.0, 1.0])
def test_key_signature_read_on_a_skewed_scan(skew_deg: float) -> None:
    """A 1 degree skew moves the key signature ~0.45 s off the page-centre line height; each
    accidental's slot is checked at its own x, so a real two-flat key is still read."""
    spec = {"keysig": [("flat", 4), ("flat", 1)]}
    page, systems = _make_system_page([spec, spec, spec], skew_deg=skew_deg)
    analyze_systems_symbols([page], systems, Config())
    assert [sy.opening_key for sy in systems] == [-2, -2, -2]


def test_real_key_change_after_a_double_barline_is_kept() -> None:
    """A key change on one line after a double barline is real, even with C major either side."""
    page, systems = _make_system_page([
        {"keysig": []},
        {"keysig": [], "end_kind": "double"},
        {"keysig": [("sharp", 0)]},  # G major for one line
        {"keysig": []},
    ])
    analyze_systems_symbols([page], systems, Config())
    assert [sy.opening_key for sy in systems] == [0, 0, 1, 0]


def test_lone_sharp_without_a_section_break_is_still_clamped() -> None:
    """The same one-line sharp with a plain barline before it is a first-note accidental (b09b79d)."""
    page, systems = _make_system_page([
        {"keysig": []},
        {"keysig": []},
        {"keysig": [("sharp", 0)]},
        {"keysig": []},
    ])
    analyze_systems_symbols([page], systems, Config())
    assert [sy.opening_key for sy in systems] == [0, 0, 0, 0]


@pytest.mark.parametrize("keysig, key", [([], 0), ([("flat", 4), ("flat", 1)], -2)])
def test_a_printed_size_treble_clef_is_measured_whole(keysig, key) -> None:
    """The clef search window reaches past a printed treble clef's right bulge (~3.7 s from the staff
    start): the bulge is never cut off and read as a sharp, and the header holds the whole clef."""
    specs = [{"clef": "treble_wide", "keysig": list(keysig)} for _ in range(3)]
    page, systems = _make_system_page(specs)
    analyze_systems_symbols([page], systems, Config())
    assert [sy.opening_clef for sy in systems] == ["treble"] * 3
    assert [sy.opening_key for sy in systems] == [key] * 3
    for sy, spec in zip(systems, specs):
        assert sy.header_bbox.x1 >= spec["_hdr_x1"]


def _hollow_flat(s: float = 14.0) -> np.ndarray:
    """A printed flat: stem 3x the belly's height, hollow belly; its top half carries about as
    much ink as its bottom half."""
    h, w = int(round(2.5 * s)), int(round(0.85 * s))
    m = np.zeros((h, w), dtype=np.uint8)
    m[:, 0:3] = 1
    cv2.ellipse(m, (3, h - int(round(0.45 * s))), (w - 4, int(round(0.4 * s))), -30, -90, 90, 1, 3)
    m[: int(round(0.5 * h)), 3:5] = 1  # heavy serif at the top of the stem
    return m.astype(bool)


def _sharp(s: float = 14.0, tilt: int = 2) -> np.ndarray:
    """A sharp with heavy slanted beams low down; its bottom half carries more ink."""
    h, w = int(round(2.4 * s)), int(round(0.8 * s))
    m = np.zeros((h, w), dtype=np.uint8)
    m[1:, 2:4] = 1
    m[:-1, w - 4 : w - 2] = 1
    for yc in (int(0.55 * h), int(0.75 * h)):
        cv2.line(m, (0, yc + tilt), (w - 1, yc - tilt), 1, 4)
    return m.astype(bool)


def test_accidental_type_comes_from_its_vertical_strokes() -> None:
    """One tall stroke is a flat and two are a sharp, whatever the ink balance between the box's
    halves (a top-weighted flat or a bottom-weighted sharp fooled the old ink-ratio test)."""
    flat, sharp = _hollow_flat(), _sharp()
    assert _accidental_is_flat(flat)
    assert not _accidental_is_flat(sharp)
    h = sharp.shape[0]
    assert sharp[h // 2 :].sum() > 1.35 * sharp[: h // 2].sum()  # the ink ratio would call it flat


def test_bottom_weighted_sharps_in_a_key_signature_are_sharps() -> None:
    """Sharps whose beams sit low carry more ink in their bottom half, as a flat does; they are
    still read as sharps (two tall strokes), so the key is +2, not a flat key or none."""
    keysig = [("sharp_low", 0), ("sharp_low", 3)]
    page, systems = _make_system_page([{"keysig": list(keysig)} for _ in range(3)])
    analyze_systems_symbols([page], systems, Config())
    assert [sy.opening_key for sy in systems] == [2, 2, 2]
