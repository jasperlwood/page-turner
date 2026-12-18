"""Synthetic regression tests for out-of-range staff line y-coordinates in erase_staff_lines and _first_ink_x_after."""

import numpy as np

from pageturner.models import PageImage, System
from pageturner.staffs import erase_staff_lines, refine_local_line_ys
from pageturner.symbols import _first_ink_x_after, _refine_local_line_ys


def test_erase_staff_lines_skips_out_of_range_ys() -> None:
    """Nominal staff line y < 0 or >= h must not raise IndexError."""
    h, w = 83, 120
    bw = np.zeros((h, w), dtype=np.uint8)
    bw[10:12, :] = 255
    bw[40:42, :] = 255
    # Include y < 0 and y == 84 (>= h=83)
    out = erase_staff_lines(bw, (-5.0, 11.0, 41.0, 84.0, 120.0), 12.0)
    assert out.shape == (h, w)
    assert out[11, 50] == 0
    assert out[41, 50] == 0


def test_refine_local_line_ys_clamps_out_of_range_ys() -> None:
    """refine_local_line_ys and _refine_local_line_ys return y-coords within [0, h - 1]."""
    h, w = 83, 120
    bw = np.zeros((h, w), dtype=np.uint8)
    for fn in (refine_local_line_ys, _refine_local_line_ys):
        res = fn(bw, (-3.0, 20.0, 40.0, 60.0, 84.0), 12.0)
        assert all(0.0 <= y <= h - 1 for y in res)


def test_first_ink_x_after_with_steep_slope_near_edge() -> None:
    """_first_ink_x_after succeeds cleanly when staff slope pushes nominal y >= sub.shape[0]."""
    h, w = 200, 400
    bw = np.zeros((h, w), dtype=np.uint8)
    s = 12.0
    line_ys = tuple(60.0 + k * s for k in range(5))
    for ly in line_ys:
        bw[int(ly), 20:380] = 255
    # Tall symbol at x=120
    bw[70:100, 120:128] = 255

    sys = System(
        orig_page=1,
        orig_system=1,
        global_index=0,
        line_ys=line_ys,
        staff_space=s,
        staff_x0=20.0,
        staff_x1=380.0,
        crop_y0=20.0,
        crop_y1=160.0,
        content_x0=60.0,
        staff_slope=0.15,  # steep slope pushes dx * slope past yb - ya
    )
    x_first = _first_ink_x_after(bw, sys, 80.0, max_gap_s=5.0)
    assert x_first >= 80.0
