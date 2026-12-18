"""Synthetic unit tests for foreign-staff halo masking and non-fatal heuristic integrity warnings."""

from pathlib import Path
import numpy as np

from pageturner.config import Config
from pageturner.layout import _compose_line_crop, compose_output_pdf
from pageturner.models import LineSlice, PageImage, PagePlan, System
from pageturner.ownership import build_foreign_mask, compute_page_staff_ownership


def _make_two_staff_page() -> tuple[PageImage, list[System]]:
    h, w = 420, 700
    gray = np.full((h, w), 255, dtype=np.uint8)
    s = 12.0
    sys_list: list[System] = []
    for idx, y_top in enumerate((80.0, 220.0)):
        lys = tuple(y_top + k * s for k in range(5))
        yi0, yi4 = int(round(lys[0])), int(round(lys[4]))
        for ly in lys:
            gray[int(round(ly)) - 1 : int(round(ly)) + 1, 60:640] = 0
        gray[yi0 : yi4 + 1, 60:62] = 0
        gray[yi0 - 4 : yi4 + 5, 72:84] = 0  # clef
        gray[yi0 : yi4 + 1, 638:640] = 0
        sys_list.append(
            System(
                orig_page=1,
                orig_system=idx + 1,
                global_index=idx,
                line_ys=lys,
                staff_space=s,
                staff_x0=60.0,
                staff_x1=640.0,
                crop_y0=y_top - 45.0,
                crop_y1=lys[4] + 45.0,
                content_x0=95.0,
            )
        )
    # Isolated symbol owned by staff 0 sitting just above staff 1's crop_y0..y0 band, with anti-aliased halo
    gray[182:192, 300:312] = 30
    gray[180:194, 298:314] = np.minimum(gray[180:194, 298:314], 210)  # halo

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
    return page, sys_list


def test_foreign_isolated_symbol_and_halo_masked_cleanly(tmp_path: Path) -> None:
    """An isolated symbol owned by an adjacent staff (plus halo) is masked to white in _compose_line_crop."""
    page, systems = _make_two_staff_page()
    own = compute_page_staff_ownership(page, systems)
    # Ensure the isolated symbol at y=182..192, x=300..312 is owned by staff 0 and its halo is unowned (-2)
    own.owner_map[180:194, 298:314] = -2
    own.owner_map[182:192, 300:312] = 0

    s1 = systems[1]
    ln = LineSlice(
        orig_page=1,
        orig_system=2,
        global_system_index=1,
        movement_index=1,
        x_start=s1.staff_x0,
        x_end=s1.staff_x1,
        staff_x0=s1.staff_x0,
        staff_x1=s1.staff_x1,
        crop_y0=175.0,  # overlaps y=180..194
        crop_y1=s1.crop_y1,
        line_ys=s1.line_ys,
        staff_space=s1.staff_space,
        bar_start=5,
        bar_end=8,
        needs_bar_number=True,
    )
    prep = _compose_line_crop(ln, systems, {0: systems[0], 1: s1}, {(1, 0): 0, (1, 1): 1}, {1: own}, {1: page}, Config())
    ry0 = 180 - prep.src_ya
    ry1 = 194 - prep.src_ya
    rx0 = 298 - prep.src_xa
    rx1 = 314 - prep.src_xa
    # Both core and 210-gray halo are cleanly masked to 255
    assert int(prep.crop[ry0:ry1, rx0:rx1].min()) == 255

    # End-to-end compose_output_pdf succeeds cleanly
    plan = PagePlan(output_page=1, include_title=False, scale=1.0, system_gap_px=20.0, lines=[ln])
    out_pdf = tmp_path / "masked_ok.pdf"
    summary: dict = {}
    compose_output_pdf([page], systems, [plan], {}, out_pdf, Config(), integrity_out=summary, ownership_by_page={1: own})
    assert out_pdf.exists()


def test_wrong_staff_leak_records_warning_instead_of_crashing(tmp_path: Path, monkeypatch) -> None:
    """Even if a residual stray foreign pixel survives, compose_output_pdf warns instead of raising."""
    page, systems = _make_two_staff_page()
    own = compute_page_staff_ownership(page, systems)
    own.owner_map[182:192, 300:312] = 0

    # Force a residual stray pixel to survive masking
    monkeypatch.setattr("pageturner.layout.build_foreign_mask", lambda owner_sub, local_k, crop=None: np.zeros(owner_sub.shape, dtype=bool))

    s1 = systems[1]
    ln = LineSlice(
        orig_page=1,
        orig_system=2,
        global_system_index=1,
        movement_index=1,
        x_start=s1.staff_x0,
        x_end=s1.staff_x1,
        staff_x0=s1.staff_x0,
        staff_x1=s1.staff_x1,
        crop_y0=175.0,
        crop_y1=s1.crop_y1,
        line_ys=s1.line_ys,
        staff_space=s1.staff_space,
        bar_start=5,
        bar_end=8,
        needs_bar_number=True,
    )
    plan = PagePlan(output_page=1, include_title=False, scale=1.0, system_gap_px=20.0, lines=[ln])
    out_pdf = tmp_path / "warn_ok.pdf"
    summary: dict = {}
    compose_output_pdf([page], systems, [plan], {}, out_pdf, Config(), integrity_out=summary, ownership_by_page={1: own})
    assert out_pdf.exists()
    assert summary["zero_foreign_ink"] is False
    assert len(summary["warnings"]) >= 1


def test_report_says_when_integrity_checks_only_warned() -> None:
    """Clipping and stray- or missing-ink checks warn instead of failing, so the report must not
    claim a clean pass with 0 clipped edges and 0 foreign ink when they fired."""
    from pageturner.report import _integrity_line

    clean = _integrity_line({"verified_lines": 12})
    assert "PASS (12/12" in clean and "0 clipped edges" in clean

    warned = _integrity_line(
        {
            "verified_lines": 12,
            "edge_clipped_lines": 1,
            "warnings": ["Crop edge clipping detected on output p2 line 3", "Wrong-staff component leaked"],
        }
    )
    assert "PASS WITH WARNINGS" in warned
    assert "1 line(s) with ink at a crop edge" in warned and "1 stray- or missing-ink" in warned
    assert "0 clipped edges" not in warned and "0 foreign ink" not in warned
