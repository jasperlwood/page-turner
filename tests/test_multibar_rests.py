"""Multi-bar rests (2026-12-11): the number over an H-bar is that many bars of rest.

The count is read, used in the bar numbering, and its full length is silence for turns. The
printed bar number after the rest cross-checks it: a gap that the rest explains is a
confirmation (reported as such), not a guess. Synthetic CC0 scores only.
"""

from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path

import pytest

from pageturner.barlines import (
    detect_printed_bar_number_presence,
    detect_printed_system_bar_number,
    detect_system_barlines,
    reconcile_movements_and_bar_numbers,
)
from pageturner.config import Config
from pageturner.models import Measure, Movement, System
from pageturner.preprocess import preprocess_pages
from pageturner.render import render_pdf
from pageturner.staffs import detect_all_systems
from pageturner.symbols import analyze_systems_symbols
from pageturner.turns import _contiguous_rest_stats
from tests.synthetic.engraver import engrave_mscx_to_pdf
from tests.test_synthetic import _write_custom_mscx

# Six 4/4 lines of four bars; line 3 holds the multi-bar rest as its third measure, so it
# starts at bar 11 and line 4 starts at printed bar 11 + n + 1.
REST_LINE = 2
REST_MEASURE = 2
BEATS = 4.0


@lru_cache(maxsize=None)
def _read(n: int, numeral: str | None) -> tuple[list[System], list[Movement]]:
    """Engrave the 6-line study with an n-bar rest (drawn with `numeral`) and read it."""
    with tempfile.TemporaryDirectory(prefix=f"mbr{n}_") as tmp_dir:
        tmp = Path(tmp_dir)
        specs = [[("normal", 1)] * 4 for _ in range(6)]
        specs[REST_LINE] = [("normal", 1), ("normal", 1), ("multibar", n), ("normal", 1)]
        mscx = _write_custom_mscx(tmp / "study.mscx", specs, title="Multi-bar Rest Study")
        pdf = tmp / "study.pdf"
        engrave_mscx_to_pdf(
            mscx,
            pdf,
            target_dpi=150,
            multibar_numerals=None if numeral is None else {n: numeral},
        )

        cfg = Config(dpi="auto")
        pages = render_pdf(pdf, dpi=cfg.dpi, cfg=cfg)
        preprocess_pages(pages, cfg=cfg)
        own: dict = {}
        systems = detect_all_systems(pages, cfg=cfg, ownership_out=own)
        page_map = {p.page_number: p for p in pages}
        for sys in systems:
            page = page_map[sys.orig_page]
            sys.barlines = detect_system_barlines(page, sys, cfg=cfg)
            pnum, _, p_bbox = detect_printed_system_bar_number(page, sys, cfg=cfg)
            sys.printed_bar_number, sys.printed_bar_number_bbox = pnum, p_bbox
            has_vis, _ = detect_printed_bar_number_presence(
                page, sys, owner_map=own[sys.orig_page].owner_map, local_idx=sys.orig_system - 1
            )
            sys.has_printed_bar_number = has_vis
        analyze_systems_symbols(pages, systems, cfg=cfg)
        movements = reconcile_movements_and_bar_numbers(pages, systems)
    return systems, movements


def _rest(systems: list[System]) -> Measure:
    return systems[REST_LINE].measures[REST_MEASURE]


def _assert_counted_and_silent(systems: list[System], movements: list[Movement], n: int) -> None:
    assert len(systems) == 6
    assert all(len(s.measures) == 4 for s in systems)
    m = _rest(systems)
    # Counted as n bars in the bar numbering
    assert m.has_multibar_rest
    assert m.detected_multibar_count == m.bar_span == n
    assert (m.bar_start, m.bar_end) == (11, 10 + n)
    assert systems[REST_LINE].measures[3].bar_start == 11 + n
    assert systems[REST_LINE + 1].first_bar == 12 + n
    assert len(movements) == 1 and movements[0].bar_count == 23 + n
    # Only the rest is a rest: no beamed or played bar was taken for an H-bar
    others = [mm for s in systems for mm in s.measures if mm is not m]
    assert not any(mm.has_multibar_rest or mm.multibar_count_source for mm in others)
    # Its full length is silence for a turn on either side of it
    flat = [(s.global_index, i, s, mm) for s in systems for i, mm in enumerate(s.measures)]
    at = next(i for i, f in enumerate(flat) if f[3] is m)
    comb_after, trail_after, _, secs_after = _contiguous_rest_stats(flat, at)
    comb_before, _, lead_before, _ = _contiguous_rest_stats(flat, at - 1)
    assert trail_after == pytest.approx(BEATS * n)
    assert lead_before == pytest.approx(BEATS * n)
    assert comb_after >= BEATS * n and comb_before >= BEATS * n
    assert secs_after == pytest.approx(BEATS * n * 60.0 / m.tempo_bpm, abs=0.05)


def _bar_number_guesses(movements: list[Movement]) -> list[str]:
    return [g for mv in movements for g in mv.guesses if "bar" in g.lower() and "Tempo" not in g]


@pytest.mark.parametrize("n", [2, 7, 12])
def test_multibar_rest_number_read_counted_and_confirmed(n: int) -> None:
    """The printed count is read, numbered as n bars, and matched by the next printed number."""
    systems, movements = _read(n, None)
    _assert_counted_and_silent(systems, movements, n)
    assert systems[REST_LINE + 1].trusted_printed_bar_number == 12 + n
    assert _rest(systems).multibar_count_source == "confirmed"
    assert any(f"{n} bars (11-{10 + n})" in c for c in movements[0].confirmations)
    assert _bar_number_guesses(movements) == []


@pytest.mark.parametrize("n", [2, 7, 12])
def test_multibar_rest_unread_number_taken_from_bar_number_gap(n: int) -> None:
    """An H-bar with no readable number: the printed bar-number gap gives its length, and that
    is reported as a confirmation, not a guess."""
    systems, movements = _read(n, "")
    _assert_counted_and_silent(systems, movements, n)
    assert _rest(systems).multibar_count_source == "bar-numbers"
    hits = [c for c in movements[0].confirmations if f"is a {n}-bar rest" in c]
    assert hits, movements[0].confirmations
    assert f"Printed bar number {12 + n}" in hits[0]
    assert _bar_number_guesses(movements) == []


@pytest.mark.parametrize("n", [2, 7])
def test_multibar_rest_misread_number_corrected_by_two_printed_numbers(n: int) -> None:
    """The H-bar's number reads wrong ("3"); the next two printed bar numbers agree with each
    other, so the rest is corrected to n bars (silence included) and that is confirmed."""
    systems, movements = _read(n, "3")
    _assert_counted_and_silent(systems, movements, n)
    assert _rest(systems).multibar_count_source == "bar-numbers"
    hits = [c for c in movements[0].confirmations if f"read as 3 bars is a {n}-bar rest" in c]
    assert hits, (movements[0].confirmations, movements[0].guesses)
    assert "next printed number agree" in hits[0]
    assert _bar_number_guesses(movements) == []
