"""Tests for deterministic reruns, `.pageturner.json` caching, and strict `.fixes.txt` rules."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

import pageturner.cache as cache_mod
import pageturner.cli as cli_mod
from pageturner.cli import main as cli_main, run_pipeline
from pageturner.config import Config
from pageturner.fixes import (
    FixesError,
    cut_key_for_page_start,
    page_start_for_cut,
    parse_fixes_file,
    resolve_fixes,
)
from pageturner.models import BBox, Measure, Movement, System
from tests.synthetic.engraver import engrave_mscx_to_pdf
from tests.test_synthetic import SYNTH_DIR, _write_custom_mscx


def test_deterministic_same_pdf_and_fixes_identical_output(tmp_path: Path) -> None:
    """Running twice on same PDF + same fixes produces byte-identical PDF, JSON, MD, and cache."""
    pdf_path = tmp_path / "study.pdf"
    engrave_mscx_to_pdf(SYNTH_DIR / "part1_rests_and_turns.mscx", pdf_path, target_dpi=150)

    fixes_path = tmp_path / "study.fixes.txt"
    fixes_path.write_text(
        "# User turn overrides\n"
        "turn after 16  # force cut mid-movement\n"
        "no turn after 38\n",
        encoding="utf-8",
    )

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    r1 = run_pipeline(pdf_path, out_dir=out1, dpi="auto", fixes=fixes_path)
    time.sleep(1.1)  # ensure wall-clock timestamps differ across runs
    r2 = run_pipeline(pdf_path, out_dir=out2, dpi="auto", fixes=fixes_path)

    assert Path(r1["output_pdf"]).read_bytes() == Path(r2["output_pdf"]).read_bytes()
    assert Path(r1["report_json"]).read_bytes() == Path(r2["report_json"]).read_bytes()
    assert Path(r1["report_md"]).read_bytes() == Path(r2["report_md"]).read_bytes()
    assert Path(r1["cache_path"]).read_bytes() == Path(r2["cache_path"]).read_bytes()


def test_analysis_cache_saved_reused_and_invalidated_on_pdf_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cache `<stem>.pageturner.json` skips re-analysis on rerun and invalidates if PDF changes."""
    pdf_path = tmp_path / "part1.pdf"
    engrave_mscx_to_pdf(SYNTH_DIR / "part1_rests_and_turns.mscx", pdf_path, target_dpi=150)

    out_dir = tmp_path / "out_cache"
    rep1 = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto")
    assert rep1["cache_used"] is False
    cache_file = Path(rep1["cache_path"])
    assert cache_file.name == "part1.pageturner.json"
    assert cache_file.is_file()

    cache_data = json.loads(cache_file.read_text(encoding="utf-8"))
    assert len(cache_data["systems"]) == 12
    assert cache_data["systems"][0]["barlines"]
    assert cache_data["systems"][0]["measures"][2]["has_multibar_rest"] is True
    assert cache_data["chosen_turns"]
    first_sha = cache_data["source_sha256"]

    # Rerun with analysis functions poisoned: cache hit must skip all detection steps
    def _must_not_run(*args, **kwargs):
        raise AssertionError("Detection ran despite valid analysis cache!")

    monkeypatch.setattr(cli_mod, "detect_all_systems", _must_not_run)
    monkeypatch.setattr(cli_mod, "detect_system_barlines", _must_not_run)
    monkeypatch.setattr(cli_mod, "analyze_systems_symbols", _must_not_run)
    rep2 = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto")
    assert rep2["cache_used"] is True
    assert Path(rep2["output_pdf"]).read_bytes() == Path(rep1["output_pdf"]).read_bytes()
    assert rep2["changes_vs_last_run"]["has_changes"] is False

    # Restore detection and append harmless comment byte to PDF -> cache must invalidate & re-analyse
    monkeypatch.undo()
    pdf_path.write_bytes(pdf_path.read_bytes() + b"\n% touched\n")
    rep3 = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto")
    assert rep3["cache_used"] is False
    new_cache = json.loads(cache_file.read_text(encoding="utf-8"))
    assert new_cache["source_sha256"] != first_sha


def test_fixes_force_turn_and_movement_prefix(tmp_path: Path) -> None:
    """`turn after <bar>` works on first run, rerun via auto-discovered fixes, and with `II:<bar>`."""
    pdf1 = tmp_path / "part1.pdf"
    engrave_mscx_to_pdf(SYNTH_DIR / "part1_rests_and_turns.mscx", pdf1, target_dpi=150)

    # 1. Baseline run, then add `part1.fixes.txt` next to output for rerun
    out_dir = tmp_path / "out_force"
    base_rep = run_pipeline(pdf1, out_dir=out_dir, dpi="auto")
    assert 16 not in [t["cut_after_bar"] for t in base_rep["turns"]]

    fixes_file = out_dir / "part1.fixes.txt"
    fixes_file.write_text("# Force page break after bar 16\nturn after 16\n", encoding="utf-8")

    rerun_rep = run_pipeline(pdf1, out_dir=out_dir, dpi="auto")
    assert rerun_rep["cache_used"] is True
    assert rerun_rep["applied_fixes"] == ["turn after 16"]
    assert 16 in [t["cut_after_bar"] for t in rerun_rep["turns"]]
    changes = rerun_rep["changes_vs_last_run"]
    assert changes["has_changes"] is True
    assert any(t["cut_after_bar"] == 16 for t in changes["turns_added"])
    md_text = Path(rerun_rep["report_md"]).read_text(encoding="utf-8")
    assert "## Applied Fixes" in md_text
    assert "## Changes vs Last Run" in md_text
    assert "`turn after 16`" in md_text

    # 2. Movement prefix on first run (`part3_two_movements.mscx`: Mvt II has 8 bars)
    pdf3 = tmp_path / "part3.pdf"
    engrave_mscx_to_pdf(SYNTH_DIR / "part3_two_movements.mscx", pdf3, target_dpi=150)
    fixes3 = tmp_path / "part3.fixes.txt"
    fixes3.write_text("turn after II:4\n", encoding="utf-8")
    rep3 = run_pipeline(pdf3, out_dir=tmp_path / "out_mvt_fix", dpi="auto", fixes=fixes3)
    assert rep3["applied_fixes"] == ["turn after II:4"]
    assert any(t["movement_index"] == 2 and t["cut_after_bar"] == 4 for t in rep3["turns"])
    assert all(c["matched"] is True for c in rep3["bar_count_checks"])


def test_fixes_no_turn_moves_turn(tmp_path: Path) -> None:
    """`no turn after <bar>` forbids the baseline turn and moves the page break."""
    specs: list[list[tuple[str, int]]] = []
    for i in range(11):
        if i == 5:
            specs.append([("normal", 1), ("normal", 1), ("normal", 1), ("multibar", 3)])
        else:
            specs.append([("normal", 1)] * 4)
    mscx = _write_custom_mscx(tmp_path / "move_turn.mscx", specs)
    pdf_path = tmp_path / "move_turn.pdf"
    engrave_mscx_to_pdf(mscx, pdf_path, target_dpi=150)

    out_dir = tmp_path / "out_noturn"
    base = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto")
    assert [t["cut_after_bar"] for t in base["turns"]] == [26]

    (out_dir / "move_turn.fixes.txt").write_text("no turn after 26\n", encoding="utf-8")
    rerun = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto")
    assert rerun["cache_used"] is True
    new_cuts = [t["cut_after_bar"] for t in rerun["turns"]]
    assert 26 not in new_cuts
    assert len(new_cuts) >= 1
    assert rerun["bar_count_checks"][0]["matched"] is True
    changes = rerun["changes_vs_last_run"]
    assert [t["cut_after_bar"] for t in changes["turns_removed"]] == [26]
    assert changes["turns_added"]


def test_fixes_keep_pages_locks_previous_turns(tmp_path: Path) -> None:
    """`keep pages <a>-<b>` locks exact previous turn boundaries across reruns."""
    # 21 systems with multi-bar rests at systems 7 and 14 guarantees a 3-page (2-turn) 100% baseline.
    specs: list[list[tuple[str, int]]] = []
    for i in range(21):
        if i in (6, 13):
            specs.append([("normal", 1), ("normal", 1), ("normal", 1), ("multibar", 3)])
        else:
            specs.append([("normal", 1)] * 4)
    mscx = _write_custom_mscx(tmp_path / "keep_pages.mscx", specs)
    pdf_path = tmp_path / "keep_pages.pdf"
    engrave_mscx_to_pdf(mscx, pdf_path, target_dpi=150)

    # Cannot use keep pages without a prior cached run
    bad_fixes = tmp_path / "no_cache.fixes.txt"
    bad_fixes.write_text("keep pages 1-1\n", encoding="utf-8")
    out_fresh = tmp_path / "out_fresh_err"
    with pytest.raises(FixesError) as exc_nocache:
        run_pipeline(pdf_path, out_dir=out_fresh, dpi="auto", fixes=bad_fixes)
    assert "keep pages 1-1" in str(exc_nocache.value)
    assert list(out_fresh.glob("*.pdf")) == []

    # Baseline 3-page run -> lock page 1 and forbid page 2's cut
    out_dir = tmp_path / "out_keep"
    base = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto")
    assert len(base["turns"]) == 2
    t1_bar = base["turns"][0]["cut_after_bar"]
    t2_bar = base["turns"][1]["cut_after_bar"]

    (out_dir / "keep_pages.fixes.txt").write_text(
        f"keep pages 1-1\nno turn after {t2_bar}\n", encoding="utf-8"
    )
    rerun = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto")
    assert rerun["turns"][0]["cut_after_bar"] == t1_bar
    assert t2_bar not in [t["cut_after_bar"] for t in rerun["turns"]]
    assert rerun["bar_count_checks"][0]["matched"] is True


def test_fixes_ok_to_shrink_and_no_shrink(tmp_path: Path) -> None:
    """`ok to shrink page <n>` permits shrinking page n; `no shrink` forbids scaling < 100%."""
    # Part A: 11 systems where baseline picks 2 pages @ 100% -> `ok to shrink page 1` shrinks to 1 page
    specs_pref = []
    for i in range(11):
        if i == 5:
            specs_pref.append([("normal", 1), ("normal", 1), ("normal", 1), ("multibar", 3)])
        else:
            specs_pref.append([("normal", 1)] * 4)
    pdf_pref = tmp_path / "pref100.pdf"
    engrave_mscx_to_pdf(
        _write_custom_mscx(tmp_path / "pref100.mscx", specs_pref), pdf_pref, target_dpi=150
    )
    fixes_ok = tmp_path / "ok_shrink.fixes.txt"
    fixes_ok.write_text("ok to shrink page 1\n", encoding="utf-8")
    rep_ok = run_pipeline(pdf_pref, out_dir=tmp_path / "out_ok_shrink", dpi="auto", fixes=fixes_ok)
    assert len(rep_ok["pages"]) == 1
    # Shrunk, or (least compression, 2026-12-14) kept at 100% with lines stacked by ink outline
    p_ok = rep_ok["pages"][0]
    assert p_ok["scale"] >= 0.90 and (p_ok["scale"] < 1.0 or "compression" in p_ok)
    assert "ok to shrink page 1" in (p_ok["scale_reason"] or p_ok["compression"]["note"])

    # Part B: 11 busy systems where baseline scales 1 page to ~94% -> `no shrink` forces 100%
    specs_sub4 = []
    for i in range(11):
        if i == 7:
            specs_sub4.append([("busy", 1), ("busy", 1), ("busy", 1), ("multibar", 3)])
        else:
            specs_sub4.append([("busy", 1)] * 4)
    pdf_sub4 = tmp_path / "sub4_noshrink.pdf"
    engrave_mscx_to_pdf(
        _write_custom_mscx(tmp_path / "sub4_noshrink.mscx", specs_sub4), pdf_sub4, target_dpi=150
    )
    fixes_no = tmp_path / "no_shrink.fixes.txt"
    fixes_no.write_text("no shrink\n", encoding="utf-8")
    rep_no = run_pipeline(pdf_sub4, out_dir=tmp_path / "out_no_shrink", dpi="auto", fixes=fixes_no)
    assert rep_no["min_observed_scale"] == 1.0
    assert len(rep_no["pages"]) >= 2


@pytest.mark.parametrize(
    ("bad_text", "expected_snippet"),
    [
        ("# ok\n\nturn at 20\n", "line 3"),
        ("keep page 1-2\n", "line 1"),
        ("dont turn after 20\n", "line 1"),
        ("turn after 999\n", "does not exist"),
        ("turn after 20\nno turn after 20\n", "Conflicting"),
        ("no shrink\nok to shrink page 1\n", "Conflicting"),
        ("tempo 1 500\n", "bpm"),
        ("tempo 999 80\n", "does not exist"),
        ("tempo 1 60\ntempo 1 90\n", "Conflicting"),
    ],
)
def test_fixes_invalid_syntax_and_conflicts_fail_loudly_no_pdf(
    tmp_path: Path, bad_text: str, expected_snippet: str
) -> None:
    """Malformed or contradictory `.fixes.txt` stops cleanly naming line/cause and writes no PDF."""
    pdf_path = tmp_path / "part1_err.pdf"
    engrave_mscx_to_pdf(SYNTH_DIR / "part1_rests_and_turns.mscx", pdf_path, target_dpi=150)

    bad_file = tmp_path / "bad.fixes.txt"
    bad_file.write_text(bad_text, encoding="utf-8")

    out_api = tmp_path / "out_err_api"
    with pytest.raises(FixesError) as exc_info:
        run_pipeline(pdf_path, out_dir=out_api, dpi="auto", fixes=bad_file)
    assert expected_snippet.lower() in str(exc_info.value).lower()
    assert list(out_api.glob("*.pdf")) == []

    out_cli = tmp_path / "out_err_cli"
    rc = cli_main([str(pdf_path), "--out-dir", str(out_cli), "--fixes", str(bad_file)])
    assert rc == 5
    assert list(out_cli.glob("*.pdf")) == []


def test_cache_invalidates_on_config_or_code_fingerprint_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cache invalidates if `Config` settings or `code_fingerprint` differ."""
    pdf_path = tmp_path / "cfg_cache.pdf"
    engrave_mscx_to_pdf(SYNTH_DIR / "part1_rests_and_turns.mscx", pdf_path, target_dpi=150)
    out_dir = tmp_path / "out_cfg_cache"

    rep1 = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto")
    assert rep1["cache_used"] is False

    # Same config hits cache
    rep2 = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto")
    assert rep2["cache_used"] is True

    # Changed Config setting misses cache and updates config_sha256
    alt_cfg = Config(penalty_short_page_4_lines=-320.0)
    rep3 = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto", cfg=alt_cfg)
    assert rep3["cache_used"] is False

    # Same alt_cfg hits cache again, then code_fingerprint change misses cache
    rep4 = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto", cfg=alt_cfg)
    assert rep4["cache_used"] is True

    monkeypatch.setattr(cache_mod, "compute_code_fingerprint", lambda: "simulated_new_code_hash")
    rep5 = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto", cfg=alt_cfg)
    assert rep5["cache_used"] is False


def test_fixes_tempo_override_updates_seconds_and_preserves_raw_cache(tmp_path: Path) -> None:
    """`tempo <bar> <bpm>` applies cleanly on cached rerun without mutating cached raw analysis."""
    pdf_path = tmp_path / "tempo_fix.pdf"
    engrave_mscx_to_pdf(SYNTH_DIR / "part1_rests_and_turns.mscx", pdf_path, target_dpi=150)
    out_dir = tmp_path / "out_tempo_fix"

    rep_base = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto")
    assert rep_base["cache_used"] is False
    base_sec = rep_base["turns"][0]["silence_seconds"]

    fixes_path = tmp_path / "tempo_fix.fixes.txt"
    fixes_path.write_text("tempo I:1 50\n", encoding="utf-8")
    rep_slow = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto", fixes=fixes_path)
    assert rep_slow["cache_used"] is True
    assert any(
        sec["tempo_bpm"] == pytest.approx(50.0, abs=0.1) and sec["tempo_source"] == "fix"
        for sec in rep_slow["tempo_sections"]
    )
    assert rep_slow["turns"][0]["silence_seconds"] > base_sec * 1.5
    assert any("tempo I:1 50" in line for line in rep_slow["applied_fixes"])

    # Removing fixes file and rerunning restores baseline BPM from untouched cache
    fixes_path.unlink()
    rep_restored = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto")
    assert rep_restored["cache_used"] is True
    assert rep_restored["turns"][0]["silence_seconds"] == pytest.approx(base_sec, abs=0.05)


def _numbered_bar(movement_index: int, bar: int, *, span: int = 1) -> Measure:
    return Measure(
        orig_page=1,
        orig_system=movement_index,
        movement_index=movement_index,
        bar_start=bar,
        bar_end=bar + span - 1,
        bar_span=span,
        bbox=BBox(0, 0, 10, 10),
        left_barline_x=0,
        right_barline_x=10,
    )


def _staff(movement_index: int, measures: list[Measure], global_index: int) -> System:
    return System(
        orig_page=1,
        orig_system=movement_index,
        global_index=global_index,
        line_ys=(0, 1, 2, 3, 4),
        staff_space=1,
        staff_x0=0,
        staff_x1=100,
        crop_y0=0,
        crop_y1=20,
        content_x0=0,
        movement_index=movement_index,
        first_bar=1,
        last_bar=measures[-1].bar_end,
        measures=measures,
    )


def _two_movements_with_pickup() -> tuple[list[System], list[Movement]]:
    """Movement I opens with an unnumbered pickup, then bars 1-3. Movement II has bars 1-2."""
    pickup = Measure(
        orig_page=1,
        orig_system=1,
        movement_index=1,
        bar_start=0,
        bar_end=0,
        bar_span=0,
        bbox=BBox(0, 0, 4, 10),
        left_barline_x=0,
        right_barline_x=4,
    )
    systems = [
        _staff(1, [pickup, _numbered_bar(1, 1), _numbered_bar(1, 2), _numbered_bar(1, 3)], 0),
        _staff(2, [_numbered_bar(2, 1), _numbered_bar(2, 2)], 1),
    ]
    movements = [
        Movement(1, "I", "I", 1, 1, 1, 1, 3),
        Movement(2, "II", "II", 1, 2, 1, 2, 2),
    ]
    return systems, movements


def _resolve_text(tmp_path: Path, text: str, systems: list[System], movements: list[Movement]):
    path = tmp_path / "piece.fixes.txt"
    path.write_text(text, encoding="utf-8")
    return resolve_fixes(parse_fixes_file(path), systems, movements, None, "piece.pageturner.json")


def test_page_start_names_the_first_bar_and_keeps_old_turn_after(tmp_path: Path) -> None:
    """`page starts at N` cuts before N. `turn after N-1` is that same cut. A pickup is not bar 1."""
    systems, movements = _two_movements_with_pickup()

    started = _resolve_text(tmp_path, "page starts at 2\n", systems, movements)
    after = _resolve_text(tmp_path, "turn after 1\n", systems, movements)
    assert started.forced_cuts == {(1, 1)}
    assert after.forced_cuts == {(1, 1)}
    assert started.forced_reasons[(1, 1)] == "fix: page starts at I:2"
    assert after.forced_reasons[(1, 1)] == "fix: turn after I:1"

    no_new = _resolve_text(tmp_path, "no page starts at I:2\n", systems, movements)
    no_old = _resolve_text(tmp_path, "no turn after 1\n", systems, movements)
    assert no_new.forbidden_cuts == {(1, 1)}
    assert no_old.forbidden_cuts == {(1, 1)}

    boundary = _resolve_text(tmp_path, "page starts at II:1\n", systems, movements)
    old_boundary = _resolve_text(tmp_path, "turn after I:3\n", systems, movements)
    assert boundary.forced_cuts == {(1, 3)}
    assert old_boundary.forced_cuts == {(1, 3)}
    assert page_start_for_cut(movements, 1, 3) == (2, 1, "II:1")
    assert cut_key_for_page_start(movements, 2, 1) == (1, 3)

    for bad, snippet in (
        ("page starts at I:1\n", "first bar of the piece"),
        ("page starts at 9\n", "does not exist"),
        ("page starts at II:9\n", "does not exist"),
        ("no page starts at 1\n", "first bar of the piece"),
    ):
        with pytest.raises(FixesError) as exc:
            _resolve_text(tmp_path, bad, systems, movements)
        assert snippet in str(exc.value)


def _turn_layout(rep: dict) -> list[tuple]:
    return [
        (t["movement_index"], t["cut_after_bar"], t["mid_line"], t["next_start_bar"], t["next_start_movement"])
        for t in rep["turns"]
    ]


def _page_layout(rep: dict) -> list[tuple]:
    return [
        (p["output_page"], p["line_count"], p["scale"], p.get("bar_span"), p.get("range"))
        for p in rep["pages"]
    ]


def test_page_starts_at_matches_turn_after_layout(tmp_path: Path) -> None:
    """The new fixes wording and the old wording print the same pages."""
    pdf_path = tmp_path / "part1.pdf"
    engrave_mscx_to_pdf(SYNTH_DIR / "part1_rests_and_turns.mscx", pdf_path, target_dpi=150)
    out_dir = tmp_path / "out_same"
    old = tmp_path / "old.fixes.txt"
    new = tmp_path / "new.fixes.txt"
    old.write_text("turn after 16\nno turn after 38\n", encoding="utf-8")
    new.write_text("page starts at 17\nno page starts at 39\n", encoding="utf-8")

    rep_old = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto", fixes=old)
    old_pdf = Path(rep_old["output_pdf"]).read_bytes()
    rep_new = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto", fixes=new)

    assert rep_new["applied_fixes"] == ["page starts at 17", "no page starts at 39"]
    turn = next(t for t in rep_new["turns"] if t["cut_after_bar"] == 16)
    assert turn["next_start_bar"] == 17
    assert _turn_layout(rep_new) == _turn_layout(rep_old)
    assert _page_layout(rep_new) == _page_layout(rep_old)
    assert Path(rep_new["output_pdf"]).read_bytes() == old_pdf
    assert all(c["matched"] is True for c in rep_new["bar_count_checks"])


def test_page_starts_at_movement_boundary_matches_turn_after_last_bar(tmp_path: Path) -> None:
    """`page starts at II:1` is the turn after Movement I's last bar."""
    pdf_path = tmp_path / "part3.pdf"
    engrave_mscx_to_pdf(SYNTH_DIR / "part3_two_movements.mscx", pdf_path, target_dpi=150)
    out_dir = tmp_path / "out_boundary"
    old = tmp_path / "old.fixes.txt"
    new = tmp_path / "new.fixes.txt"
    old.write_text("turn after I:12\n", encoding="utf-8")
    new.write_text("page starts at II:1\n", encoding="utf-8")

    rep_old = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto", fixes=old)
    old_pdf = Path(rep_old["output_pdf"]).read_bytes()
    rep_new = run_pipeline(pdf_path, out_dir=out_dir, dpi="auto", fixes=new)

    assert any(t["movement_index"] == 1 and t["cut_after_bar"] == 12 for t in rep_new["turns"])
    boundary = next(t for t in rep_new["turns"] if t["cut_after_bar"] == 12 and t["movement_index"] == 1)
    assert boundary["next_start_movement"] == 2
    assert boundary["next_start_bar"] == 1
    assert _turn_layout(rep_new) == _turn_layout(rep_old)
    assert _page_layout(rep_new) == _page_layout(rep_old)
    assert Path(rep_new["output_pdf"]).read_bytes() == old_pdf
