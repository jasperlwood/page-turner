"""Persistent per-PDF analysis cache (`<name>.pageturner.json`) for fast deterministic reruns."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

from pageturner import __version__ as PACKAGE_VERSION
from pageturner.config import Config
from pageturner.models import Barline, BBox, Measure, Movement, PageImage, PagePlan, System

CACHE_SCHEMA_VERSION = 11


def compute_code_fingerprint() -> str:
    """Compute SHA-256 over package version and all Python source files in `pageturner`."""
    pkg_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    h.update(PACKAGE_VERSION.encode("utf-8"))
    for py_path in sorted(pkg_dir.glob("*.py")):
        h.update(py_path.name.encode("utf-8"))
        h.update(py_path.read_bytes())
    return h.hexdigest()


def compute_config_sha256(cfg: Config) -> str:
    """Compute canonical SHA-256 digest of analysis-affecting settings in `Config`."""
    raw = dataclasses.asdict(cfg)
    raw.pop("include_bar_numbers", None)
    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":"), default=list)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming reads."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def cache_path_for(out_dir: Path, stem: str) -> Path:
    """Return the analysis cache path `<stem>.pageturner.json` inside `out_dir`."""
    return out_dir / f"{stem}.pageturner.json"


def _bbox_to_dict(bb: BBox | None) -> dict[str, float] | None:
    if bb is None:
        return None
    return {
        "x0": float(bb.x0),
        "y0": float(bb.y0),
        "x1": float(bb.x1),
        "y1": float(bb.y1),
    }


def _bbox_from_dict(data: dict[str, Any] | None) -> BBox | None:
    if data is None:
        return None
    return BBox(
        x0=float(data["x0"]),
        y0=float(data["y0"]),
        x1=float(data["x1"]),
        y1=float(data["y1"]),
    )


def _barline_to_dict(b: Barline) -> dict[str, Any]:
    return {
        "orig_page": int(b.orig_page),
        "orig_system": int(b.orig_system),
        "x": float(b.x),
        "x_left": float(b.x_left),
        "x_right": float(b.x_right),
        "y0": float(b.y0),
        "y4": float(b.y4),
        "kind": b.kind,
        "end_part_x_right": float(b.end_part_x_right),
        "start_part_x_left": float(b.start_part_x_left),
        "is_system_start": bool(b.is_system_start),
        "is_system_end": bool(b.is_system_end),
        "movement_index": int(b.movement_index),
        "cut_after_bar": int(b.cut_after_bar),
        "clef_in_force": b.clef_in_force,
        "key_in_force": int(b.key_in_force),
        "inside_repeat": bool(b.inside_repeat),
    }


def _barline_from_dict(d: dict[str, Any]) -> Barline:
    return Barline(
        orig_page=int(d["orig_page"]),
        orig_system=int(d["orig_system"]),
        x=float(d["x"]),
        x_left=float(d["x_left"]),
        x_right=float(d["x_right"]),
        y0=float(d["y0"]),
        y4=float(d["y4"]),
        kind=str(d["kind"]),
        end_part_x_right=float(d.get("end_part_x_right", 0.0)),
        start_part_x_left=float(d.get("start_part_x_left", 0.0)),
        is_system_start=bool(d["is_system_start"]),
        is_system_end=bool(d["is_system_end"]),
        movement_index=int(d["movement_index"]),
        cut_after_bar=int(d["cut_after_bar"]),
        clef_in_force=str(d["clef_in_force"]),
        key_in_force=int(d["key_in_force"]),
        inside_repeat=bool(d["inside_repeat"]),
    )


def _measure_to_dict(m: Measure) -> dict[str, Any]:
    return {
        "orig_page": int(m.orig_page),
        "orig_system": int(m.orig_system),
        "movement_index": int(m.movement_index),
        "bar_start": int(m.bar_start),
        "bar_end": int(m.bar_end),
        "bar_span": int(m.bar_span),
        "bbox": _bbox_to_dict(m.bbox),
        "left_barline_x": float(m.left_barline_x),
        "right_barline_x": float(m.right_barline_x),
        "has_multibar_rest": bool(m.has_multibar_rest),
        "multibar_count": int(m.multibar_count),
        "detected_multibar_count": int(m.detected_multibar_count),
        "multibar_count_source": str(m.multibar_count_source),
        "has_whole_rest": bool(m.has_whole_rest),
        "has_half_rest": bool(m.has_half_rest),
        "has_trailing_rest": bool(m.has_trailing_rest),
        "is_cue_rest": bool(m.is_cue_rest),
        "has_held_note": bool(m.has_held_note),
        "has_fermata": bool(m.has_fermata),
        "is_busy_running": bool(m.is_busy_running),
        "inside_repeat": bool(m.inside_repeat),
        "ends_with_kind": m.ends_with_kind,
        "clef_after": m.clef_after,
        "key_after": int(m.key_after),
        "trailing_rest_beats": float(m.trailing_rest_beats),
        "leading_rest_beats": float(m.leading_rest_beats),
        "has_pickup_in_last_beat": bool(m.has_pickup_in_last_beat),
        "has_slur_crossing_barline": bool(m.has_slur_crossing_barline),
        "note_count": int(m.note_count),
        "has_tempo_change_start": bool(m.has_tempo_change_start),
        "tempo_is_fast": bool(m.tempo_is_fast),
        "is_section_end": bool(m.is_section_end),
        "has_key_change_after": bool(m.has_key_change_after),
        "is_full_rest_bar": bool(m.is_full_rest_bar),
        "time_sig": str(m.time_sig),
        "beats_per_bar": float(m.beats_per_bar),
        "tempo_bpm": float(m.tempo_bpm),
        "tempo_label": str(m.tempo_label),
        "tempo_source": str(m.tempo_source),
        "beat_unit": str(m.beat_unit),
    }


def _measure_from_dict(d: dict[str, Any]) -> Measure:
    bb = _bbox_from_dict(d["bbox"])
    assert bb is not None
    return Measure(
        orig_page=int(d["orig_page"]),
        orig_system=int(d["orig_system"]),
        movement_index=int(d["movement_index"]),
        bar_start=int(d["bar_start"]),
        bar_end=int(d["bar_end"]),
        bar_span=int(d["bar_span"]),
        bbox=bb,
        left_barline_x=float(d["left_barline_x"]),
        right_barline_x=float(d["right_barline_x"]),
        has_multibar_rest=bool(d["has_multibar_rest"]),
        multibar_count=int(d["multibar_count"]),
        detected_multibar_count=int(d["detected_multibar_count"]),
        multibar_count_source=str(d.get("multibar_count_source", "")),
        has_whole_rest=bool(d["has_whole_rest"]),
        has_half_rest=bool(d["has_half_rest"]),
        has_trailing_rest=bool(d["has_trailing_rest"]),
        is_cue_rest=bool(d["is_cue_rest"]),
        has_held_note=bool(d["has_held_note"]),
        has_fermata=bool(d["has_fermata"]),
        is_busy_running=bool(d["is_busy_running"]),
        inside_repeat=bool(d["inside_repeat"]),
        ends_with_kind=str(d["ends_with_kind"]),
        clef_after=str(d["clef_after"]),
        key_after=int(d["key_after"]),
        trailing_rest_beats=float(d.get("trailing_rest_beats", 0.0)),
        leading_rest_beats=float(d.get("leading_rest_beats", 0.0)),
        has_pickup_in_last_beat=bool(d.get("has_pickup_in_last_beat", False)),
        has_slur_crossing_barline=bool(d.get("has_slur_crossing_barline", False)),
        note_count=int(d.get("note_count", 0)),
        has_tempo_change_start=bool(d.get("has_tempo_change_start", False)),
        tempo_is_fast=bool(d.get("tempo_is_fast", False)),
        is_section_end=bool(d.get("is_section_end", False)),
        has_key_change_after=bool(d.get("has_key_change_after", False)),
        is_full_rest_bar=bool(d.get("is_full_rest_bar", False)),
        time_sig=str(d.get("time_sig", "4/4")),
        beats_per_bar=float(d.get("beats_per_bar", 4.0)),
        tempo_bpm=float(d.get("tempo_bpm", 100.0)),
        tempo_label=str(d.get("tempo_label", "Moderato (default)")),
        tempo_source=str(d.get("tempo_source", "default")),
        beat_unit=str(d.get("beat_unit", "quarter")),
    )


def _system_to_dict(s: System) -> dict[str, Any]:
    return {
        "orig_page": int(s.orig_page),
        "orig_system": int(s.orig_system),
        "global_index": int(s.global_index),
        "line_ys": [float(y) for y in s.line_ys],
        "staff_space": float(s.staff_space),
        "staff_x0": float(s.staff_x0),
        "staff_x1": float(s.staff_x1),
        "crop_y0": float(s.crop_y0),
        "crop_y1": float(s.crop_y1),
        "content_x0": float(s.content_x0),
        "staff_slope": float(s.staff_slope),
        "printed_bar_number": s.printed_bar_number,
        "printed_bar_number_bbox": _bbox_to_dict(s.printed_bar_number_bbox),
        "trusted_printed_bar_number": s.trusted_printed_bar_number,
        "has_printed_bar_number": bool(s.has_printed_bar_number),
        "opening_clef": s.opening_clef,
        "opening_key": int(s.opening_key),
        "opening_time_sig": s.opening_time_sig,
        "opening_beats_per_bar": s.opening_beats_per_bar,
        "header_bbox": _bbox_to_dict(s.header_bbox),
        "movement_index": int(s.movement_index),
        "first_bar": int(s.first_bar),
        "last_bar": int(s.last_bar),
        "starts_new_movement": bool(s.starts_new_movement),
        "movement_title": s.movement_title,
        "movement_start_reasons": list(s.movement_start_reasons),
        "time_sig_source": s.time_sig_source,
        "meter_changes_read": int(s.meter_changes_read),
        "barlines": [_barline_to_dict(b) for b in s.barlines],
        "measures": [_measure_to_dict(m) for m in s.measures],
    }


def _system_from_dict(d: dict[str, Any]) -> System:
    lys = tuple(float(y) for y in d["line_ys"])
    assert len(lys) == 5
    return System(
        orig_page=int(d["orig_page"]),
        orig_system=int(d["orig_system"]),
        global_index=int(d["global_index"]),
        line_ys=lys,  # type: ignore[arg-type]
        staff_space=float(d["staff_space"]),
        staff_x0=float(d["staff_x0"]),
        staff_x1=float(d["staff_x1"]),
        crop_y0=float(d["crop_y0"]),
        crop_y1=float(d["crop_y1"]),
        content_x0=float(d["content_x0"]),
        staff_slope=float(d.get("staff_slope", 0.0)),
        printed_bar_number=d["printed_bar_number"],
        printed_bar_number_bbox=_bbox_from_dict(d.get("printed_bar_number_bbox")),
        trusted_printed_bar_number=d.get("trusted_printed_bar_number"),
        has_printed_bar_number=bool(d.get("has_printed_bar_number", False)),
        opening_clef=str(d.get("opening_clef", "treble")),
        opening_key=int(d.get("opening_key", 0)),
        opening_time_sig=d.get("opening_time_sig"),
        opening_beats_per_bar=(
            float(d["opening_beats_per_bar"])
            if d.get("opening_beats_per_bar") is not None
            else None
        ),
        header_bbox=_bbox_from_dict(d.get("header_bbox")),
        movement_index=int(d["movement_index"]),
        first_bar=int(d["first_bar"]),
        last_bar=int(d["last_bar"]),
        starts_new_movement=bool(d.get("starts_new_movement", False)),
        movement_title=str(d.get("movement_title", "")),
        movement_start_reasons=[str(r) for r in d.get("movement_start_reasons", [])],
        time_sig_source=str(d.get("time_sig_source", "")),
        meter_changes_read=int(d.get("meter_changes_read", 0)),
        barlines=[_barline_from_dict(b) for b in d.get("barlines", [])],
        measures=[_measure_from_dict(m) for m in d.get("measures", [])],
    )


def _movement_to_dict(m: Movement) -> dict[str, Any]:
    return {
        "index": int(m.index),
        "label": m.label,
        "name": m.name,
        "start_page": int(m.start_page),
        "start_system": int(m.start_system),
        "end_page": int(m.end_page),
        "end_system": int(m.end_system),
        "bar_count": int(m.bar_count),
        "time_sig": m.time_sig,
        "time_sig_source": m.time_sig_source,
        "tempo_label": m.tempo_label,
        "tempo_source": m.tempo_source,
        "bar_numbers": m.bar_numbers,
        "printed_bar_number_lines": int(m.printed_bar_number_lines),
        "lines": int(m.lines),
        "start_reasons": list(m.start_reasons),
        "guesses": list(m.guesses),
        "confirmations": list(m.confirmations),
    }


def _movement_from_dict(d: dict[str, Any]) -> Movement:
    return Movement(
        index=int(d["index"]),
        label=str(d["label"]),
        name=str(d["name"]),
        start_page=int(d["start_page"]),
        start_system=int(d["start_system"]),
        end_page=int(d["end_page"]),
        end_system=int(d["end_system"]),
        bar_count=int(d["bar_count"]),
        time_sig=str(d.get("time_sig", "")),
        time_sig_source=str(d.get("time_sig_source", "printed")),
        tempo_label=str(d.get("tempo_label", "")),
        tempo_source=str(d.get("tempo_source", "")),
        bar_numbers=str(d.get("bar_numbers", "printed")),
        printed_bar_number_lines=int(d.get("printed_bar_number_lines", 0)),
        lines=int(d.get("lines", 0)),
        start_reasons=[str(r) for r in d.get("start_reasons", [])],
        guesses=[str(g) for g in d.get("guesses", [])],
        confirmations=[str(c) for c in d.get("confirmations", [])],
    )


def save_analysis_cache(
    cache_path: Path,
    source_path: Path,
    source_sha256: str,
    dpi_arg: str,
    dpi_used: float,
    pages: list[PageImage],
    systems: list[System],
    movements: list[Movement],
    page_plans: list[PagePlan],
    report_data: dict[str, Any],
    cfg: Config = Config(),
    time_overrides: dict[int, str] | None = None,
) -> Path:
    """Save detected barlines, bar numbers, rests, staff geometry, and chosen turns to JSON."""
    mvt_labels = {m.index: m.label for m in movements}
    turns_by_page = {t["output_page"]: t for t in report_data.get("turns", [])}
    chosen_turns: list[dict[str, Any]] = []
    for plan in page_plans:
        t = plan.turn_after
        if t is None:
            continue
        rep_t = turns_by_page.get(plan.output_page, {})
        chosen_turns.append(
            {
                "turn": rep_t.get("turn", len(chosen_turns) + 1),
                "output_page": int(plan.output_page),
                "movement_index": int(t.movement_index),
                "movement_label": mvt_labels.get(t.movement_index, str(t.movement_index)),
                "orig_page": int(t.orig_page),
                "orig_system": int(t.orig_system),
                "global_system_index": int(t.global_system_index),
                "cut_after_bar": int(t.cut_after_bar),
                "next_start_movement": rep_t.get("next_start_movement", int(t.movement_index)),
                "next_start_bar": rep_t.get("next_start_bar", int(t.cut_after_bar) + 1),
                "mid_line": bool(t.mid_line),
                "reason": t.reason,
                "x": float(t.x),
                "x_left": float(t.x_left),
                "x_right": float(t.x_right),
                "clef_in_force": t.clef_in_force,
                "key_in_force": int(t.key_in_force),
                "is_movement_end": bool(t.is_movement_end),
            }
        )

    rep_pages_by_no = {p["output_page"]: p for p in report_data.get("pages", [])}
    cached_pages: list[dict[str, Any]] = []
    for plan in page_plans:
        rp = dict(rep_pages_by_no.get(plan.output_page, {}))
        if plan.lines:
            first_ln = plan.lines[0]
            last_ln = plan.lines[-1]
            rp["start_movement"] = int(first_ln.movement_index)
            rp["start_bar"] = int(first_ln.bar_start)
            rp["end_movement"] = int(last_ln.movement_index)
            rp["end_bar"] = int(last_ln.bar_end)
        cached_pages.append(rp)

    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "code_version": PACKAGE_VERSION,
        "code_fingerprint": compute_code_fingerprint(),
        "config_sha256": compute_config_sha256(cfg),
        "source_file": source_path.name,
        "source_sha256": source_sha256,
        "source_size_bytes": int(source_path.stat().st_size),
        "dpi_arg": str(dpi_arg),
        "dpi_used": float(dpi_used),
        "title_pages": [int(p.page_number) for p in pages if p.is_title_page],
        "page_notes": {str(p.page_number): list(p.notes) for p in pages if p.notes},
        "time_overrides": {str(k): v for k, v in sorted((time_overrides or {}).items())},
        "movements": [_movement_to_dict(m) for m in movements],
        "systems": [_system_to_dict(s) for s in systems],
        "chosen_turns": chosen_turns,
        "pages": cached_pages,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return cache_path


def load_analysis_cache(
    cache_path: Path,
    source_sha256: str,
    dpi_arg: str,
    cfg: Config = Config(),
    time_overrides: dict[int, str] | None = None,
) -> dict[str, Any] | None:
    """Load cached analysis if matching source PDF, DPI mode, code version/fingerprint, and config."""
    if not cache_path.is_file():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(data, dict):
        return None
    if data.get("schema_version") != CACHE_SCHEMA_VERSION:
        return None
    if data.get("code_version") != PACKAGE_VERSION:
        return None
    if data.get("code_fingerprint") != compute_code_fingerprint():
        return None
    if data.get("config_sha256") != compute_config_sha256(cfg):
        return None
    if data.get("source_sha256") != source_sha256:
        return None
    if str(data.get("dpi_arg")) != str(dpi_arg):
        return None

    try:
        movements = [_movement_from_dict(m) for m in data["movements"]]
        systems = [_system_from_dict(s) for s in data["systems"]]
        title_pages = {int(p) for p in data.get("title_pages", [])}
        page_notes = {int(k): [str(n) for n in v] for k, v in data.get("page_notes", {}).items()}
        cached_time_overrides = {int(k): str(v) for k, v in data.get("time_overrides", {}).items()}
        previous_run = {
            "turns": list(data.get("chosen_turns", [])),
            "pages": list(data.get("pages", [])),
        }
    except (KeyError, TypeError, ValueError):
        return None

    if not systems or not movements:
        return None
    if cached_time_overrides != dict(time_overrides or {}):
        return None

    return {
        "title_pages": title_pages,
        "page_notes": page_notes,
        "systems": systems,
        "movements": movements,
        "previous_run": previous_run,
    }
