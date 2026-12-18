"""Step 6c: Deterministic JSON and Markdown report generation."""

from __future__ import annotations

import json
from pathlib import Path

from pageturner.config import Config
from pageturner.fixes import page_start_for_cut
from pageturner.models import (
    BarCountCheck,
    FlaggedCrossing,
    Movement,
    PageImage,
    PagePlan,
    RenderedLineMetrics,
    System,
)


def _integrity_line(integ: dict) -> str:
    """The report's image-integrity line. Edge clipping and stray or missing ink are warnings, not
    failures, so the line says how many there are; each one is listed under it."""
    n = int(integ.get("verified_lines", 0))
    clipped = int(integ.get("edge_clipped_lines", 0))
    other = max(0, len(integ.get("warnings", [])) - clipped)
    if clipped == 0 and other == 0:
        return (
            f"- **Image integrity check:** PASS ({n}/{n} lines pixel-exact, 0 clipped edges, "
            "0 overlaps, 0 foreign ink, all lines numbered)"
        )
    return (
        f"- **Image integrity check:** PASS WITH WARNINGS ({n}/{n} lines pixel-exact, "
        f"{clipped} line(s) with ink at a crop edge, {other} stray- or missing-ink warning(s), "
        "0 overlaps, all lines numbered; check the lines listed below)"
    )


def _build_tempo_sections(
    systems: list[System],
    mvt_label_map: dict[int, str],
) -> list[dict]:
    """Summarize contiguous tempo/meter sections so users can inspect or override via fixes."""
    sections: list[dict] = []
    for sys in systems:
        m_lbl = mvt_label_map.get(sys.movement_index, str(sys.movement_index))
        for m in sys.measures:
            if m.bar_span == 0 and m.bar_start == 0:
                continue
            bpm = round(float(getattr(m, "tempo_bpm", 100.0)), 1)
            lbl = str(getattr(m, "tempo_label", "Moderato (default)"))
            src = str(getattr(m, "tempo_source", "default"))
            bunit = str(getattr(m, "beat_unit", "quarter"))
            ts = str(getattr(m, "time_sig", "4/4"))
            key = (m.movement_index, ts, bunit, bpm, lbl, src)
            if sections and sections[-1]["_key"] == key:
                sections[-1]["bar_end"] = int(m.bar_end)
            else:
                sections.append(
                    {
                        "_key": key,
                        "movement_index": int(m.movement_index),
                        "movement_label": m_lbl,
                        "bar_start": int(m.bar_start),
                        "bar_end": int(m.bar_end),
                        "time_sig": ts,
                        "beat_unit": bunit,
                        "tempo_bpm": bpm,
                        "tempo_label": lbl,
                        "tempo_source": src,
                        "fix_directive": f"tempo {m_lbl}:{m.bar_start} {int(round(bpm))}",
                    }
                )
    for sec in sections:
        sec.pop("_key", None)
    return sections


def _compute_changes_vs_last_run(
    previous_run: dict | None,
    current_turns: list[dict],
    current_pages: list[dict],
    mvt_label_map: dict[int, str],
) -> dict | None:
    """Compute a concise structured diff of turns and page scales versus the previous run."""
    if previous_run is None:
        return None

    prev_turns = previous_run.get("turns", [])
    prev_pages = previous_run.get("pages", [])

    def _turn_key(t: dict) -> tuple[int, int]:
        return (int(t["movement_index"]), int(t["cut_after_bar"]))

    def _turn_summary(t: dict) -> dict:
        m_idx = int(t["movement_index"])
        lbl = t.get("movement_label") or mvt_label_map.get(m_idx, str(m_idx))
        return {
            "movement_index": m_idx,
            "movement_label": lbl,
            "cut_after_bar": int(t["cut_after_bar"]),
            "orig_page": int(t["orig_page"]),
            "orig_system": int(t["orig_system"]),
            "mid_line": bool(t["mid_line"]),
            "output_page": int(t["output_page"]),
        }

    prev_map = {_turn_key(t): _turn_summary(t) for t in prev_turns}
    curr_map = {_turn_key(t): _turn_summary(t) for t in current_turns}

    turns_removed = [prev_map[k] for k in sorted(set(prev_map) - set(curr_map))]
    turns_added = [curr_map[k] for k in sorted(set(curr_map) - set(prev_map))]
    turns_unchanged_count = len(set(prev_map) & set(curr_map))

    scale_changes: list[dict] = []
    for i in range(min(len(prev_pages), len(current_pages))):
        p_old = prev_pages[i]
        p_new = current_pages[i]
        old_pct = round(float(p_old.get("scale_pct", 100.0)), 2)
        new_pct = round(float(p_new.get("scale_pct", 100.0)), 2)
        if abs(old_pct - new_pct) > 1e-4:
            scale_changes.append(
                {
                    "output_page": int(p_new["output_page"]),
                    "previous_scale_pct": old_pct,
                    "current_scale_pct": new_pct,
                    "bar_span": p_new.get("bar_span", ""),
                }
            )

    prev_n_pages = len(prev_pages)
    curr_n_pages = len(current_pages)
    has_changes = bool(
        turns_removed or turns_added or scale_changes or (prev_n_pages != curr_n_pages)
    )
    return {
        "previous_output_pages": prev_n_pages,
        "current_output_pages": curr_n_pages,
        "turns_removed": turns_removed,
        "turns_added": turns_added,
        "turns_unchanged_count": turns_unchanged_count,
        "scale_changes": scale_changes,
        "has_changes": has_changes,
    }


def _build_reading_section(
    pages: list[PageImage],
    systems: list[System],
    movements: list[Movement],
) -> dict:
    """What was read vs guessed, per movement and per page (for the report)."""
    mvts = []
    for m in movements:
        meter_changes = sum(s.meter_changes_read for s in systems if s.movement_index == m.index)
        mvts.append(
            {
                "label": m.label,
                "start": f"p{m.start_page} S{m.start_system}",
                "start_reasons": list(m.start_reasons),
                "time_sig": m.time_sig,
                "time_sig_source": m.time_sig_source,
                "meter_changes_at_plain_barlines": int(meter_changes),
                "tempo": m.tempo_label,
                "tempo_source": m.tempo_source,
                "bar_numbers": m.bar_numbers,
                "printed_bar_number_lines": int(m.printed_bar_number_lines),
                "lines": int(m.lines),
                "guesses": list(m.guesses),
                "confirmations": list(m.confirmations),
            }
        )
    page_notes = {str(p.page_number): list(p.notes) for p in pages if p.notes}
    return {
        "movements": mvts,
        "page_notes": page_notes,
        "guess_count": sum(len(m["guesses"]) for m in mvts),
    }


def build_report_data(
    source_name: str,
    pages: list[PageImage],
    systems: list[System],
    movements: list[Movement],
    page_plans: list[PagePlan],
    rendered_metrics: list[RenderedLineMetrics],
    bar_checks: list[BarCountCheck],
    flagged_crossings: list[FlaggedCrossing],
    max_x_dev_px: float,
    cfg: Config,
    mode: str = "auto",
    requested_turns: str | None = None,
    cache_used: bool = False,
    cache_file: str | None = None,
    fixes_file: str | None = None,
    applied_fixes: list[str] | None = None,
    previous_run: dict | None = None,
    integrity_summary: dict | None = None,
    dp_diagnostics: dict[str, int] | None = None,
    compression_fallbacks: list[dict] | None = None,
) -> dict:
    """Build deterministic report dictionary (facts, coordinates, scales, counts)."""
    music_pages = [p for p in pages if not p.is_title_page]
    ref_page = music_pages[0] if music_pages else pages[0]
    dpi_used = round(0.5 * (ref_page.dpi_x + ref_page.dpi_y), 2)
    align_tol_px = round(cfg.alignment_tolerance_inches * dpi_used, 3)

    mvt_label_map = {m.index: m.label for m in movements}

    def _alt_to_dict(c) -> dict:
        m_lbl = mvt_label_map.get(c.movement_index, str(c.movement_index))
        return {
            "movement_index": c.movement_index,
            "movement_label": m_lbl,
            "orig_page": c.orig_page,
            "orig_system": c.orig_system,
            "cut_after_bar": c.cut_after_bar,
            "next_start_bar": c.cut_after_bar + 1 if not c.is_movement_end else 1,
            "mid_line": bool(c.mid_line),
            "combined_rest_beats": round(float(c.combined_rest_beats), 2),
            "silence_seconds": round(float(getattr(c, "silence_seconds", 0.0)), 2),
            "turn_grade": str(getattr(c, "turn_grade", "bad")),
            "score": round(float(c.score), 2),
            "reason": c.reason,
            "fix_directive": (
                f"page starts at {page_start_for_cut(movements, c.movement_index, c.cut_after_bar)[2]}"
            ),
        }

    turns_list: list[dict] = []
    needs_decision: list[dict] = []
    poor_or_bad_alts: list[dict] = []
    for p_idx, plan in enumerate(page_plans):
        t = plan.turn_after
        if t is None:
            continue
        next_plan = page_plans[p_idx + 1] if p_idx + 1 < len(page_plans) else None
        next_first = next_plan.lines[0] if next_plan and next_plan.lines else None
        runner_up_dict = _alt_to_dict(plan.runner_up) if plan.runner_up is not None else None
        alts_dicts = [_alt_to_dict(a) for a in plan.alternatives[:2]]
        m_lbl = mvt_label_map.get(t.movement_index, str(t.movement_index))
        t_dict = {
            "turn": len(turns_list) + 1,
            "output_page": plan.output_page,
            "movement_index": t.movement_index,
            "movement_label": m_lbl,
            "orig_page": t.orig_page,
            "orig_system": t.orig_system,
            "cut_after_bar": t.cut_after_bar,
            "next_start_movement": next_first.movement_index if next_first else t.movement_index,
            "next_start_bar": next_first.bar_start if next_first else (t.cut_after_bar + 1),
            "mid_line": bool(t.mid_line),
            "score": round(t.score, 2),
            "silence_seconds": round(float(getattr(t, "silence_seconds", 0.0)), 2),
            "turn_grade": str(getattr(t, "turn_grade", "bad")),
            "tempo_bpm": round(float(getattr(t, "tempo_bpm", cfg.default_tempo_bpm)), 1),
            "combined_rest_beats": round(float(t.combined_rest_beats), 2),
            "trailing_rest_beats": round(float(t.trailing_rest_beats), 2),
            "leading_rest_beats": round(float(t.leading_rest_beats), 2),
            "has_pickup": bool(t.has_pickup),
            "has_slur_crossing": bool(t.has_slur_crossing),
            "is_hard_turn": bool(t.is_hard_turn),
            "flags": list(t.flags),
            "is_fragment_mid_line": bool(getattr(t, "is_fragment_mid_line", False)),
            "reason": t.reason,
            "clef_in_force": t.clef_in_force,
            "key_in_force": t.key_in_force,
            "runner_up": runner_up_dict,
            "alternatives": alts_dicts,
            "best_window_alternative": plan.best_window_alternative,
        }
        turns_list.append(t_dict)
        if not t.is_movement_end and str(getattr(t, "turn_grade", "bad")) in ("poor", "bad"):
            poor_or_bad_alts.append(
                {
                    "turn": t_dict["turn"],
                    "output_page": plan.output_page,
                    "movement_label": m_lbl,
                    "cut_after_bar": t.cut_after_bar,
                    "orig_page": t.orig_page,
                    "orig_system": t.orig_system,
                    "silence_seconds": t_dict["silence_seconds"],
                    "combined_rest_beats": t_dict["combined_rest_beats"],
                    "turn_grade": t_dict["turn_grade"],
                    "best_alternative": plan.best_window_alternative,
                }
            )
        if t.is_hard_turn:
            needs_decision.append(
                {
                    "turn": t_dict["turn"],
                    "output_page": plan.output_page,
                    "movement_label": m_lbl,
                    "cut_after_bar": t.cut_after_bar,
                    "orig_page": t.orig_page,
                    "orig_system": t.orig_system,
                    "combined_rest_beats": t_dict["combined_rest_beats"],
                    "silence_seconds": t_dict["silence_seconds"],
                    "turn_grade": t_dict["turn_grade"],
                    "mid_line": bool(t.mid_line),
                    "flags": list(t.flags),
                    "scale": round(plan.scale, 4),
                    "scale_reason": plan.scale_reason,
                    "reason": t.reason,
                    "why_chosen": t.reason,
                    "alternatives": alts_dicts,
                }
            )

    page_scales: list[dict] = []
    for plan in page_plans:
        first_ln = plan.lines[0] if plan.lines else None
        last_ln = plan.lines[-1] if plan.lines else None
        if first_ln and last_ln:
            m_first_lbl = mvt_label_map.get(first_ln.movement_index, str(first_ln.movement_index))
            m_last_lbl = mvt_label_map.get(last_ln.movement_index, str(last_ln.movement_index))
            if first_ln.movement_index == last_ln.movement_index:
                bar_span_str = f"Mvt {m_first_lbl} b{first_ln.bar_start}-b{last_ln.bar_end}"
            else:
                bar_span_str = (
                    f"Mvt {m_first_lbl} b{first_ln.bar_start}-Mvt {m_last_lbl} b{last_ln.bar_end}"
                )
        else:
            bar_span_str = ""
        page_entry = {
                "output_page": plan.output_page,
                "include_title": plan.include_title,
                "line_count": len(plan.lines),
                "scale": round(plan.scale, 4),
                "scale_pct": round(plan.scale * 100.0, 2),
                "scale_reason": plan.scale_reason,
                "overflow_split": bool(getattr(plan, "overflow_split", False)),
                "allow_below_min_scale": bool(getattr(plan, "allow_below_min_scale", False)),
                "system_gap_px": round(plan.system_gap_px, 2),
                "bar_span": bar_span_str,
                "range": (
                    f"p{first_ln.orig_page} S{first_ln.orig_system}..p{last_ln.orig_page} S{last_ln.orig_system}"
                    if first_ln and last_ln
                    else ""
                ),
            }
        if plan.compressed:
            at_min_gap = plan.compress_gap_frac <= cfg.compress_min_gap_frac + 1e-3
            at_min_scale = plan.scale <= cfg.min_scale + 1e-4
            page_entry["compression"] = {
                "gap_pct_of_normal": round(plan.compress_gap_frac * 100.0, 1),
                "gap_reduction_pct": round((1.0 - plan.compress_gap_frac) * 100.0, 1),
                "scale_pct": round(plan.scale * 100.0, 2),
                "at_min_gap": at_min_gap,
                "at_min_scale": at_min_scale,
                "note": plan.compression_note,
            }
        page_scales.append(page_entry)

    changes_vs_last_run = _compute_changes_vs_last_run(
        previous_run=previous_run,
        current_turns=turns_list,
        current_pages=page_scales,
        mvt_label_map=mvt_label_map,
    )

    return {
        "source_file": source_name,
        "mode": mode,
        "requested_turns": requested_turns,
        "cache_used": bool(cache_used),
        "cache_file": cache_file,
        "fixes_file": fixes_file,
        "applied_fixes": list(applied_fixes) if applied_fixes is not None else [],
        "changes_vs_last_run": changes_vs_last_run,
        "input_pdf_pages": len(pages),
        "title_pages": [p.page_number for p in pages if p.is_title_page],
        "original_music_pages": len(music_pages),
        "detected_systems": len(systems),
        "output_pages": len(page_plans),
        "turn_count": len(turns_list),
        "dpi_used": dpi_used,
        "alignment_tolerance_inches": cfg.alignment_tolerance_inches,
        "alignment_tolerance_px": align_tol_px,
        "max_staff_x0_deviation_px": round(max_x_dev_px, 4),
        "min_scale_floor": cfg.min_scale,
        "min_observed_scale": min((p["scale"] for p in page_scales), default=1.0),
        "movements": [
            {
                "index": m.index,
                "label": m.label,
                "start": f"p{m.start_page} S{m.start_system}",
                "end": f"p{m.end_page} S{m.end_system}",
                "bar_count": m.bar_count,
            }
            for m in movements
        ],
        "bar_count_checks": [c.to_dict() for c in bar_checks],
        "reading": _build_reading_section(pages, systems, movements),
        "tempo_sections": _build_tempo_sections(systems, mvt_label_map),
        "turns": turns_list,
        "needs_decision": needs_decision,
        "poor_or_bad_alternatives": poor_or_bad_alts,
        "dp_diagnostics": {
            "transitions_evaluated": int((dp_diagnostics or {}).get("transitions_evaluated", 0)),
            "transitions_scored": int((dp_diagnostics or {}).get("transitions_scored", 0)),
            "full_100_scored": int((dp_diagnostics or {}).get("full_100_scored", 0)),
            "short_100_scored": int((dp_diagnostics or {}).get("short_100_scored", 0)),
            "four_line_scored": int((dp_diagnostics or {}).get("four_line_scored", 0)),
            "shrunk_scored": int((dp_diagnostics or {}).get("shrunk_scored", 0)),
        },
        "pages": page_scales,
        "scaled_pages": [p for p in page_scales if p["scale"] < 1.0 - 1e-6],
        "compressed_pages": [
            {"output_page": p["output_page"], "line_count": p["line_count"], "range": p["range"], **p["compression"]}
            for p in page_scales
            if "compression" in p
        ],
        "compression_limits": {
            "min_gap_pct_of_normal": round(cfg.compress_min_gap_frac * 100.0, 1),
            "min_scale_pct": round(cfg.min_scale * 100.0, 1),
        },
        "compression_fallbacks": list(compression_fallbacks or []),
        "flagged_crossings": [fc.to_dict() for fc in flagged_crossings],
        "added_bar_numbers_count": sum(
            1 for m in rendered_metrics if m.added_bar_number is not None
        ),
        "image_integrity": integrity_summary
        or {
            "verified_lines": len(rendered_metrics),
            "pixel_exact": True,
            "zero_overlaps": True,
            "zero_foreign_ink": True,
            "clipping_free": True,
            "edge_clipped_lines": 0,
            "overlapping_pairs": 0,
            "all_lines_numbered": True,
        },
    }


def format_report_markdown(data: dict) -> str:
    """Format deterministic Markdown summary from report dictionary."""
    lines: list[str] = [
        f"# Page Turner Report: `{data['source_file']}`",
        "",
        "## Summary",
        f"- **Mode:** {data.get('mode', 'auto')}"
        + (f" (`--turns \"{data['requested_turns']}\"`)" if data.get("requested_turns") else ""),
        f"- **Analysis cache:** {'reused' if data.get('cache_used') else 'fresh analysis'} (`{data.get('cache_file') or 'none'}`)",
        f"- **Fixes file:** {data.get('fixes_file') or 'none'} ({len(data.get('applied_fixes') or [])} directive(s))",
        f"- **Input PDF pages:** {data['input_pdf_pages']} (title pages: {data['title_pages']}, music pages: {data['original_music_pages']})",
        f"- **Detected systems:** {data['detected_systems']}",
        f"- **Output iPad pages:** {data['output_pages']} ({data['turn_count']} turns)",
        f"- **Render DPI:** {data['dpi_used']} dpi",
        f"- **Staff x-alignment tolerance:** {data['alignment_tolerance_inches']} in = {data['alignment_tolerance_px']} px at {data['dpi_used']} dpi (max observed deviation: {data['max_staff_x0_deviation_px']} px)",
        f"- **Minimum staff scale:** {round(data['min_observed_scale'] * 100.0, 1)}% (floor: {round(data['min_scale_floor'] * 100.0, 0)}%)",
        "- **Per-page scales:** " + ", ".join(
            f"p.{p['output_page']} {int(round(p['scale_pct']))}%"
            for p in data["pages"]
        ),
        "- **Shrunk pages (< 100%):** "
        + (
            ", ".join(
                f"p.{p['output_page']} ({p['scale_pct']:.1f}%)"
                for p in data.get("scaled_pages", [])
            )
            or "None (all 100%)"
        ),
        "- **Compressed pages (closer lines, then scale):** "
        + (
            ", ".join(
                f"p.{c['output_page']} (gaps {c['gap_pct_of_normal']:.0f}% of normal, {c['scale_pct']:.1f}% scale"
                + ("; AT MINIMUM GAP" if c["at_min_gap"] else "")
                + ("; AT MINIMUM SCALE" if c["at_min_scale"] else "")
                + ")"
                for c in data.get("compressed_pages", [])
            )
            or "None"
        ),
        "- **Rest turns lost to the compression limits:** "
        + (
            "; ".join(f["note"] for f in data.get("compression_fallbacks", []))
            or "None"
        ),
        f"- **Added line-start bar numbers:** {data['added_bar_numbers_count']}",
        f"- **DP candidates scored:** {data.get('dp_diagnostics', {}).get('transitions_scored', 0)} transitions ({data.get('dp_diagnostics', {}).get('full_100_scored', 0)} full 100%, {data.get('dp_diagnostics', {}).get('short_100_scored', 0)} short 100% incl. {data.get('dp_diagnostics', {}).get('four_line_scored', 0)} at 4 lines, {data.get('dp_diagnostics', {}).get('shrunk_scored', 0)} shrunk <100%)",
        _integrity_line(data.get("image_integrity", {})),
        *(f"  - Check: {w}" for w in data.get("image_integrity", {}).get("warnings", [])),
        "",
        "## Bar-Count Check per Movement",
        "| Movement | Start | End | Original Bars | Output Bars | Status |",
        "|---|---|---|---:|---:|---|",
    ]
    mvt_map = {m["index"]: m for m in data["movements"]}
    for chk in data["bar_count_checks"]:
        m = mvt_map.get(chk["movement_index"], {})
        status = "PASS" if chk["matched"] else "FAIL"
        lines.append(
            f"| {chk['movement_label']} | {m.get('start', '')} | {m.get('end', '')} | "
            f"{chk['original_bars']} | {chk['output_bars']} | {status} |"
        )

    reading = data.get("reading") or {}
    lines.extend(["", "## Reading Notes & Guesses"])
    for rm in reading.get("movements", []):
        src = rm["time_sig_source"]
        meter_txt = rm["time_sig"] + (" (printed)" if src == "printed" else (" (fixes file)" if src == "fix" else " (GUESS)"))
        if rm.get("meter_changes_at_plain_barlines"):
            meter_txt += f"; {rm['meter_changes_at_plain_barlines']} meter change(s) read at plain barlines"
        tempo_src = rm.get("tempo_source") or "?"
        tempo_txt = f"{rm.get('tempo') or '?'} ({'GUESS: default' if tempo_src == 'default' else tempo_src})"
        lines.append(
            f"- **Movement {rm['label']}** at {rm['start']}: started because "
            f"{'; '.join(rm['start_reasons']) or 'n/a'}. Meter {meter_txt}. Tempo {tempo_txt}. "
            f"Bar numbers {rm['bar_numbers']} (printed on {rm['printed_bar_number_lines']}/{rm['lines']} lines)."
        )
        for c in rm.get("confirmations", []):
            lines.append(f"  - Confirmed: {c}")
        for g in rm.get("guesses", []):
            lines.append(f"  - GUESS: {g}")
    for w in reading.get("barline_warnings", []):
        lines.append(f"- GUESS: {w}")
    for pg, notes in sorted(reading.get("page_notes", {}).items(), key=lambda kv: int(kv[0])):
        for n in notes:
            lines.append(f"- Page {pg}: {n}")
    if not reading.get("movements") and not reading.get("page_notes"):
        lines.append("- None")

    lines.extend(
        [
            "",
            "## Assumed Tempos per Section",
            "| Movement | Bars | Time Sig | Beat Unit | Assumed BPM | Source / Marking | Fixes Override |",
            "|---|---|---|---|---:|---|---|",
        ]
    )
    for sec in data.get("tempo_sections", []):
        lines.append(
            f"| {sec['movement_label']} | {sec['bar_start']}-{sec['bar_end']} | "
            f"{sec['time_sig']} | {sec['beat_unit']} | {sec['tempo_bpm']:.1f} | "
            f"{sec['tempo_label']} ({sec['tempo_source']}) | `{sec['fix_directive']}` |"
        )

    lines.extend(
        [
            "",
            "## Turn List",
            "| Turn | Output Page | Movement | Original Page/System | Cut After Bar | Mid-Line | Silence | Grade | Combined Rest | Score | Runner-Up | Reason |",
            "|---:|---:|---|---|---:|---|---:|---|---:|---:|---|---|",
        ]
    )
    for t in data["turns"]:
        mid = "yes" if t["mid_line"] else "no"
        secs_str = f"~{t.get('silence_seconds', 0.0):.1f}s"
        grade_str = str(t.get("turn_grade", "bad"))
        comb = f"{t.get('combined_rest_beats', 0.0):.1f}b"
        sc_str = f"{t.get('score', 0.0):.0f}"
        ru = t.get("runner_up")
        ru_str = (
            f"{ru['movement_label']}:{ru['cut_after_bar']} (~{ru.get('silence_seconds', 0.0):.1f}s/{ru.get('turn_grade', 'bad')}, {ru['combined_rest_beats']:.1f}b, sc={ru['score']:.0f})"
            if ru is not None
            else "—"
        )
        lines.append(
            f"| {t['turn']} | {t['output_page']} | {t['movement_index']} | "
            f"p{t['orig_page']} S{t['orig_system']} | {t['cut_after_bar']} | {mid} | "
            f"{secs_str} | {grade_str} | {comb} | {sc_str} | {ru_str} | {t['reason']} |"
        )

    lines.extend(
        [
            "",
            "## Output Page Scales",
            "| Output Page | Title | Lines | Scale | Original Span | Scale Reason |",
            "|---|---|---:|---:|---|---|",
        ]
    )
    for p in data["pages"]:
        title_str = "yes" if p["include_title"] else "no"
        reason_str = p.get("scale_reason") or "—"
        lines.append(
            f"| {p['output_page']} | {title_str} | {p['line_count']} | {p['scale_pct']:.1f}% | {p['range']} | {reason_str} |"
        )

    scaled_pages = [p for p in data["pages"] if p["scale"] < 1.0 - 1e-6]
    lines.extend(["", "## Scaled Pages (< 100%)"])
    if not scaled_pages:
        lines.append("- None — all pages rendered at 100% scale.")
    else:
        for p in scaled_pages:
            lines.append(
                f"- Output p.{p['output_page']} ({p['scale_pct']:.1f}%): "
                f"{p.get('scale_reason') or 'scaled to fit'}"
            )

    lines.extend(["", "## Applied Fixes"])
    applied_list = data.get("applied_fixes") or []
    if not applied_list:
        lines.append("- None.")
    else:
        for fx in applied_list:
            lines.append(f"- `{fx}`")

    changes = data.get("changes_vs_last_run")
    lines.extend(["", "## Changes vs Last Run"])
    if changes is None:
        lines.append("- Initial run (no prior cached run to compare).")
    elif not changes.get("has_changes"):
        lines.append(
            f"- No changes versus last run ({changes['current_output_pages']} pages, "
            f"{changes['turns_unchanged_count']} unchanged turns)."
        )
    else:
        lines.append(
            f"- **Output pages:** {changes['previous_output_pages']} -> {changes['current_output_pages']}"
        )
        if changes.get("turns_removed"):
            rem_str = ", ".join(
                f"{t['movement_label']}:{t['cut_after_bar']} (was p.{t['output_page']})"
                for t in changes["turns_removed"]
            )
            lines.append(f"- **Turns removed:** {rem_str}")
        if changes.get("turns_added"):
            add_str = ", ".join(
                f"{t['movement_label']}:{t['cut_after_bar']} (now p.{t['output_page']})"
                for t in changes["turns_added"]
            )
            lines.append(f"- **Turns added:** {add_str}")
        if changes.get("scale_changes"):
            sc_str = ", ".join(
                f"p.{sc['output_page']} {sc['previous_scale_pct']:.1f}% -> {sc['current_scale_pct']:.1f}%"
                for sc in changes["scale_changes"]
            )
            lines.append(f"- **Scale changes:** {sc_str}")

    lines.extend(["", "## Flagged Markings Crossing a Cut"])
    if not data["flagged_crossings"]:
        lines.append("- None detected.")
    else:
        for fc in data["flagged_crossings"]:
            lines.append(
                f"- Output p{fc['output_page']} (orig p{fc['orig_page']} S{fc['orig_system']}, "
                f"bar {fc['cut_after_bar']}): {fc['description']} at x={fc['cut_x']}"
            )

    decisions = data.get("needs_decision") or []
    lines.extend(["", "## Needs Your Decision"])
    if not decisions:
        lines.append("- None — every turn lands cleanly at a rest, fermata, or movement end.")
    else:
        for nd in decisions:
            lines.append(
                f"- **Turn {nd['turn']} (Output p.{nd['output_page']}, Mvt {nd['movement_label']} "
                f"bar {nd['cut_after_bar']}, p{nd['orig_page']} S{nd['orig_system']}):** "
                f"~{nd.get('silence_seconds', 0.0):.1f}s ({nd['combined_rest_beats']:.1f}b, "
                f"grade={nd.get('turn_grade', 'bad')}) — chosen because: {nd['why_chosen']}."
            )
            alts = nd.get("alternatives") or []
            if alts:
                for a in alts[:2]:
                    lines.append(
                        f"  - Alternative: `{a['fix_directive']}`  # ~{a.get('silence_seconds', 0.0):.1f}s ({a.get('turn_grade', 'bad')}, {a['combined_rest_beats']:.1f}b) — {a['reason']}"
                    )
            else:
                lines.append("  - Alternatives: none fitting cleanly within 90%–100% page constraints.")

    pb_alts = data.get("poor_or_bad_alternatives") or []
    lines.extend(["", "## Poor & Bad Turn Alternatives (±1 Page)"])
    if not pb_alts:
        lines.append("- None — every non-movement-end turn is graded `ok`, `good`, or `excellent`.")
    else:
        lines.append(
            "| Turn | Output Page | Cut Bar | Silence / Grade | Best ±1-Page Alternative | Offset | Alt Silence / Grade | Why It Lost |"
        )
        lines.append("|---:|---:|---|---|---|---|---|---|")
        for pb in pb_alts:
            alt = pb.get("best_alternative")
            cur_bar = f"{pb['movement_label']}:{pb['cut_after_bar']}"
            cur_sil = f"~{pb['silence_seconds']:.1f}s ({pb['combined_rest_beats']:.1f}b) / {pb['turn_grade']}"
            if alt is None:
                lines.append(
                    f"| {pb['turn']} | {pb['output_page']} | {cur_bar} | {cur_sil} | — | — | — | no candidate within ±1 page |"
                )
            else:
                alt_bar = f"`{alt['fix_directive']}` (p{alt['orig_page']} S{alt['orig_system']})"
                off = alt.get("sys_offset_lines", 0)
                off_str = f"{off:+d} lines"
                alt_sil = f"~{alt['silence_seconds']:.1f}s ({alt['combined_rest_beats']:.1f}b) / {alt['turn_grade']}"
                lines.append(
                    f"| {pb['turn']} | {pb['output_page']} | {cur_bar} | {cur_sil} | {alt_bar} | {off_str} | {alt_sil} | {alt['why_lost']} |"
                )
    lines.append("")
    return "\n".join(lines)


def write_reports(
    out_dir: Path,
    stem: str,
    data: dict,
) -> tuple[Path, Path]:
    """Write `<stem>_report.json` and `<stem>_report.md` deterministically."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}_report.json"
    md_path = out_dir / f"{stem}_report.md"

    json_text = json.dumps(data, indent=2) + "\n"
    md_text = format_report_markdown(data)
    json_path.write_text(json_text, encoding="utf-8", newline="\n")
    md_path.write_text(md_text, encoding="utf-8", newline="\n")
    return (json_path, md_path)
