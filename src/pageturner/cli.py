"""CLI entry point and deterministic pipeline orchestration."""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

from pageturner.barlines import (
    detect_printed_bar_number_presence,
    detect_printed_system_bar_number,
    detect_system_barlines,
    reconcile_movements_and_bar_numbers,
)
from pageturner.barnumbers import measure_bar_number_style
from pageturner.compress import restack_shrunk_pages
from pageturner.cache import (
    cache_path_for,
    compute_file_sha256,
    load_analysis_cache,
    save_analysis_cache,
)
from pageturner.check import BarCountMismatchError, verify_bar_counts
from pageturner.config import Config
from pageturner.fixes import (
    FixesError,
    apply_tempo_overrides,
    parse_fixes_file,
    resolve_fixes,
    resolve_fixes_path,
    time_overrides_from_fixes,
)
from pageturner.integrity import ImageIntegrityError
from pageturner.layout import MissingClefKeyHeaderError, compose_output_pdf
from pageturner.preprocess import preprocess_pages
from pageturner.render import render_pdf, resolve_input_pdf
from pageturner.report import build_report_data, write_reports
from pageturner.staffs import detect_all_systems
from pageturner.symbols import TimeSignatureError, analyze_systems_symbols
from pageturner.turns import (
    ManualTurnError,
    MinimumLinesPerPageError,
    TurnPlacementError,
    plan_manual_pages,
    plan_pages,
    verify_min_lines_per_page,
    verify_turns_inside_silence,
)


def run_pipeline(
    input_pdf: str | Path | None = None,
    out_dir: str | Path = "out",
    dpi: str | int = "auto",
    min_scale: float = 0.90,
    private_dir: str | Path | None = None,
    turns: str | None = None,
    fixes: str | Path | None = None,
    cfg: Config | None = None,
    include_footer: bool = True,
    include_bar_numbers: bool | None = None,
    details_out: dict | None = None,
) -> dict:
    """Execute pipeline Steps 1-6 end-to-end (reusing analysis cache when source PDF is unchanged)."""
    base_cfg = cfg or Config()
    active_cfg = Config(
        **{
            **base_cfg.__dict__,
            "dpi": dpi,
            "min_scale": float(min_scale),
            "include_bar_numbers": (
                base_cfg.include_bar_numbers
                if include_bar_numbers is None
                else bool(include_bar_numbers)
            ),
        }
    )

    pdf_path = resolve_input_pdf(input_pdf, private_dir=private_dir, cfg=active_cfg)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stem = pdf_path.stem

    is_manual = turns is not None and turns.strip() != ""
    if is_manual and fixes is not None:
        raise FixesError("Cannot combine --turns with --fixes; use either --turns or a fixes file.")

    fixes_path = None if is_manual else resolve_fixes_path(out_path, pdf_path, fixes)
    parsed_fixes = parse_fixes_file(fixes_path) if fixes_path is not None else None

    time_overrides = time_overrides_from_fixes(parsed_fixes)
    source_sha256 = compute_file_sha256(pdf_path)
    c_path = cache_path_for(out_path, stem)
    cached = load_analysis_cache(
        c_path,
        source_sha256=source_sha256,
        dpi_arg=str(active_cfg.dpi),
        cfg=active_cfg,
        time_overrides=time_overrides,
    )

    # Step 1a: Render source PDF pages (needed for image crops even on cache hit), then clean
    # dirty scans (deterministic, so a cache hit sees the same pixels)
    pages = render_pdf(pdf_path, dpi=active_cfg.dpi, cfg=active_cfg)
    preprocess_pages(pages, cfg=active_cfg)

    if cached is not None:
        cache_used = True
        title_page_set = cached["title_pages"]
        for page in pages:
            page.is_title_page = page.page_number in title_page_set
            for note in cached.get("page_notes", {}).get(page.page_number, []):
                if note not in page.notes:
                    page.notes.append(note)
        systems = cached["systems"]
        movements = cached["movements"]
        previous_run = cached["previous_run"]
        header_library = {}
        ownership_map = None
    else:
        cache_used = False
        previous_run = None
        # Step 1b: Detect systems / title page (capturing per-page ownership once)
        ownership_map = {}
        systems = detect_all_systems(pages, cfg=active_cfg, ownership_out=ownership_map)
        for page in pages:
            if page.is_title_page and page.music_like_ink:
                page.notes.append(
                    "no staves could be read, but the page looks like music (ink across many "
                    "rows): it is left out of the output; check this page of the original"
                )
        if not systems:
            raise RuntimeError(f"No musical systems detected in {pdf_path.name}")

        # Step 2a: Detect barlines and printed system-start bar numbers
        page_map = {p.page_number: p for p in pages}
        for sys in systems:
            page = page_map[sys.orig_page]
            own = ownership_map[sys.orig_page]
            local_k = sys.orig_system - 1
            sys.barlines = detect_system_barlines(page, sys, cfg=active_cfg)
            pnum, _, p_bbox = detect_printed_system_bar_number(page, sys, cfg=active_cfg)
            sys.printed_bar_number = pnum
            sys.printed_bar_number_bbox = p_bbox
            has_vis, vis_bbox = detect_printed_bar_number_presence(
                page, sys, owner_map=own.owner_map, local_idx=local_k
            )
            sys.has_printed_bar_number = has_vis
            if sys.printed_bar_number_bbox is None and vis_bbox is not None:
                sys.printed_bar_number_bbox = vis_bbox

        # Step 3: Detect symbols, rests, holds, beams, clefs, key signatures
        header_library = analyze_systems_symbols(
            pages, systems, cfg=active_cfg, time_overrides=time_overrides
        )

        # Step 2b: Reconcile movements and exact bar numbers
        movements = reconcile_movements_and_bar_numbers(pages, systems)

    resolved_fixes = (
        resolve_fixes(parsed_fixes, systems, movements, previous_run, c_path.name)
        if parsed_fixes is not None
        else None
    )
    planning_systems = (
        apply_tempo_overrides(systems, resolved_fixes.tempo_overrides)
        if (resolved_fixes is not None and resolved_fixes.tempo_overrides)
        else systems
    )

    # Step 4: Score barline candidates and plan pages via DP or manual turns
    dp_diagnostics: dict[str, int] = {}
    compression_fallbacks: list[dict] = []
    if is_manual:
        assert turns is not None
        pm_kwargs: dict = {"turns_spec": turns, "cfg": active_cfg}
        if "dp_diagnostics_out" in inspect.signature(plan_manual_pages).parameters:
            pm_kwargs["dp_diagnostics_out"] = dp_diagnostics
        page_plans = plan_manual_pages(pages, planning_systems, movements, **pm_kwargs)
    else:
        pp_kwargs: dict = {"cfg": active_cfg}
        if resolved_fixes is not None:
            pp_kwargs["fixes"] = resolved_fixes
        if "dp_diagnostics_out" in inspect.signature(plan_pages).parameters:
            pp_kwargs["dp_diagnostics_out"] = dp_diagnostics
        if "compression_fallbacks_out" in inspect.signature(plan_pages).parameters:
            pp_kwargs["compression_fallbacks_out"] = compression_fallbacks
        if ownership_map is not None and "ownership_by_page" in inspect.signature(plan_pages).parameters:
            pp_kwargs["ownership_by_page"] = ownership_map
        page_plans = plan_pages(pages, planning_systems, movements, **pp_kwargs)

    # Least compression: pages the planner shrank with box spacing are re-laid by ink outline
    # when that needs less scaling. Turns and line content stay exactly as planned.
    music_pg = [p for p in pages if not p.is_title_page] or pages
    bn_style = measure_bar_number_style(planning_systems, pages=pages)
    restack_shrunk_pages(
        page_plans,
        pages,
        planning_systems,
        float(music_pg[0].height),
        active_cfg,
        bar_number_box=(bn_style.dx_s, bn_style.dy_above_y0_s, bn_style.font_height_s),
    )

    allow_short_explicit = bool(
        is_manual or (resolved_fixes is not None and bool(resolved_fixes.forced_cuts))
    )
    verify_min_lines_per_page(
        page_plans,
        planning_systems,
        cfg=active_cfg,
        allow_explicit_short_pages=allow_short_explicit,
    )

    explicit_cuts: set[tuple[int, int]] = set()
    if is_manual:
        for pl in page_plans:
            if pl.turn_after is not None and "manual" in (pl.turn_after.flags or ()):
                explicit_cuts.add((pl.turn_after.movement_index, pl.turn_after.cut_after_bar))
    if resolved_fixes is not None:
        explicit_cuts.update(resolved_fixes.forced_cuts)
    verify_turns_inside_silence(
        page_plans,
        planning_systems,
        movements,
        allow_explicit_cuts=explicit_cuts or None,
    )

    # Pre-render bar-count check (fail loudly before writing output PDF). Disagreements between
    # the two barline readers on an original line are reading guesses: reported, not fatal.
    reading_warnings: list[str] = []
    verify_bar_counts(
        planning_systems, page_plans, movements, pages=pages, reading_warnings=reading_warnings
    )

    # Step 5 & 6a: Compose output PDF, verify pixel-exact integrity, and render missing bar numbers
    out_pdf_path = out_path / f"{stem}_ipad.pdf"
    integrity_summary: dict = {}
    rendered_metrics, flagged_crossings, max_x_dev_px = compose_output_pdf(
        pages=pages,
        systems=planning_systems,
        page_plans=page_plans,
        header_library=header_library,
        out_pdf_path=out_pdf_path,
        cfg=active_cfg,
        integrity_out=integrity_summary,
        ownership_by_page=ownership_map,
        include_footer=include_footer,
    )

    # Step 6b: Independent post-render bar-count verification
    bar_checks = verify_bar_counts(
        planning_systems,
        page_plans,
        movements,
        rendered_metrics=rendered_metrics,
        pages=pages,
        reading_warnings=reading_warnings,
    )

    # Step 6c: Build & write deterministic JSON + Markdown reports
    report_data = build_report_data(
        source_name=pdf_path.name,
        pages=pages,
        systems=planning_systems,
        movements=movements,
        page_plans=page_plans,
        rendered_metrics=rendered_metrics,
        bar_checks=bar_checks,
        flagged_crossings=flagged_crossings,
        max_x_dev_px=max_x_dev_px,
        cfg=active_cfg,
        mode="manual" if is_manual else "auto",
        requested_turns=turns if is_manual else None,
        cache_used=cache_used,
        cache_file=c_path.name,
        fixes_file=fixes_path.name if fixes_path is not None else None,
        applied_fixes=resolved_fixes.applied_lines if resolved_fixes is not None else None,
        previous_run=previous_run,
        integrity_summary=integrity_summary,
        dp_diagnostics=dp_diagnostics,
        compression_fallbacks=compression_fallbacks,
    )
    if reading_warnings:
        report_data["reading"]["barline_warnings"] = list(reading_warnings)
        report_data["reading"]["guess_count"] += len(reading_warnings)
    json_path, md_path = write_reports(out_path, stem, report_data)
    save_analysis_cache(
        cache_path=c_path,
        source_path=pdf_path,
        source_sha256=source_sha256,
        dpi_arg=str(active_cfg.dpi),
        dpi_used=report_data["dpi_used"],
        pages=pages,
        systems=systems,
        movements=movements,
        page_plans=page_plans,
        report_data=report_data,
        cfg=active_cfg,
        time_overrides=time_overrides,
    )
    report_data["output_pdf"] = str(out_pdf_path)
    report_data["report_json"] = str(json_path)
    report_data["report_md"] = str(md_path)
    report_data["cache_path"] = str(c_path)
    if details_out is not None:
        details_out.update(
            {
                "pages": pages,
                "systems": planning_systems,
                "movements": movements,
                "ownership_by_page": ownership_map,
                "page_plans": page_plans,
                "rendered_metrics": rendered_metrics,
                "flagged_crossings": flagged_crossings,
                "bn_style": bn_style,
                "reading_warnings": list(reading_warnings),
                "page_h": float(music_pg[0].height),
            }
        )
    return report_data


def _parse_dpi(val: str) -> str | int:
    if val.lower() == "auto":
        return "auto"
    return int(val)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `pageturner`."""
    parser = argparse.ArgumentParser(
        prog="pageturner",
        description="Repaginate clean printed string-part PDFs for iPad portrait page turns.",
    )
    parser.add_argument(
        "input_pdf",
        nargs="?",
        default=None,
        help="Input PDF path (optional; defaults to searching $PAGE_TURNER_PRIVATE_DIR).",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory (write inside gitignored out/).",
    )
    parser.add_argument(
        "--dpi",
        default="auto",
        help="Render DPI ('auto' uses native scan DPI or 300 for vector PDFs).",
    )
    parser.add_argument(
        "--min-scale",
        type=float,
        default=0.90,
        help="Minimum allowed staff scale factor (default: 0.90).",
    )
    parser.add_argument(
        "--turns",
        default=None,
        help=(
            "Manual mode: comma-separated page-start bars for pages 2+ "
            "(e.g. '51,78,132' or 'II:51,104')."
        ),
    )
    parser.add_argument(
        "--fixes",
        default=None,
        help=(
            "Path to optional fixes file (<name>.fixes.txt). "
            "'page starts at I:127' makes bar 127 the first bar of the new page. "
            "Older lines 'turn after I:126' still mean that same turn."
        ),
    )
    parser.add_argument(
        "--bar-numbers",
        action="store_true",
        help="Stamp missing bar numbers onto output lines.",
    )
    parser.add_argument(
        "--no-bar-numbers",
        action="store_true",
        help="Do not stamp missing bar numbers onto output lines (default).",
    )
    args = parser.parse_args(argv)

    try:
        dpi_val = _parse_dpi(args.dpi)
        report = run_pipeline(
            input_pdf=args.input_pdf,
            out_dir=args.out_dir,
            dpi=dpi_val,
            min_scale=args.min_scale,
            turns=args.turns,
            fixes=args.fixes,
            include_bar_numbers=bool(args.bar_numbers and not args.no_bar_numbers),
        )
    except BarCountMismatchError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except MissingClefKeyHeaderError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    except ManualTurnError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 4
    except FixesError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 5
    except ImageIntegrityError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 6
    except TimeSignatureError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 7
    except MinimumLinesPerPageError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 8
    except TurnPlacementError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 9
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"Wrote {report['output_pdf']} ({report['output_pages']} pages, "
        f"{report['turn_count']} turns, dpi={report['dpi_used']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
