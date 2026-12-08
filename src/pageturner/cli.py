"""CLI entry point and deterministic pipeline orchestration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pageturner.barlines import (
    detect_printed_system_bar_number,
    detect_system_barlines,
    reconcile_movements_and_bar_numbers,
)
from pageturner.check import BarCountMismatchError, verify_bar_counts
from pageturner.config import Config
from pageturner.layout import MissingClefKeyHeaderError, compose_output_pdf
from pageturner.render import render_pdf, resolve_input_pdf
from pageturner.report import build_report_data, write_reports
from pageturner.staffs import detect_all_systems
from pageturner.symbols import analyze_systems_symbols
from pageturner.turns import ManualTurnError, plan_manual_pages, plan_pages


def run_pipeline(
    input_pdf: str | Path | None = None,
    out_dir: str | Path = "out",
    dpi: str | int = "auto",
    min_scale: float = 0.90,
    private_dir: str | Path | None = None,
    turns: str | None = None,
    cfg: Config | None = None,
) -> dict:
    """Execute pipeline Steps 1-6 end-to-end and return report dictionary."""
    base_cfg = cfg or Config()
    active_cfg = Config(
        **{
            **base_cfg.__dict__,
            "dpi": dpi,
            "min_scale": float(min_scale),
        }
    )

    pdf_path = resolve_input_pdf(input_pdf, private_dir=private_dir, cfg=active_cfg)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stem = pdf_path.stem

    # Step 1: Render and detect systems / title page
    pages = render_pdf(pdf_path, dpi=active_cfg.dpi, cfg=active_cfg)
    systems = detect_all_systems(pages, cfg=active_cfg)
    if not systems:
        raise RuntimeError(f"No musical systems detected in {pdf_path.name}")

    # Step 2a: Detect barlines and printed system-start bar numbers
    page_map = {p.page_number: p for p in pages}
    for sys in systems:
        page = page_map[sys.orig_page]
        sys.barlines = detect_system_barlines(page, sys, cfg=active_cfg)
        pnum, _, p_bbox = detect_printed_system_bar_number(page, sys, cfg=active_cfg)
        sys.printed_bar_number = pnum
        sys.printed_bar_number_bbox = p_bbox

    # Step 3: Detect symbols, rests, holds, beams, clefs, key signatures
    header_library = analyze_systems_symbols(pages, systems, cfg=active_cfg)

    # Step 2b: Reconcile movements and exact bar numbers
    movements = reconcile_movements_and_bar_numbers(pages, systems)

    # Step 4: Score barline candidates and plan pages via DP or manual turns
    is_manual = turns is not None and turns.strip() != ""
    if is_manual:
        assert turns is not None
        page_plans = plan_manual_pages(
            pages, systems, movements, turns_spec=turns, cfg=active_cfg
        )
    else:
        page_plans = plan_pages(pages, systems, movements, cfg=active_cfg)

    # Pre-render bar-count check (fail loudly before writing output PDF)
    verify_bar_counts(systems, page_plans, movements)

    # Step 5 & 6a: Compose output PDF and render missing bar numbers
    out_pdf_path = out_path / f"{stem}_ipad.pdf"
    rendered_metrics, flagged_crossings, max_x_dev_px = compose_output_pdf(
        pages=pages,
        systems=systems,
        page_plans=page_plans,
        header_library=header_library,
        out_pdf_path=out_pdf_path,
        cfg=active_cfg,
    )

    # Step 6b: Independent post-render bar-count verification
    bar_checks = verify_bar_counts(
        systems, page_plans, movements, rendered_metrics=rendered_metrics
    )

    # Step 6c: Build & write deterministic JSON + Markdown reports
    report_data = build_report_data(
        source_name=pdf_path.name,
        pages=pages,
        systems=systems,
        movements=movements,
        page_plans=page_plans,
        rendered_metrics=rendered_metrics,
        bar_checks=bar_checks,
        flagged_crossings=flagged_crossings,
        max_x_dev_px=max_x_dev_px,
        cfg=active_cfg,
        mode="manual" if is_manual else "auto",
        requested_turns=turns if is_manual else None,
    )
    json_path, md_path = write_reports(out_path, stem, report_data)
    report_data["output_pdf"] = str(out_pdf_path)
    report_data["report_json"] = str(json_path)
    report_data["report_md"] = str(md_path)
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
    args = parser.parse_args(argv)

    try:
        dpi_val = _parse_dpi(args.dpi)
        report = run_pipeline(
            input_pdf=args.input_pdf,
            out_dir=args.out_dir,
            dpi=dpi_val,
            min_scale=args.min_scale,
            turns=args.turns,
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
