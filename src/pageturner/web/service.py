"""Thin session and layout service reusing Page Turner's CLI/engine pipeline."""

from __future__ import annotations

import json
import re
import secrets
from pathlib import Path
from typing import Any

import pymupdf

from pageturner.cache import (
    cache_path_for,
    compute_file_sha256,
    load_analysis_cache,
)
from pageturner.check import BarCountMismatchError
from pageturner.cli import run_pipeline
from pageturner.config import Config
from pageturner.fixes import FixesError, parse_fixes_file
from pageturner.integrity import ImageIntegrityError
from pageturner.models import Movement, System, TurnCandidate
from pageturner.turns import (
    ManualTurnError,
    MinimumLinesPerPageError,
    TurnPlacementError,
    _slice_system_span,
    build_turn_candidates,
    compute_page_fit,
)
from pageturner.web.bar_refs import _format_confirmation, parse_bar_reference

_RE_SESSION_ID = re.compile(r"^[a-f0-9]{12,32}$")
_RE_SAFE_STEM = re.compile(r"[^A-Za-z0-9._-]+")


class SessionNotFoundError(FileNotFoundError):
    """Raised when a requested session id or file does not exist."""


def _sanitize_pdf_name(filename: str | None) -> tuple[str, str]:
    base = Path(filename or "score.pdf").name
    stem = Path(base).stem or "score"
    safe_stem = _RE_SAFE_STEM.sub("_", stem).strip("._") or "score"
    return (base, safe_stem)


def _compute_ref_page_height_px(pdf_path: Path, dpi_used: float, title_pages: set[int]) -> float:
    dpi_int = max(36, int(round(dpi_used)))
    with pymupdf.open(str(pdf_path)) as doc:
        ref_idx = 0
        for idx in range(len(doc)):
            if (idx + 1) not in title_pages:
                ref_idx = idx
                break
        pix = doc[ref_idx].get_pixmap(dpi=dpi_int, colorspace=pymupdf.csGRAY)
        return float(pix.height)


def _format_fixes_text(
    cuts: list[tuple[int, int]],
    mvt_labels: dict[int, str],
    *,
    locked_cuts: set[tuple[int, int]] | None = None,
    forbidden_cuts: list[tuple[int, int]] | set[tuple[int, int]] | None = None,
    preserved_directives: list[str] | None = None,
) -> str:
    lines: list[str] = ["# Page Turner turns sidecar (.fixes.txt format)"]
    locked = locked_cuts or set()
    for mvt_idx, bar in cuts:
        lbl = mvt_labels.get(mvt_idx, str(mvt_idx))
        suffix = "  # locked" if (mvt_idx, bar) in locked else ""
        lines.append(f"turn after {lbl}:{bar}{suffix}")
    for mvt_idx, bar in sorted(set(forbidden_cuts or ())):
        lbl = mvt_labels.get(mvt_idx, str(mvt_idx))
        lines.append(f"no turn after {lbl}:{bar}")
    for line in preserved_directives or []:
        lines.append(line)
    return "\n".join(lines) + "\n"


def _collect_warnings(report: dict[str, Any], bar_checks: list[dict[str, Any]]) -> list[str]:
    warnings: list[str] = []
    for chk in bar_checks:
        if not chk.get("matched", False) or chk.get("output_bars") != chk.get("original_bars"):
            warnings.append(
                f"Bar-count mismatch in Movement {chk.get('movement_label', '?')}: "
                f"original has {chk.get('original_bars')} bars, output has {chk.get('output_bars')} bars."
            )
    for sec in report.get("tempo_sections", []):
        for g in sec.get("guesses", []):
            if g not in warnings:
                warnings.append(str(g))
    for fc in report.get("flagged_crossings", []):
        warnings.append(
            f"Barline crossing check at p{fc.get('orig_page')} S{fc.get('orig_system')} "
            f"(output p{fc.get('output_page')}): {fc.get('description', 'ink crosses cut')}"
        )
    turns_by_key = {
        (str(t.get("movement_label", "")), int(t.get("cut_after_bar", -1))): t
        for t in report.get("turns", [])
        if t.get("cut_after_bar") is not None
    }
    pages_by_no = {
        int(p.get("output_page", -1)): p
        for p in report.get("pages", [])
        if p.get("output_page") is not None
    }
    for nd in report.get("needs_decision", []):
        m_lbl = str(nd.get("movement_label", "?"))
        bar = nd.get("cut_after_bar")
        turn_obj = turns_by_key.get((m_lbl, int(bar))) if bar is not None else None
        out_p = nd.get("output_page")
        page_obj = pages_by_no.get(int(out_p)) if out_p is not None else None

        secs = float(nd.get("silence_seconds", 0.0) or 0.0)
        grade = str(nd.get("turn_grade") or (turn_obj or {}).get("turn_grade") or "poor")
        flags = set(nd.get("flags") or (turn_obj or {}).get("flags") or [])
        mid_line = bool(
            nd["mid_line"]
            if "mid_line" in nd
            else (turn_obj or {}).get("mid_line", False)
        )
        scale = float(
            nd["scale"]
            if "scale" in nd and nd["scale"] is not None
            else (page_obj or {}).get("scale", 1.0)
        )
        raw_reason = str(
            nd.get("why_chosen")
            or nd.get("reason")
            or (turn_obj or {}).get("reason")
            or ""
        ).strip()

        parts: list[str] = [p.strip() for p in raw_reason.split(";") if p.strip()]
        seen_lower = "; ".join(parts).lower()

        extra_factors: list[str] = []
        if "slur_crossing" in flags and "slur" not in seen_lower:
            extra_factors.append("slur/tie crosses turn")
        if "pickup_last_beat" in flags and "pickup" not in seen_lower:
            extra_factors.append("pickup in last beat")
        if "busy_running" in flags and "running" not in seen_lower and "busy" not in seen_lower:
            extra_factors.append("busy running passage")
        if mid_line and "mid-line" not in seen_lower and "mid_line" not in seen_lower:
            extra_factors.append("mid-line cut")
        if scale < 0.999 and "scale" not in seen_lower:
            extra_factors.append(f"page scaled to {round(scale * 100)}%")

        for ef in extra_factors:
            parts.append(ef)

        if not parts:
            if secs < 2.0:
                parts.append("no rest at barline" if secs < 0.1 else f"short rest ({secs:.1f}s)")
            else:
                parts.append("turn grade lowered by engraving hazard")

        reason_text = "; ".join(parts)
        if secs >= 2.0:
            warnings.append(
                f"Turn warning after {m_lbl}:{bar} ({secs:.1f}s rest, graded {grade}) — {reason_text}"
            )
        else:
            prefix = "Bad turn" if grade == "bad" else "Poor turn"
            warnings.append(
                f"{prefix} after {m_lbl}:{bar} ({secs:.1f}s rest, graded {grade}) — {reason_text}"
            )
    return warnings


class SessionManager:
    """Manages local gitignored session directories, engine cache reuse, and turn history."""

    def __init__(self, work_dir: Path, cfg: Config | None = None) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg or Config()

    def _session_dir(self, session_id: str) -> Path:
        if not _RE_SESSION_ID.match(session_id or ""):
            raise SessionNotFoundError(f"Unknown session: {session_id}")
        sdir = self.work_dir / session_id
        if not sdir.is_dir() or not (sdir / "state.json").is_file():
            raise SessionNotFoundError(f"Session not found: {session_id}")
        return sdir

    def _load_state(self, sdir: Path) -> dict[str, Any]:
        return json.loads((sdir / "state.json").read_text(encoding="utf-8"))

    def _save_state(self, sdir: Path, state: dict[str, Any]) -> None:
        (sdir / "state.json").write_text(
            json.dumps(state, indent=2) + "\n", encoding="utf-8"
        )

    def _load_report(self, sdir: Path, stem: str) -> dict[str, Any]:
        rep_path = sdir / f"{stem}_report.json"
        return json.loads(rep_path.read_text(encoding="utf-8"))

    def _load_cached_analysis(
        self, sdir: Path, stem: str, pdf_path: Path
    ) -> tuple[list[System], list[Movement], set[int]]:
        sha = compute_file_sha256(pdf_path)
        c_path = cache_path_for(sdir, stem)
        cached = load_analysis_cache(
            c_path,
            source_sha256=sha,
            dpi_arg=str(self.cfg.dpi),
            cfg=self.cfg,
        )
        if cached is None:
            raise RuntimeError("Analysis cache missing or invalidated; re-upload the PDF.")
        return (cached["systems"], cached["movements"], cached["title_pages"])

    def _build_payload(
        self,
        session_id: str,
        report: dict[str, Any],
        state: dict[str, Any],
        *,
        confirmation: str | None = None,
    ) -> dict[str, Any]:
        fixed_set = {(int(m), int(b)) for m, b in state.get("fixed_turns", [])}
        turns_by_page = {int(t["output_page"]): t for t in report.get("turns", [])}
        turns_out: list[dict[str, Any]] = []
        for t in report.get("turns", []):
            key = (int(t["movement_index"]), int(t["cut_after_bar"]))
            turns_out.append(
                {
                    "turn": int(t["turn"]),
                    "output_page": int(t["output_page"]),
                    "movement_index": int(t["movement_index"]),
                    "movement_label": str(t["movement_label"]),
                    "orig_page": int(t["orig_page"]),
                    "orig_system": int(t["orig_system"]),
                    "cut_after_bar": int(t["cut_after_bar"]),
                    "next_start_movement": int(t["next_start_movement"]),
                    "next_start_bar": int(t["next_start_bar"]),
                    "mid_line": bool(t["mid_line"]),
                    "silence_seconds": round(float(t.get("silence_seconds", 0.0)), 2),
                    "combined_rest_beats": round(float(t.get("combined_rest_beats", 0.0)), 2),
                    "turn_grade": str(t.get("turn_grade", "bad")),
                    "score": round(float(t.get("score", 0.0)), 2),
                    "reason": str(t.get("reason", "")),
                    "locked": key in fixed_set,
                }
            )
        turns_out_by_page = {t["output_page"]: t for t in turns_out}

        pages_out: list[dict[str, Any]] = []
        for p in report.get("pages", []):
            p_no = int(p["output_page"])
            pages_out.append(
                {
                    "output_page": p_no,
                    "line_count": int(p["line_count"]),
                    "scale": float(p["scale"]),
                    "scale_pct": round(float(p["scale"]) * 100.0, 1),
                    "scale_reason": str(p.get("scale_reason", "")),
                    "system_gap_px": float(p.get("system_gap_px", 0.0)),
                    "bar_span": str(p.get("bar_span", "")),
                    "range": str(p.get("range", "")),
                    "turn_after": turns_out_by_page.get(p_no) or turns_by_page.get(p_no),
                    "image_url": f"/api/sessions/{session_id}/pages/{p_no}.png",
                }
            )

        bar_checks = list(report.get("bar_count_checks", []))
        bar_count_ok = bool(bar_checks) and all(
            bool(c.get("matched")) and c.get("output_bars") == c.get("original_bars")
            for c in bar_checks
        )
        warnings = _collect_warnings(report, bar_checks)

        fixed_list = state.get("fixed_turns", [])
        forbidden_list = state.get("forbidden_turns", [])
        extra_list = state.get("extra_directives", [])
        has_overrides = bool(fixed_list or forbidden_list or extra_list)
        return {
            "session_id": session_id,
            "filename": str(state.get("filename", report.get("source_file", "score.pdf"))),
            "mode": str(state.get("mode", "auto")),
            "output_pages": int(report["output_pages"]),
            "turn_count": int(report["turn_count"]),
            "min_observed_scale": float(report.get("min_observed_scale", 1.0)),
            "min_scale_floor": float(report.get("min_scale_floor", self.cfg.min_scale)),
            "movements": list(report.get("movements", [])),
            "pages": pages_out,
            "turns": turns_out,
            "fixed_turns": [
                {"movement_index": int(m), "bar": int(b)}
                for m, b in fixed_list
            ],
            "forbidden_turns": [
                {"movement_index": int(m), "bar": int(b)}
                for m, b in forbidden_list
            ],
            "has_overrides": has_overrides,
            "can_undo": len(state.get("history", [])) > 0,
            "undo_steps": len(state.get("history", [])),
            "bar_count_checks": bar_checks,
            "bar_count_ok": bar_count_ok,
            "warnings": warnings,
            "confirmation": confirmation,
        }

    def create_session(self, pdf_bytes: bytes, filename: str | None = None) -> dict[str, Any]:
        orig_name, safe_stem = _sanitize_pdf_name(filename)
        session_id = secrets.token_hex(8)
        sdir = self.work_dir / session_id
        sdir.mkdir(parents=True, exist_ok=True)
        pdf_path = sdir / f"{safe_stem}.pdf"
        pdf_path.write_bytes(pdf_bytes)

        rep = run_pipeline(
            input_pdf=pdf_path,
            out_dir=sdir,
            dpi=self.cfg.dpi,
            min_scale=self.cfg.min_scale,
            include_footer=False,
        )
        _systems, _movements, title_pages = self._load_cached_analysis(sdir, safe_stem, pdf_path)
        page_h_px = _compute_ref_page_height_px(pdf_path, rep["dpi_used"], title_pages)

        state: dict[str, Any] = {
            "session_id": session_id,
            "stem": safe_stem,
            "filename": orig_name,
            "mode": "auto",
            "page_h_px": page_h_px,
            "fixed_turns": [],
            "forbidden_turns": [],
            "extra_directives": [],
            "history": [],
        }
        self._save_state(sdir, state)
        return self._build_payload(session_id, rep, state)

    def get_session(self, session_id: str) -> dict[str, Any]:
        sdir = self._session_dir(session_id)
        state = self._load_state(sdir)
        rep = self._load_report(sdir, state["stem"])
        return self._build_payload(session_id, rep, state)

    def render_page_png(self, session_id: str, page_num: int, dpi: int = 150) -> bytes:
        sdir = self._session_dir(session_id)
        state = self._load_state(sdir)
        pdf_path = sdir / f"{state['stem']}_ipad.pdf"
        if not pdf_path.is_file():
            raise SessionNotFoundError("Rendered output PDF not found.")
        with pymupdf.open(str(pdf_path)) as doc:
            if page_num < 1 or page_num > len(doc):
                raise SessionNotFoundError(f"Output page {page_num} does not exist.")
            pix = doc[page_num - 1].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
            return pix.tobytes("png")

    def get_pdf_download_path(self, session_id: str) -> tuple[Path, str, dict[str, Any]]:
        sdir = self._session_dir(session_id)
        state = self._load_state(sdir)
        rep = self._load_report(sdir, state["stem"])
        payload = self._build_payload(session_id, rep, state)
        pdf_path = sdir / f"{state['stem']}_ipad.pdf"
        download_name = f"{Path(state['filename']).stem}_ipad.pdf"
        return (pdf_path, download_name, payload)

    def _page_start_candidate(
        self,
        output_page: int,
        rep: dict[str, Any],
        candidates: list[TurnCandidate],
    ) -> tuple[int, tuple[int, int] | None]:
        cand_by_key = {(c.movement_index, c.cut_after_bar): idx for idx, c in enumerate(candidates[1:], start=1)}
        turns = rep.get("turns", [])
        if output_page == 1:
            start_idx = 0
        else:
            prev_t = next((t for t in turns if int(t["output_page"]) == output_page - 1), None)
            if prev_t is None:
                raise KeyError(f"Output page {output_page} does not exist.")
            prev_key = (int(prev_t["movement_index"]), int(prev_t["cut_after_bar"]))
            if prev_key not in cand_by_key:
                raise KeyError(f"Start turn {prev_key} not found in candidates.")
            start_idx = cand_by_key[prev_key]

        cur_t = next((t for t in turns if int(t["output_page"]) == output_page), None)
        cur_cut = (int(cur_t["movement_index"]), int(cur_t["cut_after_bar"])) if cur_t is not None else None
        return (start_idx, cur_cut)

    def _candidate_dict(
        self,
        c: TurnCandidate,
        mvt: Movement,
        fit: tuple[bool, float, float],
        s_med: float,
        n_lines: int,
        *,
        is_current: bool,
    ) -> dict[str, Any]:
        fits, scale, gap_px = fit
        feasible = bool(
            fits
            and scale >= self.cfg.min_scale - 1e-6
            and (n_lines >= self.cfg.min_lines_without_scaling or c.is_piece_end)
        )
        default_gap = max(1.0, 2.4 * s_med)
        next_bar = c.cut_after_bar + 1 if c.cut_after_bar < mvt.bar_count else 1
        return {
            "movement_index": int(c.movement_index),
            "movement_label": mvt.label,
            "orig_page": int(c.orig_page),
            "orig_system": int(c.orig_system),
            "bar": int(c.cut_after_bar),
            "bar_ref": f"{mvt.label}:{c.cut_after_bar}",
            "next_start_bar": int(next_bar),
            "mid_line": bool(c.mid_line),
            "rest_seconds": round(float(c.silence_seconds), 2),
            "combined_rest_beats": round(float(c.combined_rest_beats), 2),
            "grade": str(c.turn_grade),
            "grade_rank": int(c.grade_rank),
            "score": round(float(c.score), 2),
            "required_scale": round(float(scale), 4),
            "scale_pct": round(float(scale) * 100.0, 1),
            "line_spacing_px": round(float(gap_px), 1),
            "line_spacing_pct": round(min(100.0, max(0.0, 100.0 * gap_px / default_gap)), 1),
            "line_count": int(n_lines),
            "feasible": feasible,
            "is_current": is_current,
            "is_piece_end": bool(c.is_piece_end),
            "reason": str(c.reason),
        }

    def get_candidates_for_page(self, session_id: str, output_page: int) -> dict[str, Any]:
        sdir = self._session_dir(session_id)
        state = self._load_state(sdir)
        stem = state["stem"]
        pdf_path = sdir / f"{stem}.pdf"
        rep = self._load_report(sdir, stem)
        if output_page < 1 or output_page > int(rep["output_pages"]):
            raise SessionNotFoundError(f"Output page {output_page} not found.")

        systems, movements, _ = self._load_cached_analysis(sdir, stem, pdf_path)
        mvt_map = {m.index: m for m in movements}
        page_h = float(state["page_h_px"])
        fixed_set = {(int(m), int(b)) for m, b in state.get("fixed_turns", [])}
        forbidden_set = {(int(m), int(b)) for m, b in state.get("forbidden_turns", [])}
        candidates = build_turn_candidates(systems, movements, self.cfg, required_cuts=fixed_set)
        start_idx, cur_cut = self._page_start_candidate(output_page, rep, candidates)
        c_start = candidates[start_idx]

        items: list[dict[str, Any]] = []
        for j in range(start_idx + 1, len(candidates)):
            c_end = candidates[j]
            lines = _slice_system_span(systems, c_start, c_end)
            if not lines:
                continue
            if len(lines) > 18:
                break
            fits, scale, gap_px = compute_page_fit(lines, page_h, self.cfg)
            if scale < 0.70:
                break
            s_med = sum(ln.staff_space for ln in lines) / float(len(lines))
            mvt = mvt_map[c_end.movement_index]
            is_cur = cur_cut is not None and (c_end.movement_index, c_end.cut_after_bar) == cur_cut
            items.append(
                self._candidate_dict(
                    c_end, mvt, (fits, scale, gap_px), s_med, len(lines), is_current=is_cur
                )
            )

        items.sort(
            key=lambda it: (
                not it["feasible"],
                -int(it["grade_rank"]),
                -float(it["score"]),
                -float(it["required_scale"]),
                int(it["bar"]),
            )
        )
        top_alts = [
            it
            for it in items
            if it["feasible"]
            and not it["is_current"]
            and not it["is_piece_end"]
            and (int(it["movement_index"]), int(it["bar"])) not in forbidden_set
        ][:3]
        return {
            "session_id": session_id,
            "output_page": output_page,
            "current_turn": next((it for it in items if it["is_current"]), None),
            "top_alternatives": top_alts,
            "candidates": items,
        }

    def _nearest_feasible_for_target(
        self,
        systems: list[System],
        movements: list[Movement],
        candidates: list[TurnCandidate],
        rep: dict[str, Any],
        target_mvt: int,
        target_bar: int,
        page_h: float,
        replace_page: int | None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        mvt_map = {m.index: m for m in movements}
        # Pick start_idx of the edited page, or estimate which page currently covers target_bar
        anchor_page = replace_page
        if anchor_page is None:
            for p_info in rep.get("pages", []):
                p_no = int(p_info["output_page"])
                anchor_page = p_no
                t_after = next((t for t in rep.get("turns", []) if int(t["output_page"]) == p_no), None)
                if t_after is None:
                    break
                if (int(t_after["movement_index"]), int(t_after["cut_after_bar"])) >= (target_mvt, target_bar):
                    break

        start_idx = 0
        if anchor_page is not None:
            try:
                start_idx, _ = self._page_start_candidate(anchor_page, rep, candidates)
            except KeyError:
                start_idx = 0

        c_start = candidates[start_idx]
        nearest: list[tuple[int, dict[str, Any]]] = []
        for c in candidates[start_idx + 1 :]:
            if c.movement_index != target_mvt:
                if c.movement_index > target_mvt:
                    break
                continue
            lines = _slice_system_span(systems, c_start, c)
            if not lines:
                continue
            if len(lines) > 18:
                break
            fits, scale, gap_px = compute_page_fit(lines, page_h, self.cfg)
            if not fits or scale < self.cfg.min_scale - 1e-6:
                continue
            if len(lines) < self.cfg.min_lines_without_scaling and not c.is_piece_end:
                continue
            s_med = sum(ln.staff_space for ln in lines) / float(len(lines))
            item = self._candidate_dict(
                c, mvt_map[c.movement_index], (fits, scale, gap_px), s_med, len(lines), is_current=False
            )
            nearest.append((abs(c.cut_after_bar - target_bar), item))

        # Fall back to global same-movement nearest barline candidates if page span from start_idx was empty
        if not nearest:
            for c in candidates[1:]:
                if c.movement_index != target_mvt or c.is_piece_end:
                    continue
                item = self._candidate_dict(
                    c, mvt_map[c.movement_index], (True, 1.0, 2.4 * 20.0), 20.0, 4, is_current=False
                )
                nearest.append((abs(c.cut_after_bar - target_bar), item))

        nearest.sort(key=lambda pair: (pair[0], -float(pair[1]["score"]), -float(pair[1]["required_scale"])))
        return [item for _, item in nearest[:limit]]

    def _run_transactional_fixes(
        self,
        sdir: Path,
        state: dict[str, Any],
        new_fixed: list[tuple[int, int]],
        mvt_labels: dict[int, str],
        extra_directives: list[str],
        forbidden_turns: list[tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        stem = state["stem"]
        pdf_path = sdir / f"{stem}.pdf"
        fixes_path = sdir / f"{stem}.fixes.txt"
        cand_fixes_path = sdir / "_candidate.fixes.txt"
        forbidden_list = list(forbidden_turns or ())

        artifacts = [
            sdir / f"{stem}_ipad.pdf",
            sdir / f"{stem}_report.json",
            sdir / f"{stem}_report.md",
        ]
        backups = {p: p.read_bytes() for p in artifacts if p.is_file()}
        fixes_backup = fixes_path.read_bytes() if fixes_path.is_file() else None

        fixes_arg: Path | None = None
        if new_fixed or forbidden_list or extra_directives:
            text = _format_fixes_text(
                new_fixed,
                mvt_labels,
                locked_cuts=set(new_fixed),
                forbidden_cuts=forbidden_list,
                preserved_directives=extra_directives,
            )
            cand_fixes_path.write_text(text, encoding="utf-8")
            fixes_arg = cand_fixes_path
        elif fixes_path.is_file():
            # Remove existing <stem>.fixes.txt so run_pipeline(..., fixes=None) does not auto-load it.
            fixes_path.unlink()

        try:
            rep = run_pipeline(
                input_pdf=pdf_path,
                out_dir=sdir,
                dpi=self.cfg.dpi,
                min_scale=self.cfg.min_scale,
                fixes=fixes_arg,
                include_footer=False,
            )
            if float(rep.get("min_observed_scale", 1.0)) < self.cfg.min_scale - 1e-6:
                raise FixesError(
                    f"Page would need scale {rep['min_observed_scale'] * 100:.1f}%, below 90%."
                )
        except Exception:
            for p, data in backups.items():
                p.write_bytes(data)
            if fixes_backup is not None:
                fixes_path.write_bytes(fixes_backup)
            elif fixes_path.is_file():
                fixes_path.unlink()
            if cand_fixes_path.is_file():
                cand_fixes_path.unlink()
            raise

        if fixes_arg is not None:
            fixes_path.write_text(cand_fixes_path.read_text(encoding="utf-8"), encoding="utf-8")
            cand_fixes_path.unlink()
        elif fixes_path.is_file():
            fixes_path.unlink()
        return rep

    @staticmethod
    def _snapshot_state(state: dict[str, Any]) -> dict[str, Any]:
        return {
            "fixed_turns": [(int(m), int(b)) for m, b in state.get("fixed_turns", [])],
            "forbidden_turns": [(int(m), int(b)) for m, b in state.get("forbidden_turns", [])],
            "extra_directives": list(state.get("extra_directives", [])),
        }

    def _resolve_target_cut(
        self,
        session_id: str,
        rep: dict[str, Any],
        state: dict[str, Any],
        movements: list[Movement],
        *,
        bar_ref: str | None = None,
        movement_index: int | None = None,
        bar: int | None = None,
    ) -> tuple[tuple[int, int, str] | None, tuple[int, dict[str, Any]] | None]:
        mvt_map = {m.index: m for m in movements}
        if bar_ref is not None:
            parsed = parse_bar_reference(bar_ref, movements)
            if not parsed.ok:
                payload = self._build_payload(session_id, rep, state)
                payload.update(
                    {
                        "error": parsed.error,
                        "ambiguous": parsed.ambiguous,
                        "choices": parsed.choices,
                    }
                )
                return (None, (400, payload))
            assert parsed.movement_index is not None and parsed.bar is not None
            return ((parsed.movement_index, parsed.bar, parsed.confirmation or ""), None)

        if movement_index is None or bar is None:
            payload = self._build_payload(session_id, rep, state)
            payload["error"] = "Provide either bar_ref or (movement_index, bar)."
            return (None, (400, payload))
        target_mvt, target_bar = int(movement_index), int(bar)
        mvt = mvt_map.get(target_mvt)
        if mvt is None or target_bar <= 0 or target_bar > mvt.bar_count:
            payload = self._build_payload(session_id, rep, state)
            payload["error"] = f"Bar {target_bar} is out of range."
            return (None, (400, payload))
        _, _, conf_msg = _format_confirmation(mvt, target_bar, movements)
        return ((target_mvt, target_bar, conf_msg), None)

    def apply_turn_fix(
        self,
        session_id: str,
        *,
        bar_ref: str | None = None,
        movement_index: int | None = None,
        bar: int | None = None,
        replace_page: int | None = None,
    ) -> tuple[int, dict[str, Any]]:
        sdir = self._session_dir(session_id)
        state = self._load_state(sdir)
        stem = state["stem"]
        pdf_path = sdir / f"{stem}.pdf"
        rep = self._load_report(sdir, stem)
        systems, movements, _ = self._load_cached_analysis(sdir, stem, pdf_path)
        mvt_labels = {m.index: m.label for m in movements}

        resolved, err_resp = self._resolve_target_cut(
            session_id, rep, state, movements, bar_ref=bar_ref, movement_index=movement_index, bar=bar
        )
        if err_resp is not None:
            return err_resp
        assert resolved is not None
        target_mvt, target_bar, conf_msg = resolved

        page_h = float(state["page_h_px"])
        snap = self._snapshot_state(state)
        old_fixed = snap["fixed_turns"]
        old_forbidden = snap["forbidden_turns"]
        extra_directives = snap["extra_directives"]

        candidates = build_turn_candidates(systems, movements, self.cfg, required_cuts=set(old_fixed) | {(target_mvt, target_bar)})
        cand_keys = {(c.movement_index, c.cut_after_bar): c for c in candidates[1:] if not c.is_piece_end}

        if (target_mvt, target_bar) not in cand_keys:
            nearest = self._nearest_feasible_for_target(
                systems, movements, candidates, rep, target_mvt, target_bar, page_h, replace_page
            )
            payload = self._build_payload(session_id, rep, state)
            payload.update(
                {
                    "error": (
                        f"Bar {mvt_labels[target_mvt]}:{target_bar} is not an available turn barline "
                        "(it may lie inside a multi-bar rest, narrow mid-line edge, or end of the piece)."
                    ),
                    "feasible": False,
                    "nearest_candidates": nearest,
                }
            )
            return (422, payload)

        if replace_page is not None:
            try:
                start_idx, _ = self._page_start_candidate(int(replace_page), rep, candidates)
            except KeyError:
                payload = self._build_payload(session_id, rep, state)
                payload["error"] = f"Output page {replace_page} does not exist."
                return (400, payload)
            target_cand = cand_keys[(target_mvt, target_bar)]
            span_lines = _slice_system_span(systems, candidates[start_idx], target_cand)
            fits, req_scale, _ = compute_page_fit(span_lines, page_h, self.cfg)
            if not span_lines or not fits or req_scale < self.cfg.min_scale - 1e-6:
                nearest = self._nearest_feasible_for_target(
                    systems, movements, candidates, rep, target_mvt, target_bar, page_h, replace_page
                )
                payload = self._build_payload(session_id, rep, state)
                if not span_lines:
                    reason = (
                        f"Bar {mvt_labels[target_mvt]}:{target_bar} comes before the start of page {replace_page}."
                    )
                else:
                    reason = (
                        f"Turning after {mvt_labels[target_mvt]}:{target_bar} on page {replace_page} "
                        f"would require {req_scale * 100:.1f}% scale (minimum allowed is 90%)."
                    )
                payload.update(
                    {
                        "error": reason,
                        "feasible": False,
                        "nearest_candidates": nearest,
                    }
                )
                return (422, payload)

        # Preserve earlier/other fixed turns; replace old locked turn on replace_page if applicable
        new_fixed_set = set(old_fixed)
        if replace_page is not None:
            cur_t = next((t for t in rep.get("turns", []) if int(t["output_page"]) == int(replace_page)), None)
            if cur_t is not None:
                old_key = (int(cur_t["movement_index"]), int(cur_t["cut_after_bar"]))
                new_fixed_set.discard(old_key)
        new_fixed_set.add((target_mvt, target_bar))
        new_fixed = sorted(new_fixed_set)
        new_forbidden = sorted(k for k in old_forbidden if k != (target_mvt, target_bar))

        try:
            new_rep = self._run_transactional_fixes(
                sdir, state, new_fixed, mvt_labels, extra_directives, forbidden_turns=new_forbidden
            )
        except (FixesError, ManualTurnError, MinimumLinesPerPageError, TurnPlacementError, BarCountMismatchError, ImageIntegrityError) as exc:
            nearest = self._nearest_feasible_for_target(
                systems, movements, candidates, rep, target_mvt, target_bar, page_h, replace_page
            )
            payload = self._build_payload(session_id, rep, state)
            msg = str(exc)
            if "min_scale" in msg or "0.90" in msg or "90%" in msg:
                plain = (
                    f"Turning after {mvt_labels[target_mvt]}:{target_bar} would force a page below "
                    f"90% scale (or under {self.cfg.min_lines_without_scaling} lines)."
                )
            else:
                plain = msg
            payload.update(
                {
                    "error": plain,
                    "feasible": False,
                    "nearest_candidates": nearest,
                }
            )
            return (422, payload)

        state.setdefault("history", []).append(snap)
        state["fixed_turns"] = [[m, b] for m, b in new_fixed]
        state["forbidden_turns"] = [[m, b] for m, b in new_forbidden]
        self._save_state(sdir, state)
        return (200, self._build_payload(session_id, new_rep, state, confirmation=conf_msg))

    def remove_turn(
        self,
        session_id: str,
        movement_index: int,
        bar: int,
    ) -> tuple[int, dict[str, Any]]:
        """Remove any turn (auto or locked) by adding `no turn after` and re-laying from that point."""
        sdir = self._session_dir(session_id)
        state = self._load_state(sdir)
        stem = state["stem"]
        pdf_path = sdir / f"{stem}.pdf"
        rep = self._load_report(sdir, stem)
        _, movements, _ = self._load_cached_analysis(sdir, stem, pdf_path)
        mvt_map = {m.index: m for m in movements}
        mvt_labels = {m.index: m.label for m in movements}

        target = (int(movement_index), int(bar))
        mvt = mvt_map.get(target[0])
        if mvt is None or target[1] <= 0 or target[1] > mvt.bar_count:
            payload = self._build_payload(session_id, rep, state)
            payload["error"] = f"Bar {target[1]} is out of range."
            return (400, payload)

        snap = self._snapshot_state(state)
        new_fixed = sorted(k for k in snap["fixed_turns"] if k != target)
        new_forbidden = sorted(set(snap["forbidden_turns"]) | {target})
        extra_directives = snap["extra_directives"]

        try:
            new_rep = self._run_transactional_fixes(
                sdir, state, new_fixed, mvt_labels, extra_directives, forbidden_turns=new_forbidden
            )
        except (FixesError, ManualTurnError, MinimumLinesPerPageError, TurnPlacementError, BarCountMismatchError, ImageIntegrityError) as exc:
            payload = self._build_payload(session_id, rep, state)
            payload["error"] = f"Cannot remove turn after {mvt.label}:{target[1]}: {exc}"
            return (422, payload)

        state.setdefault("history", []).append(snap)
        state["fixed_turns"] = [[m, b] for m, b in new_fixed]
        state["forbidden_turns"] = [[m, b] for m, b in new_forbidden]
        self._save_state(sdir, state)
        return (
            200,
            self._build_payload(
                session_id,
                new_rep,
                state,
                confirmation=f"Removed turn after {mvt.label}:{target[1]}; re-laid out from that point.",
            ),
        )

    def replan_from_page(
        self,
        session_id: str,
        page: int,
        *,
        bar_ref: str | None = None,
        movement_index: int | None = None,
        bar: int | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Lock all turns before `page`, set page's turn, and re-lay everything after automatically."""
        sdir = self._session_dir(session_id)
        state = self._load_state(sdir)
        stem = state["stem"]
        pdf_path = sdir / f"{stem}.pdf"
        rep = self._load_report(sdir, stem)
        total_pages = int(rep["output_pages"])
        if page < 1 or page > total_pages:
            payload = self._build_payload(session_id, rep, state)
            payload["error"] = f"Output page {page} does not exist."
            return (400, payload)

        systems, movements, _ = self._load_cached_analysis(sdir, stem, pdf_path)
        mvt_labels = {m.index: m.label for m in movements}

        resolved, err_resp = self._resolve_target_cut(
            session_id, rep, state, movements, bar_ref=bar_ref, movement_index=movement_index, bar=bar
        )
        if err_resp is not None:
            return err_resp
        assert resolved is not None
        target_mvt, target_bar, conf_msg = resolved

        prior_locked = [
            (int(t["movement_index"]), int(t["cut_after_bar"]))
            for t in rep.get("turns", [])
            if int(t["output_page"]) < page
        ]
        page_h = float(state["page_h_px"])
        snap = self._snapshot_state(state)
        candidates = build_turn_candidates(
            systems,
            movements,
            self.cfg,
            required_cuts=set(prior_locked) | {(target_mvt, target_bar)},
        )
        cand_keys = {(c.movement_index, c.cut_after_bar): c for c in candidates[1:] if not c.is_piece_end}

        if (target_mvt, target_bar) not in cand_keys:
            nearest = self._nearest_feasible_for_target(
                systems, movements, candidates, rep, target_mvt, target_bar, page_h, page
            )
            payload = self._build_payload(session_id, rep, state)
            payload.update(
                {
                    "error": (
                        f"Bar {mvt_labels[target_mvt]}:{target_bar} is not an available turn barline "
                        "(it may lie inside a multi-bar rest, narrow mid-line edge, or end of the piece)."
                    ),
                    "feasible": False,
                    "nearest_candidates": nearest,
                }
            )
            return (422, payload)

        start_idx, _ = self._page_start_candidate(page, rep, candidates)
        target_cand = cand_keys[(target_mvt, target_bar)]
        span_lines = _slice_system_span(systems, candidates[start_idx], target_cand)
        fits, req_scale, _ = compute_page_fit(span_lines, page_h, self.cfg)
        if not span_lines or not fits or req_scale < self.cfg.min_scale - 1e-6:
            nearest = self._nearest_feasible_for_target(
                systems, movements, candidates, rep, target_mvt, target_bar, page_h, page
            )
            payload = self._build_payload(session_id, rep, state)
            if not span_lines:
                reason = (
                    f"Bar {mvt_labels[target_mvt]}:{target_bar} comes before the start of page {page}."
                )
            else:
                reason = (
                    f"Turning after {mvt_labels[target_mvt]}:{target_bar} on page {page} "
                    f"would require {req_scale * 100:.1f}% scale (minimum allowed is 90%)."
                )
            payload.update(
                {
                    "error": reason,
                    "feasible": False,
                    "nearest_candidates": nearest,
                }
            )
            return (422, payload)

        new_fixed = sorted(set(prior_locked) | {(target_mvt, target_bar)})
        start_key = (
            (candidates[start_idx].movement_index, candidates[start_idx].cut_after_bar)
            if start_idx > 0
            else None
        )
        new_forbidden = sorted(
            k for k in snap["forbidden_turns"]
            if start_key is not None and k < start_key
        )
        extra_directives = snap["extra_directives"]

        try:
            new_rep = self._run_transactional_fixes(
                sdir, state, new_fixed, mvt_labels, extra_directives, forbidden_turns=new_forbidden
            )
        except (FixesError, ManualTurnError, MinimumLinesPerPageError, TurnPlacementError, BarCountMismatchError, ImageIntegrityError) as exc:
            nearest = self._nearest_feasible_for_target(
                systems, movements, candidates, rep, target_mvt, target_bar, page_h, page
            )
            payload = self._build_payload(session_id, rep, state)
            payload.update(
                {
                    "error": str(exc),
                    "feasible": False,
                    "nearest_candidates": nearest,
                }
            )
            return (422, payload)

        state.setdefault("history", []).append(snap)
        state["fixed_turns"] = [[m, b] for m, b in new_fixed]
        state["forbidden_turns"] = [[m, b] for m, b in new_forbidden]
        self._save_state(sdir, state)
        return (
            200,
            self._build_payload(
                session_id,
                new_rep,
                state,
                confirmation=f"Re-planned from page {page} (locked {len(prior_locked)} prior turn(s)): {conf_msg}",
            ),
        )

    def reset_to_auto(self, session_id: str) -> tuple[int, dict[str, Any]]:
        """Clear all manual locks and removed turns, restoring the full auto layout (undoable)."""
        sdir = self._session_dir(session_id)
        state = self._load_state(sdir)
        stem = state["stem"]
        snap = self._snapshot_state(state)
        if not (snap["fixed_turns"] or snap["forbidden_turns"] or snap["extra_directives"]):
            rep = self._load_report(sdir, stem)
            return (200, self._build_payload(session_id, rep, state, confirmation="Already in auto layout."))

        pdf_path = sdir / f"{stem}.pdf"
        _, movements, _ = self._load_cached_analysis(sdir, stem, pdf_path)
        mvt_labels = {m.index: m.label for m in movements}
        new_rep = self._run_transactional_fixes(sdir, state, [], mvt_labels, [], forbidden_turns=[])

        state.setdefault("history", []).append(snap)
        state["fixed_turns"] = []
        state["forbidden_turns"] = []
        state["extra_directives"] = []
        self._save_state(sdir, state)
        return (200, self._build_payload(session_id, new_rep, state, confirmation="Reset all turns to Auto."))

    def unlock_turn(self, session_id: str, movement_index: int, bar: int) -> dict[str, Any]:
        sdir = self._session_dir(session_id)
        state = self._load_state(sdir)
        stem = state["stem"]
        pdf_path = sdir / f"{stem}.pdf"
        _, movements, _ = self._load_cached_analysis(sdir, stem, pdf_path)
        mvt_labels = {m.index: m.label for m in movements}

        snap = self._snapshot_state(state)
        old_fixed = snap["fixed_turns"]
        target = (int(movement_index), int(bar))
        if target not in old_fixed:
            rep = self._load_report(sdir, stem)
            return self._build_payload(session_id, rep, state)

        new_fixed = [k for k in old_fixed if k != target]
        new_rep = self._run_transactional_fixes(
            sdir,
            state,
            new_fixed,
            mvt_labels,
            snap["extra_directives"],
            forbidden_turns=snap["forbidden_turns"],
        )
        state.setdefault("history", []).append(snap)
        state["fixed_turns"] = [[m, b] for m, b in new_fixed]
        self._save_state(sdir, state)
        lbl = mvt_labels.get(target[0], str(target[0]))
        return self._build_payload(
            session_id, new_rep, state, confirmation=f"Unlocked turn after {lbl}:{target[1]}."
        )

    def undo(self, session_id: str) -> tuple[int, dict[str, Any]]:
        sdir = self._session_dir(session_id)
        state = self._load_state(sdir)
        stem = state["stem"]
        pdf_path = sdir / f"{stem}.pdf"
        rep = self._load_report(sdir, stem)
        history = state.get("history", [])
        if not history:
            payload = self._build_payload(session_id, rep, state)
            payload["error"] = "Nothing to undo."
            return (400, payload)

        _, movements, _ = self._load_cached_analysis(sdir, stem, pdf_path)
        mvt_labels = {m.index: m.label for m in movements}
        prev = history.pop()
        prev_fixed = [(int(m), int(b)) for m, b in prev.get("fixed_turns", [])]
        prev_forbidden = [(int(m), int(b)) for m, b in prev.get("forbidden_turns", [])]
        prev_extra = list(prev.get("extra_directives", []))

        new_rep = self._run_transactional_fixes(
            sdir, state, prev_fixed, mvt_labels, prev_extra, forbidden_turns=prev_forbidden
        )
        state["fixed_turns"] = [[m, b] for m, b in prev_fixed]
        state["forbidden_turns"] = [[m, b] for m, b in prev_forbidden]
        state["extra_directives"] = prev_extra
        state["history"] = history
        self._save_state(sdir, state)
        return (200, self._build_payload(session_id, new_rep, state, confirmation="Undid the last change."))

    def export_sidecar(self, session_id: str) -> tuple[str, str]:
        sdir = self._session_dir(session_id)
        state = self._load_state(sdir)
        stem = state["stem"]
        rep = self._load_report(sdir, stem)
        mvt_labels = {int(m["index"]): str(m["label"]) for m in rep.get("movements", [])}
        fixed_set = {(int(m), int(b)) for m, b in state.get("fixed_turns", [])}
        forbidden_list = [(int(m), int(b)) for m, b in state.get("forbidden_turns", [])]
        all_turns = [(int(t["movement_index"]), int(t["cut_after_bar"])) for t in rep.get("turns", [])]
        text = _format_fixes_text(
            all_turns,
            mvt_labels,
            locked_cuts=fixed_set,
            forbidden_cuts=forbidden_list,
            preserved_directives=list(state.get("extra_directives", [])),
        )
        sidecar_name = f"{Path(state['filename']).stem}.fixes.txt"
        return (sidecar_name, text)

    @staticmethod
    def _resolve_sidecar_cut_ref(
        ref: str,
        line_no: int,
        raw_line: str,
        movements: list[Movement],
        by_label: dict[str, int],
        by_index: dict[str, int],
    ) -> tuple[tuple[int, int] | None, str | None]:
        if ":" in ref:
            m_tok, b_tok = ref.split(":", 1)
            m_idx = by_label.get(m_tok.upper()) or by_index.get(m_tok)
            if m_idx is None:
                return (None, f"Unknown movement in sidecar line {line_no}: {raw_line}")
            return ((m_idx, int(b_tok)), None)
        if len(movements) != 1:
            res = parse_bar_reference(ref, movements)
            if not res.ok or res.movement_index is None or res.bar is None:
                return (None, res.error or f"Invalid bar ref on line {line_no}.")
            return ((res.movement_index, res.bar), None)
        return ((movements[0].index, int(ref)), None)

    def load_sidecar(self, session_id: str, content: str) -> tuple[int, dict[str, Any]]:
        sdir = self._session_dir(session_id)
        state = self._load_state(sdir)
        stem = state["stem"]
        pdf_path = sdir / f"{stem}.pdf"
        rep = self._load_report(sdir, stem)
        _, movements, _ = self._load_cached_analysis(sdir, stem, pdf_path)
        mvt_labels = {m.index: m.label for m in movements}
        by_label = {m.label.upper(): m.index for m in movements}
        by_index = {str(m.index): m.index for m in movements}

        tmp_sidecar = sdir / "_uploaded.fixes.txt"
        tmp_sidecar.write_text(content, encoding="utf-8")
        try:
            parsed = parse_fixes_file(tmp_sidecar)
        except FixesError as exc:
            tmp_sidecar.unlink(missing_ok=True)
            payload = self._build_payload(session_id, rep, state)
            payload["error"] = str(exc)
            return (400, payload)
        finally:
            tmp_sidecar.unlink(missing_ok=True)

        new_fixed_list: list[tuple[int, int]] = []
        new_forbidden_list: list[tuple[int, int]] = []
        extra_directives: list[str] = []
        for entry in parsed.entries:
            if entry.kind in ("turn_after", "no_turn_after"):
                cut, err_msg = self._resolve_sidecar_cut_ref(
                    entry.bar_ref, entry.line_no, entry.raw_line, movements, by_label, by_index
                )
                if err_msg is not None or cut is None:
                    payload = self._build_payload(session_id, rep, state)
                    payload["error"] = err_msg or "Invalid bar reference in sidecar."
                    return (400, payload)
                if entry.kind == "turn_after":
                    new_fixed_list.append(cut)
                else:
                    new_forbidden_list.append(cut)
            else:
                extra_directives.append(entry.normalized)

        new_fixed = sorted(set(new_fixed_list))
        new_forbidden = sorted(set(new_forbidden_list))
        snap = self._snapshot_state(state)

        try:
            new_rep = self._run_transactional_fixes(
                sdir, state, new_fixed, mvt_labels, extra_directives, forbidden_turns=new_forbidden
            )
        except (FixesError, ManualTurnError, MinimumLinesPerPageError, TurnPlacementError, BarCountMismatchError, ImageIntegrityError) as exc:
            payload = self._build_payload(session_id, rep, state)
            payload["error"] = str(exc)
            return (422, payload)

        state.setdefault("history", []).append(snap)
        state["fixed_turns"] = [[m, b] for m, b in new_fixed]
        state["forbidden_turns"] = [[m, b] for m, b in new_forbidden]
        state["extra_directives"] = extra_directives
        self._save_state(sdir, state)
        return (
            200,
            self._build_payload(
                session_id,
                new_rep,
                state,
                confirmation=f"Loaded {len(new_fixed)} turn(s) and {len(new_forbidden)} 'no turn' rule(s) from sidecar.",
            ),
        )
