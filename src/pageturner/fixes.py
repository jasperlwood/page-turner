"""Strict parser and validator for user-supplied `<name>.fixes.txt` instructions."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pageturner.models import Measure, Movement, System


class FixesError(ValueError):
    """Raised when a fixes file is missing, malformed, or conflicts with the score/cache."""


_RE_TURN_AFTER = re.compile(r"^turn after ([A-Za-z0-9]+:[0-9]+|[0-9]+)$")
_RE_NO_TURN_AFTER = re.compile(r"^no turn after ([A-Za-z0-9]+:[0-9]+|[0-9]+)$")
_RE_PAGE_STARTS = re.compile(r"^page starts at ([A-Za-z0-9]+:[0-9]+|[0-9]+)$")
_RE_NO_PAGE_STARTS = re.compile(r"^no page starts at ([A-Za-z0-9]+:[0-9]+|[0-9]+)$")
_RE_KEEP_PAGES = re.compile(r"^keep pages ([0-9]+)-([0-9]+)$")
_RE_OK_SHRINK_PAGE = re.compile(r"^ok to shrink page ([0-9]+)$")
_RE_NO_SHRINK = re.compile(r"^no shrink$")
_RE_TEMPO = re.compile(r"^tempo ([A-Za-z0-9]+:[0-9]+|[0-9]+) ([0-9]+(?:\.[0-9]+)?)$")
_RE_TIME = re.compile(r"^time ([A-Za-z0-9]+) (C\||C|[0-9]{1,2}/[0-9]{1,2})$")
_TIME_DENOMS = (1, 2, 4, 8, 16, 32)
_ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII")

_SYNTAX_HELP = (
    "Supported directives (one per line, # for comments): "
    "'page starts at <bar>' (the named bar is the first bar of the new page), "
    "'no page starts at <bar>', 'keep pages <a>-<b>', "
    "'ok to shrink page <n>', 'no shrink', 'tempo <bar> <bpm>', 'time <movement> <meter>'. "
    "Older files may still say 'turn after <bar>' or 'no turn after <bar>': "
    "those name the bar before the turn, so 'turn after I:126' is the same turn as "
    "'page starts at I:127'."
)


@dataclass(frozen=True)
class RawFixEntry:
    """One validated directive parsed from a fixes file."""

    line_no: int
    raw_line: str
    normalized: str
    kind: str  # "turn_after", "no_turn_after", "page_starts", "no_page_starts", "keep_pages", "ok_shrink_page", "no_shrink", "tempo", "time"
    bar_ref: str = ""
    page_start: int = 0
    page_end: int = 0
    bpm: float = 0.0
    time_sig: str = ""


@dataclass(frozen=True)
class ParsedFixes:
    """Syntax-validated directives from a fixes file (prior to score/cache resolution)."""

    source_path: Path
    entries: list[RawFixEntry]


@dataclass
class ResolvedFixes:
    """Score- and cache-validated fix constraints ready for the page-turn DP planner."""

    source_name: str
    applied_lines: list[str] = field(default_factory=list)
    forced_cuts: set[tuple[int, int]] = field(default_factory=set)
    forbidden_cuts: set[tuple[int, int]] = field(default_factory=set)
    locked_pages: list[tuple[tuple[int, int] | None, tuple[int, int] | None, int]] = field(
        default_factory=list
    )
    ok_to_shrink_pages: set[int] = field(default_factory=set)
    no_shrink: bool = False
    forced_reasons: dict[tuple[int, int], str] = field(default_factory=dict)
    tempo_overrides: list[tuple[int, int, float]] = field(default_factory=list)


def time_movement_number(ref: str) -> int | None:
    """Movement number from '2' or a Roman numeral 'II' (case-insensitive)."""
    r = ref.strip()
    if r.isdigit():
        n = int(r)
        return n if n >= 1 else None
    up = r.upper()
    if up in _ROMAN:
        return _ROMAN.index(up) + 1
    return None


def time_overrides_from_fixes(parsed: "ParsedFixes | None") -> dict[int, str]:
    """`time <movement> <meter>` lines as {movement number: meter}; conflicting lines fail."""
    out: dict[int, str] = {}
    if parsed is None:
        return out
    for e in parsed.entries:
        if e.kind != "time":
            continue
        n = time_movement_number(e.bar_ref)
        assert n is not None
        if n in out and out[n] != e.time_sig:
            raise FixesError(
                f"Conflicting fixes in {parsed.source_path.name}: movement {e.bar_ref} has two "
                f"'time' lines ({out[n]} and {e.time_sig})."
            )
        out[n] = e.time_sig
    return out


def resolve_fixes_path(
    out_dir: Path,
    pdf_path: Path,
    explicit_fixes: str | Path | None = None,
) -> Path | None:
    """Locate `--fixes PATH` or auto-discover `<stem>.fixes.txt` in `out_dir` or PDF folder."""
    if explicit_fixes is not None:
        p = Path(explicit_fixes)
        if not p.is_file():
            raise FixesError(f"Fixes file not found: {p}")
        return p

    for cand in (
        out_dir / f"{pdf_path.stem}.fixes.txt",
        pdf_path.parent / f"{pdf_path.stem}.fixes.txt",
    ):
        if cand.is_file():
            return cand
    return None


def parse_fixes_file(path: Path) -> ParsedFixes:
    """Parse a `.fixes.txt` file strictly line by line; fail loudly on any unrecognized line."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FixesError(f"Could not read fixes file {path}: {exc}") from exc

    entries: list[RawFixEntry] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        content = raw_line.split("#", 1)[0].strip()
        if not content:
            continue

        m_turn = _RE_TURN_AFTER.match(content)
        if m_turn:
            entries.append(
                RawFixEntry(
                    line_no=line_no,
                    raw_line=raw_line.strip(),
                    normalized=content,
                    kind="turn_after",
                    bar_ref=m_turn.group(1),
                )
            )
            continue

        m_noturn = _RE_NO_TURN_AFTER.match(content)
        if m_noturn:
            entries.append(
                RawFixEntry(
                    line_no=line_no,
                    raw_line=raw_line.strip(),
                    normalized=content,
                    kind="no_turn_after",
                    bar_ref=m_noturn.group(1),
                )
            )
            continue

        m_start = _RE_PAGE_STARTS.match(content)
        if m_start:
            entries.append(
                RawFixEntry(
                    line_no=line_no,
                    raw_line=raw_line.strip(),
                    normalized=content,
                    kind="page_starts",
                    bar_ref=m_start.group(1),
                )
            )
            continue

        m_nostart = _RE_NO_PAGE_STARTS.match(content)
        if m_nostart:
            entries.append(
                RawFixEntry(
                    line_no=line_no,
                    raw_line=raw_line.strip(),
                    normalized=content,
                    kind="no_page_starts",
                    bar_ref=m_nostart.group(1),
                )
            )
            continue

        m_keep = _RE_KEEP_PAGES.match(content)
        if m_keep:
            a, b = int(m_keep.group(1)), int(m_keep.group(2))
            if a < 1 or b < a:
                raise FixesError(
                    f"Invalid page range on line {line_no} of {path.name}: {raw_line.strip()!r}. "
                    "Expected 'keep pages <a>-<b>' with 1 <= a <= b."
                )
            entries.append(
                RawFixEntry(
                    line_no=line_no,
                    raw_line=raw_line.strip(),
                    normalized=content,
                    kind="keep_pages",
                    page_start=a,
                    page_end=b,
                )
            )
            continue

        m_shrink = _RE_OK_SHRINK_PAGE.match(content)
        if m_shrink:
            n = int(m_shrink.group(1))
            if n < 1:
                raise FixesError(
                    f"Invalid page number on line {line_no} of {path.name}: {raw_line.strip()!r}. "
                    "Expected page >= 1."
                )
            entries.append(
                RawFixEntry(
                    line_no=line_no,
                    raw_line=raw_line.strip(),
                    normalized=content,
                    kind="ok_shrink_page",
                    page_start=n,
                )
            )
            continue

        if _RE_NO_SHRINK.match(content):
            entries.append(
                RawFixEntry(
                    line_no=line_no,
                    raw_line=raw_line.strip(),
                    normalized=content,
                    kind="no_shrink",
                )
            )
            continue

        m_time = _RE_TIME.match(content)
        if m_time:
            mvt_ref, ts = m_time.group(1), m_time.group(2)
            if "/" in ts:
                num, den = (int(v) for v in ts.split("/"))
                if not (1 <= num <= 32) or den not in _TIME_DENOMS:
                    raise FixesError(
                        f"Invalid meter on line {line_no} of {path.name}: {raw_line.strip()!r}. "
                        "Expected C, C| or n/d with d in 1, 2, 4, 8, 16, 32."
                    )
            if time_movement_number(mvt_ref) is None:
                raise FixesError(
                    f"Invalid movement on line {line_no} of {path.name}: {raw_line.strip()!r}. "
                    "Use a movement number or Roman numeral, e.g. 'time I 4/4' or 'time 2 3/8'."
                )
            entries.append(
                RawFixEntry(
                    line_no=line_no,
                    raw_line=raw_line.strip(),
                    normalized=content,
                    kind="time",
                    bar_ref=mvt_ref,
                    time_sig=ts,
                )
            )
            continue

        m_tempo = _RE_TEMPO.match(content)
        if m_tempo:
            bpm_val = float(m_tempo.group(2))
            if not (20.0 <= bpm_val <= 300.0):
                raise FixesError(
                    f"Invalid BPM on line {line_no} of {path.name}: {raw_line.strip()!r}. "
                    "Expected BPM between 20 and 300."
                )
            entries.append(
                RawFixEntry(
                    line_no=line_no,
                    raw_line=raw_line.strip(),
                    normalized=content,
                    kind="tempo",
                    bar_ref=m_tempo.group(1),
                    bpm=bpm_val,
                )
            )
            continue

        raise FixesError(
            f"Invalid syntax on line {line_no} of {path.name}: {raw_line.strip()!r}. {_SYNTAX_HELP}"
        )

    return ParsedFixes(source_path=path, entries=entries)


def _resolve_bar_ref(
    bar_ref: str,
    movements: list[Movement],
    line_no: int,
    raw_line: str,
    file_name: str,
) -> tuple[int, int, str]:
    """Resolve `<bar>` or `<Mvt>:<bar>` into `(movement_index, bar_number, mvt_label)`."""
    if not movements:
        raise FixesError(f"Cannot resolve {raw_line!r} on line {line_no}: no movements detected.")
    mvt_by_key: dict[str, Movement] = {}
    for m in movements:
        mvt_by_key[m.label.upper()] = m
        mvt_by_key[str(m.index)] = m
    valid_labels = ", ".join(m.label for m in movements)

    if ":" in bar_ref:
        prefix, bar_str = bar_ref.split(":", 1)
        mvt = mvt_by_key.get(prefix.upper())
        if mvt is None:
            raise FixesError(
                f"Unknown movement prefix {prefix!r} on line {line_no} of {file_name} "
                f"({raw_line!r}; valid movements: {valid_labels})."
            )
    else:
        mvt = movements[0]
        bar_str = bar_ref

    bar_num = int(bar_str)
    if bar_num < 1 or bar_num > mvt.bar_count:
        raise FixesError(
            f"Bar {mvt.label}:{bar_num} does not exist on line {line_no} of {file_name} "
            f"({raw_line!r}; Movement {mvt.label} has bars 1-{mvt.bar_count})."
        )
    return (mvt.index, bar_num, mvt.label)


def cut_key_for_page_start(
    movements: list[Movement],
    movement_index: int,
    start_bar: int,
) -> tuple[int, int]:
    """Turn that puts `start_bar` at the top of the new page.

    The planner still stores the bar the turn comes after. Bar 1 of a later
    movement is the movement boundary (the cut after the previous movement's
    last bar). Bar 1 of the piece is not a turn. A pickup before bar 1 is not
    a numbered bar, so it stays before bar 1.
    """
    ordered = sorted(movements, key=lambda m: m.index)
    mvt = next((m for m in ordered if m.index == movement_index), None)
    if mvt is None:
        raise FixesError(f"Movement {movement_index} does not exist.")
    if start_bar == 1:
        if mvt.index == ordered[0].index:
            raise FixesError(
                f"{mvt.label}:1 is the first bar of the piece, so it cannot start a new page."
            )
        prev = ordered[ordered.index(mvt) - 1]
        return (prev.index, prev.bar_count)
    return (mvt.index, start_bar - 1)


def page_start_for_cut(
    movements: list[Movement],
    movement_index: int,
    cut_after_bar: int,
) -> tuple[int, int, str]:
    """The bar that begins the page after a turn, as `(movement_index, bar, 'I:127')`."""
    ordered = sorted(movements, key=lambda m: m.index)
    mvt = next((m for m in ordered if m.index == movement_index), None)
    if mvt is None:
        raise FixesError(f"Movement {movement_index} does not exist.")
    nxt = next((m for m in ordered if m.index > mvt.index), None)
    if cut_after_bar == mvt.bar_count and nxt is not None:
        return (nxt.index, 1, f"{nxt.label}:1")
    start_bar = cut_after_bar + 1
    return (mvt.index, start_bar, f"{mvt.label}:{start_bar}")


def resolve_fixes(
    parsed: ParsedFixes,
    systems: list[System],
    movements: list[Movement],
    previous_run: dict[str, Any] | None,
    cache_filename: str,
) -> ResolvedFixes:
    """Validate parsed directives against detected systems, bars, and optional cached run."""
    file_name = parsed.source_path.name
    resolved = ResolvedFixes(source_name=file_name)
    last_mvt = movements[-1]
    piece_end_key = (last_mvt.index, last_mvt.bar_count)

    # Index measure bar endings and multi-bar rest enclosures by movement
    measure_ends: set[tuple[int, int]] = set()
    multibar_enclosures: dict[int, list[Measure]] = {}
    for sys in systems:
        for m in sys.measures:
            if m.bar_span == 0 and m.bar_start == 0:
                continue
            measure_ends.add((sys.movement_index, m.bar_end))
            if m.has_multibar_rest and m.bar_span > 1:
                multibar_enclosures.setdefault(sys.movement_index, []).append(m)

    explicit_forced: set[tuple[int, int]] = set()
    locked_boundaries: set[tuple[int, int]] = set()
    locked_by_prev_page: dict[int, tuple[tuple[int, int] | None, tuple[int, int] | None, int]] = {}
    tempo_override_map: dict[tuple[int, int], float] = {}

    for entry in parsed.entries:
        resolved.applied_lines.append(entry.normalized)
        if entry.kind in ("turn_after", "no_turn_after", "page_starts", "no_page_starts"):
            mvt_idx, bar_num, mvt_lbl = _resolve_bar_ref(
                entry.bar_ref, movements, entry.line_no, entry.raw_line, file_name
            )
            names_page_start = entry.kind in ("page_starts", "no_page_starts")
            if names_page_start:
                try:
                    key = cut_key_for_page_start(movements, mvt_idx, bar_num)
                except FixesError as exc:
                    raise FixesError(
                        f"Line {entry.line_no} of {file_name} ({entry.raw_line!r}): {exc}"
                    ) from exc
                cut_lbl = next(m.label for m in movements if m.index == key[0])
                described = f"page starts at {mvt_lbl}:{bar_num}"
            else:
                key = (mvt_idx, bar_num)
                cut_lbl = mvt_lbl
                described = f"turn after {mvt_lbl}:{bar_num}"
            if key == piece_end_key:
                raise FixesError(
                    f"Line {entry.line_no} of {file_name} ({entry.raw_line!r}): "
                    f"cannot place '{described}' at the final bar of the piece."
                )

            if entry.kind in ("turn_after", "page_starts"):
                if key not in measure_ends:
                    for mbr in multibar_enclosures.get(key[0], []):
                        if mbr.bar_start <= key[1] < mbr.bar_end:
                            raise FixesError(
                                f"Line {entry.line_no} of {file_name} ({entry.raw_line!r}): "
                                f"{described} falls inside a {mbr.bar_span}-bar rest "
                                f"(bars {mbr.bar_start}-{mbr.bar_end}); the turn must land on a barline."
                            )
                    raise FixesError(
                        f"Line {entry.line_no} of {file_name} ({entry.raw_line!r}): "
                        f"{described} could not be mapped to a barline "
                        f"(the turn would be after {cut_lbl}:{key[1]})."
                    )
                explicit_forced.add(key)
                resolved.forced_cuts.add(key)
                resolved.forced_reasons[key] = f"fix: {described}"
            else:
                resolved.forbidden_cuts.add(key)

        elif entry.kind == "keep_pages":
            if previous_run is None:
                raise FixesError(
                    f"Line {entry.line_no} of {file_name} ({entry.raw_line!r}): "
                    f"'keep pages {entry.page_start}-{entry.page_end}' requires a matching "
                    f"previous run in {cache_filename}."
                )
            prev_pages = previous_run.get("pages", [])
            prev_turns = previous_run.get("turns", [])
            n_prev = len(prev_pages)
            if entry.page_end > n_prev:
                raise FixesError(
                    f"Line {entry.line_no} of {file_name} ({entry.raw_line!r}): "
                    f"requested page {entry.page_end} exceeds previous run's {n_prev} pages."
                )
            prev_turn_after_page = {
                int(t["output_page"]): (int(t["movement_index"]), int(t["cut_after_bar"]))
                for t in prev_turns
            }
            for p_num in range(entry.page_start, entry.page_end + 1):
                if p_num == 1:
                    start_cut = None
                else:
                    if (p_num - 1) not in prev_turn_after_page:
                        raise FixesError(
                            f"Line {entry.line_no} of {file_name}: missing turn record for previous page {p_num - 1}."
                        )
                    start_cut = prev_turn_after_page[p_num - 1]
                if p_num == n_prev:
                    end_cut = None
                else:
                    if p_num not in prev_turn_after_page:
                        raise FixesError(
                            f"Line {entry.line_no} of {file_name}: missing turn record for previous page {p_num}."
                        )
                    end_cut = prev_turn_after_page[p_num]
                locked_by_prev_page[p_num] = (start_cut, end_cut, p_num)
                if start_cut is not None:
                    locked_boundaries.add(start_cut)
                    resolved.forced_cuts.add(start_cut)
                    resolved.forced_reasons.setdefault(
                        start_cut, f"locked by fix: {entry.normalized}"
                    )
                if end_cut is not None:
                    locked_boundaries.add(end_cut)
                    resolved.forced_cuts.add(end_cut)
                    resolved.forced_reasons.setdefault(
                        end_cut, f"locked by fix: {entry.normalized}"
                    )

        elif entry.kind == "ok_shrink_page":
            resolved.ok_to_shrink_pages.add(entry.page_start)

        elif entry.kind == "no_shrink":
            resolved.no_shrink = True

        elif entry.kind == "time":
            n = time_movement_number(entry.bar_ref)
            if n is None or not any(m.index == n for m in movements):
                raise FixesError(
                    f"Line {entry.line_no} of {file_name} ({entry.raw_line!r}): "
                    f"movement {entry.bar_ref} does not exist (found {len(movements)})."
                )

        elif entry.kind == "tempo":
            mvt_idx, bar_num, mvt_lbl = _resolve_bar_ref(
                entry.bar_ref, movements, entry.line_no, entry.raw_line, file_name
            )
            key = (mvt_idx, bar_num)
            if key in tempo_override_map and abs(tempo_override_map[key] - entry.bpm) > 1e-4:
                raise FixesError(
                    f"Conflicting fixes in {file_name}: multiple 'tempo' values specified for "
                    f"{mvt_lbl}:{bar_num}."
                )
            tempo_override_map[key] = float(entry.bpm)

    resolved.tempo_overrides = [
        (k[0], k[1], tempo_override_map[k]) for k in sorted(tempo_override_map)
    ]
    resolved.locked_pages = [locked_by_prev_page[k] for k in sorted(locked_by_prev_page)]

    # Check logical contradictions across directives
    overlap = resolved.forced_cuts & resolved.forbidden_cuts
    if overlap:
        m_i, b_i = sorted(overlap)[0]
        lbl = next(m.label for m in movements if m.index == m_i)
        raise FixesError(
            f"Conflicting fixes in {file_name}: the turn after {lbl}:{b_i} is both required "
            "('page starts at' / 'turn after' / 'keep pages') and forbidden "
            "('no page starts at' / 'no turn after')."
        )

    for start_cut, end_cut, p_num in resolved.locked_pages:
        lo = (0, 0) if start_cut is None else start_cut
        hi = (last_mvt.index + 1, 0) if end_cut is None else end_cut
        for fk in explicit_forced:
            if lo < fk < hi:
                lbl = next(m.label for m in movements if m.index == fk[0])
                raise FixesError(
                    f"Conflicting fixes in {file_name}: 'turn after {lbl}:{fk[1]}' falls inside "
                    f"locked previous page {p_num} from 'keep pages'."
                )

    if resolved.no_shrink and resolved.ok_to_shrink_pages:
        raise FixesError(
            f"Conflicting fixes in {file_name}: 'no shrink' cannot be combined with "
            "'ok to shrink page <n>'."
        )

    return resolved


def apply_tempo_overrides(
    systems: list[System],
    tempo_overrides: list[tuple[int, int, float]],
) -> list[System]:
    """Return a planning copy of `systems` with `tempo <bar> <bpm>` overrides applied forward."""
    if not tempo_overrides:
        return systems

    copied = copy.deepcopy(systems)
    overrides_by_mvt: dict[int, list[tuple[int, float]]] = {}
    for mvt_idx, bar_num, bpm in tempo_overrides:
        overrides_by_mvt.setdefault(mvt_idx, []).append((bar_num, float(bpm)))
    for ovs in overrides_by_mvt.values():
        ovs.sort(key=lambda t: t[0])

    for mvt_idx, ovs in overrides_by_mvt.items():
        flat_m: list[Measure] = [
            m
            for sys in copied
            if sys.movement_index == mvt_idx
            for m in sys.measures
            if not (m.bar_span == 0 and m.bar_start == 0)
        ]
        orig_change = [bool(m.has_tempo_change_start) for m in flat_m]
        for ov_idx, (start_bar, new_bpm) in enumerate(ovs):
            next_ov_bar = ovs[ov_idx + 1][0] if ov_idx + 1 < len(ovs) else None
            active = False
            for m_idx, m in enumerate(flat_m):
                if next_ov_bar is not None and m.bar_start >= next_ov_bar:
                    break
                in_target = m.bar_start <= start_bar <= m.bar_end
                if not active and (in_target or m.bar_start > start_bar):
                    active = True
                elif active and orig_change[m_idx]:
                    break
                if active:
                    m.tempo_bpm = float(new_bpm)
                    m.tempo_label = f"fix tempo={new_bpm:g}"
                    m.tempo_source = "fix"
                    m.tempo_is_fast = new_bpm >= 128.0
    return copied
