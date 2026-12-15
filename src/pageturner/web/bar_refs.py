"""Strict bar-reference parser and formatter for the Page Turner web UI."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pageturner.models import Movement

_RE_BARE_BAR = re.compile(
    r"^(?:(?:m\.?|meas\.?|measure|bar)\s*)?([0-9]+)$",
    re.IGNORECASE,
)
_RE_MVT_BAR = re.compile(
    r"^(?:(?:mvt\.?|movement)\s+|m\.\s*)?([IVXivx]+|[0-9]+)\s*(?::|\s+)\s*(?:(?:m\.?|meas\.?|measure|bar)\s*)?([0-9]+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BarRefResult:
    """Parsed bar reference resolved against a piece's movement list."""

    ok: bool
    movement_index: int | None = None
    movement_label: str | None = None
    bar: int | None = None
    bar_ref: str | None = None
    next_bar_ref: str | None = None
    confirmation: str | None = None
    error: str | None = None
    ambiguous: bool = False
    choices: list[dict] = field(default_factory=list)


def _format_confirmation(mvt: Movement, bar: int, movements: list[Movement]) -> tuple[str, str, str]:
    bar_ref = f"{mvt.label}:{bar}"
    multi = len(movements) > 1
    if bar < mvt.bar_count:
        next_bar = bar + 1
        next_ref = f"{mvt.label}:{next_bar}"
        start_desc = f"Movement {mvt.label} bar {next_bar}" if multi else f"bar {next_bar}"
    else:
        nxt_mvt = next((m for m in movements if m.index == mvt.index + 1), None)
        if nxt_mvt is not None:
            next_ref = f"{nxt_mvt.label}:1"
            start_desc = f"Movement {nxt_mvt.label} bar 1"
        else:
            next_ref = bar_ref
            start_desc = "end of piece"
    turn_desc = f"Movement {mvt.label} bar {bar}" if multi else f"bar {bar}"
    if start_desc == "end of piece":
        conf = f"Turn after {turn_desc} (end of piece)."
    else:
        conf = f"Turn after {turn_desc} — the new page starts at {start_desc}."
    return (bar_ref, next_ref, conf)


def parse_bar_reference(raw: str, movements: list[Movement]) -> BarRefResult:
    """Parse bare (`232`, `m.232`, `m232`, `bar 232`) or movement-qualified (`II:18`, `II 18`, `2:18`) bar refs."""
    if not movements:
        return BarRefResult(ok=False, error="No movements are loaded yet.")

    cleaned = " ".join((raw or "").strip().split())
    if not cleaned:
        return BarRefResult(
            ok=False,
            error="Enter a bar number (for example: 232, m.232, bar 232, or II:18).",
        )

    m_bare = _RE_BARE_BAR.match(cleaned)
    if m_bare:
        bar = int(m_bare.group(1))
        if bar <= 0:
            return BarRefResult(ok=False, error="Bar numbers start at 1.")
        matches = [m for m in movements if 1 <= bar <= m.bar_count]
        if not matches:
            ranges = ", ".join(f"{m.label}: 1–{m.bar_count}" for m in movements)
            return BarRefResult(
                ok=False,
                error=f"Bar {bar} is out of range (valid bars: {ranges}).",
            )
        if len(matches) > 1:
            choices = [
                {
                    "movement_index": m.index,
                    "movement_label": m.label,
                    "bar": bar,
                    "bar_ref": f"{m.label}:{bar}",
                }
                for m in matches
            ]
            opts = ", ".join(c["bar_ref"] for c in choices)
            return BarRefResult(
                ok=False,
                ambiguous=True,
                choices=choices,
                error=f"Bar {bar} exists in more than one movement. Pick one: {opts}.",
            )
        mvt = matches[0]
        bar_ref, next_ref, conf = _format_confirmation(mvt, bar, movements)
        return BarRefResult(
            ok=True,
            movement_index=mvt.index,
            movement_label=mvt.label,
            bar=bar,
            bar_ref=bar_ref,
            next_bar_ref=next_ref,
            confirmation=conf,
        )

    m_mvt = _RE_MVT_BAR.match(cleaned)
    if m_mvt:
        mvt_tok = m_mvt.group(1).strip()
        bar = int(m_mvt.group(2))
        by_token: dict[str, Movement] = {}
        for m in movements:
            by_token[m.label.upper()] = m
            by_token[str(m.index)] = m
        mvt = by_token.get(mvt_tok.upper())
        if mvt is None:
            avail = ", ".join(f"{m.label} ({m.index})" for m in movements)
            return BarRefResult(
                ok=False,
                error=f"Unknown movement '{mvt_tok}'. Available movements: {avail}.",
            )
        if bar <= 0 or bar > mvt.bar_count:
            return BarRefResult(
                ok=False,
                error=f"Bar {bar} is out of range for Movement {mvt.label} (valid: 1–{mvt.bar_count}).",
            )
        bar_ref, next_ref, conf = _format_confirmation(mvt, bar, movements)
        return BarRefResult(
            ok=True,
            movement_index=mvt.index,
            movement_label=mvt.label,
            bar=bar,
            bar_ref=bar_ref,
            next_bar_ref=next_ref,
            confirmation=conf,
        )

    return BarRefResult(
        ok=False,
        error=(
            f"Could not read bar reference '{cleaned}'. "
            "Use a bar like 232, m.232, m232, bar 232, or II:18 / 2:18."
        ),
    )
