"""Rule-based musical tempo detection, modifier resolution, and beat-unit conversion."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
import pymupdf

from pageturner.barlines import read_number_from_crop
from pageturner.models import System

# =============================================================================
# Documented Tempo Word Table (quarter-note BPM)
# -----------------------------------------------------------------------------
# Base Italian/German/French classical tempo markings mapped to approximate
# quarter-note BPM. Compound meters (6/8, 9/8, 12/8) convert automatically to
# dotted-quarter beat BPM (`quarter_bpm * 2/3`), and cut/half-note meters
# (2/2, 3/2, C|) convert to half-note beat BPM (`quarter_bpm * 0.5`).
# =============================================================================
TEMPO_WORD_BPM: dict[str, float] = {
    "Grave": 40.0,
    "Largo": 46.0,
    "Lento": 52.0,
    "Larghetto": 60.0,
    "Adagio": 60.0,
    "Adagietto": 70.0,
    "Sostenuto": 76.0,
    "Andante": 84.0,
    "Maestoso": 88.0,
    "Andantino": 92.0,
    "Comodo": 96.0,
    "Moderato": 104.0,
    "Allegretto": 112.0,
    "Allegro": 132.0,
    "Animato": 132.0,
    "Agitato": 144.0,
    "Scherzo": 152.0,
    "Vivace": 156.0,
    "Vivo": 156.0,
    "Presto": 176.0,
    "Prestissimo": 196.0,
}

TEMPO_BASE_WORDS: tuple[str, ...] = tuple(TEMPO_WORD_BPM.keys())

TEMPO_MODIFIER_PHRASES: tuple[str, ...] = (
    "ma non troppo",
    "non troppo",
    "ma non tanto",
    "non tanto",
    "un poco",
    "poco",
    "molto",
    "assai",
    "con moto",
    "con brio",
    "con fuoco",
    "moderato",
    "sostenuto",
    "tranquillo",
    "pesante",
    "più mosso",
    "piu mosso",
    "più",
    "piu",
    "meno mosso",
    "meno",
    "tempo i",
    "tempo primo",
    "a tempo",
)

# Token words used in word-level NCC matching above staves
_TEMPO_OCR_TOKENS: tuple[str, ...] = tuple(
    sorted(
        set(TEMPO_BASE_WORDS)
        | {
            "Ma",
            "ma",
            "non",
            "troppo",
            "tanto",
            "Un",
            "un",
            "Poco",
            "poco",
            "Molto",
            "molto",
            "Assai",
            "assai",
            "con",
            "moto",
            "brio",
            "fuoco",
            "moderato",
            "sostenuto",
            "tranquillo",
            "pesante",
            "Più",
            "più",
            "Piu",
            "piu",
            "Meno",
            "meno",
            "mosso",
            "Tempo",
            "primo",
            "Primo",
            "a",
            "tempo",
            "I",
            "un poco",
            "ma non",
            "non troppo",
            "con moto",
            "più mosso",
            "meno mosso",
            "Tempo I",
            "a tempo",
        },
        key=len,
        reverse=True,
    )
)


@dataclass(frozen=True)
class TempoDetection:
    """Result of reading a tempo or metronome indication on the score."""

    quarter_bpm: float
    label: str
    source: str  # "metronome" | "word"
    metronome_unit: str = "quarter"  # "quarter" | "dotted-quarter" | "half"


def beat_unit_for_time_sig(ts_label: str) -> str:
    """Return musical beat unit name ('quarter', 'dotted-quarter', or 'half') for time signature."""
    if ts_label in ("6/8", "9/8", "12/8"):
        return "dotted-quarter"
    if ts_label in ("C|", "Alla breve", "2/2", "3/2", "4/2"):
        return "half"
    return "quarter"


def quarter_bpm_to_beat_bpm(quarter_bpm: float, ts_label: str) -> float:
    """Convert quarter-note BPM into beat-unit BPM consistent with `beats_per_bar_for_time_sig`."""
    unit = beat_unit_for_time_sig(ts_label)
    if unit == "dotted-quarter":
        return round(float(quarter_bpm) * (2.0 / 3.0), 2)
    if unit == "half":
        return round(float(quarter_bpm) * 0.5, 2)
    return round(float(quarter_bpm), 2)


MM_UNIT_QUARTERS = {"eighth": 0.5, "quarter": 1.0, "dotted-quarter": 1.5, "half": 2.0, "dotted-half": 3.0}


def mm_unit_in_quarters(mm_unit: str) -> float:
    """Length of a metronome unit in quarter notes (eighth = 0.5, dotted-quarter = 1.5, ...)."""
    return MM_UNIT_QUARTERS.get(mm_unit, 1.0)


def metronome_bpm_to_beat_bpm(mm_bpm: float, mm_unit: str, ts_label: str) -> float:
    """Convert a printed metronome marking `(mm_bpm, mm_unit)` into active meter beat-unit BPM."""
    if mm_unit == "beat":
        return round(float(mm_bpm), 2)
    q_bpm = float(mm_bpm) * mm_unit_in_quarters(mm_unit)
    return quarter_bpm_to_beat_bpm(q_bpm, ts_label)


def resolve_tempo_from_words(
    base_word: str | None,
    modifiers: list[str] | tuple[str, ...],
    current_quarter_bpm: float = 100.0,
    mvt_opening_quarter_bpm: float = 100.0,
) -> tuple[float, str] | None:
    """Resolve a tempo word + modifier list into `(quarter_bpm, normalized_label)`.

    Returns `None` if neither a recognized base tempo word nor an actionable standalone
    tempo modifier (`tempo i`, `a tempo`, `più/meno mosso`, etc.) is present.
    """
    mods_lower = [m.strip().lower() for m in modifiers if m.strip()]
    joined_mods = " ".join(mods_lower)

    if (
        "tempo i" in joined_mods
        or "tempo primo" in joined_mods
        or "a tempo" in joined_mods
        or (base_word is not None and base_word.lower() in ("tempo", "primo") and "i" in joined_mods)
    ):
        lbl = (
            "Tempo I"
            if (
                "tempo i" in joined_mods
                or "primo" in joined_mods
                or (base_word is not None and base_word.lower() in ("tempo", "primo"))
            )
            else "a tempo"
        )
        return (round(float(mvt_opening_quarter_bpm), 2), lbl)

    if base_word is not None:
        canonical = None
        for k in TEMPO_WORD_BPM:
            if k.lower() == base_word.strip().lower():
                canonical = k
                break
        if canonical is None:
            return None
        bpm = float(TEMPO_WORD_BPM[canonical])
        label_parts = [canonical]
    else:
        if any(p in joined_mods for p in ("più", "piu")):
            bpm = min(220.0, round(float(current_quarter_bpm) * 1.15, 2))
            return (bpm, "Più mosso")
        if "meno" in joined_mods:
            bpm = max(36.0, round(float(current_quarter_bpm) * 0.82, 2))
            return (bpm, "Meno mosso")
        return None

    base_ref = bpm
    applied_labels: list[str] = []

    if "molto" in joined_mods or "assai" in joined_mods:
        tag = "molto" if "molto" in joined_mods else "assai"
        applied_labels.append(tag)
        if base_ref >= 120.0:
            bpm *= 1.12
        elif base_ref <= 80.0:
            bpm *= 0.88
        else:
            bpm *= 1.08

    if "un poco" in joined_mods:
        applied_labels.append("un poco")
        bpm = bpm + 0.25 * (100.0 - bpm)
    elif "poco" in joined_mods:
        applied_labels.append("poco")
        bpm = bpm + 0.25 * (100.0 - bpm)

    if "ma non troppo" in joined_mods or "ma non tanto" in joined_mods:
        applied_labels.append("ma non troppo" if "troppo" in joined_mods else "ma non tanto")
        bpm = bpm + 0.30 * (100.0 - bpm)
    elif "non troppo" in joined_mods or "non tanto" in joined_mods:
        applied_labels.append("non troppo" if "troppo" in joined_mods else "non tanto")
        bpm = bpm + 0.30 * (100.0 - bpm)
    elif "moderato" in joined_mods and canonical.lower() != "moderato":
        applied_labels.append("moderato")
        bpm = bpm + 0.30 * (100.0 - bpm)

    if "con moto" in joined_mods or "con brio" in joined_mods or "con fuoco" in joined_mods:
        for cm in ("con moto", "con brio", "con fuoco"):
            if cm in joined_mods:
                applied_labels.append(cm)
                break
        bpm *= 1.10

    if "più" in joined_mods or "piu" in joined_mods:
        applied_labels.append("più")
        bpm *= 1.15 if base_ref >= 100.0 or "mosso" in joined_mods else 0.85

    if "meno" in joined_mods:
        applied_labels.append("meno")
        bpm *= 0.82 if base_ref >= 100.0 or "mosso" in joined_mods else 1.15

    for soft_mod in ("sostenuto", "tranquillo", "pesante"):
        if soft_mod in joined_mods and canonical.lower() != soft_mod:
            applied_labels.append(soft_mod)
            bpm *= 0.92

    bpm = max(32.0, min(230.0, round(bpm, 1)))
    if applied_labels:
        full_label = f"{label_parts[0]} {' '.join(applied_labels)}"
    else:
        full_label = label_parts[0]
    return (bpm, full_label)


@lru_cache(maxsize=512)
def _build_tempo_word_template(word: str, font_name: str = "tibo") -> np.ndarray:
    """Render tight grayscale-binarized template for NCC matching of tempo markings."""
    doc = pymupdf.open()
    page = doc.new_page(width=320, height=84)
    page.insert_text((8, 56), word, fontname=font_name, fontsize=28, color=(0, 0, 0))
    pix = page.get_pixmap(dpi=72, colorspace=pymupdf.csGRAY)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    bw = (arr < 185).astype(np.uint8) * 255
    ys, xs = np.where(bw > 0)
    doc.close()
    if len(ys) == 0:
        return np.zeros((12, 12), dtype=np.uint8)
    return bw[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()


def _read_bpm(crop: np.ndarray, s: float) -> tuple[int | None, float, object]:
    """Read the BPM number right of '=' (roman, bold or italic digits).

    Fallbacks, in order: digits that touch (one wide blob, e.g. "90") are split at their
    weakest column; then bold-italic templates are tried as well."""
    base = dict(
        staff_space=s,
        min_digit_h_s=0.45,
        max_digit_h_s=2.10,
        min_score=0.54,
        min_margin=0.02,
        filter_staff_connected_y=None,
    )
    fonts = ("tiro", "tibo", "tiit")
    res = read_number_from_crop(crop, font_styles=fonts, **base)
    if res[0] is not None:
        return res
    split = _split_touching_digits(crop, s)
    for img, fs in ((split, fonts), (crop, fonts + ("tibi",)), (split, fonts + ("tibi",))):
        if img is None:
            continue
        r = read_number_from_crop(img, font_styles=fs, **base)
        if r[0] is not None:
            return r
    return res


def _split_touching_digits(crop: np.ndarray, s: float) -> np.ndarray | None:
    """Cut blobs wider than one digit at their weakest columns; None if nothing to cut."""
    bw = (crop < 160).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    split = crop.copy()
    changed = False
    for lbl in range(1, n):
        x, y, w, h, _ = [int(v) for v in st[lbl]]
        # A single digit is at most ~0.8 of its height wide; wider blobs hold several digits.
        if h < 0.45 * s or w < 1.05 * h:
            continue
        n_dig = max(2, int(round(w / (0.62 * h))))
        prof = bw[y : y + h, x : x + w].sum(axis=0).astype(np.float64)
        for k in range(1, n_dig):
            c = int(round(k * w / n_dig))
            half = int(0.18 * w / n_dig) + 1
            lo, hi = max(1, c - half), min(w - 1, c + half)
            if hi <= lo:
                continue
            cut = lo + int(np.argmin(prof[lo:hi]))
            split[y : y + h, x + cut] = 255
            changed = True
    return split if changed else None


def _note_flag_and_dot(note_patch: np.ndarray, s: float) -> tuple[bool, bool]:
    """For the note left of '=': (has a flag, has an augmentation dot).

    The dot must be its own small component right of the notehead (a piece of a flag is not
    a dot); a flag is ink reaching right of the stem in the stem's upper part."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(note_patch, connectivity=8)
    if n <= 1:
        return (False, False)
    main = 1 + int(np.argmax(st[1:, cv2.CC_STAT_HEIGHT]))
    mx, my, mw, mh, _ = [int(v) for v in st[main]]
    has_dot = False
    dmax = max(4, int(round(0.45 * s)))
    for lbl in range(1, n):
        if lbl == main:
            continue
        x, y, w, h, a = [int(v) for v in st[lbl]]
        if (
            2 <= w <= dmax
            and 2 <= h <= dmax
            and a >= 3
            and x >= mx + 0.4 * mw
            and y + h >= my + 0.5 * mh
            and abs(w - h) <= max(2, 0.4 * max(w, h))
        ):
            has_dot = True
    comp = (lab[my : my + mh, mx : mx + mw] == main).astype(np.uint8)
    runs = np.zeros(mw, dtype=np.int32)
    for c in range(mw):
        col = comp[:, c]
        best = cur = 0
        for v in col:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        runs[c] = best
    stem_c = int(np.argmax(runs))
    has_flag = False
    if runs[stem_c] >= 0.85 * s:
        ys = np.nonzero(comp[:, stem_c])[0]
        top = int(ys.min())
        # Any ink (the flag may be drawn as its own piece) right of the stem's upper part.
        whole = (note_patch[my : my + mh, mx : min(note_patch.shape[1], mx + mw + int(round(1.2 * s)))] > 0)
        upper = whole[top : top + max(2, int(round(0.45 * (ys.max() - top)))), :]
        right = upper[:, min(upper.shape[1], stem_c + 2) :]
        if right.size and right.any():
            reach = int(np.nonzero(right.any(axis=0))[0].max()) + 2
            has_flag = reach >= 0.3 * s
    return (has_flag, has_dot)


def _detect_metronome_mark(
    gray_band: np.ndarray,
    bw_band: np.ndarray,
    staff_space: float,
) -> TempoDetection | None:
    """Look for a printed metronome marking (`[notehead] = <BPM>`) in `gray_band`."""
    if bw_band.size == 0 or bw_band.shape[0] < 6 or bw_band.shape[1] < 16:
        return None
    s = staff_space
    # Find strictly isolated horizontal bar components forming '=' (reject beams & ledgers)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(bw_band, connectivity=8)
    bars: list[tuple[int, int, int, int]] = []
    min_h_bar_w = max(3, int(round(0.35 * s)))
    max_h_bar_w = max(min_h_bar_w + 2, int(round(1.35 * s)))
    max_h_bar_h = max(3, int(round(0.26 * s)))
    for lbl in range(1, n_cc):
        x, y, w, h, area = [int(v) for v in stats[lbl]]
        if min_h_bar_w <= w <= max_h_bar_w and 1 <= h <= max_h_bar_h and area >= 0.70 * w * h:
            bars.append((x, y, w, h))

    if len(bars) < 2:
        return None

    bars.sort(key=lambda b: (b[0], b[1]))
    pad_v = max(2, int(round(0.35 * s)))
    eq_candidates: list[tuple[int, int, int, int]] = []
    for i in range(len(bars)):
        x1, y1, w1, h1 = bars[i]
        for j in range(i + 1, len(bars)):
            x2, y2, w2, h2 = bars[j]
            if abs(x1 - x2) <= 0.22 * s and abs(w1 - w2) <= 0.25 * s:
                v_gap = y2 - (y1 + h1)
                if max(1, int(round(0.10 * s))) <= v_gap <= max(4, int(round(0.55 * s))):
                    ex0 = min(x1, x2)
                    ey0 = y1
                    ex1 = max(x1 + w1, x2 + w2)
                    ey1 = y2 + h2
                    above_empty = int((bw_band[max(0, ey0 - pad_v) : ey0, ex0:ex1] > 0).sum()) == 0
                    below_empty = (
                        int((bw_band[ey1 : min(bw_band.shape[0], ey1 + pad_v), ex0:ex1] > 0).sum()) == 0
                    )
                    if above_empty and below_empty:
                        eq_candidates.append((ex0, ey0, ex1, ey1))

    for ex0, ey0, ex1, ey1 in eq_candidates:
        eq_cy = 0.5 * (ey0 + ey1)
        # Read integer BPM strictly to the right of '=' aligned vertically with '='
        num_x0 = ex1 + max(2, int(round(0.12 * s)))
        num_x1 = min(gray_band.shape[1], ex1 + int(round(5.0 * s)))
        num_y0 = max(0, ey0 - int(round(1.5 * s)))
        num_y1 = min(gray_band.shape[0], ey1 + int(round(1.3 * s)))
        if num_x1 - num_x0 < max(8, int(round(0.8 * s))) or num_y1 - num_y0 < 6:
            continue
        bpm_val, conf, num_bbox = _read_bpm(gray_band[num_y0:num_y1, num_x0:num_x1], s)
        if bpm_val is None or num_bbox is None or not (24 <= bpm_val <= 260) or conf < 0.54:
            continue
        if abs((num_y0 + num_bbox.cy) - eq_cy) > 0.65 * s:
            continue

        # Inspect note glyph strictly to the left of '=' (must have note+stem >= 0.85s tall)
        note_x0 = max(0, ex0 - int(round(2.8 * s)))
        note_x1 = max(note_x0 + 1, ex0 - max(1, int(round(0.12 * s))))
        note_y0 = max(0, int(round(eq_cy - 2.3 * s)))
        note_y1 = min(bw_band.shape[0], int(round(eq_cy + 1.2 * s)))
        note_patch = bw_band[note_y0:note_y1, note_x0:note_x1]
        if note_patch.size == 0 or int((note_patch > 0).sum()) < 8:
            continue
        n_np, _, st_np, _ = cv2.connectedComponentsWithStats(note_patch, connectivity=8)
        has_note_glyph = any(
            int(st_np[lbl, cv2.CC_STAT_HEIGHT]) >= 0.85 * s
            and int(st_np[lbl, cv2.CC_STAT_WIDTH]) <= 2.2 * s
            for lbl in range(1, n_np)
        )
        if not has_note_glyph:
            continue

        mm_unit = "quarter"
        cnts, hier = cv2.findContours(note_patch, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        has_hollow = False
        if hier is not None:
            for c_idx, cnt in enumerate(cnts):
                if hier[0][c_idx][3] != -1:
                    _, _, hw, hh = cv2.boundingRect(cnt)
                    if hw >= max(2, int(round(0.22 * s))) and hh >= max(2, int(round(0.18 * s))):
                        has_hollow = True
                        break
        has_flag, has_dot = _note_flag_and_dot(note_patch, s)
        if has_hollow:
            mm_unit = "dotted-half" if has_dot else "half"
        elif has_flag:
            mm_unit = "eighth"
        elif has_dot:
            mm_unit = "dotted-quarter"

        q_bpm = round(float(bpm_val) * mm_unit_in_quarters(mm_unit), 1)
        unit_sym = {"eighth": "e", "quarter": "q", "dotted-quarter": "q.", "half": "h", "dotted-half": "h."}[mm_unit]
        return TempoDetection(
            quarter_bpm=q_bpm,
            label=f"MM {unit_sym}={bpm_val}",
            source="metronome",
            metronome_unit=mm_unit,
        )
    return None


@lru_cache(maxsize=2)
def _get_tempo_templates() -> tuple[tuple[str, int, int, float, np.ndarray], ...]:
    """Precompute normalized float32 templates for all tempo tokens and fonts."""
    items: list[tuple[str, int, int, float, np.ndarray]] = []
    for tok in _TEMPO_OCR_TOKENS:
        for font in ("tibo", "tiro", "tiit"):
            tmpl = _build_tempo_word_template(tok, font_name=font)
            t_h, t_w = tmpl.shape
            if t_h <= 0 or t_w <= 0:
                continue
            pad_t = tmpl.astype(np.float32)
            if float(pad_t.std()) < 1e-3:
                continue
            items.append((tok, t_h, t_w, t_w / float(t_h), pad_t))
    return tuple(items)


def _match_word_clusters(
    bw_band: np.ndarray,
    staff_space: float,
    dilate_factor_s: float,
    min_score: float = 0.56,
) -> list[tuple[int, int, str, float]]:
    """Group ink horizontally and match candidate tokens against tempo/modifier templates."""
    s = staff_space
    k_w = max(2, int(round(dilate_factor_s * s)))
    dil = cv2.dilate(bw_band, cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1)), iterations=1)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)

    templates = _get_tempo_templates()
    hits: list[tuple[int, int, str, float]] = []
    min_h = max(6, int(round(0.65 * s)))
    max_h = int(round(2.75 * s))
    min_w = max(6, int(round(0.95 * s)))

    for lbl in range(1, n_cc):
        cx, cy, cw, ch, _ = [int(v) for v in stats[lbl]]
        if ch < min_h or ch > max_h or cw < min_w:
            continue
        if cw > int(round(18.0 * s)):
            continue
        sub_bw = bw_band[cy : cy + ch, cx : cx + cw]
        ys, xs = np.where(sub_bw > 0)
        if len(ys) < 10:
            continue
        tight = sub_bw[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        th, tw = tight.shape
        if th < 6 or tw < 6:
            continue
        cand_aspect = tw / float(th)
        tight_f32 = tight.astype(np.float32)

        best_tok: str | None = None
        best_sc = min_score
        for tok, t_h, t_w, tmpl_aspect, pad_t in templates:
            if not (0.62 * tmpl_aspect <= cand_aspect <= 1.62 * tmpl_aspect):
                continue
            resized = cv2.resize(tight_f32, (t_w, t_h), interpolation=cv2.INTER_AREA)
            if float(resized.std()) < 1e-3:
                continue
            pad_c = np.zeros((t_h + 2, t_w + 2), dtype=np.float32)
            pad_c[1:-1, 1:-1] = resized
            sc = float(cv2.matchTemplate(pad_c, pad_t, cv2.TM_CCOEFF_NORMED).max())
            if sc > best_sc:
                best_sc = sc
                best_tok = tok
        if best_tok is not None:
            hits.append((cx, cy + ch // 2, best_tok, best_sc))
    return hits


def detect_tempo_in_region(
    gray: np.ndarray,
    system: System,
    x_start: float,
    x_end: float,
    *,
    is_movement_start: bool = False,
    prev_system_y_floor: float = 0.0,
    current_quarter_bpm: float = 100.0,
    mvt_opening_quarter_bpm: float = 100.0,
) -> TempoDetection | None:
    """Detect metronome mark or tempo heading + modifiers in `[x_start, x_end]` above `system`.

    Words are only looked for in the usual band above the staff. A metronome mark (a note,
    '=' and a number: hard to mistake for anything else) is also looked for higher up, to
    METRONOME_MAX_UP_S, when the usual band has nothing: marks stacked above fingerings or
    high notes sit there. The band never reaches into the line above (`prev_system_y_floor`).
    """
    max_up_s = 6.2 if is_movement_start else 4.6
    found = _detect_tempo_in_band(
        gray, system, x_start, x_end, max_up_s, prev_system_y_floor,
        current_quarter_bpm, mvt_opening_quarter_bpm, words=True,
    )
    if found is None and METRONOME_MAX_UP_S > max_up_s:
        found = _detect_tempo_in_band(
            gray, system, x_start, x_end, METRONOME_MAX_UP_S, prev_system_y_floor,
            current_quarter_bpm, mvt_opening_quarter_bpm, words=False,
        )
    return found


METRONOME_MAX_UP_S = 8.0


def _detect_tempo_in_band(
    gray: np.ndarray,
    system: System,
    x_start: float,
    x_end: float,
    max_up_s: float,
    prev_system_y_floor: float,
    current_quarter_bpm: float,
    mvt_opening_quarter_bpm: float,
    *,
    words: bool,
) -> TempoDetection | None:
    h, w = gray.shape
    s = system.staff_space
    y0 = system.line_ys[0]

    ya = max(int(round(prev_system_y_floor)), max(0, int(round(y0 - max_up_s * s))))
    yb = min(h, int(round(y0 - 0.15 * s)))
    xa = max(0, int(round(x_start)))
    xb = min(w, int(round(x_end)))
    if yb <= ya + 6 or xb <= xa + 12:
        return None

    band = gray[ya:yb, xa:xb]
    bw = (band < 192).astype(np.uint8) * 255
    # Zero components anchored directly on the top staff border (high ledger notes / stems)
    n_b, b_lbls, b_st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    for lbl in range(1, n_b):
        _, cy, _, ch, _ = [int(v) for v in b_st[lbl]]
        if cy + ch >= bw.shape[0] - 1:
            bw[b_lbls == lbl] = 0

    if int((bw > 0).sum()) < 12:
        return None

    # 1. Printed metronome mark has top priority when legible
    mm_det = _detect_metronome_mark(band, bw, s)
    if mm_det is not None:
        return mm_det
    if not words:
        return None

    # 2. Match word clusters across tight (0.28s) and wide-tracked (0.56s) engraving spacing
    tight_hits = _match_word_clusters(bw, s, dilate_factor_s=0.28, min_score=0.56)
    wide_hits = _match_word_clusters(bw, s, dilate_factor_s=0.56, min_score=0.55)
    combined = tight_hits + wide_hits
    if not combined:
        return None

    # Deduplicate overlapping hits by baseline proximity & horizontal proximity, keeping highest score
    combined.sort(key=lambda t: t[3], reverse=True)
    kept: list[tuple[int, int, str, float]] = []
    for cand in combined:
        cx, cy, tok, sc = cand
        if any(abs(cx - kx) < 1.1 * s and abs(cy - ky) < 1.0 * s for kx, ky, _, _ in kept):
            continue
        kept.append(cand)
    kept.sort(key=lambda t: (t[1], t[0]))

    base_map = {k.lower(): k for k in TEMPO_BASE_WORDS}
    base_hit: tuple[int, int, str, float] | None = None
    for item in kept:
        low = item[2].lower()
        if low in base_map and (base_hit is None or item[3] > base_hit[3]):
            # Prefer a genuine tempo word over standalone modifier unless Tempo I
            if low == "sostenuto" and any(k[2].lower() in base_map and k[2].lower() != "sostenuto" for k in kept):
                continue
            if low == "tempo" and not any(k[2].lower() in ("i", "primo", "tempo i") for k in kept):
                continue
            base_hit = (item[0], item[1], base_map[low], item[3])

    anchor_y = base_hit[1] if base_hit is not None else kept[0][1]
    co_linear_mods = [
        tok for (_, ky, tok, _) in kept if abs(ky - anchor_y) <= 1.25 * s and tok.lower() not in base_map
    ]
    # Also include secondary base words such as 'moderato' or 'sostenuto' acting as modifiers
    if base_hit is not None:
        for _, ky, tok, _ in kept:
            if abs(ky - anchor_y) <= 1.25 * s and tok.lower() in ("moderato", "sostenuto"):
                if tok.lower() != base_hit[2].lower():
                    co_linear_mods.append(tok)

    resolved = resolve_tempo_from_words(
        base_word=base_hit[2] if base_hit is not None else None,
        modifiers=co_linear_mods,
        current_quarter_bpm=current_quarter_bpm,
        mvt_opening_quarter_bpm=mvt_opening_quarter_bpm,
    )
    if resolved is None:
        return None
    q_bpm, lbl = resolved
    return TempoDetection(quarter_bpm=q_bpm, label=lbl, source="word")
