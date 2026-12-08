# Build 1 Report: Page Turner (`jasperlwood/page-turner`)

## Input & Configuration
- **Private input used:** `brahms_op25_violin.pdf` (20 pages: p1 = cover/title page omitted from output, p2–p20 = 19 music pages, 4 movements) resolved from `$PAGE_TURNER_PRIVATE_DIR`.
- **Render resolution:** `72.0 dpi` native scan (`1850x2441 px`, no upscaling; `--dpi auto`).
- **Staff x-alignment tolerance:** `0.01 in` = `0.72 px` at `72.0 dpi` (`3.0 px` at `300 dpi`). Max observed `staff_x0` deviation across all pages in both runs: **`0.0 px`**.
- **Auto mode summary:** `23` iPad portrait pages, `22` turns, **`100.0%` scale on every page** (`0` scaled pages), `12` added line-start bar numbers (`bar 1` of 4 movements + 8 mid-line continuations), **`PASS (223/223 lines pixel-exact, 0 overlaps, 0 foreign ink, all lines numbered)`**, `100%` `"treble"` clefs across all turns, `4` flagged cut crossings (slurs/hairpins near mid-line barlines).
- **Manual mode summary (`--turns "51,78,132,185,236,289,335"`):** `24` iPad portrait pages, `23` turns, **`100.0%` scale on every page** (`0` scaled pages), `16` added line-start bar numbers, **`PASS (227/227 lines pixel-exact, 0 overlaps, 0 foreign ink, all lines numbered)`**, `100%` `"treble"` clefs across all turns, `3` flagged cut crossings.

## Playtest Fixes Completed on `build-1` (PR #1)
### Round 1 & Round 2
- Cover page, headers, footers, page numbers, and left-margin `"Violine"` labels stripped; slope-aware staff spans and exact `Barline.x_right` cuts; standalone left-aligned half-lines; engraved continuation clef+key spliced `<= 1` full line back (`MissingClefKeyHeaderError` exit code `3`); strict `resolve_input_pdf`; treble-only violin clefs; Henle Style C multi-bar rest detection; rebuilt `verify_bar_counts` continuity check; light-grey `"p. N · XX%"` footer on every page.

### Round 3
1. **Prefer 100% scale in Auto mode & `< 4`-line exception (`models.py`, `config.py`, `turns.py`, `report.py`):** Added two-pass auto planning: Pass 1 strictly chooses `100.0%` layouts using good turns (`> 1`-bar rests: multi-bar rests `>= 2` or 2+ consecutive rest/cue bars, plus movement ends) with `>= 4` lines per page; Pass 2 scales down (`>= 90%`) only when staying at `100%` would create a `< 4`-line page, reporting `scale_reason` per scaled page. Brahms Auto renders **all 23 pages at 100.0% scale**.
2. **Manual mode `--turns` (`turns.py`, `cli.py`, `report.py`):** Added `--turns` accepting comma-separated page-start bars (`"51,78,132,185,236,289,335"`, supporting movement prefixes such as `"II:51"` and inheriting the previous movement). Movements with manual turns cut at exact requested barlines (preserving alignment, half lines, continuation clefs, numbering, continuity check, and footer), auto-planning unspecified subsequent movements, and failing loudly with `ManualTurnError` (exit code `4`, no PDF written) when any requested turn is invalid or cannot fit at `>= 90%`.
3. **True strict bar numbering (`staffs.py`, `barlines.py`, `symbols.py`, `check.py`):** Removed all anchor-delta distribution and silent narrow-bar merging. Tightened 0-gap barline notehead/beam rejection (`min_beam_t = 0.31 * s`), sharp staff-line fitting on skewed scans, OCR truncation/top-edge guards, opening `|:` repeat skips, and opening anacrusis handling. Strict continuity passes all 215 Brahms systems with 0 disagreements (`373, 321, 235, 422`), and unexplained conflicts raise `BarCountMismatchError` naming the system and bars with zero PDF output.

### Reruns, Caching & Fixes System
1. **Byte-deterministic output (`layout.py`):** Stripped variable PDF creation/mod timestamps and random trailer IDs (`no_new_id=True`) so identical PDF + fixes runs emit byte-identical PDFs, JSON/MD reports, and `.pageturner.json` files.
2. **Persistent analysis cache (`cache.py`, `cli.py`):** Saves all detected systems, barlines, bar numbers, rests, and chosen turns to `<stem>.pageturner.json` in `out/` (gitignored). Reruns load the cache and skip re-analysis completely; any source PDF SHA-256 change invalidates the cache and triggers re-analysis.
3. **Strict fixes files (`fixes.py`, `turns.py`, `cli.py`, `report.py`):** Supports `--fixes PATH` or auto-discovered `<stem>.fixes.txt` with exact directives `turn after <bar>`, `no turn after <bar>`, `keep pages <a>-<b>`, `ok to shrink page <n>`, and `no shrink` (`#` comments supported). Any unrecognized syntax or conflicting rule fails loudly (`FixesError`, exit code `5`) with zero PDFs written. Reports include `## Applied Fixes` and `## Changes vs Last Run`.

### Image Integrity Check & Bar-Number Coverage Fix
1. **Root-cause fix for faint extra marks & deleted text (`ownership.py`, `staffs.py`, `layout.py`):** Replaced geometric midpoint crop slicing and `_clean_stray_neighbor_ink` (`< 210` border component deletion, which had clipped tall ledger notes like Brahms Mvt IV bars 131–133 and deleted low dynamics like `p`/`dim.`/`sempre dim.`/`più p` under lines 134 and 143 while leaving `210..253` anti-aliased ghost halos) with page-level 2D connected-component + ledger-ladder + Euclidean distance-transform partitioning (`compute_page_staff_ownership`) and baseline-preserving outer chrome removal (`"Violine"`, `"KLAVIER-QUARTETT"`, headers/footers) without slicing movement-opening text (`"Allegro"`, `"Opus 25"`).
2. **Automatic pre-write pixel integrity check (`integrity.py`, `layout.py`, `cli.py`):** Added `verify_image_integrity` (raising `ImageIntegrityError`, CLI exit code `6`, writing zero PDFs on failure). Before writing any output PDF, it independently extracts every embedded PNG and text word from serialized PDF bytes to verify: (a) zero pairwise overlap between pasted pieces or with page/footer bounds, (b) uniform scaling and strict source-band containment, (c) zero leaked foreign-staff/chrome ink, (d) pixel-for-pixel exact match (`np.array_equal`, 0 delta) against the source region outside masked foreign fringes (including continuation clef+key patches), and (e) bar-number presence on every output line.
3. **Bar numbers on every line & consistent typography (`barlines.py`, `barnumbers.py`, `turns.py`, `cache.py`):** Added `detect_printed_bar_number_presence` (separate from strict template OCR) stored as `has_printed_bar_number` in `CACHE_SCHEMA_VERSION = 2` so printed numbers are preserved untouched (zero double-striking, zero accidental hiding) while every unnumbered line—including movement `bar 1` lines and mid-line continuations—gets an added bar number (`12` added in Brahms auto, `16` in Brahms manual). Measured font slant (`tiro` vs `tiit`) and ink gray level (`color=(g, g, g)`, never red) match the engraved print.
4. **Tests (`tests/`):** Added `tests/test_integrity.py` covering tight neighbor crops/zero ghost halos, full bar-number coverage & style consistency, pixel tampering, overlapping rects, foreign ink bleed, missing bar numbers, and CLI exit code `6` — **41/41 passing (0 failed, 0 skipped)**.

## Bar-Count & Continuity Check per Movement (Both Runs)
| Movement | Original Span | Original Bars | Output Bars (Auto) | Output Bars (Manual) | Status |
|---|---|---:|---:|---:|---|
| I | p2 S1 – p7 S11 | 373 | 373 | 373 | PASS (exact 1..373, 0 gaps/dups) |
| II | p8 S1 – p12 S11 | 321 | 321 | 321 | PASS (exact 1..321, 0 gaps/dups) |
| III | p13 S1 – p16 S7 | 235 | 235 | 235 | PASS (exact 1..235, 0 gaps/dups) |
| IV | p16 S8 – p20 S11 | 422 | 422 | 422 | PASS (exact 1..422, 0 gaps/dups) |

---

## Run 1: Brahms Auto Mode (`out/brahms_v5_auto`)
- **Output:** `23` pages, `22` turns, `min_observed_scale = 100.0%`, `Image integrity check = PASS (223/223 lines pixel-exact, 0 overlaps, 0 foreign ink, all lines numbered)`.
- **Per-page scales:** p.1 100%, p.2 100%, p.3 100%, p.4 100%, p.5 100%, p.6 100%, p.7 100%, p.8 100%, p.9 100%, p.10 100%, p.11 100%, p.12 100%, p.13 100%, p.14 100%, p.15 100%, p.16 100%, p.17 100%, p.18 100%, p.19 100%, p.20 100%, p.21 100%, p.22 100%, p.23 100%.
- **Scaled pages (< 100%):** None — all pages rendered at 100.0% scale.
- **Reference comparison (`brahms_op25_expected_turns.json`):** `13 / 19` `(movement, orig_page, orig_system)` matches (`10 / 19` exact `cut_after_bar`, `12 / 19` exact `mid_line`).

### Auto Turn List
| Turn | Output Page | Movement | Orig Page / Sys | Cut After Bar | Next Page Starts Bar | Mid-Line | Reason | Clef / Key |
|---:|---:|---|---|---:|---:|---|---|---|
| 1 | 1 | I | p2 S8 | 54 | 55 | no | trailing rest | treble, -2 |
| 2 | 2 | I | p3 S8 | 104 | 105 | yes | 3-bar rest | treble, +2 |
| 3 | 3 | I | p4 S6 | 183 | 184 | no | whole rest | treble, -2 |
| 4 | 4 | I | p5 S8 | 236 | 237 | yes | whole rest | treble, 0 |
| 5 | 5 | I | p6 S7 | 290 | 291 | no | 2-bar rest | treble, -2 |
| 6 | 6 | I | p7 S6 | 334 | 335 | no | whole rest | treble, -2 |
| 7 | 7 | I | p7 S11 | 373 | II:1 | no | end of movement | treble, -2 |
| 8 | 8 | II | p8 S12 | 63 | 64 | no | whole rest | treble, -4 |
| 9 | 9 | II | p9 S11 | 126 | 127 | no | 4-bar rest | treble, -4 |
| 10 | 10 | II | p10 S7 | 176 | 177 | no | 4-bar rest | treble, -4 |
| 11 | 11 | II | p11 S5 | 225 | 226 | yes | whole rest | treble, -3 |
| 12 | 12 | II | p11 S12 | 259 | 260 | no | whole rest | treble, -3 |
| 13 | 13 | II | p12 S11 | 321 | III:1 | no | end of movement | treble, 0 |
| 14 | 14 | III | p13 S10 | 60 | 61 | yes | cue rest bar | treble, -3 |
| 15 | 15 | III | p14 S10 | 102 | 103 | yes | trailing rest | treble, -3 |
| 16 | 16 | III | p15 S8 | 148 | 149 | yes | 4-bar rest; rest/cue follows | treble, -3 |
| 17 | 17 | III | p16 S6 | 220 | 221 | yes | 2-bar rest | treble, -3 |
| 18 | 18 | IV | p16 S13 | 57 | 58 | no | 3-bar rest | treble, -2 |
| 19 | 19 | IV | p17 S7 | 115 | 116 | no | repeat section end | treble, -2 |
| 20 | 20 | IV | p18 S4 | 210 | 211 | no | whole rest | treble, +1 |
| 21 | 21 | IV | p19 S4 | 273 | 274 | yes | cue rest bar | treble, -2 |
| 22 | 22 | IV | p19 S11 | 328 | 329 | no | 7-bar rest | treble, -2 |

### Auto Page Scales
| Output Page | Lines | Scale | Bar Span | Original Span | Scale Reason |
|---:|---:|---:|---|---|---|
| 1 | 8 | 100.0% | Mvt I b1–b54 | p2 S1..p2 S8 | — |
| 2 | 11 | 100.0% | Mvt I b55–b104 | p2 S9..p3 S8 | — |
| 3 | 11 | 100.0% | Mvt I b105–b183 | p3 S8..p4 S6 | — |
| 4 | 12 | 100.0% | Mvt I b184–b236 | p4 S7..p5 S8 | — |
| 5 | 10 | 100.0% | Mvt I b237–b290 | p5 S8..p6 S7 | — |
| 6 | 10 | 100.0% | Mvt I b291–b334 | p6 S8..p7 S6 | — |
| 7 | 5 | 100.0% | Mvt I b335–b373 | p7 S7..p7 S11 | — |
| 8 | 12 | 100.0% | Mvt II b1–b63 | p8 S1..p8 S12 | — |
| 9 | 11 | 100.0% | Mvt II b64–b126 | p9 S1..p9 S11 | — |
| 10 | 8 | 100.0% | Mvt II b127–b176 | p9 S12..p10 S7 | — |
| 11 | 10 | 100.0% | Mvt II b177–b225 | p10 S8..p11 S5 | — |
| 12 | 8 | 100.0% | Mvt II b226–b259 | p11 S5..p11 S12 | — |
| 13 | 11 | 100.0% | Mvt II b260–b321 | p12 S1..p12 S11 | — |
| 14 | 10 | 100.0% | Mvt III b1–b60 | p13 S1..p13 S10 | — |
| 15 | 11 | 100.0% | Mvt III b61–b102 | p13 S10..p14 S10 | — |
| 16 | 10 | 100.0% | Mvt III b103–b148 | p14 S10..p15 S8 | — |
| 17 | 10 | 100.0% | Mvt III b149–b220 | p15 S8..p16 S6 | — |
| 18 | 8 | 100.0% | Mvt III b221–Mvt IV b57 | p16 S6..p16 S13 | — |
| 19 | 7 | 100.0% | Mvt IV b58–b115 | p17 S1..p17 S7 | — |
| 20 | 10 | 100.0% | Mvt IV b116–b210 | p17 S8..p18 S4 | — |
| 21 | 11 | 100.0% | Mvt IV b211–b273 | p18 S5..p19 S4 | — |
| 22 | 8 | 100.0% | Mvt IV b274–b328 | p19 S4..p19 S11 | — |
| 23 | 11 | 100.0% | Mvt IV b329–b422 | p20 S1..p20 S11 | — |

---

## Run 2: Brahms Manual Mode (`--turns "51,78,132,185,236,289,335"`, `out/brahms_v5_manual`)
- **Output:** `24` pages, `23` turns, `min_observed_scale = 100.0%`, `Image integrity check = PASS (227/227 lines pixel-exact, 0 overlaps, 0 foreign ink, all lines numbered)`.
- **Per-page scales:** p.1 100%, p.2 100%, p.3 100%, p.4 100%, p.5 100%, p.6 100%, p.7 100%, p.8 100%, p.9 100%, p.10 100%, p.11 100%, p.12 100%, p.13 100%, p.14 100%, p.15 100%, p.16 100%, p.17 100%, p.18 100%, p.19 100%, p.20 100%, p.21 100%, p.22 100%, p.23 100%, p.24 100%.
- **Scaled pages (< 100%):** None — all pages rendered at 100.0% scale.

### Manual Turn List
| Turn | Output Page | Movement | Orig Page / Sys | Cut After Bar | Next Page Starts Bar | Mid-Line | Reason | Clef / Key |
|---:|---:|---|---|---:|---:|---|---|---|
| 1 | 1 | I | p2 S8 | 50 | 51 | yes | manual turn before I:51 | treble, -2 |
| 2 | 2 | I | p3 S3 | 77 | 78 | yes | manual turn before I:78 | treble, -2 |
| 3 | 3 | I | p3 S12 | 131 | 132 | yes | manual turn before I:132 | treble, +2 |
| 4 | 4 | I | p4 S7 | 184 | 185 | yes | manual turn before I:185 | treble, 0 |
| 5 | 5 | I | p5 S8 | 235 | 236 | yes | manual turn before I:236 | treble, 0 |
| 6 | 6 | I | p6 S7 | 288 | 289 | yes | manual turn before I:289 | treble, -2 |
| 7 | 7 | I | p7 S6 | 334 | 335 | no | manual turn before I:335 | treble, -2 |
| 8 | 8 | I | p7 S11 | 373 | II:1 | no | end of Movement I | treble, -2 |
| 9 | 9 | II | p8 S12 | 63 | 64 | no | whole rest | treble, -4 |
| 10 | 10 | II | p9 S11 | 126 | 127 | no | 4-bar rest | treble, -4 |
| 11 | 11 | II | p10 S7 | 176 | 177 | no | 4-bar rest | treble, -4 |
| 12 | 12 | II | p11 S5 | 225 | 226 | yes | whole rest | treble, -3 |
| 13 | 13 | II | p11 S12 | 259 | 260 | no | whole rest | treble, -3 |
| 14 | 14 | II | p12 S11 | 321 | III:1 | no | end of movement | treble, 0 |
| 15 | 15 | III | p13 S10 | 60 | 61 | yes | cue rest bar | treble, -3 |
| 16 | 16 | III | p14 S10 | 102 | 103 | yes | trailing rest | treble, -3 |
| 17 | 17 | III | p15 S8 | 148 | 149 | yes | 4-bar rest; rest/cue follows | treble, -3 |
| 18 | 18 | III | p16 S6 | 220 | 221 | yes | 2-bar rest | treble, -3 |
| 19 | 19 | IV | p16 S13 | 57 | 58 | no | 3-bar rest | treble, -2 |
| 20 | 20 | IV | p17 S7 | 115 | 116 | no | repeat section end | treble, -2 |
| 21 | 21 | IV | p18 S4 | 210 | 211 | no | whole rest | treble, +1 |
| 22 | 22 | IV | p19 S4 | 273 | 274 | yes | cue rest bar | treble, -2 |
| 23 | 23 | IV | p19 S11 | 328 | 329 | no | 7-bar rest | treble, -2 |

### Manual Page Scales
| Output Page | Lines | Scale | Bar Span | Original Span | Scale Reason |
|---:|---:|---:|---|---|---|
| 1 | 8 | 100.0% | Mvt I b1–b50 | p2 S1..p2 S8 | — |
| 2 | 7 | 100.0% | Mvt I b51–b77 | p2 S8..p3 S3 | — |
| 3 | 10 | 100.0% | Mvt I b78–b131 | p3 S3..p3 S12 | — |
| 4 | 8 | 100.0% | Mvt I b132–b184 | p3 S12..p4 S7 | — |
| 5 | 12 | 100.0% | Mvt I b185–b235 | p4 S7..p5 S8 | — |
| 6 | 10 | 100.0% | Mvt I b236–b288 | p5 S8..p6 S7 | — |
| 7 | 11 | 100.0% | Mvt I b289–b334 | p6 S7..p7 S6 | — |
| 8 | 5 | 100.0% | Mvt I b335–b373 | p7 S7..p7 S11 | — |
| 9 | 12 | 100.0% | Mvt II b1–b63 | p8 S1..p8 S12 | — |
| 10 | 11 | 100.0% | Mvt II b64–b126 | p9 S1..p9 S11 | — |
| 11 | 8 | 100.0% | Mvt II b127–b176 | p9 S12..p10 S7 | — |
| 12 | 10 | 100.0% | Mvt II b177–b225 | p10 S8..p11 S5 | — |
| 13 | 8 | 100.0% | Mvt II b226–b259 | p11 S5..p11 S12 | — |
| 14 | 11 | 100.0% | Mvt II b260–b321 | p12 S1..p12 S11 | — |
| 15 | 10 | 100.0% | Mvt III b1–b60 | p13 S1..p13 S10 | — |
| 16 | 11 | 100.0% | Mvt III b61–b102 | p13 S10..p14 S10 | — |
| 17 | 10 | 100.0% | Mvt III b103–b148 | p14 S10..p15 S8 | — |
| 18 | 10 | 100.0% | Mvt III b149–b220 | p15 S8..p16 S6 | — |
| 19 | 8 | 100.0% | Mvt III b221–Mvt IV b57 | p16 S6..p16 S13 | — |
| 20 | 7 | 100.0% | Mvt IV b58–b115 | p17 S1..p17 S7 | — |
| 21 | 10 | 100.0% | Mvt IV b116–b210 | p17 S8..p18 S4 | — |
| 22 | 11 | 100.0% | Mvt IV b211–b273 | p18 S5..p19 S4 | — |
| 23 | 8 | 100.0% | Mvt IV b274–b328 | p19 S4..p19 S11 | — |
| 24 | 11 | 100.0% | Mvt IV b329–b422 | p20 S1..p20 S11 | — |

---

## Acceptance Tests 1–14 Results
| # | Test | Result | Notes |
|---:|---|---|---|
| 1 | Runs end to end | PASS | Auto and manual CLI runs exit 0 and write PDF, JSON, MD |
| 2 | Output pages without cover | PASS | Auto: 23 output pages (22 turns); Manual: 24 output pages (23 turns); cover & page chrome omitted |
| 3 | Bar count & continuity per movement | PASS | Exact 1..N continuity verified strictly with zero delta-fudging (`373, 321, 235, 422`) |
| 4 | Every turn on a barline | PASS | All cuts land cleanly on barline `x_right` edges with zero clipped measures |
| 5 | Approved & manual turn locations | PASS | Auto: 13/19 sys, 10/19 exact bar, 12/19 mid_line at 100%; Manual: exact requested turns `51,78,132,185,236,289,335` |
| 6 | Mid-line continuations | PASS | `find_recent_clef_key_header` scans `<= 1` line back (else `MissingClefKeyHeaderError`), splicing engraved clef + full key sig |
| 7 | Bar numbers on every output line | PASS | Every line numbered (12 added auto, 16 added manual); upright/italic font & darkness matched (never double-drawn, never red) |
| 8 | Staff x alignment (`<= 0.01 in`) | PASS | Tolerance `0.72 px` at `72.0 dpi`; max observed deviation `0.0 px` |
| 9 | 100% scale preference, `>= 90%` floor & footer | PASS | All 23 Auto and 24 Manual pages at `100.0%`; `< 4`-line scaling exception tested; `"p. N · XX%"` footer on every page |
| 10 | Half lines unstretched / standalone | PASS | All mid-line fragments stay standalone left-aligned short lines registered to `staff_x0` |
| 11 | Loud failure on continuity/header/manual/fixes/integrity errors | PASS | `BarCountMismatchError` (exit 2), `MissingClefKeyHeaderError` (exit 3), `ManualTurnError` (exit 4), `FixesError` (exit 5), and `ImageIntegrityError` (exit 6) fail loudly with zero PDFs written |
| 12 | Synthetic `.mscx`, integrity & regression suite | PASS | **41/41 tests pass (0 failed, 0 skipped)** across 72/150/300 dpi, determinism, `.pageturner.json` cache (schema v2), all 5 `.fixes.txt` directives, image integrity, zero ghost halos, bar-number coverage/style |
| 13 | Complete report | PASS | JSON & MD include `mode`, `requested_turns`, `cache_used`, `applied_fixes`, `changes_vs_last_run`, `image_integrity`, per-page `scale` + `scale_reason`, turns, bar counts, and flagged crossings |
| 14 | Determinism & privacy | PASS | Byte-identical PDF, JSON, MD, and `.pageturner.json` across repeated runs; `git status`/`git ls-files` clean of PDFs/images/`out/`/`.pageturner.json`/`.fixes.txt` |

## Install & Run Commands
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install pymupdf opencv-python-headless numpy scipy pytest setuptools
.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .

# Run on private Brahms PDF (auto mode — saves <stem>.pageturner.json cache; reruns reuse it)
$env:PAGE_TURNER_PRIVATE_DIR = "<path-to-private-dir>"
.venv\Scripts\pageturner.exe --out-dir out/brahms_auto

# Apply optional fixes file (<stem>.fixes.txt in out-dir or --fixes path)
.venv\Scripts\pageturner.exe --out-dir out/brahms_auto --fixes path\to\brahms_op25_violin.fixes.txt

# Run with manual page-start bar turns (supports optional movement prefix like "II:51")
.venv\Scripts\pageturner.exe --out-dir out/brahms_manual --turns "51,78,132,185,236,289,335"

# Run full test suite (41 tests)
.venv\Scripts\pytest.exe -p no:cacheprovider -v
```
