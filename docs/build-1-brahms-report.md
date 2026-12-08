# Build 1 Report: Page Turner (`jasperlwood/page-turner`)

## Input & Configuration
- **Private input used:** `brahms_op25_violin.pdf` (20 pages: p1 = cover/title page omitted from output, p2–p20 = 19 music pages, 4 movements) resolved from `$PAGE_TURNER_PRIVATE_DIR`.
- **Render resolution:** `72.0 dpi` native scan (`1850x2441 px`, no upscaling; `--dpi auto`).
- **Staff x-alignment tolerance:** `0.01 in` = `0.72 px` at `72.0 dpi` (`3.0 px` at `300 dpi`). Max observed `staff_x0` deviation across all 19 output pages: **`0.0 px`**.
- **Minimum observed staff scale:** **`92.5%`** (`0.9246`, floor: `90.0%`).
- **Output summary:** `19` iPad portrait pages, `18` turns, `10` added line-start bar numbers, `0` cover/header/footer/part-name chrome, `100%` `"treble"` clefs across all turns.

## Playtest Fixes Completed on `build-1` (PR #1)
1. **Cover page & page chrome removed:** Cover page (`p1`), running headers, footers, page numbers, and left-margin `"Violine"` labels are stripped; only musical staves are copied. Dropping the cover page frees vertical space on output page 1, allowing the 19 music pages to flow cleanly into **19 output pages (18 turns)** with one fewer turn for the performer.
2. **Slope-aware staff span & exact barline cuts:** Added `staff_slope` estimation and local staff-line refinement (`_refine_local_line_ys`) plus exact `Barline.x_right` cut bounds so all 215 Brahms systems capture full unclipped `staff_x0`..`staff_x1` spans and cuts land cleanly on barlines.
3. **Standalone left-aligned half-lines & strict `staff_x0` registration:** Every full line, movement opening, half-left fragment, and continuation fragment renders as its own left-aligned line registered to `target_staff_x0_px` (`0.0 px` max deviation).
4. **Engraved continuation clef + key signature `<= 1` full line back:** `find_recent_clef_key_header` scans back at most 1 full line within the same movement and raises `MissingClefKeyHeaderError` (exit code `3`) if no valid header exists; `_detect_opening_clef_and_key` merges split flat stems/loops and aligns seam staff lines so continuation lines reproduce engraved clef + full key signatures.
5. **Final bar confirmed `422`:** Updated `tests/reference/brahms_op25_expected_turns.json` (`output_page_1_includes_title: false`, `end.final_bar: 422`, removed `awaiting_jasper_confirmation`).
6. **Removed filename guessing in `resolve_input_pdf`:** Multiple PDFs in `$PAGE_TURNER_PRIVATE_DIR` fail with a clear `ValueError` listing all PDFs.
7. **Eliminated false non-treble clefs:** Tightened alto/bass heuristics, rejected time-signature digits, ignored cue clefs in rest bars, and filtered non-persisting mid-system clef changes (`18/18` turns `"treble"`).
8. **Tightened reference & synthetic tests:** `tests/test_brahms_reference.py` now asserts `cut_after_bar`, `mid_line`, `include_title is False`, `final_bar == 422`, and treble-only clefs; added regression tests for fixes 1–4, 6, and 7.

## Confirmations & Ground Truth
1. **Scan resolution:** `72 dpi` scan used as-is (`--dpi auto`; `300 dpi` also verified in `test_synthetic.py`).
2. **Turn 15 (Mvt III) cut-after bar:** `180` (confirmed).
3. **Turn 16 (Mvt IV / Rondo) cut-after bar:** `57` (confirmed).
4. **Final bar of Movement IV:** `422` (confirmed by Jasper).

## Bar-Count Check per Movement
| Movement | Original Span | Original Bars | Output Bars | Status |
|---|---|---:|---:|---|
| I | p2 S1 – p7 S11 | 373 | 373 | PASS |
| II | p8 S1 – p12 S11 | 321 | 321 | PASS |
| III | p13 S1 – p16 S7 | 235 | 235 | PASS |
| IV | p16 S8 – p20 S11 | 422 | 422 | PASS |

## Brahms Run Report: Turn List
Compared by `(movement_index, orig_page, orig_system)` against `tests/reference/brahms_op25_expected_turns.json` (whose 20-page baseline included the cover page on output page 1, so Movement I turns shift relative to the 19-page output without cover):
- **13 / 19** reference `(orig_page, orig_system)` points matched (**9 / 19** exact `cut_after_bar`, **11 / 19** exact `mid_line` agreement).

| Turn | Output Page | Movement | Orig Page / Sys | Cut After Bar | Mid-Line | Reason | Clef / Key |
|---:|---:|---|---|---:|---|---|---|
| 1 | 1 | I | p3 S3 | 78 | no | whole rest | treble, -2 |
| 2 | 2 | I | p4 S5 | 169 | yes | 8-bar rest | treble, -2 |
| 3 | 3 | I | p5 S8 | 236 | yes | whole rest | treble, 0 |
| 4 | 4 | I | p6 S6 | 280 | yes | whole rest | treble, -2 |
| 5 | 5 | I | p7 S6 | 334 | no | whole rest | treble, -2 |
| 6 | 6 | I | p7 S11 | 373 | no | end of movement | treble, 0 |
| 7 | 7 | II | p8 S12 | 63 | no | whole rest | treble, 0 |
| 8 | 8 | II | p9 S12 | 135 | no | whole rest | treble, 0 |
| 9 | 9 | II | p10 S10 | 192 | no | whole rest | treble, 1 |
| 10 | 10 | II | p11 S12 | 259 | no | whole rest | treble, 5 |
| 11 | 11 | II | p12 S11 | 321 | no | end of movement | treble, 0 |
| 12 | 12 | III | p13 S10 | 60 | yes | cue rest bar | treble, -3 |
| 13 | 13 | III | p14 S11 | 107 | yes | trailing rest | treble, -3 |
| 14 | 14 | III | p15 S11 | 180 | no | cue rest bar | treble, 0 |
| 15 | 15 | IV | p16 S13 | 57 | no | 5-bar rest | treble, 0 |
| 16 | 16 | IV | p17 S13 | 173 | no | repeat section end | treble, 0 |
| 17 | 17 | IV | p19 S2 | 261 | no | trailing rest | treble, 1 |
| 18 | 18 | IV | p19 S11 | 328 | no | whole rest | treble, 0 |

## Scale per Output Page
| Output Page | Includes Title | Lines | Scale | Original Span |
|---:|---|---:|---:|---|
| 1 | no | 14 | 92.7% | p2 S1..p3 S3 |
| 2 | no | 14 | 92.6% | p3 S4..p4 S5 |
| 3 | no | 14 | 92.5% | p4 S5..p5 S8 |
| 4 | no | 9 | 100.0% | p5 S8..p6 S6 |
| 5 | no | 12 | 100.0% | p6 S6..p7 S6 |
| 6 | no | 5 | 100.0% | p7 S7..p7 S11 |
| 7 | no | 12 | 100.0% | p8 S1..p8 S12 |
| 8 | no | 12 | 100.0% | p9 S1..p9 S12 |
| 9 | no | 10 | 100.0% | p10 S1..p10 S10 |
| 10 | no | 14 | 92.6% | p10 S11..p11 S12 |
| 11 | no | 11 | 100.0% | p12 S1..p12 S11 |
| 12 | no | 10 | 100.0% | p13 S1..p13 S10 |
| 13 | no | 12 | 100.0% | p13 S10..p14 S11 |
| 14 | no | 12 | 100.0% | p14 S11..p15 S11 |
| 15 | no | 13 | 100.0% | p16 S1..p16 S13 |
| 16 | no | 13 | 100.0% | p17 S1..p17 S13 |
| 17 | no | 13 | 99.3% | p18 S1..p19 S2 |
| 18 | no | 9 | 100.0% | p19 S3..p19 S11 |
| 19 | no | 11 | 100.0% | p20 S1..p20 S11 |

## Flagged Markings Crossing a Cut
- Output p2 (orig p4 S5, bar 169): marking (slur/tie/hairpin) crosses mid-line cut at `x=581.0`.
- Output p13 (orig p14 S11, bar 107): marking (slur/tie/hairpin) crosses mid-line cut at `x=492.0`.

## Acceptance Tests 1–14 Results
| # | Test | Result | Notes |
|---:|---|---|---|
| 1 | Runs end to end | PASS | `pageturner --out-dir out/brahms_v2` exits 0 and writes PDF, JSON, MD |
| 2 | Output pages without cover | PASS | 19 output pages, 18 turns; cover page (`p1`) and all running headers/footers/part labels omitted |
| 3 | Bar count per movement | PASS | Original == Output for all 4 movements (`373, 321, 235, 422`); `422` confirmed |
| 4 | Every turn on a barline | PASS | All 18 cuts land cleanly on barline `x_right` edges with zero clipped measures |
| 5 | Approved turn locations | PARTIAL (13/19 sys, 9/19 bar) | 13/19 match expected `(movement, orig_page, orig_system)`, 9 exact `cut_after_bar`, 11 exact `mid_line` (Movement I shifted by cover-page omission) |
| 6 | Mid-line continuations | PASS | `find_recent_clef_key_header` scans `<= 1` line back (else raises `MissingClefKeyHeaderError`), splicing engraved clef + full key sig |
| 7 | Bar numbers on every output line | PASS | 10 missing line-start bar numbers rendered in matching italic serif style/offset |
| 8 | Staff x alignment (`<= 0.01 in`) | PASS | Tolerance `0.72 px` at `72.0 dpi`; max observed deviation `0.0 px` |
| 9 | Staff size `>= 90%` | PASS | Minimum observed scale `92.5%` (output p3, 14 lines) |
| 10 | Half lines unstretched / standalone | PASS | All mid-line fragments stay standalone left-aligned short lines registered to `staff_x0` |
| 11 | Loud failure on mismatch / missing header | PASS | `BarCountMismatchError` (exit 2) and `MissingClefKeyHeaderError` (exit 3) tested |
| 12 | Synthetic `.mscx`, chrome, skew, multi-PDF, clefs | PASS | Tested at 72 dpi, 300 dpi, fake pencil, cover/chrome removal, `0.25 deg` skew, mid-line cuts, multi-PDF error, and treble-only clefs |
| 13 | Complete report | PASS | JSON & MD include turns, scales, bar counts, alignment tolerance, and flagged crossings |
| 14 | Determinism & privacy | PASS | Two runs produce byte-identical JSON/MD reports; `git status`/`git ls-files` clean of PDFs/images/`out/` |

## Install & Run Commands
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install pymupdf opencv-python-headless numpy scipy pytest setuptools
.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .

# Run on private Brahms PDF
$env:PAGE_TURNER_PRIVATE_DIR = "<path-to-private-dir>"
.venv\Scripts\pageturner.exe --out-dir out/brahms_v2

# Run full test suite (13 tests)
.venv\Scripts\pytest.exe -p no:cacheprovider -v
```
