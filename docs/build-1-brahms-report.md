# Build 1 Report: Page Turner (`jasperlwood/page-turner`)

## Input & Configuration
- **Private input used:** `brahms_op25_violin.pdf` (20 pages: p1 = cover/title page omitted from output, p2–p20 = 19 music pages, 4 movements) resolved from `$PAGE_TURNER_PRIVATE_DIR`.
- **Render resolution:** `72.0 dpi` native scan (`1850x2441 px`, no upscaling; `--dpi auto`).
- **Staff x-alignment tolerance:** `0.01 in` = `0.72 px` at `72.0 dpi` (`3.0 px` at `300 dpi`). Max observed `staff_x0` deviation across all 19 output pages: **`0.0 px`**.
- **Minimum observed staff scale:** **`92.6%`** (`0.9257`, floor: `90.0%`).
- **Per-page scales:** p.1 93%, p.2 93%, p.3 99%, p.4 100%, p.5 100%, p.6 100%, p.7 100%, p.8 100%, p.9 100%, p.10 93%, p.11 100%, p.12 100%, p.13 100%, p.14 99%, p.15 100%, p.16 100%, p.17 99%, p.18 100%, p.19 100%.
- **Output summary:** `19` iPad portrait pages, `18` turns, `8` added line-start bar numbers, `0` cover/header/footer/part-name chrome, `0` flagged cut crossings, `100%` `"treble"` clefs across all turns.

## Playtest Fixes Completed on `build-1` (PR #1)
### Round 1
1. **Cover page & page chrome removed:** Cover page (`p1`), running headers, footers, page numbers, and left-margin `"Violine"` labels are stripped; only musical staves are copied (`19` music pages -> `19` output pages / `18` turns).
2. **Slope-aware staff span & exact barline cuts:** Added `staff_slope` estimation, local staff-line refinement (`_refine_local_line_ys`), and exact `Barline.x_right` cut bounds across all 215 Brahms systems with zero clipped measures.
3. **Standalone left-aligned half-lines & strict `staff_x0` registration:** Every line renders standalone aligned to median `staff_x0` (`0.0 px` max deviation).
4. **Engraved continuation clef + key signature `<= 1` full line back:** `find_recent_clef_key_header` scans back at most 1 full line within the same movement and raises `MissingClefKeyHeaderError` (exit code `3`) if not found; `_detect_opening_clef_and_key` merges split flat stems/loops and aligns seam staff lines.
5. **Final bar confirmed `422`:** Updated `tests/reference/brahms_op25_expected_turns.json` (`output_page_1_includes_title: false`, `end.final_bar: 422`).
6. **Removed filename guessing in `resolve_input_pdf`:** Multiple PDFs in `$PAGE_TURNER_PRIVATE_DIR` fail with `ValueError` listing all PDFs.
7. **Eliminated false non-treble clefs:** Tightened alto/bass heuristics, rejected time-signature digits, ignored cue clefs in rest bars, and filtered non-persisting mid-system clef changes (`18/18` turns `"treble"`).
8. **Tightened reference & synthetic tests:** Verified `(movement_index, orig_page, orig_system)`, `cut_after_bar`, `mid_line`, `include_title=False`, `final_bar=422`, and treble-only clefs.

### Round 2
1. **Fixed missing bars 165–169 (`p4 S5`) & audited full output continuity:** `p4 S5` (bars `161–176`) contains two Henle vertical-block multi-bar rests: a 3-bar rest (`162–164`) and a 6-bar rest (`171–176`). Added Style C multi-bar rest detection in `symbols.py` so the 6-bar rest (and 2/3/4/5-bar rests on `p2 S1`, `p3 S8`, `p6 S7`, `p9 S11`, `p15 S8`, `p15 S11`, `p16 S13`) is detected, stopped `reconcile_movements_and_bar_numbers` from inflating multi-bar rests, and fixed anchor-chain DP / proportional delta reconciliation in `barlines.py` (which also resolved a duplicate-bar overlap on `p15 S8/S9` caught immediately by the rebuilt check). Full 19-page Brahms audit confirms zero gaps and zero duplicates from bar 1 to the end of all 4 movements.
2. **Rebuilt `verify_bar_counts` as a true continuity check:** Independently verifies raw detected multi-bar rest integrity (`detected_multibar_count`), trusted printed bar-number anchors (`trusted_printed_bar_number`), contiguous non-overlapping exact-once bar coverage `1..N` per movement across every system and slice, and exact mid-line split continuity before any PDF is written. Added regression tests confirming deleted lines (`test_deleted_line_fails_run_and_writes_no_pdf`) and duplicates / altered multi-bar rests fail loudly with no output PDF written.
3. **Per-page scale summary & non-overlapping light-grey footer:** Every output page renders `"p. N · XX%"` centered in light grey cleanly in the bottom margin below all music, and `format_report_markdown` lists per-page scale percentages in both `## Summary` and `## Output Page Scales`.

## Bar-Count & Continuity Check per Movement
| Movement | Original Span | Original Bars | Output Bars | Status |
|---|---|---:|---:|---|
| I | p2 S1 – p7 S11 | 373 | 373 | PASS (exact 1..373, 0 gaps/dups) |
| II | p8 S1 – p12 S11 | 321 | 321 | PASS (exact 1..321, 0 gaps/dups) |
| III | p13 S1 – p16 S7 | 235 | 235 | PASS (exact 1..235, 0 gaps/dups) |
| IV | p16 S8 – p20 S11 | 422 | 422 | PASS (exact 1..422, 0 gaps/dups) |

## Brahms Run Report: Turn List
Compared by `(movement_index, orig_page, orig_system)` against `tests/reference/brahms_op25_expected_turns.json` (whose 20-page baseline included the cover page on output page 1):
- **15 / 19** reference `(orig_page, orig_system)` points matched (**12 / 19** exact `cut_after_bar`, **14 / 19** exact `mid_line` agreement).

| Turn | Output Page | Movement | Orig Page / Sys | Cut After Bar | Mid-Line | Reason | Clef / Key |
|---:|---:|---|---|---:|---|---|---|
| 1 | 1 | I | p3 S3 | 78 | no | whole rest | treble, -2 |
| 2 | 2 | I | p4 S5 | 176 | no | 6-bar rest | treble, -2 |
| 3 | 3 | I | p5 S8 | 236 | yes | whole rest | treble, 0 |
| 4 | 4 | I | p6 S7 | 290 | no | 2-bar rest | treble, -2 |
| 5 | 5 | I | p7 S6 | 334 | no | whole rest | treble, -2 |
| 6 | 6 | I | p7 S11 | 373 | no | end of movement | treble, -2 |
| 7 | 7 | II | p8 S12 | 63 | no | whole rest | treble, -4 |
| 8 | 8 | II | p9 S12 | 135 | no | 3-bar rest | treble, -4 |
| 9 | 9 | II | p10 S10 | 192 | no | whole rest | treble, -4 |
| 10 | 10 | II | p11 S12 | 259 | no | whole rest | treble, 0 |
| 11 | 11 | II | p12 S11 | 321 | no | end of movement | treble, 0 |
| 12 | 12 | III | p13 S10 | 60 | yes | cue rest bar | treble, -3 |
| 13 | 13 | III | p14 S10 | 102 | yes | trailing rest | treble, -3 |
| 14 | 14 | III | p15 S11 | 180 | no | 5-bar rest | treble, -3 |
| 15 | 15 | IV | p16 S13 | 57 | no | 3-bar rest | treble, -3 |
| 16 | 16 | IV | p17 S13 | 170 | no | repeat section end | treble, 1 |
| 17 | 17 | IV | p19 S2 | 261 | no | trailing rest | treble, 1 |
| 18 | 18 | IV | p19 S11 | 328 | no | 7-bar rest | treble, -2 |

## Scale per Output Page
| Output Page | Includes Title | Lines | Scale | Bar Span | Original Span |
|---:|---|---:|---:|---|---|
| 1 | no | 14 | 92.7% | Mvt I b1–b78 | p2 S1..p3 S3 |
| 2 | no | 14 | 92.6% | Mvt I b79–b176 | p3 S4..p4 S5 |
| 3 | no | 13 | 98.6% | Mvt I b177–b236 | p4 S6..p5 S8 |
| 4 | no | 10 | 100.0% | Mvt I b237–b290 | p5 S8..p6 S7 |
| 5 | no | 10 | 100.0% | Mvt I b291–b334 | p6 S8..p7 S6 |
| 6 | no | 5 | 100.0% | Mvt I b335–b373 | p7 S7..p7 S11 |
| 7 | no | 12 | 100.0% | Mvt II b1–b63 | p8 S1..p8 S12 |
| 8 | no | 12 | 100.0% | Mvt II b64–b135 | p9 S1..p9 S12 |
| 9 | no | 10 | 100.0% | Mvt II b136–b192 | p10 S1..p10 S10 |
| 10 | no | 14 | 92.6% | Mvt II b193–b259 | p10 S11..p11 S12 |
| 11 | no | 11 | 100.0% | Mvt II b260–b321 | p12 S1..p12 S11 |
| 12 | no | 10 | 100.0% | Mvt III b1–b60 | p13 S1..p13 S10 |
| 13 | no | 11 | 100.0% | Mvt III b61–b102 | p13 S10..p14 S10 |
| 14 | no | 13 | 99.4% | Mvt III b103–b180 | p14 S10..p15 S11 |
| 15 | no | 13 | 100.0% | Mvt III b181–Mvt IV b57 | p16 S1..p16 S13 |
| 16 | no | 13 | 100.0% | Mvt IV b58–b170 | p17 S1..p17 S13 |
| 17 | no | 13 | 99.3% | Mvt IV b171–b261 | p18 S1..p19 S2 |
| 18 | no | 9 | 100.0% | Mvt IV b262–b328 | p19 S3..p19 S11 |
| 19 | no | 11 | 100.0% | Mvt IV b329–b422 | p20 S1..p20 S11 |

## Flagged Markings Crossing a Cut
- None detected.

## Acceptance Tests 1–14 Results
| # | Test | Result | Notes |
|---:|---|---|---|
| 1 | Runs end to end | PASS | `pageturner --out-dir out/brahms_v3` exits 0 and writes PDF, JSON, MD |
| 2 | Output pages without cover | PASS | 19 output pages, 18 turns; cover page (`p1`) and all running headers/footers/part labels omitted |
| 3 | Bar count & continuity per movement | PASS | Exact 1..N continuity verified across all 4 movements (`373, 321, 235, 422`, 0 gaps/dups) |
| 4 | Every turn on a barline | PASS | All 18 cuts land cleanly on barline `x_right` edges with zero clipped measures |
| 5 | Approved turn locations | PARTIAL (15/19 sys, 12/19 bar) | 15/19 match expected `(movement, orig_page, orig_system)`, 12 exact `cut_after_bar`, 14 exact `mid_line` (Movement I shifted by cover-page omission) |
| 6 | Mid-line continuations | PASS | `find_recent_clef_key_header` scans `<= 1` line back (else raises `MissingClefKeyHeaderError`), splicing engraved clef + full key sig |
| 7 | Bar numbers on every output line | PASS | 8 missing line-start bar numbers rendered in matching italic serif style/offset |
| 8 | Staff x alignment (`<= 0.01 in`) | PASS | Tolerance `0.72 px` at `72.0 dpi`; max observed deviation `0.0 px` |
| 9 | Staff size `>= 90%` & scale footer | PASS | Minimum observed scale `92.6%` (`p.2`, `p.10`); every page renders `"p. N · XX%"` cleanly in bottom margin |
| 10 | Half lines unstretched / standalone | PASS | All mid-line fragments stay standalone left-aligned short lines registered to `staff_x0` |
| 11 | Loud failure on continuity/header errors | PASS | `BarCountMismatchError` (deleted/duplicate lines, mutated multi-bar rests; exit 2) and `MissingClefKeyHeaderError` (exit 3) tested with zero PDF output |
| 12 | Synthetic `.mscx` & regression suite | PASS | 16/16 tests pass across 72/300 dpi, fake pencil, chrome/cover drop, `0.25 deg` skew, mid-line cuts, continuity, scale footer, multi-PDF error, treble clefs |
| 13 | Complete report | PASS | JSON & MD include per-page scales, turns, bar counts, alignment tolerance, and flagged crossings |
| 14 | Determinism & privacy | PASS | Two runs produce byte-identical JSON/MD reports; `git status`/`git ls-files` clean of PDFs/images/`out/` |

## Install & Run Commands
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install pymupdf opencv-python-headless numpy scipy pytest setuptools
.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .

# Run on private Brahms PDF
$env:PAGE_TURNER_PRIVATE_DIR = "<path-to-private-dir>"
.venv\Scripts\pageturner.exe --out-dir out/brahms_v3

# Run full test suite (16 tests)
.venv\Scripts\pytest.exe -p no:cacheprovider -v
```
