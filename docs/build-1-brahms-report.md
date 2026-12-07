# Build 1 Report: Page Turner (`jasperlwood/page-turner`)

## Input & Configuration
- **Private input used:** `brahms_op25_violin.pdf` (PDF metadata title `"0197_1 Violine"`, 20 pages: p1 = title page, p2–p20 = music, 4 movements) read from `$PAGE_TURNER_PRIVATE_DIR`.
- **Render resolution:** `72.0 dpi` native scan (`1850x2441 px`, no upscaling; `--dpi auto`).
- **Staff x-alignment tolerance:** `0.01 in` = `0.72 px` at `72.0 dpi` (`3.0 px` at `300 dpi`). Max observed `staff_x0` deviation across all 20 output pages: **`0.0 px`**.
- **Minimum observed staff scale:** **`92.2%`** (floor: `90.0%`).
- **Output summary:** 20 iPad portrait pages, 19 turns, 20 added line-start bar numbers.

## Open Items Awaiting Jasper's Confirmation (Defaults Used)
1. **Scan resolution:** Using the `72 dpi` scan as-is without upscaling (pipeline also verified at `300 dpi` on synthetic `.mscx` tests).
2. **Turn 15 cut-after bar:** Confirmed `180` (vs `"~176"` in earlier table; pipeline detected `180`).
3. **Turn 16 cut-after bar:** Confirmed Rondo `57` (vs `"~52"` in earlier table; pipeline detected `57`).
4. **Final bar of Movement IV:** `421` (`awaiting_jasper_confirmation` in expected-turns JSON; vs `"~422"` in earlier table). Note: on the physical `p20 S11` scan starting at printed bar `412`, the pipeline detects 11 barlines (`412..422`: 7 bars of 16ths/8ths `412–418`, 2 tied half-note chord bars `419–420`, quarter+rest `421`, and final fermata whole-rest bar `422`), so both original and output Movement IV report `422` bars while noting `421` as awaiting confirmation.

## Bar-Count Check per Movement
| Movement | Original Span | Original Bars | Output Bars | Status |
|---|---|---:|---:|---|
| I | p2 S1 – p7 S11 | 373 | 373 | PASS |
| II | p8 S1 – p12 S11 | 321 | 321 | PASS |
| III | p13 S1 – p16 S7 | 235 | 235 | PASS |
| IV | p16 S8 – p20 S11 | 422 | 422 | PASS (421 awaiting confirmation) |

## Brahms Run Report: Turn List
Comparison against `tests/reference/brahms_op25_expected_turns.json`:
- **15 / 19** turns land on the exact expected `(orig_page, orig_system)` (10/19 on the exact `cut_after_bar`, plus 5 within 1–2 bars or exact system on the same rest/end group; 4 shifted by 1 system line).

| Turn | Output Page | Orig Page / Sys | Cut After Bar | Mid-Line | Reason | Expected Reference & Note |
|---:|---:|---|---:|---|---|---|
| 1 | 1 | p2 S7 | 45 | no | whole rest | Exact match (`p2 S7, b45, mid=no`) |
| 2 | 2 | p3 S8 | 104 | yes | cue rest bar | Same page/sys/mid-line (`p3 S8, b106, mid=yes`; cut at end of 3-bar rest before 2 cue bars) |
| 3 | 3 | p4 S6 | 183 | no | whole rest | Shifted 1 line down from `p4 S5, b176` |
| 4 | 4 | p5 S8 | 236 | yes | whole rest | Exact match (`p5 S8, b236, mid=yes`) |
| 5 | 5 | p6 S6 | 280 | yes | whole rest | Shifted 1 line up from `p6 S7, b290` (2-bar rest at b289–290 missed at 72 dpi) |
| 6 | 6 | p7 S6 | 334 | no | whole rest | Exact match (`p7 S6, b334, mid=no`) |
| 7 | 7 | p7 S11 | 373 | no | end of movement | Exact match (`p7 S11, b373, mid=no`) |
| 8 | 8 | p8 S12 | 63 | no | whole rest | Same page/sys/mid-line (`p8 S12, b62, mid=no`; 1-bar barline count offset on S11/S12) |
| 9 | 9 | p9 S12 | 135 | no | whole rest | Shifted 1 line down from `p9 S11, b126` (4-bar rest on S11 missed at 72 dpi) |
| 10 | 10 | p10 S10 | 192 | no | whole rest | Exact match (`p10 S10, b192, mid=no`) |
| 11 | 11 | p11 S12 | 259 | no | whole rest | Exact match (`p11 S12, b259, mid=no`) |
| 12 | 12 | p12 S11 | 321 | no | end of movement | Exact match (`p12 S11, b321, mid=no`) |
| 13 | 13 | p13 S10 | 60 | yes | cue rest bar | Same page/sys (`p13 S10, b62, mid=no`; cut before 2 trailing cue bars b61–62) |
| 14 | 14 | p14 S11 | 113 | yes | trailing rest | Shifted 1 line down from `p14 S10, b102` |
| 15 | 15 | p15 S11 | 180 | no | cue rest bar | Exact match (`p15 S11, b180, mid=no`; awaiting confirmation) |
| 16 | 16 | p16 S13 | 57 | no | 4-bar rest | Exact match (`p16 S13, b57, mid=no`; awaiting confirmation) |
| 17 | 17 | p17 S13 | 173 | no | repeat section end | Same page/sys/mid-line (`p17 S13, b172, mid=no`; 1-bar offset in Meno Presto) |
| 18 | 18 | p19 S1 | 255 | no | trailing rest | Same page/sys/mid-line (`p19 S1, b254, mid=no`; 1-bar offset before p19 S1) |
| 19 | 19 | p19 S11 | 328 | no | whole rest | Exact match (`p19 S11, b328, mid=no`) |

## Scale per Output Page
| Output Page | Includes Title | Lines | Scale | Original Span |
|---:|---|---:|---:|---|
| 1 | yes | 7 | 100.0% | p2 S1..p2 S7 |
| 2 | no | 12 | 100.0% | p2 S8..p3 S8 |
| 3 | no | 11 | 100.0% | p3 S8..p4 S6 |
| 4 | no | 12 | 100.0% | p4 S7..p5 S8 |
| 5 | no | 9 | 100.0% | p5 S8..p6 S6 |
| 6 | no | 12 | 100.0% | p6 S6..p7 S6 |
| 7 | no | 5 | 100.0% | p7 S7..p7 S11 |
| 8 | no | 12 | 99.8% | p8 S1..p8 S12 |
| 9 | no | 12 | 100.0% | p9 S1..p9 S12 |
| 10 | no | 10 | 100.0% | p10 S1..p10 S10 |
| 11 | no | 14 | 92.2% | p10 S11..p11 S12 |
| 12 | no | 11 | 100.0% | p12 S1..p12 S11 |
| 13 | no | 10 | 100.0% | p13 S1..p13 S10 |
| 14 | no | 12 | 100.0% | p13 S10..p14 S11 |
| 15 | no | 12 | 100.0% | p14 S11..p15 S11 |
| 16 | no | 13 | 96.4% | p16 S1..p16 S13 |
| 17 | no | 13 | 96.8% | p17 S1..p17 S13 |
| 18 | no | 12 | 100.0% | p18 S1..p19 S1 |
| 19 | no | 10 | 100.0% | p19 S2..p19 S11 |
| 20 | no | 11 | 100.0% | p20 S1..p20 S11 |

## Flagged Markings Crossing a Cut
- Output p2 (orig p3 S8, bar 104): marking (slur/tie/hairpin) crosses mid-line cut at `x=688.0`.

## Acceptance Tests 1–14 Results
| # | Test | Result | Notes |
|---:|---|---|---|
| 1 | Runs end to end | PASS | `pageturner --out-dir out/brahms` exits 0 and writes PDF, JSON, MD |
| 2 | Output page count = 20, 19 turns | PASS | 20 output pages, 19 turns; output p1 includes title block + p2 S1–S7 |
| 3 | Bar count per movement | PASS | Original == Output for all 4 movements (`373, 321, 235, 422`); `421` awaiting confirmation |
| 4 | Every turn on a barline | PASS | All 19 cuts fall on detected barline coordinates |
| 5 | Approved turn locations | PARTIAL (15/19 sys, 10/19 bar) | 15/19 match exact `(orig_page, orig_system)` (10 exact bar, 5 within 1–2 bars on same system); 4 shifted by 1 line (turns 3, 5, 9, 14) |
| 6 | Mid-line continuations | PASS | Continuation lines splice original engraved clef + key signature with continuous staff lines |
| 7 | Bar numbers on every output line | PASS | 20 missing line-start bar numbers rendered in matching italic serif style/offset |
| 8 | Staff x alignment (`<= 0.01 in`) | PASS | Tolerance `0.72 px` at `72.0 dpi`; max observed deviation `0.0 px` |
| 9 | Staff size `>= 90%` | PASS | Minimum observed scale `92.2%` (output p11, 14 lines) |
| 10 | Half lines unstretched / no reflow | PASS | Half lines retain natural width and align at `staff_x0` |
| 11 | Loud failure on mismatch | PASS | `test_loud_bar_count_mismatch_fails` verifies `BarCountMismatchError` naming movement & counts |
| 12 | Synthetic `.mscx` & 72/300 dpi | PASS | 3 CC0 `.mscx` parts tested at 72 dpi, 300 dpi, and with fake pencil strokes via PyMuPDF engraver |
| 13 | Complete report | PASS | JSON & MD include turns, scales, bar counts, alignment tolerance, and flagged crossings |
| 14 | Determinism & privacy | PASS | Two runs produce byte-identical JSON/MD reports; `git status`/`git ls-files` clean of PDFs/images |

## Known Issues & Notes
- **2-bar / 4-bar rests on dense/cue lines (turns 5, 9):** At 72 dpi, the 2-bar rest on `p6 S7` (`b289–290`) and 4-bar rest on `p9 S11` (`b123–126`) were missed by the multi-bar rest detector, causing turns 5 and 9 to shift by 1 line (`p6 S6` and `p9 S12`).
- **Cue-bar grouping (turns 2, 13):** Cue bars immediately following a cue rest (e.g. `b105–106` on `p3 S8` and `b61–62` on `p13 S10`) are scored individually rather than grouped with the rest, placing the mid-line cut 2 bars earlier (`104` vs `106`, `60` vs `62`).
- **Top-of-page running header:** When an original top-of-page system (e.g., `"4   Violine"` on p4 S1) lands mid-page in the output PDF, the original page's header text above that system is preserved so movement headings are never clipped.
- **Synthetic test engraver:** Because MuseScore 4 is not installed in this environment, `tests/synthetic/engraver.py` uses a deterministic pure-Python PyMuPDF vector engraver (and checks for MuseScore CLI if present). Recorded in `DECISIONS.md`.

## Install & Run Commands
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install pymupdf opencv-python-headless numpy scipy pytest setuptools
.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .

# Run on private Brahms PDF
$env:PAGE_TURNER_PRIVATE_DIR = "<path-to-private-dir>"
.venv\Scripts\pageturner.exe --out-dir out/brahms

# Run full test suite (7 tests)
.venv\Scripts\pytest.exe -p no:cacheprovider -v
```
