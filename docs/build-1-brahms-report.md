# Build-1 Run Report — Combined Fix List

**Branch:** `build-1`  
**Reference Score Tested:** `brahms_op25_violin.pdf` (20 PDF pages: cover page 1 omitted, 19 music pages, 215 systems across 4 movements)  
*Note: Only `brahms_op25_violin.pdf` is present in `Page-Turner/resources/`; no separate second "new part" PDF exists on disk in the workspace. All cited passages (bars 64, 100–115, 103/105 vs 108, 131–133, 134/143, 189, 204) were verified against `brahms_op25_violin.pdf`.*

## Summary (Auto vs Manual)
| Metric | Prior Auto (`v5`) | New Auto (`v6`) | New Manual (`v6`: `--turns "51,78,132,185,236,289,335"`) |
|---|---:|---:|---:|
| Output pages | 23 | 23 | 24 |
| Turns | 22 | 22 | 23 |
| Render DPI | 72.0 dpi | 72.0 dpi | 72.0 dpi |
| Minimum staff scale | 100.0% | 100.0% | 100.0% |
| Per-page scales | all 100% (p.1–p.23) | all 100% (p.1–p.23) | all 100% (p.1–p.24) |
| Lines pixel-exact | 223 / 223 | 226 / 226 | 228 / 228 |
| Clipped crop edges | n/a | 0 | 0 |
| Overlaps / Foreign ink | 0 / 0 | 0 / 0 | 0 / 0 |
| All lines numbered | PASS (12 added) | PASS (15 added) | PASS (17 added) |
| Movement bar continuity | 373 / 321 / 235 / 422 PASS | 373 / 321 / 235 / 422 PASS | 373 / 321 / 235 / 422 PASS |
| Max x0 deviation | 0.0 px (<= 0.72 px tol) | 0.0 px (<= 0.72 px tol) | 0.0 px (<= 0.72 px tol) |

## Root Causes & What Changed
1. **Turn Scoring (`symbols.py`, `turns.py`, `config.py`, `models.py`, `cache.py`, `report.py`):**
   - **Cause:** Previous scoring only checked coarse whole/half/trailing-rest flags without adding trailing rest (end of pre-turn bar) + leading rest (start of next bar), didn't detect last-beat pickups via widened pitch bounds (`y0-2.2s..y4+2.2s`) or slurs crossing barlines (`_detect_barline_slur_crossing`), and lacked a `has_interior_good` guard against shrinking continuous no-rest spans.
   - **Result:** Auto `v6` upgrades Turn 1 to `I:50` (`6.0b`: `2.0 end + 4.0 start`, runner-up `I:45 4.0b`), Turn 3 to `I:176` (`24.0b`), Mvt III Turn 15 lands mid-line at `III:102` (starting next page at `103`, runner-up `III:104` starting `105`, never `108`), Turn 16 upgrades to `III:149` (`8.0b`: `4.0 end + 4.0 start`), and Mvt IV Turn 19 upgrades `IV:115` (`0.0b`) -> `IV:148` (`1.5b`). The single hard turn (`Turn 15`, `III:102`) is automatically listed under `## Needs Your Decision` with `turn after III:104` and `turn after III:94` ready for `.fixes.txt`.
2. **Content Crops & Edge-Clipping Check (`ownership.py`, `layout.py`, `integrity.py`):**
   - **Cause:** Tight fixed/heuristic top padding clipped high slurs and running headers above top systems (or leaked neighboring system text into erased foreign masks / header strips).
   - **Result:** Added `header_band_ceil` to strip top page numbers (e.g., `"16"` above `orig p16 S1`) while preserving top slurs/accents (e.g. bar 64 top slur, bar 189, bar 204). Visual inspection confirms zero ghost halos above bars 131–133, zero faint text under lines 134/143, and intact top slurs across all 23 output top lines and all 19 source top systems. `verify_image_integrity` now enforces zero dark pixels (`< 200`) touching top/bottom/left crop edges alongside pixel-for-pixel source identity and zero overlaps.
3. **Spliced Clef/Key Alignment & Continuous Staff-Line Bridge (`layout.py`, `integrity.py`):**
   - **Cause:** Continuation crops previously did not expand vertically when the copied clef extended slightly above `music_ya`, causing flat-topped clef curls, and integer/thin bridge rendering could drop below `< 180` across 1-px 72-dpi staff lines (caught on `manual p5 b185-189`).
   - **Result:** Added `music_y_offset` headroom, sub-pixel `_locate_local_staff_ys`, empirical `_sample_staff_line_profile`, and peak-preserving `_draw_continuous_staff_bridge`, verified visually across all 11 auto continuations and `manual p5`.
4. **Bar Numbers (`barnumbers.py`, `integrity.py`, `layout.py`):**
   - **Explanation:** `BarNumberStyle` only renders monochrome dark-grey text (`tiro`/`tiit`, equal R=G=B channels, never red). Missing numbers on some lines occurred when OCR missed printed italic numbers masked out as unowned margin chrome or when insufficient top headroom suppressed placement; fallback numbers now use consistent style on every line whose printed bar number isn't intact inside its crop.

## Brahms `v6` Auto Turn Summary
| Turn | Output p. | Mvt | Orig | Cut After | Mid-Line | Combined Rest | Runner-Up | Reason |
|---:|---:|---|---|---:|---|---:|---|---|
| 1 | 1 | I | p2 S8 | 50 | yes | 6.0b | I:45 (4.0b) | 6.0-beat rest (2.0 end + 4.0 start) |
| 2 | 2 | I | p3 S7 | 99 | no | 1.5b | I:101 (14.0b) | 1.5-beat rest (1.5 end + 0.0 start) |
| 3 | 3 | I | p4 S5 | 176 | no | 24.0b | I:170 (26.0b) | 6-bar rest |
| 4 | 4 | I | p5 S7 | 232 | yes | 1.5b | I:236 (4.0b) | 1.5-beat rest (1.5 end + 0.0 start); held note |
| 5 | 5 | I | p6 S7 | 290 | no | 8.0b | I:279 (6.0b) | 2-bar rest |
| 6 | 6 | I | p7 S6 | 334 | no | 4.0b | I:336 (4.0b) | whole rest |
| 7 | 7 | II | p8 S6 | 33 | yes | 4.0b | II:14 (1.0b) | whole rest |
| 8 | 8 | II | p9 S1 | 66 | yes | 5.5b | II:63 (4.0b) | 5.5-beat rest (1.5 end + 4.0 start) |
| 9 | 9 | II | p9 S11 | 126 | no | 16.0b | II:134 (12.0b) | 4-bar rest |
| 10 | 10 | II | p10 S7 | 176 | no | 16.0b | II:192 (4.0b) | 4-bar rest |
| 11 | 11 | II | p11 S5 | 225 | yes | 4.0b | II:234 (1.5b) | whole rest |
| 12 | 12 | II | p11 S12 | 259 | no | 4.0b | II:254 (5.5b) | whole rest |
| 13 | 13 | II | p12 S11 | 321 | no | 0.0b | II:317 (1.5b) | end of movement |
| 14 | 14 | III | p13 S10 | 60 | yes | 4.0b | III:49 (0.0b) | cue rest bar |
| 15 | 15 | III | p14 S10 | 102 | yes | 0.0b | III:104 (0.0b) | pickup in last beat *(Needs Decision)* |
| 16 | 16 | III | p15 S8 | 149 | yes | 8.0b | III:150 (4.0b) | 8.0-beat rest (4.0 end + 4.0 start) |
| 17 | 17 | III | p16 S6 | 220 | yes | 8.0b | III:235 (0.0b) | 2-bar rest |
| 18 | 18 | IV | p16 S13 | 57 | no | 12.0b | IV:46 (9.5b) | 3-bar rest |
| 19 | 19 | IV | p17 S11 | 148 | yes | 1.5b | IV:121 (0.0b) | 1.5-beat rest (1.5 end + 0.0 start) |
| 20 | 20 | IV | p18 S4 | 210 | no | 4.0b | IV:207 (6.2b) | whole rest |
| 21 | 21 | IV | p19 S4 | 273 | yes | 4.0b | IV:276 (4.0b) | cue rest bar; held note |
| 22 | 22 | IV | p19 S11 | 328 | no | 28.0b | IV:299 (12.0b) | 7-bar rest |

## Brahms `v6` Manual Run (`--turns "51,78,132,185,236,289,335"`)
- **Output pages:** 24 (23 turns), all 24 pages at `100.0%` scale.
- **Manual turns (Mvt I):** Cut after bars `50, 77, 131, 184, 235, 288, 334` -> start pages 2–8 at `51, 78, 132, 185, 236, 289, 335` (all verified unclipped, aligned, and continuous across staff-line bridges including p.5 line 1 bars 185–189).

## Verification
- **Test suite:** `.venv\Scripts\pytest.exe -p no:cacheprovider -v tests` (with `PAGE_TURNER_PRIVATE_DIR=z:\AI\Gemini\Page-Turner\resources`) -> **48 passed, 0 failed, 0 skipped** (`139.84s`), including new tests in `tests/test_turn_scoring.py`, `tests/test_integrity.py`, and updated `tests/test_brahms_reference.py`.
- **Privacy:** Zero `.pdf`, `.png`, `.pageturner.json`, `.fixes.txt`, or `out/` files are committed or tracked in git.
