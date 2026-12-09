# Build-1 Run Report — Turn-Choice Update

**Branch:** `build-1`  
**Reference Score Tested:** `brahms_op25_violin.pdf` (20 PDF pages: cover page 1 omitted, 19 music pages, 215 systems across 4 movements)  
*Note: Only `brahms_op25_violin.pdf` exists under `Page-Turner/resources/`; no separate second "new part" PDF exists on disk in the workspace.*

## Summary (Prior `v6` vs Updated `v7`)
| Metric | Prior Auto (`v6`) | Updated Auto (`v7`) | Updated Manual (`v7`: `--turns "51,78,132,185,236,289,335"`) |
|---|---:|---:|---:|
| Output pages | 23 | 22 | 23 |
| Turns | 22 | 21 | 22 |
| Hard turns (`Needs Your Decision`) | 1 (`III:102` @ 0.0b) | 0 (every turn at rest/movement end) | 2 manual spans (`I:184`, `I:235`) |
| Minimum staff scale | 100.0% | 91.2% (`p.15` only; all other 21p @ 100%) | 91.2% (`p.16` only; all other 22p @ 100%) |
| Lines pixel-exact | 226 / 226 | 220 / 220 | 224 / 224 |
| Clipped crop edges / Overlaps / Foreign ink | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| All lines numbered | PASS (15 added) | PASS (9 added) | PASS (13 added) |
| Movement bar continuity | 373 / 321 / 235 / 422 PASS | 373 / 321 / 235 / 422 PASS | 373 / 321 / 235 / 422 PASS |
| Max x0 deviation | 0.0 px (<= 0.72 px tol) | 0.0 px (<= 0.72 px tol) | 0.0 px (<= 0.72 px tol) |

## General Turn-Choice Rules & Weights Table
All rules are completely general (zero part-specific bar numbers or special cases; weights in `Config` in `src/pageturner/config.py`):

| Category | Parameter | Default |
|---|---|---:|
| Contiguous rests | `score_rest_1_beat` (0.5..<1.25b) | +20.0 |
| | `score_rest_1_5_beats` (1.25..<2.0b) | +55.0 |
| | `score_rest_2_beats_base` + `/beat` (2.0..<3.5b) | +160.0 + 60.0/b |
| | `score_rest_whole_bar` (3.5..<7.0b) | +360.0 |
| | `score_rest_2_bars` (7.0..<11.0b) | +480.0 |
| | `score_rest_3_bars` (11.0..<15.0b) | +560.0 |
| | `score_rest_4plus_bars_base` + `/bar` (>=15b) | +620.0 + 15.0/bar |
| | `fast_tempo_short_rest_factor` (<2b in fast tempo) | x0.5 |
| Section & musical | `score_movement_end` | +380.0 |
| | `score_section_end_with_rest` (>=1.5b) | +95.0 |
| | `score_section_end_partial_rest` (0.5..<1.5b) | +35.0 |
| | `score_section_end_no_rest` (tie-breaker only) | +15.0 |
| | `score_held_note_fermata` / `score_held_note` | +120.0 / +20.0 |
| Hazards | `penalty_slur_crossing_turn` | -220.0 |
| | `penalty_pickup_last_beat` | -160.0 |
| | `penalty_running_passage` | -180.0 |
| | `penalty_inside_repeat` / `penalty_mid_line_cut` | -85.0 / -16.0 |
| Whole-part DP | `penalty_page_count` | -780.0 |
| | `penalty_short_page_per_line` (4..7 lines) | -12.0 |
| | `penalty_sub4_page` (<4 lines) | -1200.0 |
| | `penalty_stub_before_section_end_1` / `_2` | -280.0 / -140.0 |
| | `penalty_scaled_page_base` / `_scale_below_one` | -210.0 / -250.0 |

## Brahms `v7` Auto Chosen Turns (Rest Length, Score, Runner-Up, & Diff vs `v6`)
| Turn | p. | Mvt | Orig | Cut After | Mid-Line | Combined Rest | Score | Runner-Up | Diff vs `v6` | Reason |
|---:|---:|---|---|---:|---|---:|---:|---|---|---|
| 1 | 1 | I | p2 S8 | 49 | yes | 20.0b | 623 | I:50 (20.0b, sc=623) | `I:50` -> `I:49` | 20.0-beat rest (4.0 end + 16.0 start) |
| 2 | 2 | I | p3 S7 | 99 | no | 32.0b | 680 | I:100 (32.0b, sc=664) | same bar, cue sum `1.5b`->`32.0b` | 32.0-beat rest (4.0 end + 28.0 start) |
| 3 | 3 | I | p4 S5 | 176 | no | 28.0b | 669 | I:160 (36.0b, sc=775) | same bar, `24.0b`->`28.0b` | 28.0-beat rest (28.0 end + 0.0 start) |
| 4 | 4 | I | p5 S7 | 232 | yes | 9.5b | 484 | I:236 (8.0b, sc=559) | same bar, `1.5b`->`9.5b` | 9.5-beat rest (1.5 end + 8.0 start); held note |
| 5 | 5 | I | p6 S7 | 290 | no | 12.0b | 560 | I:288 (12.0b, sc=544) | same bar, `8.0b`->`12.0b` | 2-bar rest |
| 6 | 6 | I | p7 S7 | 341 | no | 16.0b | 719 | I:338 (16.0b, sc=608) | `I:334` -> `I:341` | 16.0-beat rest (16.0 end + 0.0 start); section end / key change |
| 7 | 7 | I | p7 S11 | 373 | no | 1.5b | 449 | II:13 (4.0b, sc=344) | `II:33` -> `I:373` (Mvt end) | end of movement; 1.5-beat partial rest |
| 8 | 8 | II | p8 S12 | 63 | no | 5.5b | 469 | II:39 (4.0b, sc=455) | `II:66` -> `II:63` | whole rest; section end / key change |
| 9 | 9 | II | p9 S10 | 116 | no | 24.0b | 749 | II:134 (17.5b, sc=738) | `II:126` -> `II:116` | 24.0-beat rest (24.0 end + 0.0 start); section end / key change |
| 10 | 10 | II | p10 S7 | 176 | no | 20.0b | 639 | II:177 (20.0b, sc=623) | same bar, `16.0b`->`20.0b` | 20.0-beat rest (16.0 end + 4.0 start) |
| 11 | 11 | II | p11 S5 | 225 | yes | 4.0b | 344 | II:231 (4.0b, sc=360) | same bar (`4.0b`) | whole rest |
| 12 | 12 | II | p11 S12 | 259 | no | 5.5b | 374 | II:254 (5.5b, sc=344) | same bar, `4.0b`->`5.5b` | whole rest |
| 13 | 13 | II | p12 S11 | 321 | no | 20.0b | 1033 | II:308 (13.5b, sc=655) | same bar, `0.0b`->`20.0b` | end of movement; 20.0-beat rest |
| 14 | 14 | III | p13 S10 | 62 | no | 24.0b | 763 | III:57 (24.0b, sc=638) | `III:60` -> `III:62` (cue notes) | 24.0-beat rest (24.0 end + 0.0 start); section end / key change |
| 15 | 15 | III | p15 S2 | 121 | no | 16.0b | 719 | III:111 (4.0b, sc=-176) | `III:102` (`0.0b` hard) -> `III:121` @ 91.2% | 16.0-beat rest (4.0 end + 12.0 start); section end / key change |
| 16 | 16 | III | p15 S11 | 180 | no | 28.0b | 703 | III:182 (28.0b, sc=653) | `III:149` -> `III:180` | 28.0-beat rest (20.0 end + 8.0 start); held note |
| 17 | 17 | III | p16 S7 | 235 | no | 5.5b | 740 | III:231 (8.0b, sc=464) | `III:220` -> `III:235` (Mvt end) | end of movement; cue rest bar |
| 18 | 18 | IV | p17 S5 | 95 | yes | 2.1b | 151 | IV:76 (9.5b, sc=464) | `IV:57` -> `IV:95` | 2.1-beat rest (1.1 end + 1.0 start) |
| 19 | 19 | IV | p18 S2 | 191 | no | 4.0b | 360 | IV:175 (16.0b, sc=608) | `IV:148` -> `IV:191` | whole rest |
| 20 | 20 | IV | p19 S3 | 262 | yes | 4.0b | 344 | IV:272 (8.0b, sc=559) | `IV:210` & `IV:273` -> `IV:262` | cue rest bar |
| 21 | 21 | IV | p19 S11 | 328 | no | 40.0b | 694 | IV:321 (40.0b, sc=664) | same bar, `28.0b`->`40.0b` | 40.0-beat rest (32.0 end + 8.0 start) |

## Brahms `v7` Page Scales (Auto & Manual)
- **Auto `v7` (22 pages):** `p.1`–`p.14` 100.0%, **`p.15` 91.2%** (*no acceptable rest turn at 100%; scaled 13 lines to 91% to reach `16.0b` rest/key change at `III:121`*), `p.16`–`p.22` 100.0%.
- **Manual `v7` (23 pages, `--turns "51,78,132,185,236,289,335"`):** `p.1`–`p.15` 100.0%, **`p.16` 91.2%** (*same Mvt III span scaled to reach `III:121`*), `p.17`–`p.23` 100.0%. Mvt I cuts cleanly after `50, 77, 131, 184, 235, 288, 334` + `373`.

## Verification
- **Full test suite:** `$env:PAGE_TURNER_PRIVATE_DIR='z:\AI\Gemini\Page-Turner\resources'; .venv\Scripts\pytest.exe -p no:cacheprovider -v tests` -> **53 passed, 0 failed, 0 skipped** (`327.45s`), including the 5 new general synthetic tests in `tests/test_turn_scoring.py`.
- **Privacy:** Zero `.pdf`, `.png`, `.pageturner.json`, `.fixes.txt`, or `out/` files are committed or tracked in git.
