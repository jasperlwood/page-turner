# Build-1 Run Report — Real-Scan Rests, Cut-Inside-Silence Invariant & `±1`-Page Alternatives (`build-1`)

**Branch:** `build-1`  
**Reference Score Tested:** `brahms_op25_violin.pdf` (20 PDF pages: cover page 1 omitted, 19 music pages, 215 systems across 4 movements)  
**Detected Movement Opening Time Signatures:** `I: C (4.0b)`, `II: 9/8 (3.0b)`, `III: 3/4 (3.0b)`, `IV: 2/4 (2.0b)`  

## Summary (`b0bde94` `v10` vs Current `v11`)
| Metric | `b0bde94` (`v10` Auto) | Current `v11` Auto | Current `v11` Manual (`--turns "51,78,132,185,236,289,335"`) |
|---|---:|---:|---:|
| Output pages | 22 | **22** | 23 |
| Turns | 21 | **21** | 22 |
| Shortest page (lines) | 5 (`p.7`) | **5** (`p.7`) | 5 (`p.8`) |
| Shrunk pages & scales | 2 (`p.2` @ `97.5%`, `p.4` @ `92.6%`) | **2** (`p.2` @ `97.5%`, `p.4` @ `92.6%`) | none (all 23p @ `100.0%`) |
| Minimum staff scale | 92.6% (`>= 90%` floor) | **92.6%** (`>= 90%` floor) | **100.0%** |
| Approved turns matched (`brahms_op25_expected_turns.json`) | 14 p/s, 11 cut, 13 mid-line | **14 p/s, 10 cut, 12 mid-line** | N/A (manual I) |
| Bad (`needs_decision`) turns | 5 (`III:58,102`, `IV:91,191,255`) | **3** (`III:102`, `IV:92`, `IV:254`) | 6 (3 manual + 3 auto in IV/III) |
| Pages starting with played note then rests | 3 (`p.15 III:59`, `p.16 III:103`, `p.19 IV:92`) | **0 (PASS — checked & enforced)** | explicit manual cuts honored |
| DP candidates scored | not tracked | **32,573** (`31,869` full 100%, `467` short 100% incl. `306` at 4 lines, `237` shrunk `<100%`) | 23,852 (in auto segments) |
| Uncached run time | 30.24s | **37.32s** | **36.06s** |
| Independent barline check (`215` systems) | 215 / 215 PASS | **215 / 215 PASS** | **215 / 215 PASS** |
| Lines pixel-exact / 4-edge clipping-free / numbered | 222 / 222 PASS | **225 / 225 PASS** | **228 / 228 PASS** |
| Movement bar continuity | 373 / 321 / 235 / 422 | **373 / 321 / 235 / 422 PASS** | **373 / 321 / 235 / 422 PASS** |
| Max `staff_x0` deviation | 0.0 px | **0.0 px** (`<= 0.72 px` tol) | **0.0 px** (`<= 0.72 px` tol) |

## Root Causes Found & Fixed (General Rules Only)
1. **Real-scan rest detection & Cut-Inside-Silence invariant (`symbols.py`, `turns.py`, `cli.py`):**
   - Engraved quarter rests (`mcf = 0.81–0.84`) failed `max_col_fill < 0.70`, solid notehead opening matched curved quarter-rest bellies and eighth-rest dots into `note_events` before rest checks, measure-edge barline/staff-line slivers (`<= 0.28s`) pushed `last_note_x` past trailing rests (e.g. `IV:254`), `pitch_clean` read from `clean` instead of `clean_no_clefs` (turning the `III:60` `Vc.` cue bass clef into a played note), and `first_note_x < 0.25 * mw` discarded genuine beat-1 leading rests in wide bars (`III:103`, `I:291`).
   - Fixed with contiguous vertical-run rest classification prior to notehead inclusion (while rejecting `#`/natural double-vertical-bar accidentals), `clean_no_clefs` in `pitch_clean`, horizontal staff-line/barline sliver guards, `_skip_leading_key_signature_x` after double bars, auto DP blocking of `next_starts_note_then_rest` cuts, and mandatory pre-render `verify_turns_inside_silence` check (`TurnPlacementError`, CLI exit code `9`, zero PDF written on failure).
2. **DP weights, shrink/4-line verification & `±1`-page alternative reporting (`config.py`, `turns.py`, `report.py`):**
   - Rebalanced `score_grade_excellent_max = 880.0`, `penalty_bad_turn = -820.0`, `penalty_page_count = -960.0`, and `empty_line_penalties = (0, -8, -22, -45, -80, -125, -180, -245)`.
   - Added `dp_diagnostics` confirming `31,869` full 100%, `467` short 100% (`306` at 4 lines), and `237` shrunk (`<100%`) transitions were generated and scored on Brahms.
   - Added `## Poor & Bad Turn Alternatives (±1 Page)` using same-movement unchosen candidates and strict auto-rule forced DP evaluation (`bypass_penalties_for_forced=False`).

## Shrunk Pages (`v11` Auto)
- **Output p.2 (`97.5%`, 12 lines, `p2 S8..p3 S8`, Mvt I `b53-b101`):** improved turn grade to `good` (`~6.8s`, `15.0b`: `3.0 end + 12.0 start`).
- **Output p.4 (`92.6%`, 13 lines, `p4 S6..p5 S8`, Mvt I `b177-b236`):** improved turn grade to `poor` (`~2.3s`, `5.0b` whole rest + section end / key change).
- **All other 20 Auto pages (`p.1, p.3, p.5–p.22`) and all 23 Manual pages:** rendered at **100.0%**.

## Brahms Auto Chosen Turns (`v10` `b0bde94` -> Current `v11`)
- **What changed:**  
  - `I:45` -> `I:52` (`3.6s` `poor`, 8.0b whole rests across turn `I:52`+`I:53`).  
  - `II:126` -> `II:122` (`9.8s` `excellent`, 14.3b).  
  - `III:58` (`0.0s` `bad`) -> **`III:59`** (`~3.9s` `poor`, 5.5b trailing rests after high ledger note + `Vc.` cue rest `III:60`, eliminating the played-note-then-rests start at `p.15`).  
  - `III:149` -> `III:144` (`9.1s` `excellent`, 20.0b before 4-bar rest `III:145`).  
  - `IV:91` (`0.0s` `bad`), `IV:191` (`0.7s` `bad`), `IV:255` (`0.0s` `bad`) -> **`IV:92`** (`0.3s` `bad`), **`IV:175`** (`~2.7s` `poor`, 8.0b 2-bar rest + `Vla.` cue!), and **`IV:254`** (`~0.5s` `bad`, 1.5b section end after the beat-1 chord). Bad turns dropped from **5 -> 3**.

| Turn | Out p. (Lines, Scale) | Mvt | Orig | Cut Bar | Mid | Silence | Grade | Beats | Score | Runner-Up | Reason |
|---:|---|---|---|---:|---|---:|---|---:|---:|---|---|
| 1 | 1 (8L, 100%) | I | p2 S8 | 52 | yes | ~3.6s | poor | 8.0b | 351 | I:53 (~3.6s/poor, 351) | ~3.6s rest (8.0b: 4.0 end + 4.0 start) |
| 2 | 2 (12L, 97.5%) | I | p3 S8 | 101 | yes | ~6.8s | good | 15.0b | 602 | I:78 (~3.6s/poor, 462) | ~6.8s rest (15.0b: 3.0 end + 12.0 start) |
| 3 | 3 (10L, 100%) | I | p4 S5 | 176 | no | ~12.3s | excellent | 27.0b | 836 | I:170 (~12.3s/exc, 820) | 6-bar rest (~12.3s) |
| 4 | 4 (13L, 92.6%) | I | p5 S8 | 236 | yes | ~2.3s | poor | 5.0b | 385 | I:235 (~2.3s/poor, 290) | whole rest (~2.3s, 5.0b); section end / key change |
| 5 | 5 (10L, 100%) | I | p6 S7 | 290 | no | ~5.0s | good | 11.0b | 545 | I:288 (~5.0s/good, 529) | ~5.0s rest (11.0b: 11.0 end + 0.0 start) |
| 6 | 6 (10L, 100%) | I | p7 S6 | 334 | no | ~2.0s | poor | 4.5b | 391 | I:335 (~2.0s/poor, 300) | whole rest (~2.0s, 4.5b); section end / key change |
| 7 | 7 (5L, 100%) | I | p7 S11 | 373 | no | ~0.0s | excellent | 0.0b | 394 | I:361 (~2.3s/poor, 245) | end of movement |
| 8 | 8 (12L, 100%) | II | p8 S12 | 63 | no | ~2.7s | poor | 4.0b | 435 | II:66 (~4.5s/good, 511) | whole rest (~2.7s, 4.0b); section end / key change |
| 9 | 9 (11L, 100%) | II | p9 S11 | 122 | yes | ~9.8s | excellent | 14.3b | 790 | II:126 (~9.8s/exc, 806) | ~9.8s rest (14.3b: 2.3 end + 12.0 start) |
| 10 | 10 (9L, 100%) | II | p10 S7 | 176 | no | ~9.8s | excellent | 14.3b | 806 | II:172 (~9.8s/exc, 790) | 4-bar rest (~9.8s) |
| 11 | 11 (10L, 100%) | II | p11 S5 | 225 | yes | ~3.2s | poor | 4.7b | 330 | II:220 (~0.9s/bad, -787) | ~3.2s rest (4.7b: 3.0 end + 1.7 start) |
| 12 | 12 (8L, 100%) | II | p11 S12 | 259 | no | ~4.5s | good | 6.7b | 541 | II:254 (~4.5s/good, 511) | ~4.5s rest (6.7b: 5.0 end + 1.7 start) |
| 13 | 13 (11L, 100%) | II | p12 S11 | 321 | no | ~0.7s | excellent | 1.0b | 403 | II:308 (~0.5s/bad, -788) | end of movement; ~0.7s partial rest |
| 14 | 14 (10L, 100%) | III | p13 S10 | 59 | yes | ~3.9s | poor | 5.5b | 364 | III:60 (~3.9s/poor, 364) | ~3.9s rest (5.5b: 2.5 end + 3.0 start) |
| 15 | 15 (11L, 100%) | III | p14 S10 | 102 | yes | ~1.6s | bad | 3.5b | -814 | III:85 (~0.2s/bad, -806) | ~1.6s partial rest (3.5b: 2.5 end + 1.0 start) |
| 16 | 16 (10L, 100%) | III | p15 S8 | 144 | yes | ~9.1s | excellent | 20.0b | 782 | III:149 (~9.1s/exc, 782) | ~9.1s rest (20.0b: 2.0 end + 18.0 start) |
| 17 | 17 (11L, 100%) | III | p16 S7 | 235 | no | ~0.0s | excellent | 0.0b | 380 | III:220 (~3.6s/poor, 351) | end of movement |
| 18 | 18 (11L, 100%) | IV | p17 S5 | 92 | yes | ~0.3s | bad | 1.0b | -831 | IV:99 (~0.3s/bad, -815) | ~0.3s partial rest (1.0b: 0.5 end + 0.5 start) |
| 19 | 19 (10L, 100%) | IV | p18 S1 | 175 | yes | ~2.7s | poor | 8.0b | 310 | IV:176 (~2.7s/poor, 310) | ~2.7s rest (8.0b: 6.0 end + 2.0 start) |
| 20 | 20 (12L, 100%) | IV | p19 S1 | 254 | no | ~0.5s | bad | 1.5b | -718 | IV:253 (~0.8s/bad, -824) | ~0.5s partial rest (1.5b: 1.5 end + 0.0 start); section end |
| 21 | 21 (10L, 100%) | IV | p19 S11 | 328 | no | ~5.3s | good | 14.0b | 573 | IV:299 (~2.0s/poor, 296) | whole rest (~5.3s, 14.0b) |

## Poor & Bad Turn Alternatives (`±1` Page)
| Turn | Out p. | Cut Bar | Silence / Grade | Best `±1`-Page Alt | Offset | Alt Silence / Grade | Why It Lost |
|---:|---:|---|---|---|---|---|---|
| 1 | 1 | `I:52` | ~3.6s (8.0b) / `poor` | `turn after I:4` (`p2 S1`) | -7L | ~7.3s (16.0b) / `good` | direct page would have only 1 line (`< 4`-line hard min); blocked by auto half-empty/shrink guard (forced: 23p vs 22p, score -17561 vs -17266) |
| 4 | 4 | `I:236` | ~2.3s (5.0b) / `poor` | `turn after I:288` (`p6 S7`) | +9L | ~5.0s (11.0b) / `good` | direct page needs 22 lines (`~54.4% < 90%` floor); whole-part DP totals -17273 vs -17266 (`-7`) |
| 6 | 6 | `I:334` | ~2.0s (4.5b) / `poor` | `turn after I:288` (`p6 S7`) | -10L | ~5.0s (11.0b) / `good` | lies 10 lines earlier on previous page; whole-part DP totals -17273 vs -17266 (`-7`) |
| 8 | 8 | `II:63` | ~2.7s (4.0b) / `poor` | `turn after II:126` (`p9 S11`) | +11L | ~9.8s (14.3b) / `excellent` | direct page needs 23 lines (`~51.3% < 90%` floor); whole-part DP totals -17428 vs -17266 (`-162`) |
| 11 | 11 | `II:225` | ~3.2s (4.7b) / `poor` | `turn after II:172` (`p10 S7`) | -10L | ~9.8s (14.3b) / `excellent` | lies 10 lines earlier on previous page; whole-part DP totals -17267 vs -17266 (`-1`) |
| 14 | 14 | `III:59` | ~3.9s (5.5b) / `poor` | `turn after III:60` (`p13 S10`) | +0L | ~3.9s (5.5b) / `poor` | no higher-grade turn exists within `±11` lines (`poor` vs `poor`); whole-part DP ties at -17266 (`+0`) |
| 15 | 15 | `III:102` | ~1.6s (3.5b) / `bad` | `turn after III:149` (`p15 S8`) | +9L | ~9.1s (20.0b) / `excellent` | direct page needs 20 lines (`~59.0% < 90%` floor); whole-part DP ties at -17266 (`+0`, shifting adjacent Turn 16) |
| 18 | 18 | `IV:92` | ~0.3s (1.0b) / `bad` | `turn after IV:176` (`p18 S1`) | +9L | ~2.7s (8.0b) / `poor` | direct page needs 20 lines (`~55.5% < 90%` floor); whole-part DP ties at -17266 (`+0`, shifting Turn 19; nearby `IV:57` at 6 lines creates an extra page costing `-960`) |
| 19 | 19 | `IV:175` | ~2.7s (8.0b) / `poor` | `turn after IV:176` (`p18 S1`) | +0L | ~2.7s (8.0b) / `poor` | no higher-grade turn exists within `±11` lines (`poor` vs `poor`); whole-part DP ties at -17266 (`+0`) |
| 20 | 20 | `IV:254` | ~0.5s (1.5b) / `bad` | `turn after IV:176` (`p18 S1`) | -11L | ~2.7s (8.0b) / `poor` | direct page would have 1 line (`< 4`-line hard min); whole-part DP ties at -17266 (`+0`, shifting Turn 19; `IV:299` at +6L is blocked by next-page capacity) |

## Verification & Privacy
- **Full test suite:** `pytest -c pyproject.toml -p no:cacheprovider -v tests` (`PAGE_TURNER_PRIVATE_DIR=z:\AI\Gemini\Page-Turner\resources`) — **80 passed in 173.36s** (`0 failed, 0 skipped`).
- **Line endings & privacy:** `.gitattributes` enforces `* text=auto eol=lf`; zero `.pdf`, `.png`, `.pageturner.json`, `.fixes.txt`, or `out/` files are committed or tracked in git.
