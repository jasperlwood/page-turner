# Build-1 Run Report — Fast-Tempo Full-Bar Precedence, Single-Bar Orphan Avoidance & `±1`-Page Alternatives (`build-1`)

**Branch:** `build-1`  
**Reference Score Tested:** `brahms_op25_violin.pdf` (20 PDF pages: cover page 1 omitted, 19 music pages, 215 systems across 4 movements)  
**Detected Movement Opening Time Signatures:** `I: C (4.0b)`, `II: 9/8 (3.0b)`, `III: 3/4 (3.0b)`, `IV: 2/4 (2.0b)`  

## Summary (`9cc37c2` `v11` vs Current `v12`)
| Metric | `9cc37c2` (`v11` Auto) | Current `v12` Auto | Current `v12` Manual (`--turns "51,78,132,185,236,289,335"`) |
|---|---:|---:|---:|
| Output pages | 22 | **22** | 23 |
| Turns | 21 | **21** | 22 |
| Shortest page (lines) | 5 (`p.7`) | **5** (`p.7`) | 5 (`p.8`) |
| Shrunk pages & scales | 2 (`p.2` @ `97.5%`, `p.4` @ `92.6%`) | **3** (`p.2` @ `97.5%`, `p.4` @ `92.6%`, `p.19` @ `94.9%`) | 1 (`p.20` @ `94.9%`) |
| Minimum staff scale | 92.6% (`>= 90%` floor) | **92.6%** (`>= 90%` floor) | **94.9%** (`>= 90%` floor) |
| Approved turns matched (`brahms_op25_expected_turns.json`) | 14 p/s, 10 cut, 12 mid-line | **14 p/s, 9 cut, 12 mid-line** | N/A (manual I) |
| Bad (`needs_decision`) turns | 3 (`III:102`, `IV:92`, `IV:254`) | **1** (`IV:254`) | 4 (3 manual + 1 auto `IV:254`) |
| Single-bar orphan half-lines | 3 (`III:102`, `III:144`, `IV:92`) | **0 (none)** | 0 in auto segments |
| Pages starting with played note then rests | 0 PASS | **0 PASS** | explicit manual cuts honored |
| DP candidates scored | 32,573 | **32,676** (`31,830` full 100%, `577` short 100% incl. `326` at 4 lines, `269` shrunk `<100%`) | 23,995 (in auto segments) |
| Uncached run time | 37.32s | **38.53s** | **37.85s** |
| Independent barline check (`215` systems) | 215 / 215 PASS | **215 / 215 PASS** | **215 / 215 PASS** |
| Lines pixel-exact / 4-edge clipping-free / numbered | 225 / 225 PASS | **225 / 225 PASS** | **228 / 228 PASS** |
| Movement bar continuity | 373 / 321 / 235 / 422 PASS | **373 / 321 / 235 / 422 PASS** | **373 / 321 / 235 / 422 PASS** |
| Max `staff_x0` deviation | 0.0 px | **0.0 px** (`<= 0.72 px` tol) | **0.0 px** (`<= 0.72 px` tol) |

## General Rules Added (No Piece-Specific Tuning)
1. **Tall-chord guard in return-clef detection (`symbols.py`):** Bounded `_find_mid_measure_clefs` treble return clefs to realistic G-clef heights (`4.4s <= ch <= 7.4s`, overhang `<= 2.4s`) and excluded blobs containing normal-sized solid noteheads so tall multi-octave chords (e.g. `IV:254`) stay classified as played notes rather than return clefs.
2. **Full-bar rest precedence over sub-beat turns (`config.py`, `turns.py`):** Updated `grade_turn` so a clean full bar of rest or more (`combined_beats >= beats_per_bar`) grades at least `"poor"` (`score_grade_poor_fast_bar_base = +160..+240` + `+45` full-bar bonus) even in fast tempos (`< 1.8s`), while sub-beat turns (`< ~1` beat) remain `"bad"` (`-820.0`, zero partial-rest bonus). The `> 1,000`-point gap decisively outweighs shrinking (`<= -155`) and fullness (`<= -245`) costs.
3. **Single-bar orphan half-line penalty (`config.py`, `models.py`, `turns.py`):** Marked mid-line cuts ending after bar 1 (`m_idx == 0 and bar_span == 1`) with `is_single_bar_orphan` and applied `penalty_single_bar_orphan_line = -120.0` in `_score_transition`, eliminating all 3 single-bar orphan lines (`III:102`, `III:144`, `IV:92`).
4. **Distinct `±1`-page alternative selection (`turns.py`):** Excluded other chosen turn systems and replaced `c_end` when computing forced whole-part DP alternatives so every `poor`/`bad` turn surfaces a distinct nearby alternative with accurate negative/tied DP deltas.

## Shrunk Pages (`v12` Auto vs `v11` `9cc37c2`)
- **Output p.2 (`97.5%`, 12 lines, Mvt I `b53-b101`):** unchanged — reaches `I:101` (`~6.8s` `good`, `15.0b`).
- **Output p.4 (`92.6%`, 13 lines, Mvt I `b177-b236`):** unchanged — reaches `I:236` (`~2.3s` `poor`, `5.0b` + section end).
- **Output p.19 (`94.9%`, 12 lines, Mvt IV `b80-b175`):** **NEW** — turning earlier at full-bar rest `IV:79` (`p17 S3`, instead of the `0.3s` `IV:92` orphan on `p17 S5`), `p.19` scales gently to `94.9%` (`12` lines) to reach the 2-bar `IV:175` rest (`~2.7s` `poor`, `8.0b`).
- **All other 19 Auto pages:** rendered at **100.0%**.

## Brahms Auto Turns Moved (`9cc37c2` `v11` -> Current `v12`)
- **`T15`: `III:102` (1-bar orphan) -> `III:104`** (`~1.6s` `poor`, `3.5b >= 3/4` bar): moves 2 bars later on `p14 S10`, giving `p.15` 3 full bars before turning instead of a 1-bar orphan.
- **`T16`: `III:144` (1-bar orphan) -> `III:149`** (`~9.1s` `excellent`, `20.0b`): ends `p.16` cleanly across 6 bars into `p15 S8` right before the `III:150` cue/rest passage (restores exact match to `expected_turns`).
- **`T18`: `IV:92` (`0.3s` `bad`, 1-bar orphan) -> `IV:79`** (`~0.7s` `poor`, `2.0b` whole rest, repeat start): eliminates the `0.3s` sub-beat turn via a full bar of rest (`p.19` shrinks `94.9%` to reach `IV:175`). Bad turns across all 22 pages drop from **3 -> 1** (`IV:254`).

| Turn | Out p. (Lines, Scale) | Mvt | Orig | Cut Bar | Mid | Silence | Grade | Beats | Score | Runner-Up | Reason |
|---:|---|---|---|---:|---|---:|---|---:|---:|---|---|
| 1 | 1 (8L, 100%) | I | p2 S8 | 52 | yes | ~3.6s | poor | 8.0b | 351 | I:53 (~3.6s/poor, 351) | ~3.6s rest (8.0b: 4.0 end + 4.0 start) |
| 2 | 2 (12L, 97.5%) | I | p3 S8 | 101 | yes | ~6.8s | good | 15.0b | 602 | I:78 (~3.2s/poor, 441) | ~6.8s rest (15.0b: 3.0 end + 12.0 start) |
| 3 | 3 (10L, 100%) | I | p4 S5 | 176 | no | ~12.3s | excellent | 27.0b | 836 | I:170 (~12.3s/exc, 820) | 6-bar rest (~12.3s) |
| 4 | 4 (13L, 92.6%) | I | p5 S8 | 236 | yes | ~2.3s | poor | 5.0b | 385 | I:235 (~2.3s/poor, 290) | whole rest (~2.3s, 5.0b); section end / key change |
| 5 | 5 (10L, 100%) | I | p6 S7 | 290 | no | ~5.0s | good | 11.0b | 545 | I:288 (~5.0s/good, 529) | ~5.0s rest (11.0b: 11.0 end + 0.0 start) |
| 6 | 6 (10L, 100%) | I | p7 S6 | 334 | no | ~2.0s | poor | 4.5b | 391 | I:335 (~2.0s/poor, 300) | whole rest (~2.0s, 4.5b); section end / key change |
| 7 | 7 (5L, 100%) | I | p7 S11 | 373 | no | ~0.0s | excellent | 0.0b | 554 | I:361 (~2.3s/poor, 245) | end of movement |
| 8 | 8 (12L, 100%) | II | p8 S12 | 63 | no | ~2.7s | poor | 4.0b | 435 | II:66 (~4.5s/good, 511) | whole rest (~2.7s, 4.0b); section end / key change |
| 9 | 9 (11L, 100%) | II | p9 S11 | 122 | yes | ~9.8s | excellent | 14.3b | 790 | II:126 (~9.8s/exc, 806) | ~9.8s rest (14.3b: 2.3 end + 12.0 start) |
| 10 | 10 (9L, 100%) | II | p10 S7 | 176 | no | ~9.8s | excellent | 14.3b | 806 | II:172 (~9.8s/exc, 790) | 4-bar rest (~9.8s) |
| 11 | 11 (10L, 100%) | II | p11 S5 | 225 | yes | ~3.2s | poor | 4.7b | 330 | II:220 (~0.9s/bad, -787) | ~3.2s rest (4.7b: 3.0 end + 1.7 start) |
| 12 | 12 (8L, 100%) | II | p11 S12 | 259 | no | ~4.5s | good | 6.7b | 541 | II:254 (~4.5s/good, 511) | ~4.5s rest (6.7b: 5.0 end + 1.7 start) |
| 13 | 13 (11L, 100%) | II | p12 S11 | 321 | no | ~0.7s | excellent | 1.0b | 584 | II:308 (~0.5s/bad, -794) | end of movement; ~0.7s rest (1.0b) |
| 14 | 14 (10L, 100%) | III | p13 S10 | 59 | yes | ~3.9s | poor | 5.5b | 364 | III:60 (~3.9s/poor, 364) | ~3.9s rest (5.5b: 2.5 end + 3.0 start) |
| 15 | 15 (11L, 100%) | III | p14 S10 | 104 | yes | ~1.6s | poor | 3.5b | 215 | III:102 (~1.6s/poor, 215) | ~1.6s rest (3.5b: 2.5 end + 1.0 start) |
| 16 | 16 (10L, 100%) | III | p15 S8 | 149 | yes | ~9.1s | excellent | 20.0b | 782 | III:144 (~9.1s/exc, 782) | ~9.1s rest (20.0b: 17.0 end + 3.0 start) |
| 17 | 17 (11L, 100%) | III | p16 S7 | 235 | no | ~0.0s | excellent | 0.0b | 540 | III:220 (~3.6s/poor, 351) | end of movement |
| 18 | 18 (9L, 100%) | IV | p17 S3 | 79 | yes | ~0.7s | poor | 2.0b | 134 | IV:57 (~2.0s/poor, 310) | whole rest (~0.7s, 2.0b) |
| 19 | 19 (12L, 94.9%) | IV | p18 S1 | 175 | yes | ~2.7s | poor | 8.0b | 310 | IV:176 (~2.7s/poor, 310) | ~2.7s rest (8.0b: 6.0 end + 2.0 start) |
| 20 | 20 (12L, 100%) | IV | p19 S1 | 254 | no | ~0.5s | bad | 1.5b | -718 | IV:234 (~0.3s/bad, -836) | ~0.5s partial rest (1.5b: 1.5 end + 0.0 start); section end |
| 21 | 21 (10L, 100%) | IV | p19 S11 | 328 | no | ~5.3s | good | 14.0b | 573 | IV:299 (~2.0s/poor, 296) | whole rest (~5.3s, 14.0b) |

## Poor & Bad Turn Alternatives (`±1` Page)
| Turn | Out p. | Cut Bar | Silence / Grade | Best `±1`-Page Alt | Offset | Alt Silence / Grade | Why It Lost |
|---:|---:|---|---|---|---|---|---|
| 1 | 1 | `I:52` | ~3.6s (8.0b) / `poor` | `turn after I:4` (`p2 S1`) | -7L | ~7.3s (16.0b) / `good` | direct page only 1 line (`< 4`-line min); blocked by auto half-empty/shrink guard (forced: 23p vs 22p, score -15486 vs -15191) |
| 4 | 4 | `I:236` | ~2.3s (5.0b) / `poor` | `turn after I:261` (`p6 S2`) | +4L | ~3.6s (8.0b) / `poor` | no higher-grade turn within `±11` lines; direct needs 17 lines (`~70.3% < 90%`); DP totals -16804 vs -15191 (`-1612`, 23p, 2 bad) |
| 6 | 6 | `I:334` | ~2.0s (4.5b) / `poor` | `turn after I:279` (`p6 S6`) | -11L | ~3.0s (6.5b) / `poor` | no higher-grade turn within `±11` lines; lies 11 lines earlier on prior page; DP totals -16352 vs -15191 (`-1161`, 2 bad) |
| 8 | 8 | `II:63` | ~2.7s (4.0b) / `poor` | `turn after II:66` (`p9 S1`) | +1L | ~4.5s (6.7b) / `good` | direct fits at 13 lines (`93.0%` scale); DP totals -15253 vs -15191 (`-61`, 4 shrunk pages) |
| 11 | 11 | `II:225` | ~3.2s (4.7b) / `poor` | `turn after II:166` (`p10 S6`) | -11L | ~4.1s (6.0b) / `poor` | no higher-grade turn within `±11` lines; lies 11 lines earlier; DP totals -16743 vs -15191 (`-1552`, 2 bad) |
| 14 | 14 | `III:59` | ~3.9s (5.5b) / `poor` | `turn after III:60` (`p13 S10`) | +0L | ~3.9s (5.5b) / `poor` | no higher-grade turn within `±11` lines (`poor` vs `poor`); ties at -15191 (`+0`) |
| 15 | 15 | `III:104` | ~1.6s (3.5b) / `poor` | `turn after III:71` (`p14 S2`) | -8L | ~1.8s (2.5b) / `bad` | no higher-grade turn within `±11` lines; direct only 3 lines (`< 4`-line min); DP totals -18150 vs -15191 (`-2959`, 3 bad) |
| 18 | 18 | `IV:79` | ~0.7s (2.0b) / `poor` | `turn after IV:57` (`p16 S13`) | -3L | ~2.0s (6.0b) / `poor` | no higher-grade turn within `±11` lines (`poor` vs `poor`); direct 6 lines; adds extra page DP totals -15901 vs -15191 (`-709`, 23p) |
| 19 | 19 | `IV:175` | ~2.7s (8.0b) / `poor` | `turn after IV:176` (`p18 S1`) | +0L | ~2.7s (8.0b) / `poor` | no higher-grade turn within `±11` lines (`poor` vs `poor`); ties at -15191 (`+0`) |
| 20 | 20 | `IV:254` | ~0.5s (1.5b) / `bad` | `turn after IV:299` (`p19 S7`) | +6L | ~2.0s (6.0b) / `poor` | direct needs 18 lines (`~67.0% < 90%` floor); adds extra page DP totals -16429 vs -15191 (`-1238`, 23p) |

## Verification & Privacy
- **Full test suite:** `pytest -c pyproject.toml -p no:cacheprovider -v tests` (`PAGE_TURNER_PRIVATE_DIR=z:\AI\Gemini\Page-Turner\resources`) — **82 passed in 189.02s** (`0 failed, 0 skipped`).
- **Line endings & privacy:** `.gitattributes` enforces `* text=auto eol=lf`; zero `.pdf`, `.png`, `.pageturner.json`, `.fixes.txt`, or `out/` files are committed or tracked in git.
