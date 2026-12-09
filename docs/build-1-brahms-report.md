# Build-1 Run Report — Silence Ordering, Embedded Cue Clefs, Grade-Gated Shrink, Speed & LF Hygiene (`build-1`)

**Branch:** `build-1`  
**Reference Score Tested:** `brahms_op25_violin.pdf` (20 PDF pages: cover page 1 omitted, 19 music pages, 215 systems across 4 movements)  
**Detected Movement Opening Time Signatures:** `I: C (4.0b)`, `II: 9/8 (3.0b)`, `III: 3/4 (3.0b)`, `IV: 2/4 (2.0b)`  

## Summary (`aebbc4f` vs `4f78d10` `v9` Before vs `v10` After)
| Metric | `aebbc4f` (`v6`) | `4f78d10` (`v9` Before) | `v10` Auto (After) | `v10` Manual (`--turns "51,78,132,185,236,289,335"`) |
|---|---:|---:|---:|---:|
| Output pages | 23 | 23 | **22** | 23 |
| Turns | 22 | 22 | **21** | 22 |
| Shortest page (lines) | 4 | 5 (`p.3`, `p.8`) | **5** (`p.7`) | 5 (`p.8`) |
| Shrunk pages & scales | none (100%) | none (100%) | **2** (`p.2` @ `97.5%`, `p.4` @ `92.6%`) | none (all 23p @ 100.0%) |
| Minimum staff scale | 100.0% | 100.0% | **92.6%** (`>= 90%` floor) | **100.0%** |
| Approved turns matched (`brahms_op25_expected_turns.json`) | 10 p/s, 9 cut | 13 p/s, 10 cut, 12 mid-line | **14 p/s, 11 cut, 13 mid-line** | N/A (manual I) |
| Turns with >= 2.0b rest | — | 16 / 22 | **14 / 21** (plus 3 mvt ends) | — |
| Needs-decision (`bad`) turns | 1 (`III:102`) | 5 (`III:58,102`, `IV:95,191,255`) | **5** (`III:58,102`, `IV:91,191,255`) | 8 (`I:50,184,235`, `III:58,102`, `IV:91,191,255`) |
| Uncached run time | ~28s | 71.56s | **30.24s** | ~30s (or cached reuse) |
| Independent barline check (`215` systems) | N/A | 215 / 215 PASS | **215 / 215 PASS** | **215 / 215 PASS** |
| Lines pixel-exact / 4-edge clipping-free / numbered | 226 / 226 | 223 / 223 PASS | **222 / 222 PASS** | **226 / 226 PASS** |
| Movement bar continuity | 373 / 321 / 235 / 422 | 373 / 321 / 235 / 422 PASS | **373 / 321 / 235 / 422 PASS** | **373 / 321 / 235 / 422 PASS** |
| Max `staff_x0` deviation | 0.0 px | 0.0 px | **0.0 px** (<= 0.72 px tol) | **0.0 px** (<= 0.72 px tol) |

## Improvements Implemented (General Rules Only)
1. **Cut strictly inside silence (`symbols.py`, `turns.py`):** Expanded ledger-zone solid-notehead detection (`_extract_solid_notehead_boxes`), guarded rest glyphs against overlapping noteheads so bars starting with a played note followed by rests get `leading_rest_beats = 0.0` (never cutting before the played note), and strictly stopped `_contiguous_rest_stats` at played notes.
2. **Embedded cue clefs (`symbols.py`):** Added `_find_mid_measure_clefs` (bass/alto/return treble) and masked embedded clefs inside `clean_no_clefs` so cue passages with clef changes count cleanly as silence without changing the part's clef, ending cleanly where normal-size notes resume.
3. **Grade-gated 4-line pages & minimal shrinking (`config.py`, `turns.py`, `report.py`):** Allowed 4-line pages (`min_lines_without_scaling = 4`) and minimal shrinking (`penalty_scaled_page_base = -95.0`, `penalty_scale_below_one = -600.0`, `>= 90%` floor) when full 100% pages have no `"good"` turn and the alternative improves the turn by at least one whole grade; reported every turn's silence in seconds + beats + grade and added `"scaled_pages"` + `Shrunk pages (< 100%)` summary reporting.
4. **Speed optimization (71.56s -> 30.24s):** Incremental local-window distance transforms + `_fast_p25` in `ownership.py`, O(1) prefix-sum page-fit & section-stub checks in `turns.py`, 72 dpi pre-converted tempo templates (`tempo.py`) + 512-entry word template cache (`symbols.py`), and direct grayscale `pymupdf.Pixmap` decoding + bounding-box prefiltering in `integrity.py`.
5. **LF hygiene (`.gitattributes`):** Added `.gitattributes` with `* text=auto eol=lf` and normalized text files to LF.

## Documented Turn-Choice & Fullness Weights (`config.py`)
| Category | Parameter | Value |
|---|---|---|
| Seconds grading | `default_tempo_bpm` / `poor` / `good` / `excellent` | `100.0` BPM / `1.8s` / `4.5s` / `8.0s` |
| Grade bands | `bad` / `poor` / `good` / `excellent` base..max | `+0..+25` / `+240..+360` / `+480..+620` / `+740..+900` |
| Hazards | `penalty_bad_turn` / `slur_crossing` / `pickup` / `running` | `-340` / `-220` / `-160` / `-180` |
| Page fullness | `penalty_page_count` / `half_empty_max_frac` / `empty_line_penalties` | `-780` / `0.62` / `(0, -8, -24, -52, -95, -155, -230, -320)` |
| Hard floor & scaling | Hard min lines / `scaled_base` / `scale_below_one` / `min_scale` | `>= 4` lines / `-95` / `-600` / `0.90` |

## Shrunk Pages (`v10` Auto)
- **Output p.2 (`97.5%`, 12 lines, `p2 S8..p3 S8`, Mvt I `b46-b101`):** improved turn grade to `good` (`~6.4s`, `14.0b`: `2.0 end + 12.0 start`), eliminating an unnecessary `poor` break at `I:78` and aligning `p.3` at `100%` to `I:176` (`11.8s` `excellent` 6-bar rest).
- **Output p.4 (`92.6%`, 13 lines, `p4 S6..p5 S8`, Mvt I `b177-b236`):** improved turn grade to `poor` (`~1.8s`, `4.0b` whole rest + section end / key change) instead of taking a `bad` turn at `100%`.
- **All other 20 Auto pages (`p.1, p.3, p.5–p.22`) and all 23 Manual pages:** rendered at **100.0%**.

## Assumed Tempos per Section (`brahms_op25_violin.pdf`)
| Mvt | Bars | Meter | Beat Unit | Assumed BPM | Detected Heading | Source | Fixes Override |
|---|---|---|---|---:|---|---|---|
| I | 1–373 | `C` | quarter | 132.0 | Allegro | word | `tempo I:1 132` |
| II | 1–321 | `9/8` | dotted-quarter | 88.0 | Allegro | word | `tempo II:1 88` |
| III | 1–74 | `3/4` | quarter | 84.0 | Andante | word | `tempo III:1 84` |
| III | 75–235 | `3/4` | quarter | 132.0 | Animato | word | `tempo III:75 132` |
| IV | 1–310 | `2/4` | quarter | 176.0 | Presto | word | `tempo IV:1 176` |
| IV | 311–319 | `2/4` | quarter | 144.3 | Presto meno | word | `tempo IV:311 144` |
| IV | 320–379 | `2/4` | quarter | 157.0 | Presto poco | word | `tempo IV:320 157` |
| IV | 380–422 | `2/4` | quarter | 176.0 | Presto | word | `tempo IV:380 176` |

## Brahms Auto Chosen Turns: Before (`4f78d10` `v9`) vs After (`v10`)
- **Before (`4f78d10`, 23 pages / 22 turns):**  
  `I:45, I:78, I:101, I:183, I:236, I:290, I:334, I:373 | II:63, II:126, II:176, II:225, II:259, II:321 | III:58, III:102, III:149, III:235 | IV:95, IV:191, IV:255, IV:328`
- **After (`v10`, 22 pages / 21 turns):**  
  `I:45, I:101, I:176, I:236, I:290, I:334, I:373 | II:63, II:126, II:176, II:225, II:259, II:321 | III:58, III:102, III:149, III:235 | IV:91, IV:191, IV:255, IV:328`
  - **What changed:** `I:78` (`poor`, 2.7s) + `I:183` (`poor`, 2.7s) were replaced via `97.5%` shrink on `p.2` by `I:101` (`6.4s` `good`) -> **`I:176` (`11.8s` `excellent`, approved turn!)**, reducing total pages from 23 to 22; in Mvt IV, `IV:95` (whose false leading rest was removed because `IV:96` begins with a played note) moved to the repeat section end `IV:91`.

| Turn | Out p. (Lines, Scale) | Mvt | Orig | Cut Bar | Mid | Silence | Grade | Beats | Score | Runner-Up | Reason |
|---:|---|---|---|---:|---|---:|---|---:|---:|---|---|
| 1 | 1 (7L, 100%) | I | p2 S7 | 45 | no | ~1.8s | poor | 4.0b | 286 | I:42 (~0.0s/bad, -339) | whole rest (~1.8s, 4.0b) |
| 2 | 2 (12L, 97.5%) | I | p3 S8 | 101 | yes | ~6.4s | good | 14.0b | 583 | I:78 (~2.7s/poor, 421) | ~6.4s rest (14.0b: 2.0 end + 12.0 start) |
| 3 | 3 (10L, 100%) | I | p4 S5 | 176 | no | ~11.8s | excellent | 26.0b | 831 | I:170 (~11.8s/exc, 815) | 6-bar rest (~11.8s) |
| 4 | 4 (13L, 92.6%) | I | p5 S8 | 236 | yes | ~1.8s | poor | 4.0b | 365 | I:232 (~0.0s/bad, -342) | whole rest (~1.8s, 4.0b); section end / key change |
| 5 | 5 (10L, 100%) | I | p6 S7 | 290 | no | ~4.5s | good | 10.0b | 527 | I:288 (~4.5s/good, 511) | ~4.5s rest (10.0b: 10.0 end + 0.0 start) |
| 6 | 6 (10L, 100%) | I | p7 S6 | 334 | no | ~1.8s | poor | 4.0b | 381 | I:336 (~1.8s/poor, 270) | whole rest (~1.8s, 4.0b); section end / key change |
| 7 | 7 (5L, 100%) | I | p7 S11 | 373 | no | ~0.0s | excellent | 0.0b | 394 | I:361 (~1.8s/poor, 225) | end of movement |
| 8 | 8 (12L, 100%) | II | p8 S12 | 63 | no | ~2.0s | poor | 3.0b | 405 | II:67 (~2.0s/poor, 280) | whole rest (~2.0s, 3.0b); section end / key change |
| 9 | 9 (11L, 100%) | II | p9 S11 | 126 | no | ~8.2s | excellent | 12.0b | 787 | II:134 (~6.1s/good, 700) | 4-bar rest (~8.2s) |
| 10 | 10 (8L, 100%) | II | p10 S7 | 176 | no | ~8.2s | excellent | 12.0b | 787 | II:192 (~2.0s/poor, 391) | 4-bar rest (~8.2s) |
| 11 | 11 (10L, 100%) | II | p11 S5 | 225 | yes | ~2.0s | poor | 3.0b | 280 | II:220 (~0.0s/bad, -486) | whole rest (~2.0s, 3.0b) |
| 12 | 12 (8L, 100%) | II | p11 S12 | 259 | no | ~2.0s | poor | 3.0b | 310 | II:255 (~2.0s/poor, 280) | whole rest (~2.0s, 3.0b) |
| 13 | 13 (11L, 100%) | II | p12 S11 | 321 | no | ~0.0s | excellent | 0.0b | 380 | II:313 (~0.0s/bad, -498) | end of movement |
| 14 | 14 (10L, 100%) | III | p13 S10 | 58 | yes | ~0.0s | bad | 0.0b | -525 | III:49 (~0.0s/bad, -489) | pickup in last beat |
| 15 | 15 (11L, 100%) | III | p14 S10 | 102 | yes | ~0.0s | bad | 0.0b | -528 | III:104 (~0.0s/bad, -528) | pickup in last beat |
| 16 | 16 (10L, 100%) | III | p15 S8 | 149 | yes | ~8.2s | excellent | 18.0b | 771 | III:150 (~8.2s/exc, 771) | ~8.2s rest (18.0b: 15.0 end + 3.0 start) |
| 17 | 17 (11L, 100%) | III | p16 S7 | 235 | no | ~0.0s | excellent | 0.0b | 380 | III:220 (~2.7s/poor, 310) | end of movement |
| 18 | 18 (10L, 100%) | IV | p17 S4 | 91 | no | ~0.0s | bad | 0.0b | -494 | IV:79 (~0.7s/bad, -432) | repeat section end; pickup in last beat |
| 19 | 19 (11L, 100%) | IV | p18 S2 | 191 | no | ~0.7s | bad | 2.0b | -331 | IV:189 (~0.7s/bad, -347) | ~0.7s partial rest (2.0b: 2.0 end + 0.0 start) |
| 20 | 20 (11L, 100%) | IV | p19 S2 | 255 | yes | ~0.0s | bad | 0.0b | -505 | IV:258 (~0.0s/bad, -505) | held note; pickup in last beat |
| 21 | 21 (10L, 100%) | IV | p19 S11 | 328 | no | ~5.3s | good | 14.0b | 573 | IV:299 (~2.0s/poor, 296) | whole rest (~5.3s, 14.0b) |

## Verification & Privacy
- **Full test suite:** `pytest -c pyproject.toml -p no:cacheprovider -v tests` (`PAGE_TURNER_PRIVATE_DIR=z:\AI\Gemini\Page-Turner\resources`) — **77 passed in 132.07s** (`0 failed, 0 skipped`).
- **Line endings & privacy:** `.gitattributes` enforces `* text=auto eol=lf`; zero `.pdf`, `.png`, `.pageturner.json`, `.fixes.txt`, or `out/` files are committed or tracked in git.
