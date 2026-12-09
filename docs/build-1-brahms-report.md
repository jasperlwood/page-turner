# Build-1 Run Report — Tempo/Seconds Grading, Per-Page Cues, Hard 4-Line Rule & Convex Fullness (`build-1`)

**Branch:** `build-1`  
**Reference Score Tested:** `brahms_op25_violin.pdf` (20 PDF pages: cover page 1 omitted, 19 music pages, 215 systems across 4 movements)  
**Detected Movement Opening Time Signatures:** `I: C (4.0b)`, `II: 9/8 (3.0b)`, `III: 3/4 (3.0b)`, `IV: 2/4 (2.0b)`  

## Summary (`aebbc4f` Baseline vs `419ba37` `v8` Before vs `v9` After)
| Metric | `aebbc4f` (`v6`) | `419ba37` (`v8` Before) | `v9` Auto (After) | `v9` Manual (`--turns "51,78,132,185,236,289,335"`) |
|---|---:|---:|---:|---:|
| Output pages | 23 | 23 | **23** | 23 |
| Turns | 22 | 22 | **22** | 22 |
| Shortest page (lines) | 4 | 5 (`p.3`, `p.8`) | **5** (`p.3`, `p.8`) | 5 (`p.8`) |
| Minimum staff scale | 100.0% | 100.0% | **100.0%** (all 23p @ 100%) | **100.0%** (all 23p @ 100%) |
| Approved turns matched (`brahms_op25_expected_turns.json`) | 10 p/s, 9 cut | 12 p/s, 9 cut, 11 mid-line | **13 p/s, 10 cut, 12 mid-line** | N/A (manual I) |
| Turns with >= 2.0b rest | — | 16 / 22 | **16 / 22** | — |
| Needs-decision (`bad`) turns | 1 (`III:102`) | 3 (`III:49`, `III:101`, `IV:253`) | **5** (`III:58`, `III:102`, `IV:95`, `IV:191`, `IV:255`) | 8 (`I:50`, `I:184`, `I:235`, `III:58`, `III:102`, `IV:95`, `IV:191`, `IV:255`) |
| Uncached run time | ~40s | 56.35s | **71.56s** | ~72s (or cached reuse) |
| Independent barline check (`215` systems) | N/A | 215 / 215 PASS | **215 / 215 PASS** | **215 / 215 PASS** |
| Lines pixel-exact / 4-edge clipping-free / numbered | 226 / 226 | 221 / 221 PASS | **223 / 223 PASS** | **227 / 227 PASS** |
| Movement bar continuity | 373 / 321 / 235 / 422 | 373 / 321 / 235 / 422 PASS | **373 / 321 / 235 / 422 PASS** | **373 / 321 / 235 / 422 PASS** |
| Max `staff_x0` deviation | 0.0 px | 0.0 px | **0.0 px** (<= 0.72 px tol) | **0.0 px** (<= 0.72 px tol) |

## General Rules Implemented
1. **Per-page cue-note detection (`symbols.py`):** Measures normal notehead dimensions separately per page and detects cue bars from clearly smaller cue ovals (`<= 0.68 * page_med_nh_h`) with zero normal/hollow noteheads or tall stems plus a corroborating instrument label (`Vc.`, `Vla.`, `Pno.`, etc.) or cue rest mark.
2. **Cue-clef protection (`symbols.py`):** Mid-system clef tracking skips cue bars and trailing-42% preparatory cue clefs right before cue passages so cue clefs never alter the part's clef.
3. **Tempo detection & seconds-based grading (`tempo.py`, `symbols.py`, `turns.py`, `fixes.py`, `report.py`):** Reads printed metronome marks and classical tempo words/modifiers across movement/system starts, double bars/repeats, and meter changes (`CACHE_SCHEMA_VERSION = 6`), converts beat units cleanly, grades unbroken cross-barline silence in seconds (`bad < 1.8s`, `poor >= 1.8s`, `good >= 4.5s`, `excellent >= 8.0s`), reports assumed tempos per section, and accepts `tempo <bar> <bpm>` in `.fixes.txt`.
4. **Full page-window comparison, hard 4-line minimum & convex fullness (`config.py`, `turns.py`, `cli.py`):** Evaluates the full page window, enforces `>= 4` lines per page hard (`MinimumLinesPerPageError`, CLI exit `8`), and applies rising convex empty-line penalties with a grade-gated half-empty rule (`half_empty_max_frac = 0.62`: half-empty pages down to `max(4, eff_full // 2)` are allowed only when no `"good"` turn is reachable on a fuller page and the emptier page gains at least one whole grade; scaling `< 100%` down to `90%` remains last resort).

## Documented Turn-Choice & Fullness Weights (`config.py`)
| Category | Parameter | Value |
|---|---|---|
| Seconds grading | `default_tempo_bpm` / `poor` / `good` / `excellent` | `100.0` BPM / `1.8s` / `4.5s` / `8.0s` |
| Grade bands | `bad` / `poor` / `good` / `excellent` base..max | `+0..+25` / `+240..+360` / `+480..+620` / `+740..+900` |
| Hazards | `penalty_bad_turn` / `slur_crossing` / `pickup` / `running` | `-340` / `-220` / `-160` / `-180` |
| Page fullness | `penalty_page_count` / `half_empty_max_frac` / `empty_line_penalties` | `-780` / `0.62` / `(0, -8, -24, -52, -95, -155)` |
| Hard floor & scaling | Hard min lines / `penalty_scaled_page_base` / `min_scale` | `>= 4` lines / `-180` / `0.90` |

## Assumed Tempos per Section (`brahms_op25_violin.pdf`)
| Mvt | Bars | Meter | Beat Unit | Assumed Tempo (BPM) | Detected Heading | Source | Fixes Override Example |
|---|---|---|---|---:|---|---|---|
| I | 1–373 | `C` | quarter | 132.0 | Allegro | word | `tempo I:1 132` |
| II | 1–321 | `9/8` | dotted-quarter | 88.0 | Allegro | word | `tempo II:1 88` |
| III | 1–74 | `3/4` | quarter | 84.0 | Andante | word | `tempo III:1 84` |
| III | 75–235 | `3/4` | quarter | 132.0 | Animato | word | `tempo III:75 132` |
| IV | 1–310 | `2/4` | quarter | 176.0 | Presto | word | `tempo IV:1 176` |
| IV | 311–319 | `2/4` | quarter | 197.1 | Presto molto | word | `tempo IV:311 197` |
| IV | 320–379 | `2/4` | quarter | 157.0 | Presto poco | word | `tempo IV:320 157` |
| IV | 380–422 | `2/4` | quarter | 176.0 | Presto | word | `tempo IV:380 176` |

## Brahms Auto Chosen Turns: Before (`419ba37` `v8`) vs After (`v9`)
- **Before (`419ba37`, 23 pages / 22 turns):**  
  `I:45, I:78, I:101, I:183, I:236, I:290, I:334, I:373 | II:63, II:126, II:176, II:225, II:259, II:321 | III:49, III:101, III:149, III:235 | IV:95, IV:191, IV:253, IV:328`
- **After (`v9`, 23 pages / 22 turns — 3 Mvt III/IV turns updated; `III:101 -> III:102` now matches `brahms_op25_expected_turns.json`):**  
  `I:45, I:78, I:101, I:183, I:236, I:290, I:334, I:373 | II:63, II:126, II:176, II:225, II:259, II:321 | III:58, III:102, III:149, III:235 | IV:95, IV:191, IV:255, IV:328`

| Turn | Out p. (Lines) | Mvt | Orig | Cut Bar | Mid | Silence | Grade | Rest Beats | Score | Runner-Up | Reason |
|---:|---|---|---|---:|---|---:|---|---:|---:|---|---|
| 1 | 1 (7) | I | p2 S7 | 45 | no | 1.82s | poor | 4.0b | 285.9 | I:42 (0.0s, sc=-339.0) | whole rest (~1.8s, 4.0b) |
| 2 | 2 (7) | I | p3 S3 | 78 | no | 2.73s | poor | 6.0b | 421.3 | I:77 (2.73s, sc=310.3) | whole rest (~2.7s, 6.0b); section end / key change |
| 3 | 3 (5) | I | p3 S8 | 101 | yes | 6.36s | good | 14.0b | 583.4 | I:99 (0.0s, sc=-346.0) | ~6.4s rest (14.0b: 2.0 end + 12.0 start) |
| 4 | 4 (11) | I | p4 S6 | 183 | no | 2.73s | poor | 6.0b | 421.3 | I:176 (11.82s, sc=830.8) | whole rest (~2.7s, 6.0b); section end / key change |
| 5 | 5 (12) | I | p5 S8 | 236 | yes | 1.82s | poor | 4.0b | 364.9 | I:232 (0.0s, sc=-342.0) | whole rest (~1.8s, 4.0b); section end / key change |
| 6 | 6 (10) | I | p6 S7 | 290 | no | 4.55s | good | 10.0b | 527.0 | I:288 (4.55s, sc=511.0) | ~4.5s rest (10.0b: 10.0 end + 0.0 start) |
| 7 | 7 (10) | I | p7 S6 | 334 | no | 2.27s | poor | 5.0b | 400.9 | I:335 (2.27s, sc=309.9) | whole rest (~2.3s, 5.0b); section end / key change |
| 8 | 8 (5) | I | p7 S11 | 373 | no | 0.00s | excellent | 0.0b | 394.0 | I:361 (1.82s, sc=224.9) | end of movement |
| 9 | 9 (12) | II | p8 S12 | 63 | no | 2.50s | poor | 3.7b | 425.1 | II:66 (2.50s, sc=300.1) | whole rest (~2.5s, 3.7b); section end / key change |
| 10 | 10 (11) | II | p9 S11 | 126 | no | 8.18s | excellent | 12.0b | 787.2 | II:134 (6.59s, sc=717.6) | 4-bar rest (~8.2s) |
| 11 | 11 (8) | II | p10 S7 | 176 | no | 8.64s | excellent | 12.7b | 792.7 | II:192 (2.05s, sc=391.1) | 4-bar rest (~8.6s) |
| 12 | 12 (10) | II | p11 S5 | 225 | yes | 2.05s | poor | 3.0b | 280.1 | II:220 (0.46s, sc=-316.6) | whole rest (~2.0s, 3.0b) |
| 13 | 13 (8) | II | p11 S12 | 259 | no | 2.50s | poor | 3.7b | 330.1 | II:254 (2.50s, sc=300.1) | whole rest (~2.5s, 3.7b) |
| 14 | 14 (11) | II | p12 S11 | 321 | no | 0.00s | excellent | 0.0b | 380.0 | II:308 (0.91s, sc=-292.4) | end of movement |
| 15 | 15 (10) | III | p13 S10 | 58 | yes | 0.00s | bad | 0.0b | -525.0 | III:49 (0.0s, sc=-489.0) | pickup in last beat |
| 16 | 16 (11) | III | p14 S10 | 102 | yes | 0.00s | bad | 0.0b | -525.0 | III:85 (0.45s, sc=-313.8) | pickup in last beat |
| 17 | 17 (10) | III | p15 S8 | 149 | yes | 8.18s | excellent | 18.0b | 771.2 | III:150 (8.18s, sc=771.2) | ~8.2s rest (18.0b: 15.0 end + 3.0 start) |
| 18 | 18 (11) | III | p16 S7 | 235 | no | 0.00s | excellent | 0.0b | 380.0 | III:220 (2.73s, sc=310.3) | end of movement |
| 19 | 19 (11) | IV | p17 S5 | 95 | yes | 0.68s | bad | 2.0b | -326.6 | IV:99 (0.68s, sc=-310.6) | ~0.7s partial rest (2.0b: 1.0 end + 1.0 start); held note |
| 20 | 20 (11) | IV | p18 S2 | 191 | no | 0.68s | bad | 2.0b | -330.6 | IV:166 (0.34s, sc=-331.3) | ~0.7s partial rest (2.0b: 2.0 end + 0.0 start) |
| 21 | 21 (11) | IV | p19 S2 | 255 | yes | 0.00s | bad | 0.0b | -505.0 | IV:253 (0.34s, sc=-351.3) | held note; pickup in last beat |
| 22 | 22 (10) | IV | p19 S11 | 328 | no | 5.35s | good | 14.0b | 573.0 | IV:299 (2.05s, sc=296.1) | whole rest (~5.3s, 14.0b) |

## Per-Page Scales (`v9` Auto & Manual)
- **Auto `v9` (23 pages):** Every page `p.1`–`p.23` renders at **100.0%** (`min_scale = 100.0%`; line counts `7, 7, 5, 11, 12, 10, 10, 5, 12, 11, 8, 10, 8, 11, 10, 11, 10, 11, 11, 11, 11, 10, 11`; shortest pages `p.3` and `p.8` with `5` lines).
- **Manual `v9` (`--turns "51,78,132,185,236,289,335"`, 23 pages):** Every page `p.1`–`p.23` renders at **100.0%** (`min_scale = 100.0%`; line counts `8, 7, 10, 8, 12, 10, 11, 5, 12, 11, 8, 10, 8, 11, 10, 11, 10, 11, 11, 11, 11, 10, 11`; Mvt I cuts `50, 77, 131, 184, 235, 288, 334, 373`).

## Verification & Privacy
- **Full test suite:** `pytest -c pyproject.toml -p no:cacheprovider -v tests` (`PAGE_TURNER_PRIVATE_DIR=z:\AI\Gemini\Page-Turner\resources`) — **73 passed, 0 failed, 0 skipped**.
- **Privacy:** Zero `.pdf`, `.png`, `.pageturner.json`, `.fixes.txt`, or `out/` files are committed or tracked in git.
