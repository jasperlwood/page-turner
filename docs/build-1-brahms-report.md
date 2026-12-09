# Build-1 Run Report — Independent Review Fixes (`build-1`)

**Branch:** `build-1`  
**Reference Score Tested:** `brahms_op25_violin.pdf` (20 PDF pages: cover page 1 omitted, 19 music pages, 215 systems across 4 movements)  
**Detected Movement Opening Time Signatures:** `I: C (4.0b)`, `II: 9/8 (3.0b)`, `III: 3/4 (3.0b)`, `IV: 2/4 (2.0b)`  
*Note: Only `brahms_op25_violin.pdf` exists under `Page-Turner/resources/`; no separate second PDF exists on disk in the workspace.*

## Summary (`aebbc4f` Baseline vs Prior `047abed` `v7` vs Fixed `v8`)
| Metric | `aebbc4f` (`v6`) | `047abed` (`v7` Before) | Fixed Auto (`v8` After) | Fixed Manual (`v8`: `--turns "51,78,132,185,236,289,335"`) |
|---|---:|---:|---:|---:|
| Output pages | 23 | 22 | **23** | 23 |
| Turns | 22 | 21 | **22** | 22 |
| Shortest page (lines) | 4 | 4 (`p.7`) | **5** (`p.3`, `p.8`) | 5 (`p.8`) |
| Minimum staff scale | 100.0% | 91.2% (`p.15`) | **100.0%** (all 23p @ 100%) | **100.0%** (all 23p @ 100%) |
| Approved turns matched (`brahms_op25_expected_turns.json`) | 10 p/s, 9 cut | — | **12 p/s, 9 cut, 11 mid-line** | N/A (manual I) |
| Needs-decision / hard turns | 1 (`III:102`) | 0 (due to false cues) | **3** (`III:49`, `III:101`, `IV:253`) | 5 (`I:184`, `I:235`, `III:49`, `III:101`, `IV:253`) |
| Uncached run time | ~40s | >85s | **56.35s** | ~58s (or cached reuse) |
| Independent barline check (`215` systems) | N/A | N/A | **215 / 215 PASS** | **215 / 215 PASS** |
| Lines pixel-exact / 4-edge clipping-free | 226 / 226 | 220 / 220 (padded edges) | **221 / 221 PASS** | **225 / 225 PASS** |
| Movement bar continuity | 373 / 321 / 235 / 422 | 373 / 321 / 235 / 422 | **373 / 321 / 235 / 422 PASS** | **373 / 321 / 235 / 422 PASS** |
| Max `staff_x0` deviation | 0.0 px | 0.0 px | **0.0 px** (<= 0.72 px tol) | **0.0 px** (<= 0.72 px tol) |

## Review Fixes Implemented (General Rules Only)
1. **Strict cue detection (`symbols.py`):** Removed loose cue/shifted-rest/accent heuristics that falsely tagged played half notes, trills, chords, and dotted/accidental bars as rests; re-enabled cue detection only with zero hollow/normal noteheads/tall stems, clearly small cue ovals (`<= 0.68 * med_nh_h`), and a confirming whole rest or instrument label (`Vla.`, `Vc.`, etc.).
2. **Unbroken note-to-note silence (`symbols.py`, `turns.py`):** Measures contiguous silence in real beats strictly from the last played note before the barline to the first played note after it; bars with played notes never count as silent bars, and rests after a note in the next bar are never counted.
3. **Real time-signature reading (`symbols.py`, `barlines.py`, `cli.py`):** Reads opening and mid-movement time signatures (`C`, `C|`, `2/4`, `3/4`, `6/8`, `9/8`, `12/8`, etc.) and converts quarter-note/rest lengths cleanly; missing movement time signatures raise `TimeSignatureError` (CLI exit code `7`).
4. **Convex short-page DP penalties (`config.py`, `turns.py`):** `penalty_short_page_7..4_lines = -18 / -48 / -115 / -260` plus `penalty_sub4_page = -1200` and `score_full_bar_rest_bonus = +45.0` prevent single rest turns from creating near-empty extra pages.
5. **Restored strict Brahms test (`tests/test_brahms_reference.py`):** Enforces `22 <= output_pages <= 24`, `matched_page_sys >= 10`, `matched_cut_bar >= 9`, `matched_mid_line >= 9`, independent PDF image-count check (`>= 5` lines per page), and verified movement time signatures `["C", "9/8", "3/4", "2/4"]`.
6. **Independent barline counter (`check.py`):** Second morphological-decomposition counter across `page.gray` checks all systems independently of `barlines.py`.
7. **Real 4-edge & wrong-staff integrity checks (`integrity.py`, `layout.py`):** Checks all 4 real cut edges of `emb_music` (never outer padding) and independently verifies pixel connectivity against `orig_page.gray` regardless of `owner_map`.
8. **Code + config cache invalidation (`cache.py`, `cli.py`):** `CACHE_SCHEMA_VERSION = 5` embeds `code_version`, `code_fingerprint` (`pageturner/*.py` SHA-256), and `config_sha256`.

## Brahms Auto Chosen Turns: Before (`047abed` `v7`) vs After (`v8`)
**Before (`v7`, 22 pages / 21 turns):**
`I:49, I:99, I:176, I:232, I:290, I:341, I:373 | II:63, II:116, II:176, II:225, II:259, II:321 | III:62, III:121, III:180, III:235 | IV:95, IV:191, IV:262, IV:328`

**After (`v8`, 23 pages / 22 turns, all 100.0% scale):**
| Turn | Out p. | Mvt | Orig | Cut After Bar | Mid-Line | Rest (Real Beats) | Score | Runner-Up | Reason |
|---:|---:|---|---|---:|---|---:|---:|---|---|
| 1 | 1 | I | p2 S7 | 45 | no | 4.0b | 405 | I:50 (2.0b, sc=144) | whole rest |
| 2 | 2 | I | p3 S3 | 78 | no | 6.0b | 500 | I:77 (6.0b, sc=389) | whole rest; section end / key change |
| 3 | 3 | I | p3 S8 | 101 | yes | 7.0b | 464 | I:99 (0.0b, sc=-6) | 7.0-beat rest (1.0 end + 6.0 start) |
| 4 | 4 | I | p4 S6 | 183 | no | 3.0b | 360 | I:176 (13.0b, sc=560) | whole rest (3.0b); section end / key change |
| 5 | 5 | I | p5 S8 | 236 | yes | 2.0b | 284 | I:217 (0.0b, sc=-149) | whole rest (2.0b); section end / key change |
| 6 | 6 | I | p6 S7 | 290 | no | 5.0b | 405 | I:279 (3.0b, sc=249) | 5.0-beat rest (5.0 end + 0.0 start) |
| 7 | 7 | I | p7 S6 | 334 | no | 2.5b | 330 | I:335 (2.5b, sc=239) | whole rest (2.5b); section end / key change |
| 8 | 8 | I | p7 S11 | 373 | no | 0.0b | 380 | I:361 (2.0b, sc=144) | end of movement |
| 9 | 9 | II | p8 S12 | 63 | no | 3.7b | 514 | II:66 (3.7b, sc=389) | whole rest; section end / key change |
| 10 | 10 | II | p9 S11 | 126 | no | 12.0b | 560 | II:134 (9.7b, sc=589) | 4-bar rest |
| 11 | 11 | II | p10 S7 | 176 | no | 12.7b | 560 | II:192 (3.0b, sc=360) | 4-bar rest |
| 12 | 12 | II | p11 S5 | 225 | yes | 3.0b | 249 | II:220 (0.7b, sc=37) | whole rest (3.0b) |
| 13 | 13 | II | p11 S12 | 259 | no | 3.7b | 419 | II:254 (3.7b, sc=389) | whole rest |
| 14 | 14 | II | p12 S11 | 321 | no | 0.0b | 380 | II:308 (1.3b, sc=90) | end of movement |
| 15 | 15 | III | p13 S8 | 49 | no | 0.0b | -149 | III:46 (0.0b, sc=-162) | held note; pickup in last beat |
| 16 | 16 | III | p14 S9 | 101 | no | 0.0b | -337 | III:77 (1.0b, sc=55) | section end / key change; pickup in last beat |
| 17 | 17 | III | p15 S8 | 149 | yes | 18.0b | 615 | III:150 (18.0b, sc=615) | 18.0-beat rest (15.0 end + 3.0 start) |
| 18 | 18 | III | p16 S7 | 235 | no | 0.0b | 380 | III:220 (6.0b, sc=389) | end of movement |
| 19 | 19 | IV | p17 S5 | 95 | yes | 2.0b | 164 | IV:99 (2.0b, sc=180) | 2.0-beat rest (1.0 end + 1.0 start); held note |
| 20 | 20 | IV | p18 S2 | 191 | no | 2.0b | 205 | IV:193 (3.0b, sc=249) | whole rest (2.0b) |
| 21 | 21 | IV | p19 S1 | 253 | yes | 1.0b | -6 | IV:255 (0.0b, sc=-165) | 1.0-beat partial rest (1.0 end + 0.0 start) |
| 22 | 22 | IV | p19 S11 | 328 | no | 14.0b | 574 | IV:299 (6.0b, sc=405) | 7-bar rest |

## Per-Page Scales (`v8` Auto & Manual)
- **Auto `v8` (23 pages):** Every page `p.1`–`p.23` renders at **100.0%** (`min_scale = 100.0%`, shortest pages `p.3` and `p.8` at 5 lines).
- **Manual `v8` (`--turns "51,78,132,185,236,289,335"`, 23 pages):** Every page `p.1`–`p.23` renders at **100.0%**; Mvt I cuts after `50, 77, 131, 184, 235, 288, 334, 373` (line counts `8, 7, 10, 8, 12, 10, 11, 5`).

## Verification & Privacy
- **Full test suite:** `pytest -p no:cacheprovider -v tests` (run with `PAGE_TURNER_PRIVATE_DIR=z:\AI\Gemini\Page-Turner\resources` after all code edits) — all 63 tests passed (0 failed, 0 skipped).
- **Privacy:** Zero `.pdf`, `.png`, `.pageturner.json`, `.fixes.txt`, or `out/` files are committed or tracked in git.
