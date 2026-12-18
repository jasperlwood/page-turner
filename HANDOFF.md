# Handoff: staff-line thickness fix (work in progress)

Branch `wip-staffline-fix`, based on build-1 at dc6fb9f. Not reviewed or approved, and not merged.
The private reference tests fail on this branch (see "What's left").

## Root cause
In several parts the staff lines are 4 px thick, and `erase_staff_lines` only cleared about 3 rows.
The leftover row was also seen as ink above or below the line, so whole stretches of line were never erased.
The sliver then joins neighbouring symbols, which caused three kinds of misreading:
- **Meters:** time signatures were read as one blob. The mid-line 4/4 at Chaconne bar 91 was missed.
- **Rests:** whole rests looked 1 px too wide and were counted as notes. This is why Chaconne bars 93–94 were missed.
- **Barlines:** barlines stayed joined to the next notehead and were rejected as stems.
  Examples: Sonata 2 p8 S3, Borodin p4 S2 and p12, and many lines in Fratres.

## Fixes made (all general rules)
1. **Staff-line eraser** (`staffs.erase_staff_lines`, now the only copy; `symbols.py` imports it):
   - It widens each line's band over neighbouring rows that are at least 60% ink, up to half its thickness + 2 px.
   - It only does this on crops at least 2.5 staff spaces wide. In a narrow crop the barline itself fills every row and would be cut.
     Without this guard, Fratres lost bars.
   - To switch the widening off, pass `fit_line_thickness=False`.
2. **Mid-line meter and tempo** (`symbols.analyze_systems_symbols`):
   - A meter read at a plain barline now counts as a section start, so a tempo mark found there is applied from that bar on.
   - At every other barline, only a metronome mark is accepted. Words are too easily confused with other text there.
3. **Higher metronome marks** (`tempo.detect_tempo_in_region`):
   - If the usual band finds nothing, the engine searches up to `METRONOME_MAX_UP_S` = 8 staff spaces for a metronome mark only, never into the line above.
   - Case: ♩=120 at Chaconne bar 80.
4. **Whole and half rests** (`symbols._analyze_measure_contents`):
   - Width is judged on the rest's body (its middle row, `_rest_body_width`), not on the staff-line row attached to it.
   - A bar with no rest glyph, no notes and an empty staff only counts as silent if `_has_ledger_stack` finds no ledger-line notes far above or below the staff.

## Verified by eye against the scores
- **Chaconne:**
  - Bar 91 now reads 4/4 at ♩=120.
  - Bars 81–82 and 91–94 are whole-bar rests. 91–94 run across the p4→p5 page break.
  - Bar count is still 173.
  - Turns changed and checked:
    - after 82: bad → good, 6 s;
    - after 92: poor → excellent, 16 beats ≈ 8 s;
    - page 5 turn: 105 → 107, still in running notes (accepted);
    - after 132: shown as 2 s instead of 4 s (correct meter).
- **Sonata 2 mvt II:** the count is 160 again, and now for the right reasons. The printed numbers settle it: 62, 65, 68, 71, 74, 80.
  - p8 S3 holds 3 bars; the old read found 1.
  - The old "bar 66" was a phantom bar after a courtesy 2/4.
  - The old two-bar rest at bar 77 was false.
- **Fratres:** the five end-of-line "bars" that comp-5 counted are gaps after a courtesy meter, not bars (p2 S7, p3 S3, p3 S6, p4 S8, p7 S8).
- **Borodin:** the new barlines at p4 S2 x 746 and p12 S4 x 669/1228 are real.
- **Brahms:** unchanged. Same bar counts and turns as comp-5 / `brahms-baseline-v2`.

## Current bar counts (run `meter-6`) and the locked references
| Part | meter-6 | reference (comp-5) | Status |
|---|---|---|---|
| Brahms | 373 / 321 / 235 / 422 | same | OK |
| Chaconne | 173 | 173 | OK |
| Sonata 2 | 235 / 160 | 235 / 160 | mvt II verified; mvt I see below |
| Borodin | 544 / 724 | 543 / 719 | reference too low; new count not verified |
| Fratres | 91 | 79 | reference wrong; 91 is not final either (no printed bar numbers) |

## What's left
1. **Line-by-line barline checks** against the scores for Sonata 2 (both movements), Borodin (no printed bar numbers; pencilled fingerings) and Fratres.
2. **Fratres p2 S7:** the barline before the 9/4 (x ≈ 1041) is still missed. The 9 and the 4 touch the barline and a tie crosses the 4, so `_has_notehead_attached` rejects it, and the meter reader can't read the digits either.
3. **Sonata 2 mvt I, p4 S4:** the multi-bar rest now reads at bar 184 (`confirmed`); the reference has it at bar 187 (`bar-numbers`). Not investigated yet.
   Sonata 2 also drops from 14 to 13 pages, and most of its turns changed. None of that is checked yet.
4. **Regression tests:** none added yet. Synthetic cases to add:
   - thick staff lines with a mid-line meter;
   - a metronome mark above the usual band;
   - whole rests 1 px wider at the line row;
   - runs of rest bars across a line or page break;
   - a barline next to a notehead on thick lines;
   - a courtesy meter at the end of a line.
5. **References:** regenerate the private references only after the counts are approved:
   `python /tmp/claude-1000/s/860627417969/scratchpad/genref.py`. This is a scratch script and may be gone; it rebuilds `tests/reference/*_expected.json` from a run.
   Then add a DECISIONS.md entry and a changelog line.

## Where things are on the server
- **Private PDFs:** `/data/AI/Gemini/Page-Turner/resources/`.
  Test folder: `/data/AI/Claude/Page-Turner/private-parts/` (symlinks to all five parts).
- **References:** `tests/reference/*_expected.json`. They lock bar counts, multi-bar rests and turns, not timings.
- **Runs:** `/data/AI/Claude/Page-Turner/runs/`:
  - `comp-5`: last committed state (dc6fb9f);
  - `meter-6`: this branch;
  - `brahms-baseline-v2`: the Brahms baseline.
- **Scripts:** `/data/AI/Claude/Page-Turner/runall.sh <label>` runs all five parts into `runs/<label>`; `ONLY=<part>` runs one.
  `cmp_brahms.sh <outdir> [baseline]` compares a Brahms run against the baseline.

## Running the suite
```
cd /data/AI/Claude/Page-Turner/repo
PAGE_TURNER_PRIVATE_DIR=/data/AI/Claude/Page-Turner/private-parts .venv/bin/python -m pytest -q
```
Last run: 63 passed, then it stopped at `test_private_part_matches_reference[sonata2]` (the multi-rest at 184 vs 187).
The Fratres and Borodin references will fail too, on bar counts.
