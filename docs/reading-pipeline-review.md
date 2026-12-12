# Reading pipeline review (Dec 10 2026, before the robustness round)

Scope: staff, barline, clef, time signature, tempo, bar number and movement detection.
The turn logic is frozen (`baseline-turns-v1`) and is not part of this review.

## How a run reads a part today
1. `render.py` renders each page at its native DPI as grayscale. There is no cleanup.
2. `staffs.py` finds staff lines with a whole-page row projection: a row counts as a line only if
   at least 14% of the page width is ink and the row stands out from its neighbours. If fewer
   than 5 peaks are found, the page is called a title page and dropped.
3. `ownership.py` labels every connected ink component (gray < 232) and assigns it to a staff.
   Several steps are Python loops over all components, and the distance-transform growth loop
   can run once per component.
4. `barlines.py` finds barlines and reads the printed bar number at each system start
   (template matching on digits).
5. `symbols.py` reads clef, key and opening time signature per system, then rests, notes,
   cues, tempo words and metronome marks per bar.
6. `barlines.py` splits the part into movements, numbers the bars and checks them against the
   printed numbers.

## Main risks (most serious first)
1. **One unreadable time signature stops the whole run.** `reconcile_movements_and_bar_numbers`
   raises `TimeSignatureError` (exit 7) if a movement's opening meter is not read, even though
   the meter only changes the rest-length grading.
2. **Touching time-signature digits are never read.** After the staff lines are erased, the
   two digits stay joined across the middle line. The joined shape is about 4 staff spaces
   tall, but a digit must be 1.05-2.4 staff spaces, so it is ignored. Modern engravings
   (Finale/Sibelius) and many scans print the digits this way.
3. **Mid-line meter changes are read only after a double bar.** Parts that change meter at a
   plain barline keep the old meter.
4. **Scans: no cleanup and no work cap.** Halftone show-through and dust add 50k-160k tiny
   components per page. `compute_page_staff_ownership` has loops that grow with the square
   of the component count, so a run stalls for minutes with no warning.
5. **Scans: staff detection uses a straight row projection.** At about 0.3 degrees of tilt, a
   staff line spreads across several rows and stops reaching the 14% threshold. The page is
   then silently dropped as a "title page". Light or faded pages are dropped the same way.
6. **Metronome marks are fragile.** Touching digits (bold italic "90") are rejected as too
   wide. Only roman/bold/italic digit templates are tried. The band above the staff can cut
   off a mark printed high. An eighth-note unit is read as a dotted quarter.
7. **Tempo defaults are silent per movement.** When nothing is read, Moderato 104 is used and
   it only shows up inside the per-section table.
8. **Movement starts rest on one weak clue.** A "final" barline at the end of a page plus a
   page break is enough. A misread double bar at a page end therefore starts a new movement
   and restarts the bar count.
9. **Bar numbers are always counted, but the report doesn't say how well printed numbers
   backed the count.** A part with no printed numbers looks the same as a fully checked one.
10. **Printed-vs-counted disagreement is fatal.** A single misread bar number raises
    `BarCountMismatchError`. This is the intended safety check, so it stays, but the message
    should point at the system.

## What this round changes (general rules only)
- Movement meter not read: carry the last known meter, or use the first meter read later in
  the same movement, or 4/4. Mark it as a guess. New fixes line: `time <movement> <meter>`,
  e.g. `time I 4/4`.
- Tall joined digits: split at the middle staff line and read top and bottom separately. This
  runs only after the normal reads find nothing. Meter changes are also checked at plain
  barlines (strict mode).
- Scan cleanup for pages with heavy speckle: descreen, threshold, and remove specks smaller
  than a notehead dot. Pages tilted 0.25 degrees or more are straightened, but only if that
  finds more staff lines. Pages with music-like ink but no staves are reported, not silently
  dropped.
- Ownership: a component cap (nearby specks are grouped), and a per-page time limit with a
  warning and a one-shot nearest-staff fallback.
- Metronome: split touching digits, add bold-italic digits, a taller search band, and
  eighth-note units.
- Report: a "Reading notes and guesses" section per movement (meter source, tempo source or
  default, bar numbers printed vs counted, why the movement start was chosen) and per page
  (cleanup, straightening, time limits).
