# Page Turner: Build Spec (v0.1, Dec 7 2026)

Owner: Jasper Wood (professional violinist, UBC). First build: Gemini. Review: Claude. Later: Grok.

## Goal
A non-AI, rule-based app that takes a clean printed string part (PDF) and produces a new PDF
paginated for a tablet (iPad portrait, one page per flip) with page turns placed at musically
good spots. It keeps the original engraving (image cut-and-rearrange, never re-engraving).
Output is a normal PDF for any reader app (forScore, etc.). AI is not part of the app; it is
used only to review output and improve the code.

## Scope v1
- Clean, professionally engraved parts (e.g. Henle), with or without performer pencil/ink markings.
- Violin first; design for viola and cello (clef changes) too.
- Out of scope for now: handwritten parts, messy scans, full scores, re-engraving/MusicXML editing.

## Input / output
- Input: PDF (scanned or digital), 300-400 dpi render. Page 1 may be a title page.
- Output: PDF, same page proportions as original, single portrait pages, at least 300 dpi.
- Also output a report: list of turns (orig page/line/bar, reason) and the bar-count check.

## Pipeline (all deterministic image processing)
1. Render pages; detect staff lines and group them into lines (systems).
2. Detect barlines (vertical lines spanning a staff) and printed bar numbers.
3. Detect rests (whole/half/quarter, multi-bar rests) and held notes (whole/tied notes,
   fermatas) by template/shape matching. Also detect clef, key signature and time changes.
4. Score every barline as a turn candidate (see rules) and choose turns so each output page fits.
5. Cut the images at chosen barlines and rearrange them onto output pages.
6. Add bar numbers, check the bar count, and write the PDF and report.

## Turn rules
- Turn only at a barline. Exception: a clear rest inside a long bar (e.g. half rest in 4/4).
- Score high: after a multi-bar rest, whole rest, or held note/fermata; end of a movement.
- Score zero: inside running 8ths/16ths; inside a repeat block if avoidable.
- Mid-line turns ARE allowed (main advantage over forScore, which only breaks at line ends).
- Keep the original's own good turns when they fit; replace bad ones.
- A short page is fine if it means turning at a rest instead of mid-run.

## Layout rules
- Fit: tighten the space between lines first, then shrink, with a floor of 90% of the original staff size.
  If a line still doesn't fit, move the whole line to the next page.
- Half lines stay half lines: no reflow of following lines, and no horizontal stretching.
- Each half line's staff starts at exactly the same x as the normal lines' staff start,
  with staff lines registered vertically.
- Continuation lines get the clef in force at the cut (not necessarily the line's opening clef)
  plus key signature, placed tight to the first bar with normal engraved spacing,
  with continuous staff lines.
- Remove stray ink from neighbouring lines in every crop.

## Bar numbers and safety check (required)
- Every output line starts with a bar number, in the original's style and position. Add any that are missing.
- Count bars per movement in the original and in the output; they must match exactly
  (by printed bar numbers; account for repeats and multi-bar rests). Fail loudly on mismatch.

## Markings
- A marking belongs to the bar it sits over and moves with that bar.
- Flag (don't fix) any marking that crosses a cut line, e.g. a slur into the rest.
- Turning at rests should make crossings rare.

## Testing
- Reference test: Brahms Piano Quartet Op. 25, violin part (Henle). 19 music pages became 20 iPad pages with 19 turns.
  Jasper approved the turn choices. Reference output and turn table from the prototype are available.
- Synthetic tests: generate engraved parts from MuseScore/OpenScore files (known
  barlines/rests), optionally overlay fake pencil markings, and check detection and bar counts automatically.
- Copyrighted test parts stay private (not committed to a public repo).
- The Brahms reference PDF we have is a low-resolution scan: 72 dpi, 1850x2441 px per page.

## Later (not v1)
- Simple web app: upload PDF, see proposed turns, drag to adjust, download PDF (works in iPad Safari).
- Viola/cello tuning, half-page-turn hints, marking-layer separation for annotated PDFs.
