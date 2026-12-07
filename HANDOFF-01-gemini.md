# Handoff 01: Gemini build 1 (Page Turner)

You are building **Page Turner**, a rule-based (non-AI) tool that re-paginates a printed violin
part for an iPad. Read this whole brief before you start.

## Files to attach (Jasper uploads these with this brief)
1. `SPEC.md`: the full build spec (v0.1).
2. This brief: `HANDOFF-01-gemini.md`.
3. `tests/reference/brahms_op25_expected_turns.json`: the 19 approved Brahms turns (facts only).
4. The Brahms PDF (private; Jasper uploads it to Gemini only, it is never committed). In the notes
   it is called `upload2.pdf`: 20 PDF pages, page 1 = title page, pages 2-20 = music, 4 movements.

You cannot see any other project files. Everything you need is in these four.

## What the app does
Input: a clean, professionally engraved string part (PDF). Output: a new PDF paginated for iPad
portrait (one page per flip), with page turns at musically good spots (after rests, held notes,
movement ends), plus a report. The original engraving is kept: the app cuts the page images at
barlines and rearranges the pieces. It never re-engraves.

## Scope for build 1
A **Python command-line tool** that runs the deterministic pipeline steps 1-6 from the spec:

1. Render pages; detect staff lines and group them into systems (lines). Detect title pages.
2. Detect barlines (vertical lines across a staff) and printed bar numbers. Track movement
   boundaries (bar numbers restart at 1).
3. Detect rests (whole/half/quarter, multi-bar rests with their printed count), held notes
   (whole/tied notes, fermatas), and clef, key-signature and time-signature changes.
4. Score every barline as a turn candidate with the spec's turn rules, then choose the turns so
   each output page fits (tighten line gaps first, then shrink, floor 90%). Mid-line cuts allowed.
5. Cut the images at the chosen barlines and place them on output pages with the layout rules:
   half lines stay half lines, same staff-start x, continuation lines get the clef in force at the
   cut plus key signature, stray ink from neighbouring lines removed.
6. Add missing bar numbers at the start of output lines, check the bar count per movement, write
   the output PDF and the report.

CLI sketch:
```
pageturner INPUT.pdf --out OUTPUT.pdf --report REPORT.json [--dpi 300] [--min-scale 0.90]
```
Private test files can also be found via the `PAGE_TURNER_PRIVATE_DIR` environment variable.

Build 1 does not need: a web UI, handwritten parts, messy scans, full scores, viola/cello tuning.

## Suggested stack
- Python 3.11+
- PyMuPDF (`pymupdf`) for PDF rendering and writing output PDFs (keeps vector/raster quality).
- OpenCV and numpy for image processing (morphology for staff lines and barlines, template/shape
  matching for rests and clefs). scipy is fine.
- pytest for tests.
- **No machine learning, no neural networks, no OMR engine, no LLM calls in the app.**

## Suggested repo layout
```
page-turner/
  SPEC.md
  README.md
  DECISIONS.md
  HANDOFF-01-gemini.md
  pyproject.toml
  src/pageturner/
    __init__.py
    cli.py          # argument parsing, orchestration
    render.py       # step 1a: PDF -> page images
    staffs.py       # step 1b: staff lines, systems, title page
    barlines.py     # step 2: barlines, printed bar numbers, movements
    symbols.py      # step 3: rests, multi-bar rests, holds, fermatas, clef/key/time changes
    turns.py        # step 4: candidate scoring, page-fit planning
    layout.py       # step 5: cutting, continuation clef+key, placement
    barnumbers.py   # step 6a: add missing bar numbers
    check.py        # step 6b: bar-count check (fail loudly)
    report.py       # step 6c: report JSON (+ optional Markdown)
  tests/
    reference/brahms_op25_expected_turns.json
    synthetic/      # generated test parts (see acceptance test 12)
    test_*.py
```

## Coding rules
- Deterministic: same input gives the same output. No randomness, no network, no AI.
- Keep detection, planning and rendering separate so each can be tested alone.
- Put tunable values (dpi, min scale, gap sizes, scoring weights) in one config place with defaults.
- Every detected item (system, barline, rest, bar number) carries its page and pixel coordinates so
  the report and tests can check it.
- Never hard-code the Brahms turn list into the app. The expected-turns JSON is for tests only.
- Plain, readable code with short docstrings. Type hints welcome.
- Do not commit PDFs, images, or scans of music. Respect `.gitignore`.

## Do NOT
- Do not re-engrave or re-typeset the music, and do not convert to MusicXML to rebuild it.
- Do not put AI/ML in the app logic.
- Do not stretch lines horizontally or reflow following lines after a half line.
- Do not shrink below 90% of the original staff size.
- Do not silently continue when the bar count does not match: fail with a clear error.
- Do not add copyrighted music to the repo or to any output you send back except the Brahms run
  report (numbers and text only; the output PDF goes to Jasper privately).

## Acceptance tests (build 1)
Reference: Brahms Op. 25 violin part, and `tests/reference/brahms_op25_expected_turns.json`.
Original PDF page numbers are used below (p1 = title, p2-p20 = music). Output pages are numbered
1-20, with output page 1 = title + start of movement I.

1. **Runs end to end:** one CLI command turns the Brahms PDF into an output PDF and a report, exit code 0.
2. **Output page count = 20**, with 19 turns.
3. **Bar count per movement** in the output equals the original, exactly. On mismatch the tool exits
   non-zero with a message naming the movement and both counts.
4. **Every turn is on a barline** (exception allowed by spec: a clear rest inside a long bar; none
   needed for Brahms).
5. **Approved turn locations:** for each of the 19 approved turns, the output has a turn at the
   same cut. Tolerance: same original page and system, and the same barline: cut after the same
   bar (multi-bar rests count as their printed number of bars). Mid-line flag must match. Turns 15
   and 16 have corrected bar numbers in the JSON (`cut_after_bar`); use those. Report how many of
   19 match. Target: 19/19; anything less must be listed with the reason.
6. **Mid-line continuation:** output pages that start with the continuation of a mid-line cut
   (after turns 2, 4, 14) begin with the clef in force at the cut plus the key signature, on
   continuous staff lines.
7. **Every output line starts with a bar number** (printed or added, in the original's style and
   position).
8. **Staff x alignment:** on every output page, the staff start x of each line (including half and
   continuation lines) is within **3 px at 300 dpi** (scale proportionally for other dpi) of the
   others on that page.
9. **Staff size >= 90%** of the original on every output page. Report the scale per page. The
   approved plan's tightest pages: output p11 at 91%, p16 at 93%, p17 at 95%, p4 at 96%.
10. **Half lines:** a half line keeps its original length (no stretching) and following lines are
    not reflowed.
11. **Loud failure:** a test feeds a case with a deliberately wrong bar count (e.g. a synthetic part
    with one bar removed from the output side) and checks the tool fails with a clear error.
12. **Synthetic tests:** make 2-3 small engraved parts with MuseScore from public-domain or
    self-written music (OpenScore files are fine), export to PDF. The engraving file gives the true
    barlines, bar numbers and rests, so tests can check detection and bar counts automatically.
    Optionally overlay fake pencil strokes to test robustness. These files may be committed only if
    they are not copyrighted.
13. **Report:** lists each turn (output page, original page/system, cut-after bar, mid-line yes/no,
    reason), the scale per output page, the bar count per movement (original vs output), and
    flagged markings that cross a cut.
14. **Determinism:** running twice on the same input gives identical reports.

Pixel checks (tests 6-8) are measured on the output rendered at a known dpi; state the dpi used.

## What to hand back
1. The code: a zip of the repo, or a repo link (private).
2. The report from the Brahms run (JSON or Markdown; text only).
3. A short results table: each acceptance test 1-14, pass/fail, and notes.
4. Known issues and anything you were unsure about.
5. How to install and run it (commands).

## Open questions (Jasper to answer)
- Our Brahms PDF is a 72 dpi scan. The spec asks for 300-400 dpi rendering and output of at least
  300 dpi. Upscaling a 72 dpi scan does not add detail. Use the scan as it is for build 1, or can
  Jasper provide a higher-resolution scan?
