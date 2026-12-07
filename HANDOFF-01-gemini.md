# Handoff 01: Gemini build 1 via Antigravity Remote Agents (Page Turner)

You are building **Page Turner**, a rule-based (non-AI) tool that re-paginates a printed violin
part for an iPad. You work in a Google Antigravity remote project. The GitHub repo
`jasperlwood/page-turner` is cloned into your workspace, and the private Brahms PDF is uploaded
separately. Read `AGENTS.md`, `SPEC.md` and this brief before you start.

## Where things are
- **Repo (read and write):** the clone of `jasperlwood/page-turner` in your workspace.
  - `SPEC.md`: full build spec (v0.1).
  - `tests/reference/brahms_op25_expected_turns.json`: the 19 approved Brahms turns (facts only).
  - `DECISIONS.md`: decisions log.
- **Private input (read only):** the Brahms violin part PDF, at
  `$PAGE_TURNER_PRIVATE_DIR/<file>.pdf`. `PAGE_TURNER_PRIVATE_DIR` defaults to
  `/home/antigravity/upload` when it is not set. The file is named `upload2.pdf` in our notes:
  20 PDF pages, page 1 = title page, pages 2-20 = music, 4 movements. Each page is a 72 dpi scan
  image (1850x2441 px). If there is more than one PDF in that folder, use the Brahms one (PDF
  title "0197_1 Violine", 20 pages) and say which file you used.
- If the private PDF is missing, do everything that does not need it (code, synthetic tests),
  and say so in the PR.

## Privacy (hard rule)
- Never commit the Brahms PDF, any other copyrighted music, or any rendered page image, crop or
  output PDF. Not to the branch, not in the PR, not as an attachment.
- Write all generated output PDFs and images to the gitignored `out/` folder (make a subfolder per
  run, e.g. `out/brahms/`). Check with `git status` that nothing under `out/` is staged.
- The Brahms run report is text and numbers only (bar numbers, page/system positions, scales),
  so it can go in the PR description and be committed as `docs/build-1-brahms-report.md`.

## Git and delivery
1. Create the branch `build-1` from `main`.
2. Work on `build-1` in small commits.
3. Push `build-1` and open a pull request **to `main`**. Never push to `main` directly.
4. The PR description must contain:
   - the **Brahms run report**: turn list (output page, original page/system, cut-after bar,
     mid-line yes/no, reason), bar-count check per movement (original vs output), scale per output
     page;
   - a results table for acceptance tests 1-14 (pass/fail, notes);
   - **known issues** and anything you were unsure about;
   - install and run commands.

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
pageturner INPUT.pdf --out-dir out/brahms [--dpi auto] [--min-scale 0.90]
```
It writes `out/brahms/<name>_ipad.pdf` and `out/brahms/<name>_report.json` (+ `.md`).
If `INPUT.pdf` is omitted, look in `$PAGE_TURNER_PRIVATE_DIR` (default `/home/antigravity/upload`).

Build 1 does not need: a web UI, handwritten parts, messy scans, full scores, viola/cello tuning.

## Defaults for build 1 (Jasper has not confirmed yet)
- **Resolution:** use the current **72 dpi** scan as is. Do not upscale it. Design the pipeline so
  a 300-400 dpi rescan drops in later with no code change:
  - read the page's native resolution from the PDF;
  - express every size threshold (line thickness, staff spacing, gap sizes, alignment tolerance)
    in staff-space units or as a fraction of the page, never as fixed pixels;
  - keep an optional `--dpi` override for rendering.
- **Bar numbers:** use the corrected values in the expected-turns JSON: turn 15 after bar 180,
  turn 16 after Rondo bar 57, final bar 421. They are flagged `awaiting_jasper_confirmation`.
  List them in the PR as awaiting confirmation.

## Suggested stack
- Python 3.11+
- PyMuPDF (`pymupdf`) for PDF reading, rendering and writing output PDFs.
- OpenCV and numpy for image processing (morphology for staff lines and barlines, template/shape
  matching for rests and clefs). scipy is fine.
- pytest for tests.
- **No machine learning, no neural networks, no OMR engine, no LLM calls in the app.**

## Suggested repo layout
```
page-turner/
  AGENTS.md
  SPEC.md
  README.md
  DECISIONS.md
  HANDOFF-01-gemini.md
  pyproject.toml
  src/pageturner/
    __init__.py
    cli.py          # argument parsing, orchestration
    render.py       # step 1a: PDF -> page images, native dpi
    staffs.py       # step 1b: staff lines, systems, title page
    barlines.py     # step 2: barlines, printed bar numbers, movements
    symbols.py      # step 3: rests, multi-bar rests, holds, fermatas, clef/key/time changes
    turns.py        # step 4: candidate scoring, page-fit planning
    layout.py       # step 5: cutting, continuation clef+key, placement
    barnumbers.py   # step 6a: add missing bar numbers
    check.py        # step 6b: bar-count check (fail loudly)
    report.py       # step 6c: report JSON + Markdown
  tests/
    reference/brahms_op25_expected_turns.json
    synthetic/      # generated test parts (see acceptance test 12)
    test_*.py
  docs/             # build-1-brahms-report.md (text only)
  out/              # gitignored: generated PDFs and images
```

## Coding rules
- Deterministic: same input gives the same output. No randomness, no network, no AI.
- Keep detection, planning and rendering separate so each can be tested alone.
- Put tunable values (dpi, min scale, gap sizes, scoring weights) in one config place with defaults.
- Every detected item (system, barline, rest, bar number) carries its page and coordinates so the
  report and tests can check it.
- Never hard-code the Brahms turn list into the app. The expected-turns JSON is for tests only.
- Plain, readable code with short docstrings. Type hints welcome.
- Record any deviation from the spec in `DECISIONS.md` with the date and reason.

## Do NOT
- Do not re-engrave or re-typeset the music, and do not convert to MusicXML to rebuild it.
- Do not put AI/ML in the app logic.
- Do not stretch lines horizontally or reflow following lines after a half line.
- Do not shrink below 90% of the original staff size.
- Do not silently continue when the bar count does not match: fail with a clear error.
- Do not commit copyrighted music, scans, rendered pages, crops or output PDFs.

## Acceptance tests (build 1)
Reference: Brahms Op. 25 violin part, and `tests/reference/brahms_op25_expected_turns.json`.
Original PDF page numbers are used below (p1 = title, p2-p20 = music). Output pages are numbered
1-20, with output page 1 = title + start of movement I.

1. **Runs end to end:** one CLI command turns the Brahms PDF (read from
   `$PAGE_TURNER_PRIVATE_DIR`, default `/home/antigravity/upload`) into an output PDF and a report
   in `out/`, exit code 0.
2. **Output page count = 20**, with 19 turns.
3. **Bar count per movement** in the output equals the original, exactly. Movement IV ends at bar
   421 (awaiting confirmation). On mismatch the tool exits non-zero with a message naming the
   movement and both counts.
4. **Every turn is on a barline** (exception allowed by spec: a clear rest inside a long bar; none
   needed for Brahms).
5. **Approved turn locations:** for each of the 19 approved turns, the output has a turn at the
   same cut. Tolerance: same original page and system, and the same barline: cut after the same
   bar (multi-bar rests count as their printed number of bars). Mid-line flag must match. Use the
   corrected `cut_after_bar` for turns 15 (180) and 16 (Rondo 57). Report how many of 19 match.
   Target: 19/19; anything less must be listed with the reason.
6. **Mid-line continuation:** output pages that start with the continuation of a mid-line cut
   (after turns 2, 4, 14) begin with the clef in force at the cut plus the key signature, on
   continuous staff lines.
7. **Every output line starts with a bar number** (printed or added, in the original's style and
   position).
8. **Staff x alignment:** on every output page, the staff start x of each line (including half and
   continuation lines) is within **3 px at 300 dpi** (0.01 inch, scaled to the render dpi, so
   about 0.7 px at 72 dpi) of the others on that page. Report the tolerance in px at the dpi used.
9. **Staff size >= 90%** of the original on every output page. Report the scale per page. The
   approved plan's tightest pages: output p11 at 91%, p16 at 93%, p17 at 95%, p4 at 96%.
10. **Half lines:** a half line keeps its original length (no stretching) and following lines are
    not reflowed.
11. **Loud failure:** a test feeds a case with a deliberately wrong bar count (e.g. a synthetic part
    with one bar removed from the output side) and checks the tool fails with a clear error.
12. **Synthetic tests, including resolution:** make 2-3 small engraved parts with MuseScore from
    public-domain or self-written music (OpenScore files are fine), export to PDF. The engraving
    file gives the true barlines, bar numbers and rests, so tests can check detection and bar
    counts automatically. Render at least one synthetic part at 72 dpi and at 300 dpi and check
    that detection, turns and bar counts agree. Optionally overlay fake pencil strokes.
    `.pdf` and image files are gitignored, so commit the synthetic sources in a text format
    (e.g. uncompressed MuseScore `.mscx`) plus the expected bar data as JSON, and generate the PDFs
    at test time. Use only public-domain or self-written music.
13. **Report:** lists each turn (output page, original page/system, cut-after bar, mid-line yes/no,
    reason), the scale per output page, the bar count per movement (original vs output), and
    flagged markings that cross a cut. The same text goes in the PR description.
14. **Determinism and privacy:** running twice on the same input gives identical reports. After the
    run, `git status` shows no PDF or image files staged or untracked outside gitignored folders.

## Open items for Jasper (defaults in use)
- Resolution: 72 dpi scan used as is (default). Awaiting his view.
- Bar numbers: turn 15 after b180, turn 16 after Rondo b57, end b421 (defaults). Awaiting confirmation.
