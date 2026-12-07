# Page Turner

Page Turner takes a clean printed string part (PDF) and makes a new PDF paginated for an iPad in
portrait, one page per flip, with each page turn placed at a musically good spot (after a rest, a
held note, or the end of a movement). It keeps the original engraving: it cuts the page images at
barlines and rearranges them, and never re-engraves. The app logic is rule-based image processing
with no AI. AI tools are used only to build, review, and improve the code.

## Status (Dec 7 2026)
- Spec v0.1 written (`SPEC.md`).
- Prototype (outside this repo) found the staff lines and barlines on the Brahms Op. 25 violin part,
  chose a turn plan, and made a mock iPad PDF. Jasper approved the plan: 19 music pages became
  20 iPad pages with 19 turns. The approved turns are in
  `tests/reference/brahms_op25_expected_turns.json`.
- Build 1 brief for Gemini: `HANDOFF-01-gemini.md`. No app code in the repo yet.

## Workflow (three AIs)
1. **Engineering lead (us):** writes and maintains the spec, build briefs, and `DECISIONS.md`.
2. **Gemini:** does the first build from a brief. Jasper pastes the brief into Gemini and attaches
   the files the brief lists.
3. **Claude:** reviews Gemini's code and output against the brief and acceptance tests.
4. **Grok:** fixes the review findings and finishes the build.
Jasper approves musical choices (turn quality) and answers open questions.

## Privacy rule
Copyrighted music (PDFs, scans, page images, crops) is never committed to this repo. Test parts live
in a private local folder outside the repo. Point the code at it with a path argument or the
environment variable `PAGE_TURNER_PRIVATE_DIR`. The repo holds only code, docs, and fact-only
reference data (bar numbers, page/system positions).

## Files
- `SPEC.md`: build spec v0.1
- `DECISIONS.md`: dated decisions log
- `HANDOFF-01-gemini.md`: build 1 brief for Gemini
- `tests/reference/brahms_op25_expected_turns.json`: the 19 approved Brahms turns
