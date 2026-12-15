# Page Turner

Page Turner takes a clean printed string part (PDF) and makes a new PDF paginated for an iPad in
portrait, one page per flip, with each page turn placed at a musically good spot (after a rest, a
held note, or the end of a movement). It keeps the original engraving: it cuts the page images at
barlines and rearranges them, and never re-engraves. The app logic is rule-based image processing
with no AI. AI tools are used only to build, review, and improve the code.

## How to run
From the repository root, run Page Turner on a single PDF in auto mode:

- **Windows (PowerShell, using the repo `.venv` directly):**
  ```powershell
  .venv\Scripts\python.exe -m pageturner.cli "C:\path\to\part.pdf" --out-dir out\my_part
  ```
- **Or with the virtualenv activated (macOS / Linux / Windows):**
  ```bash
  pageturner "/path/to/part.pdf" --out-dir out/my_part
  ```
  (First-time setup inside a fresh virtualenv: `pip install -e .`)

This writes the repaginated iPad PDF (`<name>_ipad.pdf`), turn report (`<name>_report.md` / `.json`),
and analysis cache (`<name>.pageturner.json`) into the `--out-dir` folder.

Optional flags:
- `--fixes path\to\part.fixes.txt` (or place `<name>.fixes.txt` next to the PDF or output) to force/block turns or override tempos.
  A fixes file can also set a meter the reader could not read: `time I 4/4` (movement number or Roman numeral; `C`, `C|` or `n/d`). Every guess the reader makes is listed under "Reading Notes & Guesses" in the report, with the fixes line that would correct it.
- `--turns "51,78,132"` for manual page-start bar numbers.

## Status (Dec 7 2026)
- Spec v0.1 written (`SPEC.md`).
- Prototype (outside this repo) found the staff lines and barlines on the Brahms Op. 25 violin part,
  chose a turn plan, and made a mock iPad PDF. Jasper approved the plan: 19 music pages became
  20 iPad pages with 19 turns. The approved turns are in
  `tests/reference/brahms_op25_expected_turns.json`.
- Build 1 brief for Gemini (Antigravity): `HANDOFF-01-gemini.md`. Agent rules: `AGENTS.md`. No app code in the repo yet.

## Workflow (three AIs)
1. **Engineering lead (us):** writes and maintains the spec, build briefs, and `DECISIONS.md`.
2. **Gemini, via Google Antigravity Remote Agents:** does the first build from a brief. The
   Antigravity project has the repo attached and the private Brahms PDF in `/home/antigravity/upload`.
   The agent works on branch `build-1` and opens a PR to `main`.
3. **Claude:** reviews Gemini's code and output against the brief and acceptance tests.
4. **Grok:** fixes the review findings and finishes the build.
Jasper approves musical choices (turn quality) and answers open questions.

## Privacy rule
Copyrighted music (PDFs, scans, page images, crops) is never committed to this repo. Test parts live
in a private folder outside the repo (in Antigravity: `/home/antigravity/upload`). Point the code
at it with a path argument or the environment variable `PAGE_TURNER_PRIVATE_DIR` (default
`/home/antigravity/upload`). Generated output goes to the gitignored `out/` folder. The repo holds
only code, docs, and fact-only reference data (bar numbers, page/system positions).

## Files
- `SPEC.md`: build spec v0.1
- `DECISIONS.md`: dated decisions log
- `AGENTS.md`: rules agents read automatically
- `HANDOFF-01-gemini.md`: build 1 brief for Gemini (Antigravity)
- `tests/reference/brahms_op25_expected_turns.json`: the 19 approved Brahms turns
- `tests/reference/{sonata2,chaconne,fratres,borodin}_expected.json`: locked reference for the other private test parts (bars per movement, multi-bar rests, turns); checked by `tests/test_private_parts_reference.py`. All private parts can share one folder: tests find each PDF by name in `PAGE_TURNER_PRIVATE_DIR` and skip a part that is missing.
- `tests/synthetic/`: 3 original, self-written CC0-licensed `.mscx` test parts + ground-truth `.json` + `engraver.py` (`part1_rests_and_turns.mscx`, `part2_midline_and_clefs.mscx`, `part3_two_movements.mscx` — all self-written specifically for Page Turner testing; see `tests/synthetic/README.md`)
