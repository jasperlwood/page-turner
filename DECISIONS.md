# Decisions log

Newest entries at the bottom. Each entry: date, decision, reason.

## 2026-12-07
- **Rule-based, no AI in the app.** All detection and planning is deterministic image processing
  (staff lines, barlines, rests, templates). AI is used only to review output and improve the code.
- **Cut and rearrange, never re-engrave.** The output keeps the original engraving as image crops.
  No MusicXML editing or re-typesetting.
- **iPad portrait, one page per flip.** Output is a normal PDF for any reader app (forScore etc.),
  with the same page proportions as the original.
- **90% staff-size floor.** To fit more lines: first tighten the gaps between lines, then shrink,
  down to 90% of the original staff size. If a line still doesn't fit, move the whole line to the
  next page. No horizontal stretching. Half lines stay half lines.
- **Mid-line turns are allowed.** Cutting inside a system is the main advantage over forScore. The
  continuation line gets the clef in force at the cut plus the key signature. The Brahms plan uses
  3 mid-line turns (turns 2, 4, 14).
- **Turn only at a barline**, except at a clear rest inside a long bar.
- **Bar numbers on every output line** and a bar-count check per movement. The run fails loudly on
  a mismatch.
- **Brahms Piano Quartet Op. 25, violin part (Henle) is the reference test.** Jasper approved the
  prototype plan: 19 music pages -> 20 iPad pages, 19 turns. Stored as facts in
  `tests/reference/brahms_op25_expected_turns.json`.
- **Three-AI workflow.** Gemini builds, Claude reviews, Grok finishes. The engineering lead owns
  specs, briefs, and this log.
- **Private repo; copyrighted music never committed.** Test parts stay in a private local folder
  referenced by path or `PAGE_TURNER_PRIVATE_DIR`.
- **Build 1 = Python CLI, pipeline steps 1-6**, PDF in, PDF + report out. Stack: PyMuPDF, OpenCV,
  numpy, scipy. No ML and no OMR engine in the app. (The prototype used Audiveris output for some
  layout data; build 1 should not depend on it.)
- **Spec v0.1 change:** added a note that our Brahms reference PDF is a 72 dpi scan (1850x2441 px),
  below the spec's 300-400 dpi render target. Open question for Jasper (see handoff brief).
- **Turn-table bar numbers checked against the scan:** turn 15 is after bar 180 (table: "~176"),
  turn 16 is after Rondo bar 57 (table: "~52"), final bar is 421 (table: "~422"). Recorded in the
  expected-turns JSON; waiting for Jasper to confirm.

## 2026-12-07 (update 2)
- **Gemini builds through Google Antigravity Remote Agents.** This replaces Jules (shuts down
  Dec 31, 2026) and the Gemini chat app with manual file uploads. Why: the Antigravity remote
  project attaches the GitHub repo `jasperlwood/page-turner`, keeps private uploads at
  `/home/antigravity/upload` (max 8 MiB per file), and the agent commits on a branch and opens a
  PR. It reads `AGENTS.md` at the repo root automatically. Build 1 is delivered on branch `build-1`
  with a PR to `main`.
- **Default, resolution (awaiting Jasper):** use the current 72 dpi Brahms scan as is; do not
  upscale. The pipeline must be resolution-independent so a 300-400 dpi rescan drops in later.
- **Default, bar numbers (awaiting Jasper):** use the corrected values: turn 15 after bar 180,
  turn 16 after Rondo bar 57, final bar 421. Flagged in the expected-turns JSON.
- **Added `AGENTS.md`** with the project purpose, links, and hard rules for agents.
- **Pure-Python PyMuPDF synthetic engraver fallback (Build 1):** `tests/synthetic/engraver.py` uses MuseScore CLI if already installed locally, and otherwise renders the committed `.mscx` test parts directly via PyMuPDF vector engraving (and optional rasterization at 72/300 dpi). Why: keeps synthetic tests self-contained, deterministic, and runnable without requiring MuseScore 4 to be installed.
