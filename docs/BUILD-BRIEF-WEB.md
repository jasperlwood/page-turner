Model: Orchestrator Neon, High.

# Build brief: Page Turner local web app

Repo: `jasperlwood/page-turner`. Start from branch `build-1` (the latest engine). Read `AGENTS.md`, `SPEC.md`, `DECISIONS.md` and the existing code in `src/pageturner/` before you start.

## Git
- Create a new branch `web-ui` from `build-1`. Push only to `web-ui`.
- Never push to `main` or `build-1`. No force-push. No merge into other branches.
- Small commits. Open a PR from `web-ui` to `build-1` only if asked.

## Goal
A small local web page where Jasper uploads a PDF part, sees the engine's suggested page turns, moves a few turns if he wants, and downloads the final iPad PDF. It runs on his own PC or Linux server and opens in Safari on his iPad over home Wi-Fi. Nothing to install on the iPad.

## Reuse the engine (do not rewrite it)
- Inspect the existing code first. Reuse its analysis, turn-candidate list and grading (rest length in seconds), layout, bar-count check, analysis cache (`<name>.pageturner.json`), user-fix / manual-turn mechanism (`<name>.fixes.txt`) and report. The manual-turns path is already tested by `test_brahms_manual_turns_acceptance`.
- The web layer is a thin wrapper: a Python backend (FastAPI or Flask) calling engine functions, and a plain HTML/CSS/JS front end (no heavy framework).
- Do not change detection, turn choice or layout behaviour. If the engine needs a small new hook (e.g. "plan with these turns fixed"), add it without changing existing results, and record it in `DECISIONS.md`.
- All app logic stays rule-based. No AI, ML or OMR in the app. No outbound network calls at runtime: no CDNs, web fonts or analytics; serve all assets locally.

## Features
1. **Upload:** drag in or pick a PDF. Output page size as in the spec (iPad portrait, same proportions as the original). The engine analyses once and caches the result so later changes are quick.
2. **Auto mode:** the engine picks all turns. Show the output pages, each turn marked at its barline and graded (rest seconds and quality grade), with scale per page.
3. **Fix mode (main workflow: run Auto, then fix a few spots):**
   - Tap an existing turn to see nearby alternative turn points, ranked, each with bar, rest seconds, grade, scale and line spacing needed. Pick one and the layout is redone.
   - Or type a bar reference in a box. Accept `232`, `m.232`, `m232`, `bar 232`, and movement-qualified `II:18`, `II 18`, `2:18` (roman or arabic movement). The bar you name is the first bar of the new page: `I:127` puts bar 127 at the top. Show that plainly in the confirmation, for example "New page starts at I:127."
   - Earlier fixed turns stay fixed when later turns change. Re-layout after a change should take a couple of seconds (reuse cached analysis).
   - If the requested bar is not feasible (not a barline, or the page would need scale below 90%), say why in plain words and offer the nearest feasible candidates.
   - Fixed turns are shown as locked; the user can unlock one.
4. **Page-by-page mode:** for each output page in order, list candidate turn points for the end of that page, ranked, with rest seconds, grade, scale and line spacing. The user picks one; that page's layout is fixed; **Next** moves to the following page.
5. **Always visible:** the bar-count check result (per movement) and all warnings from the engine. On a bar-count mismatch, block download and show the error.
6. **Undo** the last change (keep a history so several steps can be undone).
7. **Download** the final PDF, and save/load the chosen turns as a sidecar file. Use the existing `.fixes.txt` / `.pageturner.json` format that the code already uses, so the CLI and the web app share the same files.

## Engine rules that still apply
- Keep the original engraving: cut and rearrange line images, never re-engrave.
- Turns only at barlines (plus the spec's existing exception). Bar numbers on every output line.
- To fit a page: tighten line spacing first, then shrink uniformly, never below 90% scale. Candidates that would need less than 90% are shown as not feasible.

## Privacy
- Files never leave the user's machine. Uploads, caches and outputs go to a local working folder outside the repo or a gitignored folder.
- Never commit music PDFs, scans, page images, crops, output PDFs or sidecars. `.gitignore` must cover uploads, the working folder and `.pageturner.json` / `.fixes.txt`.
- Tests use synthetic or public-domain fixtures generated at test time. Private-part tests skip when `PAGE_TURNER_PRIVATE_DIR` is not set.

## Server
- Provide one start command, e.g. `python -m pageturner.web`, with `--host` and `--port` options.
- Default bind to `0.0.0.0` so the iPad can reach it on the LAN. Print the LAN URL to open on the iPad.
- Layout usable on iPad Safari (touch targets big enough to tap turns).

## Automated acceptance tests (all as pytest tests)
1. Uploading a synthetic PDF creates a session; the API returns the output pages, turns and their grades.
2. The candidates API returns, for each output page, ranked candidates with bar, rest seconds, grade, required scale and line spacing, and a feasible flag.
3. Bar-reference parser: `232`, `m.232`, `m232`, `bar 232`, `II:18`, `II 18`, `2:18` resolve to the right movement and bar; garbage input (`abc`, empty, `m.`, out-of-range bar) is rejected with a clear message. A bare bar number that exists in more than one movement is reported as ambiguous, with the choices.
4. A typed bar that is not a barline, or that needs scale below 90%, returns a plain reason plus the nearest feasible candidates, and does not change the layout.
5. Fixing a turn re-lays out the part; earlier fixed turns stay fixed; every output stays at or above 90% scale; the bar-count check still passes.
6. Auto mode through the web layer gives the same turns and output as the CLI for the same input. The Brahms automatic output (and its manual-turns test) is unchanged by the web layer.
7. Page-by-page: picking a candidate fixes that page, and the next page's candidates start after it; the finished result passes the bar-count check.
8. Sidecar round-trip: save chosen turns, load them into a new session, and get the same turns and the same output.
9. Undo restores the previous turn set and output, including after several changes.
10. The bar-count check result and warnings are included in every API response that returns a layout.
11. The server binds to `0.0.0.0` by default, and a request from a non-localhost address gets the page and its assets.
12. No outbound network calls: the served HTML/JS/CSS reference no external hosts, and the server code opens no connections except to the client.
13. Privacy: after running the tests and a web session, `git status` shows no PDFs, images or sidecars staged or untracked outside gitignored folders.
14. The full existing test suite still passes.

## Phases
- **Phase 1:** server, upload, Auto mode, Fix mode (tap a turn for alternatives, and typed bar), bar-count/warnings display, download, sidecar save/load, undo. Tests 1–6 and 8–14.
- **Phase 2:** page-by-page mode. Test 7.
- **Phase 3:** polish: iPad layout, clear locked-turn markers, loading indicator, README "Web app" section with start command and iPad URL. Then the full suite once more.

## Report back
- Test results: the full suite count, pass/fail/skip, and a results table for acceptance tests 1–14.
- How to start the server, and the URL to open on the iPad.
- Screenshots of each mode (Auto, Fix, page-by-page) using a synthetic or public-domain part only. Save them in the gitignored output folder; don't commit them.
- Any change to engine behaviour or sidecar format, recorded in `DECISIONS.md`, and known issues.
- Confirm the branch `web-ui` was pushed and that `main` and `build-1` were not changed.

## Start-up flow (Jasper, Dec 14)
1. First screen: "Choose your PDF." Then: "Auto mode or page by page?"
2. Auto: show all pages with turns marked, then let the user fix any turn (tap or type a bar like m.232).
3. Page by page: for each page, show the ranked suggested turn points (click one, or type a bar), render that page, ask "Keep this page?" Yes moves to the next page; No goes back to choosing.
4. End: download the PDF.
Installed locally (no hosting); setup should be as close to one step as possible.

## Final PDF is clean (Jasper, Dec 14)
Page numbers, scale percentages, turn grades and other working info are on-screen only, in the web app. The downloaded PDF must not contain any of them. Bar numbers at the start of each line stay, as in SPEC.md. Add an automated test that the exported PDF contains no added page numbers or percentages.
