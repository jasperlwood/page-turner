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

## 2026-12-07 — Playtest Fixes (Build 1, PR #1)

- **Drop cover/title pages, chrome, and part names (`staffs.py`, `turns.py`, `layout.py`):** Title/cover pages are excluded from output PDFs (`pages[0].title_bbox = None`, `include_title = False`). Tightened vertical crop bounds (`< 0.075 * H` top, `> 0.935 * H` bottom) strip running headers, page numbers, and footers while preserving bar numbers and tempo/movement labels. Tightened left padding (`1.1 * s`) and left-margin masking strictly left of `staff_x0 - 0.35 * s` below `y0 - 0.55 * s` drop instrument labels (`"Violine"`) on bar 1. Removing the cover page frees space on output page 1, reducing the 19-music-page Brahms Op. 25 part from 20 output pages (19 turns) to **19 output pages (18 turns)** at `92.5%` minimum scale.
- **Slope-aware staff spans and exact barline cuts (`models.py`, `staffs.py`, `barlines.py`, `turns.py`, `layout.py`):** Added per-system `staff_slope` estimation across horizontal strips so tilted scans no longer clip system `staff_x0`/`staff_x1` or top/bottom barline detection. Attached exact `start_barline_x_right` and `end_barline_x_right` boundaries to `TurnCandidate` and `LineSlice` so cuts crop strictly at barlines without clipping any barline stroke or notes.
- **Strict `staff_x0` alignment and standalone half-lines (`layout.py`):** Every line—full, movement-opening, half-left fragment, and mid-line continuation—registers its staff start strictly to the median page `staff_x0` (`0.0 px` max deviation) as its own standalone left-aligned line without stretching or horizontal joining.
- **Engraved continuation clef + key signature <= 1 full line back (`layout.py`, `symbols.py`, `cli.py`):** Replaced global `header_library` lookup with `find_recent_clef_key_header`, which scans backward from the cut at most 1 full line within the same movement (`global_system_index` then `global_system_index - 1`) and verifies ink, raising `MissingClefKeyHeaderError` (CLI exit code `3`) if not found. Added slope-adjusted local staff-line refinement (`_refine_local_line_ys`) plus split-flat stem/loop merging in `_detect_opening_clef_and_key` and seam staff-line alignment in `_compose_line_crop` so continuation headers splice clef + complete key signature cleanly with continuous staff lines.
- **Strict input PDF resolution (`render.py`):** Removed `"brahms"` / `"upload2"` / PDF-title filename guessing in `resolve_input_pdf`; multiple PDFs in `PAGE_TURNER_PRIVATE_DIR` now raise `ValueError` listing the files.
- **Violin clef accuracy (`symbols.py`):** Tightened alto/bass clef geometry checks, rejected stacked time-signature digits in key-signature search, ignored cue glyphs inside rest bars, and added a cross-system persistence filter so treble violin parts never report spurious `"alto"` or `"bass"` clefs.
- **Confirmed final bar & tightened Brahms reference test (`brahms_op25_expected_turns.json`, `test_brahms_reference.py`):** Confirmed Movement IV final bar is **422** (replacing earlier `421` estimate) and tightened `test_brahms_reference.py` to assert `include_title is False`, Movement IV `422` bars, `"treble"`-only clefs, `(movement_index, orig_page, orig_system)` matches, `cut_after_bar`, and `mid_line`.

## 2026-12-07 — Playtest Round 2 Fixes (Build 1, PR #1)

- **Henle/classical multi-bar rest detection (`symbols.py`, `models.py`):** Added Style C detection in `_analyze_measure_contents` for multi-bar rests engraved with vertical breve/longa rest blocks instead of wide horizontal H-bars (tall centered numeral `2..99` above staff + middle-band `[y1..y3]` rest density concentrated away from top/bottom staff edges). Recorded the immutable `detected_multibar_count` on `Measure` so downstream bar-number reconciliation can never inflate or overwrite detected multi-bar rest counts (which had caused `p4 S5`'s 3-bar rest `162–164` to be overwritten to `8` when its trailing 6-bar rest `171–176` was missed, skipping bars `165–169`).
- **Anchor-chain & proportional bar-span reconciliation (`barlines.py`):** Stored `trusted_printed_bar_number` on `System`, replaced the strict `len(measures)` floor in the monotonic anchor DP with `min_sys_spans` + 50% split tolerance so over-split dense chord systems (e.g. `p15 S1`) no longer cause the DP to lock onto an isolated OCR outlier (`136` on `p15 S5` instead of `111..144..157`), and distributed anchor interval deltas evenly across non-multibar systems while allowing non-multibar splits to merge cleanly when `actual_total < cur_total`.
- **True bar continuity verification (`check.py`, `cli.py`):** Rebuilt `verify_bar_counts` to independently enforce detected multi-bar rest integrity, trusted printed bar-number anchor agreement, complete exact-once ascending bar coverage (`1..movement.bar_count`) across all systems and planned/rendered slices, and exact measure/coordinate continuity on mid-line splits—failing loudly with `BarCountMismatchError` naming the exact missing/duplicated bars before any PDF is written.
- **Per-page light-grey scale footer & report scale summary (`layout.py`, `report.py`):** Added a centered light-grey footer (`"p. N · XX%"`) cleanly in the bottom margin below all music crops on every output page, and added a compact `Per-page scales` summary line alongside the `Output Page Scales` table in `format_report_markdown`.

## 2026-12-07 — Playtest Round 3 Fixes (Build 1, PR #1)

- **Auto-mode 100%-scale preference & `< 4`-line exception (`turns.py`, `models.py`, `config.py`, `report.py`):** Replaced single-pass DP with a two-pass DP planner (`_plan_auto_segment`): Pass 1 searches strictly at `100.0%` scale using good turns (`> 1`-bar rests: multi-bar rests `>= 2` or 2+ consecutive rest/cue bars, plus movement ends) with `>= 4` lines per page; Pass 2 runs only when no Pass 1 solution exists, penalizing `< 4`-line pages (`penalty_sub4_page = -1000.0`) heavily against scaling `< 100%` (`penalty_scaled_page_base = -210.0`, keeping the `90%` floor) and explaining every `< 100%` page in `PagePlan.scale_reason` and the Markdown/JSON reports. On Brahms Op. 25, Auto mode finds a complete **21-page, 20-turn layout at 100.0% scale on every page**.
- **Manual mode `--turns` (`turns.py`, `cli.py`, `report.py`):** Added `--turns` accepting comma-separated page-start bar numbers (supporting movement prefixes such as `"II:51"` and inheriting the previous movement when unprefixed). Movements with manual turns are planned strictly at the requested barlines (failing loudly with `ManualTurnError`, exit code `4`, and no PDF written if any requested bar is invalid, out of order, inside a multi-bar rest, or cannot fit on one page even at `90%`), while subsequent unspecified movements are auto-planned cleanly. Auto mode remains the default.
- **Strict bar numbering with zero anchor-delta distribution (`staffs.py`, `barlines.py`, `symbols.py`, `check.py`):** Removed anchor-delta distribution and silent narrow-bar merging completely. Hardened barline notehead/beam filtering (`erase_staff_lines` + contiguous beam run thickness `0.31 * s`), sharp staff-line grid fitting on tilted scans (`_fit_five_lines_in_band`), top-edge/truncation OCR guards (`read_number_from_crop`, `_is_isolated_multibar_numeral`), opening repeat-bar skipping (`|:` at bar start), Style C numeral-centered rest windows, and movement-opening anacrusis handling. Bar numbers derive strictly from printed numbers + counted bars + detected multi-bar rests; any unexplained disagreement raises `BarCountMismatchError` naming the system and bars with zero PDF output.

## 2026-12-08 — Deterministic Reruns, Analysis Cache, and Fixes File (Build 1, PR #1)

- **Byte-deterministic PDF output (`layout.py`, `.gitignore`):** Cleared variable PyMuPDF timestamps/metadata (`creationDate`, `modDate`) and saved output PDFs with `no_new_id=True` so repeated runs with the same PDF + fixes produce byte-identical PDFs as well as byte-identical reports. Gitignored `*.pageturner.json` and `*.fixes.txt`.
- **Per-PDF analysis cache (`cache.py`, `cli.py`):** Saved all detected systems, staff coordinates, barlines, bar numbers, rests/holds/clefs/keys, chosen turns, and per-page spans to `<stem>.pageturner.json` inside the output directory (`out/`). Reruns with the same source PDF SHA-256 and `--dpi` setting load the cache and skip re-analysis completely; any change to the source PDF invalidates the SHA-256 and triggers full re-analysis.
- **Strict `.fixes.txt` directives & diff reporting (`fixes.py`, `turns.py`, `cli.py`, `report.py`):** Added `--fixes PATH` and auto-discovery of `<stem>.fixes.txt` (in output dir or PDF folder). Only five exact directives (plus `#` comments and blank lines) are accepted — `turn after <bar>`, `no turn after <bar>`, `keep pages <a>-<b>`, `ok to shrink page <n>`, `no shrink` — failing fast with `FixesError` (exit code `5`, zero PDFs written) on any unrecognized line, missing cache for `keep pages`, bad bar reference, or contradiction. Reports list `applied_fixes` and `changes_vs_last_run` (`turns_removed`, `turns_added`, `scale_changes`).

## 2026-12-08 — Image Integrity, 2D Ownership Partitioning & Bar-Number Coverage Fix
- **Root cause of faint extra marks & erased text (`staffs.py`, `layout.py`):** Previously `_find_top_crop_bound` / `_find_bottom_crop_bound` sliced strictly at the geometric midpoint `0.5 * (prev_y4 + y0)`, cutting through high ledger notes/slurs (e.g. Brahms Mvt IV bars 131–133) and low dynamics (`p`, `dim.`, `sempre dim.`, `più p` under lines 134 & 143). `_clean_stray_neighbor_ink` then erased border-touching components outside a fixed band using a `< 210` threshold and masked only the core `labels == lbl` pixels, deleting real notes/text while leaving their `210..253` anti-aliased fringes as faint ghosts.
- **Page-level 2D staff ownership (`ownership.py`, `staffs.py`, `layout.py`):** Replaced geometric midpoint slicing and `_clean_stray_neighbor_ink` with `compute_page_staff_ownership`: partitions every `< 232` connected component on each page via core staff seeding, bidirectional ledger-ladder + notehead seeding, far-left chrome rejection (`Violine`), iterative 2D Euclidean distance transforms (`cv2.DIST_L2, 5`, 25th-percentile distance with printed bar-number zone protection), and baseline-preserving outer-band bounds (`_assign_outer_margin_band` checking inner edges so `"Allegro"`/`"Opus 25"` are never sliced mid-word). `build_foreign_mask` masks only non-owned foreign/chrome ink plus a 2 px anti-aliased fringe while strictly protecting all owned pixels (`o_dil`).
- **Pre-write pixel-level integrity verification (`integrity.py`, `layout.py`, `cli.py`):** Added `verify_image_integrity` (raising `ImageIntegrityError`, CLI exit code `6`, before writing any output PDF): independently extracts every embedded PNG and text span from serialized PDF bytes and enforces (a) zero pairwise overlap between pasted image rects and footer/page bounds, (b) uniform scaling within `0.75 pt` and source crop containment within adjacent staff bands, (c) zero leaked foreign/chrome ink (`< 250`), (d) exact pixel-for-pixel equality (`np.array_equal`, 0 delta) against original page crops outside `foreign_mask` (including spliced continuation headers), and (e) bar-number presence on every output line.
- **Every line bar-numbered & consistent typography (`barlines.py`, `barnumbers.py`, `turns.py`, `cache.py`):** Separated visual printed-bar-number presence (`detect_printed_bar_number_presence`, stored as `System.has_printed_bar_number` in `CACHE_SCHEMA_VERSION = 2`) from strict template OCR (`16/215` Brahms anchors), and changed `needs_bar_number = is_cont or (not has_printed)` (dropping the `b_start > 1` omission). `measure_bar_number_style` now measures glyph slant (`tiro` upright serif vs `tiit` italic) and dark-ink grayscale level (never red), reducing Brahms auto app-drawn numbers from `202` (previously double-striking printed numbers) to `12` (`bar 1` of 4 movements + 8 mid-line continuations) with zero missing or double-drawn numbers.
- **Honest height planning (`turns.py`, `tests/test_brahms_reference.py`):** Updated `compute_page_fit` to use `max(10.8 * s, crop_y1 - crop_y0)` so tall intact staves (e.g. Brahms p17 S9 at `18.0s`) and clean bare staves plan resolution-independently without colliding or forcing silent scaling; Brahms auto renders cleanly across 23 pages (22 turns) all at `100.0%` scale.
