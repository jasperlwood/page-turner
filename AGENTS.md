# AGENTS.md: Page Turner

## Purpose
Page Turner is a rule-based tool that takes a clean printed string part (PDF) and makes a new PDF
paginated for iPad portrait, with page turns at musically good spots. It keeps the original
engraving by cutting and rearranging the page images.

## Read first
- Spec: [SPEC.md](SPEC.md)
- Current build brief: [HANDOFF-01-gemini.md](HANDOFF-01-gemini.md)
- Decisions log: [DECISIONS.md](DECISIONS.md)
- Approved Brahms reference turns: [tests/reference/brahms_op25_expected_turns.json](tests/reference/brahms_op25_expected_turns.json)

## Hard rules
1. **No copyrighted music in the repo:** no music PDFs, scans, rendered page images, crops or
   output PDFs. Private inputs live outside the repo in `$PAGE_TURNER_PRIVATE_DIR` (default
   `/home/antigravity/upload`). Generated files go to the gitignored `out/` folder.
2. **Rule-based app logic:** no ML, no neural networks, no OMR engine, no AI in the app.
3. **Cut and rearrange, never re-engrave.**
4. **Fail loudly on a bar-count mismatch** between original and output, per movement.
5. **Record any spec deviation** in `DECISIONS.md` with the date and reason.
6. **Git:** small commits on a branch, pull request to `main`. Never push to `main` directly.

## Third-party code and licences
- This project will be released under the MIT License. Copy code only from projects licensed MIT, BSD or Apache 2.0, and keep their copyright notice.
- Record every copied or adapted piece in THIRD_PARTY_NOTICES.md: project name, URL, licence, and which of our files use it.
- GPL, LGPL, AGPL, "Commons Clause" or unlicensed projects (for example smude, score-processor, ScanTailor) are ideas only. You may read their READMEs and papers and describe the approach in your own words. Do not copy or translate their code.
- Pretrained models count as third-party code; check the model weights' licence too.
- If a licence is unclear, stop and ask Jasper.
