# Synthetic Test Parts

All test parts in this directory are **original, self-written short violin/string exercises** authored specifically for Page Turner's automated test suite and released into the public domain (**CC0 1.0**). No copyrighted music is stored or used here.

## Files & Provenance
1. `part1_rests_and_turns.mscx` / `part1_rests_and_turns.json` — Original self-written CC0 exercise testing multi-bar rests, whole rests, running 16ths, and fermata endings across 2 pages.
2. `part2_midline_and_clefs.mscx` / `part2_midline_and_clefs.json` — Original self-written CC0 exercise testing mid-line cuts, clef/key-signature changes, and continuation headers.
3. `part3_two_movements.mscx` / `part3_two_movements.json` — Original self-written CC0 two-movement study testing movement boundaries, bar-number reset at Movement II, repeat blocks, and optional fake pencil markings.
4. `engraver.py` — Parses `.mscx` XML and uses MuseScore CLI if already installed locally, or falls back to a deterministic pure-Python PyMuPDF engraver to render PDFs into `tmp_path` at test time (no `.pdf` files are committed).
