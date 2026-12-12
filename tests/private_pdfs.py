"""Find private test parts (copyrighted PDFs kept outside the repo).

Parts are read from `PAGE_TURNER_PRIVATE_DIR` and picked by a piece of their file name, so one
private folder can hold all of them. A test whose part is missing is skipped.
"""

from __future__ import annotations

import os
from pathlib import Path


def find_private_pdf(name_part: str) -> Path | None:
    """The one PDF in `PAGE_TURNER_PRIVATE_DIR` whose name contains `name_part` (any case)."""
    folder = os.environ.get("PAGE_TURNER_PRIVATE_DIR")
    if not folder or not Path(folder).is_dir():
        return None
    hits = [p for p in sorted(Path(folder).glob("*.pdf")) if name_part.lower() in p.name.lower()]
    return hits[0] if len(hits) == 1 else None
