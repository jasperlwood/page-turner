"""Step 1a: PDF input resolution and native-resolution page rendering."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pymupdf

from pageturner.config import Config
from pageturner.models import PageImage


def resolve_input_pdf(
    input_path: str | Path | None = None,
    private_dir: str | Path | None = None,
    cfg: Config = Config(),
) -> Path:
    """Resolve the input PDF path or search PAGE_TURNER_PRIVATE_DIR.

    If `input_path` is omitted, searches `private_dir`, then the environment
    variable `PAGE_TURNER_PRIVATE_DIR`, then `cfg.default_private_dir`.
    When multiple PDFs exist, prefers the Brahms 20-page part ("0197_1 Violine").
    """
    if input_path is not None:
        p = Path(input_path)
        if not p.is_file():
            raise FileNotFoundError(f"Input PDF not found: {p}")
        return p

    search_dir = Path(
        private_dir
        or os.environ.get("PAGE_TURNER_PRIVATE_DIR")
        or cfg.default_private_dir
    )
    if not search_dir.is_dir():
        raise FileNotFoundError(
            f"Private input directory does not exist: {search_dir}. "
            "Pass INPUT.pdf or set PAGE_TURNER_PRIVATE_DIR."
        )

    pdfs = sorted(search_dir.glob("*.pdf"), key=lambda x: x.name.lower())
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {search_dir}")
    if len(pdfs) == 1:
        return pdfs[0]

    # Prefer the Brahms 20-page violin part when multiple PDFs are present.
    for candidate in pdfs:
        try:
            with pymupdf.open(str(candidate)) as doc:
                title = (doc.metadata or {}).get("title", "")
                if len(doc) == 20 and ("0197_1" in title or "violine" in title.lower()):
                    return candidate
        except Exception:
            continue

    for candidate in pdfs:
        if "brahms" in candidate.name.lower() or "upload2" in candidate.name.lower():
            return candidate

    return pdfs[0]


def _detect_page_native_dpi(page: pymupdf.Page, cfg: Config) -> int:
    """Infer native rendering DPI for a PDF page without upscaling scans."""
    rect = page.rect
    page_area = max(1.0, rect.width * rect.height)
    infos = page.get_image_info(xrefs=True)

    best_dpi: int | None = None
    best_coverage = 0.0
    for info in infos:
        bbox = info.get("bbox")
        w_img = int(info.get("width", 0))
        h_img = int(info.get("height", 0))
        if not bbox or w_img <= 0 or h_img <= 0:
            continue
        bw = max(1.0, float(bbox[2] - bbox[0]))
        bh = max(1.0, float(bbox[3] - bbox[1]))
        coverage = (bw * bh) / page_area
        if coverage > 0.50 and coverage > best_coverage:
            eff_dpi_x = w_img / (bw / 72.0)
            eff_dpi_y = h_img / (bh / 72.0)
            eff_dpi = int(round(0.5 * (eff_dpi_x + eff_dpi_y)))
            eff_dpi = max(36, min(600, eff_dpi))
            best_dpi = eff_dpi
            best_coverage = coverage

    if best_dpi is not None:
        return best_dpi
    return int(cfg.vector_default_dpi)


def render_pdf(
    pdf_path: str | Path,
    dpi: str | int = "auto",
    cfg: Config = Config(),
) -> list[PageImage]:
    """Render all pages of a PDF to grayscale numpy arrays at target DPI."""
    path = Path(pdf_path)
    pages: list[PageImage] = []
    with pymupdf.open(str(path)) as doc:
        for idx in range(len(doc)):
            page = doc[idx]
            if isinstance(dpi, str) and dpi.lower() == "auto":
                target_dpi = _detect_page_native_dpi(page, cfg)
            else:
                target_dpi = int(dpi)

            pix = page.get_pixmap(dpi=target_dpi, colorspace=pymupdf.csGRAY)
            gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width
            ).copy()
            rect = page.rect
            dpi_x = pix.width / (rect.width / 72.0)
            dpi_y = pix.height / (rect.height / 72.0)
            pages.append(
                PageImage(
                    page_number=idx + 1,
                    gray=gray,
                    width=pix.width,
                    height=pix.height,
                    dpi_x=float(dpi_x),
                    dpi_y=float(dpi_y),
                    page_width_pt=float(rect.width),
                    page_height_pt=float(rect.height),
                )
            )
    return pages
