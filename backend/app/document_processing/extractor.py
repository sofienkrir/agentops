"""PDF text extraction with PyMuPDF, one entry per page.

Page numbers are 1-based everywhere in AgentOps (what a person sees in a PDF viewer).

Note on licensing: PyMuPDF is AGPL-3.0 (or commercial). That is fine for a local
portfolio project; for closed-source client work, check the licence or swap this
module for a pypdf-based extractor with the same `extract_pdf()` signature.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pymupdf


class ExtractionError(Exception):
    """The file could not be read as a usable PDF."""


@dataclass
class ExtractedPage:
    page_number: int
    text: str


@dataclass
class ExtractedDocument:
    page_count: int
    pages: list[ExtractedPage]
    title: str | None = None
    author: str | None = None
    warnings: list[str] = field(default_factory=list)


def page_text(page) -> str:
    """The page's text in reading order, one paragraph per PDF text block.

    Plain top-to-bottom sorting interleaves the lines of a two-column page ("Bunker efficiency"
    + "faster responses to disruptions" from the next column). So blocks are grouped first:
    a block narrower than half the page belongs to the left or right column, a wider one spans
    the page and starts a new band; within a band the left column is read before the right one.
    """
    width = page.rect.width
    margin = width * 0.02
    middle = width / 2
    blocks = [b for b in page.get_text("blocks", sort=False) if b[6] == 0 and b[4].strip()]
    spanning = sorted(b[1] for b in blocks if not (b[2] <= middle + margin or b[0] >= middle - margin))

    def key(block):
        x0, y0, x1 = block[0], block[1], block[2]
        if x1 <= middle + margin:
            column = 0
        elif x0 >= middle - margin:
            column = 1
        else:  # spans both columns: opens band i+1, before that band's column blocks
            return (spanning.index(y0) + 1, 0, 0, y0, x0)
        band = sum(1 for y in spanning if y <= y0)
        return (band, 1, column, y0, x0)

    return "\n\n".join(b[4].strip() for b in sorted(blocks, key=key))


def extract_pdf(path: Path, max_pages: int = 300) -> ExtractedDocument:
    try:
        doc = pymupdf.open(path)
    except Exception as exc:  # PyMuPDF raises several types for corrupt files
        raise ExtractionError(f"The file is not a readable PDF ({exc.__class__.__name__}).") from exc

    with doc:
        if doc.needs_pass or doc.is_encrypted:
            raise ExtractionError("The PDF is password-protected; remove the password and retry.")
        if doc.page_count == 0:
            raise ExtractionError("The PDF has no pages.")
        if doc.page_count > max_pages:
            raise ExtractionError(
                f"The PDF has {doc.page_count} pages; the limit is {max_pages} pages."
            )
        metadata = doc.metadata or {}
        pages: list[ExtractedPage] = []
        warnings: list[str] = []
        for index in range(doc.page_count):
            try:
                text = page_text(doc.load_page(index))
            except Exception:  # one damaged page should not lose the whole document
                text = ""
                warnings.append(f"Page {index + 1} could not be read.")
            pages.append(ExtractedPage(page_number=index + 1, text=text))

    if not any(p.text.strip() for p in pages):
        raise ExtractionError(
            "No extractable text was found. The PDF is probably scanned images; "
            "OCR is not supported in this version."
        )
    empty = [p.page_number for p in pages if not p.text.strip()]
    if empty:
        warnings.append(f"No text on page(s): {', '.join(map(str, empty[:20]))}.")
    return ExtractedDocument(
        page_count=len(pages),
        pages=pages,
        title=(metadata.get("title") or None),
        author=(metadata.get("author") or None),
        warnings=warnings,
    )
