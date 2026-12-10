"""Page-aware chunking.

Chunks never cross a page boundary, so every chunk has exactly one page number
and every citation points to a single page. Inside a page, text is split at
sentence or paragraph boundaries into windows of about `chunk_size` characters
with `overlap` characters repeated between neighbours (so a fact that straddles
two windows is still found whole in one of them).

Chunk ids are stable and readable: `{document_id}:p{page}:c{index}`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n\n+|\n(?=[-•*·▪]|\d+[.)]\s)")


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    page_number: int
    chunk_index: int
    text: str
    char_start: int
    char_end: int


def _segments(text: str) -> list[tuple[int, int]]:
    """(start, end) spans of sentences/paragraph pieces, in order, covering the text."""
    spans = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        end = match.start()
        if end > start:
            spans.append((start, end))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def chunk_page(
    document_id: str,
    page_number: int,
    text: str,
    chunk_size: int = 900,
    overlap: int = 150,
    start_index: int = 0,
) -> list[Chunk]:
    text = text.strip()
    if not text:
        return []
    segments = []
    # Hard-split very long sentences (tables, lists without punctuation).
    for s, e in _segments(text):
        while e - s > chunk_size:
            cut = text.rfind(" ", s, s + chunk_size)
            cut = cut if cut > s + chunk_size // 2 else s + chunk_size
            segments.append((s, cut))
            s = cut
        if e > s:
            segments.append((s, e))

    chunks: list[Chunk] = []
    i = 0
    index = start_index
    while i < len(segments):
        win_start = segments[i][0]
        j = i
        while j + 1 < len(segments) and segments[j + 1][1] - win_start <= chunk_size:
            j += 1
        win_end = segments[j][1]
        body = text[win_start:win_end].strip()
        if body:
            chunks.append(Chunk(
                id=f"{document_id}:p{page_number}:c{index}",
                document_id=document_id,
                page_number=page_number,
                chunk_index=index,
                text=body,
                char_start=win_start,
                char_end=win_end,
            ))
            index += 1
        if j + 1 >= len(segments):
            break
        # Step back over whole segments to create the overlap.
        next_i = j + 1
        while next_i - 1 > i and win_end - segments[next_i - 1][0] <= overlap:
            next_i -= 1
        i = next_i
    return chunks


MIN_LETTERS_PER_CHUNK = 25


def chunk_document(
    document_id: str,
    pages: list[tuple[int, str]],
    chunk_size: int = 900,
    overlap: int = 150,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    next_index = 0
    for page_number, text in pages:
        page_chunks = chunk_page(document_id, page_number, text, chunk_size, overlap, next_index)
        next_index += len(page_chunks)  # indices stay unique even when a chunk is skipped
        for chunk in page_chunks:
            # A chunk with almost no words ("Trust Center", a lone row of numbers) only adds
            # noise to search results.
            if len(re.findall(r"[^\W\d_]", chunk.text)) >= MIN_LETTERS_PER_CHUNK:
                chunks.append(chunk)
    return chunks
