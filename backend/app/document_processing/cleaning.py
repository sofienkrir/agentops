"""Text cleaning for extracted PDF pages.

The goal is readable, searchable text with page boundaries untouched:

1. Remove running headers/footers (short lines repeated on most pages).
2. Remove lines that are only a page number ("12", "Page 3 of 9").
3. Re-join words hyphenated across a line break ("finan-\\ncial" -> "financial").
4. Re-flow lines inside a paragraph; keep blank lines as paragraph breaks.
5. Collapse repeated spaces.
"""

from __future__ import annotations

import re
from collections import Counter

_PAGE_NUMBER_LINE = re.compile(r"^\s*(page\s*)?\d{1,4}(\s*(/|of)\s*\d{1,4})?\s*$", re.I)
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_MULTI_SPACE = re.compile(r"[ \t ]+")
_MULTI_BLANK = re.compile(r"\n{3,}")


def find_repeated_lines(pages: list[str], min_share: float = 0.6, max_len: int = 140) -> set[str]:
    """Short lines that appear on at least `min_share` of pages (needs >= 2 pages)."""
    if len(pages) < 2:
        return set()
    counts: Counter[str] = Counter()
    for text in pages:
        lines = {line.strip() for line in text.splitlines() if 0 < len(line.strip()) <= max_len}
        counts.update(lines)
    threshold = max(2, int(len(pages) * min_share + 0.999))
    return {line for line, n in counts.items() if n >= threshold}


def _is_heading(line: str, para_lines: list[str]) -> bool:
    """A short title line on top of a paragraph ("Financial review 9M 2025" + "Revenue decreased...").

    Short (at most 8 words and under 45% of the paragraph's longest line), no closing punctuation,
    and the next line starts with a capital letter, so it is not a line wrapped mid-sentence.
    """
    words = line.split()
    longest = max(len(ln) for ln in para_lines)
    nxt = para_lines[1].lstrip() if len(para_lines) > 1 else ""
    return (0 < len(words) <= 8 and len(line) < 0.45 * longest
            and not line.rstrip().endswith((".", ",", ";", ":", "-", "–", "(", "and", "or", "of", "the"))
            and nxt[:1].isupper())


# Lines that carry no content a question could be about:
#   table-of-contents leaders "Notes . . . . . . 15" / "Notes ........ 15",
#   copyright and web-page chrome left by "print to PDF" ("© Amadeus IT Group SA").
_NOISE_LINE = re.compile(r"(?:\.\s?){6,}|^(?:©|\(c\)\s|copyright\b)", re.I)


def clean_page(text: str, repeated: set[str] | None = None) -> str:
    repeated = repeated or set()
    lines = []
    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw.strip()
        if line in repeated or _PAGE_NUMBER_LINE.match(line) or _NOISE_LINE.search(line):
            line = ""
        lines.append(line)
    text = "\n".join(lines)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    paragraphs = [p for p in re.split(r"\n\s*\n", text)]
    reflowed = []
    for para in paragraphs:
        para_lines = [ln for ln in para.split("\n") if ln.strip()]
        if not para_lines:
            continue
        headings = []
        while len(para_lines) > 1 and _is_heading(para_lines[0], para_lines):
            headings.append(para_lines.pop(0))
        if headings:
            reflowed.append("\n".join(headings))
        # Keep bullet/list items on their own lines; join other wrapped lines.
        merged: list[str] = []
        for ln in para_lines:
            if merged and not re.match(r"^([-•*·▪]|\d+[.)])\s", ln) and not merged[-1].endswith(":"):
                merged[-1] = f"{merged[-1]} {ln}"
            else:
                merged.append(ln)
        reflowed.append("\n".join(merged))
    text = "\n\n".join(reflowed)
    text = _MULTI_SPACE.sub(" ", text)
    return _MULTI_BLANK.sub("\n\n", text).strip()


def clean_pages(pages: list[str]) -> list[str]:
    repeated = find_repeated_lines(pages)
    return [clean_page(p, repeated) for p in pages]
