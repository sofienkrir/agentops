"""Shared text utilities: tokenization, stop words, number parsing, sentence splitting.

Used by BM25, the hashing embedder, the tools and the verifier, so they all
agree on what a "word" and a "number" are.
"""

from __future__ import annotations

import re
import unicodedata

STOP_WORDS = frozenset(
    """a about above after again against all also am an and any are as at be because been
    before being below between both but by can could did do does doing down during each few
    for from further had has have having he her here hers him his how i if in into is it its
    itself just me more most my no nor not now of off on once only or other our ours out over
    own same she should so some such than that the their theirs them then there these they
    this those through to too under until up very was we were what when where which while
    who whom why will with would you your yours per vs via within across among
    """.split()
)

_WORD_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?", re.I)
_NUMBER_RE = re.compile(
    r"(?<![\w.])[-−]?(?:\d{1,3}(?:[ ,]\d{3})+|\d+)(?:\.\d+)?(?:\s?%)?", re.UNICODE
)
# Sentence ends, line breaks and list bullets ("● Revenue ... ● EBITDA ...") all separate statements.
# Abbreviations that end with a period but not a sentence: "(pp. 15-22)", "No. 3", "e.g. EBITDA".
_NO_SPLIT_AFTER = "".join(rf"(?<!\b{re.escape(a)})" for a in
                          ("pp.", "p.", "No.", "no.", "vs.", "e.g.", "i.e.", "incl.", "approx.", "cf.",
                           "Fig.", "fig.", "Note.", "ca.", "Mr.", "Ms.", "Dr.", "St.", "etc."))
_SENTENCE_RE = re.compile(
    r"(?<=[.!?])(?<!\b[A-Z]\.)" + _NO_SPLIT_AFTER + r"\s+(?=[A-Z0-9\"'(])"
    r"|\n+|[\s\u200b]*[●•▪◦■][\s\u200b]*")


def fold(text: str) -> str:
    """Lowercase and strip accents: 'Révenue' -> 'revenue'."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def tokenize(text: str, drop_stop_words: bool = True) -> list[str]:
    tokens = _WORD_RE.findall(fold(text))
    if drop_stop_words:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    return tokens


def stem(token: str) -> str:
    """Very light English stemming so 'risks'/'risk' and 'increased'/'increase' match."""
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ied", "ed", "es", "s", "ly"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            token = token[: -len(suffix)]
            break
    if len(token) > 4 and token.endswith("e"):
        token = token[:-1]
    return token


def content_terms(text: str) -> list[str]:
    return [stem(t) for t in tokenize(text) if not t.replace(".", "").isdigit() and len(t) > 2]


def parse_number(raw: str) -> float | None:
    cleaned = raw.replace("−", "-").replace("%", "").replace(" ", "").strip()
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", cleaned):
        cleaned = cleaned.replace(",", "")
    cleaned = cleaned.replace(",", ".") if cleaned.count(",") == 1 and "." not in cleaned else cleaned
    try:
        return float(cleaned)
    except ValueError:
        return None


def extract_numbers(text: str) -> list[float]:
    values = []
    for match in _NUMBER_RE.finditer(text):
        value = parse_number(match.group(0))
        if value is not None:
            values.append(value)
    return values


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text) if s and s.strip()]


_NUMERIC_TOKEN = re.compile(r"^[−+-]?[\d.,]+%?$")


def is_prose(sentence: str) -> bool:
    """A readable statement, not a table row or a fragment cut out of a PDF column.

    Starts with a capital letter (or a quote), has at least six words, fewer than a quarter
    numeric tokens and no run of four numbers in a row.
    """
    text = sentence.strip()
    if not text or not (text[0].isupper() or text[0] in "\"'“"):
        return False
    if text.count("(") > text.count(")"):  # cut inside a parenthesis
        return False
    if text.count("|") >= 2:  # running header / footer: "Company | Interim Report | 6 November 2025"
        return False
    tokens = text.split()
    if len(tokens) < 6:
        return False
    numeric = [bool(_NUMERIC_TOKEN.match(t)) for t in tokens]
    if sum(numeric) / len(tokens) >= 0.25:
        return False
    run = 0
    for is_num in numeric:
        run = run + 1 if is_num else 0
        if run >= 4:
            return False
    return True
