"""Figures extracted by the language model, accepted only after a deterministic check.

The pattern extractor in `figures.py` reads common report phrasing; real reports keep finding
new phrasings (periods in section headings, prior-year values in brackets, segments, tables).
A language model reads those far better, but it can also misread or invent. So the model
only *proposes* figures, each with the exact text it read it from, and this module decides:

1. the cited evidence id exists, and the metric is a known one;
2. the quote is copied from that passage (whitespace, quote marks and dashes aside);
3. the number "as written" appears in the quote, and AgentOps itself computes the value and
   unit from it (currency, scale, %, "x"); the model's own arithmetic is never used;
4. the quote names the metric it is read under: "Adjusted EBIT amounted to EUR 1,470.6 million"
   is not EBITDA, and a flattened table row that names no figure at all ("Ocean 26,659 27,486
   5,133 ...") says nothing about which column the number belongs to;
5. the number is the figure the report states, not an adjusted or underlying measure of it;
6. the quote says who the figure is about: a segment, division or brand named by the model must
   be named in the quote too, and such a figure is never stored as the whole company's;
7. a stated period must be the one written for that number - in the quote, else the last
   period written above it; otherwise the figure is kept without a period rather than given a
   guessed one.

Anything that fails 1-6 is rejected and reported in the workflow events.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from app.rag.context import EvidencePool
from app.rag.text import is_prose, parse_number, split_sentences
from app.tools.figures import METRICS, Figure, _unit_fits
from app.verification.verifier import label_matches, period_labels

_MAX_QUOTE = 400

_CURRENCIES = {"€": "EUR", "$": "USD", "US$": "USD", "£": "GBP", "¥": "JPY"}
_CURRENCY_RE = re.compile(r"(US\$|[€$£¥]|\b(?:USD|EUR|GBP|DKK|SEK|NOK|CHF|JPY|CNY|TND|CAD|AUD)\b)")
_NUMBER_RE = re.compile(r"\(?-?\d[\d,.]*\)?")
_SCALES = [
    (re.compile(r"(?<![a-z])(?:bn|billion|billions|bln|b)(?![a-z])", re.I), 1000.0),
    (re.compile(r"(?<![a-z])(?:m|mn|mio|million|millions)(?![a-z])", re.I), 1.0),
    (re.compile(r"(?<![a-z])(?:k|thousand|thousands)(?![a-z])", re.I), 0.001),
]
_PERCENT_RE = re.compile(r"%|\bper ?cent\b|\bpercent\b", re.I)
_TIMES_RE = re.compile(r"\b(?:x|times)\b|×", re.I)
_MONTHS = {m[:3].lower(): m[:3].title() for m in (
    "january february march april may june july august september october november december").split()}


def normalize_text(text: str) -> str:
    """Compare text the way a reader would: spacing, quote marks and dashes do not matter."""
    text = text.replace("­", "").replace(" ", " ").replace(" ", " ")
    text = re.sub(r"[‘’´`]", "'", text)
    text = re.sub(r"[“”]", '"', text)
    text = re.sub(r"[‐-―−]", "-", text)
    text = re.sub(r"(\d)\. (\d)", r"\1.\2", text)      # "18. 9%" as some PDFs extract it
    text = re.sub(r"(\d) ,(\d)", r"\1,\2", text)        # "1 ,449"
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([.,;:)%])", r"\1", text)          # "EBITDA) ." as the PDF prints it
    text = re.sub(r"\(\s+", "(", text)
    return text.strip().lower()


def _currency(text: str) -> str | None:
    m = _CURRENCY_RE.search(text)
    return _CURRENCIES.get(m.group(1), m.group(1).upper()) if m else None


def _scale(text: str) -> float | None:
    for pattern, factor in _SCALES:
        if pattern.search(text):
            return factor
    return None


_MAX_HEADING_LINE = 60


def _is_heading_line(text: str, position: int) -> bool:
    """Whether the label at this position stands on a line of its own: a section heading
    ("Financial review 9M 2025") or a table column header, rather than a period named inside a
    sentence of running text."""
    start = text.rfind("\n", 0, position) + 1
    end = text.find("\n", position)
    return len((text[start:end] if end >= 0 else text[start:]).strip()) <= _MAX_HEADING_LINE


def _governing_labels(passage: str, preceding: str, year: str, quote: str = "") -> set[tuple[str, str]]:
    """Period labels for a figure: the section its quote sits in, else the passage's, else the
    heading above the passage.

    One page of a real report carries several periods. Page 10 of an interim report prints
    "Q3 2025" volume tables, then a "Financial review 9M 2025" section whose sentences mention
    "Q2 and Q3 2025" in passing. What governs a number is the last period *heading* written
    above it, or a period named in the quote itself; a mention inside another sentence is not
    the period of the figures around it. A chunk that starts below "Review 9M 2025" does not
    repeat the heading, so the text above the passage on the page counts too.
    """
    if quote:
        stream = f"{preceding}\n{passage}" if preceding else passage
        end = normalize_text(stream).find(normalize_text(quote))
        if end >= 0:
            end += len(normalize_text(quote))
            before = [(position, kind) for position, kind, label_year in label_matches(stream)
                      if label_year == year and len(normalize_text(stream[:position])) < end]
            headings = [kind for position, kind in before if _is_heading_line(stream, position)]
            if headings:
                return {(headings[-1], year)}
            if before:
                return {(before[-1][1], year)}
    own = {lab for lab in period_labels(passage) if lab[1] == year}
    if own or not preceding:
        return own
    above = label_matches(preceding)
    if not above:
        return set()
    _, kind, label_year = above[-1]
    return {(kind, label_year)} if label_year == year else set()


def normalize_period(period: str | None, passage: str, preceding: str = "",
                     quote: str = "") -> str | None:
    """The model's period in AgentOps' form, if the passage states it; otherwise None."""
    if not period or not isinstance(period, str):
        return None
    p = re.sub(r"\s+", " ", period.strip())
    year = re.search(r"\b((?:19|20)\d{2})\b", p)
    if not year:
        return None
    year = year.group(1)
    text = normalize_text(passage)
    # A date: "30 Sep 2025", "September 30, 2025", "30.09.2025"
    day = re.search(r"\b(\d{1,2})\b", re.sub(r"\b(?:19|20)\d{2}\b", " ", p))
    month = re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", p, re.I)
    if day and month:
        mon = month.group(1).lower()
        d = int(day.group(1))
        date_re = re.compile(
            rf"\b0?{d}(?:st|nd|rd|th)?\s+{mon}[a-z]*\.?,?\s+{year}\b|\b{mon}[a-z]*\.?\s+0?{d}(?:st|nd|rd|th)?,?\s+{year}\b")
        return f"{d} {_MONTHS[mon]} {year}" if date_re.search(text) else None
    labels = _governing_labels(passage, preceding, year, quote)
    kind = {lab for lab, _ in period_labels(p)} - {"12M"}  # "FY 2025" is checked as a year below
    if kind:
        wanted = next(iter(kind))
        if (wanted, year) in labels:
            return {"12M": f"FY {year}"}.get(wanted, f"{wanted} {year}")
        return None
    # A bare year only when the model gave one ("2025", "FY 2025", "full year 2025", "fiscal 2025"):
    # "Jan-Sep 2025" or "nine months to September 2025" must not become the full year 2025.
    if not re.fullmatch(rf"(?:(?:fy|fiscal(?: year)?|full[- ]year|financial year|year)\s*)?{year}", p, re.I):
        return None
    if any(k != "12M" for k, _ in labels):
        return None  # the passage speaks of a part of that year ("9M 2025"), not the year
    return year if re.search(rf"\b{year}\b", text) else None


def _sentence_with(passage: str, written: str) -> str | None:
    """The passage sentence (or table line) that prints this number, as the passage writes it."""
    target = normalize_text(written)
    for sentence in split_sentences(passage):
        if target in normalize_text(sentence):
            return sentence.strip()[:_MAX_QUOTE]
    return None


def _word_overlap(quote: str, passage: str) -> float:
    words = re.findall(r"[a-z0-9]+", normalize_text(quote))
    if not words:
        return 0.0
    present = set(re.findall(r"[a-z0-9]+", normalize_text(passage)))
    return sum(1 for w in words if w in present) / len(words)


# Words that make the next amount a change, not a level: "decreased by USD 231m",
# "increased 6.4%", "up 9.9%". "to USD 40.7bn" or "amounted to USD 14.2bn" stay levels.
_CHANGE_BEFORE = re.compile(
    r"(?:\bby|\bup|\bdown|\bincreased|\bdecreased|\brose|\bfell|\bgrew|\bdeclined|\bdropped|\bimproved|"
    r"\bdeteriorated|\bgrowth of|\bincrease of|\bdecrease of|\bdecline of|\bplus|\bminus|\bor)"
    r"\s*(?:us\$|[€$£¥]|[a-z]{3})?\s*$")


def _is_change(quote: str, written: str) -> bool:
    """Decided from the text, not the model: the model tends to flag "USD 14.2bn ..., down 9.9%"
    as a change because the sentence mentions one."""
    w = normalize_text(written)
    if w.startswith(("+", "-")) or "percentage point" in w:
        return True
    q = normalize_text(quote)
    i = q.find(w)
    if i < 0:
        return False
    after = q[i + len(w):i + len(w) + 22]
    return bool(_CHANGE_BEFORE.search(q[max(0, i - 30):i])) or after.lstrip().startswith("percentage point")


# Metrics measured over a period (a quarter, nine months, a year), not at a date.
_FLOW_METRICS = {"revenue", "net_income", "ebitda", "ebitda_margin", "operating_margin", "emissions"}


def _quantity_kind(text: str) -> str | None:
    """What a number is counted in, as the text writes it: a percentage, a multiple, a currency."""
    if _PERCENT_RE.search(text):
        return "%"
    if _TIMES_RE.search(text):
        return "x"
    return _currency(text)


def _bracketed(quote: str, written: str) -> bool:
    """ "USD 14.2bn (USD 15.8bn)": the value in brackets after another number is a comparative.

    Decided from the text, not the model, for the same reason as `_is_change`: the model marks
    every number in such a sentence as a comparative, the current one included, and a figure
    marked so is left out of the comparisons `compare_metric` reports.

    Brackets after a number hold other things than last year's value of it. They hold it only
    when both are counted in the same thing: "EUR 2,219.9 million (0.90 times last-twelve-month
    EBITDA)" states a ratio of that debt, not the debt a year earlier.
    """
    q, w = normalize_text(quote), normalize_text(written)
    i = q.find(w)
    if i <= 0 or not q[:i].rstrip().endswith("("):
        return False
    before = q[:i].rstrip()[:-1]
    numbers = list(_NUMBER_RE.finditer(before))
    if not numbers:
        return False
    at = numbers[-1].start()
    words = before[:at].split()
    # The number before the bracket, with the word before it (often the currency) and whatever
    # is written right after it (a scale, a percent sign, "times").
    around = f"{words[-1] if words else ''} {before[at:]}"
    return _quantity_kind(w) == _quantity_kind(around)


# Report lines that sit right next to a number and name a figure AgentOps does not track.
# A number printed under one of them is not the metric the model filed it under: real reports
# write "Adjusted EBIT amounted to EUR 1,470.6 million" and "Ocean delivered an EBIT of USD 1.5bn".
_OTHER_LABELS = ("ebit", "operating profit", "profit before financial items", "gross profit",
                 "capex", "capital expenditure", "invested capital", "direct costs",
                 "operating costs", "free cash flow", "cash flow from operating activities",
                 "equity")
_LABELS: list[tuple[str, str | None]] = sorted(
    [(kw, metric) for metric, spec in METRICS.items() for kw in spec["keywords"]]
    + [(kw, None) for kw in _OTHER_LABELS],
    key=lambda item: -len(item[0]))
_LABEL_RE = re.compile(r"\b(" + "|".join(re.escape(kw) for kw, _ in _LABELS) + r")\b", re.I)
_LABEL_METRIC = dict(_LABELS)


def _is_sentence(quote: str) -> bool:
    """Whether the quote reads as a sentence rather than a table line. The model copies from the
    middle of a sentence too ("delivered an EBITDA and EBIT of USD 2.7bn and USD 1.3bn"), so a
    capital first letter is not required of it."""
    text = quote.strip()
    return is_prose(text[:1].upper() + text[1:])


def _labels_in(quote: str) -> list[tuple[int, str | None]]:
    """(position, metric) of every figure name the quote prints; None for one AgentOps does not
    track, such as EBIT. The longest name matches first, so "EBITDA margin" is not "EBITDA"."""
    return [(m.start(), _LABEL_METRIC[m.group(1).lower()]) for m in _LABEL_RE.finditer(quote)]


def _wrong_metric(metric: str, quote: str, written: str, unit: str) -> str | None:
    """Why the quote does not read this number as the metric the model filed it under.

    The number must be labelled, in the text the model copied, with the metric it is stored as.
    Without this, a column of a flattened table row or the EBIT of a sentence that also names
    EBITDA would be stored as EBITDA, with a value the report never printed for it.
    """
    q = normalize_text(quote)
    labels = _labels_in(q)
    numbers = list(_NUMBER_RE.finditer(q))
    if not labels:
        # A row whose name is long enough to read as a sentence ("A.P. Moller - Maersk
        # consolidated 40,657") still ends on the cell it was copied for.
        if not _is_sentence(quote) or re.search(r"\d[\d,.%]*\s*$", normalize_text(quote)):
            # A table cell or row ("Ocean 26,659 27,486 ...", "Terminals 3,986"): nothing in it
            # says which figure the number is, whatever the column order suggests.
            return (f"the quote names no figure, so it does not say which number "
                    f"is the {METRICS[metric]['label']}")
        return None  # a sentence whose subject is its heading ("Profit increased 10.1%, to ...")
    at = q.find(normalize_text(written))
    rank = sum(1 for n in numbers if n.start() < at) if at >= 0 else None
    if (rank is not None and len(labels) == len(numbers) >= 2
            and labels[-1][0] < numbers[0].start()):
        # "an EBITDA and EBIT of USD 2.7bn and USD 1.3bn, respectively": the number's place in
        # the list names it, so the second value is the EBIT, not a second EBITDA.
        if labels[rank][1] != metric:
            named = _label_name(labels[rank], q)
            return f"the quote reads this number as {named!r}, not as the {METRICS[metric]['label']}"
    if any(found == metric for _, found in labels):
        return None
    for position, found in labels:
        if found is None and unit not in ("%", "x"):
            return (f"the quote reads this number as {_label_name((position, found), q)!r}, "
                    f"not as the {METRICS[metric]['label']}")
        if found is not None and found != metric and _unit_fits(found, unit):
            return (f"the quote names the {METRICS[found]['label']}, "
                    f"not the {METRICS[metric]['label']}")
    return None


def _label_name(label: tuple[int, str | None], quote: str) -> str:
    position, _ = label
    match = _LABEL_RE.match(quote, position)
    return match.group(1) if match else quote[position:position + 20]


# A figure the report gives for an adjusted or underlying measure is not the reported one:
# "Adjusted profit increased 8.2%, to EUR 1,108.9 million" is not the profit of EUR 1,088.2m.
_ADJUSTED_RE = re.compile(r"\b(adjusted|underlying)\b", re.I)


def _adjusted_measure(quote: str, written: str) -> str | None:
    """Why this number is a company's own adjusted measure, not the figure it reports."""
    q = normalize_text(quote)
    at = q.find(normalize_text(written))
    found = _ADJUSTED_RE.search(q[:at] if at >= 0 else q)
    if not found:
        return None
    return (f"the quote reads this number as an {found.group(1).lower()} measure, "
            "not as the figure the report states")


# Words that make the subject of a quote the whole company rather than one of its parts.
_GROUP_SUBJECTS = ("group", "consolidated", "total", "company", "parent")


def _subject_is_a_part(subject: str, entity: str | None) -> bool:
    """Whether the quote's subject is a part of the company rather than the company itself.

    "Group", "A.P. Moller - Maersk consolidated" and the document's own entity are the company;
    its full name ("A.P. Moller - Maersk" for a document about Maersk) is too. Anything else
    ("Ocean", "Managed by Maersk") is one of its parts, whatever the model's `segment` field
    says: a part's figure read as the group's is the mistake that matters here, so a subject
    AgentOps cannot place counts as a part.
    """
    s = normalize_text(subject)
    if not s or s in ("none", "null", "n/a"):
        return False
    if any(re.search(rf"\b{word}\b", s) for word in _GROUP_SUBJECTS):
        return False
    entity_text = normalize_text(entity or "")
    if not entity_text:
        return True
    if s == entity_text or s in entity_text:
        return False
    # The entity with other proper nouns around it is its full name; a lowercase word joins it
    # to something else ("Managed by Maersk", "Transported by Maersk").
    words = re.findall(r"[^\W\d_]+", subject)
    return not (re.search(rf"\b{re.escape(entity_text)}\b", s) and words
                and all(word[:1].isupper() for word in words))


def _unnamed_subject(subject: str, quote: str, part: bool) -> str | None:
    """Why the text the model copied does not support reading this number as the subject's.

    A segment, division or brand the model names must be named in that text. And a line that is
    not a sentence and prints more than one number must name whose figure it is, because
    nothing else in it does: "Total revenue 26,659 11,139 3,986 1,119 -2,246 40,657" is the
    group's row only in its last column.
    """
    if not subject or normalize_text(subject) in normalize_text(quote):
        return None
    if part:
        return f"the quote does not say it is about {subject!r}"
    if not _is_sentence(quote) and len(_NUMBER_RE.findall(normalize_text(quote))) > 1:
        return f"the quote prints several numbers and does not say which one is {subject!r}'s"
    return None


def _segment_flag(segment: Any, entity: str | None) -> bool:
    if not segment or not isinstance(segment, str):
        return False
    s = segment.strip().lower()
    if s in {"", "group", "total", "consolidated", "company", "none", "null", "n/a"}:
        return False
    return not (entity and s in entity.lower())


def preceding_text_lookup(db) -> Callable[[Any], str]:
    """Text above a passage (up to 1,500 characters), read from the database.

    A passage at the top of a page continues the previous page, so the end of that page counts
    too ("Highlights for the nine months ended September 2025:" at the foot of page 1).
    """
    pages: dict[tuple[str, int], str] = {}

    def page_text(document_id: str, number: int) -> str:
        if (document_id, number) not in pages:
            page = db.get_page(document_id, number) if number >= 1 else None
            pages[(document_id, number)] = page["text"] if page else ""
        return pages[(document_id, number)]

    def lookup(ev) -> str:
        chunk = db.get_chunk(ev.passage.chunk_id)
        if not chunk:
            return ""
        doc, number = ev.passage.document_id, ev.passage.page_number
        above = page_text(doc, number)[:chunk["char_start"]]
        if len(above) < 1500:
            above = page_text(doc, number - 1)[-(1500 - len(above)):] + "\n" + above
        return above[-1500:]

    return lookup


def verify_llm_figures(items: list[Any], pool: EvidencePool, documents: dict[str, dict],
                       preceding: Callable[[Any], str] | None = None) -> tuple[list[dict], list[dict]]:
    """Check the model's proposed figures; return (accepted figure dicts, rejected with reasons)."""
    accepted: list[dict] = []
    rejected: list[dict] = []
    seen: set[tuple] = set()

    def reject(item: Any, reason: str) -> None:
        rejected.append({"item": item if isinstance(item, dict) else str(item)[:200], "reason": reason})

    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            reject(item, "not an object")
            continue
        ev = pool.get(str(item.get("evidence_id", "")).strip())
        metric = str(item.get("metric", "")).strip().lower()
        quote = str(item.get("quote") or "")[:_MAX_QUOTE]
        written = str(item.get("as_written") or "").strip()
        if ev is None:
            reject(item, "unknown evidence id")
            continue
        if metric not in METRICS:
            reject(item, f"unknown metric {metric!r}")
            continue
        passage = ev.passage.text
        if not written or normalize_text(written) not in normalize_text(quote or written):
            reject(item, "number as written is not in the quote")
            continue
        if not quote or normalize_text(quote) not in normalize_text(passage):
            # The model often tidies the text ("last-twelve-month" for the PDF's
            # "last-twelvemonth"). Accepted only if the number is printed in the passage and
            # the quote's words are nearly all there; the passage's own sentence then replaces it.
            own = _sentence_with(passage, written)
            if own is None or _word_overlap(quote, passage) < 0.85:
                reject(item, "quote is not in the cited passage")
                continue
            quote = own
        w = normalize_text(written)
        number = _NUMBER_RE.search(w)
        value = parse_number(number.group(0).strip("()")) if number else None
        if value is None:
            reject(item, "no number in the value as written")
            continue
        if number.group(0).startswith("(") and number.group(0).endswith(")"):
            value = -abs(value)  # accounting negative "(2,581)"

        # Unit and value are computed here from what is printed, never taken from the model.
        if _PERCENT_RE.search(written):
            unit = "%"
        elif _TIMES_RE.search(written) or metric == "leverage":
            unit = "x"
        else:
            context = str(item.get("unit_context") or "")
            currency = _currency(written) or _currency(context)
            scale = _scale(_CURRENCY_RE.sub(" ", w[number.end():].upper()).lower())
            if scale is None and context:
                # A table cell ("14,206") takes the table's stated unit ("Amounts in USD million"),
                # but only if the passage, or the page text just above it, really states it.
                around = normalize_text((preceding(ev)[-600:] if preceding else "") + " " + passage)
                if normalize_text(context) in around or (
                        currency and re.search(rf"{currency.lower()}\s*(?:m|mn|million)\b|in\s+[€$]\s?m\b",
                                               around)):
                    scale = _scale(context) or 1.0
            if currency is None or scale is None:
                reject(item, "currency or scale is not printed with the number or its table")
                continue
            value *= scale
            unit = f"{currency} million"
        if not _unit_fits(metric, unit):
            reject(item, f"unit {unit!r} does not fit {metric}")
            continue
        mislabelled = _wrong_metric(metric, quote, written, unit) or _adjusted_measure(quote, written)
        if mislabelled:
            reject(item, mislabelled)
            continue

        doc = documents.get(ev.passage.document_id, {})
        entity = doc.get("entity")
        subject = str(item.get("subject") or "").strip()[:60]
        part = _subject_is_a_part(subject, entity)
        unnamed = _unnamed_subject(subject, quote, part)
        if unnamed:
            reject(item, unnamed)
            continue
        above = preceding(ev) if preceding else ""
        period = normalize_period(item.get("period"), passage, above, quote)
        if metric in _FLOW_METRICS and period and re.fullmatch(r"\d{1,2} [A-Z][a-z]{2} \d{4}", period):
            # Revenue "at 30 Sep 2025" is the nine months (or quarter) ending then: use the
            # passage's own period label for that year, or none.
            year = period[-4:]
            labels = sorted(k for k, y in _governing_labels(passage, above, year, quote) if k != "12M")
            period = f"{labels[0]} {year}" if len(labels) == 1 else None
        fig = Figure(
            metric=metric, metric_label=METRICS[metric]["label"], value=round(value, 6), unit=unit,
            period=period, is_change=_is_change(quote, written), keyword=metric.replace("_", " "),
            sentence=quote.strip(), raw=written, evidence_id=ev.id,
            document_id=ev.passage.document_id, filename=ev.passage.filename,
            page_number=ev.passage.page_number, entity=entity,
            is_forecast=bool(item.get("is_forecast")),
            is_segment=part or _segment_flag(item.get("segment"), entity),
            is_comparative=_bracketed(quote, written),
        ).to_dict()
        fig["source"] = "llm"
        if item.get("period") and period is None:
            fig["period_note"] = f"period {str(item.get('period'))[:30]!r} is not written in the passage"
        key = (fig["document_id"], metric, fig["value"], unit, period, fig["is_change"],
               fig["is_forecast"], fig["is_segment"], fig["is_comparative"])
        if key in seen:
            continue
        seen.add(key)
        accepted.append(fig)
    return accepted, rejected


def merge_figures(llm: list[dict], pattern: list[dict]) -> list[dict]:
    """Checked model figures, plus every pattern figure the model did not also report.

    The model sees a limited number of passages and may skip figures; dropping the pattern
    figures of a metric it touched once would lose values (and contradictions) found before.
    When both report the same value for the same document and metric, the model's version
    is kept, because its period was checked against the passage and the section heading.
    """
    def same(a: dict, b: dict) -> bool:
        return (a["document_id"] == b["document_id"] and a["metric"] == b["metric"]
                and a["unit"] == b["unit"]
                and abs(a["value"] - b["value"]) <= 0.005 * max(abs(a["value"]), abs(b["value"]), 1e-9))

    rest = [{**f, "source": f.get("source", "pattern")} for f in pattern
            if not any(same(f, g) for g in llm)]
    return llm + rest
