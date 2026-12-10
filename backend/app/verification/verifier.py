"""Evidence verification: every claim is checked against what was actually retrieved.

The verifier is deterministic and provider-independent: it gives the same answer
in demo mode and with a real LLM. For each finding it checks:

1. **Citation validity** — every cited evidence id must exist in the evidence pool
   (i.e. was really retrieved). Invalid ids are removed and reported.
2. **Number support** — every number in the statement must appear in the cited
   passages, or in the output of a cited tool result (for calculations).
3. **Term support** — the share of the statement's content words found in the
   cited passages (light stemming, stop words and generic report words removed).
4. **Number co-location** — when a claim has two or more numbers (e.g. a value and
   a year), at least one cited sentence must contain all of them; otherwise the
   numbers may have been recombined from different statements.
5. **Polarity** — a claim containing a negation ("not", "no", "never"...) must
   match a cited sentence that is also negated, and vice versa.

Sentences flagged as possible prompt injection are removed from the evidence text
before any check, so instruction-like text inside a document can never be the
support for a claim.

Status rules:

* Any number that cannot be found in the cited sources makes the claim
  unsupported: invented figures are the most damaging error in a research report.
* fact / interpretation: verified if term support >= 0.6 (0.5 for
  interpretations); partially supported if >= 0.35; otherwise unsupported.
* analysis: needs at least one successful tool result; its numbers must come from
  the tool output or the cited evidence.
* A co-location or polarity mismatch caps a fact / interpretation at
  "partially supported" (it is then excluded from the main findings).

Unsupported findings are excluded from the report body and listed separately.
This is a lexical check, not a proof of truth: it catches invented numbers,
invented citations and claims unrelated to their sources, but it cannot judge
synonyms, antonyms ("increased" vs "reduced") or a swapped single word. The
measured error profile is in data/evaluation/results/.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from app.core.security import scan_for_injection
from app.rag.context import EvidencePool
from app.rag.text import content_terms, extract_numbers, fold, parse_number, split_sentences, tokenize
from app.schemas.research import Citation, Finding, VerifiedFinding
from app.tools.registry import ToolResult

GENERIC_TERMS = {
    content_terms(w)[0] for w in (
        "report reports reported document documents state states stated note notes according "
        "mention mentions describe describes indicate indicates show shows source sources "
        "figure figures value values cite cited data analysis analyst group company "
        "following passage page also overall discuss discussed discusses selected select appear "
        "appears mention mentioned raise raised several first period"
    ).split() if content_terms(w)
}

NEGATIONS = {"not", "no", "never", "none", "without", "neither", "nor", "cannot", "nothing",
             "didn", "doesn", "isn", "wasn", "aren", "weren", "hasn", "haven", "won"}

VERIFIED_THRESHOLD = 0.6
INTERPRETATION_THRESHOLD = 0.5
PARTIAL_THRESHOLD = 0.35


def _numbers_from(obj: Any) -> Iterable[float]:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield float(obj)
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from _numbers_from(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _numbers_from(value)
    elif isinstance(obj, str):
        yield from extract_numbers(obj)


def _close(a: float, b: float) -> bool:
    """Numbers match if equal up to rounding. Whole numbers (years, counts) must be equal:
    a relative tolerance would otherwise accept 2026 for 2027."""
    if a.is_integer() and b.is_integer():
        return a == b
    return abs(a - b) <= 0.051 or (b != 0 and abs(a - b) / abs(b) <= 0.001)


_NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
_ABBREVIATIONS = [
    (re.compile(r"\b(\d{1,2})\s?M(?=\s?(?:19|20)\d{2}\b)"), r"\1 months"),     # 9M 2025
    (re.compile(r"(\d)\s?(?:bn|b)\b", re.I), r"\1 billion"),                     # €2.3bn
    (re.compile(r"(\d)\s?(?:M|mn|m)\b"), r"\1 million"),                         # €32,323M
    (re.compile(r"\bH1\b"), "first half"), (re.compile(r"\bH2\b"), "second half"),
    (re.compile(r"(\d)\s*(?:per\s?cent|percent)\b", re.I), r"\1%"),                    # 11.4 percent
] + [(re.compile(rf"\b{m[:3]}\b\.?", re.I), m) for m in (
    "january february march april may june july august september october november december").split()]


_PERIOD_IN_CLAIM = re.compile(
    r"\b(?:(?:19|20)\d{2}|H[12]|Q[1-4]|FY|first half|second half|\d{1,2} months|quarter|year[- ]end)\b", re.I)


_PERIOD_PARTS = re.compile(r"\b\d{1,2}\s?[-\u2010-\u2015 ]?\s?months?\b|\b\d{1,2}M\b", re.I)


# ---- Tables flattened into text ----------------------------------------------------------
# A PDF table becomes one line: "In €M 9M 2024 9M 2025 ... Revenue 32,543 32,323 +3.2%".
# The header gives the column periods; a row is a label followed by one value per column.
_P = r"(?:Q[1-4]|H[12]|FY|\d{1,2}M)"
_Y = r"(?:19|20)\d{2}"
_COMBINED_HEADER = re.compile(rf"(?:\b{_P}\s?{_Y}\b\s+){{1,}}\b{_P}\s?{_Y}\b")
_PREFIX_RUN = re.compile(rf"(?:\b{_P}\b\s+)+\b{_P}\b")
_YEAR_RUN = re.compile(rf"(?:\b{_Y}\b\s+)+\b{_Y}\b")
_CELL = re.compile(r"^[−-]?\(?\d{1,3}(?:,\d{3})*(?:\.\d+)?\)?%?$|^[−-]?\d+(?:\.\d+)?%?$")


def _table_text(sentence: str) -> str:
    return re.sub(r"(\d)\. (\d)", r"\1.\2", sentence)  # "18. 9%" -> "18.9%" (PDF spacing)


def table_columns(sentence: str) -> list[str] | None:
    """Column periods of a flattened table header, e.g. ["9M 2024", "9M 2025"]."""
    text = _table_text(sentence)
    combined = _COMBINED_HEADER.search(text)
    if combined:
        return [re.sub(r"\s+", " ", c) for c in re.findall(rf"{_P}\s?{_Y}", combined.group(0))]
    prefixes = _PREFIX_RUN.search(text)
    if prefixes:
        years = _YEAR_RUN.search(text, prefixes.end())
        if years and len(years.group(0).split()) == len(prefixes.group(0).split()):
            return [f"{a} {b}" for a, b in zip(prefixes.group(0).split(), years.group(0).split(), strict=True)]
    return None


def table_periods_of(value: float, sentence: str) -> list[str]:
    """Column period of every occurrence of `value` in a row of the sentence's table."""
    columns = table_columns(sentence)
    if not columns:
        return []
    tokens = _table_text(sentence).split()
    found: list[str] = []
    i = 0
    while i < len(tokens):
        if not _CELL.match(tokens[i]):
            i += 1
            continue
        run = []
        while i < len(tokens) and _CELL.match(tokens[i]):
            run.append(tokens[i])
            i += 1
        cols = columns
        if len(columns) == 2 * len(run) and columns[:len(run)] == columns[len(run):]:
            cols = columns[:len(run)]  # two tables side by side with the same columns
        if len(run) != len(cols):
            continue  # not a full row: the column cannot be told
        for cell, col in zip(run, cols, strict=True):
            number = parse_number(cell.strip("()%").replace("−", "-"))
            if number is not None and _close(value, number):
                found.append(col)
    return found


def _claim_periods(statement: str) -> tuple[set[str], set[str]]:
    """Years and period kinds a claim states: ({"2025"}, {"9M"})."""
    text = normalize_for_matching(statement)
    years = set(re.findall(rf"\b{_Y}\b", text))
    kinds = set()
    for pattern, kind in ((r"\b9 months?\b|\b9M\b", "9M"), (r"\b6 months?\b|\bfirst half\b|\bH1\b", "H1"),
                          (r"\bthird quarter\b|\bQ3\b", "Q3"), (r"\bsecond quarter\b|\bQ2\b", "Q2"),
                          (r"\bfirst quarter\b|\bQ1\b", "Q1"), (r"\bfourth quarter\b|\bQ4\b", "Q4"),
                          (r"\bfull[- ]year\b|\bFY\b|\b12 months\b", "12M")):
        if re.search(pattern, text, re.I):
            kinds.add(kind)
    return years, kinds


_LABEL_RE = re.compile(
    r"\b(Q[1-4]|H[12]|FY|\d{1,2}\s?M|\d{1,2}\s?months?|(?:first|second|third|fourth) quarter|"
    r"first half|second half|full[- ]year|(?:first )?(?:nine|six|twelve) months)"
    r"(?:\s+(?:of|ended|to|in))?\s+((?:19|20)\d{2})\b", re.I)
_LABEL_KIND = {"first quarter": "Q1", "second quarter": "Q2", "third quarter": "Q3",
               "fourth quarter": "Q4", "first half": "H1", "second half": "H2", "full year": "12M",
               "full-year": "12M", "fy": "12M", "nine months": "9M", "first nine months": "9M",
               "six months": "H1", "first six months": "H1", "twelve months": "12M",
               "first twelve months": "12M"}


_MONTHS_ENDED_RE = re.compile(
    r"\b(three|six|nine|twelve|3|6|9|12)[- ]months?\s+(?:period\s+)?ended\s+(?:\d{1,2}(?:st|nd|rd|th)?\s+)?"
    r"[A-Za-z]+\.?\s*(?:\d{1,2}(?:st|nd|rd|th)?,?\s*)?((?:19|20)\d{2})\b", re.I)
_MONTH_RANGE_RE = re.compile(
    r"\bjan(?:uary)?\.?\s*[-–‐/]\s*(mar|jun|sep|dec)[a-z]*\.?\s*((?:19|20)\d{2})\b", re.I)
_RANGE_KIND = {"mar": "Q1", "jun": "H1", "sep": "9M", "dec": "12M"}
_COUNT_KIND = {"three": "3M", "3": "3M", "six": "H1", "6": "H1", "nine": "9M", "9": "9M",
               "twelve": "12M", "12": "12M"}


def label_matches(text: str) -> list[tuple[int, str, str]]:
    """(position, kind, year) of every period label in the text, in reading order.

    "Q3 2025", "9M 2025", "first nine months of 2025", "nine months ended 30 September 2025",
    "Jan-Sep 2025" all give a kind ("Q3", "9M", ...) and a year.
    """
    out = []
    for m in _LABEL_RE.finditer(text):
        raw = re.sub(r"\s+", " ", m.group(1).strip().lower())
        number = re.match(r"^(\d{1,2}) ?(?:m|months?)$", raw)
        if number:
            kind = {"6": "H1", "12": "12M"}.get(number.group(1), number.group(1) + "M")
        else:
            kind = _LABEL_KIND.get(raw, raw.upper())
        out.append((m.start(), kind, m.group(2)))
    for m in _MONTHS_ENDED_RE.finditer(text):
        out.append((m.start(), _COUNT_KIND[m.group(1).lower()], m.group(2)))
    for m in _MONTH_RANGE_RE.finditer(text):
        out.append((m.start(), _RANGE_KIND[m.group(1).lower()[:3]], m.group(2)))
    return sorted(out)


def period_labels(text: str) -> set[tuple[str, str]]:
    """Period labels written with their year: {("9M", "2025"), ("Q3", "2025")}."""
    return {(kind, year) for _, kind, year in label_matches(text)}


def label_mismatch(statement: str, values: list[float], sentences: list[str],
                   passage_labels: dict[str, set[tuple[str, str]]]) -> str | None:
    """The claim says "Q3 2025" but the text around the value only speaks of "9M 2025".

    A sentence's own period labels decide; a sentence without one takes the labels of its
    passage (a section heading such as "Financial review 9M 2025"). Only labels of the claim's
    year count, and the check is skipped when nothing around the value names a period.
    """
    years, kinds = _claim_periods(statement)
    if not years or not kinds or not values:
        return None
    holding = [sent for sent in sentences
               if all(any(_close(v, a) for a in extract_numbers(sent)) for v in values)]
    seen: set[str] = set()
    for sent in holding:
        labels = {lab for lab in period_labels(sent) if lab[1] in years}
        if not labels:
            labels = {lab for lab in passage_labels.get(sent, set()) if lab[1] in years}
        if not labels or any(kind in kinds for kind, _ in labels):
            return None  # nothing to contradict the claim, or the claim's period is there
        seen.update(f"{k} {y}" for k, y in labels)
    if not seen:
        return None
    return (f"Period mismatch: the cited text gives this figure under {' / '.join(sorted(seen))}, "
            f"not the period the claim states.")


def column_mismatch(statement: str, values: list[float], sentences: list[str]) -> str | None:
    """A value the claim assigns to one period but that the cited table puts in another column."""
    years, kinds = _claim_periods(statement)
    if not years and not kinds:
        return None
    for value in values:
        located = [col for sent in sentences for col in table_periods_of(value, sent)]
        if not located:
            continue
        def fits(col: str) -> bool:
            kind, _, year = col.rpartition(" ")
            kind = {"FY": "12M"}.get(kind, kind)
            return (not years or year in years) and (not kinds or not kind or kind in kinds)
        if not any(fits(col) for col in located):
            return (f"Column mismatch: in the cited table, {value:,.10g} is under "
                    f"{' / '.join(sorted(set(located)))}, not the period the claim states.")
    return None


def _is_year(value: float) -> bool:
    return value.is_integer() and 1900 <= value <= 2100


def _years(text: str) -> set[str]:
    return set(re.findall(r"\b(?:19|20)\d{2}\b", text))


def normalize_for_matching(text: str) -> str:
    """Make "€32,323M ... 9M 2025" and "EUR 32,323 million ... nine months of 2025" comparable."""
    text = text.replace("€", " EUR ").replace("£", " GBP ").replace("US$", " USD ").replace("$", " USD ")
    for pattern, repl in _ABBREVIATIONS:
        text = pattern.sub(repl, text)
    return re.sub(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b",
                  lambda m: _NUMBER_WORDS[m.group(1).lower()], text, flags=re.I)


def support_score(statement: str, evidence_text: str) -> tuple[float, list[str]]:
    statement = normalize_for_matching(statement)
    terms = [t for t in dict.fromkeys(content_terms(statement)) if t not in GENERIC_TERMS]
    if not terms:
        return 1.0, []
    available = set(content_terms(normalize_for_matching(evidence_text)))
    missing = [t for t in terms if t not in available]
    return round(1 - len(missing) / len(terms), 3), missing


def clean_sentences(text: str) -> list[str]:
    """Evidence sentences with any instruction-like (possible injection) sentence removed."""
    return [s for s in split_sentences(text) if not scan_for_injection(s).flagged]


def is_negated(text: str) -> bool:
    return any(t in NEGATIONS for t in tokenize(text, drop_stop_words=False))


def best_sentence(statement: str, sentences: list[str]) -> str | None:
    best, best_score = None, 0.0
    for sentence in sentences:
        score, _ = support_score(statement, sentence)
        if score > best_score:
            best, best_score = sentence, score
    return best


def best_quote(statement: str, text: str, max_len: int = 320) -> str:
    claim = set(content_terms(statement))
    best, best_score = "", -1.0
    for sentence in split_sentences(text):
        terms = set(content_terms(sentence))
        score = len(claim & terms) / (len(terms) ** 0.5 or 1)
        if score > best_score:
            best, best_score = sentence, score
    best = best or text
    return best if len(best) <= max_len else best[: max_len - 1].rstrip() + "…"


@dataclass
class VerificationSummary:
    total: int = 0
    verified: int = 0
    partially_supported: int = 0
    unsupported: int = 0
    with_valid_citation: int = 0
    invalid_citations_removed: int = 0
    flagged_sources_cited: int = 0
    details: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        total = self.total or 1
        return {
            "total_findings": self.total,
            "verified": self.verified,
            "partially_supported": self.partially_supported,
            "unsupported": self.unsupported,
            "citation_coverage": round(self.with_valid_citation / total, 3) if self.total else None,
            "evidence_support_rate": round(self.verified / total, 3) if self.total else None,
            "invalid_citations_removed": self.invalid_citations_removed,
            "flagged_sources_cited": self.flagged_sources_cited,
        }


class EvidenceVerifier:
    def __init__(self, pool: EvidencePool, tool_results: list[ToolResult],
                 document_context: dict[str, str] | None = None) -> None:
        """`document_context` maps document id -> "filename title entity": names that a
        claim may use to say WHICH document or organisation a cited passage belongs to."""
        self.pool = pool
        self.tools = {t.id: t for t in tool_results}
        self.document_context = document_context or {}

    def verify(self, finding: Finding) -> VerifiedFinding:
        issues: list[str] = []
        valid_ids, invalid_ids = [], []
        for eid in dict.fromkeys(finding.evidence_ids):
            (valid_ids if self.pool.get(eid) else invalid_ids).append(eid)
        if invalid_ids:
            issues.append(f"Removed citation(s) to evidence that was never retrieved: "
                          f"{', '.join(invalid_ids)}.")
        evidence = [self.pool.get(e) for e in valid_ids]
        flagged = [e.id for e in evidence if e and e.passage.injection_flag]
        if flagged:
            issues.append(f"Cites passage(s) flagged as possible prompt injection: {', '.join(flagged)}.")
        sentences: list[str] = []
        passage_years: dict[str, set[str]] = {}  # years stated anywhere in a sentence's passage
        passage_labels: dict[str, set[tuple[str, str]]] = {}  # "9M 2025"-style labels likewise
        for e in evidence:
            if not e:
                continue
            own = clean_sentences(e.passage.text)
            years = _years(" ".join(own))
            labels = period_labels(e.passage.text)
            for sent in own:
                sentences.append(sent)
                passage_years.setdefault(sent, set()).update(years)
                passage_labels.setdefault(sent, set()).update(labels)
        evidence_text = "\n".join(sentences)
        metadata_text = " ".join(self.document_context.get(e.passage.document_id, "")
                                 for e in evidence if e)

        ok_tools = [self.tools[t] for t in finding.tool_result_ids if t in self.tools and self.tools[t].ok]
        bad_tools = [t for t in finding.tool_result_ids if t not in self.tools or not self.tools[t].ok]
        if bad_tools:
            issues.append(f"Tool result(s) unavailable or failed: {', '.join(bad_tools)}.")

        available_numbers = list(extract_numbers(evidence_text))
        for tool in ok_tools:
            available_numbers.extend(_numbers_from(tool.output))
        claim_numbers = extract_numbers(finding.statement)
        missing_numbers = [n for n in claim_numbers
                           if not any(_close(n, a) for a in available_numbers)]
        if missing_numbers:
            issues.append("Number(s) not found in the cited sources: "
                          + ", ".join(f"{n:g}" for n in missing_numbers) + ".")

        tool_text = " ".join(str(t.output.get("label") or "") for t in ok_tools if t.output)
        score, missing_terms = support_score(finding.statement,
                                             f"{evidence_text} {tool_text} {metadata_text}")

        if finding.kind == "analysis":
            if not ok_tools:
                status = "unsupported"
                issues.append("Analysis finding without a successful tool result.")
            elif missing_numbers:
                status = "unsupported"
            else:
                status = "verified"
        else:
            threshold = INTERPRETATION_THRESHOLD if finding.kind == "interpretation" else VERIFIED_THRESHOLD
            if not evidence:
                status = "unsupported"
                issues.append("No valid citation.")
            elif missing_numbers:
                status = "unsupported"
            elif score >= threshold:
                status = "verified"
            elif score >= PARTIAL_THRESHOLD:
                status = "partially_supported"
            else:
                status = "unsupported"
            if status == "verified":
                status = self._consistency(finding.statement, claim_numbers, sentences, issues,
                                           passage_years, passage_labels)
            if status != "verified" and missing_terms:
                issues.append("Terms not found in the cited sources: "
                              + ", ".join(missing_terms[:8]) + ".")

        citations = [
            Citation(
                evidence_id=e.id, document_id=e.passage.document_id, filename=e.passage.filename,
                page_number=e.passage.page_number, chunk_id=e.passage.chunk_id,
                quote=best_quote(finding.statement, e.passage.text),
            )
            for e in evidence if e
        ]
        return VerifiedFinding(
            **finding.model_dump(exclude={"evidence_ids"}),
            evidence_ids=valid_ids,
            status=status,
            support_score=score,
            issues=issues,
            citations=citations,
        )

    @staticmethod
    def _consistency(statement: str, claim_numbers: list[float], sentences: list[str],
                     issues: list[str], passage_years: dict[str, set[str]] | None = None,
                     passage_labels: dict[str, set[tuple[str, str]]] | None = None) -> str:
        """Co-location, period and polarity checks for a claim that passed term and number support."""
        claim_values = [n for n in extract_numbers(_PERIOD_PARTS.sub(" ", statement)) if not _is_year(n)]
        mismatch = column_mismatch(statement, claim_values, sentences)
        if mismatch:
            issues.append(mismatch)
            return "unsupported"
        mismatch = label_mismatch(statement, claim_values, sentences, passage_labels or {})
        if mismatch:
            issues.append(mismatch)
            return "partially_supported"
        # Numbers that only name a period ("9-month", "9M") are not figures to locate.
        figure_numbers = extract_numbers(_PERIOD_PARTS.sub(" ", statement))
        values = [n for n in figure_numbers if not _is_year(n)]
        claim_years = {str(int(n)) for n in figure_numbers if _is_year(n)}
        if values and not _PERIOD_IN_CLAIM.search(normalize_for_matching(statement)):
            holding = [sent for sent in sentences
                       if any(_close(v, a) for v in values for a in extract_numbers(sent))]
            if holding and all(len(_years(sent)) >= 2 for sent in holding):
                issues.append("Period unclear: the cited text reports several periods side by side "
                              "and the claim does not say which one.")
                return "partially_supported"
        if len(values) + len(claim_years) > 1:
            # The figures must sit in one sentence. A year must be that sentence's year when the
            # sentence states one ("matures in March 2027" cannot support "March 2026"). A sentence
            # without a year (a bullet under a "9M 2025" heading) may take it from its passage, but
            # only when that passage states a single year, so a year is never borrowed by guesswork.
            context = passage_years or {}

            def year_ok(sent: str) -> bool:
                own = _years(sent)
                if own:
                    return claim_years <= own
                around = context.get(sent, set())
                return not claim_years or (len(around) == 1 and claim_years <= around)

            together = [sent for sent in sentences
                        if all(any(_close(n, a) for a in extract_numbers(sent)) for n in values)]
            if not together or not any(year_ok(sent) for sent in together):
                issues.append("The claim's numbers do not appear together in any cited sentence.")
                return "partially_supported"
        # Polarity: compare with every sentence that supports the claim on its own.
        supporting = [s for s in sentences if support_score(statement, s)[0] >= PARTIAL_THRESHOLD]
        if not supporting:
            best = best_sentence(statement, sentences)
            supporting = [best] if best else []
        if supporting:
            negations = [is_negated(s) for s in supporting]
            if is_negated(statement) and not any(negations):
                issues.append("Negation mismatch: the claim is negated but no supporting sentence is.")
                return "partially_supported"
            if not is_negated(statement) and all(negations):
                issues.append("Negation mismatch: every supporting sentence is negated but the claim is not.")
                return "partially_supported"
        return "verified"

    def verify_all(self, findings: list[Finding]) -> tuple[list[VerifiedFinding], VerificationSummary]:
        summary = VerificationSummary()
        results = []
        for finding in findings:
            checked = self.verify(finding)
            results.append(checked)
            summary.total += 1
            if checked.status == "verified":
                summary.verified += 1
            elif checked.status == "partially_supported":
                summary.partially_supported += 1
            else:
                summary.unsupported += 1
            if checked.citations or (checked.kind == "analysis" and checked.tool_result_ids):
                summary.with_valid_citation += 1
            summary.invalid_citations_removed += len(finding.evidence_ids) - len(checked.evidence_ids)
            if any("prompt injection" in i for i in checked.issues):
                summary.flagged_sources_cited += 1
        return results, summary


def filter_unsupported_sentences(text: str, allowed_numbers: list[float]) -> tuple[str, list[str]]:
    """Drop narrative sentences whose numbers do not come from verified findings."""
    kept, dropped = [], []
    for sentence in split_sentences(text):
        numbers = extract_numbers(sentence)
        if numbers and not all(any(_close(n, a) for a in allowed_numbers) for n in numbers):
            dropped.append(sentence)
        else:
            kept.append(sentence)
    return " ".join(kept), dropped


def unnamed_figure_sentences(text: str, entities: list[str]) -> tuple[str, list[str]]:
    """Drop summary sentences that give figures without saying which company they belong to.

    With several documents, "Net financial debt was EUR 2,219.9 million" is ambiguous; the
    sentence must name an entity (years and the document count do not make a figure).
    """
    names = [fold(e) for e in entities if e]
    kept, dropped = [], []
    for sentence in split_sentences(text):
        figures = [n for n in extract_numbers(sentence) if not _is_year(n)]
        if figures and not any(name in fold(sentence) for name in names):
            dropped.append(sentence)
        else:
            kept.append(sentence)
    return " ".join(kept), dropped


_STATUS_RANK = {"verified": 0, "partially_supported": 1, "unsupported": 2}


def label_and_dedupe(findings: list[VerifiedFinding], documents: list[dict]) -> list[VerifiedFinding]:
    """Make multi-document findings say which company they are about, and drop repeats.

    * With two or more documents, a finding whose citations all come from one document and whose
      statement names neither that document's entity nor its file gets "<Entity>: " in front.
      This runs after verification, so it never changes what was checked.
    * Two kept findings citing the same document(s) with the same figures (years aside) say the
      same thing ("Net financial debt ... €2,219.9 million" and "Amadeus: net debt was EUR
      2,219.9 million"): the better supported one stays, the one naming the entity on ties.
    """
    by_id = {d["id"]: d for d in documents}
    out: list[VerifiedFinding] = []
    for f in findings:
        doc_ids = {c.document_id for c in f.citations}
        if len(documents) > 1 and len(doc_ids) == 1 and f.status != "unsupported":
            # (a rejected claim is shown exactly as the model drafted it)
            doc = by_id.get(next(iter(doc_ids)), {})
            entity = (doc.get("entity") or "").strip()
            if entity and fold(entity) not in fold(f.statement):
                f = f.model_copy(update={"statement": f"{entity}: {f.statement}"})
        out.append(f)

    def key(f: VerifiedFinding):
        values = sorted(round(n, 4) for n in extract_numbers(f.statement) if not _is_year(n))
        docs = sorted({c.document_id for c in f.citations})
        return (tuple(docs), tuple(values)) if values and docs and f.status != "unsupported" else None

    best: dict[tuple, VerifiedFinding] = {}
    for f in out:
        k = key(f)
        if k is None:
            continue
        current = best.get(k)
        rank = (_STATUS_RANK[f.status], 0 if ":" in f.statement[:40] else 1)
        if current is None or rank < (_STATUS_RANK[current.status],
                                      0 if ":" in current.statement[:40] else 1):
            best[k] = f
    return [f for f in out if key(f) is None or best[key(f)] is f]


ABSENCE_RE = re.compile(
    r"\b(?:does|do|did)\s+not\s+(?:provide|disclose|report|give|include|state|mention|contain)\b"
    r"|\b(?:is|are|was|were)\s+not\s+(?:provided|disclosed|reported|given|included|stated|mentioned|found|available)\b"
    r"|\bno\s+(?:\w+\s+){0,3}(?:figures?|data|values?|information)\s+(?:is|are|was|were)\s+(?:provided|disclosed|reported|given|available)\b"
    r"|\black(?:s|ing)?\s+(?:any\s+)?(?:\w+\s+){0,3}(?:figures?|data|metrics?|information)\b"
    r"|\bonly\b[^.]{0,60}\b(?:is|are)\s+(?:disclosed|provided|reported|given)\b"
    r"|\b(?:is|are)\s+(?:absent|missing)\b|\bleaving\b[^.]{0,60}\babsent\b"
    r"|\b(?:provides?|gives?|contains?|includes?|offers?)\s+only\b"
    r"|\bgaps?\s+(?:remain|exist|persist)\b|\bonly\s+(?:through|via)\b",
    re.I)


def absence_sentences(text: str) -> tuple[str, list[str]]:
    """Split off summary sentences that claim something is absent from the documents.

    No passage can support "the report does not provide X", and a model writing the summary
    from a few retrieved passages often gets it wrong. The report's "Missing information"
    section, built from the figure extraction, says what was not found.
    """
    kept, dropped = [], []
    for sentence in split_sentences(text):
        (dropped if ABSENCE_RE.search(sentence) else kept).append(sentence)
    return " ".join(kept), dropped
