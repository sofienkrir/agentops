"""Deterministic extraction of financial and operational figures from passages.

Pattern-based, transparent and testable: for each number in a sentence, the
nearest preceding metric keyword (within a window) names the metric; currency,
scale ("million"), unit ("%", "x") and period ("2025", "H1 2025") are read from
the surrounding words. Every figure keeps the exact sentence and evidence id it
came from, so it can always be cited and checked.

Limitations (documented, by design): it reads common report phrasing such as
"Revenue reached EUR 412.6 million in 2025"; tables flattened into text, unusual
wording or figures stated before the metric name may be missed. Missed figures
are reported as missing information, never guessed.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass

from app.core.security import scan_for_injection
from app.rag.text import parse_number, split_sentences

METRICS: dict[str, dict] = {
    "revenue": {"label": "Revenue", "keywords": ["revenue", "revenues", "net sales"]},
    "net_income": {"label": "Net income",
                   "keywords": ["net income", "net profit", "net result", "profit after tax"]},
    "ebitda": {"label": "EBITDA", "keywords": ["ebitda"]},
    "ebitda_margin": {"label": "EBITDA margin", "keywords": ["ebitda margin"]},
    "operating_margin": {"label": "Operating margin", "keywords": ["operating margin", "ebit margin"]},
    "net_debt": {"label": "Net debt",
                 "keywords": ["net debt", "net financial debt", "net financial indebtedness"]},
    "leverage": {"label": "Net debt to EBITDA",
                 "keywords": ["net debt to ebitda", "leverage ratio", "net leverage", "leverage"]},
    "cash": {"label": "Cash and equivalents",
             "keywords": ["cash and cash equivalents", "cash position", "cash balance"]},
    "credit_facility": {"label": "Undrawn credit facility",
                        "keywords": ["undrawn revolving credit facility", "revolving credit facility",
                                     "undrawn facility"]},
    "customer_concentration": {"label": "Revenue share of largest customers",
                               "keywords": ["largest customers", "largest customer",
                                            "largest distributor", "customer concentration"],
                               "template": "{subject}: the {keyword} accounted for {value} {when}."},
    "fuel_hedge_ratio": {"label": "Fuel hedge ratio", "keywords": ["hedged"],
                         "template": "{subject} hedged {value} of its expected {period} fuel needs."},
    "headcount": {"label": "Employees", "keywords": ["employees", "employed", "headcount", "staff of"],
                  "template": "{subject} employed {value} at the end of {period}."},
    "emissions": {"label": "Scope 1 emissions", "keywords": ["emissions"]},
}

_KEYWORDS = sorted(
    ((kw, metric) for metric, spec in METRICS.items() for kw in spec["keywords"]),
    key=lambda item: -len(item[0]),
)
_KEYWORD_RE = re.compile(
    r"\b(" + "|".join(re.escape(kw) for kw, _ in _KEYWORDS) + r")\b", re.I
)
_KEYWORD_TO_METRIC = {kw: metric for kw, metric in _KEYWORDS}
# Many reports give the prior-period figure in brackets right after the current one:
# "Revenue amounted to USD 14.2bn (USD 15.8bn)". The bracketed value is a comparative.
_OPEN_BRACKET = re.compile(r"\(\s*(?:[A-Z]{3}|US\$|[€$£])?\s*$")
_CLOSE_BRACKET = re.compile(r"^\s*(?:%|bn|billion|mn|million|m|k)?\s*\)", re.I)
# "revenue per move" / "EBITDA per share" is a unit ratio, not the metric itself.
_NOT_THE_METRIC = re.compile(r"^\s+(?:per|/)\s", re.I)
# "net cash position" is cash minus debt, not the cash balance.
_NET_BEFORE = re.compile(r"\bnet\s+$", re.I)

_NUMBER_RE = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?![\d,])|\d+)(\.\d+)?(\s?%|x\b)?")
_MONTHS = ("january|february|march|april|may|june|july|august|september|october|"
           "november|december")
_MONTH_AFTER = re.compile(rf"^\s*({_MONTHS})\b", re.I)
_MONTH_BEFORE = re.compile(rf"\b({_MONTHS})\s*$", re.I)          # "September 30, 2025"
_PERIOD_RE = re.compile(r"\b(?:(H[12]|Q[1-4]|FY|\d{1,2}M)\s?)?((?:19|20)\d{2})\b")
_PERIOD_TOKEN_AFTER = re.compile(r"^M\s?(?:19|20)\d{2}\b")     # the "9" of "9M 2025" is a period
_CURRENCY_RE = re.compile(r"(EUR|€|USD|US\$|\$|TND|DT|GBP|£)\s*$", re.I)
_SCALE_RE = re.compile(r"^\s*(million|billion|thousand|bn|mn|m|k)\b", re.I)
_CURRENCY_AFTER_RE = re.compile(
    r"^\s*(?:million|billion|thousand|bn|mn|m)?\s*(euros?|eur|us dollars|dollars|usd|dinars|tnd|pounds|gbp)\b",
    re.I)
# Targets and forecasts are not reported levels ("over €8bn of EBITDA in 2027", "leverage <= 3x").
_FORECAST_RE = re.compile(
    r"(target|guidance|objective|expect|forecast|outlook|ambition|aim\b|aims\b|plan to|plans to|"
    r"will reach|over\s*$|at least\s*$|below\s*$|above\s*$|up to\s*$|[≤≥<>]\s*$|~\s*$)", re.I)
_UNIT_WORD_RE = re.compile(r"^\s*(tonnes?|people|employees|trucks|vehicles)\b", re.I)
_CUR = r"(?:EUR|USD|US\$|€|\$|TND|GBP|£)"
_CHANGE_RE = re.compile(
    r"(?:(up|down|growth of|growth|increase of|increased by|decrease of|decreased by|reduction of|"
    r"fell|rose|grew|declined|improved|deteriorated)\s*(?:by\s*)?(?:about\s*|around\s*)?"
    rf"(?:{_CUR}\s*)?"                                   # "increased by USD 43m"
    rf"|\b(?:by|of)\s+[−-]?\d[\d.,]*\s?%\s+or\s*(?:{_CUR}\s*)?)$",  # "grew by 1.0% or USD 110m"
    re.I)

ENTITY_RE = re.compile(
    r"\b([A-Z][a-z]+(?:\s[A-Z][a-z]+){0,3}\s(?:Group|Holdings|Agritech|Logistics|Bank|Industries|"
    r"Energy|Foods|Corporation|Inc\.?|Ltd\.?|plc|AG|SA|S\.A\.))\b"
)

KEYWORD_WINDOW = 90


@dataclass
class Figure:
    metric: str
    metric_label: str
    value: float
    unit: str            # "EUR million", "%", "x", "tonnes", "count", ...
    period: str | None   # "2025", "H1 2025", ...
    is_change: bool      # a change ("up 9%") rather than a level
    keyword: str         # the words that named the metric in the source sentence
    sentence: str
    raw: str
    evidence_id: str | None = None
    document_id: str | None = None
    filename: str | None = None
    page_number: int | None = None
    entity: str | None = None
    is_forecast: bool = False  # a target, guidance or forecast rather than a reported level
    is_segment: bool = False   # a business segment or region, not the whole company
    is_comparative: bool = False  # "USD 14.2bn (USD 15.8bn)": the bracketed prior-period figure

    def to_dict(self) -> dict:
        return asdict(self)


_DATE_YEAR_RE = re.compile(rf"\b(?:(?:{_MONTHS})\s+\d{{1,2}},?|\d{{1,2}}\s+(?:{_MONTHS}))\s+((?:19|20)\d{{2}})\b",
                           re.I)


def _strip_years(text: str) -> str:
    return re.sub(r"\b(?:19|20)\d{2}\b", " ", text)


# Segment figures ("Water revenue", "Revenue in Europe", "revenue of the Energy booster")
# describe part of a company, not the company: they are kept out of company-level figures.
_GROUP_WORDS = {"group", "total", "consolidated", "net", "gross", "annual", "adjusted", "company",
                "the", "its", "our", "their", "reported", "organic", "sustained", "solid", "strong"}
_SEGMENT_AFTER = re.compile(r"^\s*(?:\(\d+\))?\s*(?:in|of|from|at)\s+(?:the\s+)?(?!(?:Group|Company)\b)[A-Z][a-z]")  # not "of EUR", "at Group level"


_SEGMENT_LEAD = re.compile(r"^\s*(?:in|for|at|across)\s+(?:the\s+)?(?!(?:Group|Company)\b)[A-Z][\w\s&-]{1,60},",
                           re.I)
# "295 million euros of gains", "€2.3bn of net financial investments": the amount describes that noun.
_AMOUNT_OF = re.compile(r"^\s*(?:million|billion|bn|m|mn)?\s*(?:euros?|dollars|eur|usd|tnd|gbp)?\s*"
                        r"of\s+(?:net\s+|total\s+)?([a-z]+)", re.I)


_POSSESSIVE = re.compile(r"([A-Z][\w&-]*)\s*['’]s?\s+$")


def _is_segment(sentence: str, kw_start: int, kw_end: int, entity: str | None = None) -> bool:
    possessive = _POSSESSIVE.search(sentence[:kw_start])
    if possessive:  # "Ocean's EBITDA", "Managed by Maersk's revenue" -- unless it is the company itself
        word = possessive.group(1).lower()
        company = {w.lower() for w in re.findall(r"[\w&-]+", entity or "")}
        return word not in _GROUP_WORDS and word not in company
    lead = _SEGMENT_LEAD.match(sentence[:kw_start])
    if lead and lead.group(0)[lead.group(0).lower().find(" ") + 1:][:1].isupper():
        return True  # "In Central and Eastern Europe, revenue stood at ..."
    before = re.search(r"([A-Za-z][\w&-]*)\s+$", sentence[:kw_start])
    if before and before.group(1)[0].isupper() and sentence[kw_start].islower() \
            and before.group(1).lower() not in _GROUP_WORDS:
        return True  # "Water revenue", "Special Waste Europe revenue"
    return bool(_SEGMENT_AFTER.match(sentence[kw_end:kw_end + 40]))


_MONTH_NAMES = _MONTHS.split("|")


def _date_period(match: re.Match) -> str:
    """'September 30, 2025' -> '30 Sep 2025'; a 31 December closing date is the full year."""
    text = match.group(0)
    year = match.group(1)
    month = next(m for m in _MONTH_NAMES if m in text.lower())
    day = re.search(r"\b(\d{1,2})\b", text).group(1)
    if month == "december" and day == "31":
        return year
    return f"{int(day)} {month[:3].title()} {year}"


def _period_near(sentence: str, start: int, end: int) -> str | None:
    # A closing date right after the figure ("... at September 30, 2025") gives a precise period,
    # unless another figure sits in between (then the date belongs to that one).
    dated = [m for m in _DATE_YEAR_RE.finditer(sentence) if 0 <= m.start() - end <= 40
             and not _NUMBER_RE.search(_strip_years(sentence[end:m.start()]))]
    if dated:
        return _date_period(dated[0])
    after = [m for m in _PERIOD_RE.finditer(sentence) if 0 <= m.start() - end <= 25]
    if after:
        m = after[0]
        return f"{m.group(1)} {m.group(2)}" if m.group(1) else m.group(2)

    before = [m for m in _PERIOD_RE.finditer(sentence) if 0 <= start - m.end() <= 30]
    if before:
        m = before[-1]
        return f"{m.group(1)} {m.group(2)}" if m.group(1) else m.group(2)
    return None


# Units a level of each metric can have. Monetary metrics are never a % or a multiple,
# ratios are never money: a mismatch means the number belongs to something else.
_MONEY = {"revenue", "net_income", "ebitda", "net_debt", "cash", "credit_facility"}
_PERCENT = {"ebitda_margin", "operating_margin", "customer_concentration", "fuel_hedge_ratio"}


def _unit_fits(metric: str, unit: str) -> bool:
    if metric in _MONEY:
        # A monetary level needs a currency or a scale: a bare "30" or "4" is something else.
        return unit not in ("%", "x", "count") and not unit.endswith("s")
    if metric in _PERCENT:
        return unit == "%"
    if metric == "leverage":
        return unit == "x"
    return True


def extract_figures_from_text(text: str, entity: str | None = None) -> list[Figure]:
    figures: list[Figure] = []
    for sentence in split_sentences(text):
        if scan_for_injection(sentence).flagged:
            continue  # never read figures out of text addressed to an AI system
        keyword_hits = [(m.start(), m.end(), m.group(1).lower()) for m in _KEYWORD_RE.finditer(sentence)
                        if not _NOT_THE_METRIC.match(sentence[m.end():])
                        and not _NET_BEFORE.search(sentence[:m.start()])]
        if not keyword_hits:
            continue
        for match in _NUMBER_RE.finditer(sentence):
            raw_number = match.group(1) + (match.group(2) or "")
            value = parse_number(raw_number)
            if value is None:
                continue
            suffix = (match.group(3) or "").strip()
            after = sentence[match.end():match.end() + 20]
            before = sentence[max(0, match.start() - 14):match.start()]
            is_year = not match.group(2) and not suffix and 1900 <= value <= 2100 and "," not in raw_number
            if is_year or _MONTH_AFTER.match(after) or _MONTH_BEFORE.search(before):
                continue  # years and days of a date ("30 September", "September 30")
            if _PERIOD_TOKEN_AFTER.match(sentence[match.end():match.end() + 8]):
                continue  # "9M 2025" names a period
            if after.startswith("/") or before.endswith("/"):
                continue  # 30/09/2025
            if sentence[max(0, match.start() - 6):match.start()].lower().endswith("scope "):
                continue  # "Scope 1 emissions" names a category, not a value
            # Nearest preceding keyword within the window; prefer the longest on ties.
            candidates = [h for h in keyword_hits if h[1] <= match.start()
                          and match.start() - h[1] <= KEYWORD_WINDOW]
            if not candidates:
                continue
            best_end = max(h[1] for h in candidates)
            hit = max((h for h in candidates if h[1] == best_end), key=lambda h: len(h[2]))
            keyword = hit[2]
            metric = _KEYWORD_TO_METRIC[keyword]

            currency = _CURRENCY_RE.search(before)
            currency_after = _CURRENCY_AFTER_RE.match(after)
            scale = _SCALE_RE.match(after)
            if scale and scale.group(1).lower() in ("m", "k") and not currency and not currency_after:
                scale = None  # a lone "M"/"k" without a currency is a period ("9M") or a unit, not money
            unit_word = _UNIT_WORD_RE.match(after)
            scale_word = scale.group(1).lower() if scale else ""
            factor = {"billion": 1000.0, "bn": 1000.0, "thousand": 0.001, "k": 0.001}.get(scale_word, 1.0)
            if suffix == "%":
                unit = "%"
            elif suffix == "x":
                unit = "x"
            elif currency or currency_after:
                cur = (currency.group(1) if currency else currency_after.group(1)).upper()
                cur = cur.replace("€", "EUR").replace("US$", "USD")
                cur = {"$": "USD", "DT": "TND", "£": "GBP", "EURO": "EUR", "EUROS": "EUR",
                       "DOLLARS": "USD", "US DOLLARS": "USD", "DINARS": "TND", "POUNDS": "GBP"}.get(cur, cur)
                value = value * factor
                unit = f"{cur} million" if scale else cur
            elif scale:
                value = value * factor
                unit = "million"
            elif unit_word:
                word = unit_word.group(1).lower()
                unit = word if word.endswith("s") or word == "people" else word + "s"
            else:
                unit = "count"
            is_change = bool(_CHANGE_RE.search(sentence[max(0, match.start() - 25):match.start()]))
            if not is_change and not _unit_fits(metric, unit):
                continue  # e.g. "revenue growth of 4% to 6%" is not a revenue level
            is_forecast = bool(_FORECAST_RE.search(sentence[max(0, match.start() - 60):match.start()]))
            described = _AMOUNT_OF.match(sentence[match.end():match.end() + 60]) \
                if metric in _MONEY and unit not in ("%", "x") else None
            if described and described.group(1).lower() not in keyword.split():
                continue  # the amount belongs to another noun ("of gains", "of investments")
            figures.append(Figure(
                metric=metric,
                metric_label=METRICS[metric]["label"],
                value=round(value, 4),
                unit=unit,
                period=_period_near(sentence, match.start(), match.end()),
                is_change=is_change,
                keyword=keyword,
                sentence=sentence.strip(),
                raw=sentence[match.start():match.end() + (len(scale.group(0)) if scale else 0)].strip(),
                is_forecast=is_forecast,
                is_segment=_is_segment(sentence, hit[0], hit[1], entity),
                is_comparative=bool(_OPEN_BRACKET.search(sentence[:match.start()])
                                    and _CLOSE_BRACKET.match(sentence[match.end():])
                                    and _NUMBER_RE.search(sentence[hit[1]:match.start()])),
            ))
    return figures


_NOT_A_NAME = {"The", "This", "That", "Our", "A", "An", "Each", "Its", "Their", "Whole", "Entire"}
_TITLE_STOP = re.compile(
    r"^(pr|press|release|annual|interim|half|year|full|quarter|quarterly|results?|report|reports|"
    r"key|figures|financial|statements?|update|note|presentation|communiqu\w*|q[1-4]|h[12]|fy|\d+m|"
    r"\d{4}|[-–:|,_])$",
    re.I)


def entity_from_title(title: str | None) -> str | None:
    """'Veolia PR 9M 2025' -> 'Veolia'; 'Kestrel Freight Group - Annual Report 2025' -> 'Kestrel Freight Group'."""
    if not title:
        return None
    words = []
    for token in title.replace("—", " - ").replace("_", " ").split():
        if _TITLE_STOP.match(token.strip(".,")):
            break
        words.append(token.rstrip(",;:"))
        if token.endswith((",", ";", ":")):
            break  # "Amadeus, press release" -> "Amadeus"
    name = " ".join(words).strip(" -:")
    if not name or len(words) > 5 or not name[0].isupper() or name.split()[0] in _NOT_A_NAME:
        return None
    return name


def choose_entity(text: str, title: str | None, filename: str | None) -> str | None:
    """The organisation a document is about.

    Candidates: the most frequent company-like name in the text, and the name at the start of
    the PDF title or file name ("Maersk Q3 2025 Interim Report" -> "Maersk"). The title/file
    name wins when the text mentions it at least as often, so a segment name ("Ocean Logistics")
    or a broker writing about a company ("Meridian Research" on Kestrel) does not win by accident.
    """
    from_text = detect_entity(text)
    stem = filename.rsplit(".", 1)[0] if filename else None
    for named in (entity_from_title(title), entity_from_title(stem)):
        if not named:
            continue
        mentions = len(re.findall(rf"\b{re.escape(named)}\b", text))
        rival = len(re.findall(rf"\b{re.escape(from_text)}\b", text)) if from_text else 0
        if mentions and mentions >= rival:
            return named
    return from_text or entity_from_title(title)


def detect_entity(text: str) -> str | None:
    """Most frequent company-like name in the text (e.g. 'Kestrel Freight Group')."""
    counts = Counter(
        m.group(1) for m in ENTITY_RE.finditer(text) if m.group(1).split()[0] not in _NOT_A_NAME
    )
    if not counts:
        return None
    return counts.most_common(1)[0][0]



def metrics_named(text: str) -> set[str]:
    """Metrics whose keywords appear in a sentence: "net financial debt and leverage" -> both."""
    return {_KEYWORD_TO_METRIC[m.group(1).lower()] for m in _KEYWORD_RE.finditer(text)
            if m.group(1).lower() in _KEYWORD_TO_METRIC}
