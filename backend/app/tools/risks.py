"""Risk-factor scan: a transparent keyword lexicon applied to retrieved passages.

Each category lists word stems. A sentence that contains one of them is recorded
as evidence for that category, with its evidence id. The lexicon is a plain dict:
add a category or a stem and the tool picks it up.
"""

from __future__ import annotations

import re

RISK_LEXICON: dict[str, dict] = {
    "liquidity_refinancing": {
        "label": "Liquidity and refinancing risk",
        "terms": ["refinanc", "liquidity", "matures", "maturity", "covenant", "term loan",
                  "credit facility", "headroom", "leverage"],
    },
    "fuel_commodity": {
        "label": "Fuel and commodity price risk",
        "terms": ["fuel price", "fuel cost", "fuel represented", "commodity", "olive oil price",
                  "price volatility", "hedg"],
    },
    "foreign_exchange": {
        "label": "Foreign exchange risk",
        "terms": ["foreign exchange", "currency", "us dollar", "exchange rate", "fx "],
    },
    "customer_concentration": {
        "label": "Customer concentration risk",
        "terms": ["largest customer", "customer concentration", "largest distributor",
                  "dependence on"],
    },
    "cyber_operational": {
        "label": "Cyber and operational disruption risk",
        "terms": ["cyber", "ransomware", "it systems", "booking systems", "outage", "disrupted"],
    },
    "regulatory": {
        "label": "Regulatory and carbon-pricing risk",
        "terms": ["regulat", "emissions trading", "ets", "carbon price", "compliance"],
    },
    "climate_weather": {
        "label": "Climate and weather risk",
        "terms": ["drought", "water scarcity", "weather", "heatwave", "rainfall"],
    },
    "labour": {
        "label": "Labour and wage risk",
        "terms": ["wage", "labour", "labor", "driver shortage", "staff shortage"],
    },
    "demand": {
        "label": "Demand and volume risk",
        "terms": ["freight volumes", "demand", "volumes", "slowdown", "export demand"],
    },
}

_COMPILED = {
    key: re.compile(r"\b((?:" + "|".join(re.escape(t) for t in spec["terms"]) + r")[\w-]*)", re.I)
    for key, spec in RISK_LEXICON.items()
}

RISK_CONTEXT_RE = re.compile(r"\b(risk|exposure|exposed|uncertaint|threat|vulnerab|could|may)\w*",
                             re.I)


def match_risk_categories(sentence: str) -> list[tuple[str, str]]:
    """(category, matched word) pairs found in a sentence ("refinancing", not "refinanc")."""
    out = []
    for key, pattern in _COMPILED.items():
        m = pattern.search(sentence)
        if m:
            out.append((key, m.group(1).lower()))
    return out


# A sentence that only mentions a risk word ("hedging", "costs") is not a risk statement unless
# it says something is uncertain or adverse, or it sits under a risk heading ("Fuel price risk.").
RISK_CUE = re.compile(
    r"\b(risks?|uncertaint\w*|expos\w*|volatil\w*|could|may|might|threat\w*|pressure|depend\w*|"
    r"vulnerab\w*|disrupt\w*|adverse\w*|weak\w*|slowdown|shortage\w*|attack\w*|loss(?:es)?|"
    r"inflation|concern\w*|challeng\w*|sensitiv\w*|material effect|headwind\w*)\b", re.I)


def reads_as_risk(sentence: str, previous: str | None = None) -> bool:
    return bool(RISK_CUE.search(sentence) or (previous and re.search(r"\brisks?\b", previous, re.I)))
