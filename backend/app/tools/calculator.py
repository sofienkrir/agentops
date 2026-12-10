"""Deterministic financial calculations.

The language model never does arithmetic. Any number that appears in a report as
the result of a calculation comes from one of these functions, and the report
shows the inputs and the formula.

There is no `eval`: operations are a fixed list of named functions.
"""

from __future__ import annotations

from typing import Literal

Operation = Literal["percent_change", "difference", "ratio", "sum", "average", "cagr", "share"]

FORMULAS = {
    "percent_change": "(new - old) / |old| x 100",
    "difference": "a - b",
    "ratio": "a / b",
    "sum": "sum(values)",
    "average": "sum(values) / n",
    "cagr": "(end / start) ^ (1 / periods) - 1, x 100",
    "share": "part / total x 100",
}


class CalculationError(ValueError):
    pass


def calculate(operation: Operation, values: list[float], periods: int | None = None) -> float:
    if not values:
        raise CalculationError("At least one value is required.")
    if operation in ("percent_change", "difference", "ratio", "share", "cagr") and len(values) != 2:
        raise CalculationError(f"'{operation}' needs exactly two values.")
    a = values[0]
    b = values[1] if len(values) > 1 else None
    if operation == "percent_change":
        if a == 0:
            raise CalculationError("Percent change from zero is undefined.")
        return round((b - a) / abs(a) * 100, 4)  # values = [old, new]
    if operation == "difference":
        return round(a - b, 4)
    if operation in ("ratio", "share"):
        if b == 0:
            raise CalculationError("Division by zero.")
        return round(a / b * (100 if operation == "share" else 1), 4)
    if operation == "sum":
        return round(sum(values), 4)
    if operation == "average":
        return round(sum(values) / len(values), 4)
    if operation == "cagr":
        if not periods or periods <= 0:
            raise CalculationError("'cagr' needs a positive number of periods.")
        if a <= 0 or b <= 0:
            raise CalculationError("'cagr' needs positive start and end values.")
        return round(((b / a) ** (1 / periods) - 1) * 100, 4)
    raise CalculationError(f"Unknown operation '{operation}'.")


def relative_difference(a: float, b: float) -> float:
    """|a - b| / max(|a|, |b|) — symmetric, in [0, 1]."""
    denominator = max(abs(a), abs(b))
    return 0.0 if denominator == 0 else abs(a - b) / denominator
