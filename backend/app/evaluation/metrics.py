"""Pure metric functions used by the evaluation runner (unit-tested in tests/test_evaluation.py)."""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Sequence


def recall_at_k(retrieved: Sequence[Hashable], relevant: set[Hashable], k: int) -> float:
    """Share of relevant items that appear in the top-k (duplicates count once)."""
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved: Sequence[Hashable], relevant: set[Hashable], k: int) -> float:
    """Share of the top-k positions holding a relevant item (divides by k, even if fewer returned)."""
    if k <= 0:
        return 0.0
    return sum(1 for item in retrieved[:k] if item in relevant) / k


def reciprocal_rank(retrieved: Sequence[Hashable], relevant: set[Hashable]) -> float:
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def hit_at_k(retrieved: Sequence[Hashable], relevant: set[Hashable], k: int) -> float:
    return 1.0 if set(retrieved[:k]) & relevant else 0.0


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def percentile(values: Iterable[float], q: float) -> float:
    """Linear-interpolation percentile (q in [0, 100])."""
    data = sorted(values)
    if not data:
        return 0.0
    pos = (len(data) - 1) * q / 100
    low, high = math.floor(pos), math.ceil(pos)
    return data[low] + (data[high] - data[low]) * (pos - low)


def binary_metrics(gold: Sequence[bool], predicted: Sequence[bool]) -> dict[str, float | int]:
    """Metrics where True is the positive class (here: 'claim is unsupported')."""
    if len(gold) != len(predicted):
        raise ValueError("gold and predicted must have the same length")
    tp = sum(g and p for g, p in zip(gold, predicted, strict=True))
    fp = sum((not g) and p for g, p in zip(gold, predicted, strict=True))
    fn = sum(g and (not p) for g, p in zip(gold, predicted, strict=True))
    tn = sum((not g) and (not p) for g, p in zip(gold, predicted, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / len(gold) if gold else 0.0,
        "precision": precision, "recall": recall, "f1": f1,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
    }
