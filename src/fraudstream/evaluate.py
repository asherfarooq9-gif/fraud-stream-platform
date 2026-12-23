"""Metrics for a rare-event classifier. A payment is flagged when score >= threshold."""

import itertools
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score

from fraudstream.drift import FloatArray

IntArray = NDArray[np.int64]


def pr_auc(y: IntArray, scores: FloatArray) -> float:
    return float(average_precision_score(y, scores))


def pr_auc_interval(
    y: IntArray, scores: FloatArray, rounds: int = 1000, seed: int = 7
) -> tuple[float, float]:
    """95% percentile bootstrap. Resamples each class separately, so fraud count stays fixed."""
    rng = np.random.default_rng(seed)
    fraud, legit = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    values = []
    for _ in range(rounds):
        idx = np.concatenate([rng.choice(fraud, len(fraud)), rng.choice(legit, len(legit))])
        values.append(pr_auc(y[idx], scores[idx]))
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def recall_and_fpr(y: IntArray, scores: FloatArray, threshold: float) -> tuple[float, float]:
    flagged = scores >= threshold
    return float(flagged[y == 1].mean()), float(flagged[y == 0].mean())


def _descending(scores: FloatArray) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Order by score, high first, and the last position of each group of tied scores."""
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    ends = np.append(np.flatnonzero(np.diff(ranked)), len(ranked) - 1)
    return order, ends


def threshold_at_fpr(y: IntArray, scores: FloatArray, max_fpr: float) -> float:
    """Lowest threshold whose false-positive rate stays within the budget."""
    order, ends = _descending(scores)
    fpr = np.cumsum(y[order] == 0)[ends] / max(int((y == 0).sum()), 1)
    allowed = ends[fpr <= max_fpr]
    return float(scores[order][allowed[-1]]) if len(allowed) else float("inf")


def policy_cost(
    y: IntArray, scores: FloatArray, amount: FloatArray, threshold: float, review_cost: float
) -> float:
    """Missed fraud costs its amount; every flagged payment costs one manual review."""
    flagged = scores >= threshold
    return float(amount[(y == 1) & ~flagged].sum() + review_cost * flagged.sum())


def cost_threshold(
    y: IntArray, scores: FloatArray, amount: FloatArray, review_cost: float
) -> float:
    """Threshold with the lowest policy cost. Above every score means "flag nothing"."""
    order, ends = _descending(scores)
    fraud_amount = np.where(y == 1, amount, 0.0)[order]
    costs = fraud_amount.sum() - np.cumsum(fraud_amount)[ends] + review_cost * (ends + 1)
    best = int(np.argmin(costs))
    if fraud_amount.sum() <= costs[best]:
        return float(np.nextafter(scores.max(), np.inf))
    return float(scores[order][ends[best]])


def calibration(y: IntArray, scores: FloatArray) -> dict[str, Any]:
    """Compare predicted probability with observed fraud rate, bin by bin."""
    edges = np.array([0.0, 0.001, 0.01, 0.1, 0.5, 0.9, 1.0 + 1e-9])  # fraud is rare: log-like bins
    bins = []
    for low, high in itertools.pairwise(edges):
        inside = (scores >= low) & (scores < high)
        if inside.any():
            bins.append(
                {
                    "from": float(low),
                    "to": round(float(high), 3),
                    "count": int(inside.sum()),
                    "mean_predicted": float(scores[inside].mean()),
                    "observed_rate": float(y[inside].mean()),
                }
            )
    gap = sum(b["count"] * abs(b["mean_predicted"] - b["observed_rate"]) for b in bins)
    return {
        "brier": float(np.mean((scores - y) ** 2)),
        "ece": float(gap / len(y)),
        "expected_frauds": float(scores.sum()),
        "actual_frauds": int(y.sum()),
        "bins": bins,
    }
