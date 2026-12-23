import numpy as np
import pytest

from fraudstream import evaluate as ev

Y = np.array([0, 0, 0, 0, 1, 0, 1, 1])
S = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.9])


def test_threshold_at_fpr_uses_the_whole_budget_but_never_exceeds_it() -> None:
    zero = ev.threshold_at_fpr(Y, S, max_fpr=0.0)
    one_allowed = ev.threshold_at_fpr(Y, S, max_fpr=0.2)

    assert ev.recall_and_fpr(Y, S, zero) == (pytest.approx(2 / 3), 0.0)
    assert ev.recall_and_fpr(Y, S, one_allowed) == (1.0, pytest.approx(0.2))


def test_threshold_at_fpr_does_not_split_tied_scores() -> None:
    y = np.array([0, 0, 0, 1])
    s = np.array([0.5, 0.5, 0.1, 0.9])

    threshold = ev.threshold_at_fpr(y, s, max_fpr=0.34)

    assert ev.recall_and_fpr(y, s, threshold) == (1.0, 0.0)


def test_policy_cost_charges_missed_fraud_amount_and_review_fee() -> None:
    amount = np.array([10, 10, 10, 10, 100, 10, 200, 300], dtype=float)

    cost = ev.policy_cost(Y, S, amount, threshold=0.6, review_cost=5.0)

    assert cost == 100 + 3 * 5.0


def test_cost_threshold_beats_every_other_threshold() -> None:
    amount = np.array([10, 10, 10, 10, 100, 10, 200, 300], dtype=float)

    best = ev.cost_threshold(Y, S, amount, review_cost=5.0)

    best_cost = ev.policy_cost(Y, S, amount, best, 5.0)
    assert best_cost == 20.0
    assert all(best_cost <= ev.policy_cost(Y, S, amount, t, 5.0) for t in [0.0, *S, 2.0])


def test_cost_threshold_flags_nothing_when_reviews_cost_more_than_fraud() -> None:
    threshold = ev.cost_threshold(Y, S, np.ones(8), review_cost=50.0)

    assert not (threshold <= S).any()


def test_calibration_error_is_zero_for_perfect_and_large_for_bad_probabilities() -> None:
    y = np.array([0, 1] * 50)

    assert ev.calibration(y, np.full(100, 0.5))["ece"] == pytest.approx(0.0)
    assert ev.calibration(y, np.full(100, 0.95))["ece"] == pytest.approx(0.45)


def test_bootstrap_interval_contains_the_point_estimate() -> None:
    rng = np.random.default_rng(3)
    y = (rng.random(500) < 0.2).astype(int)
    s = y * 0.5 + rng.random(500)

    low, high = ev.pr_auc_interval(y, s, rounds=100)

    assert 0 <= low < ev.pr_auc(y, s) < high <= 1


def test_paired_interval_excludes_zero_only_when_one_side_is_really_better() -> None:
    rng = np.random.default_rng(5)
    y = np.array([1] * 60 + [0] * 600)
    good, same = y + rng.normal(0, 0.3, 660), rng.random(660)

    better = ev.paired_difference(y, lambda i: ev.pr_auc(y[i], good[i]) - ev.pr_auc(y[i], same[i]))
    equal = ev.paired_difference(y, lambda i: ev.pr_auc(y[i], same[i]) - ev.pr_auc(y[i], same[i]))

    assert better["95ci"][0] > 0 and not better["includes_zero"]
    assert equal["includes_zero"]
