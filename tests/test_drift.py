import numpy as np

from fraudstream.drift import DriftMonitor, build_reference


def _monitor(window: int = 1000) -> DriftMonitor:
    ref = np.random.default_rng(0).normal(size=(20_000, 2))
    return DriftMonitor(("a", "b"), build_reference(ref), window=window)


def test_psi_is_small_for_same_distribution_and_large_only_for_shifted_feature() -> None:
    monitor = _monitor()
    batch = np.random.default_rng(1).normal(size=(1000, 2))
    batch[:, 1] += 1.5

    psi = monitor.update(batch)

    assert psi is not None
    assert psi["a"] < 0.05
    assert psi["b"] > 0.25


def test_no_value_is_reported_until_the_window_is_full() -> None:
    monitor = _monitor(window=100)

    assert monitor.update(np.zeros((99, 2))) is None
    assert monitor.update(np.zeros((1, 2))) is not None


def test_window_restarts_after_each_report() -> None:
    monitor = _monitor(window=100)
    monitor.update(np.full((100, 2), 9.0))
    healthy = np.random.default_rng(2).normal(size=(100, 2))

    psi = monitor.update(healthy)

    assert psi is not None
    assert psi["a"] < 0.5
