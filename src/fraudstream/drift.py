"""Population Stability Index (PSI) between training data and a window of live traffic.

Rule of thumb used by the alert: below 0.1 stable, above 0.25 investigate.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BINS = 10
_FLOOR = 1e-4  # avoids log(0) when a bin is empty


@dataclass(frozen=True)
class DriftReference:
    """Per-feature decile edges and the share of training rows in each bin."""

    edges: FloatArray  # (features, BINS - 1)
    fractions: FloatArray  # (features, BINS)


def _bin_fractions(values: FloatArray, edges: FloatArray) -> FloatArray:
    # side="left" sends a value equal to an edge to the lower bin, for training and live alike.
    counts = np.bincount(np.searchsorted(edges, values, side="left"), minlength=BINS)
    return counts / len(values)


def build_reference(rows: FloatArray) -> DriftReference:
    quantiles = np.linspace(0, 1, BINS + 1)[1:-1]
    edges = np.quantile(rows, quantiles, axis=0).T
    fractions = np.stack([_bin_fractions(rows[:, i], e) for i, e in enumerate(edges)])
    return DriftReference(edges=edges, fractions=fractions)


class DriftMonitor:
    """Collects rows and reports PSI per feature each time a full window has been seen."""

    def __init__(self, names: tuple[str, ...], reference: DriftReference, window: int) -> None:
        self._names = names
        self._reference = reference
        self._window = window
        self._pending: tuple[FloatArray, ...] = ()

    def update(self, rows: FloatArray) -> dict[str, float] | None:
        self._pending = (*self._pending, rows)
        if sum(len(chunk) for chunk in self._pending) < self._window:
            return None
        window = np.concatenate(self._pending)
        self._pending = ()
        return {name: self._psi(window[:, i], i) for i, name in enumerate(self._names)}

    def _psi(self, values: FloatArray, index: int) -> float:
        expected = np.maximum(self._reference.fractions[index], _FLOOR)
        actual = np.maximum(_bin_fractions(values, self._reference.edges[index]), _FLOOR)
        return float(np.sum((actual - expected) * np.log(actual / expected)))
