from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraudstream.model import FEATURES


@pytest.fixture
def card_frame() -> pd.DataFrame:
    """Synthetic frame with the real dataset's columns and an easy fraud signal in V14."""
    rng = np.random.default_rng(0)
    n = 3000
    frame = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=list(FEATURES))
    frame["Amount"] = rng.gamma(2.0, 40.0, size=n).round(2)
    frame["Time"] = np.sort(rng.integers(0, 100_000, size=n)).astype(float)
    frame["Class"] = (rng.random(n) < 0.05).astype(int)
    frame.loc[frame["Class"] == 1, "V14"] -= 5.0
    return frame


@pytest.fixture(scope="session")
def shipped_model_dir() -> Path:
    return Path(__file__).parent.parent / "models"
