import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraudstream.model import FEATURES, FraudModel, ModelIntegrityError
from fraudstream.train import train_and_report


def test_shipped_model_scores_are_probabilities_and_batch_size_does_not_matter(
    shipped_model_dir: Path,
) -> None:
    model = FraudModel.load(shipped_model_dir)
    rows = np.random.default_rng(0).normal(size=(50, len(FEATURES)))

    together = model.score(rows)
    alone = np.concatenate([model.score(r[None, :]) for r in rows])

    assert ((together >= 0) & (together <= 1)).all()
    np.testing.assert_array_equal(together, alone)


def test_load_refuses_a_model_file_that_does_not_match_its_metadata(
    shipped_model_dir: Path, tmp_path: Path
) -> None:
    copy = tmp_path / "m"
    shutil.copytree(shipped_model_dir, copy)
    (copy / "model.json").write_bytes((copy / "model.json").read_bytes() + b" ")

    with pytest.raises(ModelIntegrityError, match="sha256"):
        FraudModel.load(copy)


def test_load_refuses_a_different_feature_order(shipped_model_dir: Path, tmp_path: Path) -> None:
    copy = tmp_path / "m"
    shutil.copytree(shipped_model_dir, copy)
    meta = json.loads((copy / "metadata.json").read_text())
    (copy / "metadata.json").write_text(json.dumps({**meta, "features": meta["features"][::-1]}))

    with pytest.raises(ModelIntegrityError, match="feature"):
        FraudModel.load(copy)


def test_training_writes_a_loadable_model_and_a_report_that_beats_chance(
    card_frame: pd.DataFrame, tmp_path: Path
) -> None:
    report = train_and_report(card_frame, tmp_path / "models", tmp_path / "r.json", "test-sha")

    model = FraudModel.load(tmp_path / "models")
    saved = json.loads((tmp_path / "r.json").read_text())
    assert saved == report
    assert saved["test"]["xgboost"]["pr_auc"] > 0.8
    assert set(saved["test"]) == {"xgboost", "logistic_regression", "amount_only"}
    assert model.threshold == saved["thresholds"]["xgboost"]["cost"]
    assert model.reference.edges.shape == (len(FEATURES), 9)
