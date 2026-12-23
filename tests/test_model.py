import json
import shutil
from pathlib import Path

import fakeredis
import numpy as np
import pandas as pd
import pytest

from fraudstream import data
from fraudstream.engine import DecisionEngine, VelocityLimits
from fraudstream.model import FEATURES, FraudModel, ModelIntegrityError
from fraudstream.schemas import Transaction
from fraudstream.store import RedisStore
from fraudstream.train import fit_xgboost, train_and_report
from helpers import make_txn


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


def test_tree_count_is_chosen_without_looking_at_the_validation_part(
    card_frame: pd.DataFrame,
) -> None:
    split = data.time_split(card_frame)
    shuffled = split.validation.assign(Class=split.validation["Class"].to_numpy()[::-1])

    original = fit_xgboost(split.train)
    other = fit_xgboost(data.Split(split.train, shuffled, split.test).train)

    assert original.save_raw() == other.save_raw()


def test_report_states_paired_differences_and_the_served_operating_point(
    card_frame: pd.DataFrame, tmp_path: Path
) -> None:
    report = train_and_report(card_frame, tmp_path / "models", tmp_path / "r.json", "sha")

    served = report["served_operating_point"]
    assert served["threshold"] == FraudModel.load(tmp_path / "models").threshold
    assert {"recall", "precision", "flagged", "realised_fpr", "cost"} <= set(served)
    differences = report["xgboost_minus_logistic_regression"]
    assert set(differences) == {
        "pr_auc",
        "recall_at_fpr_budget",
        "recall_at_cost_threshold",
        "cost_at_cost_threshold",
    }


def test_served_scores_equal_the_scores_recorded_at_training_time(shipped_model_dir: Path) -> None:
    """Whole online path: JSON message, validation, column order, reloaded model."""
    sample = json.loads((shipped_model_dir / "parity_sample.json").read_text())
    store = RedisStore(fakeredis.FakeRedis(), window_seconds=60, decision_ttl=60, retry_after=0)
    engine = DecisionEngine(FraudModel.load(shipped_model_dir), store, VelocityLimits(5, 5000.0))
    txns = [
        Transaction.model_validate_json(
            make_txn(f"p{i}", v=row[:28], amount=row[28]).model_dump_json()
        )
        for i, row in enumerate(sample["rows"])
    ]

    served = [d.score for d in engine.decide(txns)]

    assert len(served) >= 50
    assert max(sample["scores"]) - min(sample["scores"]) > 0.1
    np.testing.assert_allclose(served, sample["scores"], rtol=0, atol=1e-6)
