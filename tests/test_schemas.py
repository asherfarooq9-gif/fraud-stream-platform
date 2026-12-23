from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from fraudstream.model import FEATURES
from fraudstream.schemas import Transaction, feature_matrix
from helpers import make_txn


@pytest.mark.parametrize(
    "change",
    [
        {"amount": -1},
        {"amount": float("nan")},
        {"v": [0.0] * 27},
        {"v": [float("inf")] * 28},
        {"event_id": ""},
        {"event_id": "a b\n"},
        {"card_id": "x" * 65},
        {"event_time": 0},
        {"surprise": 1},
    ],
)
def test_bad_transactions_are_rejected(change: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        make_txn(**change)


def test_json_round_trip_keeps_every_value() -> None:
    txn = make_txn(v=[i / 7 for i in range(28)], amount=12.34)

    assert Transaction.model_validate_json(txn.model_dump_json()) == txn


def test_feature_matrix_follows_the_training_column_order() -> None:
    matrix = feature_matrix([make_txn(v=list(range(28)), amount=99.0)])

    assert matrix.shape == (1, len(FEATURES))
    np.testing.assert_array_equal(matrix[0], [*range(28), 99.0])
