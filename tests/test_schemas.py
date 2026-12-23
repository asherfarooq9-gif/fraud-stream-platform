import time
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from fraudstream.model import FEATURES
from fraudstream.schemas import MAX_CLOCK_SKEW, Transaction, feature_matrix
from helpers import make_txn


@pytest.mark.parametrize(
    "change",
    [
        {"amount": -1},
        {"amount": 1_000_001},
        {"v": [1000.1] + [0.0] * 27},
        {"v": [-1000.1] + [0.0] * 27},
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


@pytest.mark.parametrize("ahead, accepted", [(MAX_CLOCK_SKEW - 1, True), (3600, False)])
def test_future_event_times_are_judged_against_the_time_of_receipt(
    ahead: float, accepted: bool
) -> None:
    raw = make_txn(event_time=5_000 + ahead).model_dump_json()
    received = {"received_at": 5_000.0}

    if accepted:
        Transaction.model_validate_json(raw, context=received)
    else:
        with pytest.raises(ValidationError, match="future"):
            Transaction.model_validate_json(raw, context=received)


def test_without_a_time_of_receipt_the_current_time_is_used() -> None:
    make_txn(event_time=time.time())
    make_txn(event_time=1_700_000_000.0)  # replayed history is fine

    with pytest.raises(ValidationError, match="future"):
        make_txn(event_time=time.time() + 2 * MAX_CLOCK_SKEW)


def test_limits_leave_room_above_every_value_in_the_dataset() -> None:
    """The dataset spans -113.8 to 120.6 for V1..V28 and 0 to 25,691.16 for Amount."""
    make_txn(v=[-113.8, 120.6, *[0.0] * 26], amount=25_691.16)
