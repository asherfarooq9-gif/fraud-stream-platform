"""In-memory stand-ins for Kafka and the model. Redis is replaced by fakeredis in the tests."""

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fraudstream.drift import build_reference
from fraudstream.model import FEATURES, FraudModel
from fraudstream.schemas import Transaction


def make_txn(event_id: str = "e1", **changes: Any) -> Transaction:
    base = {
        "event_id": event_id,
        "card_id": "card-1",
        "event_time": 1_000.0,
        "amount": 10.0,
        "v": [0.0] * 28,
    }
    return Transaction.model_validate({**base, **changes})


class StubBooster:
    """Scores V1 directly, so tests can choose the score. V2 == 13 raises like a poison input."""

    def __init__(self) -> None:
        self.calls = 0

    def inplace_predict(self, rows: np.ndarray) -> np.ndarray:
        self.calls += 1
        if (rows[:, 1] == 13).any():
            raise RuntimeError("model rejected the row")
        return rows[:, 0]


def stub_model() -> FraudModel:
    reference = build_reference(np.random.default_rng(0).normal(size=(1000, len(FEATURES))))
    return FraudModel("test-model", 0.5, reference, StubBooster())


@dataclass
class FakeMessage:
    raw: bytes | None
    offset_: int
    partition_: int = 0
    error_: Any = None
    appended_ms: int = 1_000_000  # the same moment as make_txn's event_time

    def topic(self) -> str:
        return "payments"

    def partition(self) -> int:
        return self.partition_

    def offset(self) -> int:
        return self.offset_

    def value(self) -> bytes | None:
        return self.raw

    def error(self) -> Any:
        return self.error_

    def timestamp(self) -> tuple[int, int]:
        return (2, self.appended_ms)


class SimulatedCrash(BaseException):
    """BaseException, like SIGKILL: no `except Exception` block may absorb it."""


@dataclass
class FakeProducer:
    fail_delivery: bool = False
    stuck: bool = False
    crash_after: int | None = None
    sent: list[dict[str, Any]] = field(default_factory=list)
    callbacks: list[Any] = field(default_factory=list)

    def produce(self, topic: str, **kwargs: Any) -> None:
        if self.crash_after is not None and len(self.sent) >= self.crash_after:
            raise SimulatedCrash
        self.sent.append({"topic": topic, **kwargs})
        self.callbacks.append(kwargs["on_delivery"])

    def poll(self, timeout: float) -> int:
        return 0

    def flush(self, timeout: float) -> int:
        if self.stuck:
            return len(self.callbacks)
        for callback in self.callbacks:
            callback("broker down" if self.fail_delivery else None, None)
        self.callbacks.clear()
        return 0

    def values(self, topic: str) -> list[dict[str, Any]]:
        return [json.loads(m["value"]) for m in self.sent if m["topic"] == topic]


def messages(*txns: Transaction, start: int = 0) -> list[FakeMessage]:
    return [FakeMessage(t.model_dump_json().encode(), start + i) for i, t in enumerate(txns)]
