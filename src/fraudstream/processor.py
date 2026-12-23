"""One batch: validate, decide, publish, wait for the broker's acknowledgement.

`process` returns only when every message has a delivered decision or a delivered dead letter.
Any exception means "do not commit", so Kafka delivers the batch again.
"""

import logging
import time
from collections.abc import Sequence
from typing import Any, Protocol

from confluent_kafka import Producer
from pydantic import ValidationError

from fraudstream import metrics
from fraudstream.drift import DriftMonitor
from fraudstream.engine import DecisionEngine
from fraudstream.model import FEATURES
from fraudstream.schemas import Decision, Transaction, feature_matrix

log = logging.getLogger(__name__)
FLUSH_SECONDS = 20.0
MAX_CONSECUTIVE_POISON = 5


class PublishError(RuntimeError):
    """The broker did not acknowledge every output message."""


class PoisonLimitError(RuntimeError):
    """Many events in a row failed: the fault is ours, not the events'."""


class Message(Protocol):
    def topic(self) -> str | None: ...
    def partition(self) -> int | None: ...
    def offset(self) -> int | None: ...
    def value(self) -> bytes | None: ...
    def timestamp(self) -> tuple[int, int]: ...


def _describe(error: ValidationError) -> str:
    """Field and rule only. The rejected value may be card data, so it stays out."""
    details = error.errors(include_input=False, include_url=False, include_context=False)
    return "; ".join(f"{'.'.join(map(str, d['loc'])) or 'body'}: {d['type']}" for d in details)[
        :500
    ]


class BatchProcessor:
    def __init__(
        self,
        engine: DecisionEngine,
        producer: Producer,
        decisions_topic: str,
        dlq_topic: str,
        drift_window: int,
    ) -> None:
        self._engine = engine
        self._producer = producer
        self._decisions_topic = decisions_topic
        self._dlq_topic = dlq_topic
        self._drift = DriftMonitor(FEATURES, engine.model.reference, drift_window)
        self._poison_streak = 0
        self._delivery_errors: list[str] = []

    def process(self, messages: Sequence[Message]) -> None:
        self._delivery_errors = []
        valid: list[tuple[Message, Transaction]] = []
        for message in messages:
            try:
                txn = Transaction.model_validate_json(
                    message.value() or b"",
                    context={"received_at": message.timestamp()[1] / 1000},
                )
            except ValidationError as error:
                self._dead_letter(message, "invalid", _describe(error))
            else:
                valid.append((message, txn))
        for decision in self._decide(valid):
            self._send(
                self._decisions_topic,
                key=decision.event_id,
                value=decision.model_dump_json().encode(),
            )
        self._await_delivery()
        now = time.time()
        for message, _ in valid:
            metrics.END_TO_END_SECONDS.observe(max(now - message.timestamp()[1] / 1000, 0))
        if valid:
            self._report_drift([txn for _, txn in valid])

    def _decide(self, valid: list[tuple[Message, Transaction]]) -> list[Decision]:
        try:
            decisions = self._engine.decide([txn for _, txn in valid])
        except Exception:
            log.exception("batch failed, retrying its events one at a time")
            return self._decide_one_by_one(valid)
        if valid:
            self._poison_streak = 0
        return decisions

    def _decide_one_by_one(self, valid: list[tuple[Message, Transaction]]) -> list[Decision]:
        decisions: list[Decision] = []
        for message, txn in valid:
            try:
                decisions.extend(self._engine.decide([txn]))
                self._poison_streak = 0
            except Exception as error:
                self._poison_streak += 1
                if self._poison_streak >= MAX_CONSECUTIVE_POISON:
                    raise PoisonLimitError(
                        f"{self._poison_streak} events in a row could not be processed"
                    ) from error
                self._dead_letter(message, "poison", type(error).__name__)
        return decisions

    def _dead_letter(self, message: Message, kind: str, error: str) -> None:
        source = f"{message.topic()}/{message.partition()}/{message.offset()}"
        log.warning("dead letter", extra={"source": source, "kind": kind, "error": error})
        metrics.DEAD_LETTERS.labels(kind).inc()
        self._send(
            self._dlq_topic,
            key=source,
            value=message.value(),
            headers=[("source", source.encode()), ("error", error.encode())],
        )

    def _send(self, topic: str, **kwargs: Any) -> None:
        self._producer.produce(topic, on_delivery=self._on_delivery, **kwargs)
        self._producer.poll(0)

    def _on_delivery(self, error: object, _: object) -> None:
        if error is not None:
            self._delivery_errors.append(str(error))

    def _await_delivery(self) -> None:
        waiting = self._producer.flush(FLUSH_SECONDS)
        if waiting or self._delivery_errors:
            raise PublishError(f"{waiting} unconfirmed, errors: {self._delivery_errors[:3]}")

    def _report_drift(self, txns: list[Transaction]) -> None:
        for feature, value in (self._drift.update(feature_matrix(txns)) or {}).items():
            metrics.PSI.labels(feature).set(value)
