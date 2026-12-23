from typing import Any

import pytest
from confluent_kafka import KafkaError, KafkaException
from prometheus_client import REGISTRY

from fraudstream.consumer import ConsumerLoop
from fraudstream.processor import PublishError
from helpers import FakeMessage, make_txn, messages


class FakeConsumer:
    def __init__(self, batches: list[list[FakeMessage]], commit_error: Any = None) -> None:
        self.batches = batches
        self.commit_error = commit_error
        self.commits: list[dict[int, int]] = []
        self.closed = False
        self.pending: list[FakeMessage] = []

    def subscribe(self, topics: list[str], **callbacks: Any) -> None:
        self.topics = topics
        callbacks["on_assign"](self, [object()])

    def poll(self, timeout: float) -> FakeMessage | None:
        if not self.batches:
            return None
        first, *self.pending = self.batches.pop(0)
        return first

    def consume(self, num_messages: int, timeout: float) -> list[FakeMessage]:
        return self.pending[:num_messages]

    def commit(self, offsets: list[Any], asynchronous: bool) -> None:
        assert asynchronous is False
        if self.commit_error is not None:
            raise KafkaException(self.commit_error)
        self.commits.append({o.partition: o.offset for o in offsets})

    def get_watermark_offsets(self, partition: Any, cached: bool) -> tuple[int, int]:
        return (0, 50)

    def close(self) -> None:
        self.closed = True


class RecordingProcessor:
    def __init__(self, loop_ref: list[ConsumerLoop], stop_after: int, fail: bool = False) -> None:
        self.seen: list[list[int]] = []
        self._loop_ref, self._stop_after, self._fail = loop_ref, stop_after, fail

    def process(self, batch: list[FakeMessage]) -> None:
        self.seen.append([m.offset() for m in batch])
        if self._fail:
            raise PublishError("no ack")
        if len(self.seen) >= self._stop_after:
            self._loop_ref[0].stop()


def _run(consumer: FakeConsumer, stop_after: int = 1, fail: bool = False) -> RecordingProcessor:
    ref: list[ConsumerLoop] = []
    processor = RecordingProcessor(ref, stop_after, fail)
    ref.append(ConsumerLoop(consumer, processor, "payments", max_batch=10))
    ref[0].run()
    return processor


def test_offsets_are_committed_per_partition_after_processing() -> None:
    first = messages(make_txn("a"), make_txn("b"), start=5)
    other = FakeMessage(b"{}", offset_=2, partition_=1)
    consumer = FakeConsumer([[*first, other]])

    _run(consumer)

    assert consumer.commits == [{0: 7, 1: 3}]
    assert consumer.closed
    assert REGISTRY.get_sample_value("fraudstream_consumer_lag", {"partition": "0"}) == 43


def test_nothing_is_committed_when_processing_fails() -> None:
    consumer = FakeConsumer([messages(make_txn("a"))])

    with pytest.raises(PublishError):
        _run(consumer, fail=True)

    assert consumer.commits == []
    assert consumer.closed


def test_rebalance_during_commit_is_survivable() -> None:
    error = KafkaError(KafkaError.ILLEGAL_GENERATION)
    consumer = FakeConsumer([messages(make_txn("a")), messages(make_txn("b"))], error)

    processor = _run(consumer, stop_after=2)

    assert len(processor.seen) == 2


def test_broker_error_events_are_not_treated_as_payments() -> None:
    error = FakeMessage(None, 0, error_=KafkaError(KafkaError._ALL_BROKERS_DOWN))
    consumer = FakeConsumer([[error], messages(make_txn("a"), start=9)])

    processor = _run(consumer)

    assert processor.seen == [[9]]


def test_fatal_broker_error_stops_the_process() -> None:
    error = FakeMessage(None, 0, error_=KafkaError(KafkaError._FATAL, "fenced", fatal=True))
    consumer = FakeConsumer([[error]])

    with pytest.raises(KafkaException):
        _run(consumer)


def test_health_reports_assignment_and_a_stuck_loop() -> None:
    now = [100.0]
    loop = ConsumerLoop(
        FakeConsumer([]), RecordingProcessor([], 1), "payments", 10, clock=lambda: now[0]
    )
    assert loop.is_alive() and not loop.is_ready()

    now[0] += 61

    assert not loop.is_alive()
