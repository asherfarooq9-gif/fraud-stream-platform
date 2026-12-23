import fakeredis
import pytest
from prometheus_client import REGISTRY

from fraudstream.engine import DecisionEngine, VelocityLimits
from fraudstream.processor import BatchProcessor, PoisonLimitError, PublishError
from fraudstream.schemas import Transaction
from fraudstream.store import RedisStore, StoreUnavailableError
from helpers import (
    FakeMessage,
    FakeProducer,
    SimulatedCrash,
    make_txn,
    messages,
    stub_model,
)

POISON = [0.0, 13.0] + [0.0] * 26


@pytest.fixture
def engine() -> DecisionEngine:
    store = RedisStore(fakeredis.FakeRedis(), window_seconds=600, decision_ttl=60, retry_after=0)
    return DecisionEngine(stub_model(), store, VelocityLimits(3, 1000.0))


def _processor(engine: DecisionEngine, producer: FakeProducer) -> BatchProcessor:
    return BatchProcessor(engine, producer, "decisions", "dlq", drift_window=100)


def test_each_event_is_published_with_its_id_as_key(engine: DecisionEngine) -> None:
    producer = FakeProducer()

    _processor(engine, producer).process(messages(make_txn("a"), make_txn("b")))

    assert [m["key"] for m in producer.sent] == ["a", "b"]
    assert [d["event_id"] for d in producer.values("decisions")] == ["a", "b"]


def test_invalid_message_goes_to_dlq_with_origin_and_without_payload_in_the_error(
    engine: DecisionEngine,
) -> None:
    producer = FakeProducer()
    bad = FakeMessage(b'{"event_id": "4111111111111111"}', offset_=8, partition_=2)

    _processor(engine, producer).process([*messages(make_txn("a"), start=7), bad])

    [dead] = [m for m in producer.sent if m["topic"] == "dlq"]
    headers = dict(dead["headers"])
    assert dead["value"] == bad.raw
    assert headers["source"] == b"payments/2/8"
    assert b"card_id" in headers["error"]
    assert b"4111" not in headers["error"]
    assert len(producer.values("decisions")) == 1


def test_message_without_a_value_goes_to_dlq(engine: DecisionEngine) -> None:
    producer = FakeProducer()

    _processor(engine, producer).process([FakeMessage(None, 0)])

    assert [m["topic"] for m in producer.sent] == ["dlq"]


def test_one_poison_event_does_not_block_its_neighbours(engine: DecisionEngine) -> None:
    producer = FakeProducer()

    _processor(engine, producer).process(
        messages(make_txn("a"), make_txn("bad", v=POISON), make_txn("c"))
    )

    assert [d["event_id"] for d in producer.values("decisions")] == ["a", "c"]
    assert len([m for m in producer.sent if m["topic"] == "dlq"]) == 1


def test_a_broken_model_stops_the_consumer_instead_of_draining_the_topic_to_the_dlq(
    engine: DecisionEngine,
) -> None:
    producer = FakeProducer()
    processor = _processor(engine, producer)

    with pytest.raises(PoisonLimitError):
        for i in range(20):
            processor.process(messages(make_txn(f"e{i}", v=POISON)))

    assert len(producer.sent) < 10


@pytest.mark.parametrize("producer", [FakeProducer(fail_delivery=True), FakeProducer(stuck=True)])
def test_undelivered_output_raises_so_offsets_are_not_committed(
    engine: DecisionEngine, producer: FakeProducer
) -> None:
    with pytest.raises(PublishError):
        _processor(engine, producer).process(messages(make_txn("a")))


@pytest.mark.parametrize("sent_before_crash", [0, 1, 2, 3])
def test_crash_at_any_point_of_publishing_never_changes_a_decision(
    engine: DecisionEngine, sent_before_crash: int
) -> None:
    """The offset is not committed after a crash, so the whole batch is delivered again."""
    batch = messages(*(make_txn(f"e{i}") for i in range(4)))
    before = FakeProducer(crash_after=sent_before_crash)
    with pytest.raises(SimulatedCrash):
        _processor(engine, before).process(batch)
    after = FakeProducer()

    _processor(engine, after).process(batch)

    published = before.values("decisions") + after.values("decisions")
    per_event = {f"e{i}": {str(d) for d in published if d["event_id"] == f"e{i}"} for i in range(4)}
    assert all(len(versions) == 1 for versions in per_event.values())
    assert len(published) == 4 + sent_before_crash


@pytest.mark.parametrize(
    ("seconds_apart", "expected"),
    [
        (1, [1, 2, 3]),
        # Same timestamp: on the second attempt all three are "at or before" each other.
        # Each payment is still counted once, so the total never exceeds three.
        (0, [3, 3, 3]),
    ],
)
def test_crash_between_velocity_update_and_saving_does_not_double_count(
    engine: DecisionEngine,
    monkeypatch: pytest.MonkeyPatch,
    seconds_apart: int,
    expected: list[int],
) -> None:
    batch = messages(*(make_txn(f"e{i}", event_time=1000 + i * seconds_apart) for i in range(3)))

    def crash(*_: object) -> None:
        raise SimulatedCrash

    with monkeypatch.context() as patch, pytest.raises(SimulatedCrash):
        patch.setattr(engine.store, "save", crash)
        _processor(engine, FakeProducer()).process(batch)
    producer = FakeProducer()
    _processor(engine, producer).process(batch)

    assert [d["velocity"]["count"] for d in producer.values("decisions")] == expected
    assert {d["decision"] for d in producer.values("decisions")} == {"approve"}


def test_drift_is_exported_after_a_full_window(engine: DecisionEngine) -> None:
    txns: list[Transaction] = [make_txn(f"e{i}", card_id=f"c{i}") for i in range(100)]

    _processor(engine, FakeProducer()).process(messages(*txns))

    value = REGISTRY.get_sample_value("fraudstream_feature_psi", {"feature": "V5"})
    assert value is not None and value > 0.25


def test_a_payment_from_the_future_is_refused_and_cannot_empty_the_velocity_window(
    engine: DecisionEngine,
) -> None:
    producer = FakeProducer()
    processor = _processor(engine, producer)
    future = make_txn("future").model_copy(update={"event_time": 9_000.0})

    processor.process(messages(*(make_txn(f"e{i}") for i in range(3)), future))
    processor.process(messages(make_txn("e3")))

    assert [m["key"] for m in producer.sent if m["topic"] == "dlq"] == ["payments/0/3"]
    assert producer.values("decisions")[-1]["velocity"]["count"] == 4


def test_known_limit_a_decision_that_could_not_be_saved_may_change_on_redelivery(
    engine: DecisionEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Documents the README limit: Redis fails between lookup and save, and nothing crashes."""
    producer, batch = FakeProducer(), messages(make_txn("a"))
    with monkeypatch.context() as broken:

        def unavailable(_: object) -> None:
            raise StoreUnavailableError

        broken.setattr(engine.store, "save", unavailable)
        _processor(engine, producer).process(batch)
    _processor(engine, producer).process(batch)

    first, second = producer.values("decisions")
    assert (first["degraded"], second["degraded"]) == (True, False)
