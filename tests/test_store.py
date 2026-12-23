from collections.abc import Iterator

import fakeredis
import pytest
import redis

from fraudstream.schemas import Decision
from fraudstream.store import RedisStore, StoreUnavailableError
from helpers import make_txn


@pytest.fixture
def server() -> fakeredis.FakeServer:
    return fakeredis.FakeServer()


@pytest.fixture
def client(server: fakeredis.FakeServer) -> Iterator[redis.Redis]:
    yield fakeredis.FakeRedis(server=server)


@pytest.fixture
def store(client: redis.Redis) -> RedisStore:
    return RedisStore(client, window_seconds=600, decision_ttl=3600, retry_after=5)


def _decision(event_id: str, score: float = 0.1) -> Decision:
    return Decision(
        event_id=event_id,
        card_id="card-1",
        decision="approve",
        score=score,
        reasons=(),
        model_version="m",
        degraded=False,
        velocity=None,
        decided_at=1.0,
    )


def test_velocity_counts_only_the_same_card_inside_the_window(store: RedisStore) -> None:
    store.record_velocity([make_txn("a", event_time=1000, amount=5)])
    store.record_velocity([make_txn("other", card_id="card-2", event_time=1100, amount=999)])

    [near] = store.record_velocity([make_txn("b", event_time=1500, amount=7.25)])
    [far] = store.record_velocity([make_txn("c", event_time=1700, amount=1)])

    assert (near.count, near.amount) == (2, 12.25)
    assert (far.count, far.amount) == (2, 8.25)


def test_velocity_is_not_inflated_when_an_event_is_processed_twice(store: RedisStore) -> None:
    first = store.record_velocity([make_txn("a")])
    again = store.record_velocity([make_txn("a")])

    assert first == again


def test_late_event_does_not_count_payments_made_after_it(store: RedisStore) -> None:
    store.record_velocity([make_txn("future", event_time=1300)])

    [late] = store.record_velocity([make_txn("late", event_time=1200)])

    assert late.count == 1


def test_first_saved_decision_wins(store: RedisStore) -> None:
    store.save([_decision("a", 0.1)])

    [kept] = store.save([_decision("a", 0.9)])

    assert kept.score == 0.1
    assert store.get_decisions(["a", "missing"]) == {"a": _decision("a", 0.1)}


def test_every_key_expires(store: RedisStore, client: redis.Redis) -> None:
    store.record_velocity([make_txn("a")])
    store.save([_decision("a")])

    assert all(client.ttl(key) > 0 for key in client.scan_iter())
    assert client.dbsize() == 2


def test_outage_raises_then_skips_redis_until_the_retry_time(
    server: fakeredis.FakeServer, client: redis.Redis
) -> None:
    now = [0.0]
    store = RedisStore(
        client, window_seconds=600, decision_ttl=3600, retry_after=5, clock=lambda: now[0]
    )
    server.connected = False
    with pytest.raises(StoreUnavailableError):
        store.get_decisions(["a"])

    server.connected = True
    with pytest.raises(StoreUnavailableError, match="retry"):
        store.get_decisions(["a"])
    now[0] = 5.1

    assert store.get_decisions(["a"]) == {}
