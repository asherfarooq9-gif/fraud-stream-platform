import fakeredis
import pytest

from fraudstream.engine import DecisionEngine, VelocityLimits
from fraudstream.store import RedisStore
from helpers import make_txn, stub_model

LIMITS = VelocityLimits(max_count=3, max_amount=1000.0)


@pytest.fixture
def server() -> fakeredis.FakeServer:
    return fakeredis.FakeServer()


@pytest.fixture
def engine(server: fakeredis.FakeServer) -> DecisionEngine:
    store = RedisStore(
        fakeredis.FakeRedis(server=server), window_seconds=600, decision_ttl=60, retry_after=0
    )
    return DecisionEngine(stub_model(), store, LIMITS)


def _v(score: float) -> list[float]:
    return [score] + [0.0] * 27


def test_model_threshold_is_inclusive(engine: DecisionEngine) -> None:
    low, high = engine.decide(
        [make_txn("a", v=_v(0.49), card_id="x"), make_txn("b", v=_v(0.5), card_id="y")]
    )

    assert (low.decision, low.reasons) == ("approve", ())
    assert (high.decision, high.reasons) == ("review", ("model_score",))


def test_velocity_rule_flags_a_card_the_model_is_happy_with(engine: DecisionEngine) -> None:
    decisions = engine.decide([make_txn(f"e{i}") for i in range(4)])

    assert [d.decision for d in decisions] == ["approve"] * 3 + ["review"]
    assert decisions[3].reasons == ("velocity_count",)


def test_velocity_rule_flags_a_large_total(engine: DecisionEngine) -> None:
    decisions = engine.decide([make_txn("a", amount=600), make_txn("b", amount=600)])

    assert decisions[1].reasons == ("velocity_amount",)


def test_repeated_event_returns_the_original_decision_without_scoring_again(
    engine: DecisionEngine,
) -> None:
    [first] = engine.decide([make_txn("a")])
    calls = engine.model.booster.calls

    [second] = engine.decide([make_txn("a", v=_v(0.99))])

    assert second == first
    assert engine.model.booster.calls == calls


def test_duplicates_inside_one_batch_share_one_decision(engine: DecisionEngine) -> None:
    results = engine.decide([make_txn("a"), make_txn("b"), make_txn("a")])

    assert [r.event_id for r in results] == ["a", "b", "a"]
    assert results[0] == results[2]


def test_redis_outage_gives_model_only_decisions_marked_degraded(
    engine: DecisionEngine, server: fakeredis.FakeServer
) -> None:
    server.connected = False

    approve, review = engine.decide([make_txn("a"), make_txn("b", v=_v(0.9))])

    assert approve.degraded and review.degraded
    assert approve.velocity is None
    assert (approve.decision, review.decision) == ("approve", "review")


def test_engine_recovers_when_redis_returns(
    engine: DecisionEngine, server: fakeredis.FakeServer
) -> None:
    server.connected = False
    engine.decide([make_txn("a")])
    server.connected = True

    [after] = engine.decide([make_txn("b")])

    assert not after.degraded
    assert after.velocity is not None
