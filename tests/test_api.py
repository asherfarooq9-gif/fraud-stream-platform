import fakeredis
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from fraudstream.api import MAX_BODY_BYTES, create_app
from fraudstream.config import ApiSettings
from fraudstream.engine import DecisionEngine, VelocityLimits
from fraudstream.store import RedisStore
from helpers import make_txn, stub_model

KEY = "unit-test-key-0123456789"
HEADERS = {"X-API-Key": KEY}


@pytest.fixture
def server() -> fakeredis.FakeServer:
    return fakeredis.FakeServer()


@pytest.fixture
def client(server: fakeredis.FakeServer) -> TestClient:
    store = RedisStore(
        fakeredis.FakeRedis(server=server), window_seconds=600, decision_ttl=60, retry_after=0
    )
    engine = DecisionEngine(stub_model(), store, VelocityLimits(3, 1000.0))
    return TestClient(create_app(engine, KEY))


def test_scoring_the_same_event_twice_returns_the_same_decision(client: TestClient) -> None:
    body = make_txn("a", v=[0.9] + [0.0] * 27).model_dump()

    first = client.post("/v1/decisions", json=body, headers=HEADERS)
    second = client.post("/v1/decisions", json=body, headers=HEADERS)

    assert first.status_code == 200
    assert first.json()["decision"] == "review"
    assert second.json() == first.json()


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": "é".encode()}])
def test_missing_or_wrong_key_is_refused(client: TestClient, headers: dict[str, str]) -> None:
    response = client.post("/v1/decisions", json=make_txn().model_dump(), headers=headers)

    assert response.status_code == 401


def test_invalid_payment_is_refused_without_echoing_its_values(client: TestClient) -> None:
    body = {**make_txn().model_dump(), "card_id": "4111 1111 1111 1111"}

    response = client.post("/v1/decisions", json=body, headers=HEADERS)

    assert response.status_code == 422
    assert "4111" not in response.text


def test_oversized_body_is_refused_with_and_without_a_length_header(client: TestClient) -> None:
    big = b"x" * (MAX_BODY_BYTES + 1)

    declared = client.post("/v1/decisions", content=big, headers=HEADERS)
    chunked = client.post("/v1/decisions", content=iter([big]), headers=HEADERS)

    assert (declared.status_code, chunked.status_code) == (413, 413)


def test_redis_outage_degrades_scoring_and_readiness_but_not_liveness(
    client: TestClient, server: fakeredis.FakeServer
) -> None:
    assert client.get("/readyz").json() == {"ready": True, "degraded": False}
    server.connected = False

    scored = client.post("/v1/decisions", json=make_txn().model_dump(), headers=HEADERS)

    assert scored.json()["degraded"] is True
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").json() == {"ready": True, "degraded": True}


def test_metrics_are_exposed(client: TestClient) -> None:
    client.get("/healthz")

    assert "fraudstream_http_requests_total" in client.get("/metrics").text


def test_api_refuses_to_start_with_a_short_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEY", "short")

    with pytest.raises(ValidationError):
        ApiSettings()
