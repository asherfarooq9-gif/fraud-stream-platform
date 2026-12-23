import json
import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from fraudstream.config import ConsumerSettings
from fraudstream.logs import JsonFormatter
from fraudstream.schemas import MAX_CLOCK_SKEW
from helpers import make_txn


def test_log_lines_are_json_with_extra_fields_and_the_exception() -> None:
    try:
        raise ValueError("boom")
    except ValueError as error:
        info = (type(error), error, error.__traceback__)
    record = logging.LogRecord("n", logging.ERROR, "f", 1, "hello %s", ("x",), info)
    record.source = "payments/0/1"

    line = json.loads(JsonFormatter().format(record))

    assert (line["message"], line["source"]) == ("hello x", "payments/0/1")
    assert "boom" in line["exception"]


def test_real_model_and_real_redis_client_degrade_when_nothing_is_listening(
    monkeypatch: pytest.MonkeyPatch, shipped_model_dir: Path
) -> None:
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:1/0")
    monkeypatch.setenv("KAFKA_BROKERS", "unused:9092")
    monkeypatch.setenv("MODEL_DIR", str(shipped_model_dir))
    engine = ConsumerSettings().build_engine()

    [decision] = engine.decide([make_txn("a")])

    assert decision.degraded
    assert 0 <= decision.score <= 1


def test_velocity_window_must_cover_the_allowed_clock_skew(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REDIS_URL", "redis://x")
    monkeypatch.setenv("KAFKA_BROKERS", "x:1")
    monkeypatch.setenv("VELOCITY_WINDOW_SECONDS", str(MAX_CLOCK_SKEW - 1))

    with pytest.raises(ValidationError, match="velocity_window_seconds"):
        ConsumerSettings()
