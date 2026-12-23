"""Settings come from environment variables and are checked at start-up."""

from pathlib import Path
from typing import Annotated

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings

from fraudstream.engine import DecisionEngine, VelocityLimits
from fraudstream.model import FraudModel
from fraudstream.schemas import MAX_CLOCK_SKEW
from fraudstream.store import RedisStore, connect


class EngineSettings(BaseSettings):
    redis_url: SecretStr
    model_dir: Path = Path("models")
    log_level: str = "INFO"
    # At least the clock skew: Redis keeps twice the window behind the newest accepted payment.
    velocity_window_seconds: Annotated[int, Field(ge=MAX_CLOCK_SKEW)] = 600
    velocity_max_count: Annotated[int, Field(gt=0)] = 5
    velocity_max_amount: Annotated[float, Field(gt=0)] = 5000.0
    # Longer than the 7-day topic retention, so any payment that can be replayed is still known.
    decision_ttl_seconds: Annotated[int, Field(gt=0)] = 8 * 24 * 3600
    redis_retry_after_seconds: Annotated[float, Field(ge=0)] = 5.0

    def build_engine(self) -> DecisionEngine:
        store = RedisStore(
            connect(self.redis_url.get_secret_value()),
            window_seconds=self.velocity_window_seconds,
            decision_ttl=self.decision_ttl_seconds,
            retry_after=self.redis_retry_after_seconds,
        )
        limits = VelocityLimits(self.velocity_max_count, self.velocity_max_amount)
        return DecisionEngine(FraudModel.load(self.model_dir), store, limits)


class ConsumerSettings(EngineSettings):
    kafka_brokers: str
    group_id: str = "fraud-scorer"
    payments_topic: str = "payments"
    decisions_topic: str = "decisions"
    dlq_topic: str = "payments.dlq"
    max_batch: Annotated[int, Field(gt=0, le=10_000)] = 200
    drift_window: Annotated[int, Field(ge=100)] = 5000
    metrics_port: int = 9100


class ApiSettings(EngineSettings):
    api_key: Annotated[SecretStr, Field(min_length=16)]
    port: int = 8000
