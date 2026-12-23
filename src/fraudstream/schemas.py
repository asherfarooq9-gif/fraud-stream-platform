"""Message contracts. Everything that enters the system is validated here."""

import time
from collections.abc import Sequence
from typing import Annotated, Literal

import numpy as np
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationInfo

from fraudstream.drift import FloatArray

Identifier = Annotated[str, Field(pattern=r"\A[A-Za-z0-9_-]{1,64}\z")]
Component = Annotated[float, Field(ge=-1000, le=1000)]
MAX_CLOCK_SKEW = 300  # seconds a sender's clock may run ahead of ours
Reason = Literal["model_score", "velocity_count", "velocity_amount"]


def _not_from_the_future(event_time: float, info: ValidationInfo) -> float:
    """One far-future payment would push every real one out of its card's velocity window.

    The stream passes the broker's timestamp, so reading a message again gives the same verdict.
    """
    received_at = (info.context or {}).get("received_at", time.time())
    if event_time > received_at + MAX_CLOCK_SKEW:
        raise ValueError("event_time is in the future")
    return event_time


class Transaction(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    event_id: Identifier
    card_id: Identifier
    # Seconds since the epoch. Old times are fine: history can be replayed.
    event_time: Annotated[float, Field(gt=0), AfterValidator(_not_from_the_future)]
    # The dataset's largest amount is 25,691 and its largest |V| is 121.
    amount: Annotated[float, Field(ge=0, le=1_000_000)]
    v: Annotated[tuple[Component, ...], Field(min_length=28, max_length=28)]  # V1..V28


class Velocity(BaseModel):
    model_config = ConfigDict(frozen=True)

    count: int
    amount: float


class Decision(BaseModel):
    model_config = ConfigDict(frozen=True)

    event_id: str
    card_id: str
    decision: Literal["approve", "review"]
    score: float
    reasons: tuple[Reason, ...]
    model_version: str
    degraded: bool  # True when Redis was unavailable: no velocity rule, no saved decision
    velocity: Velocity | None
    decided_at: float


def feature_matrix(txns: Sequence[Transaction]) -> FloatArray:
    """One row per transaction, columns in the order of fraudstream.model.FEATURES."""
    return np.array([[*t.v, t.amount] for t in txns], dtype=np.float64)
