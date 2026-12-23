"""Message contracts. Everything that enters the system is validated here."""

from collections.abc import Sequence
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from fraudstream.drift import FloatArray

Identifier = Annotated[str, Field(pattern=r"\A[A-Za-z0-9_-]{1,64}\z")]
Reason = Literal["model_score", "velocity_count", "velocity_amount"]


class Transaction(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    event_id: Identifier
    card_id: Identifier
    event_time: Annotated[float, Field(gt=0)]  # seconds since the epoch
    amount: Annotated[float, Field(ge=0, le=10_000_000)]
    v: Annotated[tuple[float, ...], Field(min_length=28, max_length=28)]  # V1..V28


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
