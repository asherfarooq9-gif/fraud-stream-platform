"""Redis: online velocity features, and the saved decision that makes processing idempotent."""

import time
from collections.abc import Callable, Sequence
from typing import Any

import redis
from redis.backoff import ExponentialBackoff
from redis.retry import Retry

from fraudstream.schemas import Decision, Transaction, Velocity

_TIMEOUT_SECONDS = 0.25


class StoreUnavailableError(RuntimeError):
    """Redis cannot be used right now. Callers continue in degraded mode."""


def connect(url: str) -> redis.Redis:
    return redis.Redis.from_url(
        url,
        socket_connect_timeout=_TIMEOUT_SECONDS,
        socket_timeout=_TIMEOUT_SECONDS,
        retry=Retry(ExponentialBackoff(cap=0.1, base=0.01), retries=2),
    )


class RedisStore:
    """After a failure Redis is left alone for `retry_after` seconds.

    Without that pause every batch during an outage would wait for the full timeout.
    """

    def __init__(
        self,
        client: redis.Redis,
        *,
        window_seconds: int,
        decision_ttl: int,
        retry_after: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self._window = window_seconds
        self._ttl = decision_ttl
        self._retry_after = retry_after
        self._clock = clock
        self._blocked_until = float("-inf")

    def _run(self, call: Callable[[], Any]) -> Any:
        if self._clock() < self._blocked_until:
            raise StoreUnavailableError("redis failed recently, waiting before the next retry")
        try:
            return call()
        except redis.RedisError as error:
            self._blocked_until = self._clock() + self._retry_after
            raise StoreUnavailableError(str(error)) from error

    def ping(self) -> None:
        self._run(self._client.ping)

    def get_decisions(self, event_ids: Sequence[str]) -> dict[str, Decision]:
        raw = self._run(lambda: self._client.mget([f"decision:{e}" for e in event_ids]))
        return {
            event_id: Decision.model_validate_json(value)
            for event_id, value in zip(event_ids, raw, strict=True)
            if value is not None
        }

    def record_velocity(self, txns: Sequence[Transaction]) -> list[Velocity]:
        """Add each payment to its card's window and return the totals up to that payment.

        The event id is part of the sorted-set member, so replaying an event changes nothing.
        """
        pipe = self._client.pipeline(transaction=False)
        for txn in txns:
            key, now = f"velocity:{txn.card_id}", txn.event_time
            pipe.zadd(key, {f"{txn.event_id}|{round(txn.amount * 100)}": now})
            # Keep twice the window so that slightly late events still see their neighbours.
            pipe.zremrangebyscore(key, "-inf", now - 2 * self._window)
            pipe.zrangebyscore(key, f"({now - self._window}", now)
            pipe.expire(key, 2 * self._window)
        members_per_txn = self._run(pipe.execute)[2::4]
        return [_total(members) for members in members_per_txn]

    def save(self, decisions: Sequence[Decision]) -> list[Decision]:
        """Store each decision unless one exists; return whichever decision was stored first."""
        pipe = self._client.pipeline(transaction=False)
        for decision in decisions:
            pipe.set(
                f"decision:{decision.event_id}",
                decision.model_dump_json(),
                nx=True,
                get=True,
                ex=self._ttl,
            )
        return [
            decision if earlier is None else Decision.model_validate_json(earlier)
            for decision, earlier in zip(decisions, self._run(pipe.execute), strict=True)
        ]


def _total(members: Sequence[bytes]) -> Velocity:
    cents = [int(member.rsplit(b"|", 1)[1]) for member in members]
    return Velocity(count=len(cents), amount=sum(cents) / 100)
