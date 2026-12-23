"""Turns payments into decisions. Shared by the stream consumer and the HTTP API."""

import time
from collections.abc import Sequence
from dataclasses import dataclass

from fraudstream import metrics
from fraudstream.model import FraudModel
from fraudstream.schemas import Decision, Reason, Transaction, Velocity, feature_matrix
from fraudstream.store import RedisStore, StoreUnavailableError


@dataclass(frozen=True)
class VelocityLimits:
    max_count: int
    max_amount: float


class DecisionEngine:
    def __init__(self, model: FraudModel, store: RedisStore, limits: VelocityLimits) -> None:
        self.model = model
        self.store = store
        self._limits = limits

    def decide(self, txns: Sequence[Transaction]) -> list[Decision]:
        """One decision per input, in order. An event id that was seen before keeps its decision."""
        if not txns:
            return []
        with metrics.DECIDE_SECONDS.time():
            unique = {t.event_id: t for t in reversed(txns)}  # first occurrence wins
            known = self._load(list(unique))
            fresh = [t for t in reversed(unique.values()) if t.event_id not in known]
            metrics.DUPLICATES.inc(len(txns) - len(fresh))
            decided = {d.event_id: d for d in self._decide_fresh(fresh)} if fresh else {}
        by_id = {**known, **decided}
        return [by_id[t.event_id] for t in txns]

    def _load(self, event_ids: Sequence[str]) -> dict[str, Decision]:
        try:
            known = self.store.get_decisions(event_ids)
        except StoreUnavailableError:
            metrics.REDIS_UP.set(0)
            return {}
        metrics.REDIS_UP.set(1)
        return known

    def _decide_fresh(self, txns: Sequence[Transaction]) -> list[Decision]:
        scores = self.model.score(feature_matrix(txns))
        velocities: Sequence[Velocity | None]
        try:
            velocities = self.store.record_velocity(txns)
        except StoreUnavailableError:
            velocities = [None] * len(txns)
        decisions = [
            self._decision(txn, float(score), velocity)
            for txn, score, velocity in zip(txns, scores, velocities, strict=True)
        ]
        saved = self._save(decisions)
        for decision in saved:
            metrics.DECISIONS.labels(decision.decision, str(decision.degraded).lower()).inc()
            for reason in decision.reasons:
                metrics.REASONS.labels(reason).inc()
        return saved

    def _save(self, decisions: list[Decision]) -> list[Decision]:
        try:
            return self.store.save(decisions)
        except StoreUnavailableError:
            metrics.REDIS_UP.set(0)
            return [d.model_copy(update={"degraded": True}) for d in decisions]

    def _decision(self, txn: Transaction, score: float, velocity: Velocity | None) -> Decision:
        reasons: list[Reason] = []
        if score >= self.model.threshold:
            reasons.append("model_score")
        if velocity is not None and velocity.count > self._limits.max_count:
            reasons.append("velocity_count")
        if velocity is not None and velocity.amount > self._limits.max_amount:
            reasons.append("velocity_amount")
        return Decision(
            event_id=txn.event_id,
            card_id=txn.card_id,
            decision="review" if reasons else "approve",
            score=score,
            reasons=tuple(reasons),
            model_version=self.model.version,
            degraded=velocity is None,
            velocity=velocity,
            decided_at=time.time(),
        )
