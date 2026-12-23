"""Negative control: the consumer with deduplication removed. Never part of the image.

The end-to-end check must FAIL against this. Decisions are still saved, but the saved ones are
never used, so a payment that is processed twice gets two different decisions.
"""

from collections.abc import Sequence

from fraudstream import consumer
from fraudstream.schemas import Decision
from fraudstream.store import RedisStore

real_save = RedisStore.save


def save_but_ignore_earlier(self: RedisStore, decisions: Sequence[Decision]) -> list[Decision]:
    real_save(self, decisions)
    return list(decisions)


RedisStore.get_decisions = lambda self, event_ids: {}  # type: ignore[method-assign]
RedisStore.save = save_but_ignore_earlier  # type: ignore[method-assign]
consumer.main()
