"""Stream consumer: read a batch, process it, and only then commit its offsets.

That order gives at-least-once delivery. Saved decisions in Redis make the repeats harmless.
"""

import logging
import signal
import socket
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from confluent_kafka import Consumer, KafkaException, Producer, TopicPartition

from fraudstream import logs, metrics
from fraudstream.config import ConsumerSettings
from fraudstream.health import serve
from fraudstream.processor import BatchProcessor

log = logging.getLogger(__name__)
STUCK_AFTER_SECONDS = 60.0


class Processor(Protocol):
    def process(self, messages: Sequence[Any]) -> None: ...


class ConsumerLoop:
    def __init__(
        self,
        consumer: Any,
        processor: Processor,
        topic: str,
        max_batch: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._consumer = consumer
        self._processor = processor
        self._topic = topic
        self._max_batch = max_batch
        self._clock = clock
        self._last_turn = clock()
        self._assigned = False
        self._running = True

    def stop(self, *_: object) -> None:
        """Finish the current batch, then leave. Safe to use as a signal handler."""
        self._running = False

    def is_alive(self) -> bool:
        return self._clock() - self._last_turn < STUCK_AFTER_SECONDS

    def is_ready(self) -> bool:
        return self._assigned

    def run(self) -> None:
        self._consumer.subscribe(
            [self._topic], on_assign=self._on_assign, on_revoke=self._on_revoke
        )
        try:
            while self._running:
                self._last_turn = self._clock()
                batch = self._next_batch()
                if batch:
                    self._processor.process(batch)
                    self._commit(batch)
        finally:
            self._consumer.close()

    def _on_assign(self, _: Any, partitions: list[Any]) -> None:
        self._assigned = bool(partitions)
        log.info("partitions assigned", extra={"count": len(partitions)})

    def _on_revoke(self, _: Any, partitions: list[Any]) -> None:
        self._assigned = False
        metrics.LAG.clear()
        log.info("partitions revoked", extra={"count": len(partitions)})

    def _next_batch(self) -> list[Any]:
        """Wait for one message, then add whatever has already arrived.

        `consume(n, timeout)` alone would hold a lone payment back until the timeout.
        """
        first = self._consumer.poll(1.0)
        if first is None:
            return []
        rest = self._consumer.consume(self._max_batch - 1, timeout=0) if self._max_batch > 1 else []
        return [m for m in (first, *rest) if self._is_payment(m)]

    @staticmethod
    def _is_payment(message: Any) -> bool:
        error = message.error()
        if error is None:
            return True
        if error.fatal():
            raise KafkaException(error)
        log.warning("kafka event", extra={"error": str(error)})  # the client recovers by itself
        return False

    def _commit(self, batch: list[Any]) -> None:
        next_offsets: dict[int, int] = {}
        for message in batch:
            next_offsets[message.partition()] = message.offset() + 1
        offsets = [TopicPartition(self._topic, p, o) for p, o in next_offsets.items()]
        try:
            self._consumer.commit(offsets=offsets, asynchronous=False)
        except KafkaException as error:
            if error.args[0].fatal():
                raise
            # Usually a rebalance: the new owner repeats this batch and finds saved decisions.
            metrics.COMMIT_FAILURES.inc()
            log.warning("commit failed", extra={"error": str(error)})
        for tp in offsets:
            _, high = self._consumer.get_watermark_offsets(tp, cached=True)
            metrics.LAG.labels(str(tp.partition)).set(max(high - tp.offset, 0))


def build_loop(settings: ConsumerSettings) -> ConsumerLoop:
    engine = settings.build_engine()
    producer = Producer(
        {
            "bootstrap.servers": settings.kafka_brokers,
            "enable.idempotence": True,  # retries inside the client cannot add duplicates
            "acks": "all",
            "delivery.timeout.ms": 15_000,
            "linger.ms": 1,
        }
    )
    consumer = Consumer(
        {
            "bootstrap.servers": settings.kafka_brokers,
            "group.id": settings.group_id,
            # A restarted container keeps its hostname, so it gets its partitions back at once.
            "group.instance.id": socket.gethostname(),
            "session.timeout.ms": 10_000,
            "enable.auto.commit": False,
            "auto.offset.reset": "earliest",
            "fetch.wait.max.ms": 10,
        }
    )
    processor = BatchProcessor(
        engine, producer, settings.decisions_topic, settings.dlq_topic, settings.drift_window
    )
    return ConsumerLoop(consumer, processor, settings.payments_topic, settings.max_batch)


def main() -> None:
    settings = ConsumerSettings()
    logs.configure(settings.log_level)
    loop = build_loop(settings)
    signal.signal(signal.SIGTERM, loop.stop)
    signal.signal(signal.SIGINT, loop.stop)
    server = serve(settings.metrics_port, {"/healthz": loop.is_alive, "/readyz": loop.is_ready})
    try:
        loop.run()
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
