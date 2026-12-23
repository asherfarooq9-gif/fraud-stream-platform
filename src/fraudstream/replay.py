"""Send the newest 20% of the dataset (the test part) to Kafka as if payments arrived live.

V1..V28 and Amount are real. The dataset has no card ids, so card ids here are SYNTHETIC.
They only exercise the velocity rule; no accuracy claim is made for that rule.
"""

import argparse
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from confluent_kafka import Producer

from fraudstream import data
from fraudstream.model import FEATURES
from fraudstream.schemas import Transaction

BASE_TIME = 1_700_000_000.0  # the dataset only has seconds since its first payment
CARDS = 2000


def build_events(frame: pd.DataFrame, count: int, run_id: str, seed: int) -> list[Transaction]:
    """If `count` exceeds the rows available, rows repeat with new ids and later times."""
    rows = frame[list(FEATURES)].to_numpy(dtype=np.float64)
    times = frame["Time"].to_numpy(dtype=np.float64)
    span = times.max() - times.min() + 1
    popularity = 1.0 / np.arange(10, CARDS + 10)  # a few cards are used far more than others
    cards = np.random.default_rng(seed).choice(CARDS, size=count, p=popularity / popularity.sum())
    return [
        Transaction(
            event_id=f"{run_id}-{i:07d}",
            card_id=f"card-{cards[i]:05d}",
            event_time=BASE_TIME + float(times[i % len(rows)] + span * (i // len(rows))),
            amount=float(rows[i % len(rows), -1]),
            v=tuple(rows[i % len(rows), :-1].tolist()),
        )
        for i in range(count)
    ]


def send(
    brokers: str,
    topic: str,
    events: Sequence[Transaction],
    rate: float | None = None,
    on_sent: Callable[[int], None] = lambda _: None,
) -> None:
    """Send in order at `rate` events per second (or flat out), and fail if any is not stored."""
    errors: list[str] = []
    producer = Producer({"bootstrap.servers": brokers, "enable.idempotence": True, "linger.ms": 1})
    started = time.perf_counter()
    for i, event in enumerate(events):
        if rate and (wait := started + i / rate - time.perf_counter()) > 0:
            producer.poll(wait)
        while len(producer) > 50_000:
            producer.poll(0.1)
        producer.produce(
            topic,
            key=event.card_id,  # same card, same partition: its payments stay in order
            value=event.model_dump_json().encode(),
            on_delivery=lambda e, _: errors.append(str(e)) if e else None,
        )
        on_sent(i + 1)
    waiting = producer.flush(30)
    if waiting or errors:
        raise RuntimeError(f"{waiting} events unconfirmed, errors: {errors[:3]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brokers", default="localhost:19092")
    parser.add_argument("--topic", default="payments")
    parser.add_argument("--count", type=int, default=10_000)
    parser.add_argument("--rate", type=float, default=200, help="events per second")
    parser.add_argument("--run-id", default=f"replay-{int(time.time())}")
    parser.add_argument("--data", type=Path, default=data.DEFAULT_PATH)
    args = parser.parse_args()
    test = data.time_split(data.load(data.download(args.data))).test
    send(args.brokers, args.topic, build_events(test, args.count, args.run_id, 7), args.rate)


if __name__ == "__main__":
    main()
