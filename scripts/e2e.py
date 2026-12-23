"""End-to-end proof against the real stack. Linux only: it sends SIGKILL from the host with sudo.

Start the stack with `docker compose up -d`, then run `python scripts/e2e.py`.
Writes out/e2e.json by default and exits with status 1 if any check fails.
It can be run again without a reset.
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from confluent_kafka import Consumer, KafkaException, Producer, TopicPartition
from timings import CpuMeter, Record, Records, http, latency_ms, query, stage_ms, stalls

from fraudstream import data
from fraudstream.replay import build_events, send
from fraudstream.schemas import Transaction

BROKERS = "localhost:19092"
API = "http://localhost:8000"
TOPICS = ("payments", "decisions", "payments.dlq")
WARM_UP, LATENCY, BURST, CRASH, OUTAGE, RECOVERY = 1000, 6000, 20_000, 30_000, 1000, 500
LATENCY_RATE, CRASH_RATE = 200, 1000
KILLS, KILL_EVERY, DUPLICATES, CORRUPT = 6, 4000, 1000, 25


def exactly_one_decision(event_ids: Sequence[str], decisions: Records) -> dict[str, int]:
    """Kafka may hold repeated copies. They count as one decision only if byte-identical."""
    copies = [decisions.get(e, ()) for e in event_ids]
    return {
        "events": len(event_ids),
        "missing": sum(not c for c in copies),
        "conflicting": sum(len({r.value for r in c}) > 1 for c in copies),
        "repeated_copies": sum(max(len(c) - 1, 0) for c in copies),
    }


def corrupt_payload(run_id: str, number: int) -> bytes:
    """Broken JSON that names its run, so that an old dead letter cannot pass a new test."""
    return f'{{"run": "{run_id}", "corrupt": {number}'.encode()


class Observer:
    """Reads all three topics from the beginning and remembers every record.

    Payments and decisions carry the run in their event id. Dead letters of other runs are ignored.
    """

    def __init__(self, run_id: str, start: bool = True) -> None:
        self._run = f'"{run_id}"'.encode()
        self.payments: dict[str, list[Record]] = defaultdict(list)
        self.decisions: dict[str, list[Record]] = defaultdict(list)
        self.dead: set[bytes] = set()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read, daemon=True)
        if start:
            self._thread.start()

    def _read(self) -> None:
        consumer = Consumer({"bootstrap.servers": BROKERS, "group.id": "e2e-observer"})
        consumer.assign([TopicPartition(t, p, 0) for t in TOPICS for p in range(6)])
        while not self._stop.is_set():
            for message in consumer.consume(1000, timeout=0.2):
                if message.error() is None:
                    self.remember(message)
        consumer.close()

    def remember(self, message: Any) -> None:
        value = message.value() or b""
        if message.topic() == "payments.dlq":
            if self._run in value:
                self.dead.add(value)
            return
        target = self.payments if message.topic() == "payments" else self.decisions
        try:
            event_id = json.loads(value)["event_id"]
        except (ValueError, KeyError):
            return  # one of the corrupt messages this script sent
        target[event_id].append(Record(value, message.timestamp()[1]))

    def decided(self, ids: Sequence[str]) -> int:
        return sum(e in self.decisions for e in ids)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(10)


def compose(*args: str) -> str:
    command = ["docker", "compose", "--env-file", ".env.example", *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def wait_for(what: str, ready: Callable[[], bool], timeout: float = 120) -> None:
    deadline = time.monotonic() + timeout
    while not ready():
        if time.monotonic() > deadline:
            raise TimeoutError(f"timed out waiting for {what}")
        time.sleep(0.5)


def consumers() -> list[str]:
    return compose("ps", "-aq", "consumer").split()


def inspect(container: str, field: str) -> str:
    command = ["docker", "inspect", "-f", f"{{{{{field}}}}}", container]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def consumers_healthy() -> bool:
    return all(inspect(c, ".State.Health.Status") == "healthy" for c in consumers())


def sigkill(container: str) -> bool:
    """A real crash, sent from outside, so that Docker's restart policy has to do the recovery."""
    pid = inspect(container, ".State.Pid")
    return pid != "0" and subprocess.run(["sudo", "kill", "-9", pid], check=False).returncode == 0


def ids(events: Sequence[Transaction]) -> list[str]:
    return [e.event_id for e in events]


def run_latency(seen: Observer, warm: list[Transaction], events: list[Transaction]) -> Any:
    send(BROKERS, "payments", warm, LATENCY_RATE)
    cpu = CpuMeter()
    send(BROKERS, "payments", events, LATENCY_RATE)
    busy, wanted = cpu.busy(), ids(events)
    wait_for("latency phase", lambda: seen.decided(wanted) == len(wanted))
    return {
        "events": len(events),
        "events_per_second_sent": LATENCY_RATE,
        "milliseconds": latency_ms(wanted, seen.payments, seen.decisions),
        "repeated_copies": exactly_one_decision(wanted, seen.decisions)["repeated_copies"],
        "stage_milliseconds": stage_ms(LATENCY // LATENCY_RATE),
        "host_cpu_busy": busy,
        "stalls": stalls(wanted, seen.payments, seen.decisions),
    }


def run_throughput(seen: Observer, events: list[Transaction]) -> Any:
    """Queue a backlog while the consumers are stopped, then time how fast it is cleared."""
    compose("stop", "consumer")
    send(BROKERS, "payments", events)
    compose("start", "consumer")
    wanted = ids(events)
    wait_for("throughput phase", lambda: seen.decided(wanted) == len(wanted), 180)
    times = [seen.decisions[e][0].appended_ms for e in wanted]
    seconds = (max(times) - min(times)) / 1000
    return {
        "backlog": len(events),
        "seconds": seconds,
        "decisions_per_second": round(len(events) / seconds),
    }


def send_corrupt(run_id: str) -> None:
    producer = Producer({"bootstrap.servers": BROKERS})
    for i in range(CORRUPT):
        producer.produce("payments", key=f"bad-{i}", value=corrupt_payload(run_id, i))
    if producer.flush(30):
        raise RuntimeError("corrupt messages were not delivered")


def run_crash(seen: Observer, events: list[Transaction], run_id: str) -> Any:
    wanted, kills = ids(events), []
    sent = [0]
    # Upstream retries: the last DUPLICATES payments are sent again at the end.
    stream = [*events, *events[-DUPLICATES:]]
    sender = threading.Thread(
        target=send,
        args=(BROKERS, "payments", stream, CRASH_RATE),
        kwargs={"on_sent": lambda n: sent.__setitem__(0, n)},
    )
    restarts_before = sum(int(inspect(c, ".RestartCount")) for c in consumers())
    corrupter = threading.Thread(target=send_corrupt, args=(run_id,))
    sender.start()
    corrupter.start()
    for i in range(KILLS):
        # Tied to progress, not to a clock: a slow machine must not push a kill past the end.
        target = (i + 1) * KILL_EVERY
        wait_for(f"{target} payments sent", lambda target=target: sent[0] >= target)
        if sigkill(consumers()[i % 2]):
            kills.append({"sent": sent[0], "decided": seen.decided(wanted)})
    sender.join()
    corrupter.join()
    wait_for("crash phase", lambda: seen.decided(wanted) == len(wanted), 180)
    wait_for("dead letters", lambda: len(seen.dead) >= CORRUPT)
    time.sleep(5)  # let any late repeated copies arrive before judging
    restarts = sum(int(inspect(c, ".RestartCount")) for c in consumers()) - restarts_before
    return {
        "kills": kills,
        "container_restarts": restarts,
        "duplicate_payments_sent": DUPLICATES,
        "corrupt_messages_sent": CORRUPT,
        "distinct_dead_letters": len(seen.dead),
        **exactly_one_decision(wanted, seen.decisions),
    }


def rewind_group() -> bool:
    """Set the consumers' committed position back to zero. Kafka refuses while any is a member."""
    consumer = Consumer({"bootstrap.servers": BROKERS, "group.id": "fraud-scorer"})
    try:
        start = [TopicPartition("payments", p, 0) for p in range(6)]
        return all(tp.error is None for tp in consumer.commit(offsets=start, asynchronous=False))
    except KafkaException:
        return False
    finally:
        consumer.close()


def run_redelivery(seen: Observer, wanted: list[str]) -> Any:
    """Published but not committed: the state left by a crash between those two steps.

    A random SIGKILL rarely lands in that short window, so this creates it for every payment.
    Decisions contain the time they were made, so deciding again would change the bytes.
    """
    before = exactly_one_decision(wanted, seen.decisions)["repeated_copies"]
    compose("stop", "consumer")
    wait_for("the consumer group to be empty", rewind_group)
    compose("start", "consumer")
    # Count stored messages, not payments: the deliberate duplicates are processed again too.
    messages = sum(len(seen.payments[e]) for e in wanted)
    expected = before + messages
    wait_for(
        "every payment to be processed again",
        lambda: exactly_one_decision(wanted, seen.decisions)["repeated_copies"] >= expected,
        180,
    )
    after = exactly_one_decision(wanted, seen.decisions)
    return {
        "payments": len(wanted),
        "messages_stored": messages,
        "messages_processed_again": after["repeated_copies"] - before,
        "changed_decisions": after["conflicting"],
    }


def degraded_count(seen: Observer, wanted: list[str]) -> int:
    return sum(json.loads(seen.decisions[e][0].value)["degraded"] for e in wanted)


def run_outage(seen: Observer, during: list[Transaction], after: list[Transaction]) -> Any:
    wait_for("healthy consumers", consumers_healthy)
    compose("stop", "redis")
    send(BROKERS, "payments", during, LATENCY_RATE)
    wait_for("decisions without redis", lambda: seen.decided(ids(during)) == len(during))
    api_status, api_body = http(f"{API}/readyz")
    compose("start", "redis")
    time.sleep(12)  # longer than the pause before the app tries Redis again
    send(BROKERS, "payments", after, LATENCY_RATE)
    wait_for("decisions after recovery", lambda: seen.decided(ids(after)) == len(after))
    # Known limit: nothing was saved during the outage, so the same payments are decided anew.
    send(BROKERS, "payments", during, LATENCY_RATE)
    again = ids(during)
    wait_for(
        "outage payments sent again",
        lambda: exactly_one_decision(again, seen.decisions)["repeated_copies"] >= len(again),
    )
    return {
        "events_during_outage": len(during),
        "degraded_decisions_during_outage": degraded_count(seen, ids(during)),
        "api_ready_during_outage": api_status == 200 and api_body["degraded"],
        "events_after_recovery": len(after),
        "degraded_decisions_after_recovery": degraded_count(seen, ids(after)),
        "outage_decisions_changed_when_sent_again": exactly_one_decision(again, seen.decisions)[
            "conflicting"
        ],
    }


def run_api(seen: Observer, streamed: Transaction, key: str) -> Any:
    body = streamed.model_dump()
    status, decision = http(f"{API}/v1/decisions", body, key)
    return {
        "status": status,
        "same_decision_as_stream": decision
        == json.loads(seen.decisions[streamed.event_id][0].value),
        "status_without_key": http(f"{API}/v1/decisions", body)[0],
    }


def run_monitoring(grafana_password: str, seconds: int) -> Any:
    wait_for("both consumers in Prometheus", lambda: len(query('up{job="consumer"} == 1')) == 2)
    wait_for("broker lag in Prometheus", lambda: bool(query("fraudstream:broker_lag")))
    login = f"admin:{grafana_password}"
    dashboard = subprocess.run(
        ["curl", "-sf", "-u", login, "http://localhost:3000/api/dashboards/uid/fraudstream"],
        check=False,
        capture_output=True,
    )
    fired = query(
        f'count by (alertname) (max_over_time(ALERTS{{alertstate="firing"}}[{seconds}s]))'
    )
    return {
        "alerts_fired": sorted(r["metric"]["alertname"] for r in fired),
        "targets_up": {r["metric"]["job"]: int(r["value"][1]) for r in query("sum by(job)(up)")},
        "broker_lag_at_end": float(query("fraudstream:broker_lag")[0]["value"][1]),
        "grafana_dashboard_loaded": dashboard.returncode == 0,
    }


def verdicts(r: dict[str, Any]) -> dict[str, bool]:
    crash, outage, api, monitoring = r["crash"], r["redis_outage"], r["api"], r["monitoring"]
    return {
        "every_event_has_a_decision": crash["missing"] == 0,
        "no_event_has_two_different_decisions": crash["conflicting"] == 0,
        "processing_everything_again_changes_nothing": r["redelivery"]["changed_decisions"] == 0
        and r["redelivery"]["messages_processed_again"]
        >= WARM_UP + LATENCY + BURST + CRASH + DUPLICATES,
        "every_kill_hit_a_running_stream": len(crash["kills"]) == KILLS
        and all(k["sent"] < CRASH for k in crash["kills"]),
        "docker_restarted_the_consumer_each_time": crash["container_restarts"] == KILLS,
        "corrupt_messages_are_in_the_dlq": crash["distinct_dead_letters"] == CORRUPT,
        "scoring_continues_without_redis": outage["degraded_decisions_during_outage"] == OUTAGE
        and outage["api_ready_during_outage"],
        "full_mode_returns_after_the_outage": outage["degraded_decisions_after_recovery"] == 0,
        "api_agrees_with_the_stream": api["status"] == 200 and api["same_decision_as_stream"],
        "api_needs_a_key": api["status_without_key"] == 401,
        "monitoring_sees_everything": monitoring["targets_up"]
        == {"consumer": 2, "api": 1, "redpanda": 1}
        and monitoring["grafana_dashboard_loaded"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("out/e2e.json"))
    args = parser.parse_args()
    env = dict(
        line.split("=", 1)
        for line in Path(".env.example").read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    test_part = data.time_split(data.load(data.download())).test
    sizes = (WARM_UP, LATENCY, BURST, CRASH, OUTAGE, RECOVERY)
    # A new run id each time: payment ids from an earlier run would already be decided.
    run_id, started = f"e2e-{int(time.time())}", time.monotonic()
    events = build_events(test_part, sum(sizes), run_id, seed=7)
    cuts = np.cumsum((0, *sizes))
    warm, latency, burst, crash, during, after = (events[a:b] for a, b in itertools.pairwise(cuts))
    wait_for("healthy consumers", consumers_healthy)
    seen = Observer(run_id)
    result: dict[str, Any] = {"machine": f"{os.cpu_count()} CPUs, everything on one host"}
    result["latency"] = run_latency(seen, warm, latency)
    result["throughput"] = run_throughput(seen, burst)
    result["crash"] = run_crash(seen, crash, run_id)
    result["redelivery"] = run_redelivery(seen, ids([*warm, *latency, *burst, *crash]))
    result["redis_outage"] = run_outage(seen, during, after)
    result["api"] = run_api(seen, crash[0], env["API_KEY"])
    result["monitoring"] = run_monitoring(env["GRAFANA_PASSWORD"], int(time.monotonic() - started))
    seen.close()
    result["checks"] = verdicts(result)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if all(result["checks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
