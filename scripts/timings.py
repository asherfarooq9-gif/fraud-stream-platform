"""Where the time goes: broker timestamps, the app's own histograms, and the machine's CPU."""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

PROMETHEUS = "http://localhost:9090"
SLOW_MS = 25
SCRAPE_SECONDS = 5  # scrape_interval in ops/prometheus/prometheus.yml
STAGES = {
    "whole_path": "fraudstream_end_to_end_seconds_bucket",
    "redis_and_scoring_per_batch": "fraudstream_decide_seconds_bucket",
    "broker_write_request": (
        'redpanda_kafka_request_latency_seconds_bucket{redpanda_request="produce"}'
    ),
}


@dataclass(frozen=True)
class Record:
    value: bytes
    appended_ms: int  # stamped by the broker, so all times come from one clock


Records = Mapping[str, Sequence[Record]]


def http(url: str, body: Any = None, key: str | None = None) -> tuple[int, Any]:
    headers = {"Content-Type": "application/json"} | ({"X-API-Key": key} if key else {})
    payload = None if body is None else json.dumps(body).encode()
    try:
        request = urllib.request.Request(url, payload, headers)
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, None


def query(expression: str) -> list[Any]:
    url = f"{PROMETHEUS}/api/v1/query?" + urllib.parse.urlencode({"query": expression})
    return list(http(url)[1]["data"]["result"])


def _wait_ms(event_id: str, payments: Records, decisions: Records) -> int:
    return decisions[event_id][0].appended_ms - payments[event_id][0].appended_ms


def latency_ms(ids: Sequence[str], payments: Records, decisions: Records) -> dict[str, float]:
    waits = [_wait_ms(e, payments, decisions) for e in ids]
    p50, p95, p99 = np.percentile(waits, [50, 95, 99])
    return {"p50": float(p50), "p95": float(p95), "p99": float(p99), "max": float(max(waits))}


def stalls(ids: Sequence[str], payments: Records, decisions: Records) -> list[dict[str, Any]]:
    """Group slow payments that were stored within half a second of each other."""
    slow = sorted(
        (payments[e][0].appended_ms, wait)
        for e in ids
        if (wait := _wait_ms(e, payments, decisions)) > SLOW_MS
    )
    start = min(payments[e][0].appended_ms for e in ids)
    groups: list[list[tuple[int, int]]] = []
    for item in slow:
        if groups and item[0] - groups[-1][-1][0] <= 500:
            groups[-1].append(item)
        else:
            groups.append([item])
    return [
        {
            "at_second": round((g[0][0] - start) / 1000, 1),
            "payments": len(g),
            "worst_ms": max(wait for _, wait in g),
        }
        for g in groups
    ]


def _number(expression: str) -> float | None:
    result = query(expression)
    value = float(result[0]["value"][1]) if result else float("nan")
    return None if np.isnan(value) else round(value, 4)


def stage_ms(seconds: int) -> dict[str, Any]:
    """Quantiles for the last `seconds`. They are interpolated inside histogram buckets."""
    time.sleep(SCRAPE_SECONDS + 1)  # let Prometheus collect the end of the phase
    window = f"[{seconds + SCRAPE_SECONDS}s]"
    return {
        stage: {
            f"p{q}": _number(
                f"1000 * histogram_quantile(0.{q}, sum by (le) (increase({series}{window})))"
            )
            for q in (50, 95, 99)
        }
        for stage, series in STAGES.items()
    }


class CpuMeter:
    """Share of all host CPU time that was busy since the meter was created (Linux)."""

    def __init__(self) -> None:
        self._start = self._read()

    @staticmethod
    def _read() -> tuple[int, int]:
        fields = [int(n) for n in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
        return sum(fields), fields[3] + fields[4]  # everything, idle + waiting for disk

    def busy(self) -> float:
        (total, idle), (total0, idle0) = self._read(), self._start
        return round(1 - (idle - idle0) / max(total - total0, 1), 3)
