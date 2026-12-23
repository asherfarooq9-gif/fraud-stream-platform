"""The end-to-end script's own verdict logic must be able to fail."""

import json
from types import SimpleNamespace

from e2e import Observer, corrupt_payload, exactly_one_decision
from timings import Record, latency_ms, stalls


def _r(value: str, at: int = 0) -> Record:
    return Record(value.encode(), at)


def test_identical_copies_are_one_effective_decision() -> None:
    result = exactly_one_decision(["a", "b"], {"a": [_r("x"), _r("x")], "b": [_r("y")]})

    assert result == {"events": 2, "missing": 0, "conflicting": 0, "repeated_copies": 1}


def test_missing_and_conflicting_decisions_are_found() -> None:
    result = exactly_one_decision(["a", "b"], {"a": [_r("x"), _r("z")]})

    assert (result["missing"], result["conflicting"]) == (1, 1)


def test_latency_uses_first_payment_and_first_decision_on_the_broker_clock() -> None:
    payments = {f"e{i}": [_r("p", 1000)] for i in range(100)}
    decisions = {f"e{i}": [_r("d", 1001 + i), _r("d", 9999)] for i in range(100)}

    result = latency_ms(list(payments), payments, decisions)

    assert (result["p50"], result["max"]) == (50.5, 100.0)


def _dead(value: bytes) -> SimpleNamespace:
    return SimpleNamespace(value=lambda: value, topic=lambda: "payments.dlq")


def test_dead_letters_of_an_earlier_run_are_not_counted() -> None:
    seen = Observer("run-2", start=False)

    for run in ("run-1", "run-2", "run-2"):
        seen.remember(_dead(corrupt_payload(run, 0)))

    assert seen.dead == {corrupt_payload("run-2", 0)}


def test_corrupt_payload_is_not_json() -> None:
    try:
        json.loads(corrupt_payload("run-1", 3))
    except ValueError:
        return
    raise AssertionError("the payload must be broken")


def test_slow_payments_close_together_are_one_stall() -> None:
    sent = {"a": 0, "b": 10, "c": 5000, "d": 9000}
    took = {"a": 90, "b": 80, "c": 60, "d": 1}
    payments = {e: [_r("p", at)] for e, at in sent.items()}
    decisions = {e: [_r("d", sent[e] + took[e])] for e in sent}

    result = stalls(list(sent), payments, decisions)

    assert result == [
        {"at_second": 0.0, "payments": 2, "worst_ms": 90},
        {"at_second": 5.0, "payments": 1, "worst_ms": 60},
    ]
