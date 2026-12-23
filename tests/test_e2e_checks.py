"""The end-to-end script's own verdict logic must be able to fail."""

from e2e import Record, exactly_one_decision, latency_ms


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
