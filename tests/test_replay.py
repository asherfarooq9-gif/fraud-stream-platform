import pandas as pd

from fraudstream.replay import build_events


def test_events_carry_the_real_values_and_repeatable_synthetic_cards(
    card_frame: pd.DataFrame,
) -> None:
    events = build_events(card_frame, count=50, run_id="r", seed=1)

    assert events == build_events(card_frame, count=50, run_id="r", seed=1)
    assert events[3].amount == card_frame["Amount"].iloc[3]
    assert events[3].v[13] == card_frame["V14"].iloc[3]
    assert len({e.event_id for e in events}) == 50
    assert 1 < len({e.card_id for e in events}) < 50


def test_more_events_than_rows_reuses_rows_with_new_ids_and_later_times(
    card_frame: pd.DataFrame,
) -> None:
    n = len(card_frame)

    events = build_events(card_frame, count=n + 5, run_id="r", seed=1)

    assert events[n].amount == events[0].amount
    assert events[n].event_id != events[0].event_id
    assert events[n].event_time > events[n - 1].event_time
