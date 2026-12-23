"""Strategies described with rules: reading them, and the trades they make."""

import numpy as np
import pytest

from trading.rules import (REASONS, TIMEFRAMES, Market, RuleError, clean_strategy, describe,
                           evaluate, run)

TF, DAY = TIMEFRAMES["5m"], TIMEFRAMES["1d"]
FALL = {"type": "change", "op": "falls", "pct": 1, "n": 5, "unit": "minutes"}


def strategy(entry=(FALL,), side="buy", **ex):
    return {"side": side, "entry": list(entry), "exit": ex}


def market(close, day_bars=None):
    """Fills at the next bar's close-to-open price: here simply the next close."""
    P = np.atleast_2d(np.asarray(close, float))
    T = P.shape[1]
    new_day = np.arange(T) % (day_bars or T) == 0
    clock = 570 + 5 * (np.arange(T) % (day_bars or T) + 1)
    return Market(P, np.concatenate([P[:, 1:], P[:, -1:]], axis=1), new_day, clock)


def trades(s, m, tf=TF):
    t = run(clean_strategy(s, tf), m, tf)
    return [(int(a), int(b), int(c), REASONS[d]) for a, b, c, d in zip(t.row, t.buy, t.sell, t.reason)]


def test_opens_on_the_signal_and_closes_after_the_time_held():
    m = market([100, 100, 98, 98, 98, 98, 98, 98])
    assert trades(strategy(hold={"n": 10, "unit": "minutes"}), m) == [(0, 2, 4, "time limit")]


def test_first_exit_wins_and_stop_and_target_use_the_fill_price():
    m = market([[100, 98, 97, 97, 100, 100, 100], [100, 98, 97, 97, 90, 90, 90]])
    got = trades(strategy(hold={"n": 25, "unit": "minutes"}, target_pct=2, stop_pct=2), m)
    assert got[0] == (0, 1, 4, "profit target")
    assert (1, 1, 4, "stop loss") in got


def test_short_mirrors_the_stop():
    m = market([100, 98, 97, 97, 100, 100, 100])
    assert trades(strategy(side="short", stop_pct=2), m)[0] == (0, 1, 4, "stop loss")


def test_day_only_trades_end_before_the_close():
    close = np.full(30, 100.0)
    close[8:] = 98  # signal at bar 8 of 10: too late to open
    close[13:] = 96  # signal at bar 13, day ends at bar 19
    got = trades(strategy(end_of_day=True), market(close, day_bars=10))
    assert got == [(0, 13, 18, "end of day")]


def test_open_trade_is_closed_when_the_data_ends():
    assert trades(strategy(stop_pct=50), market([100, 98, 98, 98])) == [(0, 1, 3, "end of data")]


CONDITIONS = [
    FALL, {"type": "average", "op": "above", "n": 30, "unit": "minutes"},
    {"type": "averages", "op": "below", "n": 10, "unit": "minutes", "slow_n": 1, "slow_unit": "hours"},
    {"type": "extreme", "op": "high", "n": 20, "unit": "minutes"},
    {"type": "extreme", "op": "low", "n": 25, "unit": "minutes"},
    {"type": "rsi", "op": "below", "bars": 5, "value": 45},
    {"type": "swings", "op": "above", "value": 1, "n": 1, "unit": "hours"},
    {"type": "time", "from": "10:00", "to": "12:00"},
]


@pytest.mark.parametrize("c", CONDITIONS, ids=lambda c: c["type"] + c.get("op", ""))
def test_conditions_never_use_later_prices(c):
    P = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.006, (2, 1000)), axis=1))
    c = clean_strategy(strategy([c], stop_pct=1), TF)["entry"][0]
    full = evaluate(c, market(P, 78), TF)
    assert full.any() and not full.all()
    changed = P.copy()
    changed[:, 900:] *= np.linspace(1, 3, 100)
    assert np.array_equal(full[:, :900], evaluate(c, market(changed, 78), TF)[:, :900])


def test_new_high_matches_its_definition():
    P = np.random.default_rng(2).random((1, 200)) + 1
    for k in (1, 2, 5, 6):
        got = evaluate({"type": "extreme", "op": "high", "n": 5 * k, "unit": "minutes"}, market(P), TF)
        assert [t for t in range(200) if got[0, t]] == [
            t for t in range(k, 200) if P[0, t] >= P[0, t - k: t + 1].max()]


@pytest.mark.parametrize("s, tf, words", [
    (strategy([], stop_pct=1), TF, "at least one condition"),
    (strategy(), TF, "way to close"),
    (strategy(hold={"n": 7, "unit": "minutes"}), TF, "whole number"),
    (strategy(hold={"n": 1, "unit": "hours"}), DAY, "daily prices"),
    (strategy([{"type": "time", "from": "10:00", "to": "11:00"}], stop_pct=1), DAY, "time of day"),
    (strategy([{**FALL, "pct": "lots"}], stop_pct=1), TF, "enter a number"),
    (strategy([{**FALL, "pct": float("nan")}], stop_pct=1), TF, "between"),
    (strategy([{"type": "magic"}], stop_pct=1), TF, "type"),
    ("nonsense", TF, "not readable"),
])
def test_bad_strategies_are_explained(s, tf, words):
    with pytest.raises(RuleError, match=words):
        clean_strategy(s, tf)


def test_description_reads_as_a_sentence():
    s = clean_strategy(strategy(hold={"n": 1, "unit": "hours"}, end_of_day=True), TF)
    assert describe(s) == ("Buy when the price falls 1% or more over 5 minutes. Sell after 1 hour "
                           "or before the market closes, whichever comes first.")
    assert clean_strategy(s, TF) == s
