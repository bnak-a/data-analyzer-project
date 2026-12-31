"""Strategies described with rules: reading them, and the trades they make."""

from dataclasses import replace

import numpy as np
import pytest

from trading.nasdaq import PRESETS
from trading.rules import (REASONS, TIMEFRAMES, Market, RuleError, clean_strategy, describe,
                           evaluate, mirror, run)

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
    {"type": "versus", "op": "falls", "pct": 0.5, "n": 30, "unit": "minutes"},
    {"type": "today", "op": "rises", "pct": 1, "since": "open"},
    {"type": "today", "op": "falls", "pct": 1, "since": "close"},
    {"type": "opening", "op": "above", "n": 30, "unit": "minutes"},
    {"type": "range", "op": "inside", "value": 1, "n": 3, "unit": "days"},
]


def with_ref(m):
    return replace(m, ref=100 * np.sqrt(m.close / 100))


@pytest.mark.parametrize("c", CONDITIONS, ids=lambda c: c["type"] + c.get("op", "") + c.get("since", ""))
def test_conditions_never_use_later_prices(c):
    P = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.006, (2, 1000)), axis=1))
    c = clean_strategy(strategy([c], stop_pct=1), TF)["entry"][0]
    full = evaluate(c, with_ref(market(P, 78)), TF)
    assert full.any() and not full.all()
    changed = P.copy()
    changed[:, 900:] *= np.linspace(1, 3, 100)
    assert np.array_equal(full[:, :900], evaluate(c, with_ref(market(changed, 78)), TF)[:, :900])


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


def random_days(n_days=12, bars=10, seed=3):
    """Paths with a gap every night, so the opening price is not the last close."""
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.004, (3, n_days * bars))
    P = 100 * np.exp(np.cumsum(r, axis=1))
    m = market(P, bars)
    gap = np.append(m.new_day[1:], False)
    fill = np.where(gap, m.close * np.exp(rng.normal(0, 0.004, P.shape)), m.fill)
    return replace(m, fill=fill)


def test_day_conditions_match_their_definitions():
    m, bars, n = random_days(), 10, 4
    cond = lambda **c: evaluate(c, m, TF)
    today = cond(type="today", op="rises", pct=0.3, since="open")
    night = cond(type="today", op="falls", pct=0.3, since="close")
    above = cond(type="opening", op="above", n=15, unit="minutes")
    usual = {op: cond(type="range", op=op, value=0.8, n=n, unit="days")
             for op in ("above", "below", "inside")}
    for i in range(3):
        P, opens = m.close[i], np.append(m.close[i, 0], m.fill[i, bars - 1:-1:bars])
        for t in range(P.size):
            d, slot = divmod(t, bars)
            a = d * bars
            assert today[i, t] == (100 * (P[t] / opens[d] - 1) >= 0.3)
            assert night[i, t] == (d > 0 and 100 * (P[t] / P[a - 1] - 1) <= -0.3)
            first = max(opens[d], *P[a: a + 3])
            assert above[i, t] == (slot >= 2 and P[t] > first)
            if d < n:
                assert not any(x[i, t] for x in usual.values())
                continue
            move = 0.8 * np.mean([abs(P[e * bars + slot] / opens[e] - 1) for e in range(d - n, d)])
            hi, lo = max(opens[d], P[a - 1]) * (1 + move), min(opens[d], P[a - 1]) * (1 - move)
            assert (usual["above"][i, t], usual["below"][i, t]) == (P[t] > hi, P[t] < lo)
            assert usual["inside"][i, t] == (lo <= P[t] <= hi)


def test_versus_the_market_subtracts_its_move_and_needs_one():
    c = {"type": "versus", "op": "falls", "pct": 1, "n": 5, "unit": "minutes"}
    m = replace(market([100, 97, 97]), ref=np.array([[50, 49, 49.0]]))
    assert evaluate(c, m, TF).tolist() == [[False, True, False]]  # -3% against -2%
    assert not evaluate(c | {"pct": 1.1}, m, TF).any()
    with pytest.raises(RuleError, match="market fund"):
        evaluate(c, market([100, 97, 97]), TF)


def test_both_directions_make_the_trades_of_each_when_they_never_overlap():
    m = random_days(60, 78)
    s = strategy([{"type": "today", "op": "rises", "pct": 0.5, "since": "open"},
                  {"type": "time", "from": "10:30", "to": "10:30"}],
                 when=[{"type": "today", "op": "falls", "pct": 0, "since": "open"}], end_of_day=True)
    buys, flipped = clean_strategy(s, TF), clean_strategy({**s, "side": "short"}, TF)
    for part in (flipped["entry"], flipped["exit"]["when"]):
        part[:] = [mirror(c) for c in part]
    key = lambda t: set(zip(t.row, t.buy, t.sell, t.reason, t.sign))
    a, b = key(run(buys, m, TF)), key(run(flipped, m, TF))
    assert a and b and key(run(clean_strategy({**s, "side": "both"}, TF), m, TF)) == a | b


def test_mirror_is_its_own_opposite():
    for c in CONDITIONS:
        assert mirror(mirror(c)) == c
    assert mirror(CONDITIONS[5]) == {"type": "rsi", "op": "above", "bars": 5, "value": 55}


def test_getting_out_at_the_close_uses_the_closing_price():
    m = random_days(3, 10)
    s = clean_strategy(strategy([{"type": "time", "from": "09:40", "to": "09:40"}],
                                end_of_day="close"), TF)
    t = run(s, m, TF)
    assert t.sell[:3].tolist() == [9, 19, 29]
    p = m.settled(s)
    assert np.array_equal(p.fill[:, [9, 19]], m.close[:, [9, 19]])
    assert np.array_equal(p.fill[:, :9], m.fill[:, :9])
    assert m.settled(clean_strategy(strategy(end_of_day=True), TF)) is m
    # It can still open on the bar before the last, unlike a rule that leaves early.
    late = [{"type": "time", "from": "10:15", "to": "10:15"}]
    assert trades(strategy(late, end_of_day="close"), m)[0][1:3] == (8, 9)
    assert trades(strategy(late, end_of_day=True), m) == []


@pytest.mark.parametrize("name", PRESETS)
def test_nasdaq_presets_are_valid_and_explained(name):
    p = PRESETS[name]
    tf = TIMEFRAMES[p["timeframe"]]
    s = clean_strategy(p["strategy"], tf)
    assert clean_strategy(s, tf) == s and "Short when" in describe(s)
    assert s["exit"]["end_of_day"] and p["tickers"] and p["url"].startswith("https://")
    assert all(p[k] for k in ("name", "idea", "firms", "simplified", "record", "source"))
    clean_strategy(p["strategy"], TIMEFRAMES["5m"])  # the live trader uses 5-minute bars
