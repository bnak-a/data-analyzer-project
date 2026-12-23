"""The verdict must find a planted edge, and must not be fooled by luck."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from analysis.demo_data import demo_prices
from analysis.improve import grade_trades
from analysis.verdict import (Score, Stock, load_stock, luck_paths, path_scores, stock_from_chart,
                              test_strategy as check, leaning_on_few, trade_profits, verdict)
from simulation import BAR_MINUTES
from trading.rules import TIMEFRAMES, RuleError, Trades, clean_strategy, run

TF = TIMEFRAMES["10m" if BAR_MINUTES == 10 else "5m"]
STEP = {"n": TF.minutes, "unit": "minutes"}
DIP = {"side": "buy", "entry": [{"type": "change", "op": "falls", "pct": 0.2, **STEP}],
       "exit": {"hold": STEP, "end_of_day": True}}


def test_finds_a_planted_edge_and_rejects_its_opposite():
    stock = load_stock("SIM-REVERT", TF)
    good = check(stock, DIP, n_paths=200)
    assert good["verdict"]["label"] == "works" and good["luck"]["p"] < 0.01
    # The price bounces after a fall, so shorting the fall must fail.
    assert check(stock, {**DIP, "side": "short"}, n_paths=200)["verdict"]["label"] == "fails"


def test_luck_rarely_passes():
    stock = load_stock("SIM-GBM", TF)
    luck = luck_paths(stock, 40, seed=5)
    labels = []
    for i in range(40):
        open_ = np.append(luck.close[i, 0], luck.fill[i, :-1])
        labels.append(check(replace(stock, close=luck.close[i], open=open_), DIP, n_paths=100,
                            seed=i)["verdict"]["label"])
    assert labels.count("works") <= 5  # 5% expected at most; 6 of 40 has a 1% chance


def test_trying_more_strategies_raises_the_bar():
    s = Score(n=100, days=50, mean=0.2, se=0.09, sd=0.9)
    assert verdict(0.2, s, 0.01, 0.02, tries=1)["label"] == "works"
    assert verdict(0.2, s, 0.01, 0.02, tries=10)["label"] == "unsure"


def test_verdict_needs_enough_trades_and_a_real_profit():
    few = Score(n=12, days=12, mean=1.0, se=0.1, sd=0.35)
    assert verdict(1.0, few, 0.0, 0.02)["label"] == "unsure"
    better_than_a_falling_stock = Score(n=100, days=50, mean=0.5, se=0.1, sd=1.0)
    assert verdict(-0.1, better_than_a_falling_stock, 0.0, 0.02)["label"] == "fails"
    noisy = Score(n=100, days=50, mean=0.0, se=0.1, sd=1.0)
    out = verdict(0.0, noisy, 0.5, 0.02)
    assert out["label"] == "unsure" and out["needed"] > 100


def test_always_holding_a_rising_stock_is_not_skill():
    n = 800
    close = pd.Series(100 * np.exp(0.002 * np.arange(n) + np.random.default_rng(3).normal(0, .01, n)),
                      index=pd.bdate_range("2023-01-02", periods=n))
    day = TIMEFRAMES["1d"]
    stock = Stock.from_series("UP", day, close, close.shift(1).bfill())
    s = {"side": "buy", "entry": [{"type": "rsi", "op": "above", "bars": 2, "value": 0}],
         "exit": {"hold": {"n": 3, "unit": "days"}}}
    r = check(stock, s, n_paths=200)
    assert r["trades"]["net"] > 0.4 and abs(r["trades"]["excess"]) < 0.2
    assert r["verdict"]["label"] != "works"


def test_path_scores_match_the_regression():
    rng = np.random.default_rng(4)
    row, day, x = np.repeat([0, 1], 50), rng.integers(0, 12, 100), rng.normal(0.1, 1, 100)
    got = path_scores(x, row, day, 3)
    assert np.isnan(got[2])
    for i in (0, 1):
        assert got[i] == pytest.approx(grade_trades(x[row == i], day[row == i]).t)


def test_profit_uses_the_fill_price_and_cost():
    stock = load_stock("SIM-GBM", TF)
    m = stock.market()
    tr = Trades(*(np.array([v]) for v in (0, 10, 20, 0)))
    net, _ = trade_profits(m, tr, "buy", 0.05)
    assert net[0] == pytest.approx(100 * (stock.open[21] / stock.open[11] - 1) - 0.05)


def test_overnight_gaps_are_real_prices_and_appear_in_the_luck_paths():
    stock = load_stock("SIM-GBM", TF)
    first = np.flatnonzero(stock.new_day)[1:]
    jump = np.linspace(-0.03, 0.03, len(first))
    lift = np.zeros(len(stock.close))
    lift[first] = jump
    lift = np.exp(np.cumsum(lift))
    open_ = stock.open.copy()
    open_[1:] = stock.close[:-1]
    gappy = replace(stock, close=stock.close * lift, open=open_ * lift)
    r = lambda s: np.log(luck_paths(s, 50).close)
    night = lambda lp: np.std(lp[:, first] - lp[:, first - 1])
    assert night(r(gappy)) == pytest.approx(np.std(jump), rel=0.15)
    assert night(r(stock)) < 0.2 * night(r(gappy))


def test_suggestion_finds_when_the_edge_exists():
    """Dips bounce until 14:00 and keep falling after it: say so."""
    rng = np.random.default_rng(6)
    base = demo_prices("SIM-GBM", 60)
    late = np.asarray(base.index.hour) >= 14
    r = rng.normal(0, 0.002, len(base))
    for t in range(1, len(r)):
        if r[t - 1] < -0.002:
            r[t] += -0.0015 if late[t] else 0.0015
    p = pd.Series(100 * np.exp(np.cumsum(r)), index=base.index)
    stock = Stock.from_series("PLANT", TF, p, p.shift(1).bfill())
    r = check(stock, DIP, n_paths=100)
    change = r["suggestion"]["change"]
    assert change["entry"][-1] == {"type": "time", "from": "09:30", "to": "14:00"}
    assert r["suggestion"]["after"] > r["suggestion"]["before"]
    assert clean_strategy(change, TF) == change


def test_no_trades_is_reported_not_crashed():
    s = {**DIP, "entry": [{"type": "change", "op": "falls", "pct": 90, **STEP}]}
    r = check(load_stock("SIM-GBM", TF), s, n_paths=20)
    assert r["verdict"]["title"] == "No trades" and r["trades"]["n"] == 0


def _daily_chart(session_hours=6.5, market_open=False):
    days = pd.bdate_range("2024-01-02", periods=600)
    start = [(d + pd.Timedelta(hours=9.5)).tz_localize("America/New_York").timestamp() for d in days]
    end = start[-1] + session_hours * 3600
    close = np.linspace(100, 200, 600)
    return {"meta": {"exchangeTimezoneName": "America/New_York",
                     "regularMarketTime": end - 3600 if market_open else end,
                     "currentTradingPeriod": {"regular": {"start": start[-1], "end": end}}},
            "timestamp": start,
            "indicators": {"quote": [{"close": close.tolist(), "open": (close - 1).tolist()}],
                           "adjclose": [{"adjclose": (close / 2).tolist()}]}}


def test_daily_prices_count_dividends_and_skip_an_unfinished_day():
    day = TIMEFRAMES["1d"]
    s = stock_from_chart("X", day, _daily_chart())
    assert len(s.close) == 600 and s.close[-1] == pytest.approx(100) and s.open[0] == pytest.approx(49.5)
    assert len(stock_from_chart("X", day, _daily_chart(market_open=True)).close) == 599


def test_round_the_clock_markets_need_daily_bars():
    with pytest.raises(RuleError, match="daily"):
        stock_from_chart("BTC-USD", TF, _daily_chart(session_hours=24))


def test_entry_condition_added_by_a_suggestion_only_removes_signals():
    stock = load_stock("SIM-REVERT", TF)
    s = clean_strategy(DIP, TF)
    more = s | {"entry": s["entry"] + [{"type": "time", "from": "11:00", "to": "16:00"}]}
    tr = run(more, stock.market(), TF)
    assert len(tr.buy) and np.all(stock.clock[tr.buy] >= 660)


def test_warns_when_a_few_trades_made_the_profit():
    even = np.full(40, 0.5)
    assert leaning_on_few(even) == ""
    assert "2 best trades" in leaning_on_few(np.where(np.arange(40) < 2, 20.0, 0.1))
