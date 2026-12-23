"""The verdict must find a planted edge, and must not be fooled by luck."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from analysis.demo_data import demo_prices
from analysis.improve import grade_trades
from analysis.verdict import (Score, Stock, edge_text, largest_edge, make_hedge, load_stock, lock_bar, luck_paths, path_scores, stock_from_chart,
                              test_strategy as check, leaning_on_few, trade_profits, verdict)
from simulation import BAR_MINUTES
from trading.rules import TIMEFRAMES, Market, RuleError, Trades, clean_strategy, run

TF = TIMEFRAMES["10m" if BAR_MINUTES == 10 else "5m"]
STEP = {"n": TF.minutes, "unit": "minutes"}
DIP = {"side": "buy", "entry": [{"type": "change", "op": "falls", "pct": 0.2, **STEP}],
       "exit": {"hold": STEP, "end_of_day": True}}


def test_finds_a_planted_edge_and_rejects_its_opposite():
    stock = load_stock("SIM-REVERT", TF)
    good = check(stock, DIP, n_paths=200)
    assert good["verdict"]["label"] == "promising" and good["luck"]["p"] < 0.01
    # The price bounces after a fall, so shorting the fall must fail.
    assert check(stock, {**DIP, "side": "short"}, n_paths=200)["verdict"]["label"] == "fails"


def test_final_test_usually_confirms_a_planted_edge():
    """18 locked days are few, so an unlucky stretch may leave it undecided, but not often."""
    labels = []
    for seed in range(10):
        p = demo_prices("SIM-REVERT", 60, seed=seed)
        stock = Stock.from_series("PLANT", TF, p, p.shift(1).bfill())
        r = check(stock, DIP, n_paths=100, start=lock_bar(stock))
        assert r["suggestion"] is None  # no more adjusting after the final test
        labels.append(r["verdict"]["label"])
    assert labels.count("works") >= 6 and "fails" not in labels


@pytest.mark.parametrize("final", [False, True])
def test_luck_rarely_passes(final):
    stock = load_stock("SIM-GBM", TF)
    luck = luck_paths(stock, 40, seed=5)
    labels = []
    for i in range(40):
        open_ = np.append(luck.close[i, 0], luck.fill[i, :-1])
        labels.append(check(replace(stock, close=luck.close[i], open=open_), DIP, n_paths=100,
                            seed=i, start=lock_bar(stock) if final else None)["verdict"]["label"])
    assert labels.count("works" if final else "promising") <= 5  # 5% expected at most; 6 of 40 has a 1% chance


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


# ---- the locked days ---------------------------------------------------------------
def test_the_last_30_percent_of_days_are_locked():
    stock = load_stock("SIM-GBM", TF)
    cut = lock_bar(stock)
    assert stock.new_day[cut] and len(set(stock.dates[cut:])) == 18
    last = stock.dates[-1]
    assert lock_bar(stock, last) == len(stock.close)  # just taken: nothing is unseen
    assert lock_bar(stock, stock.dates[0]) == cut     # taken long ago: the usual lock
    assert stock.dates[lock_bar(stock, stock.dates[cut])] > stock.dates[cut]


def _other_prices(stock, bars):
    """The same stock with different prices on the chosen bars."""
    lift = np.where(bars, 1 + 0.05 * np.sin(np.arange(len(stock.close))), 1.0)
    return replace(stock, close=stock.close * lift, open=stock.open * lift)


def test_practice_cannot_see_locked_prices():
    stock = load_stock("SIM-REVERT", TF)
    cut = lock_bar(stock)
    other = _other_prices(stock, np.arange(len(stock.close)) >= cut)
    a, b = (check(s.before(cut), DIP, n_paths=20) for s in (stock, other))
    assert a == b and a["stage"] == "practice" and a["seen_to"] < stock.dates[cut]


def test_final_test_grades_only_locked_days():
    stock = load_stock("SIM-REVERT", TF)
    cut = lock_bar(stock)
    r = check(stock, DIP, n_paths=20, start=cut)
    assert r["stage"] == "final" and r["days"] == 18 and r["start"][:10] == stock.dates[cut]
    assert min(t["opened"] for t in r["recent"]) >= r["start"]
    other = check(_other_prices(stock, np.arange(len(stock.close)) < cut - 1), DIP, n_paths=20,
                  start=cut)
    assert other["trades"] == r["trades"] and other["money"] == r["money"]


def test_final_test_uses_earlier_days_for_averages():
    """A 5-day average exists on the first locked bar, since the days before it are known."""
    stock = load_stock("SIM-GBM", TF)
    s = clean_strategy({**DIP, "entry": [{"type": "average", "op": "above", "n": 5,
                                          "unit": "days"}]}, TF)
    cut = lock_bar(stock)
    opened = run(s, stock.market(), TF, cut).buy
    assert opened.min() >= cut and opened.min() < cut + 5 * TF.day_bars


def test_final_test_with_too_few_trades_hides_the_results():
    rare = {**DIP, "entry": [{"type": "change", "op": "falls", "pct": 0.6, **STEP}]}
    stock = load_stock("SIM-GBM", TF)
    with pytest.raises(RuleError, match="was not used"):
        check(stock, rare, n_paths=20, start=lock_bar(stock))


# ---- the drift and the market's moves ------------------------------------------------
def test_wild_prices_do_not_flatter_buying():
    """With no edge, buying and shorting both earn zero beyond holding, however wild the stock."""
    rng = np.random.default_rng(8)
    n, T = 400, 1000
    r = 0.0005 + 0.03 * rng.standard_normal((n, T))
    close = 100 * np.cumprod(1 + r, axis=1)
    fill = np.column_stack([close[:, :-1], close[:, -1]])
    m = Market(close, fill, np.arange(T) == 0, np.zeros(T))
    row, buy = (x.ravel() for x in np.meshgrid(np.arange(n), np.arange(10, 980, 20)))
    tr = Trades(row, buy, buy + 10, np.zeros_like(row))
    for side in ("buy", "short"):
        x = trade_profits(m, tr, side, 0.0)[1]
        assert abs(x.mean()) < 3 * x.std() / np.sqrt(len(x)) and abs(x.mean()) < 0.2


def _with_market(own=0.004, seed=0, bounce=0.0, n=2000):
    """(a daily stock that moves 1.3 times the market plus its own part, the market)."""
    rng = np.random.default_rng(seed)
    days, day = pd.bdate_range("2015-01-01", periods=n), TIMEFRAMES["1d"]
    mkt, e = 0.01 * rng.standard_normal(n), own * rng.standard_normal(n)
    r = 1.3 * mkt + e
    for t in range(1, n):  # the stock's own part bounces after a fall
        r[t] += bounce if r[t - 1] < -0.01 else 0.0
    make = lambda name, x: Stock.from_series(name, day, *(lambda p: (p, p.shift(1).bfill()))(
        pd.Series(100 * np.cumprod(1 + x), days)))
    return make("S", r), make("SPY", mkt)


FALL = {"side": "buy", "entry": [{"type": "change", "op": "falls", "pct": 1, "n": 1, "unit": "days"}],
        "exit": {"hold": {"n": 1, "unit": "days"}}}


def test_taking_out_the_market_sharpens_the_verdict():
    stock, spy = _with_market(bounce=0.001)
    plain, sharp = check(stock, FALL, n_paths=100), check(stock, FALL, n_paths=100, sp500=spy)
    h = sharp["hedge"]
    assert plain["hedge"] is None and h["beta"] == pytest.approx(1.3, abs=0.03)
    assert h["sd_after"] < 0.5 * h["sd_before"] and sharp["trades"]["half"] < 0.5 * plain["trades"]["half"]
    assert plain["verdict"]["label"] != "promising" and sharp["verdict"]["label"] == "promising"
    assert sharp["trades"]["net"] == plain["trades"]["net"]  # the money made is not changed


def test_the_market_is_left_in_when_the_stock_is_the_market():
    stock, spy = _with_market()
    assert make_hedge(spy, spy) is None and make_hedge(stock, None) is None
    assert make_hedge(stock, spy) is not None


def test_practice_uses_no_locked_market_prices():
    stock, spy = _with_market()
    cut = lock_bar(stock)
    other = _other_prices(spy, np.arange(len(spy.close)) >= cut)
    a, b = (check(stock.before(cut), FALL, n_paths=20, sp500=x) for x in (spy, other))
    assert a == b and a["hedge"]


def test_luck_rarely_passes_without_the_market():
    labels = []
    for seed in range(40):
        stock, spy = _with_market(own=0.01, seed=seed, n=900)
        labels.append(check(stock, FALL, n_paths=50, seed=seed, sp500=spy)["verdict"]["label"])
    assert labels.count("promising") <= 5  # 5% expected at most; 6 of 40 has a 1% chance


def test_largest_likely_edge():
    s = Score(n=100, days=50, mean=0.1, se=0.1, sd=1.0)
    assert largest_edge(s) == pytest.approx(0.1 + 0.1 * 1.6766, abs=1e-4)
    assert largest_edge(Score(n=5, days=5, mean=0.1, se=0.1, sd=1.0)) is None
    assert "smaller than 0.27%" in edge_text(0.268, False)
    assert "no edge at all" in edge_text(-0.1, True) and "market" in edge_text(-0.1, True)
    # Removing noise must not lower the bar for what is worth having.
    assert verdict(0.1, s, 0.5, 0.02, sd=4.0)["worth"] == pytest.approx(0.6)
