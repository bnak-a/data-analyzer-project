"""Trading the Nasdaq: grading against QQQ, rules that go both ways, and the live trader."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import paper_trade
from analysis.attempts import Attempts
from analysis.demo_data import demo_prices
from analysis.paper import Account, RulePlan, open_close, replay, rule_position
from analysis.verdict import (Group, common_part, load_stock, lock_bar, luck_paths, make_hedge,
                              test_strategy as check)
from simulation import BAR_MINUTES
from trading.nasdaq import FUND, PRESETS
from trading.rules import TIMEFRAMES, RuleError, run

pytestmark = pytest.mark.skipif(BAR_MINUTES != 5, reason="the Nasdaq strategies use 5-minute bars")
TF, CLOSE = TIMEFRAMES["5m"], pd.Timedelta(hours=16)
VERSUS = {"side": "both", "entry": [{"type": "versus", "op": "falls", "pct": 0.15, "n": 5,
                                     "unit": "minutes"}],
          "exit": {"hold": {"n": 5, "unit": "minutes"}, "end_of_day": "close"}}


def simulated_market(seed, n_stocks=3):
    """(fund, stocks) with nothing to predict, sharing the fund's moves."""
    base = load_stock("SIM-GBM", TF)
    own = replace(base, close=base.close * np.exp(0.5 * np.sin(np.arange(len(base.close)) / 40) / 100))
    common = common_part(base, 1, seed, base)
    def real(m, name):
        c, f = m.close[0], m.fill[0]
        return replace(base, name=name, close=c, open=np.append(c[0], f[:-1]))
    fund = real(luck_paths(base, 1, seed, common), FUND)
    rng = np.random.default_rng([seed, 9])
    stocks = []
    for i in range(n_stocks):
        noise = np.exp(np.cumsum(rng.normal(0, 0.0015, len(own.close))))
        stocks.append(replace(fund, name=f"S{i}", close=fund.close * noise,
                              open=fund.open * np.append(1, noise[:-1])))
    return fund, stocks


def test_luck_rarely_passes_with_rules_against_the_market():
    labels = []
    for seed in range(25):
        fund, stocks = simulated_market(seed)
        r = check(Group(tuple(stocks)), VERSUS, 0.0, n_paths=60, seed=seed, benchmark=fund)
        assert r["hedge"]["name"] == "the Nasdaq-100" and r["trades"]["n"] > 100
        labels.append(r["verdict"]["label"])
    assert labels.count("promising") <= 4  # 5% expected at most


def test_finds_a_planted_reversal_against_the_market():
    fund, stocks = simulated_market(1)
    planted = []
    for i, s in enumerate(stocks):
        own = np.exp(0.0015 * np.random.default_rng(i).standard_normal(len(s.close)))  # comes and goes
        planted.append(replace(s, close=fund.close * own, open=fund.open * np.append(1, own[:-1])))
    good = check(Group(tuple(planted)), VERSUS, 0.02, n_paths=60, benchmark=fund)
    assert good["verdict"]["label"] == "promising"
    assert {g["name"] for g in good["groups"] if g["group"] == "Direction"} == {"Bought", "Shorted"}
    assert {x["side"] for x in good["recent"]} == {"buy", "short"}


def test_the_fund_itself_is_not_graded_against_itself():
    fund, _ = simulated_market(2)
    assert make_hedge(fund, fund) is None
    with pytest.raises(RuleError, match="real stock"):
        check(fund, VERSUS, n_paths=20, benchmark=fund)


def test_profits_of_both_directions_add_up_in_the_account():
    s = load_stock("SIM-REVERT", TF)
    r = check(s, {"side": "both", "entry": [{"type": "change", "op": "falls", "pct": 0.2, "n": 5,
                                             "unit": "minutes"}],
                  "exit": {"hold": {"n": 5, "unit": "minutes"}, "end_of_day": "close"}}, n_paths=50)
    assert r["verdict"]["label"] == "promising"
    side = {g["name"]: g for g in r["groups"] if g["group"] == "Direction"}
    assert side["Bought"]["mean"] > 0 and side["Shorted"]["mean"] > 0
    n = side["Bought"]["n"] + side["Shorted"]["n"]
    assert n == r["trades"]["n"]
    assert np.log(r["money"]["strategy"]["end"] / 1e4) == pytest.approx(n * r["trades"]["net"] / 100, rel=0.02)


def test_grading_against_another_market_is_another_try(tmp_path):
    a = Attempts(tmp_path / "t.json")
    a.items = [{"when": "2030-01-01", "stock": "QQQ", "timeframe": "5m", "strategy": {"x": 1}}]
    assert a.tries(["QQQ"], "5m", {"x": 1}) == 1
    assert a.tries(["QQQ"], "5m", {"x": 1}, "nasdaq") == 2


# ---- pretend money ---------------------------------------------------------------------
def chart(prices, now=None):
    start = (prices.index - pd.Timedelta(minutes=5)).tz_localize("America/New_York")
    now = prices.index[-1] if now is None else now
    day = now.normalize().tz_localize("America/New_York")
    return {"meta": {"exchangeTimezoneName": "America/New_York",
                     "regularMarketPrice": float(prices.asof(now)),
                     "regularMarketTime": now.tz_localize("America/New_York").timestamp(),
                     "currentTradingPeriod": {"regular": {
                         "start": (day + pd.Timedelta(hours=9.5)).timestamp(),
                         "end": (day + CLOSE).timestamp()}}},
            "timestamp": [t.timestamp() for t in start],
            "indicators": {"quote": [{"close": prices.tolist(),
                                      "open": [prices.iloc[0], *prices.iloc[:-1]]}]}}


def test_short_accounting():
    a = Account.new("T", 1000.0, cost_bps=10)
    assert a.rebalance(-1, 100.0, "t1") == "SHORT" and a.equity(100.0) == pytest.approx(999)
    assert a.equity(90.0) == pytest.approx(999 + 99.9)
    assert a.rebalance(-1, 95.0, "t2") is None and a.rebalance(0, 90.0, "t3") == "COVER"
    assert a.cash == pytest.approx(999 + 99.9 - 0.001 * 9.99 * 90) and a.shares == 0
    t = a.trades[0]
    assert t["side"] == "short" and t["sell_price"] == 100 and t["buy_price"] == 90 and t["profit"] > 0


@pytest.mark.parametrize("name", PRESETS)
def test_replay_makes_the_trades_of_the_backtest(name):
    fund = demo_prices("SIM-GBM", 40)
    stock = fund if PRESETS[name]["tickers"] == [FUND] else fund * demo_prices("SIM-REVERT", 40) / 100
    plan = RulePlan.new(PRESETS[name]["strategy"], FUND)
    assert (plan.fund == FUND) == (name in ("relative-value", "liquidity"))
    a = Account.new("T", 10_000.0, 0.0)
    replay(chart(stock), a, plan, days=8, fund=chart(fund))
    assert a.shares == 0 and a.trades
    whole = open_close(chart(stock))
    from analysis.verdict import Stock, with_market, Hedge
    s = Stock.from_series("T", TF, whole.close, whole.open)
    s = s.before(lock_bar(s))  # a replay stops before the days locked for the final test
    f = open_close(chart(fund)).loc[: s.index[-1]]
    f = Stock.from_series(FUND, TF, f.close, f.open)
    m = with_market(s.market(), Hedge(f, np.ones(1)))
    tr = run(plan.strategy, m, TF)
    k = s.index[tr.buy] >= np.unique(s.index.normalize())[-8]
    want = [str(t) for t in s.index[tr.buy[k]]]
    got = [t["sold"] if t.get("side") == "short" else t["bought"] for t in a.trades]
    assert got == want
    assert [t.get("side") == "short" for t in a.trades] == (tr.sign[k] < 0).tolist()
    profit = 1e4 * tr.sign[k] * (m.fill[0, tr.sell[k]] / m.fill[0, tr.buy[k]] - 1)
    assert [t["net_bps"] for t in a.trades] == pytest.approx(profit.tolist())
    assert max(x["time"] for x in a.marks) <= str(s.index[-1])


def test_a_position_from_before_the_start_is_not_entered_late():
    prices = open_close(chart(demo_prices("SIM-GBM", 20)))
    plan = RulePlan.new({"side": "buy", "entry": [{"type": "time", "from": "10:00", "to": "10:00"}],
                         "exit": {"end_of_day": True}}, FUND)
    day = prices.index[-1].normalize()
    at = lambda h: prices.loc[: day + pd.Timedelta(hours=h)]
    assert rule_position(at(10), plan, CLOSE) == (1, True)
    assert rule_position(at(11), plan, CLOSE) == (1, False)
    late = Account.new("T", 1000.0, 0.0)
    assert late.on_bar(at(11), plan, 100.0, day + pd.Timedelta(hours=11), CLOSE) is None


def test_live_nasdaq_session(monkeypatch, tmp_path, capsys):
    s = demo_prices("SIM-GBM", 30)
    today = s.index[s.index.normalize() == s.index[-1].normalize()]
    clock = {"i": 70}

    class Now(pd.Timestamp):
        @classmethod
        def now(cls, tz=None):
            return today[70].tz_localize("America/New_York")

    monkeypatch.setattr(paper_trade.pd, "Timestamp", Now)
    monkeypatch.setattr(paper_trade, "fetch_chart",
                        lambda t, period="60d": chart(s, today[clock["i"]]))
    monkeypatch.setattr(paper_trade.time, "sleep",
                        lambda _: clock.update(i=min(clock["i"] + 1, len(today) - 1)))
    paper_trade.main(["--nasdaq", "last-half-hour", "--log", str(tmp_path)])
    a = json.loads((tmp_path / "last-half-hour" / "QQQ.json").read_text())
    assert len(a["trades"]) == 1 and a["shares"] == 0
    times = sorted((a["trades"][0]["bought"][11:16], a["trades"][0]["sold"][11:16]))
    assert times == ["15:30", "15:55"]
    paper_trade.main(["--report", "--log", str(tmp_path)])
    assert "Nasdaq strategy: last-half-hour" in capsys.readouterr().out
