"""Pretend-money trader, offline: a fake Yahoo chart built from a synthetic series."""

import numpy as np
import pandas as pd
import pytest

import paper_trade
from analysis import demo_prices
from analysis.paper import Account, Plan, read_quote, replay, target_position
from simulation import BAR_MINUTES, BARS_PER_DAY

CLOSE = pd.Timedelta(hours=16)
PLAN = Plan("reversion", {"lookback": 3, "entry": 1.0, "hold": 3}, 0.0, 0.0, False, "")


def _chart(n_days=30, now=None):
    s = demo_prices("SIM-REVERT", n_days)
    start = (s.index - pd.Timedelta(minutes=BAR_MINUTES)).tz_localize("America/New_York")
    last = s.index[-1].normalize().tz_localize("America/New_York")
    now = s.index[-1].tz_localize("America/New_York") if now is None else now
    return {"meta": {"exchangeTimezoneName": "America/New_York", "regularMarketPrice": 123.0,
                     "regularMarketTime": now.timestamp(),
                     "currentTradingPeriod": {"regular": {
                         "start": (last + pd.Timedelta(hours=9.5)).timestamp(),
                         "end": (last + CLOSE).timestamp()}}},
            "timestamp": [t.timestamp() for t in start],
            "indicators": {"quote": [{"close": s.tolist(),
                                      "open": [s.iloc[0], *s.iloc[:-1]]}]}}


def test_round_trip_accounting():
    a = Account.new("T", 1000.0, cost_bps=10)
    assert a.rebalance(1, 100.0, "t1") == "BUY" and a.rebalance(1, 101.0, "t2") is None
    assert a.rebalance(0, 110.0, "t3") == "SELL"
    assert a.cash == pytest.approx(1000 * 0.999 * 1.1 * 0.999)
    assert a.trades[0]["net_bps"] == pytest.approx(1e4 * (0.999 * 1.1 * 0.999 - 1))


def test_bar_in_progress_is_not_used():
    s = demo_prices("SIM-REVERT", 30)
    now = (s.index[-10] - pd.Timedelta(minutes=2)).tz_localize("America/New_York")
    assert read_quote(_chart(now=now)).bars.index[-1] == s.index[-11]


def test_never_fills_before_the_signal_and_acts_once_per_bar():
    bars = demo_prices("SIM-REVERT", 5)
    a = Account.new("T", 1000.0, 1.0)
    with pytest.raises(ValueError, match="older"):
        a.on_bar(bars, PLAN, 100.0, bars.index[-1] - pd.Timedelta(minutes=1), CLOSE)
    a.on_bar(bars, PLAN, 100.0, bars.index[-1], CLOSE)
    a.on_bar(bars, PLAN, 100.0, bars.index[-1], CLOSE)
    assert len(a.marks) == 1


def test_replay_matches_the_backtest_rule_and_ends_days_in_cash():
    a = Account.new("T", 10_000.0, 0.0)
    plan = replay(_chart(), a, "reversion", days=5)
    assert a.trades and a.shares == 0
    assert len(a.marks) == 5 * (BARS_PER_DAY - 1)
    assert all(t["bought"][:10] == t["sold"][:10] for t in a.trades)
    card = a.scorecard()
    assert card["trades"] == len(a.trades) and np.isfinite(card["alpha_t"])
    assert pd.Timestamp(plan.fitted_to) < pd.Timestamp(a.marks[0]["time"]).normalize()


def test_live_session(monkeypatch, tmp_path, capsys):
    """Drive the live loop through one day by moving the feed's clock five minutes at a time."""
    s = demo_prices("SIM-REVERT", 30)
    today = s.index[s.index.normalize() == s.index[-1].normalize()]
    ticks = [t.tz_localize("America/New_York") for t in today]
    clock = {"i": 2}

    class Now(pd.Timestamp):
        @classmethod
        def now(cls, tz=None):
            return ticks[0]

    monkeypatch.setattr(paper_trade.pd, "Timestamp", Now)
    monkeypatch.setattr(paper_trade, "fetch_chart",
                        lambda t, period="60d": _chart(now=ticks[clock["i"]]))
    monkeypatch.setattr(paper_trade.time, "sleep",
                        lambda _: clock.update(i=min(clock["i"] + 1, len(ticks) - 1)))
    paper_trade.main(["--ticker", "T", "--strategy", "reversion", "--log", str(tmp_path)])
    log = tmp_path if BAR_MINUTES == 5 else tmp_path / f"{BAR_MINUTES}min"
    a = paper_trade.load_account(log, "T", 0, 0)
    # trades from the 4th bar on; the closing bar is not traded
    assert len(a.marks) == BARS_PER_DAY - 4 and a.shares == 0
    assert "market has closed" in capsys.readouterr().out
    paper_trade.main(["--report", "--log", str(tmp_path)])
    assert "Pretend money" in capsys.readouterr().out


def test_target_is_cash_at_the_end_of_the_day():
    bars = demo_prices("SIM-REVERT", 5)
    assert target_position(bars.iloc[:-1], PLAN, CLOSE) == 0
