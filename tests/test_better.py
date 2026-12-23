"""The improvement search: finds real improvements, sees only practice days, stays readable."""

import numpy as np
import pandas as pd
import pytest

from analysis.better import improve, longer_history, variations
from analysis.demo_data import demo_prices
from analysis.verdict import Stock, growth, lock_bar, on_bars
from simulation import BAR_MINUTES
from trading.rules import TIMEFRAMES, clean_strategy

TF = TIMEFRAMES["10m" if BAR_MINUTES == 10 else "5m"]
STEP = {"n": TF.minutes, "unit": "minutes"}
RARE = {"side": "buy", "entry": [{"type": "change", "op": "falls", "pct": 0.6 if TF.minutes == 5 else 0.85,
                                   **STEP}],
        "exit": {"hold": {"n": 4 * TF.minutes, "unit": "minutes"}, "end_of_day": True}}


def test_finds_a_planted_improvement():
    """The price bounces after any fall, so the rule should be looser."""
    kinds = []
    for seed in range(8):
        p = demo_prices("SIM-REVERT", 60, seed=seed)
        stock = Stock.from_series("PLANT", TF, p, p.shift(1).bfill())
        r = improve(stock.before(lock_bar(stock)), RARE, 0.02)
        assert r["steps"][-1]["n"] > 5 * max(r["before"]["n"], 1)
        assert r["strategy"] is None or r["strategy"]["entry"][0]["pct"] < RARE["entry"][0]["pct"]
        kinds.append(r["kind"])
    assert kinds.count("better") >= 4


def test_rarely_calls_luck_an_improvement():
    kinds = []
    for seed in range(20):
        p = demo_prices("SIM-GBM", 60, seed=100 + seed)
        stock = Stock.from_series("LUCK", TF, p, p.shift(1).bfill())
        kinds.append(improve(stock.before(lock_bar(stock)), RARE, 0.02)["kind"])
    assert kinds.count("better") <= 5


def test_variations_are_valid_different_and_readable():
    s = clean_strategy({"side": "short", "entry": [
        {"type": "averages", "op": "above", "n": 7, "unit": "days", "slow_n": 30, "slow_unit": "days"},
        {"type": "rsi", "op": "above", "bars": 14, "value": 95}],
        "exit": {"target_pct": 12, "when": [{"type": "average", "op": "below", **STEP}]}}, TF)
    found = variations(s, TF)
    assert len(found) > 12 and all(clean_strategy(v, TF) == v != s for _, v in found)
    assert len({str(v) for _, v in found}) == len(found)
    assert any("4-day average" in text for text, _ in found) and not any("3.5" in t for t, _ in found)
    assert any(v["exit"]["target_pct"] is None for _, v in found)


def test_offers_a_longer_history_only_when_the_rules_mean_the_same():
    slow = clean_strategy({"side": "buy", "entry": [{"type": "average", "op": "above", "n": 5,
                           "unit": "days"}], "exit": {"hold": {"n": 2, "unit": "days"}}}, TF)
    assert longer_history(slow, TF)["timeframe"] == "1h"
    assert longer_history(slow, TIMEFRAMES["1h"])["timeframe"] == "1d"
    assert longer_history(slow, TIMEFRAMES["1d"]) is None
    assert longer_history(clean_strategy(RARE, TF), TF) is None  # minutes do not fit in hourly bars


def test_holding_a_fund_uses_only_the_tested_days():
    day = TIMEFRAMES["1d"]
    days = pd.bdate_range("2020-01-01", periods=1000)
    p = pd.Series(np.linspace(100, 300, 1000), days)
    fund = Stock.from_series("FUND", day, p, p)
    held = on_bars(fund, days[100:604]).close
    held = 10_000 * held / held[0]
    assert held[0] == 10_000 and held[-1] == pytest.approx(10_000 * p.iloc[603] / p.iloc[100])
    g = growth(held, 504)
    assert g["yearly"] == pytest.approx(100 * ((held[-1] / 10_000) ** 0.5 - 1)) and g["drawdown"] == 0
    assert on_bars(fund, days[500:] + pd.DateOffset(years=5)) is None
    assert growth(np.array([10_000, 5_000, 8_000.0]), 3) == {"end": 8000, "drawdown": 50, "yearly": None}
