"""Mirrored paths, and one strategy on many stocks at once."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from analysis.demo_data import demo_prices
from analysis.verdict import (Group, Stock, common_part, load_stock, lock_bar, luck_paths, make_group,
                              periods, test_strategy as check)
from simulation import BAR_MINUTES
from trading.rules import TIMEFRAMES, RuleError, Trades

TF = TIMEFRAMES["10m" if BAR_MINUTES == 10 else "5m"]
DAY = TIMEFRAMES["1d"]
STEP = {"n": TF.minutes, "unit": "minutes"}
DIP = {"side": "buy", "entry": [{"type": "change", "op": "falls", "pct": 0.5, **STEP}],
       "exit": {"hold": STEP, "end_of_day": True}}


def _demo(kind, seed, n_days=60):
    p = demo_prices(kind, n_days, seed=seed)
    return Stock.from_series(f"{kind[4:]}{seed}", TF, p, p.shift(1).bfill())


def _market(n_stocks=6, n=1500, seed=0, common=0.01):
    """Daily stocks that share a market move."""
    rng = np.random.default_rng(seed)
    r = common * rng.standard_normal(n) + 0.01 * rng.standard_normal((n_stocks, n)) + 3e-4
    days = pd.bdate_range("2018-01-01", periods=n)
    out = []
    for i, x in enumerate(r):
        p = pd.Series(100 * np.exp(np.cumsum(x)), days)
        out.append(Stock.from_series(f"S{i}", DAY, p, p.shift(1).bfill()))
    return out


# ---- mirrored paths ------------------------------------------------------------------
def test_mirrored_paths_reflect_the_simulated_ones():
    stock = load_stock("SIM-GBM", TF)
    m = luck_paths(stock, 200, seed=1)
    r = np.diff(np.log(m.close), axis=1)
    a, b = r[:200], r[200:]
    assert len(r) == 400 and np.allclose(m.close[:, 0], stock.close[0])
    assert np.corrcoef((a - a.mean()).ravel(), (b - b.mean()).ravel())[0, 1] < -0.999
    assert np.std(a) == pytest.approx(np.std(b), rel=1e-3)
    # The drift is kept, not mirrored.
    assert (a + b).mean() / 2 == pytest.approx(np.diff(np.log(stock.close)).mean(), abs=1e-6)


# ---- lining stocks up -------------------------------------------------------------------
def test_group_lines_up_stocks_and_leaves_out_short_ones():
    a, b, c, d = _market(4)
    late = replace(b.before(1500), index=b.index[200:], close=b.close[200:], open=b.open[200:],
                   slots=b.slots[200:], new_day=np.arange(1300) == 0)
    new = replace(c, index=c.index[900:], close=c.close[900:], open=c.open[900:],
                  slots=c.slots[900:], new_day=np.arange(600) == 0)
    keep = np.arange(1500) != 700
    hole = replace(d, index=d.index[keep], close=d.close[keep], open=d.open[keep],
                   slots=d.slots[keep], new_day=d.new_day[keep])
    g, out = make_group([a, late, new, hole])
    assert [s.name for s in g.members] == ["S0", "S1", "S3"]
    assert [x["name"] for x in out] == ["S2"] and "start on" in out[0]["why"]
    assert len(g.index) == 1300 and g.market().close.shape == (3, 1300)
    t = list(g.index).index(d.index[700])
    assert g.members[2].close[t] == g.members[2].close[t - 1]  # the last price stands still
    with pytest.raises(RuleError, match="Fewer than two"):
        make_group([a, new])


# ---- grading ----------------------------------------------------------------------------
def test_group_counts_every_stocks_trades_and_splits_the_money():
    stocks = [_demo("SIM-GBM", i) for i in range(3)]
    r = check(Group(tuple(stocks)), DIP, n_paths=20)
    alone = [check(s, DIP, n_paths=20) for s in stocks]
    assert r["trades"]["n"] == sum(x["trades"]["n"] for x in alone)
    for k in ("strategy", "hold"):
        assert r["money"][k]["end"] == pytest.approx(np.mean([x["money"][k]["end"] for x in alone]))
    got = {x["name"]: x for x in r["by_stock"]}
    assert got["GBM1"]["net"] == pytest.approx(alone[1]["trades"]["net"])
    assert {x["stock"] for x in r["recent"]} <= {s.name for s in stocks}


def test_many_stocks_settle_what_one_cannot():
    """The same planted pattern: too few trades on one stock, a clear answer on eight."""
    stocks = [_demo("SIM-REVERT", i) for i in range(8)]
    cut = lock_bar(stocks[0])
    rare = {**DIP, "entry": [{**DIP["entry"][0], "pct": 0.35 if TF.minutes == 5 else 0.5}]}
    one = check(stocks[0].before(cut), rare, n_paths=100)["verdict"]["label"]
    many = check(Group(tuple(stocks)), rare, n_paths=100, start=cut)
    assert many["verdict"]["label"] == "works" and one in ("unsure", "promising")


def test_simulated_stocks_move_together_like_the_real_ones():
    stocks = Group(tuple(_market()))
    corr = lambda x: np.corrcoef(np.diff(np.log(x)))[np.triu_indices(6, 1)].mean()
    common = common_part(stocks, 5, seed=2)
    P = np.array([luck_paths(s, 5, 2, common).close for s in stocks.members])
    sim = np.mean([corr(P[:, i]) for i in range(10)])
    assert sim == pytest.approx(corr(stocks.market().close), abs=0.08) and sim > 0.35


def test_trades_open_at_the_same_time_share_a_cluster():
    group, day_of = Group(tuple(_market(2))), np.arange(1500)
    tr = Trades(np.array([0, 1, 1]), np.array([10, 13, 40]), np.array([20, 23, 50]), np.zeros(3, int))
    cluster, days = periods(group, tr, day_of)
    assert days == 10 and cluster[0] == cluster[1] != cluster[2]
    assert periods(group.members[0], tr, day_of)[1] == 1  # one stock never overlaps itself


def test_luck_rarely_passes_when_stocks_move_together():
    """Long overlapping trades on stocks that share most of their moves: the hard case."""
    s = {"side": "buy", "entry": [{"type": "change", "op": "falls", "pct": 3, "n": 3, "unit": "days"}],
         "exit": {"hold": {"n": 10, "unit": "days"}}}
    labels = [check(Group(tuple(_market(5, 700, seed, 0.015))), s, n_paths=50, seed=seed)
              ["verdict"]["label"] for seed in range(40)]
    assert labels.count("promising") <= 5  # 5% expected at most; 6 of 40 has a 1% chance
