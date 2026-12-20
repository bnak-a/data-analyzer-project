"""Strategies, backtest metrics and QR alpha regression on GBM paths."""

import numpy as np
import pytest
import statsmodels.api as sm

from simulation import BARS_PER_DAY, DT, simulate_gbm
from trading import (
    alpha_regression, buy_and_hold, ma_crossover, market_returns, max_drawdown, momentum,
    returns_from_positions, sharpe, strategy_returns,
)


@pytest.fixture(scope="module")
def paths():
    return simulate_gbm(100.0, 0.07, 0.2, n_steps=20 * BARS_PER_DAY, n_paths=200, dt=DT, seed=7)


# ---- strategies: no lookahead ------------------------------------------------
@pytest.mark.parametrize("rule", [
    lambda P: ma_crossover(P, 39, 195), lambda P: momentum(P, 195), buy_and_hold,
])
def test_positions_ignore_the_future(paths, rule):
    """Changing prices after step t must not change positions up to t."""
    P = paths[:5].copy()
    t = 400
    base = rule(P)
    P2 = P.copy()
    P2[:, t + 1:] *= 3.0
    assert np.array_equal(base[:, : t + 1], rule(P2)[:, : t + 1])


def test_ma_crossover_by_hand():
    P = np.array([[1, 2, 3, 4, 3, 2, 1, 1]], float)
    # fast=1 is the price itself; slow=3 SMA from index 2: 2, 3, 3.33, 3, 2, 1.33
    assert ma_crossover(P, 1, 3).tolist() == [[0, 0, 1, 1, 0, 0, 0, 0]]


def test_momentum_by_hand():
    P = np.array([[10, 11, 9, 12, 8]], float)
    assert momentum(P, 2).tolist() == [[0, 0, 0, 1, 0]]


def test_bad_params():
    P = np.ones((1, 10))
    with pytest.raises(ValueError):
        ma_crossover(P, 50, 20)
    with pytest.raises(KeyError):
        strategy_returns(P, "nope")


# ---- backtest ------------------------------------------------------------------
def test_buy_and_hold_equals_market(paths):
    assert np.allclose(strategy_returns(paths, "buy_and_hold"), market_returns(paths))


def test_signal_applies_to_next_return():
    P = np.array([[100, 110, 99, 99]], float)
    pos = np.array([[0, 1, 1, 0]], float)  # decided at close 1, so earns 110 -> 99
    r = returns_from_positions(P, pos)
    assert np.allclose(r, [[0.0, -0.1, 0.0]])


def test_costs_charge_turnover():
    P = np.full((1, 5), 100.0)
    pos = np.array([[1, 1, 0, 1, 1]], float)  # enter, exit, re-enter = 3 units of turnover
    r = returns_from_positions(P, pos, cost_bps=10)
    assert np.isclose(r.sum(), -3 * 0.001)


def test_metrics_per_path():
    r = np.array([[0.1, -0.5, 0.2], [0.0, 0.0, 0.0]])
    dd = max_drawdown(r)
    assert np.isclose(dd[0], 0.5) and dd[1] == 0.0
    s = sharpe(r)
    assert s.shape == (2,) and np.isnan(s[1])


@pytest.mark.parametrize("dt, periods", [(DT, None), (1 / 252, 252)], ids=["10min", "daily"])
def test_sharpe_matches_gbm_theory(dt, periods):
    """Buy and hold Sharpe ~ mu / sigma = 0.35 on average across paths (simple-return drift)."""
    P = simulate_gbm(100.0, 0.07, 0.2, n_steps=504, n_paths=400, dt=dt, seed=11)
    s = sharpe(market_returns(P)) if periods is None else sharpe(market_returns(P), periods=periods)
    assert abs(s.mean() - 0.35) < 3 * s.std() / np.sqrt(len(s))


# ---- QR alpha regression ------------------------------------------------------
def test_alpha_matches_statsmodels(paths):
    rs = strategy_returns(paths[:3], "ma_crossover", fast=39, slow=156, cost_bps=5)
    rm = market_returns(paths[:3])
    res = alpha_regression(rs, rm, timing=True)
    for i in range(3):
        A = np.column_stack([np.ones_like(rm[i]), rm[i], rm[i] ** 2])
        ref = sm.OLS(rs[i], A).fit()
        assert np.allclose(res.coef[i], ref.params, rtol=1e-8)
        assert np.allclose(res.tvalues[i], ref.tvalues, rtol=1e-8)


def test_known_alpha_is_recovered():
    rng = np.random.default_rng(0)
    rm = rng.normal(0.0003, 0.012, (50, 1000))
    rs = 0.0006 + 0.6 * rm + rng.normal(0, 0.004, rm.shape)
    res = alpha_regression(rs, rm)
    assert abs(res.alpha.mean() - 0.0006) < 1e-4 and abs(res.beta.mean() - 0.6) < 0.01
    assert res.summary()["share_alpha_t_gt"] > 0.9


def test_buy_and_hold_is_exact_fit(paths):
    res = alpha_regression(strategy_returns(paths[:4], "buy_and_hold"), market_returns(paths[:4]))
    assert set(res.note) == {"exact fit"}
    assert np.allclose(res.beta, 1.0) and np.allclose(res.alpha, 0.0, atol=1e-12)


def test_no_false_alpha_on_gbm(paths):
    """Past-price rules cannot beat i.i.d. GBM: |t| > 1.96 on about 5% of paths each side."""
    rs = strategy_returns(paths, "momentum", lookback=78)
    s = alpha_regression(rs, market_returns(paths)).summary()
    assert s["share_alpha_t_gt"] < 0.08 and s["share_alpha_t_lt"] < 0.08
