import numpy as np
import pytest

from analysis import (adjust_positions, demo_prices, evaluate_stock, fit_residual_model, grade,
                      residual_features)
from simulation import DT, simulate_gbm
from trading import momentum


def test_features_use_no_future_prices():
    P = simulate_gbm(100, 0.1, 0.3, 400, 1, dt=DT, seed=1)
    Q = P.copy()
    Q[0, 300:] *= 1.5  # change only the future after bar 299
    a, b = residual_features(P)[0], residual_features(Q)[0]
    np.testing.assert_array_equal(a[:300], b[:300])


def test_grade_buy_and_hold_with_cost_has_beta_one():
    P = simulate_gbm(100, 0.1, 0.3, 500, 3, dt=DT, seed=2)
    g = grade(P, np.ones_like(P), cost_bps=5)
    np.testing.assert_allclose(g.beta, 1.0, atol=1e-3)  # entry cost moves it slightly
    assert np.all(g.alpha_annual < 0)  # only the entry cost


def test_residual_model_rarely_significant_on_gbm():
    """Under GBM nothing predicts the residuals: the F-test should fire about 5% of the time."""
    P = simulate_gbm(100, 0.05, 0.25, 1500, 200, dt=DT, seed=3)
    pos = momentum(P, lookback=12)
    g = grade(P, pos)
    X = residual_features(P)
    sig = [m.significant for i in range(len(P))
           if (m := fit_residual_model(g.resid[i], pos[i], X[i])) is not None]
    assert 0.0 <= np.mean(sig) < 0.12


def test_adjust_only_when_significant():
    P = simulate_gbm(100, 0.05, 0.25, 300, 1, dt=DT, seed=4)[0]
    pos = momentum(P, lookback=6)[0]
    assert np.array_equal(adjust_positions(pos, residual_features(P)[0], None), pos)


@pytest.mark.parametrize("strategy", ["momentum", "ma_crossover"])
def test_evaluate_stock_runs(strategy):
    r = evaluate_stock("SIM-GBM", demo_prices("SIM-GBM", n_days=20), strategy, n_paths=20)
    assert r["verdict"]["label"] in {"Effective", "Weak evidence", "No edge", "Harmful"}
    assert 0 <= r["verdict"]["alpha_t_percentile"] <= 100
    assert len(r["charts"]["real"]) == len(r["charts"]["fan"]["p50"])
