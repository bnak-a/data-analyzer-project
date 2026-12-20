import numpy as np
import pytest

from simulation import BARS_PER_YEAR, DT, simulate_gbm
from trading.tune import buy_and_hold, param_grid, sharpe, tune

T, N = 252, 200  # T in 10-minute bars


def _paths(seed, n=N, mu=0.08, sigma=0.2):
    return simulate_gbm(100.0, mu, sigma, T, n, dt=DT, seed=seed)


def _noise_strategy(prices, k):
    """Long/flat at random, a different coin per setting: no setting has any real edge."""
    rng = np.random.default_rng(k)
    pos = rng.integers(0, 2, size=prices.shape[1] - 1)
    return buy_and_hold(prices) * pos


def _peek_strategy(prices, peek):
    """peek=True cheats by knowing tomorrow's sign, so it must win both in and out of sample."""
    r = buy_and_hold(prices)
    pos = (r > 0) if peek else np.ones_like(r)
    return r * pos


def test_param_grid_applies_constraint():
    g = param_grid(fast=[5, 20, 50], slow=[20, 100], constraint=lambda fast, slow: fast < slow)
    assert g == [{"fast": 5, "slow": 20}, {"fast": 5, "slow": 100},
                 {"fast": 20, "slow": 100}, {"fast": 50, "slow": 100}]
    with pytest.raises(ValueError):
        param_grid(a=[1], constraint=lambda a: False)


def test_sharpe_flat_path_is_zero_and_matches_formula():
    r = np.array([[0.0] * 10, [0.01, -0.01, 0.02, 0.0, 0.01]  + [0.0] * 5])
    s = sharpe(r)
    assert s[0] == 0
    assert s[1] == pytest.approx(r[1].mean() / r[1].std(ddof=1) * np.sqrt(BARS_PER_YEAR), rel=1e-6)


def test_real_edge_is_found_and_survives_on_fresh_paths():
    res = tune(_peek_strategy, param_grid(peek=[False, True]), _paths(1), _paths(2))
    assert res.best_params == {"peek": True}
    assert res.p_beats_bench > 0.99
    assert abs(res.overfit_gap) < 0.1 * res.test_mean_best


def test_pure_noise_shows_overfitting():
    # 40 settings with no edge: the train winner looks good only because it was picked.
    # One draw can go either way, so average over several independent train/test pairs.
    runs = [tune(_noise_strategy, param_grid(k=range(40)), _paths(s, n=50), _paths(s + 100, n=50))
            for s in range(8)]
    assert np.mean([r.overfit_gap for r in runs]) > 0.1
    assert abs(np.mean([r.rank_corr for r in runs])) < 0.3
    res = runs[0]
    assert "overfit gap" in res.summary()


def test_rejects_same_paths_and_bad_shapes():
    p = _paths(5, n=10)
    with pytest.raises(ValueError, match="same paths"):
        tune(_peek_strategy, [{"peek": True}], p, p)
    with pytest.raises(ValueError, match="shape"):
        tune(lambda prices: prices, [{}], p, _paths(6, n=10))
