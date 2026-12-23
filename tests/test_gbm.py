"""GBM simulator: shape, seeding, and recovery of the drift and volatility it was given."""

import numpy as np
import pytest

from simulation import BAR_MINUTES, BARS_PER_DAY, BARS_PER_YEAR, DT, estimate_gbm, simulate_gbm

S0, MU, SIGMA = 100.0, 0.08, 0.2
Z_TOL = 4.0  # a correct simulator fails a 4-SE check about 1 time in 16,000


def test_default_step_is_one_bar():
    assert (BAR_MINUTES, BARS_PER_DAY, BARS_PER_YEAR) in {(5, 78, 19656), (10, 39, 9828)}
    assert DT * BARS_PER_YEAR == pytest.approx(1.0)
    # one simulated day of 5-minute bars has variance of log return sigma^2 / 252
    p = simulate_gbm(S0, MU, SIGMA, n_steps=BARS_PER_DAY, n_paths=20_000, dt=DT, seed=9)
    v = np.log(p[:, -1] / S0).var()
    assert abs(v - SIGMA**2 / 252) < Z_TOL * SIGMA**2 / 252 * np.sqrt(2 / 20_000)


def test_shape_and_start():
    p = simulate_gbm(S0, MU, SIGMA, n_steps=252, n_paths=50, dt=1 / 252, seed=0)
    assert p.shape == (50, 253)
    assert p.dtype == float
    assert np.all(p[:, 0] == S0)
    assert np.all(p > 0)


def test_seed_reproducible():
    a = simulate_gbm(S0, MU, SIGMA, 100, 20, seed=7)
    b = simulate_gbm(S0, MU, SIGMA, 100, 20, seed=7)
    c = simulate_gbm(S0, MU, SIGMA, 100, 20, seed=8)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_zero_vol_is_deterministic():
    p = simulate_gbm(S0, MU, 0.0, n_steps=252, n_paths=3, dt=1 / 252, seed=0)
    t = np.arange(253) / 252
    np.testing.assert_allclose(p, np.broadcast_to(S0 * np.exp(MU * t), p.shape))


@pytest.mark.parametrize("mu,sigma", [(0.08, 0.2), (-0.05, 0.4), (0.15, 0.1)])
def test_estimator_recovers_mu_and_sigma(mu, sigma):
    p = simulate_gbm(S0, mu, sigma, n_steps=252, n_paths=4000, dt=1 / 252, seed=1)
    est = estimate_gbm(p, dt=1 / 252)
    assert abs(est.sigma - sigma) < Z_TOL * est.sigma_se
    assert abs(est.mu - mu) < Z_TOL * est.mu_se


def test_terminal_moments():
    """E[S_T] = S0 e^{mu T};  log(S_T/S0) ~ N((mu - sigma^2/2) T, sigma^2 T)."""
    T, n = 2.0, 50_000
    p = simulate_gbm(S0, MU, SIGMA, n_steps=int(252 * T), n_paths=n, dt=1 / 252, seed=2)
    s_T = p[:, -1]
    mean_target = S0 * np.exp(MU * T)
    assert abs(s_T.mean() - mean_target) < Z_TOL * s_T.std() / np.sqrt(n)

    log_r = np.log(s_T / S0)
    var = SIGMA**2 * T
    assert abs(log_r.mean() - (MU - SIGMA**2 / 2) * T) < Z_TOL * np.sqrt(var / n)
    assert abs(log_r.var() - var) < Z_TOL * var * np.sqrt(2 / n)


def test_volatility_scales_with_sqrt_dt():
    """Weekly steps (dt=1/52) should still recover the annual sigma."""
    p = simulate_gbm(S0, MU, SIGMA, n_steps=52, n_paths=4000, dt=1 / 52, seed=3)
    est = estimate_gbm(p, dt=1 / 52)
    assert abs(est.sigma - SIGMA) < Z_TOL * est.sigma_se


def test_antithetic_pairs_and_moments():
    p = simulate_gbm(S0, MU, SIGMA, n_steps=252, n_paths=4000, dt=1 / 252, seed=4,
                     antithetic=True)
    half = len(p) // 2
    drift = (MU - SIGMA**2 / 2) / 252
    lr = np.diff(np.log(p), axis=1)
    np.testing.assert_allclose(lr[:half] - drift, -(lr[half:] - drift), atol=1e-12)
    est = estimate_gbm(p, dt=1 / 252)
    assert abs(est.sigma - SIGMA) < Z_TOL * est.sigma_se


def test_ten_minute_bars_recover_annual_params():
    """A month of 5-minute bars on 2000 paths: sigma tight, mu within its (wide) SE."""
    p = simulate_gbm(S0, MU, SIGMA, n_steps=21 * BARS_PER_DAY, n_paths=2000, dt=DT, seed=5)
    est = estimate_gbm(p, dt=DT)
    assert abs(est.sigma - SIGMA) < Z_TOL * est.sigma_se
    assert abs(est.mu - MU) < Z_TOL * est.mu_se
    assert est.sigma_se < 0.002  # finer bars -> many returns -> precise sigma


@pytest.mark.parametrize("kw", [dict(s0=0), dict(sigma=-0.1), dict(n_steps=0),
                                dict(n_paths=3, antithetic=True)])
def test_bad_inputs(kw):
    args = dict(s0=S0, mu=MU, sigma=SIGMA, n_steps=10, n_paths=4, seed=0) | kw
    with pytest.raises(ValueError):
        simulate_gbm(**args)
