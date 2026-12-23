"""Geometric Brownian Motion price paths.

    S_t = S_0 * exp((mu - sigma^2 / 2) t + sigma W_t)

Paths are built from the exact solution, not an Euler step: each log return over a step
of length dt is Normal((mu - sigma^2/2) dt, sigma^2 dt), so there is no discretization
error however coarse dt is.

Conventions: mu and sigma are annualized (so they read like quoted figures, e.g. 20% vol),
and dt is in years, defaulting to one bar of trading time (DT). GUESS: a US session of 6.5 hours,
so 78 five-minute bars a day and 252 * 78 = 19,656 a year; overnight and weekends are not
simulated.
Bars are 5 minutes unless the BAR_MINUTES environment variable says 10 when this module is
first imported; the command-line tools set it from --bar-minutes.
Paths come back as a (n_paths, n_steps + 1) array whose first column is S_0.

Finer bars make sigma more precise (it depends on the number of returns) but not mu:
the drift estimate depends only on total calendar time observed, SE(mu) ~ sigma/sqrt(T).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

TRADING_DAYS = 252
BAR_MINUTES = int(os.environ.get("BAR_MINUTES", 5))
if BAR_MINUTES not in (5, 10):
    raise ValueError(f"BAR_MINUTES must be 5 or 10, got {BAR_MINUTES}")
BARS_PER_DAY = 390 // BAR_MINUTES            # 6.5-hour session: 78 five- or 39 ten-minute bars
BARS_PER_YEAR = TRADING_DAYS * BARS_PER_DAY  # 19,656 or 9,828
DT = 1 / BARS_PER_YEAR                       # one bar, in years
DEFAULT_DT = DT


def bars_for(minutes: int) -> int:
    """How many bars span `minutes`, at least 1 (15 minutes is 2 ten-minute bars)."""
    return max(1, round(minutes / BAR_MINUTES))


def simulate_gbm(s0, mu, sigma, n_steps, n_paths, dt=DEFAULT_DT, seed=None,
                 antithetic=False):
    """Simulate n_paths GBM price paths of n_steps steps each.

    Returns a float ndarray of shape (n_paths, n_steps + 1); column 0 is s0.
    seed: int or np.random.Generator. The same seed gives the same paths.
    antithetic: pair each draw Z with -Z (n_paths must be even). Same distribution,
      lower Monte Carlo variance for averages such as expected strategy P&L.
    """
    if s0 <= 0:
        raise ValueError("s0 must be positive")
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if dt <= 0 or n_steps < 1 or n_paths < 1:
        raise ValueError("dt, n_steps and n_paths must be positive")
    rng = np.random.default_rng(seed)
    if antithetic:
        if n_paths % 2:
            raise ValueError("antithetic=True needs an even n_paths")
        half = rng.standard_normal((n_paths // 2, n_steps))
        z = np.concatenate([half, -half])
    else:
        z = rng.standard_normal((n_paths, n_steps))
    log_ret = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_path = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(log_ret, axis=1)], axis=1)
    return s0 * np.exp(log_path)


@dataclass(frozen=True)
class GBMEstimate:
    mu: float          # annualized drift of the price (not of the log price)
    sigma: float       # annualized volatility
    mu_se: float       # standard error of mu
    sigma_se: float    # standard error of sigma (normal approximation)
    n_returns: int


def estimate_gbm(paths, dt=DEFAULT_DT):
    """Maximum-likelihood mu and sigma from price paths, pooling every log return.

    paths: (n_steps + 1,) for one path or (n_paths, n_steps + 1) for many.
    Log returns r are i.i.d. Normal(m dt, sigma^2 dt) with m = mu - sigma^2/2, so
        sigma_hat = std(r) / sqrt(dt),   mu_hat = mean(r) / dt + sigma_hat^2 / 2.
    The drift is only pinned down by total observed time: SE(mu) ~ sigma / sqrt(T_total).
    """
    paths = np.atleast_2d(np.asarray(paths, dtype=float))
    return estimate_from_log_returns(np.diff(np.log(paths), axis=1).ravel(), dt)


def estimate_from_log_returns(r, dt=DT):
    """Same estimator from a flat array of log returns, each spanning dt years.

    Use this for real data, where some returns (e.g. overnight gaps) must be dropped.
    """
    r = np.asarray(r, dtype=float).ravel()
    n = r.size
    if n < 2:
        raise ValueError("need at least two log returns")
    sigma = r.std(ddof=1) / np.sqrt(dt)
    mu = r.mean() / dt + 0.5 * sigma**2
    total_time = n * dt
    mu_se = sigma / np.sqrt(total_time)
    sigma_se = sigma / np.sqrt(2 * (n - 1))
    return GBMEstimate(float(mu), float(sigma), float(mu_se), float(sigma_se), n)
