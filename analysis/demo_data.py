"""Synthetic 5-minute bar series for trying the pipeline without market data.

These are NOT real stocks. Each is labeled SIM-... so it can never be mistaken for one.
  SIM-GBM     pure GBM: no strategy should show edge (the null case)
  SIM-TREND   5-minute returns with positive autocorrelation: trend rules should help
  SIM-REVERT  negative autocorrelation (mean reversion): trend rules should hurt
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from simulation import BAR_MINUTES, BARS_PER_DAY, DT

DEMOS = {
    # name: (annual mu, annual sigma, lag-1 autocorrelation of 5-minute returns)
    "SIM-GBM": (0.10, 0.25, 0.0),
    "SIM-TREND": (0.10, 0.25, 0.20),
    "SIM-REVERT": (0.10, 0.25, -0.20),
}


def _timestamps(n_days: int, start: str = "2026-09-21") -> pd.DatetimeIndex:
    days = pd.bdate_range(start, periods=n_days)
    offsets = pd.to_timedelta(np.arange(1, BARS_PER_DAY + 1) * BAR_MINUTES, unit="min")
    open_ = pd.Timedelta(hours=9, minutes=30)
    return pd.DatetimeIndex([d + open_ + o for d in days for o in offsets])


def demo_prices(name: str, n_days: int = 60, s0: float = 100.0, seed: int = 0) -> pd.Series:
    """Timestamped 5-minute closes for one of DEMOS (regular session only)."""
    mu, sigma, phi = DEMOS[name]
    rng = np.random.default_rng([seed, list(DEMOS).index(name)])
    n = n_days * BARS_PER_DAY
    # AR(1) shocks scaled so the unconditional per-bar variance is sigma^2 dt.
    eps = rng.standard_normal(n) * np.sqrt(1 - phi**2)
    z = np.empty(n)
    z[0] = rng.standard_normal()
    for t in range(1, n):
        z[t] = phi * z[t - 1] + eps[t]
    r = (mu - 0.5 * sigma**2) * DT + sigma * np.sqrt(DT) * z
    prices = s0 * np.exp(np.cumsum(r))
    return pd.Series(prices, index=_timestamps(n_days), name=name)
