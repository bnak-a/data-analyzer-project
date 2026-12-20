"""Vectorized backtest and per-path performance metrics.

Shapes: prices (n_paths, T) -> returns (n_paths, T-1). Every metric works per path on a
2-D array of returns and gives one value per path (a 1-D input is treated as one path).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .strategies import STRATEGIES, _as_paths

from simulation import BARS_PER_YEAR, TRADING_DAYS  # noqa: F401  (TRADING_DAYS re-exported)

# Returns are per 10-minute bar (39 a day, 252 days a year), matching simulation.DT.
# Pass periods=TRADING_DAYS to the metrics if you backtest daily prices instead.
PERIODS_PER_YEAR = BARS_PER_YEAR


def market_returns(prices) -> np.ndarray:
    """Simple returns P[t+1] / P[t] - 1, shape (n_paths, T-1)."""
    P = _as_paths(prices)
    return P[:, 1:] / P[:, :-1] - 1.0


def returns_from_positions(prices, positions, cost_bps: float = 0.0) -> np.ndarray:
    """Strategy simple returns, (n_paths, T-1).

    r_strat[t] = pos[t] * r_mkt[t] - cost * |pos[t] - pos[t-1]|, with pos[-1] = 0, so the
    first entry into the market pays the cost too. cost_bps is per unit of turnover.
    """
    P = _as_paths(prices)
    pos = np.asarray(positions, dtype=float)
    if pos.ndim == 1:
        pos = pos[None, :]
    if pos.shape != P.shape:
        raise ValueError(f"positions shape {pos.shape} != prices shape {P.shape}")
    held = pos[:, :-1]                     # weight held over each step t -> t+1
    prev = np.concatenate([np.zeros((P.shape[0], 1)), held[:, :-1]], axis=1)
    turnover = np.abs(held - prev)
    return held * market_returns(P) - (cost_bps / 1e4) * turnover


def strategy_returns(prices, strategy: str, cost_bps: float = 0.0, **params) -> np.ndarray:
    """Run a named strategy, e.g. strategy_returns(P, "ma_crossover", fast=10, slow=50)."""
    if strategy not in STRATEGIES:
        raise KeyError(f"unknown strategy {strategy!r}; choose from {sorted(STRATEGIES)}")
    pos = STRATEGIES[strategy](prices, **params)
    return returns_from_positions(prices, pos, cost_bps)


# ---- metrics (one value per path) --------------------------------------------
def _as_rows(r) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    return r[None, :] if r.ndim == 1 else r


def sharpe(r, rf_annual: float = 0.0, periods: int = PERIODS_PER_YEAR) -> np.ndarray:
    """Annualized Sharpe ratio of excess returns. NaN for a path with zero volatility."""
    ex = _as_rows(r) - rf_annual / periods
    sd = ex.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 0, ex.mean(axis=1) / sd * np.sqrt(periods), np.nan)


def equity_curve(r) -> np.ndarray:
    """Growth of 1, shape (n_paths, T): starts at 1.0."""
    r = _as_rows(r)
    return np.concatenate([np.ones((r.shape[0], 1)), np.cumprod(1.0 + r, axis=1)], axis=1)


def max_drawdown(r) -> np.ndarray:
    """Largest peak-to-trough loss as a positive fraction (0.25 = fell 25% from a peak)."""
    eq = equity_curve(r)
    peak = np.maximum.accumulate(eq, axis=1)
    return np.max(1.0 - eq / peak, axis=1)


def total_return(r) -> np.ndarray:
    return equity_curve(r)[:, -1] - 1.0


def annual_return(r, periods: int = PERIODS_PER_YEAR) -> np.ndarray:
    """Compound annual growth rate."""
    r = _as_rows(r)
    return (1.0 + total_return(r)) ** (periods / r.shape[1]) - 1.0


def annual_vol(r, periods: int = PERIODS_PER_YEAR) -> np.ndarray:
    return _as_rows(r).std(axis=1, ddof=1) * np.sqrt(periods)


@dataclass(frozen=True)
class Performance:
    """Per-path metrics; each field has shape (n_paths,)."""

    annual_return: np.ndarray
    annual_vol: np.ndarray
    sharpe: np.ndarray
    max_drawdown: np.ndarray
    exposure: np.ndarray  # fraction of steps with a nonzero position

    def table(self) -> dict[str, tuple[float, float]]:
        """Median and mean across paths, NaNs ignored."""
        return {k: (float(np.nanmedian(v)), float(np.nanmean(v)))
                for k, v in self.__dict__.items()}


def performance(r, positions=None, rf_annual: float = 0.0,
                periods: int = PERIODS_PER_YEAR) -> Performance:
    r = _as_rows(r)
    if positions is None:
        exposure = np.full(r.shape[0], np.nan)
    else:
        exposure = (np.abs(_as_rows(positions)[:, :-1]) > 0).mean(axis=1)
    return Performance(
        annual_return=annual_return(r, periods),
        annual_vol=annual_vol(r, periods),
        sharpe=sharpe(r, rf_annual, periods),
        max_drawdown=max_drawdown(r),
        exposure=exposure,
    )
