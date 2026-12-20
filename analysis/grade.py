"""Grade a strategy with the QR regression of its returns on the market's.

For each path:   r_strat[t] = alpha + beta * r_mkt[t] + e[t]   (fit_ols, reduced QR)

  alpha          return the strategy earns per bar beyond its market exposure
  alpha t        alpha / SE(alpha): is that more than noise?
  info ratio     alpha / sd(e), annualized: alpha per unit of the risk you took to get it
  resid ac1      lag-1 autocorrelation of e. Far from 0 means the residuals still hold a
                 pattern the strategy is not using (analysis/adjust.py goes after it).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simulation import BARS_PER_YEAR
from trading import alpha_regression, market_returns, returns_from_positions
from trading.backtest import max_drawdown, sharpe


@dataclass(frozen=True)
class Grade:
    """Per-path arrays, shape (n_paths,)."""

    alpha_annual: np.ndarray
    alpha_t: np.ndarray
    beta: np.ndarray
    rsquared: np.ndarray
    info_ratio: np.ndarray
    resid_ac1: np.ndarray
    sharpe: np.ndarray
    bh_sharpe: np.ndarray
    max_drawdown: np.ndarray
    exposure: np.ndarray
    resid: np.ndarray  # (n_paths, T-1)

    def median(self) -> dict[str, float]:
        out = {k: float(np.nanmedian(getattr(self, k))) for k in
               ("alpha_annual", "alpha_t", "beta", "rsquared", "info_ratio", "resid_ac1",
                "sharpe", "bh_sharpe", "max_drawdown", "exposure")}
        t = self.alpha_t[np.isfinite(self.alpha_t)]
        out["share_alpha_t_gt_1.96"] = float(np.mean(t > 1.96)) if t.size else float("nan")
        out["p_beats_buy_hold"] = float(np.mean(np.nan_to_num(self.sharpe) > self.bh_sharpe))
        return out


def _ac1(e: np.ndarray) -> np.ndarray:
    e = e - np.nanmean(e, axis=1, keepdims=True)
    num = np.nansum(e[:, 1:] * e[:, :-1], axis=1)
    den = np.nansum(e * e, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def grade(prices, positions, cost_bps: float = 0.0) -> Grade:
    """Backtest `positions` on `prices` (n_paths, T) and grade every path."""
    P = np.atleast_2d(np.asarray(prices, dtype=float))
    pos = np.atleast_2d(np.asarray(positions, dtype=float))
    rs = returns_from_positions(P, pos, cost_bps)
    rm = market_returns(P)
    al = alpha_regression(rs, rm, keep_resid=True)
    e = al.resid
    sd = np.nanstd(e, axis=1, ddof=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        ir = np.where(sd > 0, al.alpha / sd * np.sqrt(BARS_PER_YEAR), np.nan)
    return Grade(
        alpha_annual=al.alpha * BARS_PER_YEAR,
        alpha_t=al.alpha_t,
        beta=al.beta,
        rsquared=al.rsquared,
        info_ratio=ir,
        resid_ac1=_ac1(e),
        sharpe=sharpe(rs, periods=BARS_PER_YEAR),
        bh_sharpe=sharpe(rm, periods=BARS_PER_YEAR),
        max_drawdown=max_drawdown(rs),
        exposure=(np.abs(pos[:, :-1]) > 0).mean(axis=1),
        resid=e,
    )
