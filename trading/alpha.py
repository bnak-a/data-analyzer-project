"""Alpha and beta of strategy returns against the market, by QR least squares.

For each path i:   r_strat[t] = alpha + beta * r_mkt[t] (+ gamma * r_mkt[t]^2) + e[t]

fit_ols (regression/ols.py) solves this with a reduced QR, so every path gets alpha, beta,
their standard errors and t-statistics. The optional r_mkt^2 term is the Treynor-Mazuy
market-timing test: gamma > 0 means the strategy is more exposed when the market moves a lot.

On GBM paths returns are i.i.d., so no rule that only looks at past prices can have true
alpha. Expect alpha ~ 0 and |t| > 1.96 on about 5% of paths. This is the null check
the method must pass before it is trusted on data that may hold real signal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from regression import fit_ols

from .backtest import PERIODS_PER_YEAR


@dataclass(frozen=True)
class AlphaResult:
    """Per-path regression output; each array has shape (n_paths,). NaN where undefined."""

    names: tuple[str, ...]
    coef: np.ndarray    # (n_paths, p)
    se: np.ndarray      # (n_paths, p)
    tvalues: np.ndarray  # (n_paths, p)
    rsquared: np.ndarray
    note: np.ndarray    # (n_paths,) str: "" | "no exposure" | "exact fit" | "skipped"
    resid: np.ndarray | None = None  # (n_paths, T) QR residuals, only with keep_resid=True

    def _col(self, name: str) -> int:
        return self.names.index(name)

    @property
    def alpha(self) -> np.ndarray:
        return self.coef[:, self._col("alpha")]

    periods: int = PERIODS_PER_YEAR  # return periods per year, for annualizing alpha

    @property
    def alpha_annual(self) -> np.ndarray:
        return self.alpha * self.periods

    @property
    def alpha_t(self) -> np.ndarray:
        return self.tvalues[:, self._col("alpha")]

    @property
    def beta(self) -> np.ndarray:
        return self.coef[:, self._col("beta")]

    def summary(self, crit: float = 1.96) -> dict[str, float]:
        """Cross-path summary. Rejection rates count only paths with a defined t."""
        t = self.alpha_t
        ok = np.isfinite(t)
        out = {
            "paths": float(len(t)),
            "paths_with_t": float(ok.sum()),
            "alpha_annual_mean": float(np.nanmean(self.alpha_annual)),
            "alpha_annual_median": float(np.nanmedian(self.alpha_annual)),
            "alpha_t_mean": float(np.nanmean(t)) if ok.any() else np.nan,
            "share_alpha_t_gt": float(np.mean(t[ok] > crit)) if ok.any() else np.nan,
            "share_alpha_t_lt": float(np.mean(t[ok] < -crit)) if ok.any() else np.nan,
            "beta_mean": float(np.nanmean(self.beta)),
            "r2_median": float(np.nanmedian(self.rsquared)),
        }
        if "gamma" in self.names:
            g = self.tvalues[:, self._col("gamma")]
            out["share_gamma_t_gt"] = float(np.mean(g[np.isfinite(g)] > crit))
        return out


def alpha_regression(strat_returns, mkt_returns, timing: bool = False,
                     keep_resid: bool = False) -> AlphaResult:
    """Regress each path's strategy returns on its market returns with fit_ols (QR).

    keep_resid: also return each path's residuals e[t] (the part of the strategy's return
    its market exposure does not explain). NaN rows for skipped paths, 0 for no exposure.
    """
    rs = np.atleast_2d(np.asarray(strat_returns, dtype=float))
    rm = np.atleast_2d(np.asarray(mkt_returns, dtype=float))
    if rs.shape != rm.shape:
        raise ValueError(f"strategy returns {rs.shape} != market returns {rm.shape}")
    names = ("alpha", "beta", "gamma") if timing else ("alpha", "beta")
    n_paths, p = rs.shape[0], len(names)
    coef, se, tv = (np.full((n_paths, p), np.nan) for _ in range(3))
    r2 = np.full(n_paths, np.nan)
    note = np.full(n_paths, "", dtype=object)
    resid = np.full(rs.shape, np.nan) if keep_resid else None

    for i in range(n_paths):
        y, x = rs[i], rm[i]
        cols = [np.ones_like(x), x] + ([x**2] if timing else [])
        A = np.column_stack(cols)
        if np.all(y == 0):
            note[i] = "no exposure"  # never invested: alpha = beta = 0 exactly, no t-stat
            coef[i] = 0.0
            if keep_resid:
                resid[i] = 0.0
            continue
        try:
            fit = fit_ols(A, y, names=names)
        except (ValueError, np.linalg.LinAlgError):
            note[i] = "skipped"
            continue
        coef[i] = fit.beta
        if keep_resid:
            resid[i] = fit.resid
        if fit.rss <= 1e-20 * max(fit.tss, 1e-300):
            note[i] = "exact fit"  # e.g. buy and hold with no costs: r_s == r_m, se = 0
            r2[i] = 1.0
            continue
        se[i], tv[i], r2[i] = fit.se, fit.tvalues, fit.rsquared

    return AlphaResult(names=names, coef=coef, se=se, tvalues=tv, rsquared=r2, note=note,
                       resid=resid)
