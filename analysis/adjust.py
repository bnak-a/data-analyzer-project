"""Adjust a strategy from its QR residuals.

The grade regression (analysis/grade.py) leaves residuals e[t]: the part of the strategy's
return on bar t -> t+1 that its market exposure does not explain. If e is predictable from
what was known at bar t, the strategy is leaving something on the table (or losing in a
regime it should avoid). So, on the bars where the strategy was invested:

    e[t] = c0 + c1 * vol_ratio[t] + c2 * move_1h[t] + c3 * move_1d[t] + u[t]   (fit_ols, QR)

  vol_ratio   2-hour realized vol / 2-day realized vol  (is it unusually choppy right now?)
  move_1h     last hour's return, in units of 2-day vol  (short-term trend / overreaction)
  move_1d     last day's return, same units              (longer trend)

Every feature uses only prices up to bar t, so the adjusted rule has no lookahead.

Rule (GUESS, first version): only adjust when the residual regression is significant as a
whole (F-test p < 0.05). Then stay flat on bars where the condition terms (c1..c3, not the
intercept) predict a below-average residual. The model is fit on one stretch of data and
the adjusted rule is judged on a later stretch it never saw.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from regression import fit_ols
from simulation import BARS_PER_DAY

FEATURES = ("vol_ratio", "move_1h", "move_1d")
SHORT, LONG = 12, 2 * BARS_PER_DAY  # 2 hours, 2 days of 10-minute bars


def _trailing_std(r: np.ndarray, w: int) -> np.ndarray:
    """Std of the last w returns ending at each column (NaN before enough history)."""
    out = np.full(r.shape, np.nan)
    if w > r.shape[1]:
        return out
    c1 = np.cumsum(np.pad(r, ((0, 0), (1, 0))), axis=1)
    c2 = np.cumsum(np.pad(r * r, ((0, 0), (1, 0))), axis=1)
    s1, s2 = c1[:, w:] - c1[:, :-w], c2[:, w:] - c2[:, :-w]
    var = np.maximum(s2 / w - (s1 / w) ** 2, 0) * w / (w - 1)
    out[:, w - 1:] = np.sqrt(var)
    return out


def residual_features(prices) -> np.ndarray:
    """(n_paths, T, 3) features at each bar t, from prices up to and including t."""
    P = np.atleast_2d(np.asarray(prices, dtype=float))
    lp = np.log(P)
    r = np.diff(lp, axis=1)                      # r[:, t-1] is the return into bar t
    sd_s = np.pad(_trailing_std(r, SHORT), ((0, 0), (1, 0)), constant_values=np.nan)
    sd_l = np.pad(_trailing_std(r, LONG), ((0, 0), (1, 0)), constant_values=np.nan)

    def move(k):
        m = np.full(P.shape, np.nan)
        m[:, k:] = lp[:, k:] - lp[:, :-k]
        return m / (sd_l * np.sqrt(k))

    with np.errstate(divide="ignore", invalid="ignore"):
        X = np.stack([sd_s / sd_l, move(6), move(BARS_PER_DAY)], axis=2)
    return np.where(np.isfinite(X), X, np.nan)


@dataclass(frozen=True)
class ResidualModel:
    names: tuple[str, ...]
    coef: np.ndarray
    tvalues: np.ndarray
    f_pvalue: float
    n_obs: int
    significant: bool  # F-test p < alpha: residuals are predictable, so the rule is adjusted

    def condition_part(self, X: np.ndarray) -> np.ndarray:
        """c1*f1 + c2*f2 + c3*f3 for features X (..., 3): the intercept is left out."""
        return np.nansum(X * self.coef[1:], axis=-1)


def fit_residual_model(resid, positions, features, start: int = 0, stop: int | None = None,
                       alpha: float = 0.05) -> ResidualModel | None:
    """Regress residuals on features over invested bars in [start, stop). None if too few.

    resid (T-1,), positions (T,), features (T, 3) for one path.
    """
    e = np.asarray(resid, dtype=float)
    stop = len(e) if stop is None else stop
    held = np.asarray(positions)[:-1] != 0
    X = features[:-1]
    keep = np.zeros(len(e), bool)
    keep[start:stop] = True
    keep &= held & np.isfinite(e) & np.all(np.isfinite(X), axis=1)
    if keep.sum() < 30:
        return None
    A = np.column_stack([np.ones(keep.sum()), X[keep]])
    try:
        fit = fit_ols(A, e[keep], names=("const",) + FEATURES)
        p = float(fit.f_pvalue)
    except (ValueError, np.linalg.LinAlgError):
        return None
    return ResidualModel(("const",) + FEATURES, np.asarray(fit.beta), np.asarray(fit.tvalues),
                         p, int(keep.sum()), p < alpha)


def adjust_positions(positions, features, model: ResidualModel | None) -> np.ndarray:
    """Stay flat where the residual model predicts a below-average residual."""
    pos = np.asarray(positions, dtype=float).copy()
    if model is None or not model.significant:
        return pos
    bad = model.condition_part(features) < 0
    pos[bad] = 0.0
    return pos
