"""Trading rules as position functions.

Every strategy maps prices (n_paths, T) -> positions (n_paths, T), where positions[:, t]
is the weight held from close t to close t+1, decided using prices up to and including t.
The backtest applies positions[:, t] to the return from t to t+1, so there is no lookahead.

Windows are counted in bars (10 minutes each, 39 a day). GUESS: defaults are a 1-day fast
and 5-day slow moving average, and a 5-day momentum lookback.

GUESS (first version): all strategies are long/flat (weight 0 or 1), never short or levered.
Until a rule has enough history (e.g. the slow moving average), it holds 0.
"""

from __future__ import annotations

import numpy as np

from simulation import BARS_PER_DAY


def _as_paths(prices) -> np.ndarray:
    P = np.asarray(prices, dtype=float)
    if P.ndim == 1:
        P = P[None, :]
    if P.ndim != 2:
        raise ValueError(f"prices must be (n_paths, T) or (T,), got shape {P.shape}")
    if not np.all(np.isfinite(P)) or np.any(P <= 0):
        raise ValueError("prices must be finite and positive")
    return P


def _sma(P: np.ndarray, window: int) -> np.ndarray:
    """Trailing simple moving average along axis 1; NaN until `window` prices exist."""
    if window < 1:
        raise ValueError("window must be >= 1")
    out = np.full_like(P, np.nan)
    if window > P.shape[1]:
        return out
    c = np.cumsum(P, axis=1)
    c = np.concatenate([np.zeros((P.shape[0], 1)), c], axis=1)
    out[:, window - 1:] = (c[:, window:] - c[:, :-window]) / window
    return out


def buy_and_hold(prices) -> np.ndarray:
    """Always fully invested."""
    return np.ones_like(_as_paths(prices))


def ma_crossover(prices, fast: int = BARS_PER_DAY, slow: int = 5 * BARS_PER_DAY) -> np.ndarray:
    """Long when the fast SMA is above the slow SMA, flat otherwise."""
    if fast >= slow:
        raise ValueError(f"need fast < slow, got fast={fast}, slow={slow}")
    P = _as_paths(prices)
    f, s = _sma(P, fast), _sma(P, slow)
    with np.errstate(invalid="ignore"):
        return np.where(f > s, 1.0, 0.0)  # NaN comparisons are False -> flat during warm-up


def momentum(prices, lookback: int = 5 * BARS_PER_DAY) -> np.ndarray:
    """Long when the trailing `lookback`-day return is positive, flat otherwise."""
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    P = _as_paths(prices)
    pos = np.zeros_like(P)
    if lookback < P.shape[1]:
        pos[:, lookback:] = (P[:, lookback:] > P[:, :-lookback]).astype(float)
    return pos


STRATEGIES = {
    "buy_and_hold": buy_and_hold,
    "ma_crossover": ma_crossover,
    "momentum": momentum,
}
