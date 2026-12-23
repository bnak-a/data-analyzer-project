"""Trading rules as position functions.

Every strategy maps prices (n_paths, T) -> positions (n_paths, T), where positions[:, t]
is the weight held from close t to close t+1, decided using prices up to and including t.
The backtest applies positions[:, t] to the return from t to t+1, so there is no lookahead.

Windows are counted in bars (5 minutes each, 78 a day, unless 10 is
chosen). GUESS: defaults are a 1-day fast and 5-day slow moving average, and a 5-day momentum lookback.

GUESS (first version): all strategies are long/flat (weight 0 or 1), never short or levered.
Until a rule has enough history (e.g. the slow moving average), it holds 0.

reversion and breakout are the short-timeframe rules: they react to moves of the last 15 to
60 minutes, hold for minutes to a couple of hours, and end every day in cash.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from simulation import BAR_MINUTES, BARS_PER_DAY, bars_for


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


NEVER = -10**9  # "no signal yet"


# ---- short-timeframe rules ------------------------------------------------------
@dataclass(frozen=True)
class Sessions:
    """Trading-day layout of a bar series, so intraday rules can end each day in cash."""

    start: np.ndarray  # (T,) index of the first bar of the day each bar belongs to
    flat: np.ndarray   # (T,) True where a day-only rule must hold nothing


def sessions_from_index(index, today_close: pd.Timedelta | None = None) -> Sessions:
    """Flat from the close of each day's second-to-last bar (15:55 on a normal day, 15:50
    with 10-minute bars), so the exit can really be traded before the bell.

    today_close: time of day the market shuts on the last date in the index. Give it for a
    day still in progress, whose last bar so far is not its last bar.
    """
    idx = pd.DatetimeIndex(index)
    day = idx.normalize()
    new_day = np.concatenate([[True], np.asarray(day[1:] != day[:-1])])
    first = np.flatnonzero(new_day)
    start = first[np.cumsum(new_day) - 1]
    end = np.concatenate([first[1:], [len(idx)]])[np.cumsum(new_day) - 1]  # one past last bar
    flat = np.arange(len(idx)) >= end - 2
    if today_close is not None:
        today = np.asarray(day == day[-1])
        late = np.asarray(idx - day >= today_close - pd.Timedelta(minutes=BAR_MINUTES))
        flat = np.where(today, late, flat)
    return Sessions(start, flat)


def trailing_std(r: np.ndarray, w: int) -> np.ndarray:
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


def move_score(prices, lookback: int, vol_bars: int = BARS_PER_DAY) -> np.ndarray:
    """Last `lookback` bars' log move in units of its normal size, judged by the volatility of
    the last `vol_bars` bars (default one day)."""
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    lp = np.log(_as_paths(prices))
    sd = np.pad(trailing_std(np.diff(lp, axis=1), vol_bars), ((0, 0), (1, 0)),
                constant_values=np.nan)
    z = np.full(lp.shape, np.nan)
    if lookback < lp.shape[1]:
        z[:, lookback:] = lp[:, lookback:] - lp[:, :-lookback]
    with np.errstate(divide="ignore", invalid="ignore"):
        return z / (sd * np.sqrt(lookback))


def last_signal(signal: np.ndarray, sessions: Sessions | None) -> np.ndarray:
    """Bar of the most recent signal at or before each bar (a very old bar if none). With
    sessions, signals from earlier days are forgotten."""
    t = np.arange(signal.shape[1])
    last = np.maximum.accumulate(np.where(signal, t, NEVER), axis=1)
    return last if sessions is None else np.where(last >= sessions.start, last, NEVER)


def hold_after(last: np.ndarray, hold: int, sessions: Sessions | None) -> np.ndarray:
    """1 for `hold` bars from each signal (a new signal restarts the clock), else 0."""
    if hold < 1:
        raise ValueError("hold must be >= 1")
    pos = np.arange(last.shape[1]) - last < hold
    if sessions is not None:
        pos &= ~sessions.flat
    return pos.astype(float)


def entry_signal(score: np.ndarray, strategy: str, entry: float) -> np.ndarray:
    """Where an intraday rule wants to buy, given move_score()."""
    with np.errstate(invalid="ignore"):
        return score < -entry if strategy == "reversion" else score > entry


def reversion(prices, lookback: int = bars_for(30), entry: float = 2.0,
              hold: int = bars_for(30), sessions: Sessions | None = None) -> np.ndarray:
    """Buy a sharp drop: long for `hold` bars after the last `lookback` bars fell by more
    than `entry` normal moves."""
    signal = entry_signal(move_score(prices, lookback), "reversion", entry)
    return hold_after(last_signal(signal, sessions), hold, sessions)


def breakout(prices, lookback: int = bars_for(30), entry: float = 2.0,
              hold: int = bars_for(30), sessions: Sessions | None = None) -> np.ndarray:
    """Buy a sharp rise: long for `hold` bars after the last `lookback` bars rose by more
    than `entry` normal moves."""
    signal = entry_signal(move_score(prices, lookback), "breakout", entry)
    return hold_after(last_signal(signal, sessions), hold, sessions)


INTRADAY = ("reversion", "breakout")  # rules that take `sessions` and are refined on paths

STRATEGIES = {
    "buy_and_hold": buy_and_hold,
    "ma_crossover": ma_crossover,
    "momentum": momentum,
    "reversion": reversion,
    "breakout": breakout,
}
