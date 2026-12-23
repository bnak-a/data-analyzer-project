"""GBM whose volatility (and, optionally, drift) is shaped by a stock's own history.

Plain GBM moves every bar by the same sigma. Real 5-minute returns do not behave that way,
so this model keeps the GBM step but makes its inputs change over time:

    log(S[t+1] / S[t]) = (mu - s[t]^2 / 2) dt + s[t] sqrt(dt) * y[t]
    s[t]  = sigma * season[time of day] * sqrt(h[t])
    h[t]  = (1 - a - b) + a * y~[t-1]^2 + b * h[t-1]        volatility clustering, GARCH(1,1)
    y[t]  = signal[t] + e[t]                               e drawn from the stock's own shocks

  season   the U shape of the trading day (busy open and close, quiet midday)
  h        calm bars follow calm bars, wild bars follow wild ones
  e        resampled standardized shocks, so the simulated tails are as fat as the real ones
  signal   short-term predictability estimated from history by QR regression of y on the last
           bar, 30 and 60 minutes. Off by default.

With signal=False the shocks are independent with mean zero, so (mu aside) no rule based on
past prices can have an edge, just as in plain GBM. Those are the "no-edge" paths strategies
are ranked against. With signal=True the paths carry the predictability seen in the data,
which gives strategy settings something to be refined on. The estimate is shrunk toward zero
by max(0, 1 - 1/F), where F is the regression's F statistic, so a pattern no stronger than
noise is switched off.

As in calibrate(), overnight moves are left out: the first bar of each day has zero return.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

from regression import fit_ols

from .gbm import BAR_MINUTES, BARS_PER_DAY, DT, bars_for

SIGNAL_WINDOWS = (1, bars_for(30), bars_for(60))  # GUESS: last bar, 30 and 60 minutes
BIG = 2.0                    # GUESS: a "big" past move is over 2 normal ones
H_MAX = 25.0                 # GUESS: cap on simulated variance, 25x normal (5x volatility)


def bar_slots(index, minutes: int = BAR_MINUTES, day_bars: int = BARS_PER_DAY) -> tuple[np.ndarray, np.ndarray]:
    """(slot, new_day) per bar. slot is the bar's position in the day, 0 = the first bar;
    new_day marks each day's first bar, whose return is an overnight move."""
    idx = pd.DatetimeIndex(index)
    day = idx.normalize()
    tod = ((idx - day) / pd.Timedelta(minutes=1)).to_numpy()
    slot = np.round((tod - tod.min()) / minutes).astype(int)
    new_day = np.concatenate([[True], np.asarray(day[1:] != day[:-1])])
    return np.clip(slot, 0, day_bars - 1), new_day


@dataclass(frozen=True)
class VolumeModel:
    """Relative volume (log of volume over what is usual at that time of day):
    v[t] = const + persist * v[t-1] + react * |y[t]| + u[t], u drawn from the stock's own."""

    const: float
    persist: float
    react: float      # big moves come with heavy trading
    shocks: np.ndarray


@dataclass(frozen=True)
class HistoryModel:
    mu: float               # annualized drift
    sigma: float            # annualized trading-hours volatility
    season: np.ndarray      # (BARS_PER_DAY,) volatility multiplier by time of day
    a: float                # GARCH: reaction to the last shock
    b: float                # GARCH: persistence
    shocks: np.ndarray      # standardized shocks, mean 0 and variance 1
    signal: np.ndarray      # shrunk coefficients, one per window, then optionally one per
                            # window that counts only when that past move was big
    signal_raw: np.ndarray  # before shrinkage
    signal_t: np.ndarray    # t statistics before shrinkage
    signal_p: float         # F-test p-value
    shrink: float           # 0 = pattern indistinguishable from noise, 1 = taken at face value
    windows: tuple[int, ...] = SIGNAL_WINDOWS
    volume: VolumeModel | None = None  # with it, signal has a third set of coefficients: each
                                       # past move times the relative volume it came with


def _garch_h(x2: np.ndarray, a: float, b: float) -> np.ndarray:
    """h[t] = (1 - a - b) + a x2[t-1] + b h[t-1], started at 1."""
    drive = (1 - a - b) + a * np.concatenate([[1.0], x2[:-1]])
    return lfilter([1.0], [1.0, -b], drive, zi=[b])[0]


def _fit_garch(x: np.ndarray) -> tuple[float, float]:
    """Gaussian quasi-maximum likelihood with the long-run variance fixed at 1."""
    x2 = x * x

    def unpack(q):  # persistence in (0, 0.995), share of it that is reaction in (0, 1)
        pers, share = 0.995 / (1 + np.exp(-q[0])), 1 / (1 + np.exp(-q[1]))
        return pers * share, pers * (1 - share)

    def nll(q):
        h = _garch_h(x2, *unpack(q))
        return float(np.mean(np.log(h) + x2 / h))

    best = minimize(nll, [3.0, -2.0], method="Nelder-Mead",
                    options={"xatol": 1e-2, "fatol": 1e-6, "maxiter": 200})
    return unpack(best.x)


def signal_features(y: np.ndarray, windows=SIGNAL_WINDOWS, big: bool = False) -> np.ndarray:
    """(n, k): sum of the last w standardized returns / sqrt(w), known before each bar. With
    big=True, a second set of columns repeats them only where they exceed BIG."""
    c = np.concatenate([[0.0], np.cumsum(y)])
    X = np.full((len(y), len(windows)), np.nan)
    for j, w in enumerate(windows):
        X[w:, j] = (c[w:-1] - c[:-w - 1]) / np.sqrt(w)
    return np.column_stack([X, np.where(np.abs(X) > BIG, X, 0 * X)]) if big else X


@dataclass(frozen=True)
class Shape:
    """A path's volatility pattern, and its returns with that pattern divided out."""

    mu: float
    sigma: float
    season: np.ndarray
    a: float
    b: float
    y: np.ndarray      # standardized intraday returns
    kept: np.ndarray   # index into prices of the bar each y ends on


def fit_shape(prices, slots, new_day, dt: float = DT, day_bars: int = BARS_PER_DAY,
              smooth: int = 2 * bars_for(10) + 1) -> Shape:
    """Fit sigma, time-of-day volatility and clustering. slots, new_day: see bar_slots()."""
    P = np.asarray(prices, dtype=float)
    r = np.diff(np.log(P))
    slot, ok = np.asarray(slots)[1:], ~np.asarray(new_day)[1:]
    r, slot = r[ok], slot[ok]
    if len(r) < 200:
        raise ValueError("need at least 200 intraday returns to fit the history model")
    sigma = r.std(ddof=1) / np.sqrt(dt)
    mu = r.mean() / dt + 0.5 * sigma**2

    # Time-of-day volatility, smoothed over neighbouring bars (GUESS: 10 min each side).
    d2 = (r - r.mean()) ** 2
    n = np.bincount(slot, minlength=day_bars).astype(float)
    s2 = np.bincount(slot, weights=d2, minlength=day_bars)
    w = np.ones(smooth)
    n_s, s2_s = np.convolve(n, w, "same"), np.convolve(s2, w, "same")
    var = np.where(n_s > 0, s2_s / np.maximum(n_s, 1), d2.mean())
    season = np.sqrt(var / np.average(var, weights=np.maximum(n, 1e-9)))

    x = (r - r.mean()) / (sigma * np.sqrt(dt) * season[slot])
    x /= x.std()
    a, b = _fit_garch(x)
    return Shape(float(mu), float(sigma), season, float(a), float(b),
                 x / np.sqrt(_garch_h(x * x, a, b)), np.flatnonzero(ok) + 1)


def fit_history_model(prices, slots, new_day, dt: float = DT) -> HistoryModel:
    """Fit the model to one price path, including its own short-term signal."""
    sh = fit_shape(prices, slots, new_day, dt)
    X = signal_features(sh.y)
    keep = np.isfinite(X).all(axis=1)
    fit = fit_ols(np.column_stack([np.ones(keep.sum()), X[keep]]), sh.y[keep],
                  names=("const",) + tuple(f"last_{k * BAR_MINUTES}min" for k in SIGNAL_WINDOWS))
    raw = np.asarray(fit.beta)[1:]
    F = float(fit.fvalue)
    shrink = max(0.0, 1.0 - 1.0 / F) if F > 0 else 0.0
    e = np.asarray(fit.resid)
    e = (e - e.mean()) / e.std()
    return HistoryModel(sh.mu, sh.sigma, sh.season, sh.a, sh.b, e, shrink * raw,
                        raw, np.asarray(fit.tvalues)[1:], float(fit.f_pvalue), float(shrink))


V_MAX = 3.0  # GUESS: relative volume is cut off at e^3, 20 times more or less than usual


def relative_volume(volume, slots, days: int = 10) -> np.ndarray:
    """Log volume minus its average at the same time of day over the last `days` days (at
    least 5, else NaN). Bars Yahoo reports as zero or missing count as usual volume."""
    v = np.asarray(volume, dtype=float)
    lv = pd.Series(np.log(np.where(v > 0, v, np.nan)))
    usual = lv.groupby(np.asarray(slots)).transform(
        lambda s: s.rolling(days, min_periods=5).mean().shift(1))
    rel = (lv - usual).clip(-V_MAX, V_MAX)
    return rel.where(usual.isna() | lv.notna(), 0.0).to_numpy()


def fit_volume(rel, y, kept) -> VolumeModel:
    """Fit VolumeModel. y and kept come from fit_shape()."""
    move = np.full(len(rel), np.nan)
    move[kept] = np.abs(y)
    X = np.column_stack([np.ones(len(rel) - 1), rel[:-1], move[1:]])
    ok = np.isfinite(X).all(axis=1) & np.isfinite(rel[1:])
    fit = fit_ols(X[ok], rel[1:][ok], names=("const", "persist", "react"))
    return VolumeModel(*(float(b) for b in fit.beta), np.asarray(fit.resid))


def simulate_history(model: HistoryModel, s0: float, slots, new_day, n_paths: int, seed=None,
                     signal: bool = False, mu: float | None = None, dt: float = DT,
                     with_volume: bool = False, mirror: bool = False):
    """(n_paths, len(slots)) price paths on the given bar calendar; column 0 is s0.
    with_volume: return (paths, relative volume) instead, for a model that has volume.
    mirror: return 2 * n_paths paths. Path n_paths + i is path i reflected: every shock has its
    sign flipped. Brownian motion is symmetric (-W is as likely as W), so these are equally good
    no-edge paths, and they need no new simulation: volatility depends on the size of the shocks,
    not their sign, so only the random part of each log return changes sign, not the drift."""
    if s0 <= 0 or n_paths < 1:
        raise ValueError("s0 and n_paths must be positive")
    if mirror and (signal or with_volume):
        raise ValueError("only paths without a signal or volume can be mirrored")
    slots, new_day = np.asarray(slots), np.asarray(new_day)
    T, mu = len(slots), model.mu if mu is None else mu
    rng = np.random.default_rng(seed)
    e = model.shocks[rng.integers(0, len(model.shocks), (T, n_paths))]
    base = model.sigma * np.sqrt(dt) * model.season[slots]
    use_signal = signal and np.any(model.signal != 0)
    lag, k = max(model.windows), len(model.windows)
    past = np.zeros((lag + T, n_paths))  # standardized returns, zero before the start
    filled = lag
    vol = model.volume
    if with_volume and vol is None:
        raise ValueError("this model has no volume")
    if vol is not None:
        u = vol.shocks[rng.integers(0, len(vol.shocks), (T, n_paths))]
        v = np.zeros((lag + T, n_paths))  # v[lag + t] belongs to bar t
    h = np.ones(n_paths)
    lr = np.zeros((T, n_paths))
    drift = np.zeros((T, n_paths)) if mirror else None
    for t in range(1, T):
        if new_day[t]:
            if vol is not None:  # no intraday move to react to: use a typical one
                v[lag + t] = np.clip(vol.const + vol.persist * v[lag + t - 1] + 0.8 * vol.react
                                     + u[t], -V_MAX, V_MAX)
            continue
        y = e[t]
        if use_signal:
            for j, w in enumerate(model.windows):
                z = past[filled - w:filled].sum(axis=0) / np.sqrt(w)
                y = y + model.signal[j] * z
                if len(model.signal) > k:
                    y = y + model.signal[k + j] * np.where(np.abs(z) > BIG, z, 0.0)
                if len(model.signal) > 2 * k:
                    y = y + model.signal[2 * k + j] * z * v[lag + t - w:lag + t].mean(axis=0)
            past[filled] = y
            filled += 1
        if vol is not None:
            v[lag + t] = np.clip(vol.const + vol.persist * v[lag + t - 1] + vol.react * np.abs(y)
                                 + u[t], -V_MAX, V_MAX)
        s = base[t] * np.sqrt(h)
        lr[t] = mu * dt - 0.5 * s * s + s * y
        if mirror:
            drift[t] = mu * dt - 0.5 * s * s
        h = np.minimum((1 - model.a - model.b) + model.a * h * y * y + model.b * h, H_MAX)
    log_paths = np.cumsum(lr, axis=0)
    if mirror:
        log_paths = np.concatenate([log_paths, 2 * np.cumsum(drift, axis=0) - log_paths], axis=1)
    paths = s0 * np.exp(log_paths).T
    return (paths, v[lag:].T) if with_volume else paths


def realism_stats(paths, new_day) -> dict[str, float]:
    """How stock-like are the returns? Median across paths, intraday returns only.

    kurtosis: 3 for a normal distribution, higher means fatter tails.
    abs_ac: average autocorrelation of |return| over lags 1-12; 0 means no clustering.
    """
    r = np.diff(np.log(np.atleast_2d(paths)), axis=1)[:, ~np.asarray(new_day)[1:]]
    d = r - r.mean(axis=1, keepdims=True)
    kurt = (d**4).mean(axis=1) / (d**2).mean(axis=1) ** 2
    m = np.abs(d) - np.abs(d).mean(axis=1, keepdims=True)
    ac = np.mean([(m[:, k:] * m[:, :-k]).mean(axis=1) for k in range(1, 13)], axis=0)
    return {"kurtosis": float(np.median(kurt)),
            "abs_ac": float(np.median(ac / (m**2).mean(axis=1)))}
