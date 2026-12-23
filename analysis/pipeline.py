"""One stock, one strategy, end to end.

  1. calibrate GBM mu, sigma from the stock's price bars        (simulation.calibrate)
  2. simulate many no-edge paths as long as the stock's history. By default these are GBM
     paths with the stock's own time-of-day volatility, volatility clustering and fat
     tails                                                      (simulation.simulate_history)
     null="gbm" uses plain constant-volatility GBM instead      (simulation.simulate_gbm)
  3. choose the strategy's settings from the first 70% of the stock's bars:
     momentum, ma_crossover   best Sharpe on those bars themselves
     reversion, breakout      fit the history model on those bars and refine the settings on
                              fresh paths simulated from it     (trading.refine)
  4. grade the tuned rule with QR regression on the last 30%, bars it was not tuned on
                                                                 (analysis.grade)
  5. adjust the rule from its residuals: fit the residual model on the first 70%, judge
     the adjusted rule on the last 30%                           (analysis.adjust)
Steps 3-5 are run in exactly the same way on every simulated GBM path. Those paths have
no edge by construction, so their results show what tuning luck and noise alone produce.
The stock's percentile against them is the effectiveness test, and because the paths went
through the same tuning, picking the best of many settings is not mistaken for skill.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd

from simulation import (BAR_MINUTES, BARS_PER_DAY, BARS_PER_YEAR, DT, bar_slots, bars_for,
                        calibrate, fit_history_model, realism_stats, simulate_gbm, simulate_history)
from trading import INTRADAY, REFINE_GRID, STRATEGIES, refine, sessions_from_index
from trading.backtest import returns_from_positions, sharpe
from trading.tune import param_grid

from .adjust import adjust_positions, fit_residual_model, residual_features
from .grade import grade

# GUESS: windows from 30 minutes to 4 days, the same spans of time at either bar size.
D = BARS_PER_DAY
GRIDS = {
    "ma_crossover": param_grid(fast=[bars_for(m) for m in (30, 60, 120, 240)],
                               slow=[bars_for(240), D, 2 * D, 4 * D],
                               constraint=lambda fast, slow: fast < slow),
    "momentum": param_grid(lookback=[*(bars_for(m) for m in (30, 60, 120)), D, 2 * D, 4 * D]),
    "reversion": REFINE_GRID,
    "breakout": REFINE_GRID,
}
TRAIN_FRAC = 0.7  # GUESS: share of history used to fit the residual model


def _sharpe_bars(r):
    return np.nan_to_num(sharpe(r, periods=BARS_PER_YEAR), nan=0.0)


def _pct(x: float, null: np.ndarray) -> float:
    """Percentile of x in the null (mid-rank: ties count half). NaNs dropped."""
    null = null[np.isfinite(null)]
    if not np.isfinite(x) or null.size == 0:
        return float("nan")
    return float(100 * (np.mean(null < x) + 0.5 * np.mean(null == x)))


def _hist(values, bins) -> dict:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    counts, edges = np.histogram(np.clip(v, bins[0], bins[-1]), bins=bins)
    return {"edges": [round(float(e), 4) for e in edges], "counts": counts.tolist()}


def _thin(a, n=400):
    a = np.asarray(a, float)
    idx = np.unique(np.linspace(0, len(a) - 1, min(n, len(a))).astype(int))
    return idx, a[idx]


def _verdict(pct_alpha_t: float, real_alpha: float) -> tuple[str, str]:
    # GUESS thresholds: one-sided 95% / 80% against the no-edge paths.
    if pct_alpha_t >= 95 and real_alpha > 0:
        return "Effective", "Alpha on unseen bars beats 95% of no-edge simulated paths tuned the same way."
    if pct_alpha_t >= 80 and real_alpha > 0:
        return "Weak evidence", "Alpha on unseen bars is high, but tuning luck gets this on 1 path in 5 or more."
    if pct_alpha_t <= 5:
        return "Harmful", "Alpha on unseen bars is worse than 95% of no-edge simulated paths."
    return "No edge", "Alpha on unseen bars is within what tuning luck produces on no-edge paths."


def trading_hours_only(bars: pd.Series) -> pd.Series:
    """Remove the overnight gaps: each day's first bar continues from the last close.

    GUESS: the GBM is fitted to trading-hours returns only, so the real history is graded
    on the same returns. A strategy here is assumed not to earn or lose the overnight move.
    """
    days = pd.DatetimeIndex(bars.index).normalize()
    r = np.diff(np.log(bars.to_numpy(float)))
    r[days[1:] != days[:-1]] = 0.0
    lp = np.log(bars.iloc[0]) + np.concatenate([[0.0], np.cumsum(r)])
    return pd.Series(np.exp(lp), index=bars.index, name=bars.name)


def _trades(prices, positions, index, cost_bps) -> dict:
    """Round trips on the unseen bars: how many, how often right, profit per trip in bp."""
    pos = np.asarray(positions)[:-1]
    r = returns_from_positions(prices, positions, cost_bps)[0]
    trip = np.cumsum(np.diff(pos, prepend=0.0) > 0)
    # the exit cost lands on the first flat bar, which still belongs to the trip just closed
    net = np.bincount(trip, weights=r)[1:] * 1e4 if trip.size and trip[-1] else np.array([])
    days = len(np.unique(pd.DatetimeIndex(index[1:]).normalize()))
    daily = pd.Series(r).groupby(np.asarray(pd.DatetimeIndex(index[1:]).normalize())).sum()
    return {"n": int(len(net)), "per_day": len(net) / max(days, 1),
            "win_rate": float(np.mean(net > 0)) if len(net) else float("nan"),
            "net_bps": float(np.mean(net)) if len(net) else float("nan"),
            "gross_bps": float(np.mean(net)) + 2 * cost_bps if len(net) else float("nan"),
            "daily_net": {str(d)[:10]: float(v) for d, v in daily.items()}}


def _adjust_eval(P_row, pos_row, X_row, split, cost_bps):
    """Fit the residual model on [0, split], judge the adjusted rule on [split, end]."""
    g_tr = grade(P_row[: split + 1], pos_row[: split + 1], cost_bps)
    model = fit_residual_model(g_tr.resid[0], pos_row[: split + 1], X_row[: split + 1])
    adj = adjust_positions(pos_row, X_row, model)
    before = grade(P_row[split:], pos_row[split:], cost_bps)
    after = grade(P_row[split:], adj[split:], cost_bps)
    return model, adj, before, after


def evaluate_stock(name: str, bars: pd.Series, strategy: str = "momentum", n_paths: int = 300,
                   cost_bps: float = 1.0, seed: int = 0, source: str = "",
                   null: str = "history") -> dict:
    """Run the whole pipeline for one stock and strategy. Returns a JSON-ready dict.

    null: "history" for no-edge paths with the stock's own volatility pattern, "gbm" for
    plain GBM.
    """
    if null not in ("history", "gbm"):
        raise ValueError("null must be 'history' or 'gbm'")
    bars = trading_hours_only(bars.dropna())
    real = bars.to_numpy(float)
    T = len(real)
    est = calibrate(bars)  # trading-hours volatility only (Brennan's choice)
    slots, new_day = bar_slots(bars.index)
    sessions = sessions_from_index(bars.index)
    hist = fit_history_model(real, slots, new_day)
    gbm = simulate_gbm(real[0], est.mu, est.sigma, T - 1, n_paths, dt=DT, seed=[seed, 1])
    shaped = simulate_history(hist, real[0], slots, new_day, n_paths, seed=[seed, 2])
    sims = shaped if null == "history" else gbm
    allp = np.vstack([real[None, :], sims])        # row 0 is the stock, rows 1.. have no edge
    split = int(TRAIN_FRAC * (T - 1))

    # 3. choose settings for every path from its own first 70%
    grid = GRIDS[strategy]
    extra = {"sessions": sessions} if strategy in INTRADAY else {}
    pos_g = np.stack([STRATEGIES[strategy](allp, **g, **extra) for g in grid])  # (m, paths, T)
    tr_sh = np.stack([_sharpe_bars(returns_from_positions(allp[:, : split + 1],
                                                          p[:, : split + 1], cost_bps))
                      for p in pos_g])                                    # (m, paths)
    te_sh = np.stack([_sharpe_bars(returns_from_positions(allp[:, split:], p[:, split:],
                                                          cost_bps)) for p in pos_g])
    refined = None
    if strategy in INTRADAY:
        runs = []
        for row in allp:
            m = fit_history_model(row[: split + 1], slots[: split + 1], new_day[: split + 1])
            runs.append(refine(m, strategy, cost_bps, seed=seed))
            if refined is None:
                refined = {"model": m, "run": runs[0]}
        best = np.array([x.best for x in runs])                           # (paths,)
    else:
        best = np.argmax(tr_sh, axis=0)
    cols = np.arange(allp.shape[0])
    pos = pos_g[best, cols]                                               # (paths, T)
    params = grid[best[0]]
    best_tr, best_te = tr_sh[best, cols], te_sh[best, cols]

    # 4. grade the tuned rule on the last 30% (unseen bars)
    g = grade(allp[:, split:], pos[:, split:], cost_bps)
    r = {k: float(getattr(g, k)[0]) for k in
         ("alpha_annual", "alpha_t", "beta", "rsquared", "info_ratio", "resid_ac1", "sharpe",
          "bh_sharpe", "max_drawdown", "exposure")}
    sim_rows = lambda a: np.asarray(a)[1:]
    sim_median = {k: float(np.nanmedian(sim_rows(getattr(g, k)))) for k in r}
    t_null = sim_rows(g.alpha_t)
    t_ok = t_null[np.isfinite(t_null)]
    sim_median["share_alpha_t_gt_1.96"] = float(np.mean(t_ok > 1.96)) if t_ok.size else np.nan
    sim_median["p_beats_buy_hold"] = float(np.mean(np.nan_to_num(sim_rows(g.sharpe))
                                                  > sim_rows(g.bh_sharpe)))
    pct_t = _pct(r["alpha_t"], t_null)
    label, why = _verdict(pct_t, r["alpha_annual"])
    bh_tr = _sharpe_bars(returns_from_positions(allp[:, : split + 1], np.ones((1, split + 1))
                                                .repeat(len(allp), 0)))
    edge_tr = best_tr - bh_tr
    edge_te = np.nan_to_num(g.sharpe) - g.bh_sharpe

    # 5. residual adjustment, real history and every simulated path
    X_all = residual_features(allp)
    gains, sig = [], []
    for i in range(allp.shape[0]):
        m_i, adj_i, b, a = _adjust_eval(allp[i], pos[i], X_all[i], split, cost_bps)
        if i == 0:
            model, adj_real, before, after = m_i, adj_i, b, a
        sig.append(bool(m_i is not None and m_i.significant))
        gains.append(float(np.nan_to_num(a.info_ratio[0]) - np.nan_to_num(b.info_ratio[0])))
    gain_real, gains, sig = gains[0], np.array(gains[1:]), sig[1:]
    pos_real = pos[0]
    test = sims

    # chart data
    idx, real_thin = _thin(real)
    q = np.percentile(test, [5, 25, 50, 75, 95], axis=0)[:, idx]
    from trading.backtest import equity_curve
    eq_bh = equity_curve(returns_from_positions(real, np.ones(T)))[0]
    eq_st = equity_curve(returns_from_positions(real, pos_real, cost_bps))[0]
    eq_adj = equity_curve(returns_from_positions(real[split:], adj_real[split:], cost_bps))[0]
    eq_org = equity_curve(returns_from_positions(real[split:], pos_real[split:], cost_bps))[0]
    times = [str(t)[:16] for t in bars.index[idx]]
    idx2, _ = _thin(eq_adj, 200)

    return {
        "stock": name, "source": source, "strategy": strategy,
        "bars": T, "bar_minutes": BAR_MINUTES,
        "start": str(bars.index[0])[:16], "end": str(bars.index[-1])[:16],
        "gbm": {"mu": est.mu, "sigma": est.sigma, "mu_se": est.mu_se, "sigma_se": est.sigma_se,
                "mu_per_bar": est.mu * DT, "sigma_per_bar": est.sigma * np.sqrt(DT)},
        "settings": {"n_paths": n_paths, "null": null, "cost_bps": cost_bps, "seed": seed,
                     "train_frac": TRAIN_FRAC},
        "tuning": {"params": params, "grid_size": len(grid), "split_time": str(bars.index[split])[:16],
                   "train_sharpe": float(best_tr[0]), "test_sharpe": float(best_te[0]),
                   "train_bh_sharpe": float(bh_tr[0]), "test_bh_sharpe": r["bh_sharpe"],
                   "null_train_sharpe": float(np.median(sim_rows(best_tr))),
                   "null_test_sharpe": float(np.median(sim_rows(best_te))),
                   "train_edge_percentile": _pct(float(edge_tr[0]), sim_rows(edge_tr)),
                   "test_edge_percentile": _pct(float(edge_te[0]), sim_rows(edge_te)),
                   "param_counts": {", ".join(f"{k}={v}" for k, v in grid[j].items()):
                                    int(np.sum(sim_rows(best) == j)) for j in range(len(grid))}},
        "refine": None if refined is None else {
            "sim_net_bps": refined["run"].sim_net_bps, "sim_t": refined["run"].sim_t,
            "trade": refined["run"].trade,
            "null_share_trade": float(np.mean([x.trade for x in runs[1:]])),
            "signal": refined["model"].signal.tolist(),
            "signal_raw": refined["model"].signal_raw.tolist(),
            "signal_t": refined["model"].signal_t.tolist(),
            "signal_p": refined["model"].signal_p, "shrink": refined["model"].shrink},
        "trades": _trades(real[split:], pos_real[split:], bars.index[split:], cost_bps),
        "volatility": {"season": hist.season.round(3).tolist(), "a": hist.a, "b": hist.b,
                       "real": realism_stats(real, new_day), "gbm": realism_stats(gbm, new_day),
                       "history": realism_stats(shaped, new_day)},
        "sim": sim_median,
        "real": r,
        "verdict": {"label": label, "why": why, "alpha_t_percentile": pct_t,
                    "sharpe_diff_percentile": _pct(float(edge_te[0]), sim_rows(edge_te))},
        "residuals": {
            "model": None if model is None else {
                "names": list(model.names), "coef": model.coef.tolist(),
                "t": model.tvalues.tolist(), "f_pvalue": model.f_pvalue, "n_obs": model.n_obs,
                "significant": model.significant},
            "adjusted": bool(model is not None and model.significant),
            "test_ir_before": float(before.info_ratio[0]), "test_ir_after": float(after.info_ratio[0]),
            "test_sharpe_before": float(before.sharpe[0]), "test_sharpe_after": float(after.sharpe[0]),
            "exposure_before": float(before.exposure[0]), "exposure_after": float(after.exposure[0]),
            "ir_gain": gain_real,
            "null_share_significant": float(np.mean(sig)),
            "null_gain_median": float(np.median(gains)),
            "ir_gain_percentile": _pct(gain_real, gains),
            # GUESS: keep the adjusted rule only if it helped on unseen bars by more than
            # 95% of no-edge paths did.
            "keep_adjusted": bool(gain_real > 0 and _pct(gain_real, gains) >= 95),
            "null_gain_hist": _hist(gains, np.linspace(-3, 3, 25)),
        },
        "charts": {
            "times": times, "real": real_thin.round(4).tolist(), "split_index": int(np.searchsorted(idx, split)),
            "fan": {k: q[i].round(4).tolist() for i, k in enumerate(["p5", "p25", "p50", "p75", "p95"])},
            "eq_buy_hold": eq_bh[idx].round(5).tolist(),
            "eq_strategy": eq_st[idx].round(5).tolist(),
            "split_time": str(bars.index[split])[:16],
            "eq_test_times": [str(t)[:16] for t in bars.index[split:][idx2]],
            "eq_test_original": eq_org[idx2].round(5).tolist(),
            "eq_test_adjusted": eq_adj[idx2].round(5).tolist(),
            "alpha_t_hist": _hist(t_null, np.linspace(-4, 4, 33)),
            "sharpe_hist": _hist(np.nan_to_num(sim_rows(g.sharpe)), np.linspace(-6, 6, 25)),
        },
    }
