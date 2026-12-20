"""One stock, one strategy, end to end.

  1. calibrate GBM mu, sigma from the stock's 10-minute bars    (simulation.calibrate)
  2. simulate many GBM paths as long as the stock's history     (simulation.simulate_gbm)
  3. tune the strategy's settings on the first 70% of the stock's bars (best Sharpe)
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

from simulation import BARS_PER_YEAR, DT, calibrate, simulate_gbm
from trading import STRATEGIES
from trading.backtest import returns_from_positions, sharpe
from trading.tune import param_grid

from .adjust import adjust_positions, fit_residual_model, residual_features
from .grade import grade

# GUESS: windows in 10-minute bars. 6 = 1 hour, 39 = 1 trading day.
GRIDS = {
    "ma_crossover": param_grid(fast=[3, 6, 12, 24], slow=[24, 39, 78, 156],
                               constraint=lambda fast, slow: fast < slow),
    "momentum": param_grid(lookback=[3, 6, 12, 39, 78, 156]),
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
    # GUESS thresholds: one-sided 95% / 80% against the GBM null.
    if pct_alpha_t >= 95 and real_alpha > 0:
        return "Effective", "Alpha on unseen bars beats 95% of no-edge GBM paths tuned the same way."
    if pct_alpha_t >= 80 and real_alpha > 0:
        return "Weak evidence", "Alpha on unseen bars is high, but tuning luck gets this on 1 path in 5 or more."
    if pct_alpha_t <= 5:
        return "Harmful", "Alpha on unseen bars is worse than 95% of no-edge GBM paths."
    return "No edge", "Alpha on unseen bars is within what tuning luck produces on GBM paths."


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


def _adjust_eval(P_row, pos_row, X_row, split, cost_bps):
    """Fit the residual model on [0, split], judge the adjusted rule on [split, end]."""
    g_tr = grade(P_row[: split + 1], pos_row[: split + 1], cost_bps)
    model = fit_residual_model(g_tr.resid[0], pos_row[: split + 1], X_row[: split + 1])
    adj = adjust_positions(pos_row, X_row, model)
    before = grade(P_row[split:], pos_row[split:], cost_bps)
    after = grade(P_row[split:], adj[split:], cost_bps)
    return model, adj, before, after


def evaluate_stock(name: str, bars: pd.Series, strategy: str = "momentum", n_paths: int = 300,
                   cost_bps: float = 1.0, seed: int = 0, source: str = "") -> dict:
    """Run the whole pipeline for one stock and strategy. Returns a JSON-ready dict."""
    bars = trading_hours_only(bars.dropna())
    real = bars.to_numpy(float)
    T = len(real)
    est = calibrate(bars)  # trading-hours volatility only (Brennan's choice)
    sims = simulate_gbm(real[0], est.mu, est.sigma, T - 1, n_paths, dt=DT, seed=[seed, 1])
    allp = np.vstack([real[None, :], sims])        # row 0 is the stock, rows 1.. are GBM
    split = int(TRAIN_FRAC * (T - 1))

    # 3. tune every path on its own first 70%
    grid = GRIDS[strategy]
    pos_g = np.stack([STRATEGIES[strategy](allp, **g) for g in grid])   # (m, paths, T)
    tr_sh = np.stack([_sharpe_bars(returns_from_positions(allp[:, : split + 1],
                                                          p[:, : split + 1], cost_bps))
                      for p in pos_g])                                    # (m, paths)
    te_sh = np.stack([_sharpe_bars(returns_from_positions(allp[:, split:], p[:, split:],
                                                          cost_bps)) for p in pos_g])
    best = np.argmax(tr_sh, axis=0)                                       # (paths,)
    cols = np.arange(allp.shape[0])
    pos = pos_g[best, cols]                                               # (paths, T)
    params = grid[best[0]]
    best_tr, best_te = tr_sh[best, cols], te_sh[best, cols]

    # 4. grade the tuned rule on the last 30% (unseen bars)
    g = grade(allp[:, split:], pos[:, split:], cost_bps)
    r = {k: float(getattr(g, k)[0]) for k in
         ("alpha_annual", "alpha_t", "beta", "rsquared", "info_ratio", "resid_ac1", "sharpe",
          "bh_sharpe", "max_drawdown", "exposure")}
    null = lambda a: np.asarray(a)[1:]
    sim_median = {k: float(np.nanmedian(null(getattr(g, k)))) for k in r}
    t_null = null(g.alpha_t)
    t_ok = t_null[np.isfinite(t_null)]
    sim_median["share_alpha_t_gt_1.96"] = float(np.mean(t_ok > 1.96)) if t_ok.size else np.nan
    sim_median["p_beats_buy_hold"] = float(np.mean(np.nan_to_num(null(g.sharpe))
                                                  > null(g.bh_sharpe)))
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
        "bars": T, "start": str(bars.index[0])[:16], "end": str(bars.index[-1])[:16],
        "gbm": {"mu": est.mu, "sigma": est.sigma, "mu_se": est.mu_se, "sigma_se": est.sigma_se,
                "mu_per_bar": est.mu * DT, "sigma_per_bar": est.sigma * np.sqrt(DT)},
        "settings": {"n_paths": n_paths, "cost_bps": cost_bps, "seed": seed,
                     "train_frac": TRAIN_FRAC},
        "tuning": {"params": params, "grid_size": len(grid), "split_time": str(bars.index[split])[:16],
                   "train_sharpe": float(best_tr[0]), "test_sharpe": float(best_te[0]),
                   "train_bh_sharpe": float(bh_tr[0]), "test_bh_sharpe": r["bh_sharpe"],
                   "null_train_sharpe": float(np.median(null(best_tr))),
                   "null_test_sharpe": float(np.median(null(best_te))),
                   "train_edge_percentile": _pct(float(edge_tr[0]), null(edge_tr)),
                   "test_edge_percentile": _pct(float(edge_te[0]), null(edge_te)),
                   "param_counts": {", ".join(f"{k}={v}" for k, v in grid[j].items()):
                                    int(np.sum(null(best) == j)) for j in range(len(grid))}},
        "sim": sim_median,
        "real": r,
        "verdict": {"label": label, "why": why, "alpha_t_percentile": pct_t,
                    "sharpe_diff_percentile": _pct(float(edge_te[0]), null(edge_te))},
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
            "sharpe_hist": _hist(np.nan_to_num(null(g.sharpe)), np.linspace(-6, 6, 25)),
        },
    }
