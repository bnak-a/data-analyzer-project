"""Backtest strategies on simulated GBM paths and test for alpha with QR regression.

Steps are 5-minute bars (78 a day), or 10-minute with --bar-minutes 10. Strategy windows are in bars.

    python backtest_cli.py                                   # defaults: 500 paths, 6 months
    python backtest_cli.py --mu 0.07 --sigma 0.2 --days 252 --paths 200 --cost-bps 1
    python backtest_cli.py --fast 78 --slow 390 --lookback 390 --timing
"""

from bar_size import add_bar_option, choose_bar_size

choose_bar_size()  # must run before the project imports below

import argparse

import numpy as np

from simulation import BAR_MINUTES, BARS_PER_DAY, DT, simulate_gbm
from trading import (INTRADAY, STRATEGIES, Sessions, alpha_regression, market_returns, performance,
                     strategy_returns)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--s0", type=float, default=100.0)
    ap.add_argument("--mu", type=float, default=0.07, help="annual drift")
    ap.add_argument("--sigma", type=float, default=0.20, help="annual volatility")
    ap.add_argument("--days", type=int, default=126, help="trading days to simulate")
    ap.add_argument("--paths", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cost-bps", type=float, default=0.0, help="cost per unit turnover")
    ap.add_argument("--fast", type=int, default=BARS_PER_DAY, help="fast SMA, in bars")
    ap.add_argument("--slow", type=int, default=5 * BARS_PER_DAY, help="slow SMA, in bars")
    ap.add_argument("--lookback", type=int, default=5 * BARS_PER_DAY, help="momentum, in bars")
    ap.add_argument("--timing", action="store_true", help="add Treynor-Mazuy r_mkt^2 term")
    add_bar_option(ap)
    a = ap.parse_args(argv)
    if a.bar_minutes != BAR_MINUTES:
        ap.error("--bar-minutes must be given on the command line")

    P = simulate_gbm(a.s0, a.mu, a.sigma, n_steps=a.days * BARS_PER_DAY,
                     n_paths=a.paths, dt=DT, seed=a.seed)
    rm = market_returns(P)
    params = {"buy_and_hold": {}, "ma_crossover": {"fast": a.fast, "slow": a.slow},
              "momentum": {"lookback": a.lookback}}
    n = P.shape[1]
    first = np.arange(n) // BARS_PER_DAY * BARS_PER_DAY
    days = Sessions(first, np.arange(n) - first >= BARS_PER_DAY - 2)
    params.update({name: {"sessions": days} for name in INTRADAY})

    print(f"GBM mu={a.mu} sigma={a.sigma}, {a.paths} paths x {a.days} days ({P.shape[1] - 1} {BAR_MINUTES}-minute bars), "
          f"cost {a.cost_bps} bps. Values are medians across paths.\n")
    hdr = (f"{'strategy':<14}{'ann ret':>9}{'ann vol':>9}{'Sharpe':>8}{'max DD':>8}{'expos':>7}"
           f"{'alpha/yr':>10}{'alpha t':>9}{'beta':>7}{'%t>1.96':>9}{'%t<-1.96':>9}")
    print(hdr + "\n" + "-" * len(hdr))
    for name in STRATEGIES:
        pos = STRATEGIES[name](P, **params[name])
        rs = strategy_returns(P, name, a.cost_bps, **params[name])
        perf = performance(rs, pos).table()
        al = alpha_regression(rs, rm, timing=a.timing)
        s = al.summary()
        t_med = np.nanmedian(al.alpha_t) if np.isfinite(al.alpha_t).any() else np.nan
        print(f"{name:<14}{perf['annual_return'][0]:>9.2%}{perf['annual_vol'][0]:>9.2%}"
              f"{perf['sharpe'][0]:>8.2f}{perf['max_drawdown'][0]:>8.2%}"
              f"{perf['exposure'][0]:>7.0%}{s['alpha_annual_median']:>10.2%}{t_med:>9.2f}"
              f"{s['beta_mean']:>7.2f}{s['share_alpha_t_gt']:>9.1%}{s['share_alpha_t_lt']:>9.1%}")
    print("\nOn GBM, returns are unpredictable, so expect alpha near 0 and each tail share near "
          "2.5%.\nBuy and hold fits the market exactly (no t-stat) unless costs are charged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
