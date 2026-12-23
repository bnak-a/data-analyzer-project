"""Tune MA-crossover windows and momentum lookback on GBM paths, score on fresh paths.

Prices are 5-minute bars by default (78 per trading day), so every window below is in bars.

Run from the project folder:  python -m trading.tune_demo

Settings marked [guess] are placeholders to revisit.
"""

from functools import partial

from simulation import BAR_MINUTES, BARS_PER_DAY, DT, bars_for, simulate_gbm
from trading.backtest import strategy_returns
from trading.tune import param_grid, tune

S0 = 100.0
MU, SIGMA = 0.08, 0.20      # [guess] annual drift and volatility, roughly a broad stock index
DAYS = 126                  # [guess] six months of trading days per path
N_PATHS = 500               # per set
COST_BPS = 5.0              # [guess] cost per unit of turnover
D = BARS_PER_DAY            # 78 five-minute bars = 1 trading day
TRAIN_SEED, TEST_SEED = 1, 2


def main() -> None:
    n_steps = DAYS * D
    train = simulate_gbm(S0, MU, SIGMA, n_steps, N_PATHS, dt=DT, seed=TRAIN_SEED)
    test = simulate_gbm(S0, MU, SIGMA, n_steps, N_PATHS, dt=DT, seed=TEST_SEED)

    runs = {
        "MA crossover": (
            "ma_crossover",
            # [guess] from ~1 hour up to 20 days
            param_grid(fast=[bars_for(60), bars_for(130), D, 2 * D, 5 * D], slow=[D, 2 * D, 5 * D, 10 * D, 20 * D],
                       constraint=lambda fast, slow: fast < slow),
        ),
        "Momentum": ("momentum", param_grid(lookback=[6, 13, D, 2 * D, 5 * D, 10 * D, 20 * D, 40 * D])),
    }
    print(f"GBM mu={MU:.0%} sigma={SIGMA:.0%}, {DAYS} days of {BAR_MINUTES}-minute bars, "
          f"{N_PATHS} train + {N_PATHS} test paths, cost {COST_BPS:g} bps\n")
    for title, (name, grid) in runs.items():
        strat = partial(strategy_returns, strategy=name, cost_bps=COST_BPS)
        res = tune(strat, grid, train, test)
        print(f"== {title} ==")
        print(res.summary())
        print()


if __name__ == "__main__":
    main()
