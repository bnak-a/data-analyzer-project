"""Tune strategy parameters on one set of simulated price paths, score them on another.

Same idea as regression/optimize.py (exhaustive grid search, so no local optima and the
whole response surface is kept), but the thing being maximized is a strategy's average
risk-adjusted return across many GBM paths instead of a fitted profit curve.

Why two sets of paths:
  Picking the best of many parameter settings on the same paths you report on is
  biased upward: the winner is partly the setting that got luckiest on those paths.
  So the grid is searched on `train` paths only, and the chosen setting is then scored
  on `test` paths it has never seen. The gap between the two is the overfitting.

Every grid point is run on the same train paths (common random numbers), so differences
between settings come from the settings, not from different noise.

This module is deliberately independent of how prices are simulated or how a strategy
is backtested. It only needs:
  strategy(prices, **params) -> per-step returns, shape (n_paths, T - 1)
  prices                      -> array of shape (n_paths, T)
With trading.backtest that is, for example:
  functools.partial(strategy_returns, strategy="ma_crossover", cost_bps=5)
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from simulation import BARS_PER_YEAR

from . import backtest as _bt

Strategy = Callable[..., np.ndarray]
Metric = Callable[[np.ndarray], np.ndarray]



# ---- metrics ------------------------------------------------------------------------

def sharpe(returns: np.ndarray, periods: int = BARS_PER_YEAR) -> np.ndarray:
    """Annualized Sharpe per path, from trading.backtest, with never-invested paths as 0.

    Returns are per 10-minute bar by default, so annualized with BARS_PER_YEAR.

    backtest.sharpe gives NaN when a path has zero volatility (the strategy stayed flat).
    Scoring that as 0 rather than dropping it keeps "sat out the whole time" counted as
    no gain, instead of silently averaging over only the paths where the strategy traded.
    """
    return np.nan_to_num(_bt.sharpe(returns, periods=periods), nan=0.0)


def buy_and_hold(prices: np.ndarray) -> np.ndarray:
    """Per-step returns of holding the asset the whole time (the default benchmark)."""
    return _bt.strategy_returns(prices, "buy_and_hold")


# ---- grid ---------------------------------------------------------------------------

def param_grid(
    constraint: Callable[..., bool] | None = None, **axes: Sequence
) -> list[dict]:
    """Every combination of the given parameter values, minus those failing `constraint`.

    param_grid(fast=[5, 10, 20], slow=[50, 100], constraint=lambda fast, slow: fast < slow)
    """
    if not axes:
        raise ValueError("need at least one parameter to tune")
    names = list(axes)
    grid = [dict(zip(names, combo)) for combo in itertools.product(*axes.values())]
    if constraint is not None:
        grid = [g for g in grid if constraint(**g)]
    if not grid:
        raise ValueError("the constraint removed every grid point")
    return grid


# ---- result -------------------------------------------------------------------------

@dataclass(frozen=True)
class TuneResult:
    grid: list[dict]               # (m,) parameter settings tried
    train_mean: np.ndarray         # (m,) mean metric over train paths, per setting
    train_se: np.ndarray           # (m,) its standard error
    test_mean: np.ndarray          # (m,) same on test paths (diagnostic only, never used to choose)
    best: int                      # index of the setting chosen on train
    test_scores: np.ndarray        # (n_test,) chosen setting's metric on each test path
    bench_scores: np.ndarray       # (n_test,) benchmark's metric on each test path
    bench_train: float             # benchmark's mean metric on train paths
    rank_corr: float               # Spearman corr of train_mean vs test_mean across the grid
    metric_name: str

    @property
    def best_params(self) -> dict:
        return self.grid[self.best]

    @property
    def test_mean_best(self) -> float:
        return float(self.test_scores.mean())

    @property
    def test_se_best(self) -> float:
        return float(self.test_scores.std(ddof=1) / np.sqrt(len(self.test_scores)))

    @property
    def edge_train(self) -> float:
        """Chosen setting minus benchmark, on train paths."""
        return float(self.train_mean[self.best] - self.bench_train)

    @property
    def edge_test(self) -> float:
        """Chosen setting minus benchmark, on test paths."""
        return float(self.test_mean_best - self.bench_scores.mean())

    @property
    def overfit_gap(self) -> float:
        """How much the chosen setting's edge over the benchmark shrank from train to test.

        Measured on the edge, not the raw score, so luck shared by every strategy on a set
        (e.g. the test paths happening to trend up more) cancels out.
        """
        return self.edge_train - self.edge_test

    @property
    def p_beats_bench(self) -> float:
        """Share of test paths where the chosen setting beat the benchmark."""
        return float(np.mean(self.test_scores > self.bench_scores))

    def top(self, k: int = 5) -> list[tuple[dict, float, float]]:
        order = np.argsort(self.train_mean)[::-1][:k]
        return [(self.grid[i], float(self.train_mean[i]), float(self.test_mean[i])) for i in order]

    def summary(self, k: int = 5) -> str:
        fmt = lambda d: ", ".join(f"{n}={v}" for n, v in d.items())
        diff = self.test_scores - self.bench_scores
        diff_se = diff.std(ddof=1) / np.sqrt(len(diff))
        lines = [
            f"chosen on train: {fmt(self.best_params)}   (searched {len(self.grid)} settings)",
            "",
            f"{'':<28}{self.metric_name:>10}  {'± 1 SE':>8}",
            f"{'train (in-sample)':<28}{self.train_mean[self.best]:>10.3f}  "
            f"{self.train_se[self.best]:>8.3f}",
            f"{'test (fresh paths)':<28}{self.test_mean_best:>10.3f}  {self.test_se_best:>8.3f}",
            f"{'benchmark on test':<28}{self.bench_scores.mean():>10.3f}  "
            f"{self.bench_scores.std(ddof=1) / np.sqrt(len(self.bench_scores)):>8.3f}",
            f"{'benchmark on train':<28}{self.bench_train:>10.3f}",
            "",
            f"edge over benchmark, train:   {self.edge_train:+.3f}",
            f"edge over benchmark, test:    {diff.mean():+.3f}  (± {diff_se:.3f}), "
            f"wins on {100 * self.p_beats_bench:.0f}% of {len(diff)} paths",
            f"overfit gap (edge shrinkage): {self.overfit_gap:+.3f}",
            f"rank corr train vs test:      {self.rank_corr:+.2f}  "
            "(near 0 means the train ranking is mostly noise)",
            "",
            f"top {k} on train:",
        ]
        for params, tr, te in self.top(k):
            lines.append(f"  {fmt(params):<30} train {tr:+.3f}   test {te:+.3f}")
        return "\n".join(lines)


# ---- tuning -------------------------------------------------------------------------

def _scores(strategy: Strategy, params: Mapping, prices: np.ndarray, metric: Metric) -> np.ndarray:
    r = np.asarray(strategy(prices, **params), dtype=float)
    if r.shape != (prices.shape[0], prices.shape[1] - 1):
        raise ValueError(
            f"strategy returned shape {r.shape}, expected {(prices.shape[0], prices.shape[1] - 1)}"
        )
    return metric(r)


def tune(
    strategy: Strategy,
    grid: Sequence[Mapping],
    train: np.ndarray,
    test: np.ndarray,
    metric: Metric = sharpe,
    benchmark: Callable[[np.ndarray], np.ndarray] = buy_and_hold,
    metric_name: str = "Sharpe",
) -> TuneResult:
    """Pick the setting with the best mean `metric` on `train`, then score it on `test`.

    train, test   price paths, (n_paths, T). Must be independent draws.
    """
    train = np.asarray(train, dtype=float)
    test = np.asarray(test, dtype=float)
    if train.ndim != 2 or test.ndim != 2:
        raise ValueError("train and test must be 2-D arrays of shape (n_paths, T)")
    if train.shape[0] < 2 or test.shape[0] < 2:
        raise ValueError("need at least 2 paths in each set")
    if train.shape == test.shape and np.array_equal(train, test):
        raise ValueError("train and test are the same paths; draw test with a different seed")

    grid = [dict(g) for g in grid]
    tr = np.array([_scores(strategy, g, train, metric) for g in grid])  # (m, n_train)
    te = np.array([_scores(strategy, g, test, metric) for g in grid])   # (m, n_test)
    train_mean = tr.mean(axis=1)
    best = int(np.argmax(train_mean))
    rho = spearmanr(train_mean, te.mean(axis=1)).statistic if len(grid) > 2 else np.nan

    return TuneResult(
        grid=grid,
        train_mean=train_mean,
        train_se=tr.std(axis=1, ddof=1) / np.sqrt(tr.shape[1]),
        test_mean=te.mean(axis=1),
        best=best,
        test_scores=te[best],
        bench_scores=metric(benchmark(test)),
        bench_train=float(metric(benchmark(train)).mean()),
        rank_corr=float(rho),
        metric_name=metric_name,
    )
