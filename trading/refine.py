"""Refine a short-timeframe rule on simulated paths shaped by the stock's history.

Tuning directly on ~40 days of real prices picks whichever setting got lucky on that one
history. Here the history is used once, to fit simulation.HistoryModel (time-of-day
volatility, volatility clustering, fat tails and any short-term pattern that stands out from
noise). The settings are then compared on ~150,000 simulated (half that with 10-minute bars) bars from that model, and the
winner's expected profit is measured on another ~150,000 it was not picked on.

What this can and cannot do: the paths contain only the predictability the model found in the
history. If it found none (signal shrunk to zero), every setting loses its trading costs and
the honest answer is not to trade, which is what `trade` reports. Simulation cannot create an
edge the data does not have.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simulation import BARS_PER_DAY, BARS_PER_YEAR, HistoryModel, bars_for, simulate_history

from .backtest import returns_from_positions
from .strategies import (STRATEGIES, Sessions, entry_signal, hold_after, last_signal,
                         move_score)
from .tune import param_grid

# GUESS: look back 15 to 60 minutes, hold 15 minutes to 2 hours. With
# 10-minute bars, 15 minutes becomes 20.
REFINE_GRID = param_grid(lookback=[bars_for(m) for m in (15, 30, 60)],
                         entry=[1.0, 1.5, 2.0, 2.5],
                         hold=[bars_for(m) for m in (15, 30, 60, 120)])
N_PATHS, N_DAYS = 200, 11  # GUESS: day 1 only warms up the volatility window
MIN_T = 2.0                # GUESS: simulated profit must be this many standard errors above 0


@dataclass(frozen=True)
class Refined:
    strategy: str
    best: int               # index into the grid
    params: dict
    sim_sharpe: np.ndarray  # (m,) annualized Sharpe after costs, per setting
    sim_net_bps: float      # chosen setting: mean profit per round trip after costs, in bp (fresh paths)
    sim_t: float            # chosen setting: t statistic of that profit
    trade: bool             # False: no setting is expected to beat its costs, stand aside


def refinement_paths(model: HistoryModel, n_paths: int = N_PATHS, n_days: int = N_DAYS,
                     seed=0) -> tuple[np.ndarray, Sessions]:
    """Simulated paths with the history's signal and no drift.

    Drift is set to 0 because it cannot be estimated from a few months, and a positive guess
    would make every long rule look good just for being invested.
    """
    slot = np.tile(np.arange(BARS_PER_DAY), n_days)
    first = np.repeat(np.arange(n_days) * BARS_PER_DAY, BARS_PER_DAY)
    P = simulate_history(model, 100.0, slot, slot == 0, n_paths, seed=seed, signal=True, mu=0.0)
    return P, Sessions(first, slot >= BARS_PER_DAY - 2)


def _positions(paths, sessions, strategy, grid):
    """(j, positions) for every grid setting, the same as STRATEGIES[strategy](paths, ...)
    but without redoing the parts that settings share."""
    for lookback in sorted({g["lookback"] for g in grid}):
        score = move_score(paths, lookback)
        for entry in sorted({g["entry"] for g in grid if g["lookback"] == lookback}):
            last = last_signal(entry_signal(score, strategy, entry), sessions)
            for j, g in enumerate(grid):
                if g["lookback"] == lookback and g["entry"] == entry:
                    yield j, hold_after(last, g["hold"], sessions)


def _net(paths, pos, cost_bps):
    return returns_from_positions(paths, pos, cost_bps)[:, BARS_PER_DAY:]


def refine(model: HistoryModel, strategy: str, cost_bps: float = 1.0, grid=None,
           seed: int = 0, paths=None) -> Refined:
    """Pick the setting with the best after-cost Sharpe on simulated paths, then measure its
    profit on a second, fresh set, so the winner is not judged on the luck that picked it.

    paths: optional ((select paths), (check paths)) from refinement_paths(), to share them
    between strategies.
    """
    grid = REFINE_GRID if grid is None else grid
    (sel, sess), (chk, _) = paths or both_sets(model, seed)
    sh = np.zeros(len(grid))
    for j, pos in _positions(sel, sess, strategy, grid):
        r = _net(sel, pos, cost_bps)
        sd = r.std()
        sh[j] = r.mean() / sd * np.sqrt(BARS_PER_YEAR) if sd > 0 else 0.0
    best = int(np.argmax(sh))
    pos = STRATEGIES[strategy](chk, sessions=sess, **grid[best])
    r = _net(chk, pos, cost_bps)
    by_path = r.sum(axis=1)  # paths are independent, bars inside a trade are not
    se = by_path.std(ddof=1) / np.sqrt(len(by_path))
    t = float(by_path.mean() / se) if se > 0 else 0.0
    trips = (np.diff(pos[:, BARS_PER_DAY - 1:], axis=1) > 0).sum()
    return Refined(strategy, best, dict(grid[best]), sh, float(1e4 * r.sum() / max(trips, 1)),
                   t, bool(np.any(model.signal != 0) and t > MIN_T))


def both_sets(model: HistoryModel, seed: int = 0):
    return refinement_paths(model, seed=[seed, 11]), refinement_paths(model, seed=[seed, 12])
