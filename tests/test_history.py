"""History-shaped GBM, the intraday rules and their refinement on simulated paths."""

import numpy as np
import pandas as pd
import pytest

from analysis import demo_prices
from simulation import (BARS_PER_DAY, HistoryModel, bar_slots, fit_history_model, realism_stats,
                        simulate_history)
from trading import (REFINE_GRID, STRATEGIES, alpha_regression, breakout, market_returns, refine,
                     returns_from_positions, reversion, sessions_from_index)
from trading.refine import _positions, refinement_paths

DAYS = 60
SLOT = np.tile(np.arange(BARS_PER_DAY), DAYS)
SEASON = 1 + 0.8 * np.linspace(-1, 1, BARS_PER_DAY) ** 2
SEASON = SEASON / np.sqrt(np.mean(SEASON**2))


def _model(signal=(0.0, 0.0, 0.0)):
    e = np.random.default_rng(0).standard_t(5, 5000)
    e = (e - e.mean()) / e.std()
    s = np.array(signal)
    return HistoryModel(0.0, 0.3, SEASON, 0.08, 0.9, e, s, s, s, 0.0, 1.0)


@pytest.fixture(scope="module")
def paths():
    return simulate_history(_model(), 100.0, SLOT, SLOT == 0, 200, seed=1)


def test_fit_recovers_the_model(paths):
    fits = [fit_history_model(p, SLOT, SLOT == 0) for p in paths[:20]]
    assert np.mean([f.sigma for f in fits]) == pytest.approx(0.3, rel=0.06)
    assert np.mean([f.a for f in fits]) == pytest.approx(0.08, abs=0.02)
    assert np.mean([f.b for f in fits]) == pytest.approx(0.90, abs=0.04)
    season = np.mean([f.season for f in fits], axis=0)
    assert season[1] > 1.3 * season[BARS_PER_DAY // 2]


def test_no_signal_is_mostly_shrunk_away_and_real_signal_is_kept(paths):
    null = [fit_history_model(p, SLOT, SLOT == 0) for p in paths[:40]]
    assert np.mean([f.signal_p < 0.05 for f in null]) < 0.2
    assert np.median([f.shrink for f in null]) < 0.3
    P = simulate_history(_model((-0.15, 0, 0)), 100.0, SLOT, SLOT == 0, 5, seed=2, signal=True)
    for p in P:
        f = fit_history_model(p, SLOT, SLOT == 0)
        assert f.signal[0] == pytest.approx(-0.15, abs=0.06) and f.shrink > 0.8


def test_paths_have_clustering_and_fat_tails_but_no_predictability(paths):
    s = realism_stats(paths, SLOT == 0)
    assert s["kurtosis"] > 4 and s["abs_ac"] > 0.03
    r = np.diff(np.log(paths), axis=1)
    assert abs(np.mean(r[:, 1:] * r[:, :-1]) / np.mean(r * r)) < 0.01
    assert np.all(r[:, (SLOT == 0)[1:]] == 0)  # no overnight moves


def test_intraday_rules_have_no_alpha_on_no_edge_paths(paths):
    s = sessions_from_index(demo_prices("SIM-GBM", DAYS).index)
    for rule in (reversion, breakout):
        pos = rule(paths, 6, 1.5, 6, sessions=s)
        t = alpha_regression(returns_from_positions(paths, pos), market_returns(paths)).alpha_t
        assert abs(np.mean(t)) < 0.25 and np.mean(np.abs(t) > 1.96) < 0.12


@pytest.mark.parametrize("rule", [reversion, breakout])
def test_intraday_rules_ignore_the_future(paths, rule):
    s = sessions_from_index(demo_prices("SIM-GBM", DAYS).index)
    P, t = paths[:5].copy(), 400
    base = rule(P, 6, 1.5, 6, sessions=s)
    P[:, t + 1:] *= 3.0
    assert base.any()
    assert np.array_equal(base[:, : t + 1], rule(P, 6, 1.5, 6, sessions=s)[:, : t + 1])


def test_intraday_rules_end_every_day_in_cash(paths):
    s = sessions_from_index(demo_prices("SIM-GBM", DAYS).index)
    pos = breakout(paths, 3, 1.0, 24, sessions=s)
    assert not pos[:, SLOT >= BARS_PER_DAY - 2].any()
    # a day still in progress is judged by the clock, not by its latest bar
    idx = demo_prices("SIM-GBM", 3).index[:-20]
    assert sessions_from_index(idx).flat[-1]
    assert not sessions_from_index(idx, today_close=pd.Timedelta(hours=16)).flat[-1]


def test_hold_by_hand():
    P = np.full((1, 100), 100.0) * np.exp(1e-4 * (np.arange(100) % 2))
    P[0, 90:] *= 0.98  # one sharp drop at bar 90
    pos = reversion(P, lookback=1, entry=5, hold=4)[0]
    assert np.flatnonzero(pos).tolist() == [90, 91, 92, 93]


def test_bar_slots_on_a_half_day():
    idx = demo_prices("SIM-GBM", 2).index
    half = BARS_PER_DAY // 2
    idx = idx[:half].append(idx[BARS_PER_DAY:])
    slot, new_day = bar_slots(idx)
    assert slot[half - 1] == half - 1 and slot[half] == 0
    assert np.flatnonzero(new_day).tolist() == [0, half]


def test_refine_shortcut_matches_the_strategies():
    P, s = refinement_paths(_model(), n_paths=5)
    for name in ("reversion", "breakout"):
        for j, pos in _positions(P, s, name, REFINE_GRID):
            assert np.array_equal(pos, STRATEGIES[name](P, sessions=s, **REFINE_GRID[j]))


def test_refine_trades_a_planted_edge_and_refuses_without_one():
    edge = refine(_model((-0.15, 0, 0)), "reversion", cost_bps=1)
    assert edge.trade and edge.sim_net_bps > 0
    assert not refine(_model((-0.15, 0, 0)), "breakout", cost_bps=1).trade
    assert not refine(_model(), "reversion", cost_bps=1).trade
