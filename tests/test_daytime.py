import numpy as np
import pandas as pd
import pytest

from analysis import daytime as dt
from analysis.daytime import DECIDE, M, Cube, Plan

S, D = 40, 260


def fake_cube(seed=0, stocks=S, days=D):
    """Four sectors, a common market factor, no edge."""
    rng = np.random.default_rng(seed)
    sector = np.arange(stocks) % 4
    e = (0.4 * rng.standard_normal((1, days, M)) + 0.5 * rng.standard_normal((4, days, M))[sector]
         + 0.7 * rng.standard_normal((stocks, days, M)))
    r = 0.004 * e
    gap = 0.006 * rng.standard_normal((stocks, days))
    start = np.log(100) + np.cumsum(gap, axis=1) + np.cumsum(r.sum(axis=2), axis=1) - r.sum(axis=2)
    close = start[:, :, None] + np.cumsum(r, axis=2)
    return Cube(tuple(f"S{i}" for i in range(stocks)), tuple(map(str, range(days))), start, close,
                close.copy(), rng.standard_normal((stocks, days, M)) * 0.3)


def plant(cube, idea, per_hour):
    """Move every later price of the day by per_hour bp times the score, each hour."""
    s, _ = dt.scores(cube)
    push = np.nan_to_num(s[idea]) * per_hour / 1e4
    extra = np.concatenate([np.zeros((*push.shape[:2], 1)), np.cumsum(push, axis=2)], axis=2)
    # later days start from where the pushed day ended, so nothing else changes
    base = np.cumsum(extra[:, :, -1], axis=1) - extra[:, :, -1]
    return Cube(cube.names, cube.days, cube.open + base, cube.close + base[:, :, None] + extra,
                cube.fill + base[:, :, None] + extra, cube.volume)


@pytest.fixture(scope="module")
def model():
    return dt.fit_market(fake_cube())


@pytest.fixture(scope="module")
def practice(model):
    return dt.Practice(model, days=250)


def test_scores_and_conditions_use_nothing_later():
    a = fake_cube()
    day, mark = 200, 2
    rng = np.random.default_rng(9)
    close, open_, fill, vol = (x.copy() for x in (a.close, a.open, a.fill, a.volume))
    close[:, day, mark + 1:] += rng.normal(0, 0.05, close[:, day, mark + 1:].shape)
    close[:, day + 1:] += rng.normal(0, 0.05, close[:, day + 1:].shape)
    open_[:, day + 1:] += rng.normal(0, 0.05, open_[:, day + 1:].shape)
    fill[:, day, mark:] += 1.0
    vol[:, day, mark + 1:] += 1.0
    b = Cube(a.names, a.days, open_, close, fill, vol)
    (sa, va), (sb, vb) = dt.scores(a), dt.scores(b)
    np.testing.assert_allclose(va[:, : day + 1], vb[:, : day + 1])
    for idea in sa:
        np.testing.assert_allclose(sa[idea][:, day, : mark + 1], sb[idea][:, day, : mark + 1],
                                   err_msg=idea)
        np.testing.assert_allclose(sa[idea][:, :day], sb[idea][:, :day], err_msg=idea)
    ca, cb = (dt.conditions(c, va, sa["gap"][:, :, mark], mark) for c in (a, b))
    for k in ca:
        np.testing.assert_allclose(ca[k][:, day], cb[k][:, day], err_msg=k)


def test_build_cube_drops_half_days_and_fills_at_the_next_open():
    days = pd.bdate_range("2026-01-05", periods=30)
    stamps = pd.DatetimeIndex([d + pd.Timedelta(f"{t}:00") for d in days for t in dt.MARKS])
    stamps = stamps[~((stamps.normalize() == days[3]) & (stamps.hour > 13))]  # a half day
    close = pd.Series(np.arange(len(stamps)) + 100.0, index=stamps)
    cube = dt.build_cube({"A": close - 0.5, "B": close - 0.5}, {"A": close, "B": close},
                         {"A": close, "B": close})
    assert cube.close.shape == (2, 29, M) and str(days[3])[:10] not in cube.days
    np.testing.assert_allclose(np.exp(cube.open[0, 0]), 99.5)
    np.testing.assert_allclose(np.exp(cube.fill[0, 0, :-1]), np.exp(cube.close[0, 0, 1:]) - 0.5)
    np.testing.assert_allclose(cube.fill[0, :, -1], cube.close[0, :, -1])
    short = dt.build_cube({"A": close, "B": close}, {"A": close, "B": close},
                          {"A": close, "B": close}, stop=10)
    assert short.days == cube.days[:10]


def test_simulated_market_keeps_volatility_and_correlation_but_no_pattern(model):
    sim = dt.simulate_market(model, 300, 1)
    real_r = np.diff(model.cube.close, axis=2).reshape(S, -1)
    sim_r = np.diff(sim.close, axis=2).reshape(S, -1)
    np.testing.assert_allclose(sim_r.std(axis=1), real_r.std(axis=1), rtol=0.15)
    np.testing.assert_allclose(np.corrcoef(sim_r), np.corrcoef(real_r), atol=0.2)
    s, sd = dt.scores(sim)
    edge = dt.learn([s[i] for i in dt.SINGLE], dt.next_moves(sim, sd, False), slice(21, 300))
    assert edge.p_value > 0.001


def test_trades_are_balanced_and_pay_costs_once():
    cube = fake_cube()
    s, sd = dt.scores(cube)
    plan = Plan("gap", 1, 0, M - 1, 0.1)
    tr = dt.trades(cube, plan, s["gap"], sd, slice(50, 60))
    assert set(tr["group"]) == set(range(50, 60))
    side = np.bincount(tr["group"], weights=tr["side"])[50:]
    np.testing.assert_array_equal(side, 0)
    i = 0
    row, day = tr["row"][i], tr["group"][i]
    move = np.exp(cube.fill[row, day, -1] - cube.fill[row, day, 0]) - 1
    assert tr["net"][i] == pytest.approx(1e4 * tr["side"][i] * move - dt.COST)


def test_breakout_never_trades_without_a_break():
    s, _ = dt.scores(fake_cube())
    x = s["breakout"][:, 100, 3]
    pos = dt.positions("breakout", s["breakout"][:, :, 3], 0.2)[:, 100]
    assert (x == 0).any() and not pos[x == 0].any()


@pytest.mark.parametrize("idea,per_hour", [("gap", 6.0), ("peers", -8.0), ("first hour", 6.0)])
def test_a_planted_edge_is_found(practice, idea, per_hour):
    res = dt.walk_forward(plant(fake_cube(3), idea, per_hour), practice, (idea,))
    g = res[idea]["grade"]
    assert g.t > 3 and g.mean > 2
    assert all(f.plan.sign == np.sign(per_hour) for f in res[idea]["fits"])
    assert res["switching"]["grade"].t > 3


def test_no_edge_gives_no_profit(model, practice):
    best = [max(dt.luck(model, practice, seed).values()) for seed in range(3)]
    assert max(best) < 4  # a dozen ideas, so the best is above the usual 1.6 now and then


def test_shortcut_matches_trading_a_planted_market(practice):
    """Practice adds a pattern's effect to a no-edge market; the long way must agree."""
    cube, s, sd = practice.worlds[0]
    coef = np.zeros((DECIDE, 1))
    coef[1:4] = 0.08
    push = coef[:, 0] * np.nan_to_num(s["gap"]) * np.nan_to_num(sd)[:, :, None]
    extra = np.concatenate([np.zeros((*push.shape[:2], 1)), np.cumsum(push, axis=2)], axis=2)
    moved = Cube(cube.names, cube.days, cube.open, cube.close, cube.fill + extra, cube.volume)
    plan = Plan("gap", 1, 1, 5, 0.1)
    days = slice(dt.VOL_DAYS + 5, None)
    gain = (dt.trades(moved, plan, s["gap"], sd, days)["net"].mean()
            - dt.trades(cube, plan, s["gap"], sd, days)["net"].mean())
    _, n, _, add = practice.table["gap"][0][1, 5, 0.1]
    assert float(add[1:5] @ coef[1:5, 0]) == pytest.approx(gain, rel=0.02)


def test_the_exam_can_be_used_once_by_either_tool(tmp_path, monkeypatch):
    import json

    import daytime_cli
    import improve_cli

    mine, other = tmp_path / "daytime.json", tmp_path / "improvement.json"
    monkeypatch.setattr(daytime_cli, "OUT", mine)
    monkeypatch.setattr(improve_cli, "OUT", other)
    mine.write_text(json.dumps({"earned_exam": False}))
    other.write_text(json.dumps({"picks": {"hourly": 0}}))
    with pytest.raises(SystemExit):  # nothing beat luck
        daytime_cli.main(["--exam", "--out", str(mine)])
    assert not daytime_cli.exam_used()
    mine.write_text(json.dumps({"earned_exam": True, "exam": {"hourly": {}}}))
    assert daytime_cli.exam_used()
    with pytest.raises(SystemExit):
        improve_cli.main(["--exam", "--out", str(other)])
    mine.write_text(json.dumps({"earned_exam": True}))
    other.write_text(json.dumps({"exam": {"hourly": {}}}))
    assert daytime_cli.exam_used()
