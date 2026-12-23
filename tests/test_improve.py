"""The refinement loop: trade accounting, statistics, and that it finds edges only where planted."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

import improve_cli
from analysis.improve import (CONDITIONS, HOURLY_SPEC, Panel, Rule, aligned, cluster_ols,
                              find_trades, forecast_test, grade_trades, learn, needed_trades, period,
                              propose_gate, real_panels, refine_on_history, refine_rule, simulate)
from simulation import BAR_MINUTES, HistoryModel, VolumeModel, relative_volume

SPEC = HOURLY_SPEC


def _model(signal):
    e = np.random.default_rng(0).standard_t(6, 5000)
    s = np.array(signal, float)
    return HistoryModel(0.0, 0.3, np.ones(SPEC.day_bars), 0.05, 0.9, (e - e.mean()) / e.std(), s, s,
                        s, 0.0, 1.0, SPEC.windows)


NONE, REVERTS = [0.0] * 6, [-0.15, 0, 0, 0, 0, 0]


def test_needed_trades():
    # (1.645 + 0.842)^2 * (50 / 2)^2
    assert needed_trades(50, 2) == pytest.approx(3865, abs=2)
    assert needed_trades(50, 2, deff=3) == pytest.approx(3 * 3865, abs=5)


def test_cluster_ols_matches_statsmodels():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(40), 25)
    X = np.column_stack([np.ones(1000), rng.normal(size=1000)])
    y = 0.3 * X[:, 1] + rng.normal(size=40)[g] + rng.normal(size=1000)
    b, V = cluster_ols(X, y, g)
    ref = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": g, "use_correction": False})
    np.testing.assert_allclose(b, ref.params)
    np.testing.assert_allclose(V, ref.cov_params() * 40 / 39)
    assert grade_trades(y, g).deff > 5  # trades that move together count for less


def test_trades_fill_after_the_signal_and_close_the_same_day():
    p = simulate([_model(NONE)], SPEC, (0,), 20)
    fill = p.fill + 0.001 * np.arange(p.fill.shape[1])  # fills differ from closes
    tr = find_trades(Panel(p.price, fill, p.slots, p.new_day, p.group),
                     Rule("reversion", 1, 1.0, 3), SPEC, cost=2.0)
    r, b, s = tr["row"], tr["buy"], tr["sell"]
    assert len(b) > 100 and np.all(s > b)
    assert np.array_equal(b // SPEC.day_bars, s // SPEC.day_bars)
    np.testing.assert_allclose(tr["net"], 1e4 * (np.exp(fill[r, s] - fill[r, b]) - 1) - 2.0)


def test_trades_ignore_the_future():
    p = simulate([_model(NONE)], SPEC, (1,), 20)
    rule = Rule("breakout", 2, 1.0, 2, (("vol_ratio", ">", 0.8), ("day_move", ">", 0.0)))
    P = p.price.copy()
    P[:, 500:] *= np.exp(np.random.default_rng(0).normal(0, 0.05, P[:, 500:].shape))
    a = find_trades(p, rule, SPEC, 0.0)
    b = find_trades(Panel(P, p.fill, p.slots, p.new_day, p.group), rule, SPEC, 0.0)
    ka, kb = a["buy"] < 500, b["buy"] < 500
    assert ka.sum() > 50
    assert np.array_equal(a["buy"][ka], b["buy"][kb]) and np.array_equal(a["row"][ka], b["row"][kb])


def test_loop_approves_a_planted_edge_and_nothing_else():
    good = refine_rule([_model(REVERTS)], "reversion", SPEC, cost=2.0)
    assert good["approved"] and good["enough"] and good["sim"].mean > 2
    assert not refine_rule([_model(REVERTS)], "breakout", SPEC, cost=2.0)["approved"]
    assert not refine_rule([_model(NONE)], "reversion", SPEC, cost=2.0)["approved"]


def test_residuals_suggest_a_filter_only_when_they_hold_one():
    rng = np.random.default_rng(3)
    X, g = rng.normal(size=(4000, len(CONDITIONS))), np.arange(4000) // 4
    noise = rng.normal(0, 50, 4000)
    gate, info = propose_gate({"X": X, "net": noise + 15 * X[:, 2], "group": g})
    assert gate[0] == CONDITIONS[2] and gate[1] == ">" and info["f_pvalue"] < 1e-6
    found = [propose_gate({"X": X, "net": rng.normal(0, 50, 4000), "group": g})[0] is not None
             for _ in range(40)]
    assert np.mean(found) < 0.2


def _market(signal, n=12):
    """Real-looking frames: hourly closes and opens for a few stocks sharing a market."""
    p = simulate([_model(signal)], SPEC, (5,), n)
    mkt = simulate([_model(NONE)], SPEC, (6,), 1).price[0] / 100
    days = pd.bdate_range("2025-01-02", periods=SPEC.sim_days)
    idx = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days
                            for h in (10.5, 11.5, 12.5, 13.5, 14.5, 15.5, 16)])
    C = {f"S{i}": pd.Series(x * mkt, index=idx) for i, x in enumerate(p.price)}
    O = {k: s.shift(1).bfill() * 1.0001 for k, s in C.items()}
    return C, O


def test_fills_are_the_next_open_and_the_hedge_removes_the_market():
    C, O = _market(NONE)
    c, f, slots, new_day = aligned(C, O, SPEC)
    assert f.iloc[0, 0] == O["S0"].iloc[1]
    assert f.iloc[6, 0] == c.iloc[6, 0]  # last bar of the day: its own close
    p = real_panels(c, f, slots, new_day, np.ones(len(c), bool))
    tr = find_trades(p["raw"], Rule("reversion", 1, 1.0, 2), SPEC, 2.0)
    assert np.std(tr["excess"]) < np.std(tr["net"])
    half = 7 * 60
    late = find_trades(period(p["raw"], half, len(c)), Rule("reversion", 1, 1.0, 2), SPEC, 2.0)
    assert late["buy"].min() >= half and len(late["buy"]) == np.sum(tr["buy"] >= half)


def test_forecast_finds_a_planted_pattern_and_not_noise():
    out = {}
    for name, signal in (("yes", REVERTS), ("no", NONE)):
        c, f, slots, new_day = aligned(*_market(signal, 40), SPEC)
        p = real_panels(c, f, slots, new_day, np.ones(len(c), bool))["relative"]
        market = np.log(c).diff().mean(axis=1).fillna(0).to_numpy() * ~new_day
        out[name] = forecast_test(p, market, SPEC, 4.0, 1, 7 * 65, len(c))
    assert out["yes"]["positive"]["t"] > 4 and out["yes"]["beats_cost"]["gross"] > 4
    assert abs(out["no"]["positive"]["t"]) < 3


def test_learning_and_refining_on_real_prices_find_a_planted_pattern():
    c, f, slots, new_day = aligned(*_market(REVERTS, 40), SPEC)
    p = real_panels(c, f, slots, new_day, np.ones(len(c), bool))["relative"]
    pat = learn(p.price, slots, new_day, SPEC)
    assert pat.coef[0] == pytest.approx(-0.15, abs=0.05) and pat.p_value < 1e-4
    rule, log = refine_on_history(p, "reversion", SPEC, 0.0)
    assert log[0]["step"] == "tune" and log[0]["mean"] > 0


@pytest.mark.skipif(BAR_MINUTES != 5, reason="the tool itself runs on 5-minute bars only")
def test_exam_can_only_be_taken_once(tmp_path, capsys):
    out = tmp_path / "r.json"
    with pytest.raises(SystemExit):
        improve_cli.main(["--exam", "--out", str(out)])
    out.write_text(json.dumps({"picks": {}}))
    with pytest.raises(SystemExit):
        improve_cli.main(["--exam", "--out", str(out)])
    assert "nothing to test" in capsys.readouterr().err
    out.write_text(json.dumps({"exam": {}, "picks": {"hourly": 0}}))
    with pytest.raises(SystemExit):
        improve_cli.main(["--exam", "--out", str(out)])
    assert "already used" in capsys.readouterr().err


# ---- volume -------------------------------------------------------------------------
def _volume_model(signal):
    m = _model(NONE)
    u = np.random.default_rng(1).normal(0, 0.4, 5000)
    s = np.array(signal, float)
    return replace(m, signal=s, signal_raw=s, volume=VolumeModel(-0.16, 0.5, 0.2, u))


HEAVY_REVERTS = [0.0] * 6 + [-0.2, 0, 0]  # moves reverse only when trading was heavy


def test_relative_volume_uses_only_the_past():
    slots = np.tile(np.arange(7), 30)
    v = np.random.default_rng(0).lognormal(size=210) * (1 + slots)
    v[100] = 0
    a = relative_volume(v, slots)
    assert np.isnan(a[:35]).all() and np.isfinite(a[35:]).all() and a[100] == 0
    w = v.copy()
    w[150:] *= 50
    np.testing.assert_array_equal(a[:150], relative_volume(w, slots)[:150])
    assert a[160] < relative_volume(w, slots)[160]


def test_volume_pattern_is_learned_and_used():
    p = simulate([_volume_model(HEAVY_REVERTS)], SPEC, (7,), 40)
    pat = learn(p.price, p.slots, p.new_day, SPEC, p.volume)
    assert pat.coef[6] == pytest.approx(-0.2, abs=0.05) and pat.p_value < 1e-4
    vol = pat.models[0].volume
    assert vol.persist == pytest.approx(0.5, abs=0.07) and vol.react == pytest.approx(0.2, abs=0.05)
    r = refine_rule([_volume_model(HEAVY_REVERTS)], "reversion", SPEC, cost=2.0)
    assert r["approved"] and ("volume", ">") in [g[:2] for g in r["rule"].gates]
    assert "usual volume" in r["rule"].text(SPEC)
    assert not refine_rule([_volume_model([0.0] * 9)], "reversion", SPEC, cost=2.0)["approved"]


def test_volume_rules_ignore_the_future():
    p = simulate([_volume_model(HEAVY_REVERTS)], SPEC, (8,), 20)
    V = p.volume.copy()
    V[:, 500:] += 2
    rule = Rule("reversion", 2, 1.0, 2, (("volume", ">", 0.1),))
    a, b = find_trades(p, rule, SPEC, 0.0), find_trades(replace(p, volume=V), rule, SPEC, 0.0)
    assert np.array_equal(a["buy"][a["buy"] < 500], b["buy"][b["buy"] < 500])
    assert len(b["buy"]) > len(a["buy"])
