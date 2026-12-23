"""Calibrating the simulator from timestamped stock prices (no network needed)."""

import numpy as np
import pandas as pd
import pytest

from simulation import BARS_PER_DAY, calibrate, load_prices_csv, simulate_gbm, to_bars

MU, SIGMA, DAYS = 0.1, 0.3, 120


def _fake_stock(gap_sigma=0.0, seed=0):
    """5-minute closes for DAYS sessions (9:35-16:00), GBM within a day, an optional
    random overnight jump between days."""
    rng = np.random.default_rng(seed)
    p5 = simulate_gbm(100.0, MU, SIGMA, n_steps=DAYS * BARS_PER_DAY, n_paths=1,
                      dt=1 / (252 * 78), seed=seed)[0, 1:].reshape(DAYS, 78)
    jumps = np.exp(np.cumsum(rng.normal(0, gap_sigma, DAYS)))
    p5 = p5 * jumps[:, None]
    days = pd.bdate_range("2026-01-05", periods=DAYS)
    times = [d + pd.Timedelta(hours=9, minutes=35) + pd.Timedelta(minutes=5 * i)
             for d in days for i in range(78)]
    return pd.Series(p5.ravel(), index=pd.DatetimeIndex(times), name="Close")


def test_to_bars_gives_78_five_minute_bars_a_day():
    bars = to_bars(_fake_stock())
    counts = bars.groupby(bars.index.normalize()).size()
    assert (counts == BARS_PER_DAY).all()
    assert (bars.index.minute % 5 == 0).all()


def test_calibrate_recovers_sigma():
    est = calibrate(to_bars(_fake_stock()))
    assert abs(est.sigma - SIGMA) < 4 * est.sigma_se
    assert est.n_returns == DAYS * (BARS_PER_DAY - 1)


def test_overnight_gaps_dropped_by_default():
    s = to_bars(_fake_stock(gap_sigma=0.05, seed=1))
    clean = calibrate(s)
    raw = calibrate(s, drop_overnight=False)
    assert abs(clean.sigma - SIGMA) < 4 * clean.sigma_se
    assert raw.sigma > clean.sigma * 1.2  # gaps would inflate sigma


def test_csv_round_trip(tmp_path):
    s = _fake_stock()
    path = tmp_path / "prices.csv"
    s.rename_axis("Datetime").to_frame().to_csv(path)
    back = load_prices_csv(path)
    np.testing.assert_allclose(back.to_numpy(), s.to_numpy())
    assert (back.index == s.index).all()


def test_fetch_prices_parses_yahoo_chart(monkeypatch):
    """Offline: fake the chart response; stamps move to bar end, after-bell print dropped."""
    import io
    import json
    import urllib.request

    from simulation import fetch_prices

    t0 = int(pd.Timestamp("2026-12-18 09:30", tz="America/New_York").timestamp())
    ts = [t0 + 300 * i for i in range(78)] + [t0 + 300 * 78]  # last = 16:00 start
    body = {"chart": {"error": None, "result": [{
        "meta": {"exchangeTimezoneName": "America/New_York",
                 "currentTradingPeriod": {"regular": {"start": t0, "end": t0 + 6.5 * 3600}}},
        "timestamp": ts,
        "indicators": {"quote": [{"close": [100.0 + i for i in range(79)]}]}}]}}
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: io.BytesIO(json.dumps(body).encode()))
    s = fetch_prices("TEST")
    assert len(s) == 78
    assert s.index[0] == pd.Timestamp("2026-12-18 09:35")
    assert s.index[-1] == pd.Timestamp("2026-12-18 16:00")
    assert len(to_bars(s)) == BARS_PER_DAY
