"""Options on QQQ: prices, the test on past days, and the pretend-money desk on made-up live prices."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from analysis import options_desk
from analysis.options import (EXITS, VolModel, align_vol, bs_price, choose_exits, odds, option_trades, size,
                              test_options)
from analysis.options_desk import Desk, implied_vol
from analysis.verdict import Stock, luck_paths
from trading.nasdaq_options import TESTERS, TRIED, expiry_days
from trading.rules import TIMEFRAMES, RuleError, clean_strategy

DAY = TIMEFRAMES["1d"]


def daily(n=1500, seed=0, signs=None):
    r = np.random.default_rng(seed).normal(0.0004, 0.013, n)
    close = 100 * np.exp(np.cumsum(r))
    idx = pd.bdate_range("2015-01-01", periods=n)
    return Stock.from_series("QQQ", DAY, pd.Series(close, idx), pd.Series(np.r_[100, close[:-1]], idx))


def test_prices():
    c, p = (float(bs_price(100, 95, 0.5, 0.2, k)) for k in (True, False))
    assert c == pytest.approx(9.56, abs=0.01)  # by hand: N(d1) = 0.7173, N(d2) = 0.6676
    assert c - p == pytest.approx(100 - 95 * np.exp(-0.04 * 0.5))  # put-call parity
    assert bs_price(100, 90, 0, 0.2, True) == pytest.approx(10)
    assert implied_vol(c, 100, 95, 0.5, True) == pytest.approx(0.2, abs=1e-6)


def test_testers_are_valid():
    for key, t in TESTERS.items():
        clean_strategy(t["strategy"], TIMEFRAMES[t["timeframe"]])
        assert t["flaws"] and t["url"].startswith("http") and expiry_days(key) > 0 and Desk.checks(key)
    assert TRIED >= len(TESTERS)


def test_trades_by_hand():
    """One call: bought at the open after the signal, sold at the open after the stop was crossed."""
    s = daily(600)
    c = np.full(600, 100.0)
    c[300], c[301:303], c[303:] = 98, 98, 94  # the fall at 300 is the signal; the one at 303 hits the stop
    s = replace(s, close=c, open=np.r_[c[0], c[:-1]])
    strat = {"side": "buy", "entry": [{"type": "change", "op": "falls", "pct": 1.5, "n": 1, "unit": "days"}],
             "exit": {"hold": {"n": 8, "unit": "days"}}}
    tr = option_trades(s, s.market(), np.full((1, 600), 0.2), strat, 30)
    assert tr.bar[0] == 300 and tr.sign[0] == 1
    fills = s.index.to_numpy()
    left = 30 - (fills[304] - fills[301]) / np.timedelta64(1, "D")
    paid = float(bs_price(98, 98, 30 / 365, 0.2, True)) * 1.01 + 2e-5 * 98
    got = float(bs_price(94, 98, left / 365, 0.2, True)) * 0.99 - 2e-5 * 94
    assert tr.net[0, EXITS.index((25.0, None))] == pytest.approx(100 * (got / paid - 1))
    assert (tr.net >= -100).all()


def test_spread_by_hand():
    s = daily(600)
    c = np.full(600, 100.0)
    c[300:] = 101.0
    s = replace(s, close=c, open=np.r_[c[0], c[:-1]])
    strat = {"side": "buy", "entry": [{"type": "change", "op": "rises", "pct": 0.5, "n": 1, "unit": "days"}],
             "exit": {"hold": {"n": 15, "unit": "days"}}}
    test = lambda s: option_trades(s, s.market(), np.full((1, 600), 0.2), strat, 30, {"otm": 0.5, "width": 1}, 15).net
    move, fee = 0.2 * np.sqrt(30 / 365), lambda x: 0.01 * x + 2e-5 * 101
    high, low = 101 * np.exp(-0.5 * move), 101 * np.exp(-1.5 * move)
    put = lambda k, v, days: float(bs_price(101, k, days / 365, v, False))
    a, b = put(high, 0.21, 30), put(low, 0.23, 30)
    got = a - b - fee(a) - fee(b)
    days = 30 - (s.index[316] - s.index[301]).days
    a, b = put(high, 0.21, days), put(low, 0.23, days)
    assert test(s).shape == (1, 1)
    assert test(s)[0, 0] == pytest.approx(100 * (got - (a - b + fee(a) + fee(b))) / (high - low - got))
    c[310:] = 60  # a crash loses the money at risk and no more
    assert -100 <= test(replace(s, close=c, open=np.r_[c[0], c[:-1]]))[0, 0] < -95


def test_no_lookahead():
    s = daily(900)
    key = "double-7"
    vol = np.full((1, 900), 0.2)
    a = option_trades(s, s.market(), vol, TESTERS[key]["strategy"], 30)
    late = s.close.copy()
    late[600:] *= np.linspace(1, 3, 300)
    b = replace(s, close=late, open=np.r_[late[0], late[:-1]])
    b = option_trades(b, b.market(), vol, TESTERS[key]["strategy"], 30)
    k = a.bar < 585
    assert k.sum() > 5 and np.allclose(a.net[k], b.net[: k.sum()])


def test_exits_weigh_risk():
    """A wide stop that earns the same per premium is a worse use of the same risk."""
    n = 40
    net = np.full((n, len(EXITS)), 5.0)
    tr = type("T", (), {"row": np.zeros(n, int), "net": net})
    assert EXITS[int(choose_exits(tr, np.ones(n, bool), 1)[0])][0] < 50
    x = size(100_000, 2, 10.0, 50)
    assert x["contracts"] == 4 and x["contracts"] * x["one_risks"] <= 2000
    assert size(100_000, 2, 10.0, 10)["contracts"] == 5  # at most 5% of the account in one option
    assert size(10_000, 2, 10.0, 50)["contracts"] == 0


def test_luck_rarely_passes_and_edge_is_found():
    s = daily(1500)
    m = luck_paths(s, 15, 5)
    vol = VolModel.fit(s, np.full(1500, 0.22) + 0.02 * np.sin(np.arange(1500)))(m, DAY)
    made = [replace(s, close=m.close[i], open=np.r_[m.close[i, 0], m.fill[i, :-1]]) for i in range(30)]
    p = [test_options("double-7", x, vol[i], 100, seed=i, tries=1)["p"] for i, x in enumerate(made)]
    assert np.mean(np.array(p) < 0.05) <= 0.1
    # Here half of each day's move comes back the next day, which "Bet against yesterday" should find.
    r = np.random.default_rng(1).normal(0, 0.013, 1500)
    for i in range(1, 1500):
        r[i] -= 0.5 * r[i - 1]
    c = 100 * np.exp(np.cumsum(r))
    s = replace(s, close=c, open=np.r_[c[0], c[:-1]])
    good = test_options("daily-reversal", s, np.full(1500, 0.2) + 0.01 * np.sin(np.arange(1500)), 200)
    assert good["net"] > 0 and good["verdict"]["label"] == "promising"


def test_odds_are_fair_before_costs():
    paid = float(bs_price(600, 600, 30 / 365, 0.2, True))
    o = odds(600, 600, True, paid, 0.2, 0.2, 50, 100, 78, 5, 30, 0.3, True, n=8000)
    assert -4 < o["average"] < 0  # only the cost of selling is lost
    assert 0 < o["stop"] < 1 and 0 < o["target"] < o["profit"] < 1


# ---- the desk, on made-up live prices ----------------------------------------------------
class Tape:
    """Yahoo and Cboe for one made-up year. `today` sets QQQ's price from a time on."""

    def __init__(self):
        self.t = pd.Timestamp("2026-03-11 10:00")
        self.days = pd.bdate_range(end="2026-03-31", periods=700)
        self.closed, self.jumps, self.quotes, self.broken = set(), [], False, False

    def price(self, t):
        p = 600 + 3 * np.sin(np.arange(len(self.days))[self.days <= t.normalize()][-1] * 1.7) + (t.hour + t.minute / 60) / 50
        for when, by in self.jumps:
            p += by * (t >= pd.Timestamp(when))
        return float(p)

    def sessions(self):
        return [d for d in self.days if str(d.date()) not in self.closed]

    def __call__(self, ticker, span, interval):
        if self.broken:
            raise OSError("no internet")
        look = (lambda t: self.price(t)) if ticker == "QQQ" else (lambda t: 22.0)
        stamp = lambda t: int(t.tz_localize("America/New_York").timestamp())
        n = {"1d": 700 if span != "1d" else 1, "1h": 120, "5m": 20}[interval if span != "1d" else "1d"]
        past = [d for d in self.sessions() if d + pd.Timedelta(hours=9.5) <= self.t][-n:]
        step = {"1d": 390, "1h": 60, "5m": 5}[interval]
        rows = [(a, min(a + pd.Timedelta(minutes=step), d + pd.Timedelta(hours=16))) for d in past
                for a in pd.date_range(d + pd.Timedelta(hours=9.5), d + pd.Timedelta(hours=15.99), freq=f"{step}min")]
        rows = [(a, min(b, self.t)) for a, b in rows if a <= self.t]
        shut = rows[-1][1]
        nxt = self.t.normalize() if self.t.normalize() in self.days else self.days[self.days > self.t][0]
        if self.t >= nxt + pd.Timedelta(hours=20):
            nxt = self.days[self.days > nxt][0]
        return {"timestamp": [stamp(a) for a, _ in rows],
                "indicators": {"quote": [{"open": [look(a) for a, _ in rows], "close": [look(b) for _, b in rows]}]},
                "meta": {"regularMarketPrice": look(shut), "regularMarketTime": stamp(shut),
                         "exchangeTimezoneName": "America/New_York", "currentTradingPeriod": {"regular": {
                             "start": stamp(nxt + pd.Timedelta(hours=9.5)), "end": stamp(nxt + pd.Timedelta(hours=16))}}}}

    def chain(self):
        if not self.quotes:
            raise OSError("no quotes")
        spot, out = self.price(self.t), []
        for d in range(1, 45):
            e = self.t.normalize() + pd.Timedelta(days=d)
            if e.weekday() < 5:
                for k in range(570, 631, 5):
                    for c in (True, False):
                        mid = float(bs_price(spot, k, d / 365, 0.3, c))
                        out.append({"option": f"QQQ{e:%y%m%d}{'C' if c else 'P'}{k * 1000:08d}",
                                    "bid": max(mid - 0.05, 0), "ask": mid + 0.05})
        return {"data": {"options": out, "current_price": spot, "last_trade_time": str(self.t)}}


@pytest.fixture
def tape(tmp_path, monkeypatch):
    canned = {"n": 50, "t": 0.5, "p": 0.3, "net": 1.0, "stop": 50.0, "target": 100.0, "verdict": {"label": "unsure"}}
    monkeypatch.setattr(options_desk, "test_options", lambda key, *a: {"key": key, **canned, **(
        {"stop": 100.0, "target": None} if "spread" in TESTERS[key] else {})})
    tape = Tape()
    tape.desk = lambda: Desk(tmp_path, tape, tape.chain,
                             lambda: tape.t.tz_localize("America/New_York").timestamp(), 10)
    return tape


def ticket(found, key):
    return next(r for r in found["testers"] if r["key"] == key).get("ticket")


def go(tape, when):
    tape.t = pd.Timestamp(when)


def test_confirm_then_stop(tape):
    go(tape, "2026-03-11 10:31")
    desk = tape.desk()
    t = ticket(desk.find(), "first-hour")
    assert t["call"] and t["open_now"] and t["contracts"] >= 1 and t["source"] == "model"
    assert t["contracts"] * t["one_risks"] <= 4000 and pd.Timestamp(t["expiry"]) >= tape.t + pd.Timedelta(days=6)
    assert not desk.status()["positions"]  # nothing is bought before the user says yes
    p = desk.confirm(t["id"])
    assert p["status"] == "open" and desk.status()["cash"] == pytest.approx(2e5 - 100 * p["contracts"] * p["price"])
    with pytest.raises(RuleError):
        desk.confirm(t["id"])
    assert ticket(desk.find(), "first-hour") is None
    go(tape, "2026-03-11 10:50")
    desk.watch()
    assert desk.status()["positions"]
    tape.jumps.append(("2026-03-11 10:55", -12))
    go(tape, "2026-03-11 11:00")
    desk = tape.desk()  # a restart forgets nothing
    desk.watch()
    s = desk.status()
    assert not s["positions"] and s["closed"][0]["why"] == "Stop loss"
    assert s["cash"] == pytest.approx(2e5 + s["closed"][0]["profit"]) and s["closed"][0]["profit"] < 0
    assert ticket(desk.find(), "first-hour") is None


def test_day_trade_ends_before_the_close(tape):
    go(tape, "2026-03-11 10:31")
    desk = tape.desk()
    desk.confirm(ticket(desk.find(), "first-hour")["id"])
    go(tape, "2026-03-11 15:54")
    desk.watch()
    assert desk.status()["positions"]
    go(tape, "2026-03-11 15:56")
    desk.watch()
    assert desk.status()["closed"][0]["why"] == "End of the day"


def test_old_tickets_and_signals(tape):
    go(tape, "2026-03-11 10:31")
    desk = tape.desk()
    t = ticket(desk.find(), "first-hour")
    go(tape, "2026-03-11 10:37")
    with pytest.raises(RuleError, match="5 minutes"):
        desk.confirm(t["id"])
    t = ticket(desk.find(), "first-hour")
    assert t
    go(tape, "2026-03-11 11:20")
    f = desk.find()
    assert ticket(f, "first-hour") is None
    assert next(r for r in f["testers"] if r["key"] == "first-hour")["signal"]["state"] == "late"


def test_overnight_waits_for_the_morning(tape):
    tape.jumps += [("2026-03-11 09:30", -9), ("2026-03-12 09:30", 9)]
    go(tape, "2026-03-11 15:31")
    desk = tape.desk()
    desk.confirm(ticket(desk.find(), "overnight")["id"])
    for when in ("2026-03-11 15:59:20", "2026-03-11 16:05", "2026-03-12 08:00"):
        go(tape, when)
        desk.watch()
        assert desk.status()["positions"], when
    go(tape, "2026-03-12 09:30:30")
    desk.watch()
    assert not desk.status()["positions"]


def test_daily_signal_waits_over_a_holiday(tape):
    tape.closed.add("2026-03-12")
    go(tape, "2026-03-11 17:00")
    desk = tape.desk()
    p = desk.confirm(ticket(desk.find(), "daily-reversal")["id"])
    assert p["status"] == "waiting" and desk.status()["cash"] == 2e5
    go(tape, "2026-03-12 11:00")
    desk.watch()
    assert desk.status()["positions"][0]["status"] == "waiting"
    go(tape, "2026-03-13 09:31")
    desk.watch()
    assert desk.status()["positions"][0]["status"] == "open"
    go(tape, "2026-03-13 15:59")
    desk.watch()
    held = bool(desk.status()["positions"])
    go(tape, "2026-03-16 09:31")
    desk.watch()
    assert held and not desk.status()["positions"]


def test_program_off_at_the_open(tape):
    go(tape, "2026-03-11 17:00")
    desk = tape.desk()
    desk.confirm(ticket(desk.find(), "daily-reversal")["id"])
    go(tape, "2026-03-12 13:00")
    desk.watch()
    s = desk.status()
    assert not s["positions"] and s["closed"][0]["status"] == "cancelled" and s["cash"] == 2e5 and s["n"] == 0


def test_failed_download_buys_nothing(tape):
    go(tape, "2026-03-11 10:31")
    desk = tape.desk()
    t = ticket(desk.find(), "first-hour")
    go(tape, "2026-03-11 10:33")
    tape.broken = True
    with pytest.raises(OSError):
        desk.confirm(t["id"])
    assert not desk.status()["positions"]


@pytest.mark.parametrize("quotes", [False, True])
def test_put_spread(tape, quotes):
    """Sold on any day of an uptrend and held 15 trading days."""
    tape.quotes = quotes
    tape.jumps.append(("2025-12-01", 15))
    go(tape, "2026-03-02 17:00")
    desk = tape.desk()
    f = desk.find()
    t = ticket(f, "put-spread")
    wide = t["strike"] - t["low"]
    assert not t["call"] and wide > 0 and t["strike"] < t["spot"] and 0 < t["price"] < wide
    assert t["contracts"] * t["one_costs"] <= 4000 and not f["good"] and t["source"] == ("cboe" if quotes else "model")
    desk.confirm(t["id"])
    go(tape, "2026-03-03 09:31")
    desk.watch()
    p = desk.status()["positions"][0]
    assert p["status"] == "open" and p["last"] < p["price"] and p["price"] == pytest.approx(t["price"], rel=0.05)
    assert ticket(desk.find(), "put-spread") is None
    go(tape, "2026-03-23 15:50")
    desk = tape.desk()
    desk.watch()
    assert desk.status()["positions"]
    go(tape, "2026-03-24 09:31")
    desk.watch()
    done = desk.status()["closed"][0]
    assert done["why"] == "Time limit" and done["profit"] > 0  # QQQ went nowhere, so the puts lost value


def test_put_spread_loss_is_capped(tape):
    tape.jumps += [("2025-12-01", 15), ("2026-03-04 09:30", -200)]
    go(tape, "2026-03-02 17:00")
    desk = tape.desk()
    desk.confirm(ticket(desk.find(), "put-spread")["id"])
    for when in ("2026-03-03 09:31", "2026-03-04 10:00", "2026-03-24 09:31"):
        go(tape, when)
        desk.watch()
    s = desk.status()
    done = s["closed"][0]
    assert not s["positions"] and -4000 <= done["profit"] < 0 and done["net"] >= -100
    assert s["cash"] == pytest.approx(2e5 + done["profit"])


def test_real_quotes_are_used(tape):
    tape.quotes = True
    go(tape, "2026-03-11 10:31")
    desk = tape.desk()
    f = desk.find()
    t = ticket(f, "first-hour")
    assert f["real_quotes"] and t["source"] == "cboe" and t["iv"][0] == pytest.approx(0.3, abs=0.04) and t["strike"] % 5 == 0
    p = desk.confirm(t["id"])
    tape.quotes = False  # Cboe goes away: the volatility it showed is kept
    go(tape, "2026-03-11 10:45")
    desk.watch()
    assert desk.status()["positions"][0]["last"] == pytest.approx(p["price"], rel=0.05)
    json.dumps(desk.status())


def test_good_time_needs_evidence_and_a_signal(tape, monkeypatch):
    go(tape, "2026-03-11 10:31")
    f = tape.desk().find()
    assert ticket(f, "first-hour") and not f["good"] and not f["proven"]  # a weak signal is not enough
    old = options_desk.test_options
    won = lambda which: lambda key, *a: {**old(key), "verdict": {"label": "promising" if key == which else "unsure"}}
    for i, (which, good) in enumerate([("first-hour", True), ("panic", False)]):  # panic has no signal
        monkeypatch.setattr(options_desk, "test_options", won(which))
        desk = tape.desk()
        desk.n_paths = 20 + i  # so the saved research is not reused
        f = desk.find()
        assert f["proven"] and f["good"] == good


def test_small_account_is_told(tape):
    go(tape, "2026-03-11 10:31")
    desk = tape.desk()
    t = ticket(desk.find(start=5000), "first-hour")
    assert t["contracts"] == 0 and t["needs"] > 5000
    with pytest.raises(RuleError, match="risk more"):
        desk.confirm(t["id"])
