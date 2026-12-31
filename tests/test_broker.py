"""The desk on a brokerage sim account. The broker here is made up, and answers like Alpaca's documented API."""

import io
import json
import stat
import urllib.error

import pandas as pd
import pytest

import broker_setup
from analysis.broker_desk import BrokerDesk
from analysis.options import bs_price
from test_options import Tape, go, tape, ticket  # noqa: F401 (tape is a fixture)
from trading import broker
from trading.broker import Alpaca, BrokerError, read_symbol, save_keys
from trading.rules import RuleError

FAR = "2026-03-11 10:31"


class FakeAlpaca:
    """Fills orders when they are looked at. `mode`: fill, wait (never fills a limit order), part, reject, lost
    (the answer never arrives, the order does), gone (neither arrives) or refuse."""

    def __init__(self, tape):
        self.tape, self.mode, self.level, self.equity = tape, "fill", 3, 200_000.0
        self.orders, self.held, self.sent, self.down, self.off = {}, {}, [], False, {}
        self.stops, self.no_stops, self.slow_cancel = [], False, False

    def quote(self, symbol):
        day, strike, call = read_symbol(symbol, "QQQ")
        years = (pd.Timestamp("20" + day) + pd.Timedelta(hours=16) - self.tape.t) / pd.Timedelta(days=365)
        mid = float(bs_price(self.tape.price(self.tape.t), strike, max(years, 0), 0.22, call)) + self.off.get(symbol, 0)
        return round(max(mid - 0.02, 0), 2), round(mid + 0.02, 2)

    def snap(self, symbols):
        t = self.tape.t.tz_localize("America/New_York").tz_convert("UTC").isoformat()
        return {"snapshots": {s: {"latestQuote": {"bp": self.quote(s)[0], "ap": self.quote(s)[1], "t": t}} for s in symbols},
                "next_page_token": None}

    def error(self, code, message):
        raise urllib.error.HTTPError("", code, "", {}, io.BytesIO(json.dumps({"code": 1, "message": message}).encode()))

    def __call__(self, method, url, body):
        assert url.startswith(("https://paper-api.alpaca.markets/v2/", "https://data.alpaca.markets/"))
        if self.down:
            raise urllib.error.URLError("down")
        path = url.split(".markets")[1]
        if path == "/v2/account":
            return {"account_number": "PA3SIM1234", "equity": str(self.equity), "cash": str(self.equity),
                    "buying_power": "400000", "options_buying_power": str(self.equity),
                    "options_trading_level": self.level, "trading_blocked": False, "account_blocked": False}
        if path == "/v2/clock":
            return {"is_open": True}
        if path == "/v2/positions":
            return [{"symbol": s, "qty": str(n), "side": "long" if n > 0 else "short"} for s, n in self.held.items() if n]
        if "/trades/latest" in path:
            return {"symbol": "QQQ", "trade": {"p": self.tape.price(self.tape.t)}}
        if path.startswith("/v1beta1/options/snapshots?"):
            return self.snap([s for s in path.split("symbols=")[1].split("&")[0].split("%2C")])
        if path.startswith("/v1beta1/options/snapshots/QQQ"):
            q = dict(x.split("=") for x in path.split("?")[1].split("&"))
            days = pd.bdate_range(q["expiration_date_gte"], q["expiration_date_lte"])
            return self.snap([f"QQQ{d:%y%m%d}{c}{k * 1000:08d}" for d in days for k in range(550, 660, 5) for c in "CP"])
        if method == "POST":
            return self.post(body)
        if path.startswith("/v2/orders:by_client_order_id"):
            o = self.orders.get(path.split("client_order_id=")[1])
            return self.fill(o) if o else self.error(404, "order not found")
        o = next(o for o in self.orders.values() if o["id"] == path.split("/")[3].split("?")[0])
        if method == "DELETE":
            if o["status"] in ("filled", "canceled"):
                self.error(422, "order is not cancelable")
            o["status"] = "new" if self.slow_cancel else "canceled"
            self.slow_cancel = False
            return None
        return o

    def post(self, body):
        if self.mode == "refuse":
            self.error(403, "insufficient options buying power")
        n = int(body["qty"])
        if body.get("position_intent") == "sell_to_close":  # contracts set aside for one order cannot be sold by another
            aside = sum(int(o["body"]["qty"]) - int(o["filled_qty"]) for o in self.orders.values() if o["status"] in (
                "new", "partially_filled") and o["body"].get("position_intent") == "sell_to_close"
                and o["body"]["symbol"] == body["symbol"])
            if self.held.get(body["symbol"], 0) - aside < n:
                self.error(403, "insufficient qty available")
        if body["type"] == "stop":
            if self.no_stops:
                self.error(422, "stop orders are off")
            assert body["time_in_force"] == "gtc"
        (self.stops if body["type"] == "stop" else self.sent).append(body)
        if self.mode != "gone":
            assert body["client_order_id"] not in self.orders  # nothing is ever sent twice
            self.orders[body["client_order_id"]] = o = {
                "id": f"o{len(self.orders)}", "status": "rejected" if self.mode == "reject" else "new", "filled_qty": "0",
                "filled_avg_price": None, "legs": None, "body": body}
        if self.mode in ("lost", "gone"):
            raise TimeoutError
        return o

    def fill(self, o):
        b = o["body"]
        if o["status"] != "new" or (self.mode == "wait" and b["type"] == "limit"):
            return o
        n = int(b["qty"])
        if b["type"] == "stop" and self.quote(b["symbol"])[0] > float(b["stop_price"]):
            return o
        if self.mode == "part" and b["type"] == "limit" and n > 1:
            n, o["status"] = n // 2, "partially_filled"
        else:
            o["status"] = "filled"
        o["filled_qty"] = str(n)
        legs = b.get("legs") or [b]
        price = {x["symbol"]: self.quote(x["symbol"])[x["side"] == "buy"] for x in legs}
        for x in legs:
            self.held[x["symbol"]] = self.held.get(x["symbol"], 0) + n * (1 if x["side"] == "buy" else -1)
        net = sum(price[x["symbol"]] * (1 if x["side"] == "buy" else -1) for x in legs)
        o["filled_avg_price"] = str(net if b.get("legs") else abs(net))
        if b.get("legs"):
            o["legs"] = [{"symbol": s, "filled_avg_price": str(x)} for s, x in price.items()]
        return o


@pytest.fixture
def sim(tape, tmp_path):  # noqa: F811
    fake = FakeAlpaca(tape)
    fake.desk = lambda: BrokerDesk(tmp_path, Alpaca("k", "s", fake), fetch=tape, n_paths=10,
                                   clock=lambda: tape.t.tz_localize("America/New_York").timestamp())
    return fake


def later(sim, desk, when):
    go(sim.tape, when)
    desk.watch()
    return desk.status()


def bought(sim, key="first-hour", when=FAR):
    go(sim.tape, when)
    desk = sim.desk()
    t = ticket(desk.find(), key)
    return desk, t, desk.confirm(t["id"])


def stopped(sim, desk):
    """A trade that is open with its stop at the broker."""
    later(sim, desk, "2026-03-11 10:31:20")
    p = json.loads(json.dumps(desk.status()["positions"][0]))
    assert p["guard"] and len(sim.stops) == 1 and int(sim.stops[0]["qty"]) == p["contracts"]
    assert float(sim.stops[0]["stop_price"]) == pytest.approx(p["price"] * (1 - p["stop"] / 100), abs=0.01)
    return p


def test_stop_works_while_the_program_is_off(sim):
    desk, *_ = bought(sim)
    p = stopped(sim, desk)
    sim.tape.jumps.append(("2026-03-11 10:55", -12))
    go(sim.tape, "2026-03-11 11:00")
    sim.fill(sim.orders[p["guard"]["name"]])  # at the broker, with nobody watching
    assert not any(sim.held.values())
    s = later(sim, sim.desk(), "2026-03-11 19:00")  # noticed also when the market is closed
    done = s["closed"][0]
    assert not s["positions"] and done["why"] == "Stop loss" and done["profit"] < 0 and len(sim.sent) == 1


@pytest.mark.parametrize("slow", [False, True])
def test_stop_is_cancelled_before_another_exit(sim, slow):
    desk, *_ = bought(sim)
    p = stopped(sim, desk)
    sim.slow_cancel = slow
    desk.close(p["id"])
    assert len(sim.sent) == (1 if slow else 2)  # never while the stop may still sell
    for when in ("10:32", "10:32:20", "10:32:40"):
        s = later(sim, desk, f"2026-03-11 {when}")
    assert sim.orders[p["guard"]["name"]]["status"] == "canceled" and len(sim.sent) == 2
    assert s["closed"][0]["why"] == "You closed it" and not any(sim.held.values())


def test_stop_that_sells_during_another_exit(sim):
    """The cancel comes too late: the stop sold everything, so nothing else may be sold."""
    desk, *_ = bought(sim)
    p = stopped(sim, desk)
    sim.tape.jumps.append(("2026-03-11 10:55", -12))
    go(sim.tape, "2026-03-11 11:00")
    s = desk.close(p["id"])
    assert len(sim.sent) == 1 and not s["positions"] and s["closed"][0]["why"] == "Stop loss"


def test_lost_stop_is_placed_again(sim):
    desk, *_ = bought(sim)
    p = stopped(sim, desk)
    sim.orders[p["guard"]["name"]]["status"] = "canceled"  # by hand, at the broker
    later(sim, desk, "2026-03-11 10:32")
    assert len(sim.stops) == 2 and desk.status()["positions"][0]["guard"]["name"] != p["guard"]["name"]


def test_call_from_confirm_to_the_programs_own_stop(sim):
    sim.no_stops = True
    go(sim.tape, FAR)
    desk = sim.desk()
    t = ticket(desk.find(), "first-hour")
    assert t["source"] == "broker" and t["contracts"] >= 1 and not sim.sent  # nothing goes out before the user says yes
    assert desk.confirm(t["id"])["status"] == "buying"
    sent = sim.sent[0]
    assert sent["position_intent"] == "buy_to_open" and sent["type"] == "limit" and sent["time_in_force"] == "day"
    assert float(sent["limit_price"]) == pytest.approx(t["price"], abs=0.01) and sent["qty"] == str(t["contracts"])
    s = later(sim, desk, "2026-03-11 10:31:20")
    p = s["positions"][0]
    assert p["status"] == "open" and p["price"] == pytest.approx(sim.quote(sent["symbol"])[1]) and p["model"] > 0
    assert s["broker"]["number"] == "...1234" and s["broker"]["model_off"] is not None
    sim.tape.jumps.append(("2026-03-11 10:55", -12))
    s = later(sim, desk, "2026-03-11 11:00")
    assert len(sim.sent) == 1 and s["positions"][0]["status"] == "open"  # one look under the stop can be an odd quote
    s = later(sim, desk, "2026-03-11 11:00:20")
    assert s["positions"][0]["status"] == "selling" and sim.sent[1]["position_intent"] == "sell_to_close"
    s = later(sim, sim.desk(), "2026-03-11 11:00:40")  # a restart forgets nothing
    done = s["closed"][0]
    assert not s["positions"] and done["why"] == "Stop loss" and done["profit"] < 0 and not any(sim.held.values())


def test_put_spread_both_ways(sim):
    sim.tape.jumps.append(("2025-12-01", 15))
    desk, t, p = bought(sim, "put-spread", "2026-03-02 17:00")
    assert p["status"] == "waiting" and not sim.sent
    later(sim, desk, "2026-03-03 09:31")
    s = later(sim, desk, "2026-03-03 09:31:20")
    sent, p = sim.sent[0], s["positions"][0]
    assert sent["order_class"] == "mleg" and float(sent["limit_price"]) < 0 and "symbol" not in sent
    assert [x["position_intent"] for x in sent["legs"]] == ["sell_to_open", "buy_to_open"]
    assert p["price"] == pytest.approx(p["strike"] - p["low"] + float(sent["limit_price"]), abs=0.011)
    assert sorted(sim.held.values()) == [-p["contracts"], p["contracts"]]
    assert not sim.stops  # the second put caps the loss
    later(sim, desk, "2026-03-24 09:31")
    s = later(sim, desk, "2026-03-24 09:31:20")
    assert float(sim.sent[1]["limit_price"]) > 0
    assert [x["position_intent"] for x in sim.sent[1]["legs"]] == ["buy_to_close", "sell_to_close"]
    done = s["closed"][0]
    assert done["why"] == "Time limit" and done["profit"] > 0 and not any(sim.held.values())
    paid = [float(o["filled_avg_price"]) for o in sim.orders.values()]
    assert done["profit"] == pytest.approx(-100 * done["contracts"] * sum(paid))


def test_part_fill_is_kept(sim):
    sim.mode = "part"
    desk, t, p = bought(sim)
    assert t["contracts"] > 1
    assert later(sim, desk, "2026-03-11 10:31:20")["positions"][0]["status"] == "buying"
    later(sim, desk, "2026-03-11 10:32:20")  # too long: the rest is cancelled
    p = later(sim, desk, "2026-03-11 10:32:40")["positions"][0]
    assert p["status"] == "open" and p["contracts"] == t["contracts"] // 2 == sum(sim.held.values())
    desk.close(p["id"])
    n = p["contracts"]
    for when in ("10:33", "10:34:20", "10:34:40", "10:35", "10:35:20"):
        s = later(sim, desk, f"2026-03-11 {when}")
    assert sim.sent[-1]["type"] == "market" and not any(sim.held.values())  # what was left went at the market's price
    assert s["closed"][0]["contracts"] == n and s["closed"][0]["why"] == "You closed it"


def test_no_fill_buys_nothing(sim):
    sim.mode = "wait"
    desk, *_ = bought(sim)
    later(sim, desk, "2026-03-11 10:32:20")
    s = later(sim, desk, "2026-03-11 10:32:40")
    assert not s["positions"] and s["closed"][0]["status"] == "cancelled" and len(sim.sent) == 1 and s["n"] == 0


def test_refused_and_rejected(sim):
    sim.mode = "refuse"
    go(sim.tape, FAR)
    desk = sim.desk()
    t = ticket(desk.find(), "first-hour")
    with pytest.raises(RuleError, match="insufficient options buying power"):
        desk.confirm(t["id"])
    assert not sim.desk().status()["positions"]
    sim.mode = "reject"
    desk.confirm(ticket(desk.find(), "first-hour")["id"])
    s = later(sim, desk, "2026-03-11 10:31:20")
    assert not s["positions"] and "rejected" in s["closed"][0]["why"]


def test_lost_answer_is_looked_up_not_sent_twice(sim):
    sim.mode = "lost"
    bought(sim)
    sim.mode = "fill"
    s = later(sim, sim.desk(), "2026-03-11 10:31:20")
    assert s["positions"][0]["status"] == "open" and len(sim.sent) == 1


def test_order_that_never_arrived(sim):
    sim.mode = "gone"
    desk, _, p = bought(sim)
    assert later(sim, desk, "2026-03-11 10:31:20")["positions"][0]["status"] == "buying"
    s = later(sim, desk, "2026-03-11 10:32:20")
    assert s["positions"][0]["status"] == "problem" and len(sim.sent) == 1
    assert not desk.close(p["id"])["positions"]


def test_closed_by_hand_at_the_broker(sim):
    desk, *_ = bought(sim)
    later(sim, desk, "2026-03-11 10:31:20")
    sim.held.clear()
    for when in ("10:32", "10:32:20", "10:32:40", "10:33"):
        s = later(sim, desk, f"2026-03-11 {when}")
    assert s["positions"][0]["status"] == "problem" and len(sim.sent) == 1  # never sells what is not there


def test_broker_refuses_to_close(sim):
    desk, _, p = bought(sim)
    later(sim, desk, "2026-03-11 10:31:20")
    sim.mode = "refuse"
    desk.close(p["id"])
    assert later(sim, desk, "2026-03-11 10:32")["positions"][0]["status"] == "open"  # tried again
    s = later(sim, desk, "2026-03-11 10:32:20")
    assert s["positions"][0]["status"] == "problem" and "refuses" in s["positions"][0]["problem"]


def test_day_trade_ends_and_market_order_after_a_minute(sim):
    desk, *_ = bought(sim)
    later(sim, desk, "2026-03-11 10:31:20")
    sim.mode = "wait"
    for when in ("15:56", "15:57:10", "15:57:30", "15:57:50", "15:58:10"):
        s = later(sim, desk, f"2026-03-11 {when}")
    assert [b["type"] for b in sim.sent] == ["limit", "limit", "market"]
    assert s["closed"][0]["why"] == "End of the day" and not any(sim.held.values())


def test_sold_before_expiry(sim):
    sim.tape.days = sim.tape.days.append(pd.bdate_range("2026-04-01", "2026-04-30"))
    sim.tape.jumps.append(("2025-12-01", 15))
    desk, *_ = bought(sim, "put-spread", "2026-03-02 17:00")
    later(sim, desk, "2026-03-03 09:31")
    p = later(sim, desk, "2026-03-03 09:31:20")["positions"][0]
    later(sim, desk, f"{p['expiry']} 09:31")  # the program was off for weeks
    s = later(sim, desk, f"{p['expiry']} 09:31:20")
    assert sim.sent[-1]["type"] == "market" and s["closed"][0]["why"] == "Sold before it expired"


def test_level_and_outage(sim):
    sim.level = 1
    go(sim.tape, FAR)
    desk = sim.desk()
    t = ticket(desk.find(), "first-hour")
    with pytest.raises(RuleError, match="level 2"):
        desk.confirm(t["id"])
    sim.down = True
    go(sim.tape, "2026-03-11 10:33")
    assert "reach" in desk.status()["broker"]["error"]
    with pytest.raises(BrokerError):
        desk.confirm(t["id"])
    assert not sim.sent


def test_missing_quotes_stop_one_strategy_only(sim):
    real = sim.snap
    sim.snap = lambda symbols: real(symbols) if len(symbols) > 1 else {"snapshots": {}, "next_page_token": None}
    go(sim.tape, FAR)
    f = sim.desk().find()
    row = next(r for r in f["testers"] if r["key"] == "first-hour")
    assert "ticket" not in row and "no price" in row["no_ticket"] and len(f["testers"]) == 12


def test_keys_stay_private_and_sim_only(tmp_path, monkeypatch, capsys, sim):
    path = tmp_path / "home" / "keys.json"
    save_keys("abc", "topsecret", path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert Alpaca.from_file(path)._headers["APCA-API-SECRET-KEY"] == "topsecret"
    assert Alpaca.from_file(tmp_path / "none") is None
    path.write_text("{")
    with pytest.raises(BrokerError, match="cannot be read"):
        Alpaca.from_file(path)
    assert "//api.alpaca" not in open(broker.__file__).read()  # the real-money address is nowhere
    assert "secret" not in json.dumps(sim.desk().status()).lower()
    # The setup saves nothing that the broker does not accept, and never shows the secret.
    monkeypatch.setattr(broker_setup, "KEYS", tmp_path / "new.json")
    monkeypatch.setattr("builtins.input", lambda _: "abc")
    monkeypatch.setattr(broker_setup.getpass, "getpass", lambda _: "topsecret")
    monkeypatch.setattr(broker_setup, "save_keys", lambda k, s: save_keys(k, s, tmp_path / "new.json"))
    monkeypatch.setattr(Alpaca, "_http", lambda self, *a: sim.error(401, "unauthorized"))
    assert broker_setup.main([]) == 1 and not (tmp_path / "new.json").exists()
    monkeypatch.setattr(Alpaca, "_http", lambda self, *a: sim(*(a + (None,))[:3]))
    assert broker_setup.main([]) == 0 and (tmp_path / "new.json").exists()
    assert "topsecret" not in capsys.readouterr().out
    assert broker_setup.main(["--remove"]) == 0 and not (tmp_path / "new.json").exists()
