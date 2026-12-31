"""Trading QQQ shares on a sim account. The broker and prices are made up."""

import json
import urllib.error

import pandas as pd
import pytest

from analysis.share_desk import ShareDesk
from test_options import Tape
from trading.broker import Alpaca


class Fake:
    """Alpaca's stock orders. `mode` as in test_broker.FakeAlpaca."""

    def __init__(self, tape):
        self.tape, self.mode, self.orders, self.held, self.sent, self.slow = tape, "fill", {}, 0, [], False

    def error(self, code):
        import io
        raise urllib.error.HTTPError("", code, "", {}, io.BytesIO(json.dumps({"message": "no"}).encode()))

    def __call__(self, method, url, body):
        path = url.split(".markets")[1]
        price = self.tape.price(self.tape.t)
        if path == "/v2/account":
            return {"account_number": "PA1234", "equity": "100000", "cash": "100000", "buying_power": "400000"}
        if path == "/v2/clock":
            return {"is_open": True, "next_close": (
                self.tape.t.normalize() + pd.Timedelta(hours=16)).tz_localize("America/New_York").isoformat()}
        if path == "/v2/positions":
            return [{"symbol": "QQQ", "qty": str(self.held), "side": "long" if self.held > 0 else "short"}] if self.held else []
        if "/trades/latest" in path:
            return {"trade": {"p": price}}
        if method == "POST":
            if self.mode == "refuse":
                self.error(403)
            assert body["client_order_id"] not in self.orders and not body.get("position_intent")
            waiting = [o for o in self.orders.values() if o["status"] == "new" and o["body"]["type"] == "stop"]
            assert not waiting, "shares are set aside for the stop"
            self.sent.append(body)
            if self.mode != "gone":
                self.orders[body["client_order_id"]] = {"id": f"o{len(self.orders)}", "status": "new", "body": body,
                                                        "filled_qty": "0", "filled_avg_price": None}
            if self.mode in ("lost", "gone"):
                raise TimeoutError
            return self.orders[body["client_order_id"]]
        if "by_client_order_id" in path:
            o = self.orders.get(path.split("client_order_id=")[1])
            return self.fill(o, price) if o else self.error(404)
        o = next(o for o in self.orders.values() if o["id"] == path.split("/")[3].split("?")[0])
        if method == "DELETE":
            o["status"], self.slow = "new" if self.slow else "canceled", False
            return None
        return o

    def fill(self, o, price):
        b, buy = o["body"], o["body"]["side"] == "buy"
        far = b["type"] == "stop" and (price < float(b["stop_price"]) if buy else price > float(b["stop_price"]))
        if o["status"] == "new" and not far:
            n = int(b["qty"])
            if self.mode == "part":
                n, o["status"] = n // 2, "canceled"
            else:
                o["status"] = "filled"
            o["filled_qty"], o["filled_avg_price"] = str(n), str(price)
            self.held += n if buy else -n
        return o


@pytest.fixture
def sim(tmp_path):
    tape = Tape()
    fake = Fake(tape)
    fake.desk = lambda: ShareDesk(tmp_path, Alpaca("k", "s", fake), fetch=tape, n_paths=10,
                                  clock=lambda: tape.t.tz_localize("America/New_York").timestamp())
    return fake


def at(sim, desk, when, looks=3):
    for _ in range(looks):
        sim.tape.t = pd.Timestamp(f"2026-03-11 {when}")
        desk.look()


def opened(sim, by):
    sim.tape.jumps.append(("2026-03-11 11:02", by))
    d = sim.desk()
    at(sim, d, "11:00:15")
    assert not sim.sent
    at(sim, d, "11:05:15")
    return d


@pytest.mark.parametrize("by, sign", [(10, 1), (-10, -1)])
def test_a_big_move_is_followed_until_it_is_undone(sim, by, sign):
    d = opened(sim, by)
    t = d.book["trade"]
    entry, stop = sim.sent
    assert t["sign"] == sign and sim.held == sign * t["shares"] and 0 < 100_000 - t["shares"] * t["paid"] < 1000
    assert entry["side"] == ("buy" if sign > 0 else "sell") and stop["side"] != entry["side"]
    assert float(stop["stop_price"]) == pytest.approx(t["paid"] * (1 - sign * 0.02), abs=0.01)
    sim.tape.jumps.append(("2026-03-11 12:02", -by))
    at(sim, d, "12:03:00")
    assert d.book["trade"]  # it waits for the bar to end, as the tests do
    at(sim, d, "12:05:15")
    c = d.book["closed"][-1]
    assert sim.held == 0 and c["why"] == "Back in its usual range" and c["gain"] < 0 and len(sim.sent) == 3
    at(sim, d, "12:10:15")
    assert len(sim.sent) == 3


def test_the_day_ends(sim):
    d = opened(sim, 12)
    at(sim, d, "15:56:30")
    assert d.book["trade"]
    at(sim, sim.desk(), "15:57:00")  # also after a restart
    assert sim.held == 0


def test_the_stop_sells_once(sim):
    d = opened(sim, 12)
    sim.tape.jumps.append(("2026-03-11 11:07", -30))
    at(sim, d, "11:07:30")
    assert sim.held == 0 and d.book["closed"][-1]["why"] == "Safety stop" and len(sim.sent) == 2


def test_a_stop_that_is_slow_to_go_blocks_the_exit(sim):
    d = opened(sim, 12)
    sim.slow = True
    at(sim, d, "15:57:00", 1)
    assert sim.held and len(sim.sent) == 2
    at(sim, d, "15:57:10")
    assert sim.held == 0 and len(sim.sent) == 3


def test_a_lost_answer_is_not_sent_again(sim):
    sim.mode = "lost"
    d = opened(sim, 12)
    assert len(sim.sent) == 2 and sim.held == d.book["trade"]["shares"]
    at(sim, d, "15:57:00")
    assert sim.held == 0


def test_an_order_that_never_arrived_stops_everything(sim):
    sim.mode = "gone"
    d = opened(sim, 12)
    at(sim, d, "11:07:00")
    assert d.book["trade"]["problem"] and len(sim.sent) == 1


def test_part_fills_are_finished(sim):
    sim.mode = "part"
    d = opened(sim, 12)
    n = d.book["trade"]["shares"]
    assert sim.held == n == int(sim.sent[0]["qty"]) // 2
    at(sim, d, "15:57:00", 2)
    assert 0 < sim.held < n
    sim.mode = "fill"
    at(sim, d, "15:57:10", 3)
    assert sim.held == 0 and sum(k for k, _ in d.book["closed"][-1]["parts"]) == n


def test_refused_and_foreign_shares(sim):
    sim.mode = "refuse"
    d = opened(sim, 12)
    assert not d.book["trade"] and "Refused" in d.book["closed"][-1]["why"]
    at(sim, d, "11:10:15")
    assert len(d.book["closed"]) == 1


def test_shares_held_by_someone_else_are_left_alone(sim):
    sim.held = 5
    d = opened(sim, 12)
    assert not d.book["trade"] and not sim.sent
