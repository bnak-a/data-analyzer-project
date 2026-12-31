"""Trades one strategy on QQQ shares in a brokerage SIM account: "Unusual move", the best lead of the replay in
docs/nasdaq_options.md. Not proven, so this is practice.

One trade at a time, as in the past tests: the whole account without borrowing, bought when the price goes above its usual
range, shorted when it goes below, closed when it is back inside or the day ends. The signal is Desk.signal, which replays
the day with the same code as the tests.

As in broker_desk.py an order's name is saved before it is sent, and a lost answer is looked up by that name, never sent
again. A stop order waits at the broker, for when this program or the internet fails. It is far away, because the past
tests had none. The broker sets the shares aside for it, so it is cancelled, and seen to be gone, before any other exit.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pandas as pd

from trading.broker import BrokerError, Refused
from trading.nasdaq_options import FUND

from .broker_desk import MISMATCH, PATIENCE, REFUSALS, BrokerDesk

KEY = "breakout"
STOP = 2.0      # GUESS: percent. Far enough that it seldom changes a trade
SETTLE = 10     # GUESS: seconds after a bar ends before its price is used
LEAVE = 3       # GUESS: minutes before the close when a trade is closed. The past tests closed exactly at it


class ShareDesk:
    def __init__(self, folder: Path, broker, **kw):
        self.desk, self.broker = BrokerDesk(folder, broker, **kw), broker
        self.now, self.clock = self.desk.now, self.desk.clock
        self.file = Path(folder) / "shares.json"
        self.book = json.loads(self.file.read_text()) if self.file.exists() else {"trade": None, "closed": [], "bar": None}
        self.closes, self.last = None, None

    def _save(self) -> None:
        self.desk._write(self.file, self.book)

    # ---- orders ----
    def _send(self, t: dict, way: str, n: int) -> None:
        t["orders"] = t.get("orders", 0) + 1
        t["order"] = {"name": f"{t['id']}-{t['orders']}", "way": way, "shares": n, "sent": self.clock()}
        self._save()
        try:
            self.broker.send_shares(t["order"]["name"], FUND, n * t["sign"] * (1 if way == "open" else -1))
        except Refused:
            raise
        except Exception:  # no clear answer, so it may have arrived: _follow finds out
            pass

    def _protect(self, t: dict) -> None:
        if t.get("guard") or t.get("leaving") or t.get("unguarded", 0) >= REFUSALS:
            return
        t["guards"] = t.get("guards", 0) + 1
        t["guard"] = {"name": f"{t['id']}-s{t['guards']}", "shares": t["left"], "sent": self.clock()}
        self._save()
        try:
            self.broker.send_shares(t["guard"]["name"], FUND, -t["left"] * t["sign"], stop=t["stop_price"])
        except Refused:
            self._unguard(t)
        except Exception:
            pass

    @staticmethod
    def _unguard(t: dict) -> None:
        t.pop("guard")
        t["unguarded"] = t.get("unguarded", 0) + 1

    def _trouble(self, t: dict, why: str) -> None:
        t["problem"] = why

    def _end(self, why: str | None = None) -> None:
        t = self.book["trade"]
        if why:
            t["why"] = why
        t["ended"] = str(self.now().floor("s"))
        self.book["closed"].append(t)
        self.book["trade"] = None

    def _sold(self, t: dict, order) -> None:
        """Book what a closing order did. If shares are left, the next look closes them."""
        if order.filled:
            t.setdefault("parts", []).append([order.filled, order.price])
            t["left"] -= order.filled
        if t["left"] <= 0:
            out = sum(n * p for n, p in t["parts"]) / t["shares"]
            t.update(sold=out, gain=t["sign"] * t["shares"] * (out - t["paid"]), pct=100 * t["sign"] * (out / t["paid"] - 1))
            self._end(t["leaving"])

    def _clear(self, t: dict) -> bool:
        """See what became of the stop. False if it is selling, or must be gone first because the trade is being closed."""
        g = t.get("guard")
        if not g:
            return True
        order = self.broker.find(g["name"])
        if order is None:
            if self.clock() - g["sent"] <= PATIENCE:
                return False
            self._unguard(t)
            return True
        if not order.over:
            if t.get("leaving"):
                self.broker.cancel(order)
                return False
            return not order.filled
        if not order.filled:
            t.pop("guard") if t.get("leaving") else self._unguard(t)
            return True
        if order.price is None:
            self._trouble(t, "The broker filled an order without giving its price.")
            return False
        t.pop("guard")
        t["leaving"] = "Safety stop"
        self._sold(t, order)
        return False

    def _follow(self, t: dict) -> None:
        o = t["order"]
        late = self.clock() - o["sent"] > PATIENCE
        order = self.broker.find(o["name"])
        if order is None:
            if late:
                self._trouble(t, "The broker has no record of an order the program sent.")
            return
        if not order.over:
            if late:
                self.broker.cancel(order)
            return
        if order.filled and order.price is None:
            self._trouble(t, "The broker filled an order without giving its price.")
            return
        t.pop("order")
        if o["way"] == "close":
            if not order.filled:
                self._refused(t, order.status)
            return self._sold(t, order)
        if not order.filled:
            return self._end(f"Not filled: {order.status}")
        t.update(shares=order.filled, left=order.filled, paid=order.price,
                 stop_price=round(order.price * (1 - t["sign"] * STOP / 100), 2))
        self._protect(t)

    def _refused(self, t: dict, why) -> None:
        t["refused"] = t.get("refused", 0) + 1
        if t["refused"] >= REFUSALS:
            self._trouble(t, f"The broker does not close this trade: {why}")

    def _leave(self, t: dict, why: str) -> None:
        t.setdefault("leaving", why)
        for _ in range(2):  # the first look asks to cancel the stop. Often it is gone at once
            if self._clear(t):
                break
            if self.book["trade"] is not t or t.get("problem"):
                return
        else:
            return
        try:
            self._send(t, "close", t["left"])
        except Refused as err:
            t.pop("order")
            self._refused(t, err)

    def _matches(self, t: dict) -> bool:
        held = self.broker.positions().get(FUND, 0)
        if held == t["left"] * t["sign"]:
            t["off"] = 0
            return True
        t["off"] = t.get("off", 0) + 1
        if t["off"] >= MISMATCH:
            self._trouble(t, f"The program expects {t['left'] * t['sign']} shares and the broker holds {held}.")
        return False

    # ---- decisions ----
    def signal(self) -> dict | None:
        """The strategy's state at the bar that just ended, once per bar. None before that bar's price is known."""
        now = self.now()
        slot = now.floor("5min")
        if (now - slot).total_seconds() < SETTLE or self.last == slot:
            return None
        self.desk.downloads.pop(("stock", "5m"), None)
        if self.desk.finished("5m").index[-1] != slot:
            return None
        s = self.desk.signal(KEY)
        self.last = slot
        return s

    def _open(self, s: dict) -> None:
        if s["state"] != "now" or self.book["bar"] == s["bar"]:
            return
        self.book["bar"] = s["bar"]  # one try per signal
        a, spot = self.broker.account(), self.broker.spot(FUND)
        n = int(min(a["worth"], 0.95 * a["buying"]) / spot)
        if a["blocked"] or n < 1 or self.broker.positions().get(FUND):
            self._save()
            return
        self.book["trade"] = t = {"id": uuid.uuid4().hex[:12], "sign": s["sign"], "bar": s["bar"], "shares": n, "seen": spot,
                                  "began": str(self.now().floor("s"))}
        try:
            self._send(t, "open", n)
        except Refused as err:
            t.pop("order")
            self._end(f"Refused: {err}")

    def look(self) -> dict | None:
        """Look once at the open trade, or for a new one. Call it every few seconds. Returns the signal if a bar ended."""
        s = None
        try:
            t = self.book["trade"]
            if t and t.get("problem"):
                return None
            if t and t.get("order"):
                self._follow(t)
                return None
            if t and not (self._clear(t) and self._matches(t)):
                return None
            if not self.broker.is_open():
                return None
            now = self.now()
            if not self.closes or self.closes.date() != now.date():
                self.closes = self.broker.closes()
            over = now >= self.closes - pd.Timedelta(minutes=LEAVE)
            if t and (t.get("leaving") or over or pd.Timestamp(t["bar"]).date() < now.date()):
                self._leave(t, "End of the day")
                return None
            if t:
                self._protect(t)
            s = None if over else self.signal()
            if s and t and s["sign"] != t["sign"]:
                self._leave(t, "Back in its usual range")
            elif s and not t:
                self._open(s)
            return s
        finally:
            self._save()


__all__ = ["BrokerError", "ShareDesk"]
