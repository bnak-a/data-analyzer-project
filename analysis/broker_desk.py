"""The options desk on a brokerage's SIM account: its prices, its balance, its orders.

The strategies, the evidence, the tickets and the rules for getting out are the ones of options_desk.Desk. What differs is
that an order is a request: it can fill late, in part or not at all, and the answer can get lost. So a trade moves through

  waiting   confirmed by the user, market closed
  buying    an order is out at the price asked for. After PATIENCE seconds the rest is cancelled
  open      as many contracts as really filled, at the price really paid. A stop order for them waits at the broker,
            so the stop also works while this program is off
  selling   an order is out at the price offered. After PATIENCE seconds it is replaced by one at the market's price
  problem   the broker's records do not match ours. Nothing more is sent for it until the user has looked

The broker cannot tie a stop to another exit for options, and it sets the contracts aside for the stop. So before any other
exit the stop is cancelled, and nothing is sent until the broker says it is gone: it may have sold in the meantime. The
program still checks the stop itself. That covers a stop the broker refused, and Alpaca does not say what sets one off for
options. Spreads have no stop: the second put caps the loss.

Every order has a name that is saved before it is sent. If the program stops at the worst moment, or the answer is
lost, the order is looked up by that name instead of being sent twice.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from trading.broker import BrokerError, Refused, option_symbol, read_symbol
from trading.nasdaq_options import FUND, SHORT_DTE, SWING_DTE, TESTERS
from trading.rules import RuleError

from .options import bs_price, spread_vols
from .options_desk import Desk, NoQuotes, _at, _years, implied_vol

PATIENCE = 60       # GUESS: seconds before an order that does not fill is given up or replaced
STALE = 20          # GUESS: minutes: older quotes are not traded on while the market is open
MISMATCH = 3        # looks in a row (20 seconds apart) before the broker's records are believed over ours
STOP_LOOKS = 2      # GUESS: looks in a row the price must be under the stop, so one odd quote does not sell
REFUSALS = 3        # times the broker may refuse to close a trade before the user has to look


class BrokerDesk(Desk):
    def __init__(self, folder: Path, broker, **kw):
        super().__init__(Path(folder) / "broker", **kw)  # its own records, apart from the made-up account's
        self.broker = broker

    # ---- prices and balance, from the broker -------------------------------------------
    def account(self, keep: float = 10) -> dict:
        return self._get("account", self.broker.account, keep)

    def quote(self) -> dict:
        q = super().quote()
        if q["open"]:  # both must say so
            q["open"] = self._get("clock", self.broker.is_open, 10)
        if q["open"]:
            q["spot"] = self._get("spot", lambda: self.broker.spot(FUND), 10)
        return q

    def _local(self, t: str) -> pd.Timestamp:
        return pd.Timestamp(t).tz_convert("America/New_York").tz_localize(None)

    def _options(self):
        """The broker's list of QQQ options, in the form Desk uses: {(expiry, strike, is call): (bid, ask)}."""
        def load():
            now, spot = self.now(), super(BrokerDesk, self).quote()["spot"]
            out = {}
            for dte in (SHORT_DTE, SWING_DTE):
                first = now + pd.Timedelta(days=dte)
                out |= self.broker.chain(FUND, first, first + pd.Timedelta(days=6), 0.8 * spot, 1.2 * spot)
            chain = {}
            for symbol, (bid, ask, _) in out.items():
                k = read_symbol(symbol, FUND)
                if k and 0 < bid <= ask:
                    chain[(_at(pd.Timestamp("20" + k[0]), 16), k[1], k[2])] = (bid, ask)
            return chain, spot, now
        return self._get("chain", load)

    def price_option(self, q, expiry, strike, call, iv=None, real=True) -> dict:
        """The broker's own buying and selling price. There is no fallback to an estimate: an order needs a price
        that exists."""
        symbol = option_symbol(FUND, expiry, strike, call)
        two = self._get(("quote", symbol), lambda: self.broker.quotes([symbol]).get(symbol), 5)
        if not two or two[1] <= 0 or two[0] > two[1]:
            raise NoQuotes(f"The broker has no price for {symbol} right now.")
        bid, ask, seen = two[0], two[1], self._local(two[2])
        if q["open"] and self.now() - seen > pd.Timedelta(minutes=STALE):
            raise NoQuotes(f"The broker's price for {symbol} is from {seen:%H:%M}, too old to trade on.")
        try:
            iv = implied_vol((bid + ask) / 2, q["spot"], strike, _years(expiry, max(seen, self.now()) if q["open"] else seen),
                             call)
        except NoQuotes:
            iv = q["vxn"]
        return {"mid": (bid + ask) / 2, "buy": ask, "sell": bid, "iv": iv, "source": "broker"}

    def _model(self, p: dict, q: dict) -> float:
        """The price the past tests would have used for this trade now. Kept with the broker's middle price, to show
        how good the modelled prices are."""
        years = _years(_at(p["expiry"], 16), self.now())
        if not p.get("low"):
            return float(bs_price(q["spot"], p["strike"], years, q["vxn"], p["call"]))
        a, b = (float(bs_price(q["spot"], k, years, v, False)) for k, v in
                zip((p["strike"], p["low"]), spread_vols(q["vxn"], TESTERS[p["key"]]["spread"])))
        return p["strike"] - p["low"] - a + b

    def worth(self, q=None) -> float:
        return self.account()["worth"]

    def _spare(self) -> float:
        return self.account()["power"]

    # ---- orders --------------------------------------------------------------------------
    @staticmethod
    def _symbols(p: dict) -> list[str]:
        """What the trade holds: the option, or the put sold and the put bought."""
        expiry = pd.Timestamp(p["expiry"])
        out = [option_symbol(FUND, expiry, p["strike"], p["call"])]
        return out + [option_symbol(FUND, expiry, p["low"], False)] if p.get("low") else out

    def confirm(self, ticket: str) -> dict:
        with self.lock:
            t = self.tickets.get(str(ticket))
            if t:
                a = self.account(0)
                need = 3 if t.get("low") else 2
                if a["blocked"]:
                    raise RuleError("Your broker has blocked trading in this account.")
                if a["level"] is not None and a["level"] < need:
                    raise RuleError(f"This trade needs options level {need}, and your sim account has level {a['level']}. "
                                    "Change it on your broker's page.")
                mine = {s for p in self.book["positions"] for s in self._symbols(p)}
                if mine & set(self._symbols(t)):
                    # One order could close the other trade, and the broker's records could not tell them apart.
                    raise RuleError("Another open trade already holds this very option.")
            try:
                return super().confirm(ticket)
            except NoQuotes as err:
                raise RuleError(f"{err} Nothing was bought.") from err

    def _send(self, p: dict, way: str, contracts: int, limit: float | None) -> None:
        """Save the order's name, then send it. If the answer is lost, _look finds the order by its name."""
        p["orders"] = p.get("orders", 0) + 1
        p["order"] = {"name": f"{p['id']}-{p['orders']}", "way": way, "contracts": contracts, "sent": self.clock()}
        p["status"] = "buying" if way == "open" else "selling"
        self._write(self.file, self.book)
        single = not p.get("low")
        intents = {"open": ["buy_to_open"], "close": ["sell_to_close"]} if single else {
            "open": ["sell_to_open", "buy_to_open"], "close": ["buy_to_close", "sell_to_close"]}
        if limit is not None and not single:
            # Ours is the money at risk. The broker wants the spread's price, negative when money comes in.
            wide = p["strike"] - p["low"]
            limit = limit - wide if way == "open" else max(wide - limit, 0.01)
        try:
            self.broker.send(p["order"]["name"], list(zip(self._symbols(p), intents[way])), contracts, limit)
        except Refused:
            raise
        except Exception:  # no clear answer, so it may have arrived: _follow finds out
            pass

    # ---- the stop that waits at the broker ----
    def _protect(self, p: dict) -> None:
        """Leave a stop order at the broker for what this trade holds. Its name is saved first, like any order's."""
        if p.get("low") or p["stop"] >= 100 or p.get("guard") or p.get("leaving") or p.get("unguarded", 0) >= REFUSALS:
            return
        p["guards"] = p.get("guards", 0) + 1
        n = p.get("left", p["contracts"])
        p["guard"] = {"name": f"{p['id']}-s{p['guards']}", "contracts": n, "sent": self.clock()}
        self._write(self.file, self.book)
        try:
            self.broker.send(p["guard"]["name"], [(self._symbols(p)[0], "sell_to_close")], n, None,
                             stop=max(p["stop_price"], 0.01))
        except Refused:
            self._unguard(p)
        except Exception:  # no clear answer: _guard_clear finds out
            pass

    @staticmethod
    def _unguard(p: dict) -> None:
        p.pop("guard")
        p["unguarded"] = p.get("unguarded", 0) + 1

    def _guard_clear(self, p: dict) -> bool:
        """See what became of the stop. True if the trade can be looked at further: the stop still waits or is gone.
        False if it is selling, or must go first because the trade is being closed another way."""
        g = p.get("guard")
        if not g:
            return True
        order = self.broker.find(g["name"])
        if order is None:
            if self.clock() - g["sent"] <= PATIENCE:
                return False
            self._unguard(p)
            return True
        if not order.over:
            if p.get("leaving"):
                self.broker.cancel(order)
                return False
            return not order.filled
        if not order.filled:
            self._unguard(p) if not p.get("leaving") else p.pop("guard")
            return True
        if order.price is None:
            self._trouble(p, "The broker filled an order without giving its price. Look at your account there.")
            return False
        p.pop("guard")
        p["leaving"] = "Stop loss"
        return not self._sold(p, order.filled, order.price, g["contracts"])

    def _sold(self, p: dict, filled: int, price: float | None, of: int) -> bool:
        """Book what a closing order sold. True if that was all, and the trade is over."""
        if filled:
            p.setdefault("parts", []).append([filled, price])
        if of > filled:
            p.update(left=of - filled, status="open", hurry=True)  # the rest goes at the market's price at the next look
            return False
        n = sum(k for k, _ in p["parts"])
        p["contracts"] = n
        self._finish(p, sum(k * x for k, x in p["parts"]) / n, p["leaving"])
        return True

    def _enter(self, p: dict, o: dict) -> None:
        q = {"spot": p["spot"], "vxn": p["vxn"]}
        p.update(model=self._model(p, q), mid=o["mid"], asked=o["buy"])
        try:
            self._send(p, "open", p["contracts"], o["buy"])
        except Refused as err:
            raise RuleError(f"The order was not accepted. {err}") from err

    def _paid(self, p: dict, order) -> float | None:
        """The order's average price per share, as money at risk (opening) or value (closing)."""
        if not p.get("low"):
            return order.price
        high, low = self._symbols(p)
        if high in order.legs and low in order.legs:
            return p["strike"] - p["low"] - (order.legs[high] - order.legs[low])
        return None if order.price is None else p["strike"] - p["low"] - abs(order.price)

    def _trouble(self, p: dict, why: str) -> None:
        p.update(status="problem", problem=why)

    def _follow(self, p: dict, q: dict) -> None:
        """See what became of the order that is out."""
        o = p["order"]
        late = self.clock() - o["sent"] > PATIENCE
        order = self.broker.find(o["name"])
        if order is None:
            if late:
                self._trouble(p, "The broker has no record of an order the program sent. Look at your account there.")
            return
        if not order.over:
            if late:
                self.broker.cancel(order)  # what it filled before that is read the next time
            return
        price = self._paid(p, order)
        if order.filled and price is None:
            self._trouble(p, "The broker filled an order without giving its price. Look at your account there.")
            return
        p.pop("order")
        if o["way"] == "open":
            if not order.filled:
                self._drop(p, "The broker rejected the order" if order.status == "rejected" else
                           "Nobody sold at the price asked for in time")
                return
            p["contracts"] = order.filled
            self._opened(p, price)
            self._protect(p)
            return
        self._sold(p, order.filled, price, o["contracts"])

    def _leave(self, p: dict, q: dict, price: float, why: str) -> None:
        p.setdefault("leaving", why)
        if price <= 0 and not p.get("hurry"):
            return  # nobody pays anything for it now. Tried again at every look
        if p.get("guard") and not self._guard_clear(p):  # this asked to cancel the stop. Often it is gone at once
            if p not in self.book["positions"] or p["status"] != "open" or not self._guard_clear(p):
                return
        if p not in self.book["positions"]:
            return
        try:
            self._send(p, "close", p.get("left", p["contracts"]), None if p.get("hurry") else price)
        except Refused as err:
            p.pop("order", None)
            p["status"], p["refused"] = "open", p.get("refused", 0) + 1
            if p["refused"] >= REFUSALS:
                self._trouble(p, f"The broker refuses to close this trade. {err}")

    def _matches(self, p: dict, q: dict) -> bool:
        """Does the broker hold what we think it does? It can be sold there by hand, exercised or expired."""
        held = self._get("positions", self.broker.positions, 5)
        n, symbols = p.get("left", p["contracts"]), self._symbols(p)
        want = [n] if len(symbols) == 1 else [-n, n]
        if all(held.get(s, 0) * (1 if w > 0 else -1) >= abs(w) for s, w in zip(symbols, want)):
            p["off"] = 0
            return True
        if self.now() >= _at(p["expiry"], 16) and not any(held.get(s) for s in symbols):
            if not p.get("parts") and self._settled(p, q) == 0:
                self._finish(p, 0.0, "Expired worthless")
                return False
        p["off"] = p.get("off", 0) + 1
        if p["off"] >= MISMATCH:
            self._trouble(p, "Your broker account does not hold what the program bought. It may have been closed there, "
                             "exercised or expired. Look at your account there.")
        return False

    def _look(self, p: dict, q: dict) -> None:
        if p["status"] == "waiting":
            try:
                return self._try_fill(p, q)
            except RuleError as err:  # refused by the broker: do not send it again every 20 seconds
                return self._drop(p, str(err))
        if p["status"] == "problem":
            return
        if p["status"] in ("buying", "selling"):
            return self._follow(p, q)
        if not self._guard_clear(p) or not self._matches(p, q) or not q["open"]:
            return
        last_day = self.now().normalize() >= pd.Timestamp(p["expiry"])
        try:
            p["last"] = self._mark(p, q)["sell"]
        except NoQuotes:
            if not p.get("leaving") and not last_day:
                raise
            p["hurry"] = True  # it has to go, price or not
            return self._leave(p, q, 1.0, p.get("leaving", "Sold before it expired"))
        # On the last day the broker would turn it into shares, or close it itself.
        if last_day:
            p["hurry"] = True
        why = p.get("leaving") or ("Sold before it expired" if last_day else self._why_sell(p, q, p["last"]))
        if why:
            self._leave(p, q, p["last"], why)
        elif p["last"] > p["stop_price"]:  # under it, the broker could refuse a stop. The program's own check is on it
            self._protect(p)

    def _why_sell(self, p, q, price):
        why = super()._why_sell(p, q, max(price, 0.001))  # a spread has no stop, so no price of it is one
        p["under"] = p.get("under", 0) + 1 if why == "Stop loss" else 0
        return why if why != "Stop loss" or p["under"] >= STOP_LOOKS else None

    def close(self, trade: str) -> dict:
        with self.lock:
            p = next((p for p in self.book["positions"] if p["id"] == trade), None)
            if p and p["status"] == "problem":
                if p.get("guard") and not self.broker.positions().get(self._symbols(p)[0]):
                    order = self.broker.find(p["guard"]["name"])  # nothing left to protect
                    if order and not order.over:
                        self.broker.cancel(order)
                self._drop(p, p["problem"])
                self._write(self.file, self.book)
                return self.status()
            if p and p["status"] in ("buying", "selling"):
                order = self.broker.find(p["order"]["name"])
                if order and not order.over and p["status"] == "buying":
                    self.broker.cancel(order)
                    return self.status()
                raise RuleError("An order for this trade is with your broker. Try again in a minute.")
            try:
                return super().close(trade)
            except NoQuotes as err:
                raise RuleError(f"{err} Try again in a minute.") from err

    def find(self, risk=None, start=None) -> dict:
        return super().find(risk, None)  # the account's size is the broker's to say

    def status(self) -> dict:
        with self.lock:
            error = None
            try:
                a = self.account()
            except BrokerError as err:
                old = self.downloads.get("account")
                if not old:
                    raise
                a, error = old[1], str(err)
                self.downloads["account"] = (self.clock(), a)  # so that the page does not wait at every request
            if "first" not in self.book:
                self.book["first"] = a["worth"]
                self._write(self.file, self.book)
            made = [t["mid"] / t["model"] - 1 for t in self.book["closed"] + self.book["positions"] if t.get("model")]
            s = super().status()
            return s | {"cash": a["cash"], "worth": a["worth"], "start": self.book["first"], "broker": {
                "name": self.broker.name, "number": a["number"], "level": a["level"], "error": error,
                "model_off": 100 * sum(made) / len(made) if made else None}}


__all__ = ["BrokerDesk"]
