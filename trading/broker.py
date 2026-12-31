"""Talks to a brokerage SIM account. Alpaca is the first broker here: its sim ("paper") accounts are free and
let a program trade options, spreads included.

Only the sim address is in this file, and sim keys do not work anywhere else, so nothing here can touch real money.
A second broker needs a class with the same methods as Alpaca. Brennan's plan is a real account later. That must
stay a separate, deliberate change, made only when Brennan asks for it.

The keys stay on this computer, in a file outside the project (see KEYS). `python broker_setup.py` saves them.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

KEYS = Path.home() / ".nasdaq-options" / "alpaca-sim.json"
SIM = "https://paper-api.alpaca.markets"
DATA = "https://data.alpaca.markets"
OVER = {"filled", "canceled", "expired", "rejected", "done_for_day", "replaced"}  # nothing more will fill


class BrokerError(OSError):
    """The broker said no, or could not be reached. The message is meant for the user."""


class Refused(BrokerError):
    """The broker answered and did not accept the request, so nothing happened."""


@dataclass(frozen=True)
class Order:
    id: str
    status: str
    filled: int                        # whole contracts
    price: float | None                # average, per share. None for a spread: see legs
    legs: dict = field(default_factory=dict)  # option symbol: average price

    @property
    def over(self) -> bool:
        return self.status in OVER


def option_symbol(fund: str, expiry, strike: float, call: bool) -> str:
    return f"{fund}{expiry:%y%m%d}{'C' if call else 'P'}{round(strike * 1000):08d}"


def save_keys(key: str, secret: str, path: Path = KEYS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump({"key": key, "secret": secret}, f)
    path.chmod(0o600)  # also if the file was there before


class Alpaca:
    name = "Alpaca sim account"

    def __init__(self, key: str, secret: str, send=None):
        self._headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        self._send = send or self._http

    @classmethod
    def from_file(cls, path: Path = KEYS) -> "Alpaca | None":
        """The saved account, or None if none was set up."""
        if not path.exists():
            return None
        try:
            k = json.loads(path.read_text())
            return cls(k["key"], k["secret"])
        except (ValueError, KeyError, TypeError) as err:
            raise BrokerError("The saved broker keys cannot be read. Run python broker_setup.py again.") from err

    def _http(self, method: str, url: str, body=None):
        req = urllib.request.Request(url, method=method, headers=self._headers | {"Content-Type": "application/json"},
                                     data=None if body is None else json.dumps(body).encode())
        with urllib.request.urlopen(req, timeout=15) as r:
            raw = r.read()
        return json.loads(raw) if raw else None

    def _ask(self, method: str, url: str, body=None, **query):
        if query:
            url += "?" + urllib.parse.urlencode(query)
        try:
            return self._send(method, url, body)
        except urllib.error.HTTPError as err:
            if err.code in (401, 403) and method == "GET":
                raise Refused("Alpaca did not accept the saved keys. Run python broker_setup.py again, with the keys "
                              "of your paper account.") from err
            try:
                why = json.loads(err.read()).get("message", "")
            except (ValueError, AttributeError, OSError):
                why = ""
            kind = Refused if 400 <= err.code < 500 and err.code not in (408, 429) else BrokerError
            raise kind(f"Alpaca answered: {why or f'error {err.code}'}") from err
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, ValueError) as err:
            raise BrokerError("Could not reach Alpaca. Check the internet connection.") from err

    # ---- looking ------------------------------------------------------------------
    def account(self) -> dict:
        a = self._ask("GET", f"{SIM}/v2/account")
        level = a.get("options_trading_level", a.get("options_approved_level"))
        return {"number": f"...{str(a.get('account_number', ''))[-4:]}", "worth": float(a["equity"]),
                "cash": float(a["cash"]), "power": float(a.get("options_buying_power") or a["buying_power"]),
                "buying": float(a["buying_power"]), "level": None if level is None else int(level),
                "blocked": any(a.get(k) for k in ("trading_blocked", "account_blocked", "trade_suspended_by_user"))}

    def is_open(self) -> bool:
        return bool(self._ask("GET", f"{SIM}/v2/clock")["is_open"])

    def closes(self):
        """When the session that is on ends, in New York time."""
        end = self._ask("GET", f"{SIM}/v2/clock")["next_close"]
        return datetime.fromisoformat(end).astimezone(ZoneInfo("America/New_York")).replace(tzinfo=None)

    def spot(self, fund: str) -> float:
        """The last trade seen on IEX, the exchange whose prices are free."""
        return float(self._ask("GET", f"{DATA}/v2/stocks/{fund}/trades/latest", feed="iex")["trade"]["p"])

    def positions(self) -> dict[str, int]:
        """Contracts or shares held of each symbol. Negative if sold."""
        return {p["symbol"]: int(float(p["qty"])) * (-1 if p.get("side") == "short" and float(p["qty"]) > 0 else 1)
                for p in self._ask("GET", f"{SIM}/v2/positions")}

    @staticmethod
    def _quotes(found: dict) -> dict:
        out = {}
        for symbol, s in found.items():
            q = s.get("latestQuote")
            if q:
                out[symbol] = (float(q["bp"]), float(q["ap"]), q["t"])
        return out

    def chain(self, fund: str, first, last, low: float, high: float) -> dict:
        """{symbol: (bid, ask, time)} for every option expiring from `first` to `last` near the price. On a free
        account these come from Alpaca's "indicative" feed: close to the market, but not the exact quotes."""
        out, page = {}, {}
        for _ in range(20):
            r = self._ask("GET", f"{DATA}/v1beta1/options/snapshots/{fund}", limit=1000,
                          expiration_date_gte=f"{first:%Y-%m-%d}", expiration_date_lte=f"{last:%Y-%m-%d}",
                          strike_price_gte=round(low), strike_price_lte=round(high), **page)
            out |= self._quotes(r["snapshots"])
            if not r.get("next_page_token"):
                break
            page = {"page_token": r["next_page_token"]}
        return out

    def quotes(self, symbols: list[str]) -> dict:
        r = self._ask("GET", f"{DATA}/v1beta1/options/snapshots", symbols=",".join(symbols), limit=1000)
        return self._quotes(r["snapshots"])

    # ---- orders -------------------------------------------------------------------
    def _order(self, o: dict) -> Order:
        legs = {x["symbol"]: float(x["filled_avg_price"]) for x in o.get("legs") or [] if x.get("filled_avg_price")}
        price = o.get("filled_avg_price")
        return Order(o["id"], o["status"], int(float(o.get("filled_qty") or 0)), float(price) if price else None, legs)

    def send(self, name: str, legs: list[tuple[str, str]], contracts: int, limit: float | None,
             stop: float | None = None) -> Order:
        """Send one order, good for today. `legs` is [(symbol, intent)], intent such as "buy_to_open". `limit` is per
        share, and negative when money comes in; None takes the market's price. With `stop`, one option is sold at the
        market's price once it falls to that, and the order stays at the broker until then. `name` is ours and unique,
        so that an order can be found again if the answer to this gets lost."""
        body = {"qty": str(contracts), "type": "market" if limit is None else "limit", "time_in_force": "day",
                "client_order_id": name}
        if limit is not None:
            body["limit_price"] = f"{limit:.2f}"
        if stop is not None:
            body |= {"type": "stop", "stop_price": f"{stop:.2f}", "time_in_force": "gtc"}
        side = lambda intent: intent.split("_")[0]
        if len(legs) == 1:
            body |= {"symbol": legs[0][0], "side": side(legs[0][1]), "position_intent": legs[0][1]}
        else:
            body |= {"order_class": "mleg", "legs": [
                {"symbol": s, "ratio_qty": "1", "side": side(i), "position_intent": i} for s, i in legs]}
        return self._order(self._ask("POST", f"{SIM}/v2/orders", body))

    def send_shares(self, name: str, symbol: str, shares: int, stop: float | None = None) -> Order:
        """Buy shares, or sell or short them if `shares` is negative, at the market's price today. With `stop`, only once
        the price gets there, and the order waits at the broker until then."""
        body = {"symbol": symbol, "qty": str(abs(shares)), "side": "buy" if shares > 0 else "sell", "type": "market",
                "time_in_force": "day", "client_order_id": name}
        if stop is not None:
            body |= {"type": "stop", "stop_price": f"{stop:.2f}", "time_in_force": "gtc"}
        return self._order(self._ask("POST", f"{SIM}/v2/orders", body))

    def find(self, name: str) -> Order | None:
        """The order we gave this name, or None if Alpaca does not have it."""
        try:
            o = self._ask("GET", f"{SIM}/v2/orders:by_client_order_id", client_order_id=name)
        except Refused as err:
            if isinstance(err.__cause__, urllib.error.HTTPError) and err.__cause__.code == 404:
                return None
            raise
        return self._order(self._ask("GET", f"{SIM}/v2/orders/{urllib.parse.quote(o['id'])}", nested="true"))

    def cancel(self, order: Order) -> None:
        """Ask to cancel. It can still fill meanwhile, so look at the order again afterwards."""
        try:
            self._ask("DELETE", f"{SIM}/v2/orders/{urllib.parse.quote(order.id)}")
        except Refused:
            pass  # already over


def read_symbol(symbol: str, fund: str):
    """(yymmdd, strike, is call) of an option symbol, or None."""
    k = re.fullmatch(rf"{fund}(\d{{6}})([CP])(\d{{8}})", symbol)
    return (k[1], int(k[3]) / 1000, k[2] == "C") if k else None


__all__ = ["Alpaca", "BrokerError", "KEYS", "Order", "Refused", "option_symbol", "read_symbol", "save_keys"]
