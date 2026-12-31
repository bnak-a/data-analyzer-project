"""The options desk: looks for a QQQ options trade right now, and trades it with PRETEND money.

  find     run every tester in trading/nasdaq_options.py on fresh prices, all at the same time. Rank them by
           their evidence from practice days, and see which have a signal at this moment
  ticket   for a signal: which option, how many, the stop, the target, when to get out, and what
           happens if the strategy knows nothing (simulated)
  good     it is a good time to trade only if a strategy with enough evidence has a signal now
  confirm  nothing is bought until the user confirms that ticket. It is priced again at that moment
  watch    while the program runs, sell at the stop, the target, the time limit or the strategy's own exit

One difference from the tests: here stops and targets are checked every 20 seconds and sold at once. The
tests only see bar closes, once a day for the strategies that hold for days. So live, more trades hit
their stop, and they lose less beyond it.

Here the account is made up too, and nothing is sent anywhere. analysis/broker_desk.py does the same on a
brokerage's sim account.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import AbstractHolidayCalendar, GoodFriday, Holiday, nearest_workday

from simulation import fetch_chart, parse_chart
from trading.nasdaq_options import FUND, TESTERS, TRIED, VOL_INDEX, expiry_days, most_days
from trading.rules import (TIMEFRAMES, RuleError, _number, clean_strategy, describe_condition, evaluate, mirror,
                           run)

from .options import (RISK, YEAR, align_vol, bs_price, cost_of, odds, size, spread_strikes, spread_vols,
                      test_options)
from .verdict import Stock, lock_bar, stock_from_chart

START = 200_000.0   # GUESS: pretend dollars. At 2% risk, one put spread on QQQ needs about this much
FRESH = 60          # seconds to reuse a download
TICKET = 300        # seconds a ticket can be confirmed
COMMISSION = 0.0065  # GUESS: per share, $0.65 a contract
CHAIN = f"https://cdn.cboe.com/api/global/delayed_quotes/options/{FUND}.json"


class NoQuotes(Exception):
    """Real option prices are not available, so the model's price is used."""


def download_chain() -> dict:
    """Every QQQ option with its buying and selling price, from Cboe. About 15 minutes old."""
    req = urllib.request.Request(CHAIN, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.load(r)


def implied_vol(price: float, spot: float, strike: float, years: float, call: bool) -> float:
    lo, hi = 0.01, 4.0
    if not bs_price(spot, strike, years, lo, call) < price < bs_price(spot, strike, years, hi, call):
        raise NoQuotes("a price that no volatility explains")
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if bs_price(spot, strike, years, mid, call) < price else (lo, mid)
    return (lo + hi) / 2


class _Closed(AbstractHolidayCalendar):
    """The market holidays that can fall on a Friday."""
    rules = [Holiday("New Year", month=1, day=1), GoodFriday,
             Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
             Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
             Holiday("Christmas", month=12, day=25, observance=nearest_workday)]


def _at(day, hour: float) -> pd.Timestamp:
    return pd.Timestamp(day).normalize() + pd.Timedelta(hours=hour)


def _years(expiry: pd.Timestamp, now: pd.Timestamp) -> float:
    return max((expiry - now).total_seconds() / 60, 0) / YEAR


class Desk:
    """One pretend account and the testers. `fetch`, `chain` and `clock` can be replaced in tests."""

    def __init__(self, folder: Path, fetch=fetch_chart, chain=download_chain, clock=time.time,
                 n_paths: int = 1000):
        self.file, self.saved = Path(folder) / "account.json", Path(folder) / "research.json"
        self.fetch, self.chain, self.clock, self.n_paths = fetch, chain, clock, n_paths
        self.researching = threading.Lock()
        self.lock, self.downloads, self.tickets = threading.RLock(), {}, {}
        self.book = (json.loads(self.file.read_text()) if self.file.exists() else
                     {"start": START, "cash": START, "risk": RISK, "positions": [], "closed": []})
        self.research = json.loads(self.saved.read_text()) if self.saved.exists() else {}

    def _write(self, path: Path, data) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(path)

    # ---- prices --------------------------------------------------------------------
    def now(self) -> pd.Timestamp:
        return pd.Timestamp(self.clock(), unit="s", tz="UTC").tz_convert("America/New_York").tz_localize(None)

    def _get(self, key, load, keep: float = FRESH):
        old = self.downloads.get(key)
        if old and self.clock() - old[0] < keep:
            return old[1]
        x = load()
        self.downloads[key] = (self.clock(), x)
        return x

    def stock(self, tf: str) -> Stock:
        t = TIMEFRAMES[tf]
        return self._get(("stock", tf), lambda: stock_from_chart(FUND, t, self.fetch(FUND, t.span, t.interval)))

    def finished(self, tf: str) -> Stock:
        """The bars that are over. Yahoo's list can hold one that ends within the minute."""
        s = self.stock(tf)
        return s.before(int(np.sum(s.index <= self.now())))

    def vol_index(self, tf: str) -> pd.Series:
        t = TIMEFRAMES[tf]

        def load():
            c = self.fetch(VOL_INDEX, t.span, t.interval)
            if t.intraday:
                return parse_chart(c, t.interval)
            day = pd.to_datetime(c["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
            v = pd.Series(c["indicators"]["quote"][0]["close"], day.tz_localize(None).normalize(), dtype=float)
            return v[~v.index.duplicated(keep="last")]
        return self._get(("vol", tf), load)

    def quote(self) -> dict:
        """QQQ and VXN now, and whether the market is open: the session is on and prices are moving."""
        def load():
            q, v = (self.fetch(x, "1d", "5m")["meta"] for x in (FUND, VOL_INDEX))
            local = lambda s: pd.Timestamp(s, unit="s", tz="UTC").tz_convert("America/New_York").tz_localize(None)
            reg = q["currentTradingPeriod"]["regular"]
            return {"spot": float(q["regularMarketPrice"]), "seen": local(q["regularMarketTime"]),
                    "opens": local(reg["start"]), "closes": local(reg["end"]),
                    "vxn": float(v["regularMarketPrice"]) / 100}
        q = dict(self._get("quote", load, 10))
        now = self.now()
        q["open"] = q["opens"] <= now < q["closes"] and q["seen"] >= q["opens"]
        return q

    def _options(self) -> tuple[dict, float, pd.Timestamp | None]:
        """({(expiry, strike, is call): (bid, ask)}, QQQ's price when they were seen, that time)."""
        def load():
            try:
                d = self.chain()["data"]
                out = {}
                for o in d["options"]:
                    k = re.fullmatch(rf"{FUND}(\d{{6}})([CP])(\d{{8}})", o["option"])
                    bid, ask = float(o.get("bid") or 0), float(o.get("ask") or 0)
                    if k and 0 < bid <= ask:
                        out[(_at(pd.Timestamp("20" + k[1]), 16), int(k[3]) / 1000, k[2] == "C")] = (bid, ask)
                seen = pd.Timestamp(d["last_trade_time"])
                return out, float(d["current_price"]), min(seen, self.now())
            except (OSError, ValueError, KeyError, TypeError):
                return {}, 0.0, None
        return self._get("chain", load)

    def price_option(self, q: dict, expiry: pd.Timestamp, strike: float, call: bool,
                     iv: float | None = None, real: bool = True) -> dict:
        """The option's buying and selling price now. With Cboe's quotes: the volatility and the gap between
        buyers and sellers are theirs, moved to QQQ's latest price because their quotes are older.
        Without, or if not `real`: priced at `iv`, or at the volatility index. A trade bought at a modelled
        price stays modelled, or the switch between the two would look like a profit or loss."""
        now = self.now()
        chain, then, seen = self._options()
        two = chain.get((expiry, strike, call)) if real else None
        source = "model"
        if two and then:
            try:
                iv = implied_vol(sum(two) / 2, then, strike, _years(expiry, seen), call)
                source = "cboe"
            except NoQuotes:
                pass
        iv = iv or q["vxn"]
        mid = float(bs_price(q["spot"], strike, _years(expiry, now), iv, call))
        half = (two[1] - two[0]) / 2 + COMMISSION if source == "cboe" else float(cost_of(mid, q["spot"]))
        return {"mid": mid, "buy": mid + half, "sell": max(mid - half, 0.0), "iv": iv, "source": source}

    def pick_option(self, q: dict, dte: int, call: bool) -> tuple[pd.Timestamp, float]:
        """(expiry, strike): at the money, expiring at least `dte` days away. If Cboe's list is missing, a
        Friday, because every Friday has QQQ options unless it is a holiday."""
        first = _at(self.now(), 16) + pd.Timedelta(days=dte)
        real = [k[:2] for k in self._options()[0] if k[2] == call and k[0] >= first]
        if real:
            expiry = min(e for e, _ in real)
            return expiry, min((s for e, s in real if e == expiry), key=lambda s: abs(s - q["spot"]))
        friday = first + pd.Timedelta(days=(4 - first.weekday()) % 7)
        shut = len(_Closed().holidays(friday.normalize(), friday.normalize())) > 0
        return friday - pd.Timedelta(days=int(shut)), float(round(q["spot"]))

    def price_trade(self, q: dict, t: dict, iv: list | None = None, real: bool = True) -> dict:
        """Buying and selling price now of what a ticket or position holds. A sold put spread counts as bought for
        the money at risk (see analysis/options.py), so its value rises when the puts get cheaper."""
        expiry = _at(t["expiry"], 16)
        a = self.price_option(q, expiry, t["strike"], t["call"], iv and iv[0], real)
        if not t.get("low"):
            return a | {"iv": [a["iv"]]}
        b = self.price_option(q, expiry, t["low"], False, iv and iv[1], real)
        if a["source"] != b["source"]:  # both from Cboe, or both modelled
            return self.price_trade(q, t, iv, False)
        wide = t["strike"] - t["low"]
        return {"mid": wide - a["mid"] + b["mid"], "buy": wide - a["sell"] + b["buy"],
                "sell": max(wide - a["buy"] + b["sell"], 0.0), "iv": [a["iv"], b["iv"]], "source": a["source"]}

    def pick_spread(self, q: dict, dte: int, spread: dict) -> tuple[pd.Timestamp, float, float]:
        """(expiry, put sold, put bought), at strikes that exist if Cboe's list is there."""
        expiry, _ = self.pick_option(q, dte, False)
        there = sorted(k[1] for k in self._options()[0] if k[0] == expiry and not k[2])
        near = lambda x: min(there, key=lambda s: abs(s - x)) if there else float(round(x))
        high, low = map(near, spread_strikes(q["spot"], q["vxn"], dte, spread))
        if low >= high:
            raise RuleError("There are no two suitable puts for a spread right now.")
        return expiry, high, low

    # ---- research --------------------------------------------------------------------
    def test(self, key: str) -> dict:
        """The tester's evidence on practice days. Kept until those days change."""
        stock = self.stock(TESTERS[key]["timeframe"])
        stock = stock.before(lock_bar(stock))
        stamp = f"{stock.dates[0]} {stock.dates[-1]} {self.n_paths} {TRIED}"
        old = self.research.get(key)
        if not old or old["stamp"] != stamp:
            vol = align_vol(stock, self.vol_index(stock.tf.key))
            old = {"stamp": stamp, **test_options(key, stock, vol, self.n_paths)}
            self.research[key] = old
        return old

    def _ahead(self, stock: Stock, q: dict) -> Stock:
        """The bars up to now, then the rest of the day and the start of the next with the price standing
        still, so the rules know how far away the close is."""
        tf, last = stock.tf, stock.index[-1]
        if tf.intraday:
            end = q["closes"] if q["closes"].normalize() == last.normalize() else _at(last, 16)
            more = list(pd.date_range(last, end, freq=f"{tf.minutes}min")[1:])
            if last < end and (not more or more[-1] < end):
                more.append(end)  # the last hourly bar is half an hour long
            more += list(pd.date_range(_at(last, 9.5) + pd.Timedelta(days=1), periods=3, freq=f"{tf.minutes}min")[1:])
        else:
            more = list(pd.date_range(last, periods=3)[1:])
        flat = np.full(len(more), stock.close[-1])
        idx = stock.index.append(pd.DatetimeIndex(more))
        return Stock.from_series(stock.name, tf, pd.Series(np.append(stock.close, flat), idx),
                                 pd.Series(np.append(stock.open, flat), idx))

    def signal(self, key: str) -> dict:
        """What the tester does at the last completed bar, by the same replay the tests use: 1 opens a call, -1
        a put, 0 nothing. `state` is "now", "late" (it opened a trade earlier that it still holds, or
        it is too late to follow) or "none"."""
        t = TESTERS[key]
        tf, stock, q = TIMEFRAMES[t["timeframe"]], self.finished(t["timeframe"]), self.quote()
        s, bar, i = clean_strategy(t["strategy"], tf), stock.index[-1], len(stock.index) - 1
        if t.get("any_day"):
            on = all(bool(evaluate(c, stock.market(), tf)[0, -1]) for c in s["entry"])
            state = "none" if not on else "late" if self._missed(key, str(bar), q) else "now"
            return {"sign": int(on), "state": state, "bar": str(bar)}
        tr = run(s, self._ahead(stock, q).market(), tf)
        k = np.flatnonzero((tr.buy <= i) & (tr.sell > i))
        out = {"sign": 0, "state": "none", "bar": str(bar)}
        if not len(k):
            return out
        k = k[0]
        sign = int(np.broadcast_to(tr.signs(s["side"]), tr.row.shape)[k])
        out |= {"sign": sign, "bar": str(stock.index[tr.buy[k]])}
        fresh = tr.buy[k] == i and not self._missed(key, out["bar"], q)
        return out | {"state": "now" if fresh else "late"}

    def _missed(self, key: str, signal_bar: str, q: dict) -> bool:
        """Is it too late to follow a signal from this bar? GUESS: it can be followed for 15 minutes, or
        until the next bar if that is sooner. A daily one can be for 30 minutes from the next session's open."""
        tf, bar, now = TIMEFRAMES[TESTERS[key]["timeframe"]], pd.Timestamp(signal_bar), self.now()
        if tf.intraday:
            return now > bar + pd.Timedelta(minutes=min(15, tf.minutes)) or now >= q["closes"] > bar
        if self.finished("1d").index[-1] > bar:
            return True
        # On a holiday no price is seen after the opening time, so the signal keeps.
        return q["opens"] > _at(bar, 16) and q["seen"] >= q["opens"] and now > q["opens"] + pd.Timedelta(minutes=30)

    @staticmethod
    def checks(key: str) -> str:
        """When to look for this tester's signal."""
        t = TESTERS[key]
        if t["timeframe"] == "1d":
            return "after the market closes at 16:00, for the next morning's open"
        c = next((c for c in t["strategy"]["entry"] if c["type"] == "time"))
        if c["from"] == c["to"]:
            return f"at {c['from'].lstrip('0')}, and it stays open for {15 if t['timeframe'] == '1h' else 5} minutes"
        return f"every 5 minutes from {c['from'].lstrip('0')} to {c['to'].lstrip('0')}"

    def _ticket(self, key: str, sig: dict, res: dict, q: dict) -> dict:
        t, now, call = TESTERS[key], self.now(), sig["sign"] > 0
        tf, s = TIMEFRAMES[t["timeframe"]], clean_strategy(t["strategy"], TIMEFRAMES[t["timeframe"]])
        spread, low, iv = t.get("spread"), None, None
        if spread:
            call, iv = False, list(spread_vols(q["vxn"], spread))
            expiry, strike, low = self.pick_spread(q, expiry_days(key), spread)
        else:
            expiry, strike = self.pick_option(q, expiry_days(key), call)
        what = {"call": call, "expiry": str(expiry.date()), "strike": strike, "low": low}
        o = self.price_trade(q, what, iv)
        n = size(self.worth(q), self.book["risk"], o["buy"], res["stop"])
        ex, both = s["exit"], s["side"] == "both"
        rules = [describe_condition(c if call or not both else mirror(c)) for c in ex["when"]]
        hourly = self.stock("1h")
        r = np.diff(np.log(hourly.close[-21 * 7:]))
        nights = hourly.new_day[-21 * 7 + 1:]
        night_share = float(np.clip(np.sum(r[nights] ** 2) / np.sum(r**2), 0.05, 0.9))
        left = max(int((q["closes"] - now).total_seconds() // 300), 0) if q["open"] else 0
        if ex["end_of_day"]:
            steps, days, out_by, last = max(left - 1, 1), 0, f"today at {q['closes'] - pd.Timedelta(minutes=5):%H:%M}", False
        elif tf.intraday:
            steps, days, out_by, last = max(left, 1), 1, "at the next market open", True
        else:
            days = int(min(tf.bars(ex["hold"], "") if ex["hold"] else 10**6, most_days(key)))
            steps, last, out_by = 78, True, f"at the open {days} trading day{'s' if days > 1 else ''} later"
        chances = odds(q["spot"], strike, call, o["buy"], o["iv"][0], float(np.sqrt(np.sum(r**2) * 252 / 21)), res["stop"],
                       res["target"], steps, days, _years(expiry, now) * 365, night_share, last, low=low, iv_low=o["iv"][-1])
        return {"id": uuid.uuid4().hex[:12], "made": self.clock(), "key": key, "name": t["name"], **what, "price": o["buy"], "mid": o["mid"], "iv": o["iv"],
                "source": o["source"], "spot": q["spot"], "stop": res["stop"], "target": res["target"],
                "stop_price": o["buy"] * (1 - res["stop"] / 100),
                "target_price": o["buy"] * (1 + res["target"] / 100) if res["target"] else None,
                "out_by": out_by, "out_when": rules, "chances": chances, "signal_bar": sig["bar"],
                "open_now": q["open"], **n}

    def find(self, risk=None, start=None) -> dict:
        """Run every tester and report. Takes about 20 seconds the first time on a day, then a few."""
        began = time.time()
        with self.lock:
            if risk is not None:
                self.book["risk"] = _number(risk, "Risk per trade", 0.1, 10)
            if start is not None:
                start = _number(start, "Account size", 1000, 1e8)
                if start != self.book["start"]:
                    if self.book["positions"] or self.book["closed"]:
                        raise RuleError("The account size cannot change once trades have been made. "
                                        "Delete the options_log folder to start over.")
                    self.book["start"] = self.book["cash"] = start
        with self.researching:  # not self.lock: open trades are still watched meanwhile
            with ThreadPoolExecutor(4) as pool:  # downloads first, so that no two testers fetch the same
                list(pool.map(lambda f: f(), [self.quote, self._options, *(
                    lambda tf=tf, g=g: g(tf) for tf in ("1d", "1h", "5m") for g in (self.stock, self.vol_index))]))
                results = dict(zip(TESTERS, pool.map(self.test, TESTERS)))
            self._write(self.saved, self.research)
        with self.lock:
            self._write(self.file, self.book)
            q = self.quote()
            order = {"promising": 0, "unsure": 1, "fails": 2}
            ranked = sorted(TESTERS, key=lambda k: (order[results[k]["verdict"]["label"]], results[k]["p"]))
            rows = []
            for i, key in enumerate(ranked):
                t, sig, res = TESTERS[key], self.signal(key), results[key]
                row = {"rank": i + 1, "key": key, "checks": self.checks(key), "signal": sig, "result": res,
                       "sides": 2 if t["strategy"]["side"] == "both" else 1,
                       **{k: t[k] for k in ("name", "idea", "source", "url", "record", "flaws", "timeframe")},
                       "execute": t.get("execute"), "trial": bool(t.get("trial"))}
                if sig["state"] == "now" and not self._used(key, sig["bar"]):
                    try:
                        row["ticket"] = self._ticket(key, sig, res, q)
                        self.tickets[row["ticket"]["id"]] = row["ticket"]
                    except (NoQuotes, RuleError) as err:  # no trade from this one, the others go on
                        row["no_ticket"] = str(err)
                rows.append(row)
            proven = [r["result"]["verdict"]["label"] == "promising" for r in rows]
            return {"when": str(self.now())[:16], "open": q["open"], "spot": q["spot"], "vxn": 100 * q["vxn"],
                    "seconds": time.time() - began, "real_quotes": bool(self._options()[0]), "testers": rows,
                    "tried": TRIED, "proven": any(proven),
                    # Only a strategy that earned its evidence makes this a good time to trade. The best of
                    # a weak set does not, however strong its signal looks.
                    "good": any(p and "ticket" in r for p, r in zip(proven, rows)),
                    "account": self.status()}

    # ---- trading ----------------------------------------------------------------------
    def _used(self, key: str, bar: str) -> bool:
        """Is a trade from this strategy open, or was this very signal traded already?"""
        return (any(p["key"] == key for p in self.book["positions"]) or
                any(p["key"] == key and p["signal_bar"] == bar for p in self.book["closed"]))

    def _mark(self, p: dict, q: dict) -> dict:
        """The option's price now. Its volatility follows Cboe's quote, or moves with the index."""
        iv = [x * q["vxn"] / p["vxn"] for x in p["iv"]]
        return self.price_trade(q, p, iv, p["source"] == "cboe")

    def worth(self, q: dict | None = None) -> float:
        """Cash plus what the open options would sell for (last seen price)."""
        return self.book["cash"] + sum(100 * p["contracts"] * p.get("last", p["price"] or 0)
                                       for p in self.book["positions"] if p["status"] == "open")

    def confirm(self, ticket: str) -> dict:
        """The user said yes to this ticket. Buys at the price now, or at the next open if closed."""
        with self.lock:
            t = self.tickets.pop(str(ticket), None)
            if not t or self.clock() - t["made"] > TICKET:
                raise RuleError("This trade is more than 5 minutes old, so its prices are out of date. "
                                "Look for trades again.")
            if self._used(t["key"], t["signal_bar"]):
                raise RuleError("You already made this strategy's trade.")
            q = self.quote()
            if self._missed(t["key"], t["signal_bar"], q):
                raise RuleError("The signal for this trade has passed. Look for trades again.")
            if t["contracts"] < 1:
                raise RuleError("One contract would risk more than you allow for one trade.")
            p = {**{k: t[k] for k in ("id", "key", "name", "call", "expiry", "strike", "low", "contracts", "stop", "target",
                                      "signal_bar", "iv", "source")},
                 "status": "waiting", "confirmed": str(self.now())[:19], "price": None}
            self.book["positions"].append(p)
            try:
                self._try_fill(p, q)
            except Exception:  # an error message must mean that nothing was bought
                self.book["positions"].remove(p)
                self._write(self.file, self.book)
                raise
            self._write(self.file, self.book)
            return p

    def _try_fill(self, p: dict, q: dict) -> None:
        if not q["open"]:
            return
        if self._missed(p["key"], p["signal_bar"], q):
            self._drop(p, "The program was not running when this trade could be made")
            return
        spread = TESTERS[p["key"]].get("spread")
        iv = p["iv"] if p["source"] == "cboe" else list(spread_vols(q["vxn"], spread)) if spread else None
        o = self.price_trade(q, p, iv)
        # The price moved since the ticket was made. Never risk more than allowed because of that.
        most = size(self.worth(), self.book["risk"], o["buy"], p["stop"])["contracts"]
        p["contracts"] = min(p["contracts"], most, int(self._spare() // (100 * o["buy"])))
        if p["contracts"] < 1:
            self._drop(p, "The option became too expensive for the risk you allow")
            return
        p.update(iv=o["iv"], vxn=q["vxn"], spot=q["spot"], source=o["source"], last=o["sell"])
        self._enter(p, o)

    def _spare(self) -> float:
        return self.book["cash"]

    def _enter(self, p: dict, o: dict) -> None:
        self._opened(p, o["buy"])
        self.book["cash"] -= 100 * p["contracts"] * p["price"]

    def _opened(self, p: dict, price: float) -> None:
        p.update(status="open", opened=str(self.now())[:19], price=price, stop_price=price * (1 - p["stop"] / 100),
                 target_price=price * (1 + p["target"] / 100) if p["target"] else None)

    def _drop(self, p: dict, why: str) -> None:
        self.book["positions"].remove(p)
        self.book["closed"].append({**p, "status": "cancelled", "why": why, "closed": str(self.now())[:19]})

    def _sell(self, p: dict, price: float, why: str) -> None:
        self.book["cash"] += 100 * p["contracts"] * price
        self._finish(p, price, why)

    def _finish(self, p: dict, price: float, why: str) -> None:
        self.book["positions"].remove(p)
        self.book["closed"].append({**p, "status": "closed", "sold": price, "why": why, "closed": str(self.now())[:19],
                                    "profit": 100 * p["contracts"] * (price - p["price"]),
                                    "net": 100 * (price / p["price"] - 1)})

    def _leave(self, p: dict, q: dict, price: float, why: str) -> None:
        self._sell(p, price, why)

    def _why_sell(self, p: dict, q: dict, price: float) -> str | None:
        if price <= p["stop_price"]:
            return "Stop loss"
        if p["target_price"] and price >= p["target_price"]:
            return "Profit target"
        tf = TIMEFRAMES[TESTERS[p["key"]]["timeframe"]]
        ex = clean_strategy(TESTERS[p["key"]]["strategy"], tf)["exit"]
        if ex["end_of_day"] and (p["opened"][:10] < str(q["opens"])[:10]
                                 or self.now() >= q["closes"] - pd.Timedelta(minutes=5)):
            return "End of the day"
        stock = self.finished(tf.key)
        since = stock.index > pd.Timestamp(p["signal_bar"])
        most = most_days(p["key"]) * tf.day_bars
        if since.sum() >= min(tf.bars(ex["hold"], "Time held") if ex["hold"] else most, most):
            return "Time limit"
        both = TESTERS[p["key"]]["strategy"]["side"] == "both"
        for c in ex["when"]:
            c = mirror(c) if both and not p["call"] else c
            if evaluate(c, stock.market(), tf)[0, since].any():
                return "The strategy's own exit"
        return None

    def watch(self) -> None:
        """One look at every trade: buy what waits for the open, sell what is due."""
        with self.lock:
            if not self.book["positions"]:
                return
            q, failed = self.quote(), None
            for p in list(self.book["positions"]):
                try:  # trouble with one trade must not leave the others unwatched
                    self._look(p, q)
                except Exception as err:
                    failed = err
                self._write(self.file, self.book)
            if failed:
                raise failed

    def _look(self, p: dict, q: dict) -> None:
        if p["status"] == "waiting":
            return self._try_fill(p, q)
        expiry = _at(p["expiry"], 16)
        if self.now() >= expiry:
            self._sell(p, self._settled(p, q), "Expired")
        elif q["open"]:
            p["last"] = self._mark(p, q)["sell"]
            why = self._why_sell(p, q, p["last"])
            if why:
                self._leave(p, q, p["last"], why)

    def _settled(self, p: dict, q: dict) -> float:
        """What it was worth when it expired."""
        s, day = self.stock("1d"), pd.Timestamp(p["expiry"])
        k = int(np.searchsorted(s.index, day, side="right")) - 1
        at = q["spot"] if s.index[k] < day else float(s.close[k])
        end = lambda strike: max((at - strike) * (1 if p["call"] else -1), 0.0)
        low = p.get("low")
        return p["strike"] - low - end(p["strike"]) + end(low) if low else end(p["strike"])

    def close(self, trade: str) -> dict:
        with self.lock:
            p = next((p for p in self.book["positions"] if p["id"] == trade), None)
            if not p:
                raise RuleError("That trade is already closed.")
            q = self.quote()
            if p["status"] == "waiting":
                self._drop(p, "You cancelled it")
            elif not q["open"]:
                raise RuleError("The market is closed. Options can only be sold from 9:30 to 16:00 New York time.")
            else:
                self._leave(p, q, self._mark(p, q)["sell"], "You closed it")
            self._write(self.file, self.book)
            return self.status()

    def status(self) -> dict:
        done = [c for c in self.book["closed"] if c["status"] == "closed"]
        return {"start": self.book["start"], "risk": self.book["risk"], "cash": self.book["cash"],
                "worth": self.worth(), "positions": self.book["positions"], "closed": self.book["closed"][::-1],
                "n": len(done), "wins": sum(c["net"] > 0 for c in done),
                "average": float(np.mean([c["net"] for c in done])) if done else None, "broker": None}


def keep_watching(desk: Desk, every: float = 20) -> None:
    """Run watch() until the program stops. A failed download is tried again next time."""
    while True:
        time.sleep(every)
        try:
            desk.watch()
        except Exception as err:  # one bad download must not leave trades unwatched
            print(f"Options desk: could not check the trades, will retry ({err})")


__all__ = ["Desk", "download_chain", "implied_vol", "keep_watching"]
