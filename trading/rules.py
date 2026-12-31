"""Strategies a person describes with rules, instead of code.

A strategy is plain JSON, so a form, a file or a test can all supply it:

    {"side": "buy",
     "entry": [{"type": "change", "op": "falls", "pct": 1, "n": 30, "unit": "minutes"}],
     "exit": {"hold": {"n": 1, "unit": "hours"}, "target_pct": null, "stop_pct": null,
              "when": [], "end_of_day": true}}

  entry   all of these conditions must be true at the close of a bar
  exit    whichever comes first: time held, profit target, stop loss, any "when" condition, or
          the end of the day. "end_of_day": "close" gets out at the day's closing price instead of
          one bar earlier, as a market-on-close order would.
  side    "buy", "short", or "both": buy when the conditions hold, short when their mirror image
          does (see mirror)

How it trades: conditions are checked at each bar's close, and the trade fills at the next
bar's opening price. One position at a time, all in. GUESS: targets and stops are checked at
bar closes too, so a loss can run past the stop, as it can in a fast market.

Lengths of time are trading time: "1 day" is one trading day of bars, nights do not count.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.signal import lfilter

from .strategies import _sma, trailing_std


class RuleError(ValueError):
    """The strategy cannot be tested as described. The message is meant for the user."""


@dataclass(frozen=True)
class Timeframe:
    """One size of price bar."""

    key: str
    label: str
    minutes: int      # 0 for daily bars
    day_bars: int
    interval: str     # what to ask Yahoo for
    span: str
    usual: int        # bars that define "usual" price swings
    usual_text: str

    @property
    def intraday(self) -> bool:
        return self.day_bars > 1

    @property
    def dt(self) -> float:
        return 1 / (252 * self.day_bars)

    def bars(self, length: dict, what: str) -> int:
        """A length of time such as {"n": 30, "unit": "minutes"} as a number of bars."""
        n, unit = _number(length.get("n"), what, 0, 1e6), length.get("unit")
        if unit == "days":
            k = n * self.day_bars
        elif unit in ("minutes", "hours"):
            if not self.intraday:
                raise RuleError(f"{what}: {self.label} prices cannot measure {unit}. Use days, "
                                "or pick shorter price bars.")
            k = n * (60 if unit == "hours" else 1) / self.minutes
        else:
            raise RuleError(f"{what}: choose minutes, hours or days.")
        if k < 1 or abs(k - round(k)) > 1e-9:
            raise RuleError(f"{what}: {n:g} {unit} is not a whole number of {self.label} bars.")
        return int(round(k))


# GUESS: usual swings are judged over 10 trading days, or a year for daily bars.
TIMEFRAMES = {t.key: t for t in (
    Timeframe("5m", "5-minute", 5, 78, "5m", "60d", 780, "the last 10 days"),
    Timeframe("10m", "10-minute", 10, 39, "5m", "60d", 390, "the last 10 days"),
    Timeframe("1h", "1-hour", 60, 7, "1h", "730d", 70, "the last 10 days"),
    Timeframe("1d", "daily", 0, 1, "1d", "20y", 250, "the last year"),
)}


@dataclass(frozen=True)
class Market:
    """Price paths on one bar calendar. Rows are paths: one real stock, or many simulations."""

    close: np.ndarray    # (n, T)
    fill: np.ndarray     # (n, T) price at which a decision made at bar t trades
    new_day: np.ndarray  # (T,) True on each day's first bar
    clock: np.ndarray    # (T,) minutes since midnight at the bar's end
    ref: np.ndarray | None = None  # (n or 1, T) closes of the market fund trades are graded against

    def since(self, start: int) -> "Market":
        """The same paths from bar `start` on."""
        return Market(self.close[:, start:], self.fill[:, start:], self.new_day[start:],
                      self.clock[start:], None if self.ref is None else self.ref[:, start:])

    def _last(self, bars: int) -> np.ndarray:
        """True on each day's last `bars` bars."""
        T = len(self.new_day)
        end = np.append(np.flatnonzero(self.new_day)[1:], T)
        return np.arange(T) >= end[np.cumsum(self.new_day) - 1] - bars

    @property
    def flat(self) -> np.ndarray:
        """True from each day's second-to-last bar, where a day-only rule must get out."""
        return self._last(2)

    def settled(self, s: dict) -> "Market":
        """The prices strategy `s` trades at. One that gets out at the close decides on the day's
        last bar, and is filled at that bar's close instead of the next morning's opening price."""
        if s["exit"]["end_of_day"] != "close":
            return self
        return replace(self, fill=np.where(self._last(1), self.close, self.fill))


@dataclass(frozen=True)
class Trades:
    row: np.ndarray
    buy: np.ndarray     # bar of the decision to open
    sell: np.ndarray    # bar of the decision to close
    reason: np.ndarray  # index into REASONS
    sign: np.ndarray | None = None  # 1 bought, -1 shorted. Only needed when side is "both"

    def signs(self, side: str):
        """1 for trades that profit when the price rises, -1 for those that profit when it falls."""
        return self.sign if side == "both" else 1.0 if side == "buy" else -1.0


REASONS = ("time limit", "profit target", "stop loss", "exit condition", "end of day",
           "end of data")


# ---- reading the JSON -----------------------------------------------------------
def _number(x, what: str, lo: float, hi: float) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise RuleError(f"{what}: enter a number.") from None
    if not lo <= v <= hi:
        raise RuleError(f"{what}: must be between {lo:g} and {hi:g}.")
    return v


def _choice(c: dict, key: str, options: tuple, what: str) -> str:
    if c.get(key) not in options:
        raise RuleError(f"{what}: choose {' or '.join(options)}.")
    return c[key]


def _minutes(text, what: str) -> int:
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", str(text))
    if not m or int(m[1]) > 23 or int(m[2]) > 59:
        raise RuleError(f"{what}: enter a time such as 10:30.")
    return 60 * int(m[1]) + int(m[2])


def _length(c: dict, tf: Timeframe, what: str, prefix: str = "") -> dict:
    out = {"n": c.get(prefix + "n"), "unit": c.get(prefix + "unit")}
    tf.bars(out, what)
    return {prefix + "n": float(out["n"]), prefix + "unit": out["unit"]}


def _clean_condition(c, tf: Timeframe) -> dict:
    if not isinstance(c, dict):
        raise RuleError("A condition is not readable.")
    kind = c.get("type")
    if kind == "change":
        w = "Price change"
        return {"type": kind, "op": _choice(c, "op", ("falls", "rises"), w),
                "pct": _number(c.get("pct"), w, 0, 100), **_length(c, tf, w)}
    if kind == "average":
        w = "Price against its average"
        return {"type": kind, "op": _choice(c, "op", ("above", "below"), w), **_length(c, tf, w)}
    if kind == "averages":
        w = "Two averages"
        out = {"type": kind, "op": _choice(c, "op", ("above", "below"), w), **_length(c, tf, w),
               **_length(c, tf, w, "slow_")}
        if tf.bars(out, w) >= tf.bars({"n": out["slow_n"], "unit": out["slow_unit"]}, w):
            raise RuleError("Two averages: the first must cover less time than the second.")
        return out
    if kind == "extreme":
        w = "New high or low"
        return {"type": kind, "op": _choice(c, "op", ("high", "low"), w), **_length(c, tf, w)}
    if kind == "rsi":
        w = "RSI"
        bars = _number(c.get("bars"), w, 2, 500)
        return {"type": kind, "op": _choice(c, "op", ("above", "below"), w),
                "value": _number(c.get("value"), w, 0, 100), "bars": int(bars)}
    if kind == "swings":
        w = "Price swings"
        out = {"type": kind, "op": _choice(c, "op", ("above", "below"), w),
               "value": _number(c.get("value"), w, 0.01, 100), **_length(c, tf, w)}
        if not 2 <= tf.bars(out, w) < tf.usual:
            raise RuleError(f"{w}: must cover at least 2 bars and less than {tf.usual_text}.")
        return out
    if kind == "time":
        w = "Time of day"
        if not tf.intraday:
            raise RuleError(f"{w}: daily prices have no time of day. Pick shorter price bars.")
        a, b = _minutes(c.get("from"), w), _minutes(c.get("to"), w)
        if a > b:
            raise RuleError(f"{w}: the first time must not be after the second.")
        return {"type": kind, "from": f"{a // 60:02d}:{a % 60:02d}", "to": f"{b // 60:02d}:{b % 60:02d}"}
    if kind == "versus":
        w = "Price against the market"
        return {"type": kind, "op": _choice(c, "op", ("falls", "rises"), w),
                "pct": _number(c.get("pct"), w, 0, 100), **_length(c, tf, w)}
    if kind in ("today", "opening", "range"):
        w = {"today": "Today's move", "opening": "Opening range", "range": "Usual range"}[kind]
        if not tf.intraday:
            raise RuleError(f"{w}: daily prices do not show what happens within a day. Pick shorter "
                            "price bars.")
        if kind == "today":
            return {"type": kind, "op": _choice(c, "op", ("falls", "rises"), w),
                    "pct": _number(c.get("pct"), w, 0, 100),
                    "since": _choice(c, "since", ("open", "close"), w)}
        out = {"type": kind, "op": _choice(c, "op", ("above", "below", "inside"), w),
               **_length(c, tf, w)}
        k = tf.bars(out, w)
        if kind == "opening":
            if k >= tf.day_bars:
                raise RuleError(f"{w}: must be shorter than a trading day.")
            return out
        if out["unit"] != "days":
            raise RuleError(f"{w}: what is usual is measured over a number of days.")
        return out | {"value": _number(c.get("value"), w, 0.01, 100)}
    raise RuleError("Choose a type for every condition.")


OPPOSITE = {"falls": "rises", "above": "below", "high": "low"}
OPPOSITE |= {b: a for a, b in OPPOSITE.items()}


def mirror(c: dict) -> dict:
    """The condition with up and down swapped. Price swings, the time of day and being inside a
    range have no direction, so they stay the same."""
    if c["type"] == "swings" or c.get("op") not in OPPOSITE:
        return c
    out = c | {"op": OPPOSITE[c["op"]]}
    return out | {"value": 100 - c["value"]} if c["type"] == "rsi" else out


def clean_strategy(s, tf: Timeframe) -> dict:
    """Check a strategy and return it with every field present and nothing extra."""
    if not isinstance(s, dict) or not isinstance(s.get("exit") or {}, dict):
        raise RuleError("The strategy is not readable.")
    entry, ex = s.get("entry") or [], s.get("exit") or {}
    when = ex.get("when") or []
    if not isinstance(entry, list) or not isinstance(when, list):
        raise RuleError("The strategy is not readable.")
    if not entry:
        raise RuleError("Add at least one condition for opening a trade.")
    if len(entry) > 6 or len(when) > 6:
        raise RuleError("Use at most 6 conditions.")
    blank = lambda v: v is None or v == ""
    out = {"side": _choice(s, "side", ("buy", "short", "both"), "Direction"),
           "entry": [_clean_condition(c, tf) for c in entry],
           "exit": {"hold": None if not ex.get("hold") else _length(ex["hold"], tf, "Time held"),
                    "target_pct": None if blank(ex.get("target_pct")) else
                    _number(ex["target_pct"], "Profit target", 0.01, 1000),
                    "stop_pct": None if blank(ex.get("stop_pct")) else
                    _number(ex["stop_pct"], "Stop loss", 0.01, 100),
                    "when": [_clean_condition(c, tf) for c in when],
                    "end_of_day": tf.intraday and ("close" if ex.get("end_of_day") == "close"
                                                    else bool(ex.get("end_of_day")))}}
    if not any(out["exit"].values()):
        raise RuleError("Add at least one way to close the trade.")
    return out


# ---- in words ---------------------------------------------------------------------
def _span(c: dict, prefix: str = "") -> str:
    n, unit = c[prefix + "n"], c[prefix + "unit"]
    return f"{n:g} {unit[:-1] if n == 1 else unit}"


def _size(c: dict, prefix: str = "") -> str:
    return f"{c[prefix + 'n']:g}-{c[prefix + 'unit'][:-1]}"


def describe_condition(c: dict) -> str:
    k = c["type"]
    if k == "change":
        if c["pct"] == 0:
            return f"the price is {'down' if c['op'] == 'falls' else 'up'} over {_span(c)}"
        return f"the price {c['op']} {c['pct']:g}% or more over {_span(c)}"
    if k == "average":
        return f"the price is {c['op']} its {_size(c)} average"
    if k == "averages":
        return f"the {_size(c)} average is {c['op']} the {_size(c, 'slow_')} average"
    if k == "extreme":
        return f"the price is at its {'highest' if c['op'] == 'high' else 'lowest'} in {_span(c)}"
    if k == "rsi":
        return f"RSI({c['bars']}) is {c['op']} {c['value']:g}"
    if k == "swings":
        return f"price swings over {_span(c)} are {c['op']} {c['value']:g}x usual"
    if k == "versus":
        return f"the price {c['op']} {c['pct']:g}% or more against the market over {_span(c)}"
    if k == "today":
        since = "today's opening price" if c["since"] == "open" else "yesterday's close"
        if c["pct"] == 0:
            return f"the price is {'below' if c['op'] == 'falls' else 'above'} {since}"
        return f"the price is {c['pct']:g}% or more {'below' if c['op'] == 'falls' else 'above'} {since}"
    if k == "opening":
        return f"the price is {c['op']} the range of the day's first {_span(c)}"
    if k == "range":
        size = "" if c["value"] == 1 else f"{c['value']:g}x "
        return f"the price is {c['op']} {size}its usual range for the time of day ({_size(c)} average)"
    if c["from"] == c["to"]:
        return f"the time is {c['from']}"
    return f"the time is {c['from']} to {c['to']}"


def _exits(c: dict, both: bool) -> str:
    other = mirror(c)
    return f"when {describe_condition(c)}" + (
        f" (for a short: {describe_condition(other)})" if both and other != c else "")


def describe(s: dict) -> str:
    ex = s["exit"]
    out = [f"after {_span(ex['hold'])}"] if ex["hold"] else []
    if ex["target_pct"]:
        out.append(f"at a {ex['target_pct']:g}% profit")
    if ex["stop_pct"]:
        out.append(f"at a {ex['stop_pct']:g}% loss")
    both = s["side"] == "both"
    out += [_exits(c, both) for c in ex["when"]]
    if ex["end_of_day"]:
        out.append("at the day's closing price" if ex["end_of_day"] == "close" else
                   "before the market closes")
    verb, close = ("Buy", "Sell") if s["side"] == "buy" else ("Buy" if both else "Short", "Close")
    first = ", whichever comes first" if len(out) > 1 else ""
    other = (" Short when " + " and ".join(describe_condition(mirror(c)) for c in s["entry"]) + "."
             if both else "")
    return (f"{verb} when {' and '.join(describe_condition(c) for c in s['entry'])}.{other} "
            f"{close} {' or '.join(out)}{first}.")


# ---- evaluating -------------------------------------------------------------------
def _change(P, k):
    out = np.full(P.shape, np.nan)
    if k < P.shape[1]:
        out[:, k:] = P[:, k:] / P[:, :-k] - 1
    return out


def swings(m: Market, k: int, usual: int) -> np.ndarray:
    """Volatility of the last k bars over that of the last `usual` bars, nights left out."""
    r = np.diff(np.log(m.close), axis=1, prepend=np.log(m.close[:, :1]))
    r[:, m.new_day] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return trailing_std(r, k) / trailing_std(r, usual)


def rsi(P: np.ndarray, bars: int) -> np.ndarray:
    """Wilder's relative strength index, 0 to 100."""
    d = np.diff(P, axis=1, prepend=P[:, :1])
    smooth = lambda x: lfilter([1 / bars], [1, -(1 - 1 / bars)], x, axis=1)
    up, down = smooth(np.maximum(d, 0)), smooth(np.maximum(-d, 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 100 * up / (up + down)
    out[:, : min(3 * bars, P.shape[1])] = np.nan  # GUESS: smoothing needs 3 windows to settle
    return out


def _days(m: Market) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(day of each bar, (n, days) opening prices, (n, days) closing prices of the day before)."""
    first = np.flatnonzero(m.new_day)
    before = np.maximum(first - 1, 0)
    opens, closes = m.fill[:, before].copy(), m.close[:, before].copy()
    if first[0] == 0:  # nothing is known from before the first day
        opens[:, 0], closes[:, 0] = m.close[:, 0], np.nan
    return np.cumsum(m.new_day) - 1, opens, closes


def _opening_range(m: Market, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Highest and lowest price (the opening price and bar closes) in each day's first k bars,
    known from the k-th bar's close on. GUESS: highs and lows inside a bar are not seen."""
    day, opens, _ = _days(m)
    first = np.flatnonzero(m.new_day)
    end = np.append(first[1:], len(day))
    hi, lo = opens.copy(), opens.copy()
    for d, (a, b) in enumerate(zip(first, end)):
        w = m.close[:, a: min(a + k, b)]
        hi[:, d], lo[:, d] = np.maximum(hi[:, d], w.max(axis=1)), np.minimum(lo[:, d], w.min(axis=1))
    known = np.arange(len(day)) - first[day] >= k - 1
    return np.where(known, hi[:, day], np.nan), np.where(known, lo[:, day], np.nan)


def _usual_range(m: Market, days: int, times: float) -> tuple[np.ndarray, np.ndarray]:
    """Where the price usually is by this time of day: the average distance from the opening
    price at the same time on the `days` days before, `times` over, around today's opening price
    and yesterday's close (Zarattini, Aziz and Barbon's "noise area")."""
    day, opens, closes = _days(m)
    _, slot = np.unique(m.clock, return_inverse=True)
    n, D, S = len(m.close), day[-1] + 1, slot.max() + 1
    moved = np.zeros((n, D + 1, S))  # sums over the days before each day
    seen = np.zeros((D + 1, S))      # short days lack some times
    moved[:, day + 1, slot] = np.abs(m.close / opens[:, day] - 1)
    seen[day + 1, slot] = 1
    moved, seen = np.cumsum(moved, axis=1), np.cumsum(seen, axis=0)
    back = np.maximum(day - days, 0)
    count = seen[day, slot] - seen[back, slot]
    with np.errstate(divide="ignore", invalid="ignore"):
        usual = (moved[:, day, slot] - moved[:, back, slot]) / count
    usual = np.where((day >= days) & (count >= days / 2), usual, np.nan) * times
    o, c = opens[:, day], closes[:, day]
    return np.maximum(o, c) * (1 + usual), np.minimum(o, c) * (1 - usual)


def evaluate(c: dict, m: Market, tf: Timeframe) -> np.ndarray:
    """(n, T) True where the condition holds, using prices up to that bar's close only. False
    until there is enough history."""
    k, P = c["type"], m.close
    if k == "time":
        a, b = _minutes(c["from"], "Time of day"), _minutes(c["to"], "Time of day")
        return np.broadcast_to((m.clock >= a) & (m.clock <= b), P.shape)
    with np.errstate(invalid="ignore"):
        if k == "rsi":
            x = rsi(P, c["bars"])
            return x > c["value"] if c["op"] == "above" else x < c["value"]
        if k == "today":
            day, opens, closes = _days(m)
            x = 100 * (P / (opens if c["since"] == "open" else closes)[:, day] - 1)
            if c["pct"] == 0:
                return x > 0 if c["op"] == "rises" else x < 0
            return x >= c["pct"] if c["op"] == "rises" else x <= -c["pct"]
        w = tf.bars(c, "Length of time")
        if k in ("opening", "range"):
            hi, lo = (_opening_range(m, w) if k == "opening" else
                      _usual_range(m, int(c["n"]), c["value"]))
            return P > hi if c["op"] == "above" else P < lo if c["op"] == "below" else (
                (P <= hi) & (P >= lo))
        if k in ("change", "versus"):
            x = 100 * _change(P, w)
            if k == "versus":
                if m.ref is None:
                    raise RuleError("Price against the market: this needs a real stock and the "
                                    "prices of the market fund it is graded against, and the two "
                                    "must not move as one.")
                x = x - 100 * _change(m.ref, w)
            if c["pct"] == 0:
                return x > 0 if c["op"] == "rises" else x < 0
            return x >= c["pct"] if c["op"] == "rises" else x <= -c["pct"]
        if k == "average":
            a, b = P, _sma(P, w)
        elif k == "averages":
            a, b = _sma(P, w), _sma(P, tf.bars({"n": c["slow_n"], "unit": c["slow_unit"]}, ""))
        elif k == "swings":
            a, b = swings(m, w, tf.usual), c["value"]
        else:  # extreme: at least as high (low) as every close in the window before it
            f = maximum_filter1d if c["op"] == "high" else minimum_filter1d
            size = w + 1
            x = P == f(P, size, axis=1, origin=w // 2)
            x[:, :w] = False
            return x
        return a > b if c["op"] == "above" else a < b


def run(s: dict, m: Market, tf: Timeframe, start: int = 0) -> Trades:
    """Every trade a cleaned strategy makes on every path. Nothing opens before bar `start`, but
    the conditions there may look back at the bars before it."""
    n, T = m.close.shape
    ex, both = s["exit"], s["side"] == "both"
    entering = lambda conds: np.logical_and.reduce([evaluate(c, m, tf) for c in conds])
    leaving = lambda conds: np.logical_or.reduce([evaluate(c, m, tf) for c in conds])
    enter, leave = entering(s["entry"]), leaving(ex["when"]) if ex["when"] else None
    first = np.full((n, 1), -1 if s["side"] == "short" else 1, np.int8)  # what a signal opens
    if both:
        down = entering([mirror(c) for c in s["entry"]])
        # GUESS: when the rules say both at once they say nothing about direction, so stay out.
        first, enter = np.where(enter, np.int8(1), np.int8(-1)), enter ^ down
        leave_short = leaving([mirror(c) for c in ex["when"]]) if ex["when"] else None
    else:
        first, leave_short = np.broadcast_to(first, (n, T)), leave
    enter[:, :start] = False
    flat = (np.zeros(T, bool) if not ex["end_of_day"] else
            m._last(1) if ex["end_of_day"] == "close" else m.flat)
    side = np.ones(n)
    hold = tf.bars(ex["hold"], "Time held") if ex["hold"] else None
    held, opened, price = np.zeros(n, bool), np.zeros(n, int), np.ones(n)
    out = []
    for t in range(T):
        sig = enter[:, t]
        if not held.any() and (flat[t] or not sig.any()):
            continue
        reason = np.full(n, -1)
        if t == T - 1:
            reason[:] = 5
        else:  # checked from the least to the most important, so the last one set wins
            if leave is not None:
                reason[np.where(side > 0, leave[:, t], leave_short[:, t])] = 3
            if hold is not None:
                reason[t - opened >= hold] = 0
            gain = side * (m.close[:, t] / price - 1) * 100
            if ex["target_pct"]:
                reason[gain >= ex["target_pct"]] = 1
            if ex["stop_pct"]:
                reason[gain <= -ex["stop_pct"]] = 2
            if flat[t]:
                reason[:] = 4
        close = held & (reason >= 0)
        if close.any():
            i = np.flatnonzero(close)
            out.append(np.stack([i, opened[i], np.full(len(i), t), reason[i],
                                 side[i].astype(int)]))
        go = sig & ~held & (not flat[t]) & (t < T - 1)
        opened[go], price[go], side[go] = t, m.fill[go, t], first[go, t]
        held = (held & ~close) | go
    x = np.concatenate(out, axis=1) if out else np.zeros((5, 0), int)
    return Trades(*x[:, np.lexsort((x[1], x[0]))])
