"""Strategies a person describes with rules, instead of code.

A strategy is plain JSON, so a form, a file or a test can all supply it:

    {"side": "buy",
     "entry": [{"type": "change", "op": "falls", "pct": 1, "n": 30, "unit": "minutes"}],
     "exit": {"hold": {"n": 1, "unit": "hours"}, "target_pct": null, "stop_pct": null,
              "when": [], "end_of_day": true}}

  entry   all of these conditions must be true at the close of a bar
  exit    whichever comes first: time held, profit target, stop loss, any "when" condition, or
          the end of the day

How it trades: conditions are checked at each bar's close, and the trade fills at the next
bar's opening price. One position at a time, all in. GUESS: targets and stops are checked at
bar closes too, so a loss can run past the stop, as it can in a fast market.

Lengths of time are trading time: "1 day" is one trading day of bars, nights do not count.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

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

    def since(self, start: int) -> "Market":
        """The same paths from bar `start` on."""
        return Market(self.close[:, start:], self.fill[:, start:], self.new_day[start:],
                      self.clock[start:])

    @property
    def flat(self) -> np.ndarray:
        """True from each day's second-to-last bar, where a day-only rule must get out."""
        T = len(self.new_day)
        end = np.append(np.flatnonzero(self.new_day)[1:], T)
        return np.arange(T) >= end[np.cumsum(self.new_day) - 1] - 2


@dataclass(frozen=True)
class Trades:
    row: np.ndarray
    buy: np.ndarray     # bar of the decision to open
    sell: np.ndarray    # bar of the decision to close
    reason: np.ndarray  # index into REASONS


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
        if a >= b:
            raise RuleError(f"{w}: the first time must be before the second.")
        return {"type": kind, "from": f"{a // 60:02d}:{a % 60:02d}", "to": f"{b // 60:02d}:{b % 60:02d}"}
    raise RuleError("Choose a type for every condition.")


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
    out = {"side": _choice(s, "side", ("buy", "short"), "Direction"),
           "entry": [_clean_condition(c, tf) for c in entry],
           "exit": {"hold": None if not ex.get("hold") else _length(ex["hold"], tf, "Time held"),
                    "target_pct": None if blank(ex.get("target_pct")) else
                    _number(ex["target_pct"], "Profit target", 0.01, 1000),
                    "stop_pct": None if blank(ex.get("stop_pct")) else
                    _number(ex["stop_pct"], "Stop loss", 0.01, 100),
                    "when": [_clean_condition(c, tf) for c in when],
                    "end_of_day": bool(ex.get("end_of_day")) and tf.intraday}}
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
    return f"the time is {c['from']} to {c['to']}"


def describe(s: dict) -> str:
    ex = s["exit"]
    out = [f"after {_span(ex['hold'])}"] if ex["hold"] else []
    if ex["target_pct"]:
        out.append(f"at a {ex['target_pct']:g}% profit")
    if ex["stop_pct"]:
        out.append(f"at a {ex['stop_pct']:g}% loss")
    out += [f"when {describe_condition(c)}" for c in ex["when"]]
    if ex["end_of_day"]:
        out.append("before the market closes")
    verb, close = ("Buy", "Sell") if s["side"] == "buy" else ("Short", "Close")
    first = ", whichever comes first" if len(out) > 1 else ""
    return (f"{verb} when {' and '.join(describe_condition(c) for c in s['entry'])}. "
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
        w = tf.bars(c, "Length of time")
        if k == "change":
            x = 100 * _change(P, w)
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
    ex, side = s["exit"], 1.0 if s["side"] == "buy" else -1.0
    enter = np.logical_and.reduce([evaluate(c, m, tf) for c in s["entry"]])
    enter[:, :start] = False
    leave = np.logical_or.reduce([evaluate(c, m, tf) for c in ex["when"]]) if ex["when"] else None
    flat = m.flat if ex["end_of_day"] else np.zeros(T, bool)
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
                reason[leave[:, t]] = 3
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
            out.append(np.stack([i, opened[i], np.full(len(i), t), reason[i]]))
        go = sig & ~held & (not flat[t]) & (t < T - 1)
        opened[go], price[go] = t, m.fill[go, t]
        held = (held & ~close) | go
    x = np.concatenate(out, axis=1) if out else np.zeros((4, 0), int)
    return Trades(*x[:, np.lexsort((x[1], x[0]))])
