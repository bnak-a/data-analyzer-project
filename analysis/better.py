"""Which changes would make a typed-in strategy better, or at least give it enough trades?

Tries variations of the person's own rules (looser or tighter moves, shorter or longer times,
other targets and stops, a condition removed) on the practice days only:

  search  on the first 70% of the practice days, take the change that raises the t statistic
          most, up to STEPS times. The t statistic grows with both profit per trade and number
          of trades, so it is what a verdict needs. Until there are enough trades to compute one
          that means anything, more trades comes first.
  check   on the last 30% of the practice days, which the search did not use.

The best of many variations looks good partly by luck. So the number tried is reported, and
attempts.py counts all of them as tries if the result is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trading.rules import (TIMEFRAMES, RuleError, Timeframe, _span, clean_strategy,
                           describe_condition, run)

from .verdict import (MIN_TRADES, TRAIN_FRAC, Group, Hedge, Stock, make_hedge, periods,
                      score, trade_profits, with_market)

STEPS = 3          # GUESS: more changes than this is a different strategy
GAIN = 0.25        # GUESS: smallest rise in the t statistic worth a change
MIN_EARLY = (20, 10)  # GUESS: trades and days needed before a t statistic is compared
MIN_LATE = 10      # GUESS: later trades needed to check a change
LATE_T = 1.0       # GUESS: how clearly the changed rules must beat the drift on the later days


def _scaled(c: dict, tf: Timeframe, factor: float, prefix: str = "") -> dict:
    """The same length of time, `factor` times as long, kept to whole bars and,
    from 1 up, to whole minutes, hours or days."""
    n, unit = c[prefix + "n"], c[prefix + "unit"]
    per_bar = n / tf.bars({"n": n, "unit": unit}, "Length of time")
    new = n * factor
    if new >= 1:
        new = float(int(new + 0.5))
    return c | {prefix + "n": max(1, round(new / per_bar)) * per_bar}


def _round(x: float) -> float:
    return float(f"{x:.2g}")


def _condition_variations(c: dict, tf: Timeframe) -> list[dict]:
    out, k = [], c["type"]
    if k in ("change", "versus", "today") and c["pct"] > 0:
        out += [c | {"pct": _round(c["pct"] * f)} for f in (0.25, 0.5, 0.75, 1.5)]
    if k == "rsi":
        out += [c | {"value": c["value"] + d} for d in (-10, -5, 5, 10)]
    if k in ("swings", "range"):
        out += [c | {"value": _round(c["value"] * f)} for f in (0.67, 0.8, 1.25, 1.5)]
    for p in ("", "slow_"):
        if p + "n" in c:
            out += [_scaled(c, tf, f, p) for f in (0.5, 2)]
    return out


def variations(s: dict, tf: Timeframe) -> list[tuple[str, dict]]:
    """(the change in words, the changed strategy) for every single change worth trying."""
    ex, out = s["exit"], []
    close = "Sell" if s["side"] == "buy" else "Close"

    def exits(text, **new):
        out.append((text, s | {"exit": ex | new}))

    for part, conds in (("entry", s["entry"]), ("when", ex["when"])):
        for i, c in enumerate(conds):
            swap = lambda new: (s | {"entry": conds[:i] + new + conds[i + 1:]} if part == "entry" else
                                s | {"exit": ex | {"when": conds[:i] + new + conds[i + 1:]}})
            verb = "Open" if part == "entry" else close
            for new in _condition_variations(c, tf):
                out.append((f"{verb} when {describe_condition(new)} (now: {describe_condition(c)})",
                            swap([new])))
            out.append((f"Remove the rule “{describe_condition(c)}”", swap([])))
    if ex["hold"]:
        for f in (0.5, 2):
            new = _scaled(ex["hold"], tf, f)
            exits(f"{close} after {_span(new)} (now: {_span(ex['hold'])})", hold=new)
    else:
        new = {"n": 1.0 if tf.intraday else 10.0, "unit": "days"}
        exits(f"Also {close.lower()} after {_span(new)}", hold=new)
    for key, name in (("target_pct", "profit"), ("stop_pct", "loss")):
        if ex[key]:
            for f in (0.25, 0.5, 2):
                new = _round(ex[key] * f)
                exits(f"{close} at a {new:g}% {name} (now: {ex[key]:g}%)", **{key: new})
            exits(f"Remove the {ex[key]:g}% {'profit target' if name == 'profit' else 'stop loss'}",
                  **{key: None})
    good = []
    for text, v in out:
        try:
            v = clean_strategy(v, tf)
        except RuleError:
            continue  # no conditions left, not a whole number of bars, RSI above 100, ...
        if v != s and all(v != g for _, g in good):
            good.append((text, v))
    return good


@dataclass(frozen=True)
class Tried:
    n: int               # trades on all practice days
    net: float | None    # average trade on all of them
    early: float | None  # average trade while searching
    late: float | None   # average trade on the later days
    n_late: int
    rank: tuple          # what the search maximizes
    t_late: float


def _try(s: dict, stock: Stock | Group, m, day_of, cost: float, spread: float,
         hedge: Hedge | None) -> Tried:
    tr = run(s, m, stock.tf)
    net, excess = trade_profits(m.settled(s), tr, s["side"], cost)
    if hedge:
        excess = hedge.rest(excess, tr, s, hedge.beta[tr.row])
    cut, day = int(TRAIN_FRAC * len(stock.index)), periods(stock, tr, day_of)[0]
    a, b = tr.sell < cut, tr.buy >= cut
    mean = lambda k: float(net[k].mean()) if k.any() else None
    sc, late = score(excess[a], day[a]), score(excess[b], day[b])
    enough = sc.n >= MIN_EARLY[0] and sc.days >= MIN_EARLY[1] and np.isfinite(sc.t)
    return Tried(len(net), mean(np.ones(len(net), bool)), mean(a), mean(b), int(b.sum()),
                 (1, sc.t / spread) if enough else (0, sc.n), late.t / spread if np.isfinite(late.t) else 0.0)


def _better(new: tuple, old: tuple) -> bool:
    return new > old if new[0] != old[0] or not new[0] else new[1] >= old[1] + GAIN


def longer_history(s: dict, tf: Timeframe) -> dict | None:
    """The same rules on bars with more years of prices, when they mean the same thing there."""
    if any(c["type"] == "rsi" for c in s["entry"] + s["exit"]["when"]):
        return None  # RSI counts bars, so other bars make it another rule
    key = {"5m": "1h", "10m": "1h", "1h": "1d"}.get(tf.key)
    if key is None or (key == "1d" and s["exit"]["end_of_day"]):
        return None
    try:
        return {"timeframe": key, "strategy": clean_strategy(s, TIMEFRAMES[key]),
                "text": "hourly prices go back about 3 years instead of 60 days" if key == "1h" else
                "daily prices go back up to 20 years instead of about 3"}
    except RuleError:
        return None


def improve(stock: Stock | Group, strategy: dict, cost: float, needed: int | None = None,
            extra: dict | None = None, spread: float = 1.0,
            sp500: Stock | None = None) -> dict:
    """Search for changes. `stock` must hold practice days only. `needed` is how many trades the
    verdict asks for; `extra` is one more strategy to try, the filter the residuals suggest;
    `spread` is how much wider luck spreads than the t statistic assumes and `sp500` takes out the
    market's moves (see test_strategy; pass the benchmark here if there is one)."""
    tf, hedge = stock.tf, make_hedge(stock, sp500)
    m = with_market(stock.market(), hedge)
    s = clean_strategy(strategy, tf)
    day_of = np.cumsum(stock.new_day) - 1 if tf.intraday else np.arange(len(stock.index))
    seen: list[dict] = [s]
    first = now = _try(s, stock, m, day_of, cost, spread, hedge)
    best, steps, singles = s, [], []
    for step in range(STEPS):
        options = variations(best, tf)
        if step == 0 and extra:
            options.append((f"Only open when {describe_condition(extra['entry'][-1])}", extra))
        results = [(text, v, _try(v, stock, m, day_of, cost, spread, hedge))
                   for text, v in options if v not in seen]
        seen += [v for _, v, _ in results]
        if step == 0:
            singles = results
        if not results:
            break
        text, v, r = max(results, key=lambda x: x[2].rank)
        if not _better(r.rank, now.rank):
            break
        best, now = v, r
        steps.append(_row(text, r))
    out = {"tried": len(seen) - 1, "before": _row("Your rules now", first), "steps": steps,
           "strategy": None, "longer": longer_history(s, tf), "pace": _pace(first.n, needed, day_of),
           "all": [_row(t, r) for t, _, r in sorted(singles, key=lambda x: x[2].rank, reverse=True)]}
    days = f"the last {100 * (1 - TRAIN_FRAC):.0f}% of the practice days"
    if not steps:
        return out | {"kind": "none", "text": (
            f"None of the {out['tried']} variations tried was clearly stronger than your rules, so "
            "there is no change to recommend.")}
    held = (now.n_late >= MIN_LATE and now.late > 0 and now.t_late >= LATE_T
            and (first.n_late < MIN_LATE or now.t_late > first.t_late))
    if held:
        return out | {"kind": "better", "strategy": best, "text": (
            f"These changes looked best while searching and also made money on {days}, which the "
            "search did not use. That is a lead, not proof.")}
    if now.n >= max(MIN_TRADES, 1.5 * first.n):
        verb = "lost money" if now.net <= 0 else "did not clearly beat holding the stock"
        return out | {"kind": "trades", "strategy": best, "text": (
            f"These changes give {now.n:,} trades instead of {first.n:,}, which gets closer to a clear "
            f"answer. They do not make it a better strategy: the changed rules {verb} "
            f"{'overall' if now.net <= 0 else 'on ' + days}.")}
    return out | {"kind": "none", "text": (
        f"The best of the {out['tried']} variations looked stronger at first, but it was not "
        f"clearly better on {days}, so there is no change to recommend.")}


def _row(text: str, r: Tried) -> dict:
    return {"text": text, "n": r.n, "net": r.net, "early": r.early, "late": r.late}


def _pace(n: int, needed: int | None, day_of) -> str:
    days = int(day_of[-1]) + 1
    if not n:
        return f"Your rules made no trades in {days:,} practice days, so they need to be looser."
    if not needed or needed <= n:
        return ""
    return (f"Your rules made {n:,} trades in {days:,} practice days and need about {needed:,}. At "
            f"that pace it would take about {int(np.ceil(needed * days / n)):,} trading days.")
