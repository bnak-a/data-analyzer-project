"""Does a strategy someone typed in work on this stock? Works, doesn't work, or can't tell.

  1. run      every trade the rules make on the stock's real prices   (trading.rules)
  2. score    each trade's profit after costs, minus what the stock's own average drift would
              have given over the same bars, so a rising stock is not mistaken for a good rule.
              The average and its uncertainty come from a QR regression with errors clustered
              by day, because trades on one day share the same news.
              With S&P 500 prices, beta times the S&P 500's move during the trade is taken away
              too (Hedge). That noise says nothing about the rules, and with less noise fewer
              trades settle the matter. It also means timing the whole market earns no credit.
  3. compare  run the same rules on simulated GBM paths with this stock's volatility pattern,
              fat tails, overnight gaps and drift, but nothing to predict. How often does pure
              luck score as well?
  4. verdict  see verdict() for the exact rules
     With many stocks (Group), all are simulated together, sharing the market's moves
     (common_part), so they rise and fall together by luck about as much as they really do.
  5. explain  regress the trades' residuals (QR) on the conditions they were opened in, to show
              where the strategy loses and suggest a filter. The filter comes from the first
              70% of the history and must also help on the last 30%.

Changing the rules after seeing a result is tuning by hand, so the tests come in two stages:

  practice    on the days before the lock (lock_bar), as often as you like. It can look
              promising, but it never says "works".
  final test  on the locked days, which practice never gets to see. Only this can say "works",
              and app.py allows it once until enough new days have passed.

`tries` raises the bar for every strategy that has already seen the days being tested.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy import stats

from regression import fit_ols
from simulation import (HistoryModel, bar_slots, fetch_chart, fit_shape, parse_chart,
                        simulate_history, to_bars)
from trading.rules import (REASONS, TIMEFRAMES, Market, RuleError, Timeframe, Trades,
                           clean_strategy, describe, describe_condition, evaluate, mirror, run)

from .demo_data import DEMOS, demo_prices
from .improve import cluster_ols, wald

ALPHA, POWER = 0.05, 0.80
MIN_TRADES, MIN_DAYS = 30, 15  # GUESS: below this no statistic is trusted
WORTH = 0.15       # GUESS: smallest average profit worth finding, as a share of the typical
                   # spread between trades. About 275 trades can detect it.
LEAN = 0.10        # GUESS: a strategy this close to beating luck is not called a failure
N_PATHS = 1000     # simulated, and each is also used mirrored, so 2,000 are compared with
TRAIN_FRAC = 0.7   # suggestions come from this share of the history, the rest checks them
LOCKED = 0.3       # share of the days kept for the final test
START_MONEY = 10_000.0


@dataclass(frozen=True)
class Stock:
    name: str
    tf: Timeframe
    index: pd.DatetimeIndex  # end of each bar, exchange time
    close: np.ndarray
    open: np.ndarray
    slots: np.ndarray
    new_day: np.ndarray

    @classmethod
    def from_series(cls, name: str, tf: Timeframe, close: pd.Series, open_: pd.Series) -> "Stock":
        ok = close.notna() & (close > 0)
        close = close[ok]
        open_ = open_.reindex(close.index)
        open_ = open_.where(open_ > 0).fillna(close)
        if tf.intraday:
            slots, new_day = bar_slots(close.index, tf.minutes, tf.day_bars)
        else:
            slots, new_day = np.zeros(len(close), int), np.arange(len(close)) == 0
        if len(close) < 500:
            raise RuleError(f"There is too little price history for {name} at this bar size.")
        return cls(name, tf, pd.DatetimeIndex(close.index), close.to_numpy(float),
                   open_.to_numpy(float), slots, new_day)

    @property
    def clock(self) -> np.ndarray:
        return np.asarray(self.index.hour * 60 + self.index.minute)

    @property
    def members(self) -> tuple["Stock", ...]:
        return (self,)

    @property
    def dates(self) -> np.ndarray:
        """Each bar's day, as text such as 2026-12-22."""
        return np.asarray(self.index.strftime("%Y-%m-%d"))

    def before(self, bar: int) -> "Stock":
        """The stock as it was known just before this bar: later prices are gone, not hidden."""
        return replace(self, index=self.index[:bar], close=self.close[:bar], open=self.open[:bar],
                       slots=self.slots[:bar], new_day=self.new_day[:bar])

    def market(self) -> Market:
        fill = np.append(self.open[1:], self.close[-1])
        return Market(self.close[None], fill[None], self.new_day, self.clock)


@dataclass(frozen=True)
class Group:
    """Several stocks on one bar calendar, tested as one. Market rows are the stocks."""

    members: tuple[Stock, ...]

    name = property(lambda self: f"{len(self.members)} stocks")
    tf = property(lambda self: self.members[0].tf)
    index = property(lambda self: self.members[0].index)
    slots = property(lambda self: self.members[0].slots)
    new_day = property(lambda self: self.members[0].new_day)
    dates = property(lambda self: self.members[0].dates)

    def before(self, bar: int) -> "Group":
        return Group(tuple(s.before(bar) for s in self.members))

    def market(self) -> Market:
        ms = [s.market() for s in self.members]
        return Market(np.concatenate([m.close for m in ms]), np.concatenate([m.fill for m in ms]),
                      ms[0].new_day, ms[0].clock)


SHORT = 0.7  # GUESS: a stock with less history than this share of the longest is left out


def make_group(stocks: list[Stock]) -> tuple[Group, list[dict]]:
    """(stocks lined up on the bars most of them have, those left out and why). Where a stock
    lacks a bar its last price stands still."""
    longest = max(len(s.index) for s in stocks)
    latest = max(s.index[-1] for s in stocks)
    keep, out = [], []
    for s in stocks:
        if len(s.index) < SHORT * longest:
            out.append({"name": s.name, "why": f"its prices only start on {s.dates[0]}"
                        if s.index[0] > min(x.index[0] for x in stocks) else "it lacks many prices"})
        elif s.index[-1] < latest - pd.Timedelta(days=7):
            out.append({"name": s.name, "why": f"its prices stop on {s.dates[-1]}"})
        else:
            keep.append(s)
    if len(keep) < 2:
        raise RuleError("Fewer than two of these stocks have enough price history in common.")
    bars = pd.concat([pd.Series(1, s.index) for s in keep]).groupby(level=0).sum()
    first, last = max(s.index[0] for s in keep), min(s.index[-1] for s in keep)
    index = bars.index[(bars >= len(keep) / 2) & (bars.index >= first) & (bars.index <= last)]
    lined = []
    for s in keep:
        close = pd.Series(s.close, s.index).reindex(index, method="ffill")
        open_ = pd.Series(s.open, s.index).reindex(index).fillna(close)
        lined.append(Stock.from_series(s.name, s.tf, close, open_))
    return Group(tuple(lined)), out


def lock_bar(stock: Stock | Group, seen_to: str | None = None) -> int:
    """First bar of the locked days: the last LOCKED share of the days, and never a day up to
    `seen_to`, the end of the last final test. It can be len(close): nothing is locked yet."""
    dates = stock.dates
    days = np.unique(dates)
    first = days[int(np.ceil((1 - LOCKED) * len(days)))]
    cut = int(np.searchsorted(dates, first))
    return max(cut, int(np.searchsorted(dates, seen_to, side="right"))) if seen_to else cut


def load_stock(ticker: str, tf: Timeframe) -> Stock:
    """Real prices from Yahoo, or a SIM- practice series (see demo_data)."""
    if ticker in DEMOS:
        if tf.interval != "5m":
            raise RuleError("The SIM- practice stocks only have 5- and 10-minute prices.")
        c = demo_prices(ticker, 60)
        return Stock.from_series(ticker, tf, to_bars(c, tf.minutes),
                                 to_bars(c.shift(1).fillna(c.iloc[0]), tf.minutes, how="first"))
    chart = fetch_chart(ticker, tf.span, tf.interval)
    return stock_from_chart(ticker, tf, chart)


def stock_from_chart(ticker: str, tf: Timeframe, chart: dict) -> Stock:
    meta = chart["meta"]
    regular = meta.get("currentTradingPeriod", {}).get("regular") or {}
    if not chart.get("timestamp"):
        raise RuleError(f"Yahoo has no {tf.label} prices for {ticker}.")
    tz = meta.get("exchangeTimezoneName", "America/New_York")
    now = pd.Timestamp(meta["regularMarketTime"], unit="s", tz="UTC").tz_convert(tz).tz_localize(None)
    if tf.intraday:
        if regular and regular["end"] - regular["start"] > 6.5 * 3600 + 60:
            raise RuleError(f"{ticker} trades longer hours than US stocks. Use daily price bars.")
        c, o = (parse_chart(chart, tf.interval, ticker, f) for f in ("close", "open"))
        if tf.minutes == 10:
            c, o = to_bars(c, 10), to_bars(o, 10, how="first")
        c = c[c.index <= now.ceil("min")]  # a bar still in progress is not a price yet
        return Stock.from_series(ticker, tf, c, o)
    q = chart["indicators"]["quote"][0]
    idx = pd.to_datetime(chart["timestamp"], unit="s", utc=True).tz_convert(tz).tz_localize(None)
    d = pd.DataFrame({"c": q["close"], "o": q["open"]}, index=idx.normalize(), dtype=float)
    adj = chart["indicators"].get("adjclose")
    if adj:  # count dividends as part of the return
        k = pd.Series(adj[0]["adjclose"], index=d.index, dtype=float) / d["c"]
        d = d.mul(k, axis=0)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    if regular and regular["start"] <= meta["regularMarketTime"] < regular["end"] and d.index[-1] == now.normalize():
        d = d.iloc[:-1]  # today is not over. Before the open, the last trade is from a finished day
    return Stock.from_series(ticker, tf, d["c"], d["o"])


# ---- no-edge paths -----------------------------------------------------------------
def _no_edge(stock: Stock, r: np.ndarray, n_paths: int, seed: list[int]) -> np.ndarray:
    """(2 * n_paths, T) simulated sums of returns shaped like r, which has 0 at each night: same
    volatility pattern and tails, independent signs. The second half mirrors the first."""
    tf = stock.tf
    s = fit_shape(np.exp(np.cumsum(r)), stock.slots, stock.new_day, tf.dt, tf.day_bars,
                  5 if tf.day_bars > 20 else 1)
    e, zero = (s.y - s.y.mean()) / s.y.std(), np.zeros(1)
    model = HistoryModel(s.mu, s.sigma, s.season, s.a, s.b, e, zero, zero, zero, 1.0, 0.0, (1,))
    return np.log(simulate_history(model, 1.0, stock.slots, stock.new_day, n_paths, seed=seed,
                                   dt=tf.dt, mirror=True))


def _day_returns(stock: Stock) -> np.ndarray:
    """Log return of each bar, 0 for the first bar of a day."""
    r = np.diff(np.log(stock.close), prepend=np.log(stock.close[0]))
    return np.where(stock.new_day, 0.0, r)


@dataclass(frozen=True)
class Common:
    """What the stocks of a group share: their average return, and simulations of it."""

    r: np.ndarray
    paths: np.ndarray


def common_part(group: Group | Stock, n_paths: int = N_PATHS, seed=0,
                fund: Stock | None = None) -> Common:
    """The S&P 500 `fund` on the group's calendar if there is one, else the stocks' average."""
    r = _day_returns(fund) if fund else np.mean([_day_returns(s) for s in group.members], axis=0)
    return Common(r, _no_edge(group.members[0], r, n_paths, [seed, 3]))


def luck_paths(stock: Stock, n_paths: int = N_PATHS, seed=0, common: Common | None = None) -> Market:
    """2 * n_paths no-edge paths: n_paths simulated, then the mirror image of each. GBM paths on
    the stock's calendar with its volatility pattern, tails and drift, but independent returns,
    so no rule can predict them. Overnight gaps are drawn from the stock's own nights and are
    part of the path, because a trade held overnight gets them.

    With `common`, path i is this stock in simulated market i: beta (a QR regression) times the
    common part, plus the stock's own part. Turbulence in the common part hits every stock at
    once, as in a real crash. The own parts and nights use the same moments of history for the
    same seed, so stocks of one industry also stay together."""
    tf, r = stock.tf, _day_returns(stock)
    if common is None:
        lp = _no_edge(stock, r, n_paths, [seed, 1])
    else:
        k = ~stock.new_day
        f = fit_ols(np.column_stack([np.ones(k.sum()), common.r[k]]), r[k], names=("own", "beta"))
        own = np.zeros_like(r)
        own[k] = np.asarray(f.beta)[0] + np.asarray(f.resid)
        lp = float(f.beta[1]) * common.paths
        if own.std() > 1e-6 * r.std():  # else it moves exactly with the others
            lp = lp + _no_edge(stock, own, n_paths, [seed, 1])
    lp = lp + np.log(stock.close[0])
    fill = lp
    if tf.intraday:
        nights = np.flatnonzero(stock.new_day)[1:]
        gap = np.log(stock.open[nights] / stock.close[nights - 1])
        first = np.log(stock.close[nights] / stock.open[nights])
        pick = np.random.default_rng([seed, 2]).integers(0, len(nights), (n_paths, len(nights)))
        both = lambda x: np.concatenate([x[pick], 2 * x.mean() - x[pick]])  # and mirrored
        jump = np.zeros_like(lp)
        jump[:, nights] = both(gap) + both(first)
        lp = lp + np.cumsum(jump, axis=1)
        fill = lp.copy()
        fill[:, nights - 1] += both(gap)
    return Market(np.exp(lp), np.exp(fill), stock.new_day, stock.clock)


# ---- scoring trades ------------------------------------------------------------------
def trade_profits(m: Market, tr: Trades, side: str, cost: float) -> tuple[np.ndarray, np.ndarray]:
    """(net, excess) in % per trade. net is after `cost` % per round trip. excess also takes
    away what holding the stock for the same bars earns on average on that path. That average is
    of percent returns, like the profits: the average log return is lower by half the variance,
    which would flatter every buy and punish every short. `m` must be settled for the strategy."""
    sign = tr.signs(side)
    net = 100 * sign * (m.fill[tr.row, tr.sell] / m.fill[tr.row, tr.buy] - 1) - cost
    lc, lf = np.log(m.close), np.log(m.fill)
    T = lc.shape[1]
    r, slip = np.diff(lc, axis=1), lf - lc
    night = m.new_day[1:]
    usual, usual_slip = np.zeros_like(r), np.zeros_like(lc)
    for k in (night, ~night):  # overnight and trading-hours drift differ
        if k.any():
            usual[:, k] = np.log(np.exp(r[:, k]).mean(axis=1, keepdims=True))
            usual_slip[:, :-1][:, k] = np.log(
                np.exp(slip[:, :-1][:, k]).mean(axis=1, keepdims=True))
    drift = np.concatenate([np.zeros((len(lc), 1)), np.cumsum(usual, axis=1)], axis=1) + usual_slip
    return net, net - 100 * sign * np.expm1(drift[tr.row, tr.sell] - drift[tr.row, tr.buy])


MARKET_NAMES = {"SPY": "the S&P 500", "QQQ": "the Nasdaq-100"}
SAME = 0.95  # GUESS: a stock the S&P 500 explains this well is the market; nothing would be left


@dataclass(frozen=True)
class Hedge:
    """Takes the market's moves out of trades. The choice to use it never looks at the trades'
    results, or it would be a second chance to pass."""

    fund: Stock         # the S&P 500 fund on the stock's own bars
    beta: np.ndarray    # one per stock: a QR regression of its bar returns on the fund's

    def rest(self, excess: np.ndarray, tr: Trades, s: dict, beta, start: int = 0,
             luck: Market | None = None) -> np.ndarray:
        """Each trade's excess minus beta times what the fund did beyond its own drift over the
        same bars. tr counts bars from `start`. With `luck`, the simulated fund is used."""
        if luck is None:
            luck, tr = self.fund.market(), replace(tr, row=np.zeros_like(tr.row))
        _, moved = trade_profits(luck.since(start).settled(s), tr, s["side"], 0.0)
        return excess - beta * moved


def on_bars(fund: Stock, index: pd.DatetimeIndex) -> Stock | None:
    """The fund on exactly these bars, or None if it lacks too many of them."""
    if index.isin(fund.index).mean() < 0.8 or fund.index[0] > index[0]:
        return None
    close = pd.Series(fund.close, fund.index).reindex(index, method="ffill")
    open_ = pd.Series(fund.open, fund.index).reindex(index).fillna(close)
    return Stock.from_series(fund.name, fund.tf, close, open_)


def make_hedge(stock: Stock | Group, fund: Stock | None) -> Hedge | None:
    fund = on_bars(fund, stock.index) if fund else None
    if fund is None:
        return None
    ret = lambda s: s.close[1:] / s.close[:-1] - 1
    x = ret(fund)
    fits = [fit_ols(np.column_stack([np.ones(len(x)), x]), ret(s), names=("own", "beta"))
            for s in stock.members]
    if any(f.rsquared > SAME for f in fits):
        return None
    return Hedge(fund, np.array([float(f.beta[1]) for f in fits]))


def with_market(m: Market, hedge: Hedge | None) -> Market:
    """The prices together with the market fund's, for conditions that compare the two."""
    return replace(m, ref=hedge.fund.close[None]) if hedge else m


@dataclass(frozen=True)
class Score:
    n: int
    days: int
    mean: float
    se: float
    sd: float

    @property
    def t(self) -> float:
        return self.mean / self.se if np.isfinite(self.se) and self.se > 0 else float("nan")

    def bound(self, conf: float) -> float:
        """How far from the average the truth could be, at this one-sided confidence."""
        return self.se * stats.t.ppf(conf, max(self.days - 1, 1))

    def p_luck(self) -> float:
        return float(stats.t.sf(self.t, max(self.days - 1, 1))) if np.isfinite(self.t) else 1.0


def score(x: np.ndarray, day: np.ndarray) -> Score:
    n, days = len(x), len(np.unique(day))
    if days < 2:
        return Score(n, days, float(np.mean(x)) if n else 0.0, float("inf"), 0.0)
    b, V = cluster_ols(np.ones((n, 1)), x, day)
    return Score(n, days, float(b[0]), float(np.sqrt(V[0, 0])), float(np.std(x, ddof=1)))


def periods(stock: Stock | Group, tr: Trades, day_of: np.ndarray) -> tuple[np.ndarray, int]:
    """(cluster of each trade, its length in days). Trades in one cluster share their luck. One
    stock holds one trade at a time, so its clusters are days. In a group, trades opened days
    apart are open together, so clusters are as long as the average trade."""
    days = 1
    if len(stock.members) > 1 and len(tr.buy):
        days = max(1, int(np.ceil(np.mean(day_of[tr.sell] - day_of[tr.buy]))))
    return day_of[tr.buy] // days, days


def path_scores(x: np.ndarray, row: np.ndarray, day: np.ndarray, n_paths: int) -> np.ndarray:
    """score(...).t for every path at once. NaN for a path with under two days of trades."""
    n = np.bincount(row, minlength=n_paths)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.bincount(row, weights=x, minlength=n_paths) / n
        key, g = np.unique(row * (int(day.max(initial=0)) + 1) + day, return_inverse=True)
        s = np.bincount(g, weights=x - mean[row], minlength=len(key))
        owner = np.zeros(len(key), int)
        owner[g] = row
        G = np.bincount(owner, minlength=n_paths)
        se = np.sqrt(np.bincount(owner, weights=s * s, minlength=n_paths) * G / (G - 1)) / n
        t = mean / se
    return np.where((G >= 2) & (se > 0), t, np.nan)


def verdict(net: float, sc: Score, p_sim: float, cost: float, tries: int = 1,
            sd: float | None = None) -> dict:
    """works         at least MIN_TRADES trades on MIN_DAYS days, made money after costs, and
                     beat the stock's drift by more than luck explains, both by the t
                     statistic and against the simulated paths. "More than luck" is a 5% chance
                     shared between all strategies tried on this stock.
    doesn't work     enough trades, no lean towards working (p of LEAN or more), and even the
                     hopeful end of the 95% range is smaller than a profit worth having. Or: it
                     reliably beats the drift yet still loses money
    can't tell       everything else

    sd is the spread between trades with the market's moves still in them. It sets what profit is
    worth having, so removing noise makes the test sharper instead of moving the goal.
    """
    alpha = ALPHA / max(tries, 1)
    worth = max(cost, WORTH * (sd or sc.sd))
    p = max(sc.p_luck(), p_sim)
    out = {"p": p, "alpha": alpha, "tries": tries, "worth": worth, "needed": None}
    enough = sc.n >= MIN_TRADES and sc.days >= MIN_DAYS
    if enough and p < alpha:
        if net > 0:
            return out | {"label": "works"}
        return out | {"label": "fails", "why": "loses less than the stock"}
    if enough and sc.p_luck() >= LEAN and sc.mean + sc.bound(1 - ALPHA) < worth:
        return out | {"label": "fails", "why": "no edge"}
    if sc.sd > 0 and np.isfinite(sc.se):
        # Trades to detect what it earned so far, or the smallest profit worth having.
        z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(POWER)
        deff = max(1.0, sc.n * sc.se**2 / sc.sd**2)
        for edge in (max(sc.mean, worth), sc.mean):
            need = max(MIN_TRADES, int(np.ceil(deff * (z * sc.sd / edge) ** 2))) if edge > 0 else 0
            if need > sc.n:
                out["needed"] = need
                break
    return out | {"label": "unsure", "why": "few" if not enough else "unclear"}


# ---- where it loses money --------------------------------------------------------------
def situations(tf: Timeframe) -> list[dict]:
    """Ways to split trades by what was known when they opened. Each side of a split is a
    condition the form understands, so a finding can be applied as a rule."""
    one_day = {"n": 1 if tf.intraday else 5, "unit": "days"}
    trend = {"n": 5 if tf.intraday else 100, "unit": "days"}
    short = ({"n": 1, "unit": "hours"} if tf.minutes in (5, 10) else
             {"n": 1 if tf.intraday else 20, "unit": "days"})
    span = f"{one_day['n']} day{'s' if one_day['n'] > 1 else ''}"
    out = [
        {"group": "Longer trend", "parts": [
            (f"Above {trend['n']}-day average", {"type": "average", "op": "above", **trend}),
            (f"Below {trend['n']}-day average", {"type": "average", "op": "below", **trend})]},
        {"group": f"Last {span}", "parts": [
            ("Price was up", {"type": "change", "op": "rises", "pct": 0, **one_day}),
            ("Price was down", {"type": "change", "op": "falls", "pct": 0, **one_day})]},
        {"group": "Price swings", "parts": [
            ("Wilder than usual", {"type": "swings", "op": "above", "value": 1, **short}),
            ("Calmer than usual", {"type": "swings", "op": "below", "value": 1, **short})]},
    ]
    if tf.intraday:
        out.append({"group": "Time of day", "parts": [
            ("Before 11:00", {"type": "time", "from": "09:30", "to": "10:59"}),
            ("11:00 to 14:00", {"type": "time", "from": "11:00", "to": "14:00"}),
            ("After 14:00", {"type": "time", "from": "14:01", "to": "16:00"})]})
    return out


def _masks(m: Market, tf: Timeframe, tr: Trades, side: str = "buy"):
    """(group, name, condition, mask over trades) for every part of every situation. With side
    "both", a short is judged by the mirror image, which is how the condition works as a rule."""
    out = []
    for s in situations(tf):
        for name, c in s["parts"]:
            k = evaluate(c, m, tf)[tr.row, tr.buy]
            if side == "both" and mirror(c) != c:
                k = np.where(tr.sign > 0, k, evaluate(mirror(c), m, tf)[tr.row, tr.buy])
                name += " (opposite for shorts)"
            out.append((s["group"], name, c, k))
    return out


def breakdown(m: Market, tf: Timeframe, tr: Trades, net: np.ndarray, day: np.ndarray,
              spread: float = 1.0, side: str = "buy") -> list[dict]:
    parts = [(g, n, k) for g, n, _, k in _masks(m, tf, tr)]
    if side == "both":
        parts += [("Direction", "Bought", tr.sign > 0), ("Direction", "Shorted", tr.sign < 0)]
    parts += [("How it closed", r[0].upper() + r[1:], tr.reason == i) for i, r in enumerate(REASONS)]
    out = []
    for group, name, k in parts:
        if k.any():
            s = score(net[k], day[k])
            half = spread * s.bound(0.975)
            out.append({"group": group, "name": name, "n": s.n, "mean": s.mean,
                        "half": half if np.isfinite(half) else None})
    return out


def residual_model(m: Market, tf: Timeframe, tr: Trades, excess, day, use,
                   side: str = "buy") -> dict | None:
    """QR regression of the trades' residuals on the situations they opened in."""
    parts = _masks(m, tf, tr, side)
    names, conds, cols = [], [], []
    for s in situations(tf):
        mine = [p for p in parts if p[0] == s["group"]]
        # One part of each split is left out as the baseline; for time of day, the middle.
        for p in (mine[:1] if len(mine) == 2 else [mine[0], mine[2]]):
            k = p[3][use]
            if min(k.sum(), (~k).sum()) >= 10:
                names.append(p[1])
                conds.append((p[2], [q[2] for q in mine if q is not p]))
                cols.append(k.astype(float))
    y, g = excess[use], day[use]
    if not cols or len(y) < 40 or len(np.unique(g)) < MIN_DAYS:
        return None
    X = np.column_stack([np.ones(len(y)), *cols])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return None
    b, V = cluster_ols(X, y - y.mean(), g)
    F, p = wald(b[1:], V[1:, 1:], len(np.unique(g)))
    t = b[1:] / np.sqrt(np.diag(V)[1:])
    return {"names": names, "conds": conds, "coef": b[1:], "t": t, "p": p, "n": len(y)}


def _without(cond: dict, others: list[dict]) -> dict:
    """The condition that keeps every trade except those where `cond` held."""
    if cond["type"] == "time":
        return {"type": "time", "from": "11:00", "to": "16:00"} if cond["to"] == "10:59" else \
            {"type": "time", "from": "09:30", "to": "14:00"}
    return others[0]


def suggest(stock: Stock, m: Market, s: dict, tr: Trades, net, excess, day, cost) -> dict:
    """A change to the strategy that the residuals point to, or the reason there is none."""
    tf, cut = stock.tf, int(TRAIN_FRAC * len(stock.index))
    model = residual_model(m, tf, tr, excess, day, tr.sell < cut, s["side"])
    out = {"model": None, "change": None}
    if model is None:
        return out | {"text": "There are too few trades to look for a pattern in the losses."}
    out["model"] = {"p": model["p"], "n": model["n"], "rows": [
        {"name": n, "coef": float(c), "t": float(t)}
        for n, c, t in zip(model["names"], model["coef"], model["t"])]}
    if model["p"] >= ALPHA or np.max(np.abs(model["t"])) < 1.96:
        return out | {"text": "Nothing stands out. The differences between the groups are about "
                              "as large as chance alone produces, so there is no change to suggest."}
    i = int(np.argmax(np.abs(model["t"])))
    cond, others = model["conds"][i]
    new = cond if model["t"][i] > 0 else _without(cond, others)
    if new in s["entry"] or len(s["entry"]) >= 6:
        return out | {"text": "The clearest pattern is one your rules already use."}
    changed = s | {"entry": s["entry"] + [new]}
    tr2 = run(changed, m, tf)
    net2, _ = trade_profits(m.settled(s), tr2, s["side"], cost)
    late, late2 = tr.buy >= cut, tr2.buy >= cut
    if late2.sum() < 10 or late.sum() < 10:
        return out | {"text": f"One pattern stood out ({describe_condition(new)}), but there are "
                              "too few later trades to check it."}
    a, b = float(net[late].mean()), float(net2[late2].mean())
    out |= {"before": a, "after": b, "n_after": int(late2.sum())}
    if b <= a:
        return out | {"text": f"In the first 70% of the practice days, trades did better when "
                              f"{describe_condition(new)}. That did not hold up in the last 30%, "
                              "so it was probably luck."}
    return out | {"change": changed, "text":
                  f"Only trade when {describe_condition(new)}. The pattern was found in the first "
                  "70% of the practice days and also helped in the last 30%. It is a lead, not proof."}


# ---- putting it together ---------------------------------------------------------------
def equity(m: Market, tr: Trades, side: str, cost: float, row: int = 0) -> np.ndarray:
    """Value of START_MONEY at each bar's close, all in on every trade of this one stock."""
    k = tr.row == row
    m = Market(m.close[row][None], m.fill[row][None], m.new_day, m.clock)
    signs, money = np.broadcast_to(tr.signs(side), tr.row.shape)[k], START_MONEY
    out = np.empty(m.close.shape[1])
    at = 0
    for b, s, sign in zip(tr.buy[k], tr.sell[k], signs):
        out[at: b + 1] = money
        px = m.fill[0, b]
        out[b + 1: s + 1] = money * (1 + sign * (m.close[0, b + 1: s + 1] / px - 1) - cost / 200)
        money = max(money * (1 + sign * (m.fill[0, s] / px - 1) - cost / 100), 0.0)
        at = s + 1
    out[at:] = money
    if k.any() and tr.sell[k][-1] == len(out) - 1:
        out[-1] = money
    return out


def daily_alpha(eq: np.ndarray, close: np.ndarray, day: np.ndarray) -> dict | None:
    """QR regression of the strategy's daily returns on the stock's: r = alpha + beta r_stock + e."""
    last = np.append(np.flatnonzero(np.diff(day)), len(day) - 1)
    if np.any(eq[last] <= 0):
        return None
    y, x = np.diff(eq[last]) / eq[last][:-1], np.diff(close[last]) / close[last][:-1]
    if len(y) < 20 or y.std() == 0:
        return None
    f = fit_ols(np.column_stack([np.ones(len(x)), x]), y, names=("alpha", "beta"))
    return {"alpha_daily": 100 * float(f.beta[0]), "t": float(np.asarray(f.tvalues)[0]),
            "beta": float(f.beta[1]), "r2": float(f.rsquared), "days": len(y)}


def growth(value: np.ndarray, days: int) -> dict:
    """How START_MONEY did: what it became, growth per year and the worst fall on the way."""
    peak = np.maximum(np.maximum.accumulate(value), 1e-9)
    grew = max(value[-1], 0) / START_MONEY
    return {"end": float(value[-1]), "drawdown": float(100 * np.max(1 - value / peak)),
            "yearly": 100 * (float(grew) ** (252 / days) - 1) if days >= 252 else None}


def largest_edge(sc: Score) -> float | None:
    """With 95% confidence the true average profit per trade, after costs and beyond holding, is
    below this. None with too few trades to say (GUESS: 10 trades on 8 days)."""
    if sc.n < 10 or sc.days < 8 or not np.isfinite(sc.se):
        return None
    return sc.mean + sc.bound(1 - ALPHA)


def edge_text(edge: float | None, hedged: bool) -> str:
    if edge is None:
        return ""
    beyond = "holding the stock" + (" and the market's moves" if hedged else "")
    if edge <= 0:
        return f" These rules probably have no edge at all beyond {beyond}."
    return (f" If these rules have an edge beyond {beyond}, it is probably smaller than "
            f"{_pct(edge)[1:]} per trade.")


def _pct(x: float) -> str:
    return f"{x:+.3f}%" if abs(x) < 0.1 else f"{x:+.2f}%"


def leaning_on_few(net: np.ndarray) -> str:
    """A warning when the best 5% of trades (GUESS) made over half of the profit."""
    k = max(1, round(0.05 * len(net)))
    share = np.sort(net)[-k:].sum() / net.sum() if net.sum() > 0 else 0.0
    if share <= 0.5:
        return ""
    who = "Its best trade" if k == 1 else f"Its {k} best trades"
    return (f" Be careful: {who.lower()} made {'more than all' if share > 1 else f'{100 * share:.0f}%'}"
            " of the profit, so it depends on rare events.")


def explain(v: dict, name: str, sc: Score, net: float, gross: float, cost: float,
            final: bool = False, unit: str = "days", hedged: str = "") -> tuple[str, str]:
    """(headline, explanation) in plain English. hedged names the market taken out, if any."""
    lucky = f"about {100 * v['p']:.0f}%" if v["p"] >= 0.01 else "under 1%"
    if sc.n == 0:
        return "No trades", ("These rules never opened a trade in this price history. "
                             "Try a smaller move or fewer conditions.")
    others = v["tries"] - 1
    many = "" if not others else (
        f" {others} other {'version' if others == 1 else 'versions'} tried on {name} had "
        "already seen some of these days, so the bar is higher.") if final else (
        f" {v['tries']} versions have been tried on {name}, counting any the tool searched for you. "
        "The more are tried, the likelier one looks good by luck, so the bar is higher.")
    made = (f"It made {sc.n:,} trades averaging {_pct(net)} each after costs.")
    if v["label"] == "works":
        if not final:
            return "Promising", (f"{made} Luck alone would do this well {lucky} of the time.{many} "
                                 "This is practice: only the final test, on the locked days, can "
                                 "say it works.")
        return "Works", (f"On the locked days, it made {sc.n:,} trades averaging {_pct(net)} each "
                         f"after costs. Luck alone would do this well {lucky} of the time.{many} "
                         "Past prices are no promise, so practice with pretend money first.")
    if v["label"] == "fails":
        if v["why"] != "no edge":
            why = "It avoided some of the stock's fall, but still lost money after costs."
        elif gross > 0 >= net:
            why = f"Before costs it made {_pct(gross)} a trade, and the {cost:g}% cost took all of it."
        elif net > 0:
            also = f" and {hedged}'s moves explain" if hedged else " explains"
            why = (f"Holding the stock for the same amount of time{also} most or all of that, so "
                   "the timing added little or nothing.")
        else:
            why = "That is too many trades for bad luck to be hiding a worthwhile profit."
        return "Doesn't work", f"{made} {why}"
    need = f" It would take about {v['needed']:,} trades to know." if v["needed"] else ""
    if v["why"] == "few":
        plural = "trade" if sc.n == 1 else "trades"
        return "Not enough trades to tell", (
            f"It made only {sc.n:,} {plural} on {sc.days:,} {unit}, averaging {_pct(net)} after costs."
            f"{need} Looser rules or longer price bars give more.")
    lean = "leans good" if sc.mean > 0 else "leans bad"
    return "Not enough trades to tell", (
        f"{made} That {lean}, but luck alone would do this well or better {lucky} of the time."
        f"{need}{many}")


def _shift(tr: Trades, start: int) -> Trades:
    """The same trades, counting bars from `start`."""
    return replace(tr, buy=tr.buy - start, sell=tr.sell - start)


def _thin(T: int, n: int = 500) -> np.ndarray:
    return np.unique(np.linspace(0, T - 1, min(n, T)).astype(int))


def _luck_scores(stock: Stock | Group, s: dict, cost: float, n_paths: int, seed: int, start: int,
                 day_of: np.ndarray, period: int, hedge: Hedge | None) -> np.ndarray:
    """The t statistic luck gives on each simulated history. For a group, path i of every stock
    belongs to one simulated market, and their trades are scored together."""
    common = fund = None
    if hedge:  # the S&P 500 and the stocks belong to the same simulated market
        common = common_part(stock, n_paths, seed, hedge.fund)
        fund = luck_paths(hedge.fund, n_paths, seed, common)
    elif len(stock.members) > 1:
        common = common_part(stock, n_paths, seed)

    def one(i: int):
        member = stock.members[i]
        luck = luck_paths(member, n_paths, seed, common)
        if hedge:
            luck = replace(luck, ref=fund.close)
        tl = run(s, luck, stock.tf, start)
        moved = _shift(tl, start)
        _, x = trade_profits(luck.since(start).settled(s), moved, s["side"], cost)
        if hedge:
            x = hedge.rest(x, moved, s, hedge.beta[i], start, fund)
        return x, tl.row, day_of[tl.buy] // period
    with ThreadPoolExecutor(min(4, len(stock.members))) as pool:
        x, row, day = (np.concatenate(z) for z in zip(*pool.map(one, range(len(stock.members)))))
    t = path_scores(x, row, day, 2 * n_paths)
    return t[np.isfinite(t)]


def _by_stock(stock: Stock | Group, tr: Trades, net, excess, eqs, holds) -> list[dict]:
    out = []
    for i, s in enumerate(stock.members):
        k = tr.row == i
        out.append({"name": s.name, "n": int(k.sum()), "net": float(net[k].mean()) if k.any() else None,
                    "excess": float(excess[k].mean()) if k.any() else None,
                    "strategy": float(eqs[i][-1]), "hold": float(holds[i][-1])})
    return sorted(out, key=lambda r: r["strategy"] - r["hold"], reverse=True)


def test_strategy(stock: Stock | Group, strategy: dict, cost: float = 0.02, tries: int = 1,
                  n_paths: int = N_PATHS, seed: int = 0, start: int | None = None,
                  sp500: Stock | None = None, benchmark: Stock | None = None) -> dict:
    """The whole test. cost is in % per round trip. Returns a JSON-ready dict.

    Without `start` this is practice on all of `stock`, so pass stock.before(lock_bar(stock)).
    With `start` it is the final test: only trades opened from that bar on count, and the bars
    before it only feed the averages and other conditions. A final test with too few trades for
    a verdict raises RuleError without giving the results away, so it need not be used up.

    For a Group all trades count together, and the money is split equally between the stocks.

    `sp500` is an S&P 500 fund's prices, to compare with and to take the market's moves out of
    the trades. Practice uses them only on practice days. `benchmark` is another fund whose moves
    are taken out instead, such as QQQ for Nasdaq stocks. For QQQ itself that leaves nothing to take
    out, so rules that time the Nasdaq as a whole can earn credit."""
    final, start = start is not None, start or 0
    tf = stock.tf
    s = clean_strategy(strategy, tf)
    hedge = make_hedge(stock, benchmark or sp500)
    m = with_market(stock.market(), hedge)
    tr = run(s, m, tf, start)
    part, tp = m.since(start).settled(s), _shift(tr, start)  # what is graded: all of it, or the locked days
    net, excess = trade_profits(part, tp, s["side"], cost)
    day_of = np.cumsum(stock.new_day) - 1 if tf.intraday else np.arange(len(stock.index))
    day, period = periods(stock, tr, day_of)
    unit = "days" if period == 1 else f"separate {period}-day periods"
    raw = excess
    if hedge:
        excess = hedge.rest(raw, tp, s, hedge.beta[tr.row], start)
    sc, sd = score(excess, day), score(raw, day).sd
    if final and (sc.n < MIN_TRADES or sc.days < MIN_DAYS):
        raise RuleError(
            f"On the locked days these rules make only {sc.n} trades on {sc.days} {unit}. A "
            f"verdict needs {MIN_TRADES} trades on {MIN_DAYS} {unit}. Your final test was not used and the "
            "results stay hidden. Try rules that trade more often, or longer price bars.")

    p_sim, t_luck, t_real, spread, many = 1.0, np.array([]), sc.t, 1.0, len(stock.members) > 1
    if sc.days >= 2:
        t_luck = _luck_scores(stock, s, cost, n_paths, seed, start, day_of, period, hedge)
        beat = int(np.sum(t_luck >= sc.t))
        # With no simulated path as good, the t statistic says how small the chance is.
        p_sim = beat / len(t_luck) if beat else (0.0 if len(t_luck) >= 100 else 1.0)
        if many and len(t_luck) >= 100:
            # If luck still spreads wider in the simulated markets than the t statistic assumes,
            # because stocks move together, the error bar grows to match.
            spread = max(1.0, float(np.std(t_luck)))
            sc = replace(sc, se=sc.se * spread)
    avg = float(net.mean()) if sc.n else 0.0
    v = verdict(avg, sc, p_sim, cost, tries, sd)
    edge = largest_edge(sc)
    title, why = explain(v, stock.name, sc, avg, avg + cost, cost, final, unit,
                         MARKET_NAMES.get(hedge.fund.name, hedge.fund.name) if hedge else "")
    if v["label"] == "works":
        if not final:
            v["label"] = "promising"
        why += leaning_on_few(net)
    if v["label"] in ("fails", "unsure") and sc.n:
        why += edge_text(edge, hedge is not None)
    if many:
        why = re.sub(r"\bthe stock\b", "the stocks", why.replace("the stock's", "the stocks'"))

    index = stock.index[start:]
    eqs = [equity(part, tp, s["side"], cost, i) for i in range(len(stock.members))]
    holds = START_MONEY * part.close / part.close[:, :1]
    eq, hold = np.mean(eqs, axis=0), holds.mean(axis=0)
    idx = _thin(len(eq))
    stamp = (lambda i: str(index[i])[:16]) if tf.intraday else (lambda i: str(index[i])[:10])
    bins = np.linspace(-4, 4, 33)
    recent = np.argsort(tp.sell, kind="stable")[::-1][:100]
    half = sc.bound(0.975)
    n_days = int(day_of[-1] - day_of[start] + 1)
    fund = on_bars(sp500, index) if sp500 else None
    fund = START_MONEY * fund.close / fund.close[0] if fund else None
    return {
        "stage": "final" if final else "practice", "seen_to": str(index[-1])[:10],
        "stock": stock.name, "stocks": [x.name for x in stock.members], "timeframe": tf.key, "strategy": s, "text": describe(s),
        "cost": cost, "start": stamp(0), "end": stamp(-1),
        "days": n_days, "bars": len(eq),
        "verdict": {**v, "title": title if sc.n else "No trades", "text": why},
        "trades": {"n": sc.n, "days": sc.days, "period": period, "net": avg, "gross": avg + cost if sc.n else 0.0,
                   "excess": sc.mean, "edge": edge, "beyond_holding": float(raw.mean()) if sc.n else 0.0,
                   "half": half if np.isfinite(half) else None,
                   "win_rate": float(np.mean(net > 0)) if sc.n else None,
                   "t": sc.t if np.isfinite(sc.t) else None,
                   "held": float(np.sum(tp.sell - tp.buy) / part.close.size),
                   "best": float(net.max()) if sc.n else None,
                   "worst": float(net.min()) if sc.n else None},
        "money": {"strategy": growth(eq, n_days), "hold": growth(hold, n_days),
                  "sp500": None if fund is None else growth(fund, n_days)},
        "hedge": None if hedge is None or sc.n < 2 else {
            "name": MARKET_NAMES.get(hedge.fund.name, hedge.fund.name), "beta": float(hedge.beta.mean()), "sd_before": sd, "sd_after": sc.sd},
        "by_stock": _by_stock(stock, tr, net, raw, eqs, holds) if many else None,
        "luck": {"n": len(t_luck), "p": p_sim, "spread": spread,
                 "t": t_real if np.isfinite(t_real) else None, "edges": bins.tolist(),
                 "counts": np.histogram(np.clip(t_luck, -4, 4), bins)[0].tolist()},
        "alpha": daily_alpha(eq, hold, day_of[start:]),
        "groups": breakdown(m, tf, tr, net, day, spread, s["side"]),
        "suggestion": suggest(stock, m, s, tr, net, excess, day, cost)
        if sc.n and not final else None,
        "charts": {"times": [stamp(i) for i in idx], "strategy": eq[idx].round(2).tolist(),
                   "hold": hold[idx].round(2).tolist(),
                   "sp500": None if fund is None else fund[idx].round(2).tolist()},
        "recent": [{"opened": stamp(tp.buy[i]), "closed": stamp(tp.sell[i]),
                    "stock": stock.members[tr.row[i]].name,
                    "side": "short" if np.broadcast_to(tr.signs(s["side"]), tr.row.shape)[i] < 0 else "buy",
                    "in": float(part.fill[tp.row[i], tp.buy[i]]),
                    "out": float(part.fill[tp.row[i], tp.sell[i]]),
                    "net": float(net[i]), "why": REASONS[tr.reason[i]]} for i in recent],
    }


test_strategy.__test__ = False  # not a pytest test, despite the name

__all__ = ["Group", "Stock", "TIMEFRAMES", "common_part", "load_stock", "lock_bar", "luck_paths",
           "make_group", "stock_from_chart", "test_strategy"]
